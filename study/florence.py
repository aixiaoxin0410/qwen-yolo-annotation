"""Florence full-parameter fine-tuning and native detection. Evaluation only receives photos and split keys."""

from pathlib import Path
import io, os, json, hashlib, zipfile, math, re, sys, time, random
from collections import defaultdict
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from safetensors.torch import save_file, load_file
from sft.ground import CATEGORIES
from labeler import validate_detections
from .acquire import Y, CACHE, sha, verify

O = Y.parent / "sft"
os.chdir(Y)


def read(f):
    return json.loads(Path(f).read_bytes())


def dump(f, x):
    Path(f).write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=1))


def now():
    return time.strftime("%F %T")


def answer(row):
    w, h = row["wh"]
    group = defaultdict(list)
    for cl, *box in row["boxes"]:
        assert cl in CATEGORIES
        v = [max(0, min(999, math.floor(a * 1000 / n))) for a, n in zip(box, (w, h, w, h))]
        group[cl].append("".join(f"<loc_{a}>" for a in v))
    return "".join(cl + "".join(group[cl]) for cl in sorted(group))


def parse(proc, raw, wh):
    text = re.sub(r"\s*(<loc_\d+>)\s*", r"\1", raw)
    parsed = proc.post_process_generation(text, task="<OD>", image_size=wh)["<OD>"]
    labels = [n.strip().casefold() for n in parsed["labels"]]
    boxes = parsed["bboxes"]
    count = len(re.findall(r"<loc_\d+>", text))
    if (
        count != 4 * len(boxes)
        or count == 0
        and text.replace("<s>", "").replace("</s>", "").replace("<pad>", "").strip()
    ):
        return dict(status="invalid", boxes=[], why="unparsed output")
    data = {
        "coordinate_system": "pixels",
        "objects": [
            {"label": l, "bbox": list(b)}
            for l, b in zip(labels, boxes, strict=True)
            if l in CATEGORIES
        ],
    }
    good, bad = validate_detections(data, CATEGORIES, *wh)
    return dict(
        status="ok" if not bad else ("partial" if good else "invalid"),
        boxes=[[d.label, *d.bbox_xyxy] for d in good],
        rejected=len(bad),
        all_labels=labels,
    )


class Data(Dataset):
    def __init__(self, proc, rows, train):
        self.proc = proc
        self.rows = rows
        self.train = train
        self.z = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        n = row["name"]
        if self.train:
            if self.z is None:
                self.z = zipfile.ZipFile(O / "train_photos.zip")
            path = io.BytesIO(self.z.read(n))
        else:
            path = Y.parent / "benchmark/images" / n
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        if self.train:
            assert list(im.size) == row["wh"]
        return n, im, (answer(row) if self.train else None)

    def collate(self, batch):
        names, images, text = zip(*batch)
        inp = self.proc(
            images=list(images), text=["<OD>"] * len(names), padding=True, return_tensors="pt"
        )
        if self.train:
            tgt = self.proc.tokenizer(
                list(text), return_tensors="pt", padding=True, add_special_tokens=True
            )
            assert tgt.input_ids.shape[1] < 1024
            inp["targets"] = tgt.input_ids.masked_fill(tgt.attention_mask == 0, -100)
        return names, [im.size for im in images], dict(inp)

    def loader(self, bs):
        return DataLoader(
            self,
            batch_size=bs,
            collate_fn=self.collate,
            shuffle=False,
            num_workers=3,
            pin_memory=True,
            prefetch_factor=2,
        )


def train(model, proc, tag):
    out = Y / "ckpt" / tag
    out.mkdir(exist_ok=True)
    if (out / "finished.json").exists():
        return
    assert (
        sha(O / "train.json") == "fc58df30d6a043fb91d9e33b837abe025e9515c827711c90b0013075d59f051c"
    )
    index = {r["name"]: r for r in read(O / "train.json")}
    order = read(O / "adapters/order.json")
    assert (
        len(index) == len(order) == 5000
        and set(index) == set(order)
        and not set(order) & set(read("split.json"))
    )
    rows = [index[n] for n in order]
    data = Data(proc, rows, True)
    model.train().requires_grad_(True)
    named = dict(model.named_parameters())
    total = sum(p.numel() for p in named.values() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01, fused=True)
    micro = 4 if tag == "base" else 2
    lrmax = 1e-5 if tag == "base" else 7e-6
    cfg = dict(
        tag=tag,
        parameters=total,
        trainable=total,
        batch=8,
        peak_lr=lrmax,
        warmup=31,
        epochs=1,
        steps=625,
        seed=42,
        train_hash=sha(O / "train.json"),
        order_sha=sha(O / "adapters/order.json"),
    )
    dump(out / "config.json", cfg)
    print("START_TRAIN", tag, now(), total, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    gc = False

    def backward(batch, lo, hi, den):
        x = {k: v[lo:hi].cuda(non_blocking=True) for k, v in batch.items()}
        y = x.pop("targets")
        tokens = y.masked_fill(y == -100, proc.tokenizer.pad_token_id)
        dec = torch.full_like(tokens, model.config.text_config.decoder_start_token_id)
        dec[:, 1:] = tokens[:, :-1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**x, decoder_input_ids=dec, use_cache=False, return_dict=True).logits
            mask = y.ne(-100)
            loss = F.cross_entropy(logits[mask].float(), y[mask], reduction="sum") / den
        loss.backward()
        return loss.detach()

    with (out / "train.jsonl").open("w") as f:
        for step, (names, _, batch) in enumerate(data.loader(8), 1):
            assert list(names) == order[(step - 1) * 8 : step * 8]
            den = int(batch["targets"].ne(-100).sum())
            lr = (
                lrmax
                * min(step / 31, 1.0)
                * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, step - 31) / 594)))
            )
            opt.param_groups[0]["lr"] = lr
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    loss = sum(backward(batch, j, j + micro, den) for j in range(0, 8, micro))
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro > 1:
                        micro //= 2
                    elif not gc:
                        model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                        gc = True
                    else:
                        raise
                print("OOM_RETRY", step, micro, gc, flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if step == 1:
                grad = {k: float(v.grad.norm()) for k, v in named.items() if v.grad is not None}
                assert all(
                    any(group in k and v > 0 for k, v in grad.items())
                    for group in ["vision_tower", "multi_modal_projector", "language_model"]
                )
                assert len(grad) == len(named), (
                    len(grad),
                    len(named),
                    [k for k in named if k not in grad][:5],
                )
                dump(out / "gradients.json", grad)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            rec = dict(
                step=step,
                lr=lr,
                loss=float(loss),
                grad=float(norm),
                tokens=den,
                seconds=round(time.perf_counter() - t, 2),
                micro=micro,
                gc=gc,
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            )
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            if step in (1, 2, 5) or step % 25 == 0:
                print(
                    "STEP",
                    tag,
                    step,
                    round(rec["loss"], 4),
                    rec["seconds"],
                    rec["peak_mib"],
                    flush=True,
                )
    assert step == 625
    opt.zero_grad(set_to_none=True)
    state = {k: v.detach().bfloat16().cpu().contiguous() for k, v in named.items()}
    path = out / "full.safetensors"
    save_file(
        state, str(path), metadata={"format": "pt", "storage": "bfloat16, unique named parameters"}
    )
    dump(
        out / "finished.json",
        dict(
            sha256=sha(path), params=total, step=step, seconds=rec["seconds"], peak=rec["peak_mib"]
        ),
    )
    print("TRAIN_OK", tag, now(), flush=True)


def restore(model, tag):
    src = Y / "ckpt" / tag
    f = src / "full.safetensors"
    assert sha(f) == read(src / "finished.json")["sha256"]
    data = load_file(str(f))
    params = dict(model.named_parameters())
    assert set(data) == set(params)
    with torch.no_grad():
        for k, a in params.items():
            a.copy_(data[k])
    model.tie_weights()


@torch.inference_mode()
def evaluate(model, proc, name):
    model.eval()
    for part in ("dev", "test"):
        dest = Y / "results" / f"{name}_{part}.jsonl"
        selected = [k for k, x in read("split.json").items() if x == part]
        done = set()
        if dest.exists():
            done = {r["name"] for r in map(json.loads, dest.read_text().splitlines())}
        rows = [{"name": k} for k in selected if k not in done]
        if rows:
            start = time.perf_counter()
            print("EVAL", name, part, now(), flush=True)
            with dest.open("a", encoding="utf8") as f:
                for names, sizes, batch in Data(proc, rows, False).loader(12):
                    x = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y = model.generate(**x, max_new_tokens=768, num_beams=3, do_sample=False)
                    for n, wh, seq in zip(names, sizes, y.cpu(), strict=True):
                        seq = seq[seq != proc.tokenizer.pad_token_id]
                        raw = proc.batch_decode(seq.unsqueeze(0), skip_special_tokens=False)[0]
                        status = (
                            parse(proc, raw, wh)
                            if len(seq) < 769
                            else dict(status="invalid", boxes=[], why="length")
                        )
                        f.write(
                            json.dumps(
                                dict(name=n, wh=wh, raw=raw, output_len=len(seq) - 1, **status)
                            )
                            + "\n"
                        )
                        done.add(n)
                    f.flush()
                    if len(done) % 120 == 0 or len(done) == len(selected):
                        print(
                            name, part, len(done), round(time.perf_counter() - start, 1), flush=True
                        )
        assert done == set(selected) and len(dest.read_text().splitlines()) == len(selected)
        print("SCORED_READY", name, part, sha(dest), flush=True)


def run(tag):
    verify(tag)
    model_dir = CACHE / tag
    torch.manual_seed(42)
    proc = AutoProcessor.from_pretrained(
        model_dir, local_files_only=True, use_fast=False, trust_remote_code=False
    )
    net = Florence2ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True, use_safetensors=True
    ).cuda()
    # Both original checkpoints and both saved models are evaluated with the same GPU autocast.
    if not (Y / "ckpt" / tag / "finished.json").exists():
        train(net, proc, tag)
    torch.cuda.empty_cache()
    restore(net, tag)
    evaluate(net, proc, tag + "_full")
    del net
    torch.cuda.empty_cache()
    net = Florence2ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True, use_safetensors=True
    ).cuda()
    evaluate(net, proc, tag + "_orig")
    print("FLORENCE_OK", tag, now(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
