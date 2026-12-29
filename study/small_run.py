"""Qwen3.5-0.8B, full-parameter image-to-box tuning and the matched published checkpoint."""

import os, sys, json, hashlib, time, io, zipfile, random, math
from pathlib import Path
from PIL import Image, ImageOps
import torch, torch.nn.functional as F
from .patch_projection import verify_ops, install
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file, load_file
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from .acquire import Y, CACHE, sha, verify
from sft.ground import PROMPT, parse

M = CACHE / "small"
O = Y.parent / "sft"
OUT = Y / "ckpt/small"
OUT.mkdir(exist_ok=True)
TASK = PROMPT.replace(
    "Use only the labels",
    "Use integer coordinates from 0 to 1000 relative to image width and height. Use only the labels",
)
LIMIT = 1024


def read(p):
    return json.loads(Path(p).read_bytes())


def dump(f, x):
    Path(f).write_text(json.dumps(x, indent=1, allow_nan=False))


def now():
    return time.strftime("%F %T")


def target(r):
    w, h = r["wh"]
    boxes = []
    for c, x, y, b, d in r["boxes"]:
        x = min(999, round(1000 * x / w))
        y = min(999, round(1000 * y / h))
        b = max(x + 1, min(1000, round(1000 * b / w)))
        d = max(y + 1, min(1000, round(1000 * d / h)))
        assert 0 <= x < b <= 1000 and 0 <= y < d <= 1000
        boxes.append(dict(bbox_2d=[x, y, b, d], label=c))
    return json.dumps(boxes, separators=(",", ":"))


def canvas(w, h):
    s = math.sqrt(640 * 896 / (w * h))
    return [max(32, 32 * round(n * s / 32)) for n in (w, h)]


class Photos(Dataset):
    def __init__(self, proc, items, train=False):
        self.proc = proc
        self.items = items
        self.train = train
        self.z = None
        self.prompt = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": TASK}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert self.prompt.count("<|image_pad|>") == 1 and self.prompt.rstrip().endswith("</think>")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        n = r["name"]
        if self.train:
            if not self.z:
                self.z = zipfile.ZipFile(O / "train_photos.zip")
            path = io.BytesIO(self.z.read(n))
        else:
            path = Y.parent / "benchmark/images" / n
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if self.train:
            assert list(im.size) == r["wh"]
        size = canvas(w, h)
        img = im.resize(size, Image.Resampling.LANCZOS)
        if self.train:
            prompt = self.proc(images=[img], text=[self.prompt], return_tensors="pt")
            assert prompt.image_grid_thw[0].tolist() == [1, size[1] // 16, size[0] // 16]
            ans = self.proc.tokenizer(
                target(r) + "<|im_end|>", add_special_tokens=False, return_tensors="pt"
            ).input_ids[0]
            assert ans[-1].item() == self.proc.tokenizer.eos_token_id
            return (
                n,
                prompt.input_ids[0],
                ans,
                prompt.pixel_values.bfloat16(),
                prompt.image_grid_thw,
                prompt.mm_token_type_ids[0],
            )
        return n, im.size, img

    def collate(self, batch):
        if self.train:
            return batch
        names, sizes, ims = zip(*batch)
        token = self.proc(
            images=list(ims), text=[self.prompt] * len(ims), padding=True, return_tensors="pt"
        )
        return names, sizes, dict(token)

    def loader(self, bs):
        return DataLoader(
            self,
            batch_size=bs,
            num_workers=3,
            pin_memory=True,
            collate_fn=self.collate,
            prefetch_factor=2,
        )


def pack(batch, pad):
    lens = [len(a) + len(t) for _, a, t, *_ in batch]
    ids = torch.full((len(batch), ((max(lens) + 127) // 128) * 128), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    types = torch.zeros_like(ids)
    idx = []
    pos = []
    labels = []
    for j, (_, a, b, _, _, v) in enumerate(batch):
        ids[j, : lens[j]] = torch.cat([a, b])
        mask[j, : lens[j]] = 1
        types[j, : len(a)] = v
        idx.extend([j] * len(b))
        pos.extend(range(len(a) - 1, lens[j] - 1))
        labels.append(b)
    return (
        dict(
            input_ids=ids.cuda(),
            attention_mask=mask.cuda(),
            mm_token_type_ids=types.cuda(),
            pixel_values=torch.cat([r[3] for r in batch]).cuda(),
            image_grid_thw=torch.cat([r[4] for r in batch]).cuda(),
        ),
        torch.tensor(idx, device="cuda"),
        torch.tensor(pos, device="cuda"),
        torch.cat(labels).cuda(),
    )


def build(dtype):
    net = Qwen3_5ForConditionalGeneration.from_pretrained(
        M, local_files_only=True, dtype=dtype, attn_implementation="sdpa", use_safetensors=True
    )
    assert sum(x.numel() for x in net.parameters()) == 852985920
    print(
        "DELTA_KERNEL",
        net.model.language_model.layers[0].linear_attn.chunk_gated_delta_rule.__module__,
        flush=True,
    )
    install(net)
    return net


def train(proc):
    verify("small")
    if (OUT / "finished.json").exists():
        return
    random.seed(42)
    torch.manual_seed(42)
    assert (
        sha(O / "train.json") == "fc58df30d6a043fb91d9e33b837abe025e9515c827711c90b0013075d59f051c"
    )
    records = {r["name"]: r for r in read(O / "train.json")}
    names = read(O / "adapters/order.json")
    assert (
        len(names) == len(records) == 5000
        and set(names) == set(records)
        and not set(names) & set(read(Y / "split.json"))
    )
    loader = Photos(proc, [records[n] for n in names], True).loader(8)
    net = build(torch.float32).train().requires_grad_(True).cuda()
    net.config.use_cache = False
    params = dict(net.named_parameters())
    assert all(x.requires_grad and x.dtype == torch.float32 for x in params.values())
    micro = int(os.environ.get("Q_MICRO", "2"))
    gc = os.environ.get("Q_GC", "0") == "1"
    if gc:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.01, fused=True)
    cfg = dict(
        model="Qwen3.5-0.8B",
        seed=42,
        peak_lr=1.0e-5,
        warmup=31,
        batch=8,
        steps=625,
        epochs=1,
        params=sum(v.numel() for v in params.values()),
        trainable=sum(v.numel() for v in params.values() if v.requires_grad),
        order_sha=sha(O / "adapters/order.json"),
        train_sha=sha(O / "train.json"),
        answer="integer XYXY relative 0-1000",
        prompt=TASK,
    )
    dump(OUT / "config.json", cfg)
    print("START_TRAIN", now(), cfg["trainable"], flush=True)

    def loss_head(h, t):
        return F.cross_entropy(net.lm_head(h).float(), t, reduction="sum")

    def backward(z, total):
        inp, ix, iy, lab = pack(z, proc.tokenizer.pad_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states = net.model(**inp, use_cache=False, return_dict=True).last_hidden_state
            h = states[ix, iy]
            loss = (
                sum(
                    checkpoint(loss_head, part, t, use_reentrant=False)
                    for part, t in zip(h.split(128), lab.split(128))
                )
                / total
            )
        loss.backward()
        return loss.detach()

    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    with (OUT / "train.jsonl").open("w") as f:
        for step, batch in enumerate(loader, 1):
            assert [row[0] for row in batch] == names[(step - 1) * 8 : step * 8]
            batch.sort(key=lambda r: len(r[1]) + len(r[2]))
            total = sum(len(r[2]) for r in batch)
            lr = (
                1.0e-5
                * min(step / 31, 1.0)
                * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, step - 31) / 594)))
            )
            opt.param_groups[0]["lr"] = lr
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    loss = sum(backward(batch[a : a + micro], total) for a in range(0, 8, micro))
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro > 1:
                        micro = 1
                    elif not gc:
                        gc = True
                        net.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    else:
                        raise
                print("OOM_RETRY", step, micro, gc, flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if step == 1:
                grads = {k: v.grad.norm().item() for k, v in params.items() if v.grad is not None}
                dump(OUT / "gradients.json", grads)
                assert len(grads) == len(params), [n for n in params if n not in grads][:8]
                assert all(
                    any(group in name and val > 0 for name, val in grads.items())
                    for group in ["visual.blocks", "visual.merger", "language_model.layers"]
                )
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            rec = dict(
                step=step,
                loss=loss.item(),
                lr=lr,
                tokens=total,
                micro=micro,
                gc=gc,
                seconds=round(time.perf_counter() - t, 2),
                grad=norm.item(),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            )
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            if step in (1, 2, 3, 4, 5, 10) or step % 20 == 0:
                print(
                    "STEP", step, round(rec["loss"], 4), rec["seconds"], rec["peak_mib"], flush=True
                )
    assert step == 625
    opt.zero_grad(set_to_none=True)
    state = {k: v.detach().bfloat16().cpu().contiguous() for k, v in params.items()}
    path = OUT / "full.safetensors"
    save_file(
        state, str(path), metadata={"format": "pt", "storage": "bfloat16, unique named parameters"}
    )
    dump(
        OUT / "finished.json",
        dict(
            sha256=sha(path),
            step=step,
            params=cfg["params"],
            seconds=rec["seconds"],
            peak=rec["peak_mib"],
        ),
    )
    print("TRAIN_OK", now(), flush=True)


def restore(net, folder):
    path = folder / "full.safetensors"
    assert sha(path) == read(folder / "finished.json")["sha256"]
    weights = load_file(str(path))
    pars = dict(net.named_parameters())
    assert set(weights) == set(pars)
    with torch.no_grad():
        for k, p in pars.items():
            p.copy_(weights[k])
    net.tie_weights()


@torch.inference_mode()
def evaluate(proc, full):
    proc.tokenizer.padding_side = "left"
    net = build(torch.bfloat16)
    if full:
        restore(net, OUT)
    net.eval().cuda()
    tag = "small_full" if full else "small_orig"
    for part in ["dev", "test"]:
        dest = Y / "results" / f"{tag}_{part}.jsonl"
        ns = sorted(n for n, v in read(Y / "split.json").items() if v == part)
        done = set()
        if dest.exists():
            done = {x["name"] for x in map(json.loads, dest.read_text().splitlines())}
        subset = [dict(name=n) for n in ns if n not in done]
        t = time.perf_counter()
        print("EVAL", tag, part, now(), len(subset), flush=True)
        with dest.open("a", encoding="utf8") as f:
            for names, sizes, batch in Photos(proc, subset).loader(
                int(os.environ.get("Q_EVAL_BS", "20"))
            ):
                x = {
                    k: v.to("cuda", dtype=torch.bfloat16) if k == "pixel_values" else v.cuda()
                    for k, v in batch.items()
                }
                y = net.generate(
                    **x,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=LIMIT,
                    use_cache=True,
                    pad_token_id=proc.tokenizer.pad_token_id,
                    eos_token_id=proc.tokenizer.eos_token_id,
                )
                for name, wh, seq in zip(
                    names, sizes, y[:, x["input_ids"].shape[1] :].cpu(), strict=True
                ):
                    seq = seq[seq.ne(proc.tokenizer.pad_token_id)]
                    text = proc.tokenizer.decode(seq, skip_special_tokens=True)
                    rec = dict(
                        name=name,
                        wh=wh,
                        raw=text,
                        output_len=len(seq),
                        status="ok",
                        boxes=[],
                        canvas=canvas(*wh),
                    )
                    try:
                        if proc.tokenizer.eos_token_id not in seq:
                            raise ValueError("length")
                        rec["boxes"], bad = parse(text, (0, 0, *wh), (1000, 1000))
                        if bad:
                            rec.update(
                                status="partial" if rec["boxes"] else "invalid", rejected=len(bad)
                            )
                    except (TypeError, ValueError, IndexError, OverflowError, AttributeError) as e:
                        rec.update(status="invalid", why=str(e)[:90])
                    f.write(json.dumps(rec) + "\n")
                    done.add(name)
                f.flush()
                print(
                    tag,
                    part,
                    len(done),
                    "new",
                    y.shape[-1] - x["input_ids"].shape[-1],
                    "elapsed",
                    round(time.perf_counter() - t, 2),
                    flush=True,
                )
        assert done == set(ns) and len(dest.read_text().splitlines()) == len(ns)
        print("SCORED_READY", tag, part, sha(dest))


if __name__ == "__main__":
    verify_ops()
    proc = AutoProcessor.from_pretrained(M, local_files_only=True)
    if sys.argv[1] == "train":
        train(proc)
    else:
        evaluate(proc, sys.argv[1] == "full")
