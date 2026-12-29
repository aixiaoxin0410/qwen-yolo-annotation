"""Two epoch SFT with deterministic multi-scale image and crop training for image-to-JSON grounding. Never reads held-out answers or any detector."""

import os, sys, time, hashlib, json, math, random, zipfile, io
from pathlib import Path
from PIL import Image, ImageOps
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parent
from sft.ground import PROMPT, picture, CATEGORIES

M = ROOT.parent / "models/Qwen2.5-VL-3B-Instruct"
O = ROOT.parent / "sft"
D = ROOT / "ckpt/extra"
D.mkdir(exist_ok=True)
seed = 42
G = 8
PEAK_LR = 1e-4
MAX_STEPS = 3750
MODEL_SHA = [
    "41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8",
    "365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4",
]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(p, r):
    f = p.with_suffix(".partial")
    f.write_text(json.dumps(r, indent=1))
    f.replace(p)


def make_target(row, canvas):
    w, h = row["wh"]
    W, H = canvas
    items = []
    for label, x, y, r, b in row["boxes"]:
        assert label in CATEGORIES
        xx = min(W - 1, round(x * W / w))
        yy = min(H - 1, round(y * H / h))
        rr = min(W, max(xx + 1, round(r * W / w)))
        bb = min(H, max(yy + 1, round(b * H / h)))
        assert 0 <= xx < rr <= W and 0 <= yy < bb <= H
        items.append(dict(bbox_2d=[xx, yy, rr, bb], label=label))
    return json.dumps(items, separators=(",", ":"))


class TrainingRows(Dataset):
    def __init__(self, rows, proc):
        self.rows = rows
        self.proc = proc
        self.z = None
        self.prompt = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        assert self.prompt.endswith("assistant\n") and self.prompt.count("<|image_pad|>") == 1
        print("PROMPT", repr(self.prompt))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.z is None:
            self.z = [
                zipfile.ZipFile(O / "train_photos.zip"),
                zipfile.ZipFile(ROOT / "extra_photos.zip"),
            ]
        r = self.rows[i]
        im = ImageOps.exif_transpose(
            Image.open(io.BytesIO(self.z[r["archive"]].read(r["name"])))
        ).convert("RGB")
        assert list(im.size) == r["original"]
        im = im.crop(r["crop"]).resize(tuple(r["canvas"]), Image.Resampling.LANCZOS)
        assert max(im.size) > 0
        prompt = self.proc(images=[im], text=[self.prompt], return_tensors="pt", padding=False)
        assert prompt["image_grid_thw"][0].tolist() == [1, im.height // 14, im.width // 14]
        target = make_target(r, im.size)
        answer = self.proc.tokenizer(
            target + "<|im_end|>", add_special_tokens=False, return_tensors="pt"
        ).input_ids[0]
        assert answer[-1].item() == self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        return i, prompt.input_ids[0], answer, prompt.pixel_values.bfloat16(), prompt.image_grid_thw


def collect(batch):
    return batch


def pack(batch, pad):
    lens = [len(a) + len(b) for _, a, b, _, _ in batch]
    ids = torch.full((len(batch), max(lens)), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    idx = []
    pos = []
    labels = []
    for j, (_, a, b, _, _) in enumerate(batch):
        ids[j, : lens[j]] = torch.cat([a, b])
        mask[j, : lens[j]] = 1
        # Only hidden states that predict assistant JSON or the final stop token.
        idx.extend([j] * len(b))
        pos.extend(range(len(a) - 1, lens[j] - 1))
        labels.append(b)
    assert max(lens) < 4096
    return (
        dict(
            input_ids=ids.cuda(),
            attention_mask=mask.cuda(),
            pixel_values=torch.cat([r[3] for r in batch]).cuda(non_blocking=True),
            image_grid_thw=torch.cat([r[4] for r in batch]).cuda(),
        ),
        torch.tensor(idx, device="cuda"),
        torch.tensor(pos, device="cuda"),
        torch.cat(labels).cuda(),
    )


def save_adapter(net, step):
    path = D / f"step{step:04d}"
    net.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    h = sha(path / "adapter_model.safetensors")
    save_json(path / "verified.json", dict(step=step, sha=h))
    print("SAVED", step, h, flush=True)


def train():
    os.chdir(ROOT)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("high")
    start = time.monotonic()
    rows = json.loads((ROOT / "plans/augmented.json").read_bytes())
    names = {r["name"] for r in rows}
    assert (
        len(names) == 15000
        and len(rows) == G * MAX_STEPS
        and not names.intersection(json.loads((ROOT / "split.json").read_bytes()))
    )
    assert (
        sha(ROOT / "plans/augmented.json")
        == "ea26073b516a2f16d440d83f752a60aa7b4351429f56578b695a433bc89966a8"
    )
    assert [sha(f) for f in sorted(M.glob("model-0*.safetensors"))] == MODEL_SHA
    proc = AutoProcessor.from_pretrained(
        M, local_files_only=True, use_fast=False, max_pixels=1003520
    )
    data = TrainingRows(rows, proc)
    assert proc.tokenizer.pad_token_id is not None
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        M, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    backbone.config.use_cache = False
    cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=r".*(?:language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)|visual\.blocks\.(28|29|30|31)\.attn\.(qkv|proj)|visual\.merger\.mlp\.(0|2))",
        bias="none",
    )
    net = get_peft_model(backbone, cfg)
    base = net.get_base_model()
    net.train()
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    assert len(params) == 308 and all("lora_" in k for k in params)
    n = sum(v.numel() for v in params.values())
    print(
        "TRAINABLE",
        n,
        "total",
        sum(p.numel() for p in net.parameters()),
        "load",
        round(time.monotonic() - start, 1),
    )
    opt = torch.optim.AdamW(params.values(), lr=PEAK_LR, weight_decay=0.01, fused=True)
    order = []
    for ep in (0, 1):
        ids = list(range(ep * 15000, (ep + 1) * 15000))
        random.Random(seed + ep).shuffle(ids)
        order.extend(ids)

    def enable_gc():
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("GRADIENT_CHECKPOINTING_ON", flush=True)

    bs = int(os.environ.get("MICRO", "2"))
    gc = os.environ.get("GC", "0") == "1"
    if gc:
        enable_gc()
    resume = D / "resume.pt"
    first = 0
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(ck["adapters"][k])
        opt.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["cuda"])
        first = ck["step"]
        del ck
        if (D / "loss.jsonl").exists():
            past = [line for line in (D / "loss.jsonl").read_text().splitlines()[:first]]
            assert len(past) == first and json.loads(past[-1])["step"] == first
            (D / "loss.jsonl").write_text("".join(v + chr(10) for v in past))
        print("RESUME", first)
    assert bs in (1, 2, 4)
    save_json(
        D / "train_config.json",
        dict(
            seed=seed,
            rank=16,
            alpha=32,
            dropout=0.05,
            steps=MAX_STEPS,
            examples=len(names),
            epochs=2,
            presentations=len(rows),
            trainable=n,
            peak_lr=PEAK_LR,
            weight_decay=0.01,
            warmup=31,
            batch=G,
            micro=bs,
            gc=gc,
            base_sha=MODEL_SHA,
            train_sha=sha(ROOT / "plans/augmented.json"),
            code_sha=sha(ROOT / "expanded.py"),
        ),
    )
    save_json(D / "order.json", [rows[j]["name"] for j in order])
    assert all({rows[j]["name"] for j in order[z : z + 15000]} == names for z in (0, 15000))
    loader = DataLoader(
        data,
        batch_size=G,
        sampler=order[first * G :],
        collate_fn=collect,
        num_workers=3,
        pin_memory=True,
        prefetch_factor=2,
    )

    def loss_head(h, t):
        return F.cross_entropy(base.lm_head(h).float(), t, reduction="sum")

    def back(samples, total):
        inputs, ix, iy, labels = pack(samples, proc.tokenizer.pad_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states = base.model(**inputs, return_dict=True, use_cache=False).last_hidden_state
            hidden = states[ix, iy]
            loss = (
                sum(
                    checkpoint(loss_head, part, lab, use_reentrant=False)
                    for part, lab in zip(hidden.split(192), labels.split(192))
                )
                / total
            )
        loss.backward()
        return loss.detach()

    t0 = time.monotonic()
    with (D / "loss.jsonl").open("a") as log:
        for step, batch in enumerate(loader, first + 1):
            assert [a[0] for a in batch] == order[(step - 1) * G : step * G]
            batch.sort(key=lambda a: len(a[1]) + len(a[2]))
            num = sum(len(a[2]) for a in batch)
            lr = (
                PEAK_LR
                * min(step / 31, 1.0)
                * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, step - 31) / (MAX_STEPS - 31))))
            )
            opt.param_groups[0]["lr"] = lr
            bs = min(
                int(os.environ.get("MICRO", "2")),
                1 if len(batch[-1][1]) + len(batch[-1][2]) > 1380 else 2,
            )
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    cost = sum(back(batch[j : j + bs], num) for j in range(0, G, bs))
                    break
                except torch.cuda.OutOfMemoryError:
                    if bs == 1 and gc:
                        raise
                    if bs > 1:
                        bs //= 2
                    elif not gc:
                        enable_gc()
                        gc = True
                    print("RETRY_OOM", step, bs, gc)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            if step == first + 1:
                gradients = {
                    k: v.grad.float().norm().item() for k, v in params.items() if v.grad is not None
                }
                assert len(gradients) == len(params)
                assert all(
                    any(x in k and val > 0 for k, val in gradients.items())
                    for x in [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "visual.merger",
                        "visual.blocks.28",
                        "visual.blocks.31",
                    ]
                )
                save_json(D / f"gradients_{first}.json", gradients)
            norm = torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            dt = round(time.monotonic() - t0, 2)
            rec = dict(
                step=step,
                lr=lr,
                loss=float(cost),
                target_tokens=num,
                grad=float(norm),
                elapsed=dt,
                micro=bs,
                gc=gc,
                peak=round(torch.cuda.max_memory_allocated() / 2**20),
            )
            log.write(json.dumps(rec, allow_nan=False) + "\n")
            log.flush()
            if step in (1, 2, 5) or step % 10 == 0 or step == MAX_STEPS:
                print(
                    "STEP",
                    step,
                    "loss",
                    round(rec["loss"], 4),
                    "elapsed",
                    dt,
                    "peakMiB",
                    rec["peak"],
                    "remaining_s",
                    round(dt / (step - first) * (MAX_STEPS - step)),
                    flush=True,
                )
            if step in (1875, 3750):
                save_adapter(net, step)
            if step % 125 == 0 or step == 25:
                torch.save(
                    dict(
                        step=step,
                        adapters={k: v.detach().cpu() for k, v in params.items()},
                        optimizer=opt.state_dict(),
                        cuda=torch.cuda.get_rng_state(),
                    ),
                    D / "resume.tmp",
                )
                (D / "resume.tmp").replace(resume)
    assert (D / "step3750/verified.json").is_file()
    print("TRAIN_OK", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    train()
