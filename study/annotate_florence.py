"""Run the published or locally tuned Florence-2 <OD> checkpoint on a user's own image folder.
Use a new output folder. No remote service or Qwen checkpoint is required.
"""

from pathlib import Path
import os, sys, hashlib, json, re

HERE = Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from safetensors import safe_open
from labeler import validate_detections
from sft.ground import CATEGORIES


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(tag, full, device):
    torch.set_num_threads(5)
    folder = HERE / "models" / tag
    expected = json.loads((HERE / "weights.json").read_bytes())[tag]
    for n, d in expected.items():
        if sha(folder / n) != d["sha256"]:
            raise ValueError("Source mismatch: " + n)
    proc = AutoProcessor.from_pretrained(
        folder, local_files_only=True, use_fast=False, trust_remote_code=False
    )
    model = Florence2ForConditionalGeneration.from_pretrained(
        folder, dtype=torch.float32, local_files_only=True, use_safetensors=True
    )
    if full:
        loc = HERE / "ckpt" / tag
        if (
            sha(loc / "full.safetensors")
            != json.loads((loc / "finished.json").read_bytes())["sha256"]
        ):
            raise ValueError("Wrong weights")
        with safe_open(loc / "full.safetensors", framework="pt") as state, torch.no_grad():
            pars = dict(model.named_parameters())
            assert set(pars) == set(state.keys())
            for n, v in pars.items():
                v.copy_(state.get_tensor(n))
        model.tie_weights()
    return proc, model.eval()


def parse_caption(proc, raw, wh):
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


from labeler import (
    IMAGE_SUFFIXES,
    Detection,
    to_yolo_line,
    _json_bytes,
    _review_bytes,
    _atomic_write,
    _check_output_collisions,
)
import argparse
from pathlib import Path
from collections import Counter


def read_inputs(src, dst):
    if not src.is_dir() or dst.is_relative_to(src):
        raise ValueError("Choose a source folder and a separate output folder")
    paths = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths or not all(x.resolve().is_relative_to(src) for x in paths):
        raise ValueError("Empty source or input outside source")
    _check_output_collisions(paths, src)
    return paths


def save(im, raw, seq_len, data, folder, rel, tag, full):
    def write(kind, ext, content):
        _atomic_write(folder / kind / rel.with_suffix(ext), content)

    ds = [Detection(CATEGORIES.index(b[0]), b[0], tuple(b[1:])) for b in data["boxes"]]
    info = dict(
        image=rel.as_posix(),
        width=im.width,
        height=im.height,
        model="Florence-2-" + tag + "-ft",
        project_finetuned=full,
        task="<OD>",
        needs_human_review=True,
        generated_tokens=seq_len,
        raw=raw,
        **data
    )
    if data["status"] == "invalid":
        write("errors", ".json", _json_bytes(info))
        return "invalid"
    txt = "".join(to_yolo_line(a, im.width, im.height) + "\n" for a in ds)
    write("labels", ".txt", txt.encode())
    write("review", ".jpg", _review_bytes(im, ds))
    write("candidates", ".json", _json_bytes(info))
    return data["status"]


@torch.inference_mode()
def main(src, dst, device="cpu", tag="base", full=False):
    src, dst = src.resolve(), dst.resolve()
    paths = read_inputs(src, dst)
    if dst.exists():
        raise ValueError("Use a new output directory")
    proc, net = load(tag, full, device)
    net.to(device)
    dst.mkdir(exist_ok=False, parents=True)
    (dst / "classes.txt").write_text("\n".join(CATEGORIES) + "\n")
    counts = Counter()
    for j in range(0, len(paths), 3):
        images = []
        keys = []
        for f in paths[j : j + 3]:
            rel = f.relative_to(src)
            try:
                with Image.open(f) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
                keys.append(rel)
            except OSError as ex:
                _atomic_write(
                    dst / "errors" / rel.with_suffix(".json"),
                    _json_bytes(dict(image=rel.as_posix(), error=str(ex))),
                )
                counts["invalid"] += 1
        if not images:
            continue
        inputs = proc(
            images=images, text=["<OD>"] * len(images), padding=True, return_tensors="pt"
        ).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            ids = net.generate(**inputs, max_new_tokens=768, num_beams=3, do_sample=False)
        for name, im, seq in zip(keys, images, ids.cpu(), strict=True):
            seq = seq[seq != net.config.text_config.pad_token_id]
            txt = proc.batch_decode(seq.unsqueeze(0), skip_special_tokens=False)[0]
            pred = (
                parse_caption(proc, txt, im.size)
                if len(seq) < 769
                else dict(status="invalid", boxes=[], why="reached cap")
            )
            counts[save(im, txt, len(seq) - 1, pred, dst, name, tag, full)] += 1
        print("processed", sum(counts.values()), "of", len(paths), flush=True)
    _atomic_write(dst / "summary.json", _json_bytes(dict(counts)))
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--model", choices=["base", "large"], default="base")
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    result = main(args.input_dir, args.output_dir, args.device, args.model, args.full)
    print(result)
    raise SystemExit(int(bool(result["invalid"])))
