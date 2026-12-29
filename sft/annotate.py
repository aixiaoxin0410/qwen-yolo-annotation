"""Four-class Qwen-only annotation for a user's own folder, with optional crop and agreement passes."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from collections import Counter
import json

import labeler as L
from .ground import CATEGORIES
from .predict import infer
from .merge_views import merge
from .review_policy import agree

POLICY = {"nms": 0.25, "edge": 3, "max_area": 1.0}


def predict(image, name, mode, model):
    if mode not in ("std", "high", "tile", "agree"):
        raise ValueError("unknown view mode")
    views = []

    def request(view, k=0):
        v = infer(name, model, view, k, 2048, image=image)
        if v["status"] == "error":
            raise RuntimeError(v.get("error", "missing prediction"))
        views.append(dict(v, view=view))
        return v

    if mode in ("std", "high"):
        result = request(mode)
    else:
        g = request("std")
        hi = request("high") if mode == "agree" else None
        local = [request("tile", i) for i in range(4)]
        result = merge(g, local, POLICY) if hi is None else agree(g, hi, local, POLICY)
    return result, views


def write_image(path, src, dest, mode, model):
    rel = path.relative_to(src)
    name = rel.as_posix()

    def save(kind, suffix, data):
        L._atomic_write(dest / kind / rel.with_suffix(suffix), data)

    rec = dict(image=name, method=mode, model=model, needs_human_review=True)
    try:
        im = L.load_image(path)
        rec["input_content_sha256"] = L.image_content_hash(im)
        rec["image_size"] = dict(width=im.width, height=im.height)
        result, views = predict(im, name, mode, model)
        rec.update(views=views, status=result["status"])
        if result["status"] == "invalid":
            raise ValueError("unusable generation or view failure without surviving boxes")
        detections = []
        for item in result["boxes"]:
            label, x1, y1, x2, y2 = item
            if not (0 <= x1 < x2 <= im.width and 0 <= y1 < y2 <= im.height):
                raise ValueError("invalid output geometry")
            detections.append(L.Detection(CATEGORIES.index(label), label, (x1, y1, x2, y2)))
        rec["detections"] = [
            dict(**asdict(b), view=v)
            for b, v in zip(
                detections, result.get("source", ["full"] * len(detections)), strict=True
            )
        ]
        labels = "".join(L.to_yolo_line(b, *im.size) + "\n" for b in detections)
        save("review", ".jpg", L._review_bytes(im, detections))
        save("labels", ".txt", labels.encode())
        save("candidates", ".json", L._json_bytes(rec))
        return rec["status"]
    except (ValueError, ArithmeticError, OSError, KeyError, RuntimeError, TypeError) as error:
        rec["error"] = str(error)
        save("errors", ".json", L._json_bytes(rec))
        return "failed"


def run(root, output, mode="std", model="lora", workers=8):
    src, dest = Path(root).resolve(), Path(output).resolve()
    if not src.is_dir() or dest.is_relative_to(src) or workers < 1:
        raise ValueError("choose an existing source and a new separate output directory")
    files = sorted(
        p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in L.IMAGE_SUFFIXES
    )
    if not files or any(not f.resolve().is_relative_to(src) for f in files):
        raise ValueError("empty input or outside source")
    L._check_output_collisions(files, src)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "classes.txt").write_text("\n".join(CATEGORIES) + "\n", encoding="utf8")
    with ThreadPoolExecutor(workers) as pool:
        counts = Counter(pool.map(lambda f: write_image(f, src, dest, mode, model), files))
    (dest / "summary.json").write_bytes(
        L._json_bytes(
            dict(
                mode=mode, model=model, counts=dict(counts), needs_human_review=True, policy=POLICY
            )
        )
    )
    return counts


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("--input-dir", required=True)
    a.add_argument("--output-dir", required=True)
    a.add_argument("--mode", choices=["std", "high", "tile", "agree"], default="std")
    a.add_argument("--model", default="lora")
    a.add_argument("--workers", type=int, default=8)
    x = a.parse_args()
    counts = run(x.input_dir, x.output_dir, x.mode, x.model, x.workers)
    print(json.dumps(dict(counts)))
    raise SystemExit(1 if counts["failed"] else 0)
