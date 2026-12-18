"""Four-class second pass over a completed grounding run.

Read labels and image hashes from the first pass. A detector's boxes are the
only geometry exported. Grade support by a one-to-one match with Qwen.
"""

from pathlib import Path
import argparse
import hashlib
import json
import math

import labeler as api
from benchmark.score import CLASSES, choose, match


def merge(qwen, detector, low=0.4, high=0.9):
    if not 0 <= low <= high <= 1:
        raise ValueError("expected 0 <= low <= high <= 1")
    supported = {j for _, j, _ in match(qwen, detector, 0.5)}
    proposals = [box + [i in supported] for i, box in enumerate(detector)]
    return choose(proposals, "hybrid", {"low": low, "high": high})


def detect(image, net):
    import torch
    from torchvision.transforms.functional import to_tensor
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as W

    with torch.inference_mode():
        y = net([to_tensor(image).cuda()])[0]
    for i, b, score in zip(y["labels"].tolist(), y["boxes"].tolist(), y["scores"].tolist()):
        name = W.DEFAULT.meta["categories"][i]
        if name in CLASSES:
            yield [name, *b, score]


def checked(boxes, size):
    valid = []
    for name, x1, y1, x2, y2, score in boxes:
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("bad detector score")
        box = [x1, y1, x2, y2]
        parsed = dict(coordinate_system="pixels", objects=[dict(label=name, bbox=box)])
        if api.validate_detections(parsed, CLASSES, *size)[0]:
            valid.append([name, *box, score])
    return sorted(valid, key=lambda x: -x[-1])


def run(args):
    cfg = json.loads((args.qwen_dir / "run_config.json").read_bytes())
    if tuple(cfg["config"]["classes"]) != CLASSES:
        raise ValueError("class order must be person,bicycle,car,bus")
    if cfg["config"]["settings"].get("protocol") != "grounding-v1":
        raise ValueError("run labeler.py --protocol grounding first")
    root = args.input_dir.resolve()
    if args.output_dir.resolve().is_relative_to(root) or args.output_dir.resolve().is_relative_to(
        args.qwen_dir.resolve()
    ):
        raise ValueError("use an independent output folder")
    if args.weights:
        from benchmark.detect import detector

        net = detector(args.weights)
    else:
        saved = {}
        for row in map(json.loads, args.detections.read_text(encoding="utf8").splitlines()):
            if row["name"] in saved:
                raise ValueError("duplicate detector row")
            saved[row["name"]] = row
    args.output_dir.mkdir(parents=True, exist_ok=False)
    status = {"complete": 0, "needs_retry": 0}
    for key in cfg["input_images"]:
        rel = Path(key)
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not (root / rel).resolve().is_relative_to(root)
        ):
            raise ValueError("unexpected input path")
        try:
            im = api.load_image(root / rel)
            sha = api.image_content_hash(im)
            qfile = args.qwen_dir / "candidates" / rel.with_suffix(".json")
            qwen = []
            reasons = []
            if qfile.is_file():
                q = json.loads(qfile.read_bytes())
                meta = q["metadata"]
                if meta["config_fingerprint"] != cfg["config_fingerprint"] or q["image"] != key:
                    raise ValueError("stale first-pass prediction")
                if meta["input_content_sha256"] != sha:
                    original = meta.get("input_file_sha256")
                    dims = q["image_size"]
                    if (
                        not original
                        or hashlib.sha256((root / rel).read_bytes()).hexdigest() != original
                        or (dims["width"], dims["height"]) != im.size
                    ):
                        raise ValueError(
                            "changed image, or incompatible JPEG decoder for an older run"
                        )
                    reasons.append("same_file_different_decoder")
                parsed = api.parse_grounding(q["raw_model_output"], *im.size)
                good, bad = api.validate_detections(parsed, CLASSES, *im.size)
                qwen = [[d.label, *d.bbox_xyxy] for d in good]
                if bad:
                    reasons.append("rejected_qwen_boxes")
            else:
                reasons.append("missing_qwen_response")
            if args.weights:
                boxes = detect(im, net)
            else:
                row = saved[key]
                if row["wh"] != list(im.size) or row.get("sha256", sha) != sha:
                    raise ValueError("detector input mismatch")
                if "sha256" not in row:
                    reasons.append("detector_input_hash_unavailable")
                boxes = row["boxes"]
            detector_boxes = checked(boxes, im.size)
            fused = merge(qwen, detector_boxes, args.low, args.high)
            if not fused:
                reasons.append("empty_review_required")
            if any(not b[-1] for b in fused):
                reasons.append("detector_only_boxes")
            if len(match(qwen, fused)) < len(qwen):
                reasons.append("unconfirmed_qwen_boxes")
            if any(b[-1] >= 0.7 and not match([b], fused) for b in detector_boxes):
                reasons.append("additional_detector_boxes")
            ds = [api.Detection(CLASSES.index(b[0]), b[0], tuple(b[1:5])) for b in fused]
            labels = "".join(api.to_yolo_line(d, *im.size) + "\n" for d in ds)
            rec = dict(
                image=key,
                input_content_sha256=sha,
                needs_human_review=True,
                reasons=reasons,
                boxes=fused,
                low=args.low,
                high=args.high,
            )
            # No empty YOLO label on failed inference without surviving detections.
            if not qfile.is_file() and not fused:
                raise ValueError("missing Qwen result and no high-score detector candidate")
            for folder, suffix, data in [
                ("review", ".jpg", api._review_bytes(im, ds)),
                ("labels", ".txt", labels.encode()),
                ("candidates", ".json", api._json_bytes(rec)),
            ]:
                api._atomic_write(args.output_dir / folder / rel.with_suffix(suffix), data)
            status["complete"] += 1
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as e:
            status["needs_retry"] += 1
            api._atomic_write(
                args.output_dir / "errors" / rel.with_suffix(".json"),
                api._json_bytes(dict(image=key, error=str(e))),
            )
    api._atomic_write(args.output_dir / "classes.txt", ("\n".join(CLASSES) + "\n").encode())
    api._atomic_write(args.output_dir / "summary.json", api._json_bytes(status))
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("input-dir", "qwen-dir", "output-dir"):
        p.add_argument("--" + flag, type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--weights", type=Path)
    group.add_argument("--detections", type=Path)
    p.add_argument("--low", type=float, default=0.4)
    p.add_argument("--high", type=float, default=0.9)
    results = run(p.parse_args())
    print(results)
    raise SystemExit(1 if results["needs_retry"] else 0)
