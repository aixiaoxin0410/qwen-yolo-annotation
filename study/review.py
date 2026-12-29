"""Create review orders independently for each candidate set. Never use ground truth or a second model."""

from pathlib import Path
from collections import Counter
import argparse, json, csv

P = Path(__file__).resolve().parent


def cell(value):
    """Keep spreadsheet programs from treating image filenames as formulas."""
    return (
        "'" + value
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
        else value
    )


def priority(folder, expected=None):
    records = []
    for kind in ("candidates", "errors"):
        for f in sorted((folder / kind).rglob("*.json")):
            d = json.loads(f.read_bytes())
            status = "invalid" if kind == "errors" else d["status"]
            if kind == "errors":
                boxes = []
            elif "detections" in d:
                boxes = [x["bbox_xyxy"] for x in d["detections"]]
            else:
                boxes = [x[1:] for x in d["boxes"]]
            dims = d.get("image_size", d)
            w, h = dims.get("width"), dims.get("height")
            if boxes and not (w and h):
                raise ValueError(f"Missing image dimensions in {f}")
            small = sum((r - l) * (b - t) < 1024 for l, t, r, b in boxes)
            border = sum(min(l, t, w - r, h - b) <= 2 for l, t, r, b in boxes)
            reasons = []
            if status == "invalid":
                reasons.append("生成不可用")
            if status == "partial":
                reasons.append("部分框或视图无效")
            if not boxes:
                reasons.append("空候选需检查")
            if small:
                reasons.append("含小框")
            if border:
                reasons.append("出现边界框贴边")
            if len(boxes) >= 10:
                reasons.append("密集候选")
            rank = 1 if status != "ok" or len(boxes) >= 10 else (2 if reasons else 3)
            method = d.get("method", d.get("model", "unknown"))
            if d.get("project_finetuned"):
                method += "-full"
            records.append(
                dict(
                    priority=rank,
                    image=d["image"],
                    method=method,
                    status=status,
                    boxes=len(boxes),
                    small=small,
                    border=border,
                    review="、".join(reasons) or "常规复核",
                    candidate=f.relative_to(folder).as_posix(),
                )
            )
    if not records or len(records) != len(set(a["image"] for a in records)):
        raise ValueError("No predictions or duplicate image records")
    if expected is not None and len(records) != expected:
        raise ValueError("Incomplete export set")
    path = folder / "review_queue.csv"
    with path.open("w" if expected is not None else "x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        for row in sorted(
            records, key=lambda a: (a["priority"], -a["small"], -a["boxes"], a["image"])
        ):
            w.writerow({k: cell(v) for k, v in row.items()})
    return dict(Counter(a["priority"] for a in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        type=Path,
        help="A fresh sft.annotate or study.annotate_florence output directory",
    )
    args = parser.parse_args()
    if args.folder is not None:
        print("PRIORITIES", priority(args.folder))
        raise SystemExit(0)
    result = {
        f.name: priority(f, 1000)
        for f in (P / "exports").iterdir()
        if f.is_dir() and (f / "candidates").is_dir()
    }
    (P / "exports/queues.json").write_text(json.dumps(result, indent=1))
    print("QUEUES", len(result))
