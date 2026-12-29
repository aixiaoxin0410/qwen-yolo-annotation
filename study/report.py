"""Verify the published COCO aggregates and redraw the figure using only Python's stdlib."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
CHART = ROOT.parent / "assets" / "multiview_results.svg"
CLASSES = ("person", "bicycle", "car", "bus")
LABELS = (*CLASSES, "all")
OVERLAP = REF / "matched_targets.csv"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metrics(rows, images, targets):
    """Audit counts at all IoU thresholds, not just the rows shown on the homepage."""
    data = {}
    for row in rows:
        key = row["method"], float(row["iou"]), row["label"]
        require(key not in data, f"Duplicate measurement: {key}")
        tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
        require(int(row["images"]) == images and min(tp, fp, fn) >= 0, f"Bad counts: {key}")
        for name, a, b in (
            ("precision", tp, tp + fp),
            ("recall", tp, tp + fn),
            ("f1", 2 * tp, 2 * tp + fp + fn),
        ):
            require(isclose(float(row[name]), a / max(1, b), abs_tol=1e-10), f"{name}: {key}")
        data[key] = row
    methods = {k[0] for k in data}
    expected = {(m, i, c) for m in methods for i in (0.5, 0.75) for c in LABELS}
    require(len(methods) == 19 and set(data) == expected, "Incomplete experiment grid")
    for m in methods:
        for i in (0.5, 0.75):
            total = data[m, i, "all"]
            require(int(total["tp"]) + int(total["fn"]) == targets, f"Target count: {m}")
            for k in ("tp", "fp", "fn"):
                n = sum(int(data[m, i, c][k]) for c in CLASSES)
                require(n == int(total[k]), f"Class totals: {m}, {k}")
    return data


def count_matches(frames):
    """Identify an object by its image and index in that image's ordered GT array."""
    counts = {c: dict(both=0, standard_only=0, six_only=0, neither=0) for c in LABELS}
    seen = set()
    for frame in frames:
        require(frame["id"] not in seen, "Duplicate image")
        seen.add(frame["id"])
        hits = []
        for name in ("extra", "extra_agree"):
            pairs = frame["m"][name]["pairs"]
            ids = {g for _, g, _ in pairs}
            require(
                len(ids) == len(pairs) and ids <= set(range(len(frame["gt"]))), "Invalid GT index"
            )
            hits.append(ids)
        for i, gt in enumerate(frame["gt"]):
            label = gt[0]
            require(label in CLASSES, "Unknown ground truth")
            key = ("neither", "six_only", "standard_only", "both")[
                2 * (i in hits[0]) + (i in hits[1])
            ]
            for k in (label, "all"):
                counts[k][key] += 1
    return [dict(label=c, **counts[c]) for c in LABELS]


def check_overlap(rows, data):
    require([r["label"] for r in rows] == list(LABELS), "Incorrect class list")
    keys = ("both", "standard_only", "six_only", "neither")
    for row in rows:
        c = row["label"]
        both, std, six, neither = (int(row[k]) for k in keys)
        require(min(both, std, six, neither) >= 0, "Negative count")
        for name, tp, fn in (
            ("extra", both + std, six + neither),
            ("extra_agree", both + six, std + neither),
        ):
            expected = data[name, 0.5, c]
            require((tp, fn) == (int(expected["tp"]), int(expected["fn"])), f"Overlap: {c}")
    for k in keys:
        require(sum(int(r[k]) for r in rows[:-1]) == int(rows[-1][k]), f"Overlap total: {k}")


def recount(path):
    # Read the JSON literal emitted by study.compare, never execute JavaScript.
    s = path.read_text(encoding="utf-8").strip()
    require(s.startswith("const RUN=") and s.endswith(";"), "Expected study.compare output")
    frames = json.loads(s[len("const RUN=") : -1])["parts"]["test"]["frames"]
    require(len(frames) == 1000, "Expected all 1,000 evaluation images")
    return count_matches(frames)


def render(data, overlap):
    methods = [
        ("prior", "原始权重", "标准整图"),
        ("epoch1", "第 1 轮", "标准整图"),
        ("extra", "第 2 轮", "标准整图"),
        ("extra_high", "第 2 轮", "高清整图"),
        ("extra_tile", "第 2 轮", "整图加分块"),
        ("extra_agree", "第 2 轮", "六视图筛选"),
    ]
    ink, muted, teal = "#113549", "#47657a", "#007565"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="540" viewBox="0 0 1080 540" role="img" aria-labelledby="title description">',
        '<title id="title">Qwen2.5-VL-3B 四类候选框评估</title>',
        '<desc id="description">以完整的零到百分之百刻度绘制 F1。各行同时给出精确率、召回率、误框数和漏框数。</desc>',
        '<rect width="1080" height="540" rx="18" fill="#f7fafc"/>',
        """<g font-family="Arial, 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif">""",
    ]

    def text(x, y, label, size=18, color=ink, bold=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" '
            f'text-anchor="{align}">{escape(str(label))}</text>'
        )

    text(30, 45, "同一批评估图，训练和筛选各改变了什么？", 27, bold=True)
    text(
        30,
        80,
        "Qwen2.5-VL-3B　　训练 15,000 张　　评估 1,000 张　　真值 3,774 个　　IoU ≥ 0.50",
        19,
        muted,
    )
    for x, label in [
        (30, "权重"),
        (151, "视图"),
        (310, "F1　 0 至 100%"),
        (711, "精确率"),
        (840, "召回率"),
        (946, "误框"),
        (1044, "漏框"),
    ]:
        text(x, 126, label, 17, muted, True, "end" if x > 600 else "start")
    for idx, (k, model, mode) in enumerate(methods):
        r = data[k, 0.5, "all"]
        y = 168 + 49 * idx
        highlight = k in ("extra", "extra_agree")
        color = teal if highlight else ink
        if highlight:
            svg.append(f'<rect x="16" y="{y-29}" width="1048" height="45" rx="7" fill="#e0f4ee"/>')
        text(30, y, model, 18, color)
        text(151, y, mode, 18, color, highlight)
        svg.append(f'<rect x="310" y="{y-14}" width="208" height="13" rx="5" fill="#dae4ec"/>')
        svg.append(
            f'<rect x="310" y="{y-14}" width="{208*float(r["f1"]):.3f}" height="13" rx="5" fill="{teal if highlight else "#6384a1"}"/>'
        )
        for x, key in [(607, "f1"), (711, "precision"), (840, "recall"), (946, "fp"), (1044, "fn")]:
            v = f"{int(r[key]):,}" if key in ("fp", "fn") else f"{float(r[key]):.2%}"
            text(x, y, v, 18, color, key == "f1" or highlight, "end")
    delta = int(data["extra", 0.5, "all"]["fp"]) - int(data["extra_agree", 0.5, "all"]["fp"])
    text(
        30,
        475,
        f"第 2 轮从标准整图切换到六视图，每图从 1 次生成增至 6 次，少了 {delta} 个误框。",
        19,
        teal,
        True,
    )
    text(
        30,
        510,
        f"两种方式共同找到 {int(overlap['both']):,} 个目标。六视图新找回 {overlap['six_only']} 个，也漏掉了原先找到的 {overlap['standard_only']} 个。",
        18,
        muted,
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="verify checked-in results without writing files"
    )
    mode.add_argument("--write", action="store_true", help="rebuild the chart from reference CSVs")
    ap.add_argument(
        "--frames", type=Path, help="recount identities from local study/cache/results.js"
    )
    args = ap.parse_args()
    test = metrics(read(REF / "test_metrics.csv"), 1000, 3774)
    dev = metrics(read(REF / "dev_metrics.csv"), 100, 391)
    require(set(dev) == set(test), "Different dev and test methods")
    paired = read(REF / "paired.csv")
    require(len(paired) == 132, "Expected 22 comparisons for three metrics and two thresholds")
    for r in paired:

        def score(name):
            return float(test[r[name], float(r["iou"]), "all"][r["metric"]])

        require(isclose(score("A") - score("B"), float(r["delta"]), abs_tol=1e-10), "Paired delta")
    rows = read(OVERLAP)
    check_overlap(rows, test)
    if args.frames:
        calculated = recount(args.frames)
        check_overlap(calculated, test)
        require(
            rows == [{k: str(v) for k, v in r.items()} for r in calculated],
            "Recount differs from reference",
        )
        print("Matched-target recount OK")
    svg = render(test, rows[-1])
    if args.write:
        CHART.write_text(svg, encoding="utf-8", newline="\n")
    else:
        require(
            CHART.read_text(encoding="utf-8") == svg,
            "Chart is stale. Run python -m study.report --write",
        )
    print("Verified 380 metric rows, 132 paired deltas and matching totals for each class.")


if __name__ == "__main__":
    main()
