"""Recalculate 4-class COCO subset metrics without dropping failed images.
The detector is an independent reference. No reference label is used to decide any prediction.
"""

import numpy as np
from pathlib import Path
from collections import Counter
import csv, json, hashlib, sys, itertools
from benchmark.score import CLASSES, score, match, choose
from sft.merge_views import merge, read_predictions
from sft.review_policy import agree

P = Path(__file__).resolve().parent
O = P.parent / "sft"
A = P.parent / "benchmark"
NAMES = dict(
    base_orig="Florence Base 原版",
    base_full="Florence Base 全参",
    large_orig="Florence Large 原版",
    large_full="Florence Large 全参",
    prior="千问 2.5 原版",
    text="千问 2.5 语言 LoRA",
    joint="千问 2.5 联合 LoRA",
    text_agree="千问 2.5 语言六视图",
    joint_high="联合 LoRA 高清",
    joint_tile="联合 LoRA 分块",
    joint_agree="千问 2.5 联合六视图",
    small_orig="千问 3.5 原版",
    small_full="千问 3.5 全参",
    epoch1="千问 15k 第 1 轮",
    extra="千问 15k 第 2 轮",
    extra_high="千问 15k 高清",
    extra_tile="千问 15k 分块",
    extra_agree="千问 15k 六视图",
    detector="Faster R-CNN",
)
PAIRS = [
    ("base_full", "base_orig"),
    ("large_full", "large_orig"),
    ("large_orig", "base_orig"),
    ("large_orig", "detector"),
    ("large_full", "detector"),
    ("joint", "text"),
    ("joint_agree", "text_agree"),
    ("joint", "prior"),
    ("joint_agree", "detector"),
    ("small_full", "small_orig"),
    ("small_full", "joint"),
    ("small_full", "detector"),
    ("epoch1", "joint"),
    ("extra", "epoch1"),
    ("extra", "joint"),
    ("extra", "text"),
    ("extra", "detector"),
    ("extra_agree", "joint_agree"),
    ("extra_agree", "text_agree"),
    ("extra_agree", "detector"),
    ("extra_high", "extra"),
    ("extra_tile", "extra"),
]


def read(f):
    return json.loads(Path(f).read_bytes())


def save(f, d):
    Path(f).write_text(
        json.dumps(d, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf8"
    )


def table(f, records):
    with Path(f).open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def sha(p):
    with Path(p).open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def inputs(part):
    data = {v["name"]: v for v in read(A / "ground_truth.json") if v["split"] == part}
    assert len(data) == (100 if part == "dev" else 1000)
    for v in data.values():
        v["truth"] = [[g["label"], *g["box"]] for g in v["gt"]]
    return data


def group(folder, tag, part, names):
    items = read_predictions(folder / (tag + "_" + part + ".jsonl"))
    mult = 4 if tag.endswith("tile") else 1
    assert set(items) == {(n, j) for n in names for j in range(mult)}, tag
    if mult == 4:
        return {n: [items[n, j] for j in range(4)] for n in names}
    return {n: items[n, 0] for n in names}


def combine(folder, prefix, part, names):
    std, hi, tiles = [group(folder, prefix + "_" + v, part, names) for v in ("std", "high", "tile")]
    cfg = read(O / "tile_policy.json")
    wide = {n: merge(std[n], tiles[n], cfg) for n in names}
    votes = {n: agree(std[n], hi[n], tiles[n], cfg) for n in names}
    return std, hi, wide, votes


def load_outputs(part, names, stage="all"):
    cur = {}
    for code in ("base_orig", "base_full", "large_orig", "large_full"):
        cur[code] = group(P / "results", code, part, names)
    cur["prior"] = group(O / "results", "base_std", part, names)
    cur["text"], _, _, cur["text_agree"] = combine(O / "results", "lora", part, names)
    if stage in ("all", "joint", "small"):
        cur["joint"], cur["joint_high"], cur["joint_tile"], cur["joint_agree"] = combine(
            P / "results", "joint", part, names
        )
    if stage in ("small", "all"):
        for tag in ["small_orig", "small_full"]:
            cur[tag] = group(P / "results", tag, part, names)
    if stage == "all":
        cur["epoch1"] = group(P / "results", "epoch1_std", part, names)
        cur["extra"], cur["extra_high"], cur["extra_tile"], cur["extra_agree"] = combine(
            P / "results", "extra", part, names
        )
    prior = read(A / "frozen.json")
    cur["detector"] = {}
    with (A / f"detect_{part}.jsonl").open(encoding="utf8") as f:
        for v in map(json.loads, f):
            cur["detector"][v["name"]] = dict(
                name=v["name"],
                status="ok",
                wh=v["wh"],
                boxes=[b[:5] for b in choose(v["boxes"], "detector", prior)],
            )
    return {k: cur[k] for k in NAMES if k in cur}


def summarize(meta, models):
    data = []
    frames = []
    for k, entries in models.items():
        assert entries.keys() == meta.keys()
        rows = []
        for n, v in entries.items():
            m = meta[n]
            w, h = v["wh"]
            assert v["name"] == n and [w, h] == [m["width"], m["height"]]
            for c, l, t, r, b in v["boxes"]:
                assert c in CLASSES and 0 <= l < r <= w and 0 <= t < b <= h
            assert v["status"] in ("ok", "partial", "invalid")
            rows.append(dict(m, native=v["boxes"], records={"native": v}))
        for t in (0.50, 0.75):
            for cl in (None, *CLASSES):
                s = score(rows, "native", t, cl)
                s["method"] = k
                data.append(s)
    for n, v in meta.items():
        row = dict(
            id=n,
            w=v["width"],
            h=v["height"],
            gt=v["truth"],
            areas=[b["area"] for b in v["gt"]],
            m={},
        )
        for k, entries in models.items():
            r = entries[n]
            boxes = r["boxes"]
            pairs = match(boxes, v["truth"])
            row["m"][k] = dict(
                p=boxes,
                pairs=pairs,
                tm=len(pairs),
                fp=len(boxes) - len(pairs),
                fn=len(v["truth"]) - len(pairs),
                status=r["status"],
            )
        frames.append(row)
    for row in data:
        if row["iou"] == 0.5 and row["label"] == "all":
            for x, k in [("tp", "tm"), ("fp", "fp"), ("fn", "fn")]:
                assert sum(r["m"][row["method"]][k] for r in frames) == row[x]
    return data, frames


def paired(frames):
    n = len(frames)
    out = []
    for t in [0.5, 0.75]:
        stats = {}
        for k in frames[0]["m"]:
            v = np.array(
                [
                    [len(match(r["m"][k]["p"], r["gt"], t)), len(r["m"][k]["p"]), len(r["gt"])]
                    for r in frames
                ]
            )
            stats[k] = v

        def compute(x):
            hit, p, g = x.T
            return np.stack(
                (hit / np.maximum(1, p), hit / np.maximum(1, g), 2 * hit / np.maximum(1, p + g)),
                axis=-1,
            )

        tests = [(x, y) for x, y in PAIRS if x in stats and y in stats]
        draws = {p: [] for p in tests}
        rnd = np.random.default_rng(1225)
        for _ in range(50):
            w = rnd.multinomial(n, [1 / n] * n, size=100)
            samples = {k: compute(w @ v) for k, v in stats.items()}
            for a, b in tests:
                draws[a, b].append(samples[a] - samples[b])
        for a, b in tests:
            raw = compute(stats[a].sum(0)) - compute(stats[b].sum(0))
            bounds = np.quantile(np.concatenate(draws[a, b]), [0.025, 0.975], axis=0)
            for j, metric in enumerate(["precision", "recall", "f1"]):
                out.append(
                    dict(
                        A=a,
                        B=b,
                        iou=t,
                        metric=metric,
                        delta=raw[j],
                        low=bounds[0, j],
                        high=bounds[1, j],
                    )
                )
    return out


def test(stage):
    records = {}
    for part in ("dev", "test"):
        meta = inputs(part)
        m = load_outputs(part, meta, stage)
        stats, frames = summarize(meta, m)
        for r in stats:
            if r["label"] == "all" and r["iou"] == 0.5:
                print(
                    part,
                    r["method"],
                    *[round(r[a] * 100, 2) for a in ("precision", "recall", "f1", "S_recall")],
                    r["invalid"],
                )
        ref = list(
            csv.DictReader((O / (part + ".csv")).read_text(encoding="utf-8-sig").splitlines())
        )
        for k, alias in [("text", "lora_std"), ("text_agree", "lora_agree"), ("prior", "base_std")]:
            row = next(v for v in ref if v["method"] == alias)
            new = next(v for v in stats if v["method"] == k)
            assert all(float(row[i]) == new[i] for i in ("tp", "fp", "fn", "f1", "invalid"))
        table(P / (part + "_metrics.csv"), stats)
        detail = [
            dict(
                image=r["id"],
                method=k,
                status=d["status"],
                gt=len(r["gt"]),
                tp=d["tm"],
                fp=d["fp"],
                fn=d["fn"],
            )
            for r in frames
            for k, d in r["m"].items()
        ]
        table(P / (part + "_image.csv"), detail)
        records[part] = dict(scores=stats, frames=frames, total=sum(len(v["gt"]) for v in frames))
    confidence = paired(records["test"]["frames"])
    table(P / "paired.csv", confidence)
    body = dict(parts=records, keys=list(m), names=NAMES, ci=confidence)
    (P / "cache/results.js").write_text(
        "const RUN="
        + json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + ";\n",
        encoding="utf8",
    )
    save(
        P / "summary.json",
        dict(
            stage=stage, dev=records["dev"]["scores"], test=records["test"]["scores"], ci=confidence
        ),
    )


if __name__ == "__main__":
    test(sys.argv[1] if len(sys.argv) > 1 else "all")
