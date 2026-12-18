"""Materialize candidates without consulting evaluation annotations, then build a separate offline viewer."""

from .score import *
import numpy as np
from zipfile import ZipFile
import math
import os, sys


def export():
    cfg = read("frozen.json")
    # Export uses filenames, predictions, image dimensions and thresholds only.
    raw = {}
    for k in ["base", "native", "detect"]:
        raw[k] = {
            r["name"]: r for r in map(json.loads, (P / f"{k}_test.jsonl").read_text().splitlines())
        }
    names = sorted(raw["native"])
    assert len(names) == 1000 and all(sorted(v) == names for v in raw.values())
    records = []
    queue = []
    target = P / "candidates"
    for k in ("native", "hybrid", "detector"):
        (target / k / "labels").mkdir(exist_ok=True, parents=True)
        (target / k / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf8")
    for n in names:
        q = raw["native"][n]
        det = raw["detect"][n]
        assert det["wh"] == q["wh"]
        w, h = q["wh"]
        boxes = q["boxes"]
        matches = match(boxes, det["boxes"])
        paired = {j for i, j, v in matches}
        proposals = [a + [i in paired] for i, a in enumerate(det["boxes"])]
        f = choose(proposals, "hybrid", cfg)
        single = choose(proposals, "detector", cfg)
        missed = sum(not any(iou(a, b) >= 0.5 for b in f) for a in single)
        unmatched = sum(not any(iou(a, b) >= 0.5 for b in f) for a in boxes)
        unconfirmed = sum(not a[6] for a in f)
        reasons = []
        if q["status"] == "invalid":
            reasons.append("千问输出不可用")
        if q["status"] == "partial":
            reasons.append("千问部分框被拒")
        if missed:
            reasons.append("检测器有额外候选")
        if unmatched:
            reasons.append("千问有额外候选")
        if unconfirmed:
            reasons.append("存在单模型高分框")
        if not f:
            reasons.append("空候选待确认")
        if any((x[3] - x[1]) * (x[4] - x[2]) < 1024 for x in f):
            reasons.append("含小框")
        tier = 1 if q["status"] == "invalid" or missed or unmatched else (2 if reasons else 3)
        queue.append(
            dict(
                priority=tier,
                image=n,
                review="、".join(reasons) or "常规复核",
                qwen_status=q["status"],
                qwen=len(boxes),
                detector=len(single),
                hybrid=len(f),
                extra_detector=missed,
                extra_qwen=unmatched,
                unconfirmed=unconfirmed,
            )
        )
        record = dict(
            image=n,
            size=[w, h],
            needs_human_review=True,
            reasons=reasons,
            priority=tier,
            qwen_status=q["status"],
            native=boxes,
            hybrid=f,
            detector=single,
            matched_query_detection=matches,
        )
        records.append(record)
        for k, a in [("native", boxes), ("hybrid", f), ("detector", single)]:
            path = target / k / "labels" / Path(n).with_suffix(".txt")
            if k == "native" and q["status"] == "invalid":
                assert not path.exists()
                continue
            lines = []
            for cls, x1, y1, x2, y2, *_ in a:
                assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
                line = f"{CLASSES.index(cls)} {(x1+x2)/(2*w):.6f} {(y1+y2)/(2*h):.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n"
                lines.append(line)
            path.write_text("".join(lines), encoding="utf8")
            assert path.read_text(encoding="utf8").splitlines() == [line.strip() for line in lines]
    table(
        "review.csv",
        sorted(
            queue, key=lambda r: (r["priority"], -r["extra_detector"] - r["extra_qwen"], r["image"])
        ),
    )
    (target / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf8"
    )
    folder = P / "images"
    folder.mkdir(exist_ok=True)
    assert digest("photos.zip") == (P / "photos.sha256").read_text().split()[0]
    with ZipFile(P / "photos.zip") as z:
        for n in names:
            assert Path(n).name == n
            dest = folder / n
            if not dest.exists():
                dest.write_bytes(z.read(n))
            else:
                assert dest.read_bytes() == z.read(n)
    return {v["image"]: v for v in queue}


def paired(rows):
    # Per-photo paired resampling. The threshold remains fixed in every draw.
    def get(m):
        counts = []
        for r in rows:
            tp = len(match(r[m], r["truth"]))
            counts.append([tp, len(r[m]), len(r["truth"])])
        return np.array(counts)

    a = {k: get(k) for k in METHODS}
    seq = np.random.default_rng(1218)
    pairs = [("hybrid", "detector"), ("native", "base"), ("hybrid", "native")]
    results = collections.defaultdict(list)

    def prf(mat):
        tp, npred, ng = mat.T
        return np.stack(
            (tp / np.maximum(1, npred), tp / np.maximum(1, ng), 2 * tp / np.maximum(1, npred + ng)),
            axis=-1,
        )

    for _ in range(50):
        w = seq.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=100)
        s = {k: prf(w @ v) for k, v in a.items()}
        for u, v in pairs:
            results[(u, v)].append(s[u] - s[v])
    stats = []
    for u, v in pairs:
        boot = np.concatenate(results[(u, v)])
        delta = prf(a[u].sum(0)) - prf(a[v].sum(0))
        for j, k in enumerate(["precision", "recall", "f1"]):
            lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
            stats.append(dict(A=u, B=v, metric=k, difference=delta[j], low=lo, high=hi))
    table("paired.csv", stats)
    return stats


def run():
    review = export()
    rows = load("test")
    cfg = read("frozen.json")
    install(rows, cfg)
    records = {
        r["image"]: r
        for r in map(
            json.loads, (P / "candidates/records.jsonl").read_text(encoding="utf8").splitlines()
        )
    }
    demo = []
    errors = []
    outs = read("test_metrics.json")
    pairs = paired(rows)
    for r in rows:
        n = r["name"]
        b = r["records"]["base"]
        q = r["records"]["native"]
        for k in ["native", "hybrid", "detector"]:
            assert records[n][k] == r[k]
        item = dict(
            id=n,
            w=r["width"],
            h=r["height"],
            gt=r["truth"],
            state=[b["status"], q["status"]],
            why=review[n]["review"],
            tier=review[n]["priority"],
            m={},
        )
        for k in METHODS:
            pred = r[k]
            ma = match(pred, r["truth"])
            tp = len(ma)
            fp = len(pred) - tp
            fn = len(r["truth"]) - tp
            item["m"][k] = dict(p=pred, pairs=ma, fp=fp, fn=fn, tp=tp)
            errors.append(
                dict(
                    image=n,
                    method=k,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    negative=int(not r["truth"]),
                    split=r["stratum"],
                )
            )
        demo.append(item)
    for result in outs[:5]:
        for k in ("tp", "fp", "fn"):
            assert sum(a[k] for a in errors if a["method"] == result["method"]) == result[k]
    table("per_image.csv", errors)
    summary = dict(metrics=outs[:25], frames=demo, paired=pairs)
    (P / "viewer_data.js").write_text(
        "const DATA="
        + json.dumps(summary, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + ";\n",
        encoding="utf8",
    )
    print(
        "YOLO_OK", len(demo), collections.Counter(a["priority"] for a in review.values()), pairs[:3]
    )


if __name__ == "__main__":
    run()
