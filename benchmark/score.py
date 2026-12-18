"""Freeze detector thresholds on dev. Score complete splits with a deterministic IoU match."""

from pathlib import Path
import json, csv, hashlib, collections, argparse

P = Path(__file__).resolve().parent
CLASSES = ("person", "bicycle", "car", "bus")
METHODS = ("base", "native", "detector", "hybrid", "agree")


def read(path):
    return json.loads((P / path).read_text(encoding="utf8"))


def dump(path, x):
    (P / path).write_text(
        json.dumps(x, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8"
    )


def table(path, rows):
    with (P / path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    with (P / path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def iou(a, b):
    if a[0] != b[0]:
        return 0.0
    inter = max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2]))
    den = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / den if den > 0 else 0.0


def match(pred, gt, thr=0.5):
    edges = [
        (-v, i, j) for i, a in enumerate(pred) for j, b in enumerate(gt) if (v := iou(a, b)) >= thr
    ]
    matches = []
    used_p = set()
    used_g = set()
    for neg, i, j in sorted(edges):
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, -neg))
    return matches


def load(part):
    meta = {r["name"]: r for r in read("ground_truth.json") if r["split"] == part}
    assert len(meta) == {"dev": 100, "test": 1000}[part]
    preds = {}
    for model in ["base", "native", "detect"]:
        d = {
            r["name"]: r
            for r in map(
                json.loads, (P / f"{model}_{part}.jsonl").read_text(encoding="utf8").splitlines()
            )
        }
        assert d.keys() == meta.keys()
        for n, r in d.items():
            assert r.get("status") != "error" and r["wh"] == [meta[n]["width"], meta[n]["height"]]
        preds[model] = d
    result = []
    for n, r in meta.items():
        r["truth"] = [[a["label"], *a["box"]] for a in r["gt"]]
        r["records"] = {k: d[n] for k, d in preds.items()}
        b, q, d = [r["records"][k]["boxes"] for k in ("base", "native", "detect")]
        paired = {j for i, j, v in match(q, d)}
        r["base"] = b
        r["native"] = q
        r["proposals"] = [a + [j in paired] for j, a in enumerate(d)]
        result.append(r)
    return result


def choose(proposals, mode, cfg):
    def keep(a):
        if mode == "detector":
            return a[5] >= cfg["single"]
        if mode == "agree":
            return a[6] and a[5] >= cfg["low"]
        return a[5] >= (cfg["low"] if a[6] else cfg["high"])

    out = []
    for a in proposals:
        if keep(a) and not any(iou(a, b) >= 0.9 for b in out):
            out.append(a)
    return out


def install(rows, cfg):
    for r in rows:
        for k in ("detector", "hybrid", "agree"):
            r[k] = choose(r["proposals"], k, cfg)


def ratios(tp, fp, fn):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def tune(rows):
    grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    trials = []
    for high in grid:
        for low in grid:
            if low > high:
                continue
            cfg = dict(high=high, low=low)
            a = b = c = 0
            for r in rows:
                boxes = choose(r["proposals"], "hybrid", cfg)
                n = len(match(boxes, r["truth"]))
                a += n
                b += len(boxes) - n
                c += len(r["truth"]) - n
            trials.append({**cfg, **ratios(a, b, c)})
    table("dev_thresholds.csv", trials)
    select = lambda equal: max(
        (x for x in trials if (x["high"] == x["low"]) == equal),
        key=lambda x: (x["f1"], x["precision"], -x["high"], x["low"]),
    )
    f = select(False)
    return dict(
        single=select(True)["high"],
        low=f["low"],
        high=f["high"],
        support_iou=0.5,
        dev_files={
            x: digest(x)
            for x in ["base_dev.jsonl", "native_dev.jsonl", "detect_dev.jsonl", "split.json"]
        },
    )


def score(rows, method, thr=0.5, cls=None):
    tp = fp = fn = exact = neg = alarm = invalid = partial = empty_fail = 0
    overlaps = []
    sizes = collections.Counter()
    hit = collections.Counter()
    for r in rows:
        boxes = r[method]
        truth = r["truth"]
        m = match(boxes, truth, thr)
        good = {j for i, j, v in m}
        valid = lambda a: cls is None or a[0] == cls
        n = sum(valid(a) for a in boxes)
        ng = sum(valid(a) for a in truth)
        for j, a in enumerate(truth):
            if valid(a):
                area = r["gt"][j]["area"]
                k = "S" if area < 32**2 else ("M" if area < 96**2 else "L")
                sizes[k] += 1
                hit[k] += int(j in good)
        values = [v for i, j, v in m if valid(boxes[i])]
        overlaps.extend(values)
        k = len(values)
        tp += k
        fp += n - k
        fn += ng - k
        state = r["records"][method]["status"] if method in ("base", "native") else "ok"
        if method == "agree" and r["records"]["native"]["status"] == "invalid":
            state = "invalid"
        invalid += state == "invalid"
        partial += state == "partial"
        exact += k == n == ng and state == "ok"
        if ng == 0:
            neg += 1
            alarm += int(n > 0)
            empty_fail += int(state == "invalid")
    return dict(
        method=method,
        iou=thr,
        label=cls or "all",
        **ratios(tp, fp, fn),
        matched_mean_iou=sum(overlaps) / max(1, tp),
        exact=exact,
        images=len(rows),
        negative=neg,
        alarm=alarm,
        invalid=invalid,
        partial=partial,
        negative_invalid=empty_fail,
        **{f"{k}_recall": hit[k] / max(sizes[k], 1) for k in "SML"},
        **{f"{k}_gt": sizes[k] for k in "SML"},
    )


def main(part):
    rows = load(part)
    if part == "dev":
        cfg = tune(rows)
        if (P / "frozen.json").exists():
            assert read("frozen.json") == cfg
        dump("frozen.json", cfg)
    else:
        cfg = read("frozen.json")
        assert all(digest(f) == s for f, s in cfg["dev_files"].items())
    print("fixed thresholds:", cfg["single"], cfg["low"], cfg["high"])
    install(rows, cfg)
    stats = [score(rows, m, t, c) for t in (0.5, 0.75) for c in (None, *CLASSES) for m in METHODS]
    dump(part + "_metrics.json", stats)
    table(part + "_metrics.csv", stats)
    for a in stats[:5]:
        print(
            a["method"],
            *(
                round(a[k], 4)
                for k in (
                    "precision",
                    "recall",
                    "f1",
                    "tp",
                    "fp",
                    "fn",
                    "exact",
                    "invalid",
                    "alarm",
                )
            ),
        )
    for m in ["base", "native"]:
        print(m, collections.Counter(r["records"][m]["status"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    main(p.parse_args().split)
