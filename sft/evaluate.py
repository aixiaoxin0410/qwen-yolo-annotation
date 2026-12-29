"""Pure Qwen evaluation. Uses only typed predictions, COCO references and a dev-only tile policy."""

from pathlib import Path
import argparse, json, csv, hashlib, itertools
from benchmark.score import score, CLASSES
from .merge_views import merge, read_predictions
from .review_policy import agree

ROOT = Path(__file__).resolve().parent


def load(part):
    meta = [
        r
        for r in json.loads(
            (ROOT.parent / "benchmark/ground_truth.json").read_text(encoding="utf8")
        )
        if r["split"] == part
    ]
    assert len(meta) == (100 if part == "dev" else 1000)
    for r in meta:
        r["truth"] = [[v["label"], *v["box"]] for v in r["gt"]]
    return meta


def records(tag, part, meta):
    ans = []
    for mode in ["std", "high", "tile"]:
        x = read_predictions(ROOT / "results" / f"{tag}_{mode}_{part}.jsonl")
        if x.keys() != {(r["name"], k) for r in meta for k in range(4 if mode == "tile" else 1)}:
            raise ValueError("incomplete split")
        for r in meta:
            if x[(r["name"], 0)]["wh"] != [r["width"], r["height"]]:
                raise ValueError("size mismatch")
        ans.append(x)
    return ans


def derived(inp, cfg, consensus=False):
    std, high, crops = inp
    d = {}
    for k, v in std.items():
        tiles = [crops[(k[0], i)] for i in range(4)]
        d[k] = agree(v, high[k], tiles, cfg) if consensus else merge(v, tiles, cfg)
    return d


def metric(rows, pred, thr=0.5, cls=None):
    raw = [
        dict(v, native=pred[(v["name"], 0)]["boxes"], records={"native": pred[(v["name"], 0)]})
        for v in rows
    ]
    return score(raw, "native", thr, cls)


def run(part):
    rows = load(part)
    src = records("base", part, rows)
    policy = ROOT / "tile_policy.json"
    if part == "dev":
        trials = []
        for t, e, a in itertools.product([0.25, 0.4, 0.55], [0, 3, 8], [0.015, 0.05, 1.0]):
            c = dict(nms=t, edge=e, max_area=a)
            stats = metric(rows, derived(src, c))
            trials.append((c, stats))
        cfg = max(trials, key=lambda x: (x[1]["f1"], x[1]["precision"], x[1]["recall"]))[0]
        if policy.is_file() and json.loads(policy.read_text()) != cfg:
            raise ValueError("existing policy mismatch")
        policy.write_text(json.dumps(cfg))
    else:
        cfg = json.loads(policy.read_text())
    result = []
    for tag, ins in [("base", src), ("lora", records("lora", part, rows))]:
        modes = {"std": ins[0], "high": ins[1], "tile": derived(ins, cfg)}
        if tag == "lora":
            modes["agree"] = derived(ins, cfg, True)
        for mode, pred in modes.items():
            for t in [0.5, 0.75]:
                for c in [None, *CLASSES]:
                    z = metric(rows, pred, t, c)
                    z["method"] = tag + "_" + mode
                    result.append(z)
                    if c is None and t == 0.5:
                        print(z["method"], z["precision"], z["recall"], z["f1"])
    with (ROOT / f"{part}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0].keys()))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["dev", "test"])
    run(p.parse_args().part)
