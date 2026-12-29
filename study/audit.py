"""Local integrity, gradient coverage, split and quantization sanity checks."""

from pathlib import Path
import json, csv, struct, hashlib, math, sys, zipfile, collections
from .compare import P, O, A, save, table, read, sha


def checkpoint(f, hash_value):
    assert sha(f) == hash_value, f.name
    with f.open("rb") as z:
        length = struct.unpack("<Q", z.read(8))[0]
        assert length < 8_000_000
        hd = json.loads(z.read(length))
        hd.pop("__metadata__", None)
        assert all(q["dtype"] in ("F32", "BF16", "F16") for q in hd.values())
        assert length + 8 + max(r["data_offsets"][1] for r in hd.values()) == f.stat().st_size
        return sum(math.prod(r["shape"]) for r in hd.values()), set(hd)


def verify(tag):
    loc = P / "ckpt" / tag
    dense = tag in ("base", "large", "small")
    cfg = read(loc / ("config.json" if dense else "train_config.json"))
    records = list(
        map(json.loads, (loc / ("train.jsonl" if dense else "loss.jsonl")).read_text().splitlines())
    )
    assert [r["step"] for r in records] == list(range(1, cfg["steps"] + 1))
    assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad"]) for r in records)
    grads = read(loc / ("gradients.json" if dense else "gradients_0.json"))
    assert all(math.isfinite(k) for k in grads.values())
    detail = {}
    if dense:
        finish = read(loc / "finished.json")
        n, keys = checkpoint(loc / "full.safetensors", finish["sha256"])
        assert n == cfg["trainable"] == finish["params"] and keys == set(grads)
        assert cfg["train_sha"] if "train_sha" in cfg else cfg["train_hash"]
        assert cfg.get("train_sha", cfg.get("train_hash")) == sha(O / "train.json")
        assert cfg["order_sha"] == sha(O / "adapters/order.json")
        detail["sha256"] = finish["sha256"]
    else:
        for ck in sorted(loc.glob("step*")):
            sha_value = read(ck / "verified.json")["sha"]
            n, keys = checkpoint(ck / "adapter_model.safetensors", sha_value)
            assert n == cfg["trainable"] and len(keys) == len(grads) == 308
            assert set(k.replace(".default.weight", ".weight") for k in grads) == keys
            detail[ck.name] = sha_value
        assert len(detail) == 2
        assert cfg["train_sha"] == sha(
            O / "train.json" if tag == "joint" else P / "plans/augmented.json"
        )
        order = read(loc / "order.json")
        assert len(order) == len(records) * 8
        if tag == "joint":
            assert order == read(O / "adapters/order.json")
        else:
            assert len(set(order[:15000])) == 15000 and set(order[:15000]) == set(order[15000:])
    groups = dict(
        vision=["visual.blocks", "visual.patch_embed", "vision_tower"],
        language=["language_model"],
        projection=["multi_modal_projector", "visual.merger"],
    )
    counts = {
        k: sum(any(mark in a for mark in markers) and val > 0 for a, val in grads.items())
        for k, markers in groups.items()
    }
    assert all(v > 0 for v in counts.values()), counts
    details = []
    trace = []
    for d in records:
        details.append(
            dict(
                job=tag,
                step=d["step"],
                loss=d["loss"],
                lr=d["lr"],
                grad=d["grad"],
                tokens=d.get("target_tokens", d.get("tokens")),
                micro=d["micro"],
                gc=d["gc"],
                mib=d.get("peak_mib", d.get("peak")),
                seconds=d.get("elapsed", d.get("seconds")),
            )
        )
    for i in range(0, len(details), 25):
        part = details[i : i + 25]
        den = sum(r["tokens"] for r in part)
        trace.append([part[-1]["step"], sum(r["loss"] * r["tokens"] for r in part) / den])
    elapsed = 0
    prev = 0
    for r in details:
        if r["seconds"] < prev:
            elapsed += prev
        prev = r["seconds"]
    summary = dict(
        job=tag,
        params=n,
        epoch=cfg.get("epochs", 1),
        n=cfg.get("examples", 5000),
        steps=len(records),
        batch=8,
        first=trace[0][1],
        last=trace[-1][1],
        peak=max(x["mib"] for x in details),
        seconds=elapsed + prev,
        trace=trace,
        sha=detail,
        gradients_with_positive_norm=counts,
        tensors=len(grads),
        micro=dict(collections.Counter(x["micro"] for x in details)),
    )
    print("TRAINING_VERIFIED", tag, n, summary["steps"], round(summary["seconds"]), summary["peak"])
    return summary, details


def data_check():
    extra = read(P / "extra_pixels.json")
    old = read(O / "train_pixels.json")
    held = read(A / "pixels.json")
    assert len(set([*extra.values(), *old.values(), *held.values()])) == 16100
    assert len(set([*extra, *old, *held])) == 16100
    assert set(read(P / "split.json")) == set(held)
    rows = read(P / "plans/extended_manifest.json")
    assert len(rows) == 15000 and set(v["name"] for v in rows) == set(extra) | set(old)
    for line in (P / "extra.sha256").read_text().splitlines():
        h, f = line.split()
        assert sha(P / f) == h
    assert sha(P / "plans/augmented.json") == read(P / "plans/augmentation.json")["sha"]
    return dict(
        images=15000,
        boxes=sum(len(r["boxes"]) for r in rows),
        empty=sum(len(r["boxes"]) == 0 for r in rows),
        dense=sum(len(r["boxes"]) >= 10 for r in rows),
        splits=[len(old), len(extra), len(held)],
        common_pixels=0,
        plan=read(P / "plans/augmentation.json"),
    )


def main(tag):
    names = ["base", "large", "joint"]
    if tag in ("small", "all"):
        names += ["small"]
    if tag == "all":
        names += ["extra"]
    results = {}
    trace = []
    for name in names:
        summary, rows = verify(name)
        trace.extend(rows)
        results[name] = summary
    table(P / "training.csv", trace)
    checks = data_check()
    save(P / "training_check.json", dict(training=results, data=checks))
    (P / "traces.js").write_text(
        "const TRAIN=" + json.dumps(results, ensure_ascii=False, allow_nan=False) + ";\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
