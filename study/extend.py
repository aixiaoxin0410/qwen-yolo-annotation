"""Prepare a deterministic 15,000-image extension. This manifest is separate from the 5,000-image comparison."""

from collections import defaultdict, Counter
from pathlib import Path
import json, hashlib, random

P = Path(__file__).resolve().parent
OLD = P.parent / "sft"
META = P.parent / "sft/cache/instances_train2017.json"
CATS = {1: "person", 2: "bicycle", 3: "car", 6: "bus"}


def read(path):
    return json.loads(path.read_bytes())


def digest(n):
    return hashlib.sha256(f"extension-1225-{n}".encode()).digest()


def select():
    with META.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"
        )
    old = read(OLD / "train.json")
    excluded = {r["name"] for r in old} | set(read(P / "split.json"))
    data = read(META)
    by_id = defaultdict(list)
    for r in data["annotations"]:
        if r["category_id"] in CATS:
            by_id[r["image_id"]].append(r)
    groups = defaultdict(list)
    for r in sorted(data["images"], key=lambda z: digest(z["id"])):
        if r["file_name"] in excluded:
            continue
        g = by_id[r["id"]]
        if len(g) > 32 or any(a["iscrowd"] for a in g):
            continue
        if any(
            max(0, x) >= min(r["width"], x + dx) or max(0, y) >= min(r["height"], y + dy)
            for x, y, dx, dy in (obj["bbox"] for obj in g)
        ):
            continue
        if len(g) >= 10:
            key = "dense"
        elif any(a["area"] < 1024 for a in g):
            key = "small"
        elif g:
            key = "other"
        else:
            key = "negative"
        groups[key].append((r, g))
    quotas = dict(dense=2400, small=3600, other=2500, negative=1500)
    added = []
    stats = Counter()
    for key, need in quotas.items():
        assert len(groups[key]) >= need, (key, len(groups[key]))
        for r, g in groups[key][:need]:
            w, h = r["width"], r["height"]
            boxes = []
            for a in g:
                x, y, dx, dy = a["bbox"]
                b = [
                    CATS[a["category_id"]],
                    max(0.0, x),
                    max(0.0, y),
                    min(w, x + dx),
                    min(h, y + dy),
                ]
                assert b[1] < b[3] and b[2] < b[4]
                boxes.append(b)
                stats[b[0]] += 1
            boxes.sort(key=lambda b: (round(b[2] / h * 16), b[1], b[2], b[0]))
            added.append(dict(name=r["file_name"], wh=[w, h], boxes=boxes, stratum=key))
    random.Random(42).shuffle(added)
    assert len(old + added) == len({v["name"] for v in old + added}) == 15000
    assert not set(read(P / "split.json")) & {v["name"] for v in old + added}
    (P / "plans").mkdir(exist_ok=True)
    (P / "plans/extended_manifest.json").write_text(json.dumps(old + added, separators=(",", ":")))
    (P / "plans/selection.json").write_text(
        json.dumps(
            dict(add=quotas, new_boxes=stats, original=len(old), total=len(old + added)), indent=2
        )
    )
    print("SEPARATE_MANIFEST_OK", len(added), dict(stats))


if __name__ == "__main__":
    select()
