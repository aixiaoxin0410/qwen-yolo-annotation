"""Write independent Qwen & Florence candidate sets. Ground truth is never used in this module."""

import json, sys, csv, hashlib, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from PIL import Image

ROOT = Path(__file__).resolve().parent
from sft.ground import CATEGORIES
from sft.merge_views import merge, read_predictions
from sft.review_policy import agree
from benchmark.score import match
from labeler import Detection, to_yolo_line, load_image, _review_bytes, _atomic_write

BASE = ROOT.parent / "benchmark"


def read(p):
    return json.loads(p.read_bytes())


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False).encode("utf8")


def write_one(root, image, item, method, raw_views):
    w, h = image.size
    assert item["wh"] == [w, h] and item["status"] in ("invalid", "partial", "ok")
    name = item["name"]
    assert Path(name).name == name
    ds = [Detection(CATEGORIES.index(b[0]), b[0], tuple(b[1:])) for b in item["boxes"]]
    assert all(0 <= x < r <= w and 0 <= y < b <= h for x, y, r, b in [v.bbox_xyxy for v in ds])
    src = item.get("source", ["full"] * len(ds))
    record = dict(
        image=name,
        method=method,
        needs_human_review=True,
        status=item["status"],
        image_size=dict(width=w, height=h),
        coordinate_system="original pixels [xmin,ymin,xmax,ymax]",
        detections=[dict(**asdict(a), view=v) for a, v in zip(ds, src, strict=True)],
        views=raw_views,
    )

    def target(kind, sfx):
        return root / kind / Path(name).with_suffix(sfx)

    if item["status"] == "invalid":
        assert not ds and not target("labels", ".txt").exists()
        _atomic_write(target("errors", ".json"), encode(record))
    else:
        txt = "".join(to_yolo_line(b, w, h) + "\n" for b in ds)
        _atomic_write(target("labels", ".txt"), txt.encode())
        labels = target("labels", ".txt").read_text().splitlines()
        assert len(labels) == len(ds)
        for det, line in zip(ds, labels):
            c, x, y, bw, bh = map(float, line.split())
            assert c == det.class_id and 0 <= x <= 1 and 0 <= y <= 1 and 0 < bw <= 1 and 0 < bh <= 1
            xyxy = [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
            assert max(abs(a - b) for a, b in zip(xyxy, det.bbox_xyxy)) < 0.001
        _atomic_write(target("review", ".jpg"), _review_bytes(image, ds))
        with Image.open(target("review", ".jpg")) as im:
            assert im.size == (w, h)
            im.verify()
        _atomic_write(target("candidates", ".json"), encode(record))
    return len(ds)


def group(tag):
    folder = ROOT / "results"
    return read_predictions(folder / f"{tag}_test.jsonl")


def main(stage):
    names = sorted(k for k, v in read(ROOT / "split.json").items() if v == "test")
    assert len(names) == 1000
    tags = {
        "base": ["base_orig", "base_full", "large_orig", "large_full"],
        "joint": ["joint", "joint_high", "joint_tile", "joint_agree"],
        "extra": ["extra", "extra_high", "extra_tile", "extra_agree", "epoch1"],
        "small": ["small_orig", "small_full"],
    }[stage]
    if stage in ("joint", "extra"):
        a, b, t = [group(stage + "_" + k) for k in ["std", "high", "tile"]]
        if stage == "extra":
            first = group("epoch1_std")
        cfg = read(ROOT.parent / "sft/tile_policy.json")
    else:
        entries = {k: group(k) for k in tags}

    def save(n):
        image = load_image(BASE / "images" / n)
        if stage in ("joint", "extra"):
            std = a[n, 0]
            high = b[n, 0]
            tiles = [t[n, j] for j in range(4)]
            values = [std, high, merge(std, tiles, cfg), agree(std, high, tiles, cfg)]
            sources = [[std], [high], [std, *tiles], [std, high, *tiles]]
            if stage == "extra":
                values.append(first[n, 0])
                sources.append([first[n, 0]])
        else:
            values = [entries[tag][n, 0] for tag in tags]
            sources = [[q] for q in values]
        return [
            (write_one(ROOT / "exports" / tag, image, info, tag, src), info["status"])
            for tag, info, src in zip(tags, values, sources, strict=True)
        ]

    for tag in tags:
        d = ROOT / "exports" / tag
        for k in ["labels", "candidates", "review", "errors"]:
            (d / k).mkdir(parents=True, exist_ok=True)
        (d / "classes.txt").write_text("\n".join(CATEGORIES) + "\n")
    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(save, names))
    counts = {}
    for j, tag in enumerate(tags):
        folder = ROOT / "exports" / tag
        ok = sum(v[j][1] != "invalid" for v in data)
        assert (
            ok
            == len(list((folder / "labels").glob("*.txt")))
            == len(list((folder / "review").glob("*.jpg")))
            == len(list((folder / "candidates").glob("*.json")))
        )
        assert len(list((folder / "errors").glob("*.json"))) == len(names) - ok
        counts[tag] = dict(images=ok, invalid=1000 - ok, boxes=sum(v[j][0] for v in data))
    (ROOT / "exports" / f"{stage}.json").write_bytes(encode(counts))
    print("LABELS_OK", counts)


if __name__ == "__main__":
    main(sys.argv[1])
