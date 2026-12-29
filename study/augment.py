"""Create two training presentations per original image, never crop evaluation images."""

from pathlib import Path
import random, hashlib, json, math, collections

D = Path(__file__).resolve().parent / "plans"
PIXELS = [448 * 640, 544 * 784, 640 * 896]


def dimensions(w, h, level):
    scale = math.sqrt(PIXELS[level] / (w * h))
    return [max(28, 28 * round(a * scale / 28)) for a in [w, h]]


def area(b):
    return (b[3] - b[1]) * (b[4] - b[2])


def crop_target(r, gen):
    w, h = r["wh"]
    samples = r["boxes"]
    if samples:
        weights = [4.0 if area(b) < 32**2 else 1.0 for b in samples]
        _, x1, y1, x2, y2 = gen.choices(samples, weights=weights, k=1)[0]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
    else:
        cx = gen.uniform(0, w)
        cy = gen.uniform(0, h)
    size = gen.choice([0.55, 0.65, 0.75])
    cw, ch = round(w * size), round(h * size)
    left = min(w - cw, max(0, round(cx - gen.uniform(0.28, 0.72) * cw)))
    top = min(h - ch, max(0, round(cy - gen.uniform(0.28, 0.72) * ch)))
    filtered = []
    for box in samples:
        label, x, y, b, d = box
        clipped = [
            label,
            max(x - left, 0.0),
            max(y - top, 0.0),
            min(b - left, cw),
            min(d - top, ch),
        ]
        if clipped[3] <= clipped[1] or clipped[4] <= clipped[2]:
            continue
        if area(clipped) < 0.5 * area(box):
            continue
        filtered.append(clipped)
    if samples and not filtered:
        return None
    return [left, top, left + cw, top + ch], filtered


def build(r, i, epoch):
    name = r["name"]
    seed = int(hashlib.sha256(("ms-v1-" + name).encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    # Each image gets at least one complete view. A second view can be cropped.
    take_crop = rng.choice([0, 0, 0, 1, 1, 1, -1, -1, -1, -1])
    gen = random.Random(seed + epoch + 42)
    scale = gen.choice([0, 1, 2, 2])
    w, h = r["wh"]
    bounds = [0, 0, w, h]
    labels = r["boxes"]
    if take_crop == epoch:
        new = crop_target(r, gen)
        if new:
            bounds, labels = new
    a, b, c, d = bounds
    size = [c - a, d - b]
    labels = sorted(labels, key=lambda z: (round(z[2] / size[1] * 16), z[1], z[2], z[0]))
    for lab, x, y, s, t in labels:
        assert 0 <= x < s <= size[0] and 0 <= y < t <= size[1]
    return dict(
        name=name,
        epoch=epoch + 1,
        archive=int(i >= 5000),
        wh=size,
        original=r["wh"],
        crop=bounds,
        level=scale,
        canvas=dimensions(*size, scale),
        boxes=labels,
    )


def main():
    src = json.loads((D / "extended_manifest.json").read_bytes())
    assert len(src) == len(set(v["name"] for v in src)) == 15000
    assert not set(v["name"] for v in src) & set(json.loads((D.parent / "split.json").read_bytes()))
    output = []
    meta = []
    for ep in range(2):
        rows = [build(r, i, ep) for i, r in enumerate(src)]
        output += rows
        meta.append(
            dict(
                epoch=ep + 1,
                count=len(rows),
                cropped=sum(r["original"] != r["wh"] for r in rows),
                scales=dict(collections.Counter(r["level"] for r in rows)),
                boxes=sum(len(r["boxes"]) for r in rows),
                negatives=sum(not r["boxes"] for r in rows),
            )
        )
    assert all(
        a["original"] == a["wh"] or b["original"] == b["wh"]
        for a, b in zip(output[:15000], output[15000:])
    )
    z = json.dumps(output, separators=(",", ":")).encode()
    (D / "augmented.json").write_bytes(z)
    check = dict(records=meta, sha=hashlib.sha256(z).hexdigest())
    (D / "augmentation.json").write_text(json.dumps(check, indent=1))
    print("AUGMENT_OK", check)


if __name__ == "__main__":
    main()
