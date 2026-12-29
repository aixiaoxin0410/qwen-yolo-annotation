"""Postprocess full picture + four crops of the SAME Qwen model. No detector or reference labels."""

import json
from pathlib import Path
from benchmark.score import iou


def read_predictions(path):
    items = {}
    for row in map(json.loads, Path(path).read_text(encoding="utf8").splitlines()):
        key = (row["name"], row.get("k", 0))
        if key in items and items[key]["status"] != "error":
            raise ValueError(f"duplicate prediction {key}")
        items[key] = row
    if any(r["status"] == "error" for r in items.values()):
        raise ValueError(f"transport errors in {path}")
    return items


def merge(full, tiles, policy):
    """Crops were restored to full-image coordinates before merging.

    Prefer global boxes. Drop crowded-edge artifacts and same-label duplicates.
    Invalid generations do not become confirmed background.
    """
    if sorted(t["k"] for t in tiles) != [0, 1, 2, 3]:
        raise ValueError("incomplete tile set")
    w, h = full["wh"]
    final = list(full["boxes"])
    source = ["full"] * len(final)
    extra = []
    for t in tiles:
        assert t["name"] == full["name"] and t["wh"] == full["wh"]
        L, T, R, B = t["region"]
        for a in t["boxes"]:
            _, x, y, r, b = a
            # Distance to any internal seam, never to the actual edge of the photo.
            d = min(
                [
                    v
                    for v, active in (
                        (x - L, L > 0),
                        (y - T, T > 0),
                        (R - r, R < w),
                        (B - b, B < h),
                    )
                    if active
                ]
            )
            if d < policy["edge"]:
                continue
            if (r - x) * (b - y) > policy["max_area"] * w * h:
                continue
            if min(r - x, b - y) < 4 or (r - x) * (b - y) < 0.00005 * w * h:
                continue
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                continue
            extra.append((-d, t["k"], a))
    for _, k, a in sorted(extra):
        if any(iou(a, b) >= policy["nms"] for b in final):
            continue
        final.append(a)
        source.append("tile-" + str(k))
    states = [u["status"] for u in [full, *tiles]]
    status = "ok" if all(v == "ok" for v in states) else ("partial" if final else "invalid")
    return dict(
        name=full["name"],
        wh=[w, h],
        status=status,
        boxes=final,
        source=source,
        invalid_views=states.count("invalid"),
        partial_views=states.count("partial"),
    )
