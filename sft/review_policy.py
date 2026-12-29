"""Optional agreement check using only Qwen at two resolutions and four tiles."""

from .merge_views import merge
from benchmark.score import match, iou


def agree(std, high, tiles, cfg):
    # One vote per type of view. Two overlapping crops cannot vote twice.
    blank = {**std, "boxes": [], "status": "ok"}
    crops = merge(blank, tiles, cfg)["boxes"]
    pairs = match(std["boxes"], high["boxes"])
    sta = {i for i, j, v in pairs}
    hib = {j for i, j, v in pairs}
    pool = [(a, "std+high") for i, a in enumerate(std["boxes"]) if i in sta]
    leftovers = [a for i, a in enumerate(std["boxes"]) if i not in sta]
    more = [a for j, a in enumerate(high["boxes"]) if j not in hib]
    other = leftovers + more
    pool.extend(
        (other[i], "std+crop" if i < len(leftovers) else "high+crop")
        for i, j, v in match(other, crops)
    )
    final = []
    sources = []
    for obj, name in pool:
        if any(iou(obj, b) >= 0.5 for b in final):
            continue
        final.append(obj)
        sources.append(name)
    ok = all(r["status"] == "ok" for r in [std, high, *tiles])
    return dict(
        name=std["name"],
        wh=std["wh"],
        boxes=final,
        source=sources,
        status="ok" if ok else ("partial" if final else "invalid"),
    )
