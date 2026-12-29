"""Only image + text, no external detection. Pixel coordinates are on the model's resized input."""

from pathlib import Path
import math, json
from PIL import Image

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("person", "bicycle", "car", "bus")
PROMPT = 'Detect all instances of person, bicycle, car and bus in the image. Output the bounding boxes in JSON format as a list of {"bbox_2d": [x1, y1, x2, y2], "label": "person"} objects. Use only the labels person, bicycle, car, bus. Return [] if none are present.'
AREA = {"std": 640 * 896, "high": 784 * 1148, "tile": 448 * 616}


def shape(w, h, mode):
    scale = math.sqrt(AREA[mode] / (w * h))
    W, H = [28 * max(1, round(d * scale / 28)) for d in (w, h)]
    while W * H > 1003520:
        if W > w / h * H:
            W -= 28
        else:
            H -= 28
    return W, H


def view(w, h, mode, k):
    if mode != "tile":
        return 0, 0, w, h
    a, b = round(0.58 * w), round(0.58 * h)
    x, y = (w - a if k % 2 else 0), (h - b if k >= 2 else 0)
    return x, y, x + a, y + b


def picture(im, mode, k):
    region = view(*im.size, mode, k)
    crop = im.crop(region)
    return crop.resize(shape(*crop.size, mode), Image.Resampling.LANCZOS), region


def messages(data):
    return [
        dict(
            role="user",
            content=[
                dict(type="image_url", image_url={"url": data}),
                dict(type="text", text=PROMPT),
            ],
        )
    ]


def parse(text, region, canvas):
    import labeler

    s = text.strip()
    fence = chr(96) * 3
    if s.startswith(fence):
        lines = s.splitlines()
        if (
            len(lines) < 3
            or lines[0].strip().lower() not in (fence, fence + "json")
            or lines[-1].strip() != fence
        ):
            raise ValueError("broken code fence")
        s = "\n".join(lines[1:-1])
    a = labeler.extract_json_value('{"coordinate_system":"pixels","objects":' + s + "}")
    x, y, right, bottom = region
    w, h = right - x, bottom - y
    W, H = canvas
    for obj in a["objects"]:
        if isinstance(obj, dict) and set(obj) == {"bbox_2d", "label"}:
            b = obj.pop("bbox_2d")
            if isinstance(b, list) and len(b) == 4 and all(type(q) in (int, float) for q in b):
                obj["bbox"] = [q * w / W if i % 2 == 0 else q * h / H for i, q in enumerate(b)]
        elif isinstance(obj, dict):
            obj["schema_error"] = True
    good, bad = labeler.validate_detections(a, CATEGORIES, w, h)
    return [
        [d.label, *[q + (x if i % 2 == 0 else y) for i, q in enumerate(d.bbox_xyxy)]] for d in good
    ], bad


def make_target(row, canvas):
    w, h = row["wh"]
    W, H = canvas
    items = []
    for label, x, y, r, b in row["boxes"]:
        assert label in CATEGORIES
        xx = min(W - 1, round(x * W / w))
        yy = min(H - 1, round(y * H / h))
        rr = min(W, max(xx + 1, round(r * W / w)))
        bb = min(H, max(yy + 1, round(b * H / h)))
        assert 0 <= xx < rr <= W and 0 <= yy < bb <= H
        items.append(dict(bbox_2d=[xx, yy, rr, bb], label=label))
    return json.dumps(items, separators=(",", ":"))
