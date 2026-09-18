"""Reproduce annotation post-processing from explicit synthetic reply fixtures.

No network request or Qwen inference happens in this demo.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from labeler import process_one, prepare_run, build_run_settings, write_run_summary

HERE = Path(__file__).resolve().parent


def font(size: int, bold: bool = False):
    names = [
        f"C:/Windows/Fonts/{'arialbd' if bold else 'arial'}.ttf",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def scene():
    image = Image.new("RGB", (960, 540), "#dbe9ee")
    d = ImageDraw.Draw(image)
    d.rectangle((0, 200, 960, 540), fill="#91a7a3")
    for x, y, w in [
        (15, 90, 125),
        (165, 118, 95),
        (315, 70, 130),
        (728, 98, 100),
        (852, 45, 95),
    ]:
        d.rectangle((x, y, x + w, 235), fill="#abbfc9")
        for yy in range(y + 17, 220, 30):
            for xx in range(x + 14, x + w - 6, 26):
                d.rectangle((xx, yy, xx + 9, yy + 13), fill="#e9f1f2")
    d.polygon([(342, 215), (600, 215), (960, 540), (0, 540)], fill="#374c5c")
    d.line([(345, 220), (60, 540)], fill="#d5dedc", width=5)
    d.line([(596, 220), (900, 540)], fill="#d5dedc", width=5)
    for y1, y2 in [(250, 270), (295, 326), (361, 405), (449, 515)]:
        d.line([(475, y1), (475, y2)], fill="#f5d185", width=6)
    boxes = [(206, 304, 414, 456), (552, 246, 684, 352)]
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        color = ["#409ac7", "#e9b858"][index]
        w, h = x2 - x1, y2 - y1
        d.rounded_rectangle((x1, y1 + h * 0.38, x2, y2 - 12), radius=18, fill=color)
        d.polygon(
            [
                (x1 + w * 0.15, y1 + h * 0.4),
                (x1 + w * 0.29, y1),
                (x1 + w * 0.76, y1),
                (x2 - w * 0.04, y1 + h * 0.4),
            ],
            fill=color,
        )
        d.polygon(
            [
                (x1 + w * 0.27, y1 + h * 0.34),
                (x1 + w * 0.35, y1 + 10),
                (x1 + w * 0.69, y1 + 10),
                (x1 + w * 0.82, y1 + h * 0.34),
            ],
            fill="#1b3e51",
        )
        for cx in [x1 + w * 0.23, x1 + w * 0.77]:
            d.ellipse((cx - 18, y2 - 36, cx + 18, y2), fill="#152735")
            d.ellipse((cx - 8, y2 - 26, cx + 8, y2 - 10), fill="#809aa6")
    d.ellipse((769, 267, 796, 295), fill="#d19d77")
    d.rounded_rectangle((762, 294, 802, 359), radius=12, fill="#684968")
    d.line((774, 350, 770, 414), fill="#243746", width=12)
    d.line((791, 350, 801, 414), fill="#243746", width=12)
    d.line((766, 306, 752, 345), fill="#d19d77", width=9)
    d.line((798, 306, 814, 340), fill="#d19d77", width=9)
    d.rounded_rectangle((20, 18, 338, 55), radius=8, fill="#f6f8f5")
    d.text(
        (32, 24), "PROGRAMMATIC SCENE / NO MODEL", font=font(15, True), fill="#34525b"
    )
    return image


def make_fixture():
    return {
        "coordinate_system": "pixels",
        "objects": [
            {"label": "car", "bbox": [206, 304, 414, 456]},
            {"label": "car", "bbox": [208, 306, 412, 454]},
            {"label": "car", "bbox": [552, 246, 684, 352]},
            {"label": "person", "bbox": [748, 265, 818, 418]},
            {"label": "dragon", "bbox": [535, 50, 620, 125]},
            {"label": "car", "bbox": [680, 260, 590, 310]},
        ],
    }


class ReplayClient:
    def __init__(self, path: Path):
        self.path = path

    def infer(self, target_image: Path, prompt: str, examples=()):
        return self.path.read_text(encoding="utf-8")


def main():
    inputs = HERE / "examples" / "input"
    replies = HERE / "examples" / "replies"
    outputs = HERE / "examples" / "output"
    assets = HERE / "assets"
    for folder in (inputs, replies, assets):
        folder.mkdir(parents=True, exist_ok=True)
    input_image = inputs / "road_scene.png"
    original = scene()
    original.save(input_image)
    fixture = replies / "road_scene.json"
    fixture.write_text(json.dumps(make_fixture(), indent=2) + "\n", encoding="utf-8")
    client = ReplayClient(fixture)
    settings = build_run_settings(client, source_mode="replay")
    context = prepare_run(inputs, outputs, ["car", "person"], settings)
    result = process_one(
        input_image,
        inputs,
        outputs,
        client,
        ["car", "person"],
        overwrite=True,
        source_mode="replay",
        config_fingerprint=context.config_fingerprint,
    )
    write_run_summary(outputs, [result], "replay", context.config_fingerprint)
    if result["status"] != "success":
        raise RuntimeError(result)
    record = json.loads(
        (outputs / "candidates" / "road_scene.json").read_text(encoding="utf-8")
    )
    yolo = (outputs / "labels" / "road_scene.txt").read_text(encoding="utf-8").strip()
    if result["accepted"] != 3 or result["rejected"] != 3:
        raise AssertionError(result)
    preview = original.copy()
    d = ImageDraw.Draw(preview)
    for item in record["detections"]:
        x1, y1, x2, y2 = item["bbox_xyxy"]
        d.rectangle((x1, y1, x2, y2), outline="#5affb1", width=4)
        label = item["label"].upper() + " / CANDIDATE"
        tw = d.textlength(label, font=font(16, True))
        d.rectangle((x1, y1 - 25, x1 + tw + 14, y1), fill="#133c36")
        d.text((x1 + 7, y1 - 23), label, fill="#8bffcb", font=font(16, True))
    canvas = Image.new("RGB", (1680, 1090), "#101d2d")
    d = ImageDraw.Draw(canvas)
    d.text(
        (60, 38), "QWEN / ANNOTATION ENGINEERING", font=font(20, True), fill="#83d7bb"
    )
    d.text(
        (60, 80),
        "From model reply to reviewable labels",
        font=font(43, True),
        fill="#f1f5f7",
    )
    d.text(
        (62, 143),
        "REPLAY DEMO  |  Synthetic image + fixed response fixture  |  Qwen inference not executed",
        font=font(21),
        fill="#a9bacb",
    )
    steps = [
        "01  Image + prompt",
        "02  JSON contract",
        "03  Validate + deduplicate",
        "04  Review + YOLO export",
    ]
    for i, step in enumerate(steps):
        x = 60 + i * 395
        d.rounded_rectangle((x, 199, x + 374, 262), radius=12, fill="#20364a")
        d.text((x + 18, 218), step, font=font(20, True), fill="#d6e5ec")
    for x, title, im in [
        (60, "INPUT / Synthetic road scene", original),
        (865, "OUTPUT / 3 candidate boxes", preview),
    ]:
        d.rounded_rectangle((x, 292, x + 755, 794), radius=14, fill="#f3f6f6")
        d.text((x + 20, 309), title, font=font(24, True), fill="#233b4d")
        canvas.paste(im.resize((715, 402), Image.Resampling.LANCZOS), (x + 20, 354))
        d.text(
            (x + 20, 768),
            (
                "Illustrative geometry"
                if x == 60
                else "Every accepted box still needs human review"
            ),
            font=font(16),
            fill="#4c6775",
        )
    d.rounded_rectangle((60, 825, 650, 1022), radius=14, fill="#1f3547")
    d.text(
        (84, 846),
        "6 proposed  /  3 kept  /  3 rejected",
        font=font(26, True),
        fill="#86e1bd",
    )
    for i, t in enumerate(
        [
            "Duplicate box  -  same-class IoU",
            "Unknown class  -  class whitelist",
            "Inverted box  -  geometry validation",
        ]
    ):
        d.text((86, 900 + i * 32), t, font=font(22), fill="#d7e3eb")
    d.rounded_rectangle((680, 825, 1620, 1022), radius=14, fill="#1f3547")
    d.text(
        (706, 846), "YOLO EXPORT / class xc yc w h", font=font(23, True), fill="#86e1bd"
    )
    for i, line in enumerate(yolo.splitlines()):
        d.text((706, 889 + i * 34), line, font=font(25), fill="#edf3f5")
    d.text(
        (60, 1046),
        "Generated by demo.py using the same parser, validators and exporters as the live inference path.",
        font=font(18),
        fill="#9daec0",
    )
    canvas.save(assets / "annotation_demo.png", optimize=True)
    manifest = {
        "source_mode": "replay",
        "model_inference_executed": False,
        "reproduce_command": "python demo.py",
        "input_provenance": "programmatic synthetic scene",
        "result": result,
        "needs_human_review": True,
        "image": "assets/annotation_demo.png",
    }
    (HERE / "examples" / "demo_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
