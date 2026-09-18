"""Build the visual gallery from the real validator and exported replay artifacts.

Run ``python gallery.py`` from this repository. The input is a programmatically
drawn scene and an explicit reply fixture; this script does not call a model.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import demo
from labeler import (
    box_iou,
    extract_json_value,
    load_image,
    to_yolo_line,
    validate_detections,
)

HERE = Path(__file__).resolve().parent
BG = "#0f1e2e"
CARD = "#192e41"
EDGE = "#294457"
TEXT = "#edf4f5"
MUTED = "#9eb3c5"
GREEN = "#6fe0b3"
AMBER = "#ffbb78"
BLUE = "#96baff"
RED = "#ff998a"
WHITE = "#f3f6f5"


def text(draw, xy, value, size=24, fill=TEXT, bold=False):
    draw.text(xy, str(value), font=demo.font(size, bold), fill=fill)


def mono(size):
    for name in (
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ):
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return demo.font(size)


def panel(draw, box, fill=CARD):
    draw.rounded_rectangle(box, radius=20, fill=fill, outline=EDGE, width=1)


def pill(draw, xy, value, color=GREEN, size=20):
    width = draw.textlength(value, font=demo.font(size, True)) + 26
    draw.rounded_rectangle(
        (xy[0], xy[1], xy[0] + width, xy[1] + size + 17), radius=10, fill=color
    )
    text(draw, (xy[0] + 13, xy[1] + 6), value, size, BG, True)
    return width


def header(canvas, eyebrow, title, subtitle):
    draw = ImageDraw.Draw(canvas)
    text(draw, (56, 32), eyebrow, 20, GREEN, True)
    text(draw, (56, 77), title, 48, TEXT, True)
    text(draw, (58, 143), subtitle, 23, MUTED)
    return draw


def short_reason(reason):
    return {
        "duplicate overlapping same-class box": "Duplicate overlap",
        "label is not an allowed class": "Unknown class",
        "bbox coordinates are unordered or outside the image": "Inverted geometry",
    }.get(reason, "Validation rejected")


def decision_rows(parsed, accepted, rejected):
    rows = []
    for index, item in enumerate(parsed["objects"], 1):
        rejected_item = next(
            (entry for entry in rejected if entry["raw"] == item), None
        )
        rows.append(
            {
                "index": index,
                "raw": item,
                "status": "rejected" if rejected_item else "accepted",
                "reason": (
                    rejected_item["reason"] if rejected_item else "valid candidate"
                ),
            }
        )
    assert sum(row["status"] == "accepted" for row in rows) == len(accepted)
    return rows


def overlay_scene(original, rows, active=None, show_pending=True):
    image = original.copy()
    draw = ImageDraw.Draw(image)
    for row in rows:
        state = row["status"]
        if state == "pending" and not show_pending:
            continue
        color = {"accepted": GREEN, "rejected": AMBER, "pending": BLUE}[state]
        x1, y1, x2, y2 = row["raw"]["bbox"]
        ordered = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        draw.rectangle(ordered, outline=color, width=4 if active == row["index"] else 3)
        if x1 > x2 or y1 > y2:
            # Render endpoints, while retaining the original invalid coordinates.
            draw.line((x1, y1, x2, y2), fill=RED, width=4)
            draw.ellipse((x1 - 5, y1 - 5, x1 + 5, y1 + 5), fill=RED)
            draw.ellipse((x2 - 5, y2 - 5, x2 + 5, y2 + 5), fill=RED)
        tag_x, tag_y = ordered[0], max(0, ordered[1] - 30)
        if row["index"] == 2:
            tag_x, tag_y = ordered[0] + 53, ordered[3] + 5
        if row["index"] == 6:
            tag_x, tag_y = ordered[2] + 8, ordered[1] + 12
        label = f"{row['index']:02}"
        draw.rounded_rectangle(
            (tag_x, tag_y, tag_x + 43, tag_y + 28), radius=6, fill=color
        )
        text(draw, (tag_x + 8, tag_y + 3), label, 19, BG, True)
    return image


def paste_fit(canvas, image, box):
    x1, y1, x2, y2 = box
    scale = min((x2 - x1) / image.width, (y2 - y1) / image.height)
    width, height = round(image.width * scale), round(image.height * scale)
    canvas.paste(
        image.resize((width, height), Image.Resampling.LANCZOS),
        (x1 + (x2 - x1 - width) // 2, y1 + (y2 - y1 - height) // 2),
    )


def rejection_crop(original, row):
    x1, y1, x2, y2 = row["raw"]["bbox"]
    left, top, right, bottom = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    crop_width = max(270, (right - left) * 1.45)
    ratio = 178 / 502
    crop_height = crop_width * ratio
    if (bottom - top) * 1.25 > crop_height:
        crop_height = (bottom - top) * 1.25
        crop_width = crop_height / ratio
    crop_width, crop_height = min(original.width, crop_width), min(
        original.height, crop_height
    )
    x = max(0, min(original.width - crop_width, center_x - crop_width / 2))
    y = max(0, min(original.height - crop_height, center_y - crop_height / 2))
    image = original.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle((left, top, right, bottom), outline=AMBER, width=4)
    if x1 > x2 or y1 > y2:
        draw.line((x1, y1, x2, y2), fill=RED, width=4)
        for x_point, y_point in ((x1, y1), (x2, y2)):
            draw.ellipse((x_point - 5, y_point - 5, x_point + 5, y_point + 5), fill=RED)
    return image.crop((int(x), int(y), int(x + crop_width), int(y + crop_height)))


def draw_decision_board(original, parsed, accepted, rejected, rows):
    canvas = Image.new("RGB", (1800, 1280), BG)
    draw = header(
        canvas,
        "CANDIDATE REVIEW / FIXTURE REPLAY",
        "A decision for every candidate",
        "One image. Six proposals. The shared validator keeps three and records three reasons.",
    )
    pending = [{**row, "status": "pending"} for row in rows]
    kept_rows = [row for row in rows if row["status"] == "accepted"]
    for x, title, im, count, color in (
        (
            54,
            "BEFORE / reply fixture",
            overlay_scene(original, pending),
            len(rows),
            BLUE,
        ),
        (
            916,
            "AFTER / validated candidates",
            overlay_scene(original, kept_rows),
            len(accepted),
            GREEN,
        ),
    ):
        panel(draw, (x, 202, x + 828, 775))
        text(draw, (x + 24, 224), title, 29, TEXT, True)
        pill(draw, (x + 656, 218), f"{count} boxes", color)
        paste_fit(canvas, im, (x + 20, 276, x + 808, 719))
        text(
            draw,
            (x + 24, 739),
            (
                "Numbered boxes map to the audit cards below."
                if x == 54
                else "Retained: 01 car  /  03 car  /  04 person"
            ),
            20,
            MUTED,
        )
    text(draw, (58, 808), "REJECTED / Three different failure modes", 25, TEXT, True)
    bad_rows = [row for row in rows if row["status"] == "rejected"]
    for index, row in enumerate(bad_rows):
        x = 54 + index * 574
        panel(draw, (x, 859, x + 542, 1221))
        pill(draw, (x + 20, 876), f"{row['index']:02}", AMBER, 19)
        text(draw, (x + 84, 881), short_reason(row["reason"]), 27, TEXT, True)
        paste_fit(canvas, rejection_crop(original, row), (x + 20, 927, x + 522, 1105))
        if "duplicate" in row["reason"]:
            overlap = max(
                box_iou(row["raw"]["bbox"], good.bbox_xyxy)
                for good in accepted
                if good.label == row["raw"]["label"]
            )
            detail = f"same-class IoU {overlap:.3f} >= 0.900"
            consequence = "The earlier matching box is retained."
        elif "label" in row["reason"]:
            detail = f"'{row['raw']['label']}' is outside [car, person]"
            consequence = "The class whitelist rejects this proposal."
        else:
            box = row["raw"]["bbox"]
            detail = f"xmin {box[0]} > xmax {box[2]}"
            consequence = "The invalid box is not silently repaired."
        text(draw, (x + 22, 1127), detail, 23, AMBER, True)
        text(draw, (x + 22, 1165), consequence, 20, MUTED)
    text(
        draw,
        (58, 1246),
        "SOURCE: synthetic scene + stored reply fixture. Counts and reasons are computed by labeler.validate_detections().",
        19,
        MUTED,
    )
    return canvas


def draw_export_board(original, accepted, record, yolo_lines, review):
    canvas = Image.new("RGB", (1800, 1250), BG)
    draw = header(
        canvas,
        "EXPORT CONTRACT / FIXTURE REPLAY",
        "One box, three inspectable artifacts",
        "Pixel coordinates stay in JSON; normalized coordinates go to YOLO; the rendered frame supports review.",
    )
    panel(draw, (54, 200, 1120, 804))
    text(draw, (78, 224), "IMAGE / selected candidate in pixel space", 29, TEXT, True)
    pill(draw, (877, 216), f"{original.width} x {original.height}", BLUE)
    selected = original.copy()
    sd = ImageDraw.Draw(selected)
    first = accepted[0]
    x1, y1, x2, y2 = first.bbox_xyxy
    for item in accepted[1:]:
        sd.rectangle(item.bbox_xyxy, outline="#dbe5ee", width=2)
    sd.rectangle(first.bbox_xyxy, outline=GREEN, width=5)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sd.line((cx - 13, cy, cx + 13, cy), fill=GREEN, width=3)
    sd.line((cx, cy - 13, cx, cy + 13), fill=GREEN, width=3)
    sd.line((x1, y2 + 30, x2, y2 + 30), fill=GREEN, width=3)
    sd.line((x1, y2 + 22, x1, y2 + 38), fill=GREEN, width=3)
    sd.line((x2, y2 + 22, x2, y2 + 38), fill=GREEN, width=3)
    sd.rounded_rectangle((x1 + 40, y2 + 14, x2 - 37, y2 + 47), radius=6, fill=BG)
    text(sd, (x1 + 50, y2 + 18), f"w = {x2-x1:.0f}", 21, GREEN, True)
    sd.rounded_rectangle((x1 - 3, y1 - 40, x1 + 260, y1 - 6), radius=6, fill=BG)
    text(sd, (x1 + 7, y1 - 35), f"center = ({cx:.0f}, {cy:.0f})", 22, GREEN, True)
    paste_fit(canvas, selected, (78, 278, 1096, 751))
    text(
        draw,
        (80, 770),
        f"bbox = [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]    |    class_id = {first.class_id} ({first.label})",
        21,
        MUTED,
    )
    panel(draw, (1150, 200, 1746, 804))
    text(draw, (1176, 224), "01 / CANDIDATE JSON", 27, GREEN, True)
    text(draw, (1176, 269), "candidates/road_scene.json", 21, MUTED)
    compact = [
        "{",
        '  "image": "road_scene.png",',
        '  "detections": [',
        "    {",
        f'      "class_id": {first.class_id},',
        f'      "label": "{first.label}",',
        '      "bbox_xyxy": [',
        f"        {x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}",
        "      ]",
        "    }, ...",
        "  ],",
        '  "needs_human_review": true,',
        '  "metadata": {',
        f'    "source_mode": "{record["metadata"]["source_mode"]}"',
        "  }",
        "}",
    ]
    for i, line in enumerate(compact):
        draw.text(
            (1176, 315 + i * 27),
            line,
            font=mono(21),
            fill=GREEN if i in (4, 5, 7, 11, 13) else TEXT,
        )
    text(draw, (1176, 768), "Excerpt; full exported record is preserved.", 20, MUTED)
    panel(draw, (54, 835, 1120, 1186))
    text(draw, (78, 858), "02 / YOLO LABELS", 27, GREEN, True)
    text(draw, (730, 863), "labels/road_scene.txt", 21, MUTED)
    columns = [
        (78, "class"),
        (233, "x_center"),
        (436, "y_center"),
        (639, "width"),
        (842, "height"),
    ]
    for x, label in columns:
        text(draw, (x, 916), label, 22, MUTED)
    for row_index, line in enumerate(yolo_lines):
        y = 957 + row_index * 54
        if row_index == 0:
            draw.rounded_rectangle((72, y - 7, 1098, y + 37), radius=8, fill="#234536")
        for (x, _), token in zip(columns, line.split()):
            draw.text(
                (x, y), token, font=mono(26), fill=GREEN if row_index == 0 else TEXT
            )
    text(
        draw,
        (80, 1137),
        f"x_center = {cx:.0f} / {original.width} = {cx/original.width:.6f}     |     width = {x2-x1:.0f} / {original.width} = {(x2-x1)/original.width:.6f}",
        22,
        MUTED,
    )
    panel(draw, (1150, 835, 1746, 1186))
    text(draw, (1176, 858), "03 / REVIEW IMAGE", 27, GREEN, True)
    paste_fit(canvas, review, (1176, 906, 1501, 1089))
    text(draw, (1522, 937), "0  car", 24, TEXT, True)
    text(draw, (1522, 981), "1  person", 24, TEXT, True)
    text(draw, (1522, 1032), "classes.txt", 19, MUTED)
    text(draw, (1176, 1121), "review/road_scene.jpg", 21, MUTED)
    text(
        draw,
        (58, 1211),
        "All values are read from the replay output and checked against the same YOLO exporter used for model responses.",
        19,
        MUTED,
    )
    return canvas


def animation_frame(original, parsed, classes, step, total_steps):
    accepted, rejected = validate_detections(
        {**parsed, "objects": parsed["objects"][:step]},
        classes,
        original.width,
        original.height,
    )
    processed = decision_rows(
        {**parsed, "objects": parsed["objects"][:step]}, accepted, rejected
    )
    pending = [
        {
            "index": i + 1,
            "raw": item,
            "status": "pending",
            "reason": "awaiting validation",
        }
        for i, item in enumerate(parsed["objects"])
        if i >= step
    ]
    rows = processed + pending
    canvas = Image.new("RGB", (1280, 850), BG)
    draw = ImageDraw.Draw(canvas)
    text(draw, (35, 23), "ANNOTATION PIPELINE / REPLAY", 19, GREEN, True)
    title = "From six proposals to three reviewable boxes"
    text(draw, (35, 62), title, 33, TEXT, True)
    text(
        draw,
        (37, 112),
        "Synthetic image + stored fixture. Real parsing, box checks and YOLO conversion.",
        18,
        MUTED,
    )
    for i in range(total_steps + 1):
        x = 40 + i * 169
        color = GREEN if i <= step else EDGE
        draw.rounded_rectangle((x, 154, x + 151, 160), radius=3, fill=color)
    panel(draw, (30, 187, 885, 747))
    text(draw, (50, 205), "TARGET / road_scene.png", 23, TEXT, True)
    active_rows = (
        rows if step < total_steps else [r for r in rows if r["status"] == "accepted"]
    )
    paste_fit(
        canvas, overlay_scene(original, active_rows, active=step), (50, 250, 865, 708)
    )
    panel(draw, (908, 187, 1250, 747))
    text(draw, (930, 208), "CANDIDATE QUEUE", 21, TEXT, True)
    for row in rows:
        y = 263 + (row["index"] - 1) * 71
        color = {"accepted": GREEN, "rejected": AMBER, "pending": MUTED}[row["status"]]
        if row["index"] == step:
            draw.rounded_rectangle((921, y - 9, 1237, y + 57), radius=9, fill="#284151")
        text(
            draw, (934, y), f"{row['index']:02}  {row['raw']['label']}", 23, color, True
        )
        status = (
            short_reason(row["reason"])
            if row["status"] == "rejected"
            else {"accepted": "Accepted candidate", "pending": "Pending"}[row["status"]]
        )
        text(draw, (934, y + 30), status, 18, color)
    current = next((row for row in rows if row["index"] == step), None)
    if step == 0:
        status_text = (
            f"PARSED  /  {len(parsed['objects'])} proposals ready for validation"
        )
    elif step == total_steps:
        status_text = f"EXPORT READY  /  {len(accepted)} candidates + {len(rejected)} rejection reasons"
    else:
        status_text = f"CHECK {step:02}  /  " + (
            short_reason(current["reason"])
            if current["status"] == "rejected"
            else "Class and geometry accepted"
        )
    text(draw, (38, 771), status_text, 25, GREEN if step == total_steps else TEXT, True)
    text(
        draw,
        (40, 817),
        f"{len(accepted)} kept     {len(rejected)} rejected     {len(pending)} pending",
        18,
        MUTED,
    )
    text(draw, (920, 815), "source_mode: replay", 17, MUTED)
    return canvas, {
        "processed": step,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "pending": len(pending),
    }


def main():
    demo.main()  # Refresh all source artifacts through process_one, not a drawing-only substitute.
    assets = HERE / "assets"
    original = load_image(HERE / "examples/input/road_scene.png")
    fixture_path = HERE / "examples/replies/road_scene.json"
    parsed = extract_json_value(fixture_path.read_text(encoding="utf-8"))
    classes = (
        (HERE / "examples/output/classes.txt").read_text(encoding="utf-8").splitlines()
    )
    accepted, rejected = validate_detections(
        parsed, classes, original.width, original.height
    )
    rows = decision_rows(parsed, accepted, rejected)
    record = json.loads(
        (HERE / "examples/output/candidates/road_scene.json").read_text(
            encoding="utf-8"
        )
    )
    yolo_lines = (
        (HERE / "examples/output/labels/road_scene.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert yolo_lines == [
        to_yolo_line(item, original.width, original.height) for item in accepted
    ]
    assert record["rejected"] == rejected and len(record["detections"]) == len(accepted)
    assert record["metadata"]["source_mode"] == "replay"
    review = load_image(HERE / "examples/output/review/road_scene.jpg")
    draw_decision_board(original, parsed, accepted, rejected, rows).save(
        assets / "candidate_decisions.png", optimize=True
    )
    draw_export_board(original, accepted, record, yolo_lines, review).save(
        assets / "export_artifacts.png", optimize=True
    )
    frames, stages = [], []
    for step in range(len(rows) + 1):
        frame, stage = animation_frame(original, parsed, classes, step, len(rows))
        frames.append(frame)
        stages.append(stage)
    durations = [1400, 1000, 1500, 1000, 1000, 1500, 2300]
    gif_path = assets / "annotation_walkthrough.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=2,
    )
    # Inspectable keyframes are decoded from the delivered GIF, including its palette.
    keyframes = HERE / "examples/gallery/keyframes"
    keyframes.mkdir(parents=True, exist_ok=True)
    with Image.open(gif_path) as gif:
        assert gif.n_frames == len(frames)
        for step in (0, 2, 5, 6):
            gif.seek(step)
            gif.convert("RGB").save(keyframes / f"step-{step:02}.png", optimize=True)
    manifest = {
        "source_mode": "replay",
        "model_inference_executed": False,
        "input_provenance": "programmatic synthetic scene + stored response fixture",
        "reproduce_command": "python gallery.py",
        "fixture": "examples/replies/road_scene.json",
        "validator": "labeler.extract_json_value + labeler.validate_detections + labeler.to_yolo_line",
        "proposed": len(rows),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "decisions": rows,
        "animation_stages": stages,
        "animation_duration_ms": sum(durations),
        "outputs": [
            "assets/candidate_decisions.png",
            "assets/export_artifacts.png",
            "assets/annotation_walkthrough.gif",
        ],
    }
    (HERE / "examples/gallery_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"gallery": manifest["outputs"], "animation_stages": stages}, indent=2
        )
    )


if __name__ == "__main__":
    main()
