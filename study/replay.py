"""Offline six-view replay on the synthetic road scene. Never contacts a model."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image
from sft import annotate
from sft.ground import make_target, shape, view
from study.review import priority

SCENE = Path(__file__).resolve().parents[1] / "examples" / "input" / "road_scene.png"

# Deliberately authored in the original image's pixel coordinates.
BLUE = ["car", 206, 304, 414, 456]
YELLOW = ["car", 552, 246, 684, 352]
WALKER = ["person", 748, 265, 818, 418]
UNSUPPORTED = ["bus", 340, 60, 445, 140]
FIXTURES = [
    ("std", 0, [BLUE, YELLOW, UNSUPPORTED]),
    ("high", 0, [BLUE, WALKER]),
    ("tile", 0, []),
    ("tile", 1, []),
    ("tile", 2, [BLUE]),
    ("tile", 3, [YELLOW, WALKER]),
]


def response(mode, k, boxes):
    # Simulate only the transport response. The client still resizes, parses,
    # inverse-projects, associates candidates and writes normal output files.
    l, t, r, b = view(960, 540, mode, k)
    wh = r - l, b - t
    local = [[c, x - l, y - t, x2 - l, y2 - t] for c, x, y, x2, y2 in boxes]
    text = make_target({"wh": wh, "boxes": local}, shape(*wh, mode))
    reply = Mock()
    reply.json.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": text}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    }
    return reply


def replay(dest):
    with TemporaryDirectory() as tmp, Image.open(SCENE) as image:
        if image.size != (960, 540):
            raise ValueError("Fixture scene dimensions have changed")
        image.save(Path(tmp) / SCENE.name)
        replies = [response(*args) for args in FIXTURES]
        with patch("sft.predict.requests.post", side_effect=replies) as endpoint:
            counts = annotate.run(tmp, dest, mode="agree", model="synthetic-replay", workers=1)
        if endpoint.call_count != 6 or counts != {"ok": 1}:
            raise ValueError("Incomplete fixture replay")
    priority(dest)
    record = json.loads((dest / "candidates" / "road_scene.json").read_bytes())
    sources = [(item["label"], item["view"]) for item in record["detections"]]
    expected = [("car", "std+high"), ("car", "std+crop"), ("person", "high+crop")]
    if sorted(sources) != sorted(expected):
        raise ValueError(f"Unexpected association: {sources}")
    return sources


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True, help="Must be a new directory")
    out = ap.parse_args().output_dir
    print("Synthetic replies only; no inference. Accepted:", replay(out))
    print("Review:", out / "review_queue.csv")
