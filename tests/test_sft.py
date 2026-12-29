"""Regression tests for image-only inference, ground-truth mapping and crop fusion."""

import json
import unittest
import labeler
from sft.ground import CATEGORIES, PROMPT, make_target, parse, shape, view
from sft.merge_views import merge
from sft.review_policy import agree

CFG = {"nms": 0.25, "edge": 3, "max_area": 1.0}


def rec(i=-1, boxes=(), status="ok"):
    region = (0, 0, 640, 480) if i < 0 else view(640, 480, "tile", i)
    return dict(
        k=i, name="scene.jpg", wh=[640, 480], boxes=list(boxes), region=region, status=status
    )


class SFT(unittest.TestCase):
    def test_baseline_prompt_and_resolution(self):
        self.assertEqual(labeler.grounding_prompt(CATEGORIES), PROMPT)
        self.assertEqual(shape(640, 480, "std"), labeler.grounding_size(640, 480))
        for m in ("std", "high", "tile"):
            for w, h in ((640, 480), (330, 640), (96, 640)):
                W, H = shape(w, h, m)
                self.assertEqual((W % 28, H % 28), (0, 0))
                self.assertLessEqual(W * H, 1003520)

    def test_negative_and_xyxy_round_trip(self):
        r = dict(wh=[640, 480], boxes=[])
        self.assertEqual(make_target(r, [868, 644]), "[]")
        r["boxes"] = [["person", 0, 0, 320, 240]]
        target = make_target(r, [868, 644])
        self.assertEqual(json.loads(target)[0]["bbox_2d"], [0, 0, 434, 322])
        final, bad = parse(target, (0, 0, 640, 480), (868, 644))
        self.assertEqual(final, r["boxes"])
        self.assertFalse(bad)

    def test_crop_offset(self):
        b, bad = parse(
            '[{"label":"bus","bbox_2d":[14,28,140,280]}]', (200, 110, 500, 510), (420, 560)
        )
        self.assertEqual(b, [["bus", 210, 130, 300, 310]])
        self.assertFalse(bad)

    def test_truncated_json_never_an_empty_background(self):
        with self.assertRaises(ValueError):
            parse('[{"label":"car","bbox_2d":[0,0,100,100]}', (0, 0, 640, 480), (868, 644))
        failed = merge(rec(status="invalid"), [rec(i) for i in range(4)], CFG)
        self.assertEqual(failed["status"], "invalid")

    def test_global_first_no_seam_duplicates(self):
        full = ["car", 50, 50, 120, 120]
        duplicate = ["car", 51, 51, 121, 121]
        internal = ["car", 330, 45, 371, 125]
        keep = ["bus", 0, 52, 48, 83]
        r = merge(
            rec(boxes=[full]), [rec(0, [internal, duplicate, keep]), rec(1), rec(2), rec(3)], CFG
        )
        self.assertEqual(r["boxes"], [full, keep])
        self.assertEqual(r["source"], ["full", "tile-0"])

    def test_one_crop_cannot_vote_twice(self):
        center = ["bus", 290, 220, 330, 260]
        crops = [rec(i, [center]) for i in range(4)]
        self.assertFalse(agree(rec(), rec(), crops, CFG)["boxes"])
        self.assertEqual(agree(rec(boxes=[center]), rec(), crops, CFG)["boxes"], [center])
        missing = [rec(i) for i in range(3)]
        with self.assertRaises(ValueError):
            merge(rec(), missing, CFG)
