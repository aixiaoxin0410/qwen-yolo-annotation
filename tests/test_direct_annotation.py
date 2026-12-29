import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
from PIL import Image
from sft import annotate
from sft.ground import view


class DirectCLI(unittest.TestCase):
    def test_all_views_use_one_model(self):
        def reply(name, model, mode, k, limit, image):
            boxes = [["bus", 100, 110, 160, 150]] if mode != "tile" or k == 0 else []
            return dict(
                status="ok",
                name=name,
                wh=image.size,
                boxes=boxes,
                region=view(*image.size, mode, k),
                k=k,
            )

        with tempfile.TemporaryDirectory() as tmp, patch(
            "sft.annotate.infer", side_effect=reply
        ) as call:
            src = Path(tmp) / "in"
            src.mkdir()
            Image.new("RGB", (640, 480)).save(src / "test.png")
            for mode, n in [("std", 1), ("high", 1), ("tile", 5), ("agree", 6)]:
                out = Path(tmp) / mode
                stats = annotate.run(src, out, mode)
                self.assertEqual(stats["ok"], 1)
                self.assertEqual(call.call_count, n)
                self.assertTrue(all(x.args[1] == "lora" for x in call.call_args_list))
                call.reset_mock()
                self.assertEqual(len((out / "labels/test.txt").read_text().splitlines()), 1)
                self.assertTrue(
                    json.loads((out / "candidates/test.json").read_bytes())["needs_human_review"]
                )
                self.assertTrue((out / "review/test.jpg").exists())

    def test_do_not_turn_failure_into_negative(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "sft.annotate.infer", return_value=dict(status="invalid", boxes=[])
        ):
            src = Path(tmp) / "in"
            src.mkdir()
            Image.new("RGB", (640, 480)).save(src / "test.png")
            out = Path(tmp) / "out"
            self.assertEqual(annotate.run(src, out)["failed"], 1)
            self.assertTrue((out / "errors/test.json").exists())
            self.assertFalse((out / "labels/test.txt").exists())
