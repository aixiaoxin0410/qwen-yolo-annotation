"""CPU-only proof that augmented targets and the new pixel exports stay in bounds."""

import unittest, math, json
import tempfile
from pathlib import Path
from PIL import Image
from study.augment import build
from study.export import write_one
from study.review import priority
import csv


class StudyTests(unittest.TestCase):
    def test_evaluation_directory_does_not_depend_on_working_directory(self):
        from study import extra_eval

        self.assertEqual(extra_eval.ROOT, Path(extra_eval.__file__).resolve().parent)

    def test_review_both_formats_and_unreadable_image(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = {
                "candidates/a/one.json": dict(
                    image="a/one.jpg",
                    model="Florence",
                    project_finetuned=True,
                    width=400,
                    height=300,
                    status="ok",
                    boxes=[["person", 50, 50, 100, 200]],
                ),
                "candidates/b/one.json": dict(
                    image="b/one.jpg",
                    method="agree",
                    image_size=dict(width=400, height=300),
                    status="ok",
                    detections=[dict(bbox_xyxy=[0, 0, 20, 20])],
                ),
                "errors/missing.json": dict(image="=broken.jpg", error="Unreadable"),
            }
            for name, item in data.items():
                f = root / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(item), encoding="utf8")
            self.assertEqual(priority(root), {1: 1, 2: 1, 3: 1})
            with (root / "review_queue.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["image"] for r in rows], ["'=broken.jpg", "b/one.jpg", "a/one.jpg"])
            self.assertEqual(rows[1]["small"], "1")
            self.assertEqual(rows[2]["method"], "Florence-full")
            with self.assertRaises(FileExistsError):
                priority(root)

    def test_incomplete_review_is_not_written(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                priority(root)
            self.assertFalse((root / "review_queue.csv").exists())

    def test_two_epochs_share_exactly_one_or_two_global_views(self):
        row = {
            "name": "one.jpg",
            "wh": [640, 480],
            "boxes": [["car", 0, 0, 340, 128], ["bus", 610, 452, 640, 480]],
        }
        results = []
        for j in range(20):
            row["name"] = str(j) + ".jpg"
            entries = [build(row, j, e) for e in (0, 1)]
            self.assertTrue(any(v["wh"] == row["wh"] for v in entries))
            self.assertEqual(entries, [build(row, j, e) for e in (0, 1)])
            for v in entries:
                if v["original"] != v["wh"]:
                    results.append(v)
                w, h = v["wh"]
                for _, l, t, r, b in v["boxes"]:
                    self.assertTrue(0 <= l < r <= w and 0 <= t < b <= h)
                self.assertTrue(all(x > 0 and x % 28 == 0 for x in v["canvas"]))
        self.assertTrue(results)

    def test_negative_is_not_relabelled(self):
        for epoch in [0, 1]:
            self.assertFalse(
                build({"name": "a.jpg", "wh": [320, 500], "boxes": []}, 5100, epoch)["boxes"]
            )

    def test_accepted_box_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            row = dict(
                name="v.jpg",
                wh=[400, 300],
                boxes=[["person", 100.0, 0.0, 300.0, 300.0]],
                status="ok",
            )
            self.assertEqual(
                write_one(base, Image.new("RGB", (400, 300)), row, "example", [row]), 1
            )
            self.assertTrue(
                json.loads((base / "candidates/v.json").read_bytes())["needs_human_review"]
            )
            self.assertEqual(
                (base / "labels/v.txt").read_text().strip(), "0 0.500000 0.500000 0.500000 1.000000"
            )

    def test_no_empty_labels_on_parse_failure(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            row = dict(name="v.jpg", wh=[64, 64], boxes=[], status="invalid")
            write_one(base, Image.new("RGB", (64, 64)), row, "example", [row])
            self.assertTrue((base / "errors/v.json").is_file())
            self.assertFalse((base / "labels/v.txt").exists())
