"""Offline regression checks for the report and six-view replay."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree.ElementTree import fromstring

from study import report
from study.replay import replay


class MultiviewReport(unittest.TestCase):
    def test_matched_object_turnover(self):
        def frame(name, old, new):
            return {
                "id": name,
                "gt": [["car"], ["bus"]],
                "m": {
                    "extra": {"pairs": [[0, old, 0.8]]},
                    "extra_agree": {"pairs": [[0, new, 0.7]]},
                },
            }

        a, b = frame("a", 0, 1), frame("b", 0, 0)
        counts = {x["label"]: x for x in report.count_matches([a, b])}
        self.assertEqual(counts["car"]["standard_only"], 1)
        self.assertEqual(counts["bus"]["six_only"], 1)
        self.assertEqual(counts["all"]["both"], 1)
        self.assertEqual(counts["all"]["neither"], 1)
        with self.assertRaises(ValueError):
            report.count_matches([a, a])

    def test_snapshot_metrics_and_svg(self):
        rows = report.read(report.REF / "test_metrics.csv")
        test = report.metrics(rows, 1000, 3774)
        overlap = report.read(report.OVERLAP)
        report.check_overlap(overlap, test)
        svg = report.render(test, overlap[-1])
        self.assertEqual(svg, report.CHART.read_text(encoding="utf-8"))
        fromstring(svg)
        rows[0]["tp"] = "0"
        with self.assertRaises(ValueError):
            report.metrics(rows, 1000, 3774)

    def test_fixture_routes_and_queue(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "six"
            kept = replay(out)
            self.assertEqual(len(kept), 3)
            self.assertNotIn("bus", [c for c, _ in kept])
            self.assertEqual(len((out / "labels/road_scene.txt").read_text().splitlines()), 3)
            result = json.loads((out / "candidates/road_scene.json").read_bytes())
            self.assertEqual(result["model"], "synthetic-replay")
            self.assertTrue(result["needs_human_review"])
            self.assertEqual(len(result["views"]), 6)
            with (out / "review_queue.csv").open(encoding="utf-8-sig", newline="") as f:
                queue = list(csv.DictReader(f))
            self.assertEqual(len(queue), 1)
            self.assertEqual(queue[0]["boxes"], "3")
            self.assertTrue((out / queue[0]["candidate"]).is_file())
            self.assertTrue((out / "review/road_scene.jpg").is_file())
