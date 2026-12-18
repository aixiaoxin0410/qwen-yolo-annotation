import unittest
from fuse import merge
from benchmark.score import match


class FusionTests(unittest.TestCase):
    def test_support_and_detector_only(self):
        boxes = [
            ["car", 0, 0, 10, 10, 0.4],
            ["bus", 20, 20, 60, 60, 0.9],
            ["bus", 80, 80, 90, 90, 0.89],
        ]
        q = [["car", 0, 0, 10, 10]]
        self.assertEqual(merge(q, boxes), [boxes[0] + [True], boxes[1] + [False]])
        self.assertEqual(merge([], boxes), [boxes[1] + [False]])

    def test_no_cross_class_or_many_to_one(self):
        q = [["person", 0, 0, 10, 10]]
        d = [
            ["person", 1, 1, 11, 11, 0.56],
            ["person", 0, 0, 10, 10, 0.47],
            ["car", 0, 0, 10, 10, 0.82],
        ]
        self.assertEqual(merge(q, d), [d[1] + [True]])
        self.assertEqual(len(match(d, q, 0.50)), 1)

    def test_exact_threshold(self):
        self.assertEqual(len(match([["car", 0, 0, 5, 10]], [["car", 0, 0, 10, 10]])), 1)
        with self.assertRaises(ValueError):
            merge([], [], 0.7, 0.6)
