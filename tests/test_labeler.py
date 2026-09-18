from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from PIL import Image
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labeler import (
    Detection,
    FewShotExample,
    QwenVLClient,
    build_run_settings,
    extract_json_value,
    image_content_hash,
    load_few_shot_pool,
    load_image,
    prepare_run,
    process_one,
    select_examples,
    to_yolo_line,
    validate_detections,
    write_run_summary,
)

VALID = (
    '{"coordinate_system":"pixels","objects":[{"label":"car","bbox":[10,10,80,60]}]}'
)
EMPTY = '{"coordinate_system":"pixels","objects":[]}'


class ReplayClient:
    model = "unit-test-fixture"

    def __init__(self, response=VALID):
        self.response = response
        self.calls = 0

    def infer(self, target_image, prompt, examples):
        self.calls += 1
        return self.response


class SchemaTests(unittest.TestCase):
    def test_rejects_false_empty_labels_and_inner_json_salvage(self):
        invalid = [
            "{}",
            '{"error":"refused"}',
            '{"objects":[]}',
            "[]",
            VALID[:-1],
            VALID + "\n" + EMPTY,
            "prefix " + VALID,
            '{"coordinate_system":"normalized","objects":[]}',
            '{"coordinate_system":"pixels","objects":[],"objects":[]}',
        ]
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                extract_json_value(raw)
        self.assertEqual(
            extract_json_value("```json\n" + EMPTY + "\n```")["objects"], []
        )

    def test_rejects_non_json_and_overflow_numbers(self):
        for number in ("NaN", "Infinity", "1e999"):
            raw = VALID.replace("10,10,80,60", f"{number},10,80,60")
            with self.subTest(number=number), self.assertRaises(ValueError):
                extract_json_value(raw)

    def test_strict_boxes_deduplication_and_yolo_conversion(self):
        parsed = extract_json_value(VALID)
        parsed["objects"].extend(
            [
                {"label": "car", "bbox": [11, 11, 79, 59]},
                {"label": "person", "bbox": [10, 10, 80, 60]},
                {"label": "car", "bbox": [-1, 10, 80, 60]},
                {"label": "car", "bbox": [True, 10, 80, 60]},
                {"label": "car", "bbox": ["1", 10, 80, 60]},
            ]
        )
        good, bad = validate_detections(parsed, ["car"], 100, 80)
        self.assertEqual((len(good), len(bad)), (1, 5))
        self.assertEqual(
            to_yolo_line(good[0], 100, 80), "0 0.450000 0.437500 0.700000 0.625000"
        )
        with self.assertRaises(ValueError):
            validate_detections(parsed, ["car", "CAR"], 100, 80)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs"
        self.outputs = self.root / "outputs"
        self.inputs.mkdir()
        self.image = self.inputs / "one.png"
        Image.new("RGB", (100, 80), (90, 100, 110)).save(self.image)
        self.client = ReplayClient()
        self.classes = ["car"]

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self, **settings):
        return prepare_run(
            self.inputs,
            self.outputs,
            self.classes,
            build_run_settings(self.client, source_mode="replay", **settings),
        )

    def process(self, **kwargs):
        return process_one(
            self.image,
            self.inputs,
            self.outputs,
            self.client,
            self.classes,
            source_mode="replay",
            **kwargs,
        )

    def test_collision_is_rejected_before_any_output(self):
        Image.new("RGB", (100, 80)).save(self.inputs / "one.jpg")
        with self.assertRaisesRegex(ValueError, "collision"):
            self.prepare()
        self.assertFalse(self.outputs.exists())

    def test_output_inside_inputs_is_rejected(self):
        self.outputs = self.inputs / "generated"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.prepare()
        self.assertFalse(self.outputs.exists())

    def test_different_input_set_cannot_leave_stale_labels(self):
        self.process()
        other = self.root / "different_inputs"
        other.mkdir()
        Image.new("RGB", (100, 80)).save(other / "new.png")
        with self.assertRaisesRegex(ValueError, "input image set changed"):
            prepare_run(
                other,
                self.outputs,
                self.classes,
                build_run_settings(self.client, source_mode="replay"),
            )
        self.assertTrue((self.outputs / "labels/one.txt").exists())
        self.assertFalse((self.outputs / "labels/new.txt").exists())

    def test_class_order_and_prompt_changes_cannot_reuse_output(self):
        self.classes = ["car", "person"]
        self.prepare()
        self.classes.reverse()
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self.prepare()
        self.classes.reverse()
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self.prepare(extra_prompt="different policy")
        self.assertEqual((self.outputs / "classes.txt").read_text(), "car\nperson\n")

    def test_success_is_committed_with_replay_provenance_then_skipped(self):
        context = self.prepare()
        first = self.process(config_fingerprint=context.config_fingerprint)
        second = self.process(config_fingerprint=context.config_fingerprint)
        self.assertEqual(
            (first["status"], second["status"], self.client.calls),
            ("success", "skipped", 1),
        )
        record = json.loads((self.outputs / "candidates/one.json").read_text())
        self.assertTrue(record["needs_human_review"])
        self.assertEqual(record["metadata"]["source_mode"], "replay")
        self.assertEqual(
            (self.outputs / "labels/one.txt").read_text().strip(),
            "0 0.450000 0.437500 0.700000 0.625000",
        )
        summary = write_run_summary(
            self.outputs, [first, second], "replay", context.config_fingerprint
        )
        self.assertEqual(summary["counts"], {"success": 1, "failed": 0, "skipped": 1})

    def test_missing_or_corrupt_artifact_is_regenerated(self):
        self.process()
        (self.outputs / "review/one.jpg").unlink()
        self.assertEqual(self.process()["status"], "success")
        (self.outputs / "labels/one.txt").write_text("corrupted")
        self.assertEqual(self.process()["status"], "success")
        self.assertEqual(self.client.calls, 3)

    def test_changed_input_requires_overwrite(self):
        self.process()
        Image.new("RGB", (100, 80), (1, 2, 3)).save(self.image)
        self.assertEqual(self.process()["status"], "failed")
        self.assertEqual(self.process(overwrite=True)["status"], "success")
        self.assertFalse((self.outputs / "errors/one.json").exists())

    def test_invalid_response_and_all_rejected_do_not_create_negative_labels(self):
        for index, raw in enumerate(
            (
                "{}",
                VALID.replace('"car"', '"unknown"'),
                VALID.replace("10,10,80,60", "0.1,0.1,0.8,0.8"),
            )
        ):
            self.outputs = self.root / f"invalid-{index}"
            self.client.response = raw
            result = self.process()
            self.assertEqual(result["status"], "failed")
            self.assertFalse((self.outputs / "labels/one.txt").exists())
            self.assertTrue((self.outputs / "errors/one.json").exists())

    def test_explicit_no_objects_creates_review_required_negative_candidate(self):
        self.client.response = EMPTY
        self.assertEqual(self.process()["status"], "success")
        self.assertEqual((self.outputs / "labels/one.txt").read_text(), "")
        self.assertTrue(
            json.loads((self.outputs / "candidates/one.json").read_text())[
                "needs_human_review"
            ]
        )

    def test_corrupt_image_isolated_from_valid_image(self):
        context = self.prepare()
        bad_image = self.inputs / "bad.png"
        bad_image.write_bytes(b"not an image")
        failed = process_one(
            bad_image,
            self.inputs,
            self.outputs,
            self.client,
            self.classes,
            source_mode="replay",
            config_fingerprint=context.config_fingerprint,
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(
            self.process(config_fingerprint=context.config_fingerprint)["status"],
            "success",
        )

    def test_same_pixels_in_fewshot_pool_are_refused_before_inference(self):
        seed_root = self.root / "seeds"
        (seed_root / "images").mkdir(parents=True)
        (seed_root / "labels").mkdir()
        load_image(self.image).save(seed_root / "images/copy.bmp")
        (seed_root / "labels/copy.txt").write_text("0 0.5 0.5 0.4 0.4\n")
        pool = load_few_shot_pool(seed_root, self.classes)
        result = self.process(example_pool=pool, shots=1)
        self.assertEqual(result["status"], "failed")
        self.assertIn("leakage", result["error"])
        self.assertEqual(self.client.calls, 0)

    def test_bad_ground_truth_extending_outside_image_is_refused(self):
        seed_root = self.root / "seeds"
        (seed_root / "images").mkdir(parents=True)
        (seed_root / "labels").mkdir()
        load_image(self.image).save(seed_root / "images/example.png")
        (seed_root / "labels/example.txt").write_text("0 0.0 0.0 0.5 0.5\n")
        with self.assertRaisesRegex(ValueError, "outside"):
            load_few_shot_pool(seed_root, self.classes)

    def test_api_retries_transient_errors_and_rejects_truncated_reply(self):
        response = Mock()
        response.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": VALID}}]
        }
        client = QwenVLClient(
            "http://localhost:8000/v1/chat/completions", "test", retries=1
        )
        with patch(
            "labeler.requests.post", side_effect=[requests.ConnectionError(), response]
        ) as post, patch("labeler.time.sleep"):
            self.assertEqual(client.infer(self.image, "prompt", []), VALID)
            self.assertEqual(post.call_count, 2)
        response.json.return_value["choices"][0]["finish_reason"] = "length"
        with patch(
            "labeler.requests.post", return_value=response
        ), self.assertRaisesRegex(ValueError, "truncation"):
            client.infer(self.image, "prompt", [])

    def test_api_does_not_retry_permanent_http_failure(self):
        response = Mock(status_code=400)
        failure = requests.HTTPError(response=response)
        client = QwenVLClient("http://localhost:8000", "test", retries=2)
        with patch("labeler.requests.post", side_effect=failure) as post, patch(
            "labeler.time.sleep"
        ) as sleep:
            with self.assertRaises(RuntimeError):
                client.infer(self.image, "prompt", [])
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()


class SelectionTests(unittest.TestCase):
    def test_selection_is_reproducible_and_does_not_depend_on_batch_order(self):
        pool = [
            FewShotExample(
                Path(f"{i}.png"),
                Path(f"{i}.txt"),
                100,
                80,
                {"coordinate_system": "pixels", "objects": []},
                str(i),
            )
            for i in range(8)
        ]
        for strategy in ("fixed", "random", "round_robin"):
            first = select_examples(pool, 3, strategy, "sub/target.png", 42, "target")
            select_examples(pool, 3, strategy, "other.png", 42, "other")
            second = select_examples(pool, 3, strategy, "sub/target.png", 42, "target")
            self.assertEqual(first, second)
            self.assertEqual(len({item.content_sha256 for item in first}), 3)


if __name__ == "__main__":
    unittest.main()
