import io
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from PIL import Image
import labeler as l


class NativeGrounding(unittest.TestCase):
    def test_alignment_and_inverse(self):
        w, h = l.grounding_size(640, 480)
        self.assertEqual((w, h), (868, 644))
        text = json.dumps([{"bbox_2d": [0, 0, w / 2, h], "label": "car"}])
        parsed = l.parse_grounding(text, 640, 480)
        valid, bad = l.validate_detections(parsed, ("car",), 640, 480)
        self.assertFalse(bad)
        self.assertEqual(valid[0].bbox_xyxy, (0, 0, 320, 480))
        self.assertEqual(
            l.to_yolo_line(valid[0], 640, 480), "0 0.250000 0.500000 0.500000 1.000000"
        )

    def test_strict_complete_json_only(self):
        for raw in [
            '[{"label":"x","label":"y"}]',
            "[] trailing",
            "[",
            "{}",
            '[{"bbox_2d":[0,1,2,NaN]}]',
            "null",
            "",
        ]:
            with self.assertRaises(ValueError):
                l.parse_grounding(raw, 640, 480)
        fence = chr(96) * 3
        self.assertEqual(l.parse_grounding(fence + "json\n[]\n" + fence, 300, 300)["objects"], [])

    def test_reject_schema_and_geometry(self):
        raw = '[{"label":"car","bbox":[0,0,50,50]}, {"label":"car","bbox_2d":[-1,2,80,80]}]'
        valid, bad = l.validate_detections(l.parse_grounding(raw, 640, 480), ("car",), 640, 480)
        self.assertFalse(valid)
        self.assertEqual(len(bad), 2)

    def test_protocol_separates_runs_and_examples(self):
        old = l.QwenVLClient("a", "b")
        new = l.QwenVLClient("a", "b", protocol="grounding")
        self.assertNotEqual(l.build_run_settings(old), l.build_run_settings(new))
        with self.assertRaises(ValueError):
            l.build_run_settings(new, shots=1)

    @patch("labeler.requests.post")
    def test_image_first_inference_and_export(self, request):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "in"
            folder.mkdir()
            path = folder / "test.png"
            Image.new("RGB", (640, 480)).save(path)
            response = '[{"label":"bus","bbox_2d":[0,0,868,644]}]'
            request.return_value.json.return_value = {
                "choices": [{"message": {"content": response}, "finish_reason": "stop"}]
            }
            client = l.QwenVLClient("a", "b", protocol="grounding")
            result = l.process_one(path, folder, root / "out", client, ("person", "bus"))
            self.assertEqual(result["accepted"], 1)
            data = json.loads((root / "out/candidates/test.json").read_bytes())
            self.assertEqual(data["metadata"]["input_file_sha256"], l._digest(path.read_bytes()))
            msg = request.call_args.kwargs["json"]["messages"]
            self.assertEqual(len(msg), 1)
            parts = msg[0]["content"]
            self.assertIn("person and bus", parts[1]["text"])
            raw = base64.b64decode(parts[0]["image_url"]["url"].split(",")[1])
            with Image.open(io.BytesIO(raw)) as im:
                self.assertEqual(im.size, (868, 644))
            self.assertEqual(
                (root / "out/labels/test.txt").read_text().strip(),
                "1 0.500000 0.500000 1.000000 1.000000",
            )
