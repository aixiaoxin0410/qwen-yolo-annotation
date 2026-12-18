"""Qwen candidate annotation with explicit review and reproducible run boundaries.

The saved YOLO files are candidates, not verified training labels. This module
also accepts replay clients for offline demonstrations; source_mode records that
distinction in every result.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Sequence

import requests
from PIL import Image, ImageDraw, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class FewShotExample:
    image_path: Path
    label_path: Path
    width: int
    height: int
    annotation: dict[str, Any]
    content_sha256: str


@dataclass(frozen=True)
class RunContext:
    input_root: Path
    output_root: Path
    image_paths: tuple[Path, ...]
    config_fingerprint: str


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".partial-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_image(path: Path) -> Image.Image:
    """Use the same EXIF orientation and RGB pixels for prompts and review images."""
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def image_content_hash(image: Image.Image) -> str:
    return _digest(f"RGB:{image.width}:{image.height}:".encode() + image.tobytes())


def encode_image_data_url(path: Path) -> str:
    buffer = io.BytesIO()
    load_image(path).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def validate_classes(classes: Sequence[str]) -> tuple[str, ...]:
    names = tuple(classes)
    if not names or any(
        not isinstance(x, str)
        or not x.strip()
        or x != x.strip()
        or "\n" in x
        or "\r" in x
        for x in names
    ):
        raise ValueError("classes must contain nonempty, trimmed single-line names")
    if len({x.casefold() for x in names}) != len(names):
        raise ValueError(
            "class names must be unique, including case-insensitive duplicates"
        )
    return names


def build_prompt(
    width: int, height: int, classes: Sequence[str], extra: str = ""
) -> str:
    prompt = (
        "Create candidate bounding boxes for the final TARGET image only. "
        "Human-verified examples, if present, demonstrate the annotation policy.\n"
        f"TARGET size: width={width}, height={height} pixels.\n"
        f"Allowed classes: {json.dumps(list(classes), ensure_ascii=False)}.\n"
        'Return exactly {"coordinate_system":"pixels","objects":[{"label":"class name","bbox":[xmin,ymin,xmax,ymax]}]}.\n'
        "Use original TARGET pixel coordinates, never normalized 0-1 or 0-1000 coordinates. "
        f"Require 0 <= xmin < xmax <= {width} and 0 <= ymin < ymax <= {height}. "
        "Include no confidence scores or other fields. If no allowed object is visible, "
        'return {"coordinate_system":"pixels","objects":[]}. No prose. '
        "Do not copy example coordinates to the TARGET."
    )
    return prompt + ("\nTask note: " + extra.strip() if extra.strip() else "")


def extract_json_value(text: str) -> dict[str, Any]:
    """Accept one complete JSON object, optionally wrapped in one Markdown fence.

    Never salvage inner objects or arrays from truncated model responses.
    """
    if not isinstance(text, str):
        raise ValueError("model response must be a string")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if (
            len(lines) < 3
            or lines[0].strip().lower() not in {"```", "```json"}
            or lines[-1].strip() != "```"
        ):
            raise ValueError("incomplete or unsupported JSON code fence")
        cleaned = "\n".join(lines[1:-1]).strip()
    try:

        def reject_constant(value: str) -> None:
            raise ValueError(f"non-JSON numeric constant: {value}")

        def unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in items:
                if key in result:
                    raise ValueError(f"duplicate JSON key: {key}")
                result[key] = value
            return result

        def finite_float(value: str) -> float:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("numeric value exceeds finite float range")
            return number

        value = json.loads(
            cleaned,
            parse_constant=reject_constant,
            parse_float=finite_float,
            object_pairs_hook=unique_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("response is not one complete JSON object") from exc
    _as_objects(value)
    return value


def _as_objects(parsed: Any) -> list[Any]:
    if not isinstance(parsed, dict) or set(parsed) != {"coordinate_system", "objects"}:
        raise ValueError("JSON must contain exactly coordinate_system and objects")
    if parsed["coordinate_system"] != "pixels":
        raise ValueError("coordinate_system must explicitly be pixels")
    if not isinstance(parsed["objects"], list):
        raise ValueError(
            "objects must be an array; only an explicit empty array means no objects"
        )
    return parsed["objects"]


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def validate_detections(
    parsed: Any,
    classes: Sequence[str],
    width: int,
    height: int,
    min_side_px: float = 4.0,
    min_area_ratio: float = 0.00005,
    duplicate_iou: float = 0.90,
) -> tuple[list[Detection], list[dict[str, Any]]]:
    names = validate_classes(classes)
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    lookup = {name.casefold(): (index, name) for index, name in enumerate(names)}
    accepted: list[Detection] = []
    rejected: list[dict[str, Any]] = []
    for item in _as_objects(parsed):
        try:
            if not isinstance(item, dict) or set(item) != {"label", "bbox"}:
                raise ValueError("each object must contain exactly label and bbox")
            if (
                not isinstance(item["label"], str)
                or item["label"].casefold() not in lookup
            ):
                raise ValueError("label is not an allowed class")
            box = item["bbox"]
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(x) not in (int, float) for x in box)
            ):
                raise ValueError("bbox must contain four JSON numbers")
            if not all(math.isfinite(x) for x in box):
                raise ValueError("bbox coordinates must be finite")
            x1, y1, x2, y2 = (float(x) for x in box)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("bbox coordinates are unordered or outside the image")
            if x2 - x1 < min_side_px or y2 - y1 < min_side_px:
                raise ValueError("bbox is below the minimum side length")
            if (x2 - x1) * (y2 - y1) / (width * height) < min_area_ratio:
                raise ValueError("bbox is below the minimum area")
            class_id, label = lookup[item["label"].casefold()]
            candidate = Detection(class_id, label, (x1, y1, x2, y2))
            if any(
                old.class_id == class_id
                and box_iou(old.bbox_xyxy, candidate.bbox_xyxy) >= duplicate_iou
                for old in accepted
            ):
                raise ValueError("duplicate overlapping same-class box")
            accepted.append(candidate)
        except (ValueError, TypeError, OverflowError) as exc:
            rejected.append({"raw": item, "reason": str(exc)})
    return accepted, rejected


def to_yolo_line(detection: Detection, width: int, height: int) -> str:
    x1, y1, x2, y2 = detection.bbox_xyxy
    return f"{detection.class_id} {(x1+x2)/(2*width):.6f} {(y1+y2)/(2*height):.6f} {(x2-x1)/width:.6f} {(y2-y1)/height:.6f}"


def _check_output_collisions(paths: Sequence[Path], root: Path) -> None:
    seen: dict[str, Path] = {}
    for path in paths:
        key = path.relative_to(root).with_suffix(".txt").as_posix().casefold()
        if key in seen:
            raise ValueError(
                f"YOLO output name collision: {seen[key]} and {path}; rename the input images"
            )
        seen[key] = path


def load_few_shot_pool(seed_root: Path, classes: Sequence[str]) -> list[FewShotExample]:
    names = validate_classes(classes)
    image_root = seed_root.resolve() / "images"
    label_root = seed_root.resolve() / "labels"
    if not image_root.is_dir() or not label_root.is_dir():
        raise ValueError("few-shot directory must contain images/ and labels/")
    paths = sorted(
        p
        for p in image_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    _check_output_collisions(paths, image_root)
    pool: list[FewShotExample] = []
    hashes: set[str] = set()
    for path in paths:
        image = load_image(path)
        digest = image_content_hash(image)
        if digest in hashes:
            raise ValueError(f"duplicate image content in few-shot pool: {path}")
        hashes.add(digest)
        label_path = label_root / path.relative_to(image_root).with_suffix(".txt")
        objects: list[dict[str, Any]] = []
        for number, line in enumerate(
            label_path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if not line.strip():
                continue
            parts = line.split()
            try:
                if len(parts) != 5:
                    raise ValueError("expected five columns")
                values = [float(part) for part in parts]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("non-finite value")
                class_value, xc, yc, bw, bh = values
                class_id = int(class_value)
                if class_value != class_id or not 0 <= class_id < len(names):
                    raise ValueError("invalid class id")
                if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    raise ValueError("invalid normalized coordinates")
                xyxy = [xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2]
                if min(xyxy) < -1e-6 or max(xyxy) > 1 + 1e-6:
                    raise ValueError("box extends outside the image")
                box = [
                    min(1.0, max(0.0, value)) * dimension
                    for value, dimension in zip(
                        xyxy, (image.width, image.height, image.width, image.height)
                    )
                ]
                objects.append({"label": names[class_id], "bbox": box})
            except (ValueError, OverflowError) as exc:
                raise ValueError(
                    f"invalid YOLO example {label_path}:{number}: {exc}"
                ) from exc
        pool.append(
            FewShotExample(
                path,
                label_path,
                image.width,
                image.height,
                {"coordinate_system": "pixels", "objects": objects},
                digest,
            )
        )
    if not pool:
        raise ValueError("few-shot example pool is empty")
    return pool


def select_examples(
    pool: Sequence[FewShotExample],
    shots: int,
    strategy: str,
    target_key: str,
    seed: int,
    target_content_hash: str,
) -> list[FewShotExample]:
    if shots < 0 or shots > len(pool):
        raise ValueError("shots must be between zero and the number of examples")
    if shots == 0:
        return []
    if any(example.content_sha256 == target_content_hash for example in pool):
        raise ValueError(
            "target image content also occurs in the few-shot pool; ground-truth leakage refused"
        )
    if strategy == "fixed":
        return list(pool[:shots])
    if strategy == "random":
        return random.Random(f"{seed}:{target_key}").sample(list(pool), shots)
    if strategy == "round_robin":
        start = int(_digest(f"{seed}:{target_key}".encode()), 16) % len(pool)
        return [pool[(start + offset) % len(pool)] for offset in range(shots)]
    raise ValueError(f"unknown example strategy: {strategy}")


def grounding_size(width: int, height: int) -> tuple[int, int]:
    """Align with Qwen2.5-VL's 28-pixel grid before requesting absolute boxes."""
    if min(width, height) < 1:
        raise ValueError("invalid image dimensions")
    scale = math.sqrt((640 * 896) / (width * height))
    w, h = (max(28, 28 * round(d * scale / 28)) for d in (width, height))
    if w * h > 1003520 or max(w, h) > 200 * min(w, h):
        raise ValueError("unsupported image aspect ratio")
    return w, h


def grounding_prompt(classes: Sequence[str], extra: str = "") -> str:
    names = validate_classes(classes)
    objects = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    example = json.dumps(names[0], ensure_ascii=False)
    return (
        f"Detect all instances of {objects} in the image. Output the bounding boxes "
        'in JSON format as a list of {"bbox_2d": [x1, y1, x2, y2], "label": '
        + example + '} objects. Use only the labels ' + ", ".join(names)
        + ". Return [] if none are present."
        + ("\nTask note: " + extra.strip() if extra.strip() else "")
    )


def parse_grounding(text: str, width: int, height: int) -> dict[str, Any]:
    """Decode one full array, map to original pixels and keep invalid items for review."""
    if not isinstance(text, str):
        raise ValueError("grounding response must be a string")
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if (len(lines) < 3 or lines[0].strip().lower() not in {"```", "```json"}
                or lines[-1].strip() != "```"):
            raise ValueError("invalid grounding code fence")
        text = "\n".join(lines[1:-1]).strip()
    # Reuse the strict parser, including its duplicate-key and finite-number checks.
    parsed = extract_json_value('{"coordinate_system":"pixels","objects":' + text + '}')
    w, h = grounding_size(width, height)
    for item in parsed["objects"]:
        if not isinstance(item, dict):
            continue
        if set(item) != {"label", "bbox_2d"}:
            item["schema_error"] = True
            continue
        box = item["bbox_2d"]
        if (isinstance(box, list) and len(box) == 4
                and all(type(v) in (int, float) for v in box)):
            item["bbox"] = [v * width / w if i % 2 == 0 else v * height / h
                            for i, v in enumerate(box)]
            del item["bbox_2d"]
    return parsed


class QwenVLClient:
    def __init__(
        self,
        api_url: str,
        model: str,
        timeout_s: float = 90.0,
        retries: int = 2,
        api_key: str = "",
        max_tokens: int = 1024,
        protocol: str = "standard",
    ):
        if protocol not in ("standard", "grounding"):
            raise ValueError("unsupported annotation protocol")
        self.protocol = protocol
        if timeout_s <= 0 or retries < 0 or max_tokens < 1:
            raise ValueError(
                "timeout/max_tokens must be positive and retries nonnegative"
            )
        self.api_url, self.model = api_url, model
        self.timeout_s, self.retries = timeout_s, retries
        self.api_key, self.max_tokens = api_key, max_tokens

    def infer(
        self, target_image: Path, prompt: str, examples: Sequence[FewShotExample]
    ) -> str:
        if self.protocol == "grounding":
            if examples:
                raise ValueError("grounding supports zero-shot only")
            image = load_image(target_image)
            buffer = io.BytesIO()
            image.resize(grounding_size(*image.size), Image.Resampling.LANCZOS).save(
                buffer, format="PNG", compress_level=1
            )
            url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            return self._request([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ]}])
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "Follow the final target JSON schema. Examples contain human-verified annotations.",
            }
        ]
        for example in examples:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Example image: width={example.width}, height={example.height}.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": encode_image_data_url(example.image_path)
                            },
                        },
                    ],
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(example.annotation, ensure_ascii=False),
                }
            )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_data_url(target_image)},
                    },
                ],
            }
        )
        return self._request(messages)

    def _request(self, messages: list[dict[str, Any]]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        for attempt in range(self.retries + 1):
            try:
                response = requests.post(
                    self.api_url, json=payload, headers=headers, timeout=self.timeout_s
                )
                response.raise_for_status()
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else None
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt == self.retries:
                    raise RuntimeError(
                        f"model request failed after {attempt+1} attempt(s): {type(exc).__name__}, HTTP {status}"
                    ) from exc
                time.sleep(2**attempt)
                continue
            try:
                choice = response.json()["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError(
                        "model response did not finish normally (possible truncation/refusal)"
                    )
                if choice["message"].get("refusal"):
                    raise ValueError("model refused the annotation request")
                content = choice["message"]["content"]
                if isinstance(content, list):
                    content = "".join(
                        part["text"] for part in content if part.get("type") == "text"
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty or invalid message content")
                return content
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid model response: {exc}") from exc
        raise RuntimeError("unreachable request state")


def build_run_settings(
    client: Any,
    extra_prompt: str = "",
    example_pool: Sequence[FewShotExample] = (),
    shots: int = 0,
    example_strategy: str = "random",
    seed: int = 42,
    source_mode: str = "model",
) -> dict[str, Any]:
    if source_mode not in {"model", "replay"}:
        raise ValueError("source_mode must be model or replay")
    native = getattr(client, "protocol", None) == "grounding"
    if native and shots:
        raise ValueError("grounding supports zero-shot only")
    return {
        **({"protocol": "grounding-v1", "grid": 28, "target_area": 640 * 896} if native else {}),
        "source_mode": source_mode,
        "model": getattr(client, "model", type(client).__name__),
        "api_url": getattr(client, "api_url", None),
        "max_tokens": getattr(client, "max_tokens", None),
        "extra_prompt": extra_prompt,
        "shots": shots,
        "example_strategy": example_strategy,
        "seed": seed,
        "examples": [
            {"content_sha256": item.content_sha256, "annotation": item.annotation}
            for item in example_pool
        ],
        "validator": {
            "min_side_px": 4.0,
            "min_area_ratio": 0.00005,
            "duplicate_iou": 0.90,
        },
    }


def prepare_run(
    input_root: Path,
    output_root: Path,
    classes: Sequence[str],
    settings: dict[str, Any],
) -> RunContext:
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    names = validate_classes(classes)
    if not input_root.is_dir():
        raise ValueError(f"input directory does not exist: {input_root}")
    if (
        input_root == output_root
        or input_root in output_root.parents
        or output_root in input_root.parents
    ):
        raise ValueError(
            "input and output directories must not overlap or contain one another"
        )
    images = tuple(
        sorted(
            p
            for p in input_root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
    )
    if not images:
        raise ValueError("input directory contains no supported images")
    _check_output_collisions(images, input_root)
    input_images = [path.relative_to(input_root).as_posix() for path in images]
    config = {
        "schema_version": SCHEMA_VERSION,
        "classes": list(names),
        "settings": settings,
    }
    fingerprint = _digest(_json_bytes(config))
    config_path = output_root / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            existing.get("config_fingerprint") != fingerprint
            or existing.get("config") != config
        ):
            raise ValueError(
                "output directory belongs to a different configuration; use a new output directory"
            )
        if existing.get("input_images") != input_images:
            raise ValueError(
                "input image set changed; use a new output directory to avoid stale labels"
            )
        expected_classes = "\n".join(names) + "\n"
        if (
            not (output_root / "classes.txt").is_file()
            or (output_root / "classes.txt").read_text(encoding="utf-8")
            != expected_classes
        ):
            raise ValueError(
                "classes.txt is missing or changed; do not mix class mappings"
            )
    else:
        if any(
            (output_root / part).exists()
            for part in ("candidates", "labels", "review", "classes.txt", "errors")
        ):
            raise ValueError(
                "existing untracked annotation output; use a new output directory"
            )
        _atomic_write(
            output_root / "classes.txt", ("\n".join(names) + "\n").encode("utf-8")
        )
        _atomic_write(
            config_path,
            _json_bytes(
                {
                    "config_fingerprint": fingerprint,
                    "config": config,
                    "input_images": input_images,
                }
            ),
        )
    return RunContext(input_root, output_root, images, fingerprint)


def _review_bytes(image: Image.Image, detections: Sequence[Detection]) -> bytes:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for item in detections:
        draw.rectangle(item.bbox_xyxy, outline=(240, 60, 30), width=3)
        # Numeric ids work for every class language without assuming installed fonts.
        draw.text(
            (item.bbox_xyxy[0] + 3, max(0, item.bbox_xyxy[1] - 12)),
            str(item.class_id),
            fill=(240, 60, 30),
        )
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def process_one(
    image_path: Path,
    input_root: Path,
    output_root: Path,
    client: Any,
    classes: Sequence[str],
    extra_prompt: str = "",
    overwrite: bool = False,
    example_pool: Sequence[FewShotExample] = (),
    shots: int = 0,
    example_strategy: str = "random",
    seed: int = 42,
    source_mode: str = "model",
    config_fingerprint: str | None = None,
) -> dict[str, Any]:
    input_root, output_root, image_path = (
        Path(input_root).resolve(),
        Path(output_root).resolve(),
        Path(image_path).resolve(),
    )
    relative = image_path.relative_to(input_root)
    key = relative.as_posix()
    candidate_path = output_root / "candidates" / relative.with_suffix(".json")
    label_path = output_root / "labels" / relative.with_suffix(".txt")
    review_path = output_root / "review" / relative.with_suffix(".jpg")
    error_path = output_root / "errors" / relative.with_suffix(".json")
    raw_output: str | None = None
    rejected: list[dict[str, Any]] = []
    settings = build_run_settings(
        client, extra_prompt, example_pool, shots, example_strategy, seed, source_mode
    )
    expected = _digest(
        _json_bytes(
            {
                "schema_version": SCHEMA_VERSION,
                "classes": list(validate_classes(classes)),
                "settings": settings,
            }
        )
    )
    if config_fingerprint is None:
        config_fingerprint = prepare_run(
            input_root, output_root, classes, settings
        ).config_fingerprint
    elif config_fingerprint != expected:
        raise ValueError(
            "supplied run fingerprint does not match the per-image settings"
        )
    try:
        image = load_image(image_path)
        content_hash = image_content_hash(image)
        examples = select_examples(
            example_pool, shots, example_strategy, key, seed, content_hash
        )
        if candidate_path.exists() and not overwrite:
            previous = json.loads(candidate_path.read_text(encoding="utf-8"))
            metadata = previous.get("metadata", {})
            if (
                metadata.get("config_fingerprint") != config_fingerprint
                or metadata.get("input_content_sha256") != content_hash
            ):
                raise ValueError(
                    "saved candidate or input changed; use --overwrite with the same run configuration"
                )
            complete = label_path.is_file() and review_path.is_file()
            if (
                complete
                and metadata.get("label_sha256") == _digest(label_path.read_bytes())
                and metadata.get("review_sha256") == _digest(review_path.read_bytes())
            ):
                return {"image": key, "status": "skipped", "source_mode": source_mode}
            # Incomplete/interrupted writes are regenerated; a JSON file alone is not success.
        native = settings.get("protocol") == "grounding-v1"
        raw_output = client.infer(
            target_image=image_path,
            prompt=(grounding_prompt(classes, extra_prompt) if native else
                    build_prompt(image.width, image.height, classes, extra_prompt)),
            examples=examples,
        )
        parsed = (parse_grounding(raw_output, image.width, image.height)
                  if native else extract_json_value(raw_output))
        detections, rejected = validate_detections(
            parsed, classes, image.width, image.height
        )
        if parsed["objects"] and not detections:
            raise ValueError(
                "all returned objects failed validation; refusing to save a false negative label"
            )
        yolo = "\n".join(
            to_yolo_line(item, image.width, image.height) for item in detections
        )
        label_bytes = (yolo + ("\n" if yolo else "")).encode("utf-8")
        review_bytes = _review_bytes(image, detections)
        record = {
            "image": key,
            "image_size": {"width": image.width, "height": image.height},
            "status": "needs_human_review",
            "needs_human_review": True,
            "detections": [asdict(item) for item in detections],
            "rejected": rejected,
            "raw_model_output": raw_output,
            "metadata": {
                **({"protocol": "grounding-v1", "canvas": grounding_size(*image.size),
                    "input_file_sha256": _digest(image_path.read_bytes())}
                   if native else {}),
                "schema_version": SCHEMA_VERSION,
                "source_mode": source_mode,
                "needs_human_review": True,
                "config_fingerprint": config_fingerprint,
                "input_content_sha256": content_hash,
                "label_sha256": _digest(label_bytes),
                "review_sha256": _digest(review_bytes),
                "shots": shots,
                "example_content_sha256": [item.content_sha256 for item in examples],
            },
        }
        _atomic_write(label_path, label_bytes)
        _atomic_write(review_path, review_bytes)
        _atomic_write(
            candidate_path, _json_bytes(record)
        )  # Commit marker is written last.
        if error_path.exists():
            error_path.unlink()
        return {
            "image": key,
            "status": "success",
            "accepted": len(detections),
            "rejected": len(rejected),
            "source_mode": source_mode,
        }
    except Exception as exc:
        result = {
            "image": key,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "source_mode": source_mode,
        }
        try:
            _atomic_write(
                error_path,
                _json_bytes(
                    {
                        **result,
                        "raw_model_output": raw_output,
                        "rejected": rejected,
                        "metadata": {
                            "source_mode": source_mode,
                            "config_fingerprint": config_fingerprint,
                            "needs_human_review": True,
                        },
                    }
                ),
            )
        except OSError as write_error:
            result["error_log_error"] = str(write_error)
        return result


def write_run_summary(
    output_root: Path,
    results: Sequence[dict[str, Any]],
    source_mode: str,
    config_fingerprint: str,
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    counts = {
        status: sum(item["status"] == status for item in results)
        for status in ("success", "failed", "skipped")
    }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "source_mode": source_mode,
        "needs_human_review": True,
        "config_fingerprint": config_fingerprint,
        "counts": counts,
        "image_count": len(results),
        "accepted_boxes": sum(item.get("accepted", 0) for item in results),
        "rejected_boxes": sum(item.get("rejected", 0) for item in results),
        "results": sorted(results, key=lambda item: item["image"]),
    }
    if elapsed_seconds is not None:
        summary["elapsed_seconds"] = round(elapsed_seconds, 3)
    _atomic_write(Path(output_root) / "run_summary.json", _json_bytes(summary))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate review-required Qwen YOLO candidates, zero-shot or few-shot"
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--classes",
        required=True,
        help="comma-separated names; ordering determines class ids",
    )
    parser.add_argument(
        "--api-url", default="http://127.0.0.1:8000/v1/chat/completions"
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--few-shot-dir")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument(
        "--example-strategy",
        choices=("fixed", "random", "round_robin"),
        default="random",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--protocol", choices=["standard", "grounding"], default="standard",
                        help="use grounding for image-first zero-shot Qwen2.5-VL bbox_2d")
    parser.add_argument("--extra-prompt", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    if args.workers < 1 or args.shots < 0 or args.limit < 0:
        raise ValueError(
            "workers must be positive; shots and limit must be nonnegative"
        )
    classes = validate_classes(tuple(part.strip() for part in args.classes.split(",")))
    if args.shots and not args.few_shot_dir:
        raise ValueError("--few-shot-dir is required when --shots > 0")
    pool = load_few_shot_pool(Path(args.few_shot_dir), classes) if args.shots else []
    if args.shots > len(pool):
        raise ValueError("shots exceeds the number of examples")
    client = QwenVLClient(
        args.api_url,
        args.model,
        args.timeout,
        args.retries,
        os.environ.get("VLLM_API_KEY", ""),
        args.max_tokens,
        protocol=getattr(args, "protocol", "standard"),
    )
    settings = build_run_settings(
        client,
        args.extra_prompt,
        pool,
        args.shots,
        args.example_strategy,
        args.seed,
        "model",
    )
    context = prepare_run(
        Path(args.input_dir), Path(args.output_dir), classes, settings
    )
    images = context.image_paths[: args.limit] if args.limit else context.image_paths
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                process_one,
                image,
                context.input_root,
                context.output_root,
                client,
                classes,
                args.extra_prompt,
                args.overwrite,
                pool,
                args.shots,
                args.example_strategy,
                args.seed,
                "model",
                context.config_fingerprint,
            )
            for image in images
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"[{result['status']}] {result['image']}"
                + (f": {result['error']}" if result["status"] == "failed" else "")
            )
    summary = write_run_summary(
        context.output_root,
        results,
        "model",
        context.config_fingerprint,
        time.monotonic() - started,
    )
    print(json.dumps(summary["counts"]))
    return summary


if __name__ == "__main__":
    try:
        result = run(parse_args())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    raise SystemExit(1 if result["counts"]["failed"] else 0)
