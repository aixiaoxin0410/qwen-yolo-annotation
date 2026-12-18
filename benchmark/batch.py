"""Run the project's original API protocol or resized native grounding, without annotations."""

import io, json, math, time, argparse, base64, os, hashlib, zipfile, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from PIL import Image
import labeler as l

HERE = Path(__file__).resolve().parent
CLASSES = ("person", "bicycle", "car", "bus")
API = "http://127.0.0.1:18041/v1/chat/completions"
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
ORIGINAL = l.QwenVLClient(API, MODEL, timeout_s=180, retries=1, max_tokens=1024)
PROMPT = 'Detect all instances of person, bicycle, car and bus in the image. Output the bounding boxes in JSON format as a list of {"bbox_2d": [x1, y1, x2, y2], "label": "person"} objects. Use only the labels person, bicycle, car, bus. Return [] if none are present.'


def prepare(split):
    folder = HERE / "images"
    folder.mkdir(exist_ok=True)
    if all((folder / n).exists() for n in split):
        return
    path = HERE / "photos.zip"
    with path.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == (HERE / "photos.sha256").read_text().split()[0]
        )
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == sorted(split)
        for n in split:
            assert re.fullmatch(r"\d{12}\.jpg", n)
            (folder / n).write_bytes(z.read(n))


def canvas(w, h):
    s = math.sqrt(640 * 896 / (w * h))
    return tuple(max(28, 28 * round(d * s / 28)) for d in (w, h))


def native(im, rec):
    w, h = im.size
    W, H = canvas(w, h)
    rec["canvas"] = [W, H]
    assert W * H <= 1003520
    raw = io.BytesIO()
    im.resize((W, H), Image.Resampling.LANCZOS).save(raw, format="PNG", compress_level=1)
    url = "data:image/png;base64," + base64.b64encode(raw.getvalue()).decode()
    parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": PROMPT}]
    for attempt in range(2):
        try:
            r = requests.post(
                API,
                json=dict(
                    model=MODEL,
                    messages=[dict(role="user", content=parts)],
                    temperature=0.0,
                    max_tokens=1024,
                ),
                timeout=180,
            )
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt:
                raise
            time.sleep(1)
    payload = r.json()
    choice = payload["choices"][0]
    rec["tokens"] = payload["usage"]["completion_tokens"]
    rec["raw"] = choice["message"]["content"]
    if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
        raise ValueError("incomplete response")
    s = rec["raw"].strip()
    if s.startswith("~~~"):
        raise ValueError("bad fence")
    if s.startswith(chr(96) * 3):
        lines = s.splitlines()
        if (
            lines[0].strip().lower() not in (chr(96) * 3, chr(96) * 3 + "json")
            or lines[-1].strip() != chr(96) * 3
        ):
            raise ValueError("bad fence")
        s = "\n".join(lines[1:-1])
    a = l.extract_json_value('{"coordinate_system":"pixels","objects":' + s + "}")
    for obj in a["objects"]:
        if isinstance(obj, dict) and set(obj) == {"bbox_2d", "label"}:
            box = obj.pop("bbox_2d")
            if (
                isinstance(box, list)
                and len(box) == 4
                and all(type(x) in (int, float) for x in box)
            ):
                obj["bbox"] = [x * w / W if i % 2 == 0 else x * h / H for i, x in enumerate(box)]
        elif isinstance(obj, dict):
            obj["schema_error"] = True
    return a


def predict(path, mode):
    start = time.monotonic()
    rec = dict(name=path.name, mode=mode, status="ok", boxes=[], reject=[])
    try:
        im = l.load_image(path)
        w, h = im.size
        rec["wh"] = [w, h]
        if mode == "base":
            rec["raw"] = ORIGINAL.infer(path, l.build_prompt(w, h, CLASSES), [])
            a = l.extract_json_value(rec["raw"])
        else:
            a = native(im, rec)
        out, bad = l.validate_detections(a, CLASSES, w, h)
        rec["boxes"] = [[d.label, *d.bbox_xyxy] for d in out]
        rec["reject"] = bad
        if bad:
            rec["status"] = "partial" if out else "invalid"
    except (RuntimeError, requests.RequestException, OSError) as e:
        rec.update(status="error", reason=str(e)[:220])
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, AttributeError) as e:
        rec.update(status="invalid", reason=str(e)[:220])
    rec["sec"] = round(time.monotonic() - start, 4)
    return rec


def run(mode, part, workers, split):
    out = HERE / f"{mode}_{part}.jsonl"
    latest = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            latest[r["name"]] = r
    names = [
        n
        for n, s in split.items()
        if s == part and latest.get(n, {}).get("status", "error") == "error"
    ]
    t = time.time()
    nerr = 0
    nb = 0
    nv = 0
    print("START", mode, part, len(names), time.strftime("%F %T"), flush=True)
    with out.open("a", encoding="utf8") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(predict, HERE / "images" / n, mode) for n in names]
        for i, result in enumerate(as_completed(futures), 1):
            x = result.result()
            f.write(json.dumps(x, allow_nan=False) + "\n")
            f.flush()
            nerr += x["status"] == "error"
            nv += x["status"] == "invalid"
            nb += len(x["boxes"])
            if i <= 2 or i % 25 == 0 or i == len(names):
                print(
                    mode,
                    part,
                    i,
                    "errors",
                    nerr,
                    "invalid",
                    nv,
                    "boxes",
                    nb,
                    round(time.time() - t, 1),
                    "s",
                    x.get("reason", ""),
                    flush=True,
                )
            if i == workers and nerr == i:
                for q in futures:
                    q.cancel()
                raise RuntimeError("all initial requests failed")
    if nerr:
        raise RuntimeError("transport errors, rerun to retry")


if __name__ == "__main__":
    os.chdir(HERE)
    a = argparse.ArgumentParser()
    a.add_argument(
        "jobs", nargs="+", choices=["base_dev", "base_test", "native_dev", "native_test"]
    )
    a.add_argument("--workers", type=int, default=20)
    args = a.parse_args()
    split = json.loads((HERE / "split.json").read_text())
    prepare(split)
    for job in args.jobs:
        run(*job.split("_"), args.workers, split)
