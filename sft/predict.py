"""Batched inference, resume by item; reject malformed or unfinished generation without hiding misses."""

import argparse, base64, time, io, json, os, sys, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import labeler
from .ground import ROOT, picture, parse, messages

BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
URL = "http://127.0.0.1:18041/v1"


def infer(name, model, mode, k, limit, image=None):
    start = time.monotonic()
    r = dict(name=name, k=k, status="ok", boxes=[], reject=[])
    try:
        im = (
            image
            if image is not None
            else labeler.load_image(ROOT.parent / "benchmark" / "images" / name)
        )
        frame, region = picture(im, mode, k)
        r.update(wh=im.size, canvas=frame.size, region=region)
        f = io.BytesIO()
        frame.save(f, "PNG", compress_level=1)
        data = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")
        request = dict(messages=messages(data), model=model, temperature=0.0, max_tokens=limit)
        for attempt in range(3):
            try:
                response = requests.post(URL + "/chat/completions", json=request, timeout=200)
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        out = response.json()
        c = out["choices"][0]
        r.update(
            tokens=out["usage"]["completion_tokens"],
            input_tokens=out["usage"]["prompt_tokens"],
            stop=c["finish_reason"],
            raw=c["message"]["content"],
        )
        if c["finish_reason"] != "stop" or c["message"].get("refusal"):
            raise ValueError("unfinished")
        r["boxes"], r["reject"] = parse(r["raw"], region, frame.size)
        if r["reject"]:
            r["status"] = "partial" if r["boxes"] else "invalid"
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as e:
        r.update(status="invalid", error=str(e)[:120])
    except (OSError, requests.RequestException) as e:
        r.update(status="error", error=str(e)[:120])
    r["sec"] = round(time.monotonic() - start, 3)
    return r


def run(job, split, workers):
    tag, mode, part = job.split("_")
    assert tag in ("base", "lora", "mid") and part in ("dev", "test")
    model = BASE if tag == "base" else tag
    assert model in [r["id"] for r in requests.get(URL + "/models", timeout=10).json()["data"]]
    limit = 1024 if mode == "short" else 2048
    mode = "std" if mode == "short" else mode
    tasks = [
        (n, k)
        for n, subset in split.items()
        if subset == part
        for k in range(4 if mode == "tile" else 1)
    ]
    path = ROOT / "results" / (job + ".jsonl")
    done = set()
    if path.exists():
        for s in path.read_text().splitlines():
            a = json.loads(s)
            if a["status"] != "error":
                done.add((a["name"], a["k"]))
    todo = [id for id in tasks if id not in done]
    print("START", job, len(todo), time.strftime("%F %T"), flush=True)
    start = time.time()
    err = bad = boxes = 0
    with path.open("a", encoding="utf8") as f, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(infer, n, model, mode, k, limit) for n, k in todo]
        for i, ft in enumerate(as_completed(futures), 1):
            r = ft.result()
            f.write(json.dumps(r, allow_nan=False) + "\n")
            f.flush()
            err += r["status"] == "error"
            bad += r["status"] == "invalid"
            boxes += len(r["boxes"])
            if i == 1 or i % 100 == 0 or i == len(futures):
                print(
                    job,
                    i,
                    "err",
                    err,
                    "invalid",
                    bad,
                    "boxes",
                    boxes,
                    "elapsed",
                    round(time.time() - start, 1),
                    r.get("error", ""),
                    flush=True,
                )
            if i == workers and err == workers:
                for ft in futures:
                    ft.cancel()
                raise RuntimeError("service failure")
    if err:
        raise RuntimeError("transport error, retry")
    print("DONE", job, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("jobs", nargs="+")
    a.add_argument("--workers", type=int, default=24)
    args = a.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    split = json.loads((ROOT.parent / "benchmark" / "split.json").read_text())
    for job in args.jobs:
        run(job, split, args.workers)
