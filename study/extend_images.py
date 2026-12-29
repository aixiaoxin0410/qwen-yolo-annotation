"""Select 10,000 extra training images. The official ZIP directory verifies each JPEG without retrieving the whole archive."""

from pathlib import Path
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, time, json, collections, sys, os, io, zlib, threading, http.client, zipfile

P = Path(__file__).resolve().parent
TMP = P.parent / "sft/cache"
ORIG = P.parent / "benchmark"
FOLDER = P / "cache/extra"
FOLDER.mkdir(exist_ok=True, parents=True)
LABELS = {1: "person", 2: "bicycle", 3: "car", 6: "bus"}
QUOTA = {2: 500, 6: 600, 3: 1100, 1: 1800, 0: 1000}


def read(p):
    return json.loads(p.read_bytes())


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download():
    items = read(P / "plans/extended_manifest.json")[5000:]
    assert len(items) == 10000
    assert not {r["name"] for r in items} & set(read(ORIG / "split.json"))
    source = read(TMP / "train_index.json")
    workers = threading.local()

    def fetch(r):
        n = r["name"]
        dest = FOLDER / n
        key = "train2017/" + n
        spec = source[key]

        def ok(data):
            return len(data) == spec[2] and zlib.crc32(data) == spec[-1]

        for attempt in range(5):
            try:
                if attempt == 0 and dest.exists():
                    data = dest.read_bytes()
                else:
                    if getattr(workers, "client", None) is None:
                        workers.client = http.client.HTTPSConnection("s3.amazonaws.com", timeout=25)
                    workers.client.request("GET", "/images.cocodataset.org/" + key)
                    response = workers.client.getresponse()
                    data = response.read()
                    if response.status != 200:
                        raise IOError("status " + str(response.status))
                if not ok(data):
                    raise IOError("CRC mismatch")
                with Image.open(io.BytesIO(data)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    assert list(im.size) == r["wh"]
                    image_hash = digest(im.tobytes())
                if not dest.exists() or attempt:
                    dest.write_bytes(data)
                return n, image_hash
            except Exception:
                if getattr(workers, "client", None):
                    workers.client.close()
                workers.client = None
                if attempt == 4:
                    raise
                time.sleep(1 + 2 * attempt)

    hashes = {}
    errors = []
    t = time.time()
    with ThreadPoolExecutor(16) as pool:
        jobs = {pool.submit(fetch, r): r["name"] for r in items}
        for i, task in enumerate(as_completed(jobs), 1):
            try:
                n, h = task.result()
                hashes[n] = h
            except Exception as e:
                errors.append([jobs[task], str(e)[:100]])
            if i % 250 == 0:
                print("FETCH", i, "bad", len(errors), "s", round(time.time() - t), flush=True)
    if errors:
        raise RuntimeError(errors[:12])
    assert len(set(hashes.values())) == len(items)
    assert not set(hashes.values()) & set(read(ORIG / "pixels.json").values())
    (P / "extra_pixels.json").write_text(json.dumps(hashes, sort_keys=True))
    with zipfile.ZipFile(P / "extra_photos.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for r in items:
            z.write(FOLDER / r["name"], r["name"])
    assert not set(hashes.values()) & set(read(P.parent / "sft/train_pixels.json").values())
    fns = ["plans/extended_manifest.json", "extra_photos.zip", "extra_pixels.json"]
    (P / "extra.sha256").write_bytes("".join(sha(P / n) + "  " + n + "\n" for n in fns).encode())
    print("TRAIN_DATA_OK", len(items), (P / "extra_photos.zip").stat().st_size, flush=True)


if __name__ == "__main__":
    download()
