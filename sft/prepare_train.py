"""Select COCO train2017 only. The official ZIP directory verifies each JPEG without retrieving the whole archive."""

from pathlib import Path
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, time, json, collections, sys, os, io, zlib, threading, http.client, zipfile

P = Path(__file__).resolve().parent
TMP = P / "cache"
ORIG = P.parent / "benchmark"
FOLDER = TMP / "photos"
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


def select():
    filename = TMP / "instances_train2017.json"
    assert sha(filename) == "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"
    d = read(filename)
    meta = {v["id"]: v for v in d["images"]}
    counts = collections.defaultdict(list)
    for a in d["annotations"]:
        if a["category_id"] in LABELS:
            counts[a["image_id"]].append(a)
    ids = sorted(meta, key=lambda i: digest(f"qwen-only-train-v1-{i}".encode()))
    chosen = collections.Counter()
    items = []
    for image_id in ids:
        g = counts[image_id]
        if len(g) > 36 or any(o["iscrowd"] for o in g):
            continue
        kind = next((k for k in QUOTA if any(o["category_id"] == k for o in g)), 0)
        if chosen[kind] >= QUOTA[kind]:
            continue
        row = meta[image_id]
        w, h = row["width"], row["height"]
        boxes = []
        for o in g:
            x, y, bw, bh = o["bbox"]
            if bw <= 0 or bh <= 0:
                raise ValueError("degenerate label")
            boxes.append(
                [LABELS[o["category_id"]], max(0.0, x), max(0.0, y), min(w, x + bw), min(h, y + bh)]
            )
        boxes.sort(key=lambda b: (round(b[2] / h * 16), b[1], b[2], b[0]))
        items.append(
            dict(
                name=row["file_name"], wh=[w, h], boxes=boxes, stratum=LABELS.get(kind, "negative")
            )
        )
        chosen[kind] += 1
    assert chosen == QUOTA
    assert len(items) == len(set(r["name"] for r in items)) == 5000
    assert not (set(r["name"] for r in items) & set(read(ORIG / "split.json")))
    (P / "train.json").write_text(json.dumps(items, separators=(",", ":")), encoding="utf8")
    print(
        "SELECTED",
        len(items),
        chosen,
        collections.Counter(b[0] for r in items for b in r["boxes"]),
        flush=True,
    )
    return items


def download():
    items = read(P / "train.json") if (P / "train.json").exists() else select()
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
    with ThreadPoolExecutor(18) as pool:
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
    (P / "train_pixels.json").write_text(json.dumps(hashes, sort_keys=True))
    with zipfile.ZipFile(P / "train_photos.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for r in items:
            z.write(FOLDER / r["name"], r["name"])
    fns = ["train.json", "train_photos.zip", "train_pixels.json"]
    (P / "train.sha256").write_bytes("".join(sha(P / n) + "  " + n + "\n" for n in fns).encode())
    print("TRAIN_DATA_OK", len(items), (P / "train_photos.zip").stat().st_size, flush=True)


if __name__ == "__main__":
    download()
