"""Fetch the COCO 2017 validation annotation and selected photos using verified ZIP ranges."""

from pathlib import Path
import os, io, json, struct, zlib, subprocess, sys, zipfile, time, hashlib, random, concurrent.futures, collections
from PIL import Image

P = Path(__file__).resolve().parent
C = P / "cache"
C.mkdir(exist_ok=True, parents=True)
S3 = "https://s3.amazonaws.com/images.cocodataset.org/"
files = {
    "labels": ("annotations/annotations_trainval2017.zip", 252907541),
    "val": ("zips/val2017.zip", 815585330),
}


def block(task):
    key, a, b = task
    path = C / f"{key}_{a}_{b}.bin"
    if path.exists() and path.stat().st_size == b - a:
        return path.read_bytes()
    sub, size = files[key]
    q = path.with_suffix(".partial")
    for attempt in range(6):
        r = subprocess.run(
            [
                "curl.exe" if os.name == "nt" else "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "12",
                "--max-time",
                "100",
                "--range",
                f"{a}-{b-1}",
                "--max-filesize",
                str(b - a),
                "-w",
                "%{http_code} %header{content-range}",
                "-o",
                str(q),
                S3 + sub,
            ],
            capture_output=True,
        )
        if (
            r.returncode == 0
            and r.stdout.decode().strip() == f"206 bytes {a}-{b-1}/{size}"
            and q.stat().st_size == b - a
        ):
            q.replace(path)
            return path.read_bytes()
        if attempt == 0:
            print("retry", key, a, b, r.returncode, r.stdout[:70], flush=True)
        time.sleep(2 + attempt)
    raise ValueError(str(task))


class Slice:
    def __init__(self, key):
        self.end = self.pos = files[key][1]
        self.key = key

    def seek(self, a, w=0):
        self.pos = [0, self.pos, self.end][w] + a
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        a = self.pos
        b = self.end if n < 0 else min(a + n, self.end)
        if b <= a:
            return b""
        self.pos = b
        return block((self.key, a, b))

    def seekable(self):
        return True


def manifest(key):
    with zipfile.ZipFile(Slice(key)) as z:
        d = {
            i.filename: [i.header_offset, i.compress_size, i.file_size, i.compress_type, i.CRC]
            for i in z.infolist()
        }
    return d


def extract(raw, base, name, desc):
    pos, comp, size, method, crc = desc
    j = pos - base
    assert raw[j : j + 4] == b"PK\x03\x04" and method in (0, 8)
    nn, ex = struct.unpack_from("<HH", raw, j + 26)
    assert raw[j + 30 : j + 30 + nn].decode() == name
    x = j + 30 + nn + ex
    b = raw[x : x + comp]
    if method == 8:
        b = zlib.decompress(b, -15)
    assert len(b) == size and zlib.crc32(b) == crc
    return b


def init():
    name = "annotations/instances_val2017.json"
    r = manifest("labels")[name]
    start = r[0]
    end = min(start + r[1] + 512, files["labels"][1])
    cnt = 2**20
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        raw = b"".join(
            pool.map(block, [("labels", i, min(end, i + cnt)) for i in range(start, end, cnt)])
        )
    buf = extract(raw, start, name, r)
    (C / "instances_val2017.json").write_bytes(buf)
    d = json.loads(buf)
    print("annotations", len(d["images"]), len(d["annotations"]), hashlib.sha256(buf).hexdigest())
    val = manifest("val")
    assert len([k for k in val if k.endswith(".jpg")]) == 5000
    (C / "val_index.json").write_text(json.dumps(val))
    print("verified central directory", len(val))


if __name__ == "__main__":
    init()
