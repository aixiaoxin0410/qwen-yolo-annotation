"""Rebuild the official COCO 2017 training annotation file and image index through verified ZIP ranges."""

from pathlib import Path
import hashlib, json, concurrent.futures as cf
from benchmark import coco_source as coco
from .prepare_train import TMP


def main():
    TMP.mkdir(exist_ok=True, parents=True)
    entry = "annotations/instances_train2017.json"
    r = coco.manifest("labels")[entry]
    start = r[0]
    end = start + r[1] + 512
    step = 2097152

    def get(t):
        return coco.block(("labels", t, min(t + step, end)))

    with cf.ThreadPoolExecutor(10) as pool:
        b = b"".join(pool.map(get, range(start, end, step)))
    data = coco.extract(b, start, entry, r)
    assert (
        hashlib.sha256(data).hexdigest()
        == "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"
    )
    (TMP / "instances_train2017.json").write_bytes(data)
    coco.files["train"] = ("zips/train2017.zip", 19336861798)
    index = coco.manifest("train")
    assert len(index) == 118288
    (TMP / "train_index.json").write_text(json.dumps(index))
    print("OFFICIAL_INDEX_OK")


if __name__ == "__main__":
    main()
