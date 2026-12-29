"""Prepare folders from benchmark / sft without copying image archives."""

from pathlib import Path
import random, json, shutil

D = Path(__file__).resolve().parent


def main():
    for leaf in ["ckpt", "results", "plans", "logs", "cache"]:
        (D / leaf).mkdir(exist_ok=True)
    src = D.parent / "benchmark/split.json"
    dst = D / "split.json"
    if dst.is_file() and dst.read_bytes() != src.read_bytes():
        raise ValueError("split changed; use a clean run")
    if not dst.exists():
        shutil.copyfile(src, dst)
    train = D.parent / "sft/train.json"
    order = [r["name"] for r in json.loads(train.read_bytes())]
    assert len(order) == len(set(order)) == 5000 and not set(order) & set(
        json.loads(src.read_bytes())
    )
    random.Random(42).shuffle(order)
    dest = D.parent / "sft/adapters/order.json"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        assert json.loads(dest.read_bytes()) == order
    else:
        dest.write_bytes(json.dumps(order, indent=1).encode())
    print("training:", len(order), "dev + test:", len(json.loads(dst.read_bytes())))


if __name__ == "__main__":
    main()
