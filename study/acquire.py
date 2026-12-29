"""Paths for a new checkout, prepared as described in README.md."""

from pathlib import Path
import hashlib, json

Y = Path(__file__).resolve().parent
CACHE = Y / "models"


def sha(f):
    with Path(f).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify(tag):
    for name, r in json.loads((Y / "weights.json").read_bytes())[tag].items():
        f = CACHE / tag / name
        if not f.is_file() or sha(f) != r["sha256"]:
            raise ValueError(f"Missing file or different revision: {f}")
    print("Verified", tag)


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        verify(arg)
