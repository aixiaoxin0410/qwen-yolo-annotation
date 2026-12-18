"""Fixed, stratified 100 dev + 1000 evaluation subset; never send annotations to inference."""

from .coco_source import *

d = json.loads((C / "instances_val2017.json").read_bytes())
lookup = {r["id"]: r for r in d["images"]}
lic = {r["id"]: r for r in d["licenses"]}
boxes = collections.defaultdict(list)
cats = {1: "person", 2: "bicycle", 3: "car", 6: "bus"}
quota = {2: 100, 6: 120, 3: 220, 1: 360, 0: 200}
for a in d["annotations"]:
    if a["category_id"] in cats:
        boxes[a["image_id"]].append(a)
strata = collections.defaultdict(list)
for i in sorted(lookup):
    if any(a["iscrowd"] for a in boxes[i]):
        continue
    key = next((j for j in quota if any(r["category_id"] == j for r in boxes[i])), 0)
    strata[key].append(i)
splits = {}
for k, q in quota.items():
    ids = sorted(strata[k], key=lambda x: hashlib.sha256(f"qvl2017-r1-{x}".encode()).digest())
    assert len(ids) >= q + q // 10
    for i, x in enumerate(ids[: q + q // 10]):
        splits[x] = (k, "dev" if i < q // 10 else "test")
meta = []
for i, (k, split) in sorted(splits.items()):
    r = lookup[i]
    gt = []
    for a in boxes[i]:
        x, y, w, h = a["bbox"]
        gt.append(
            dict(id=a["id"], label=cats[a["category_id"]], box=[x, y, x + w, y + h], area=a["area"])
        )
    meta.append(
        dict(
            id=i,
            name=r["file_name"],
            width=r["width"],
            height=r["height"],
            stratum=cats.get(k, "negative"),
            split=split,
            gt=gt,
            source=r["coco_url"],
            license=lic[r["license"]],
        )
    )
assert len(meta) == 1100
(P / "ground_truth.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf8")
(P / "split.json").write_text(
    json.dumps({x["name"]: x["split"] for x in meta}, sort_keys=True), encoding="utf8"
)
index = json.loads((C / "val_index.json").read_text())
folder = C / "images"
folder.mkdir(exist_ok=True)


def verify(path):
    return path.exists() and (zlib.crc32(path.read_bytes()) == index["val2017/" + path.name][-1])


groups = []
for name in sorted(["val2017/" + r["name"] for r in meta], key=lambda n: index[n][0]):
    if verify(folder / Path(name).name):
        continue
    addr, length = index[name][:2]
    end = min(files["val"][1], addr + length + 512)
    if not groups or addr - groups[-1][1] > 640000 or end - groups[-1][0] > 4200000:
        groups.append([addr, end, [name]])
    else:
        groups[-1][1] = end
        groups[-1][2].append(name)
print("Ranges", len(groups), "MB", sum(b - a for a, b, _ in groups) / 1e6)


def fetch(g):
    a, b, names = g
    raw = block(("val", a, b))
    for n in names:
        (folder / Path(n).name).write_bytes(extract(raw, a, n, index[n]))


start = time.time()
with concurrent.futures.ThreadPoolExecutor(10) as pool:
    errors = []
    for j, task in enumerate(
        concurrent.futures.as_completed(pool.submit(fetch, g) for g in groups), 1
    ):
        try:
            task.result()
        except Exception as ex:
            errors.append(str(ex))
        if j % 20 == 0 or j == 1 or j == len(groups):
            print(j, "errors", len(errors), int(time.time() - start), "s", flush=True)
    if errors:
        print(errors[:4])
        raise SystemExit(1)
hashes = {}
with zipfile.ZipFile(P / "photos.zip", "w", zipfile.ZIP_STORED) as z:
    for r in meta:
        path = folder / r["name"]
        assert verify(path)
        with Image.open(path) as im:
            assert im.size == (r["width"], r["height"]) and im.format == "JPEG"
            im.load()
            hashes[path.name] = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        z.write(path, path.name)
assert len(set(hashes.values())) == 1100
(P / "pixels.json").write_text(json.dumps(hashes, sort_keys=True))
with (P / "photos.zip").open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
(P / "photos.sha256").write_text(sha + "  photos.zip\n")
print("COCO_OK", sha)
