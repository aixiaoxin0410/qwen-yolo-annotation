"""Run a separate pretrained COCO detector as an explicit comparator and second opinion."""

from pathlib import Path
import hashlib, json, time, os
import torch, torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2 as make,
    FasterRCNN_ResNet50_FPN_V2_Weights as Weights,
)
from torchvision.transforms.functional import to_tensor
from labeler import load_image, validate_detections

HERE = Path(__file__).resolve().parent
DIGEST = "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"
CLASSES = ("person", "bicycle", "car", "bus")


def detector(file=None):
    file = file or HERE / Weights.DEFAULT.url.split("/")[-1]
    with file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    # Match the default COCO model (including trainable BN).
    model = make(weights=None, weights_backbone=None, num_classes=91, box_score_thresh=0.05)
    model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"), strict=True)
    return model.eval().cuda()


@torch.inference_mode()
def main():
    os.chdir(HERE)
    print(torch.__version__, torchvision.__version__, Weights.DEFAULT.url)
    net = detector()
    categories = Weights.DEFAULT.meta["categories"]
    split = json.loads(Path("split.json").read_text())
    for subset in ["dev", "test"]:
        t = time.time()
        todo = [n for n, s in split.items() if s == subset]
        path = Path("detect_" + subset + ".jsonl")
        if path.exists() and len(path.read_text().splitlines()) == len(todo):
            continue
        with path.with_suffix(".part").open("w") as f:
            for i, n in enumerate(todo, 1):
                im = load_image(Path("images") / n)
                y = net([to_tensor(im).cuda()])[0]
                labels = y["labels"].tolist()
                scores = y["scores"].tolist()
                boxes = y["boxes"].tolist()
                rows = []
                for k, conf, b in zip(labels, scores, boxes):
                    label = categories[k]
                    if label not in CLASSES:
                        continue
                    valid, _ = validate_detections(
                        dict(coordinate_system="pixels", objects=[dict(label=label, bbox=b)]),
                        CLASSES,
                        *im.size
                    )
                    if valid:
                        rows.append([label, *b, conf])
                f.write(json.dumps(dict(name=n, wh=im.size, boxes=rows)) + "\n")
                if i % 100 == 0 or i == 1:
                    print("detector", subset, i, round(time.time() - t, 2), flush=True)
        path.with_suffix(".part").replace(path)
    print("DETECT_OK")


if __name__ == "__main__":
    main()
