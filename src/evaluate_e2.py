"""E2: score a COCO-pretrained model and a fine-tuned model on the classes both know.

    python src/evaluate_e2.py --weights yolo11s.pt --out results/E2/coco_yolo11s
    python src/evaluate_e2.py --weights results/E1/yolo11s_seed0/weights/best.pt --out results/E2/finetuned_yolo11s_seed0

UVH-26 has no "car" class, so both the ground truth and the predictions are mapped
to five shared classes (SHARED below). Boxes of the other UVH-26 classes become
ignore regions: a detection on them counts neither for nor against a model.
Both models get the same mapping and the same NMS after mapping.

The mapping is a proposal for the E2 owner to confirm before the report uses it.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import yaml
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms
from ultralytics.data.utils import check_det_dataset

from evaluate import load_coco, operating_point, size_ap, test_images, yolo_gt_to_coco
from train import ROOT, load_model

# shared class -> (COCO name, UVH-26 names)
SHARED = {
    "car": ("car", ("Hatchback", "Sedan", "SUV", "MUV")),
    "bus": ("bus", ("Bus", "Mini-bus")),
    "truck": ("truck", ("Truck", "LCV")),
    "motorcycle": ("motorcycle", ("Two-wheeler",)),
    "bicycle": ("bicycle", ("Bicycle",)),
}
IGNORED = ("Three-wheeler", "Tempo-traveller", "Van", "Others")  # no clear COCO class
NMS_IOU = 0.7


def class_map(names: dict) -> dict[int, int]:
    """Model or dataset class index -> shared category id (1-based). Unmapped classes are left out."""
    coco_model = "car" in names.values()
    lookup = {}
    for category, (coco_name, uvh_names) in enumerate(SHARED.values(), start=1):
        for name in ((coco_name,) if coco_model else uvh_names):
            lookup[name] = category
    return {int(index): lookup[name] for index, name in names.items() if name in lookup}


def shared_ground_truth(full: dict, names: dict) -> dict:
    mapping = class_map(names)
    unknown = {names[i] for i in names if i not in mapping} - set(IGNORED)
    if unknown:
        raise ValueError(f"Dataset classes without a mapping decision: {sorted(unknown)}")
    annotations = []
    for box in full["annotations"]:
        index = box["category_id"] - 1
        targets = [mapping[index]] if index in mapping else range(1, len(SHARED) + 1)
        for category in targets:
            annotations.append({**box, "id": len(annotations) + 1, "category_id": category,
                                "iscrowd": int(index not in mapping)})
    return {"images": full["images"], "annotations": annotations,
            "categories": [{"id": i, "name": name} for i, name in enumerate(SHARED, start=1)]}


def predict(model, images: list[Path], imgsz: int) -> list[dict]:
    mapping = class_map(model.names)
    rows = []
    for path in images:
        boxes = model.predict(str(path), imgsz=imgsz, rect=False, conf=0.001, iou=NMS_IOU, max_det=300,
                              verbose=False)[0].boxes
        keep = [i for i, c in enumerate(boxes.cls.int().tolist()) if c in mapping]
        if not keep:
            continue
        xyxy, scores = boxes.xyxy[keep].cpu(), boxes.conf[keep].cpu()
        categories = torch.tensor([mapping[int(boxes.cls[i])] for i in keep])
        # A car found as both Sedan and SUV is one car after mapping.
        for i in batched_nms(xyxy, scores, categories, NMS_IOU).tolist():
            x1, y1, x2, y2 = xyxy[i].tolist()
            rows.append({"image_id": int(path.stem), "category_id": int(categories[i]),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(scores[i])})
    return rows


def ap_scores(gt: dict, predictions: list[dict]) -> dict:
    coco_gt, detections = load_coco(gt, predictions)
    ev = COCOeval(coco_gt, detections, "bbox")
    ev.evaluate()
    ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, -1]  # iou, recall, class at 100 detections

    def mean(values):
        valid = values[values >= 0]
        return float(valid.mean()) if valid.size else 0.0

    boxes = Counter(a["category_id"] for a in gt["annotations"] if not a["iscrowd"])
    return {"mAP50": mean(precision[0]), "mAP50_95": mean(precision),
            "per_class": {c["name"]: {"AP50": mean(precision[0][:, k]), "AP50_95": mean(precision[:, :, k]),
                                      "gt_boxes": boxes[c["id"]]}
                          for k, c in enumerate(gt["categories"]) if boxes[c["id"]]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", type=Path, required=True, help="results/E2/<name>")
    parser.add_argument("--data", default="data/uvh26/yolo_MV/data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    data_yaml = ROOT / args.data
    names = check_det_dataset(str(data_yaml), autodownload=False)["names"]
    images = test_images(data_yaml)
    gt = shared_ground_truth(yolo_gt_to_coco(images, names), names)
    # A checkpoint is named best.pt, so the architecture comes from the training config when there is one.
    config = Path(args.weights).parent.parent / "config.yaml"
    architecture = yaml.safe_load(config.read_text(encoding="utf-8"))["model"] if config.is_file() else None
    model = load_model(args.weights, architecture=architecture)
    predictions = predict(model, images, args.imgsz)

    metrics = {**ap_scores(gt, predictions), **operating_point(gt, predictions), **size_ap(gt, predictions),
               "weights": str(args.weights), "mapping": SHARED, "ignored": IGNORED}
    out = args.out / "test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("mAP50", "mAP50_95", "precision", "recall", "f1")}, indent=2))


if __name__ == "__main__":
    main()
