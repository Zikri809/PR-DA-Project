"""Evaluate a trained run on the frozen TEST split.

    python src/evaluate.py --run results/E1/yolo11s_seed0

Reads <run>/weights/best.pt and the `test:` entry of the run's data yaml.
Writes into <run>/test/: metrics.json, COCO predictions and ground truth,
confusion matrix and PR curves (Ultralytics plots).

Small/medium/large AP uses COCO size thresholds (32^2 and 96^2 px) on the
resized 1280x720 images, built from the YOLO label files with pycocotools.
"""
import argparse
import json
from pathlib import Path

import yaml
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics.data.utils import check_det_dataset, img2label_paths

from train import ROOT, load_model, set_seed

IMG_EXT = {".jpg", ".jpeg", ".png"}


def test_images(data_yaml: Path) -> list[Path]:
    """Test image list, resolved by Ultralytics itself so GT matches the evaluated images."""
    entry = check_det_dataset(str(data_yaml), autodownload=False)["test"]
    entry = Path(entry[0] if isinstance(entry, list) else entry)
    if entry.suffix == ".txt":
        # Ultralytics resolves './x' lines against the txt file's folder
        lines = [p.strip() for p in entry.read_text().splitlines() if p.strip()]
        return [entry.parent / p[2:] if p.startswith("./") else Path(p) for p in lines]
    return sorted(p for p in entry.rglob("*") if p.suffix.lower() in IMG_EXT)


def yolo_gt_to_coco(images: list[Path], names: dict) -> dict:
    """Build COCO ground truth from YOLO txt labels (images/ -> labels/)."""
    coco = {"images": [], "annotations": [],
            "categories": [{"id": int(i) + 1, "name": n} for i, n in names.items()]}
    ann_id = 1
    for p in images:
        with Image.open(p) as image:
            w, h = image.size
        coco["images"].append({"id": int(p.stem), "file_name": p.name, "width": w, "height": h})
        lbl = Path(img2label_paths([str(p)])[0])
        if not lbl.exists():
            continue
        for line in lbl.read_text().splitlines():
            c, cx, cy, bw, bh = line.split()[:5]
            bw, bh = float(bw) * w, float(bh) * h
            coco["annotations"].append({
                "id": ann_id, "image_id": int(p.stem), "category_id": int(c) + 1, "iscrowd": 0,
                "bbox": [float(cx) * w - bw / 2, float(cy) * h - bh / 2, bw, bh],
                "area": bw * bh})
            ann_id += 1
    return coco


def size_ap(gt: dict, pred_json: Path) -> dict:
    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    predictions = json.loads(pred_json.read_text(encoding="utf-8"))
    if predictions:
        detections = coco_gt.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = {**gt, "annotations": []}
        detections.createIndex()
    ev = COCOeval(coco_gt, detections, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats  # COCO order: AP, AP50, AP75, APs, APm, APl, ...
    return {"AP_small": s[3], "AP_medium": s[4], "AP_large": s[5]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<exp>/<model>_seed<k>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="score on this data yaml instead of the run's own (E3: same test labels for MV and ST)")
    args = ap.parse_args()

    run = Path(args.run).resolve()
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    data_yaml = ROOT / (args.data or cfg["data"])
    set_seed(cfg.get("seed", args.seed))

    model = load_model(str(run / "weights" / "best.pt"), architecture=cfg["model"])
    predictions = []
    model.add_callback("on_val_end", lambda validator: predictions.extend(validator.jdict))
    r = model.val(data=str(data_yaml), split="test", imgsz=cfg["imgsz"], batch=cfg["batch"],
                  rect=False, save_json=True, plots=True, project=str(run), name="test", exist_ok=True)
    b = r.box
    names = r.names
    per_class = {names[int(c)]: {"AP50": float(b.ap50[i]), "AP50_95": float(b.all_ap[i].mean())}
                 for i, c in enumerate(b.ap_class_index)}
    metrics = {"mAP50": float(b.map50), "mAP50_95": float(b.map), "precision": float(b.mp),
               "recall": float(b.mr), "f1": float(b.f1.mean()) if len(b.f1) else 0.0, "per_class": per_class}

    pred = Path(r.save_dir) / "predictions.json"
    gt = yolo_gt_to_coco(test_images(data_yaml), names)
    pred.write_text(json.dumps(predictions), encoding="utf-8")
    (pred.parent / "ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    metrics.update(size_ap(gt, pred))
    (Path(r.save_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
