"""Choose each run's confidence threshold on VALIDATION, then score that threshold once on TEST.

    python src/tune_threshold.py --run results/E1/yolo11s_seed0
    python src/tune_threshold.py --summary

A fixed confidence of 0.25 does not treat two detectors equally, because their scores are
calibrated differently. Each run therefore gets the threshold with the best micro F1 on the
validation split. The test split has no part in the choice.

--run writes <run>/tuned_threshold/metrics.json. --summary writes results/report/tuned_threshold_e1.csv.
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

import numpy as np
import yaml

from evaluate import IMG_EXT, operating_point, yolo_gt_to_coco
from train import ROOT, load_model, set_seed

THRESHOLDS = [round(0.05 * i, 2) for i in range(2, 19)]  # 0.10 to 0.90
MODELS = {"YOLO11s": "yolo11s", "RT-DETR-l": "rtdetr-l"}
SEEDS = (0, 1, 2)


def quiet_point(gt: dict, predictions: list[dict], conf: float) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return operating_point(gt, predictions, conf)


def val_ground_truth(data_yaml: Path, names: dict) -> dict:
    folder = data_yaml.parent / yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["val"]
    return yolo_gt_to_coco(sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT), names)


def tune(run: Path) -> None:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    data_yaml = ROOT / cfg["data"]
    set_seed(cfg["seed"])
    model = load_model(str(run / "weights" / "best.pt"), architecture=cfg["model"])
    predictions: list[dict] = []
    model.add_callback("on_val_end", lambda validator: predictions.extend(validator.jdict))
    out = run / "tuned_threshold"
    result = model.val(data=str(data_yaml), split="val", imgsz=cfg["imgsz"], batch=cfg["batch"], rect=False,
                       save_json=True, plots=False, project=str(run), name=out.name, exist_ok=True)
    gt = val_ground_truth(data_yaml, result.names)
    sweep = [{"confidence": t, "f1": quiet_point(gt, predictions, t)["f1"]} for t in THRESHOLDS]
    assert len(gt["images"]) == len({p["image_id"] for p in predictions} | {i["id"] for i in gt["images"]}), "prediction on an unknown image"
    best = max(sweep, key=lambda row: row["f1"])["confidence"]

    test = run / "test"
    scored = quiet_point(json.loads((test / "ground_truth.json").read_text(encoding="utf-8")),
                         json.loads((test / "predictions.json").read_text(encoding="utf-8")), best)
    (out / "metrics.json").write_text(json.dumps(
        {"val_images": len(gt["images"]), "val_sweep": sweep, "threshold": best, "test": scored}, indent=2))
    print(run.name, best, {k: round(100 * scored[k], 2) for k in ("precision", "recall", "f1")})


def summary() -> None:
    rows = [["Model", "Threshold per seed", "Precision (%)", "Recall (%)", "F1 (%)"]]
    for label, stem in MODELS.items():
        runs = [json.loads((ROOT / "results/E1" / f"{stem}_seed{s}" / "tuned_threshold/metrics.json").read_text())
                for s in SEEDS]
        cells = []
        for key in ("precision", "recall", "f1"):
            values = 100 * np.array([run["test"][key] for run in runs])
            cells.append(f"{values.mean():.2f} ± {values.std(ddof=1):.2f}")
        rows.append([label, " / ".join(f"{run['threshold']:.2f}" for run in runs), *cells])
    path = ROOT / "results/report/tuned_threshold_e1.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    summary() if args.summary else tune(args.run.resolve())
