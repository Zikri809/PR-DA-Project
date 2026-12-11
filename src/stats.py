"""Summarize seed runs and re-evaluate COCO AP on paired bootstrap samples."""

import argparse
import copy
import hashlib
import json
import os
import re
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from scoring_protocol import has_standard_operating_point


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluation_dir(root: Path, run: str) -> Path:
    """Resolve a manifest entry naming a run or a specific evaluation folder."""
    path = root / run
    return path if (path / "ground_truth.json").is_file() else path / "test"


def scores(evaluator: COCOeval) -> tuple[np.ndarray, list[float | None]]:
    precision = evaluator.eval["precision"][:, :, :, 0, 0]
    at_50 = precision[0]
    ap = np.array([
        at_50[at_50 >= 0].mean() if np.any(at_50 >= 0) else np.nan,
        precision[precision >= 0].mean() if np.any(precision >= 0) else np.nan,
    ])
    curve = [float(row[row >= 0].mean()) if np.any(row >= 0) else None for row in at_50]
    return ap, curve


class CocoMatches:
    """Cache per-image matches so resampling only repeats COCO accumulation."""

    def __init__(self, ground_truth: dict, predictions: list[dict]):
        gt = COCO()
        gt.dataset = copy.deepcopy(ground_truth)
        gt.createIndex()
        image_ids = set(gt.imgs)
        category_ids = set(gt.cats)
        if any(p["image_id"] not in image_ids or p["category_id"] not in category_ids for p in predictions):
            raise ValueError("A prediction references an image or category absent from ground truth")
        if predictions:
            detection = gt.loadRes(predictions)
        else:
            detection = COCO()
            detection.dataset = {**ground_truth, "annotations": []}
            detection.createIndex()
        ev = COCOeval(gt, detection, "bbox")
        # The overall AP uses COCO's all-area range and 100 detections per image.
        ev.params.areaRng = ev.params.areaRng[:1]
        ev.params.areaRngLbl = ["all"]
        ev.params.maxDets = [100]
        ev.evaluate()
        self.matches = np.asarray(ev.evalImgs, dtype=object).reshape(len(ev.params.catIds), len(image_ids))
        self.evaluator = ev
        self.image_count = len(image_ids)

    def rescore(self, positions: np.ndarray):
        ev = self.evaluator
        # Each occurrence of a sampled frame is a separate image for accumulation.
        ev.evalImgs = self.matches[:, positions].flatten().tolist()
        ev._paramsEval = copy.deepcopy(ev.params)
        ev._paramsEval.imgIds = list(range(len(positions)))
        params = copy.deepcopy(ev._paramsEval)
        ev.accumulate(params)
        return scores(ev)


def summarize(values) -> dict:
    values = np.asarray(values)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "n": len(values)}


def interval(values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    return {"lower": float(np.quantile(valid, 0.025)) if len(valid) else None,
            "upper": float(np.quantile(valid, 0.975)) if len(valid) else None,
            "valid_draws": len(valid)}


def paired_training_seeds(groups: dict) -> bool:
    seed_sets = []
    for runs in groups.values():
        seeds = []
        for run in runs:
            match = re.search(r"_seed(\d+)(?:/|$)", Path(run).as_posix())
            if match is None:
                return False
            seeds.append(int(match[1]))
        if not seeds or len(seeds) != len(set(seeds)):
            return False
        seed_sets.append(set(seeds))
    return all(seeds == seed_sets[0] for seeds in seed_sets)


def view_clusters(ground_truth: dict, group_report: Path | None) -> list[np.ndarray]:
    """Image positions grouped by camera view, in COCO's sorted image-id order."""
    images = sorted(ground_truth["images"], key=lambda item: item["id"])
    if group_report is None:
        return [np.array([position]) for position in range(len(images))]
    view = {}
    for group in read_json(group_report)["groups"]:
        view.update({Path(member).name: group["group_id"] for member in group["members"]})
    missing = sorted({image["file_name"] for image in images} - view.keys())
    if missing:
        raise ValueError(f"{group_report} has no view group for {len(missing)} evaluated images, including {missing[0]}")
    clusters: dict = {}
    for position, image in enumerate(images):
        clusters.setdefault(view[image["file_name"]], []).append(position)
    return [np.array(positions) for positions in clusters.values()]


def summarize_experiment(root: Path, groups: dict, draws: int, seed: int,
                         group_report: Path | None = None) -> dict:
    reference = None
    rows, cached = {}, {}
    for label, runs in groups.items():
        if not runs or len(runs) != len(set(runs)):
            raise ValueError(f"{label}: provide at least one run and list each run once")
        metrics, point, curves, matches = [], [], [], []
        for run in runs:
            test = evaluation_dir(root, run)
            gt = read_json(test / "ground_truth.json")
            if not gt["images"] or not gt["annotations"]:
                raise ValueError(f"{test}: test ground truth has no images or annotations")
            if reference is None:
                reference = gt
            elif gt != reference:
                raise ValueError(f"{test}: test ground truth differs within the comparison")
            model = CocoMatches(gt, read_json(test / "predictions.json"))
            ap, curve = model.rescore(np.arange(model.image_count))
            run_metrics = read_json(test / "metrics.json")
            if not has_standard_operating_point(run_metrics):
                raise ValueError(f"{test}: re-evaluate to record precision, recall and F1 at confidence 0.25 and IoU 0.5")
            metrics.append(run_metrics)
            matches.append(model)
            point.append(ap)
            curves.append(curve)
        cached[label] = matches
        metrics_by_seed = {
            key: summarize([row[key] for row in metrics if row.get(key, -1) >= 0])
            for key in ("precision", "recall", "f1", "AP_small", "AP_medium", "AP_large")
            if any(row.get(key, -1) >= 0 for row in metrics)
        }
        per_class = {}
        for name in sorted({name for row in metrics for name in row.get("per_class", {})}):
            per_class[name] = {
                key: summarize([row["per_class"][name][key] for row in metrics if name in row.get("per_class", {})])
                for key in ("AP50", "AP50_95")
            }
            per_class[name]["gt_boxes"] = next(row["per_class"][name].get("gt_boxes") for row in metrics
                                               if name in row.get("per_class", {}))
        sizes = metrics[0].get("gt_boxes_by_size", {})
        rows[label] = {
            "runs": runs, "gt_boxes_by_size": sizes, "metrics": {**metrics_by_seed,
                                      "AP50": summarize(np.asarray(point)[:, 0]),
                                      "AP50_95": summarize(np.asarray(point)[:, 1])},
            "per_class_ultralytics": per_class,
            "pr50": [float(value) for value in np.mean(curves, axis=0)],
        }
    n_images = len(reference["images"])
    clusters = view_clusters(reference, group_report)
    rng = np.random.default_rng(seed)
    samples = {label: np.empty((draws, 2)) for label in rows}
    for i in range(draws):
        # Sorting preserves COCO's image order for tied detection confidences.
        # Images from one camera view are not independent, so whole views are drawn together.
        picked = rng.integers(len(clusters), size=len(clusters))
        positions = np.sort(np.concatenate([clusters[j] for j in picked]))
        for label, models in cached.items():
            samples[label][i] = np.mean([model.rescore(positions)[0] for model in models], axis=0)
    metric_names = ("AP50", "AP50_95")
    for label, row in rows.items():
        row["ci95"] = {key: interval(samples[label][:, j]) for j, key in enumerate(metric_names)}
    baseline = next(iter(rows))
    differences = {
        label: {key: {
            "difference": rows[label]["metrics"][key]["mean"] - rows[baseline]["metrics"][key]["mean"],
            **interval(samples[label][:, j] - samples[baseline][:, j]),
        } for j, key in enumerate(metric_names)}
        for label in rows if label != baseline
    }
    return {"images": n_images, "view_groups": len(clusters), "groups": rows, "baseline": baseline, "paired_differences": differences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON mapping experiments to groups and run directories")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    resampling = parser.add_mutually_exclusive_group()
    resampling.add_argument("--groups", type=Path, default=Path("data/splits/camera_group_report.json"),
                            help="camera-view groups used as the bootstrap resampling unit")
    resampling.add_argument("--iid", action="store_true", help="resample individual images for ungrouped fixtures")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least two")
    manifest = read_json(args.manifest)
    if not manifest or any(len(groups) < 2 for groups in manifest.values()):
        parser.error("Each experiment must specify at least two comparison groups")
    group_report = None if args.iid else args.groups
    if group_report is not None and not group_report.is_file():
        parser.error(f"Missing camera-view groups: {group_report}")
    output = {
        "bootstrap_seed": args.seed,
        "bootstrap_draws": args.draws,
        "bootstrap_resampling": ({"unit": "image"} if group_report is None else {
            "unit": "camera_view", "path": group_report.as_posix(),
            "sha256": hashlib.sha256(group_report.read_bytes()).hexdigest(),
        }),
        "recall_grid": np.linspace(0, 1, 101).tolist(),
        "experiments": {},
    }
    for name, groups in manifest.items():
        if name in ("E3", "E3_ST") and not paired_training_seeds(groups):
            parser.error(f"{name} requires the same completed training seeds for both label configurations")
        print(f"Scoring {name}")
        # Suppress pycocotools progress prints without retaining the whole bootstrap log.
        with open(os.devnull, "w") as log, redirect_stdout(log):
            output["experiments"][name] = summarize_experiment(args.results, groups, args.draws, args.seed,
                                                                      group_report)
    path = args.results / "stats" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
