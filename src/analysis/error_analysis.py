"""Analyze COCO-format predictions exported by src/evaluate.py.

Example:
    python src/analysis/error_analysis.py --data data/uvh26/yolo_MV/data.yaml
      --pred yolo11s=results/E1/yolo11s_seed0/test/predictions.json
      --pred rtdetr=results/E1/rtdetr-l_seed0/test/predictions.json

The script applies one confidence and IoU threshold to every supplied model,
then writes per-class, size, density, confusion, and visual error summaries.

Matching ignores the class, so that confusions can be counted: a wrong-class box
with a higher score takes the ground-truth box. Its precision and recall are
therefore lower than those in test/metrics.json. Quote metrics.json for scores.
"""

import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw


def resolve_dataset(data_yaml: Path) -> tuple[Path, dict, list[str], list[Path]]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
        if not root.exists():
            root = (data_yaml.parent / data.get("path", ".")).resolve()
    raw_names = data["names"]
    names = ([raw_names[key] for key in sorted(raw_names, key=lambda item: int(item))]
             if isinstance(raw_names, dict) else list(raw_names))
    value = data.get("test")
    if not value:
        raise ValueError(f"Dataset YAML has no test split: {data_yaml}")
    split_path = Path(value)
    if not split_path.is_absolute():
        split_path = root / split_path
    if split_path.suffix == ".txt":
        images = []
        for line in split_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                image_path = Path(line)
                images.append(image_path if image_path.is_absolute() else (split_path.parent / image_path).resolve())
    else:
        images = sorted(path for path in split_path.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return root, data, names, images


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    try:
        index = len(parts) - 1 - parts[::-1].index("images")
        parts[index] = "labels"
        return Path(*parts).with_suffix(".txt")
    except ValueError as exc:
        raise ValueError(f"Image path has no images directory: {image}") from exc


def read_ground_truth(images: list[Path], names: list[str]) -> dict[int, dict]:
    result = {}
    for image in images:
        image_id = int(image.stem)
        with Image.open(image) as opened:
            width, height = opened.size
        objects = []
        labels = label_path(image)
        if labels.is_file():
            for line in labels.read_text(encoding="utf-8").splitlines():
                cls, cx, cy, bw, bh = (float(value) for value in line.split()[:5])
                bw, bh = bw * width, bh * height
                objects.append({
                    "class": int(cls), "name": names[int(cls)],
                    "box": (cx * width - bw / 2, cy * height - bh / 2,
                            cx * width + bw / 2, cy * height + bh / 2),
                    "area": bw * bh,
                })
        result[image_id] = {"path": image, "width": width, "height": height, "objects": objects}
    return result


def box_iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def draw_gallery(rows: list[dict], ground_truth: dict, names: list[str], output: Path,
                 kind: str, limit: int = 16) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = rows[:limit]
    if not selected:
        return 0
    tile_w, tile_h, cols = 640, 380, 2
    canvas = Image.new("RGB", (tile_w * cols, tile_h * ((len(selected) + 1) // cols)), "white")
    canvas_draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(selected):
        image_id = row["image_id"]
        item = ground_truth[image_id]
        with Image.open(item["path"]) as opened:
            image = opened.convert("RGB")
            image.thumbnail((tile_w, tile_h - 24), Image.Resampling.LANCZOS)
            sx, sy = image.width / item["width"], image.height / item["height"]
            draw = ImageDraw.Draw(image)
            missed = set(row.get("missed_gt_indices", []))
            for gt_index, gt in enumerate(item["objects"]):
                x1, y1, x2, y2 = gt["box"]
                color = "red" if gt_index in missed else "lime"
                draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=color, width=2)
                draw.text((x1 * sx, max(0, y1 * sy - 12)), f"GT {gt['name']}",
                          fill=color, stroke_width=2, stroke_fill="black")
            for pred in row["predictions"]:
                x1, y1, x2, y2 = pred["box"]
                color = "red" if pred["status"] == "FP" else "cyan"
                draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), outline=color, width=2)
                draw.text((x1 * sx, max(0, y1 * sy - 12)),
                          f"{pred['status']} {names[pred['class']]} {pred['score']:.2f}",
                          fill=color, stroke_width=2, stroke_fill="black")
            col, r = index % cols, index // cols
            x0, y0 = col * tile_w, r * tile_h
            canvas.paste(image, (x0, y0 + 22))
            canvas_draw.text((x0 + 8, y0 + 4), f"{kind}: image {image_id}", fill="black")
    canvas.save(output)
    return len(selected)


def analyze(name: str, prediction_file: Path, ground_truth: dict, names: list[str],
            output: Path, confidence: float, iou_threshold: float) -> dict:
    raw = json.loads(prediction_file.read_text(encoding="utf-8"))
    preds_by_image = defaultdict(list)
    for row in raw:
        score = float(row.get("score", 0))
        if score < confidence:
            continue
        image_id = int(row["image_id"])
        cls = int(row["category_id"]) - 1
        x, y, width, height = map(float, row["bbox"])
        preds_by_image[image_id].append({
            "class": cls, "box": (x, y, x + width, y + height), "score": score,
            "status": "FP", "matched_gt": None,
        })

    counts = {index: Counter() for index in range(len(names))}
    confusion = Counter()
    size_counts = defaultdict(Counter)
    density_counts = defaultdict(Counter)
    error_rows = []
    for image_id, item in ground_truth.items():
        gts = item["objects"]
        preds = sorted(preds_by_image.get(image_id, []), key=lambda row: -row["score"])
        matched_gt = set()
        for pred in preds:
            candidates = [(box_iou(pred["box"], gt["box"]), index, gt)
                          for index, gt in enumerate(gts) if index not in matched_gt]
            best_iou, best_index, best_gt = max(candidates, default=(0.0, -1, None), key=lambda row: row[0])
            if best_gt is not None and best_iou >= iou_threshold:
                matched_gt.add(best_index)
                pred["matched_gt"] = best_index
                if pred["class"] == best_gt["class"]:
                    pred["status"] = "TP"
                    counts[pred["class"]]["tp"] += 1
                else:
                    pred["status"] = "CLASS_MISMATCH"
                    counts[pred["class"]]["fp"] += 1
                    confusion[(best_gt["class"], pred["class"])] += 1
            else:
                counts[pred["class"]]["fp"] += 1

        missed_gt = set()
        density = "sparse (0-5)" if len(gts) <= 5 else "medium (6-10)" if len(gts) <= 10 else "crowded (>10)"
        for index, gt in enumerate(gts):
            area = gt["area"]
            bucket = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            size_counts[bucket]["gt"] += 1
            mismatched = any(pred["matched_gt"] == index and pred["class"] != gt["class"] for pred in preds)
            if index not in matched_gt or mismatched:
                missed_gt.add(index)
                counts[gt["class"]]["fn"] += 1
                size_counts[bucket]["fn"] += 1
            else:
                size_counts[bucket]["tp"] += 1
        density_counts[density]["gt"] += len(gts)
        density_counts[density]["fn"] += len(missed_gt)
        density_counts[density]["tp"] += len(gts) - len(missed_gt)
        for pred in preds:
            if pred["status"] == "FP":
                density_counts[density]["fp"] += 1
            elif pred["status"] == "CLASS_MISMATCH":
                density_counts[density]["class_mismatch"] += 1
        failed_preds = [pred for pred in preds if pred["status"] != "TP"]
        if failed_preds or missed_gt:
            error_rows.append({"image_id": image_id, "path": str(item["path"]),
                               "false_positives_or_confusions": len(failed_preds),
                               "false_negatives": len(missed_gt), "missed_gt_indices": sorted(missed_gt),
                               "predictions": preds})

    summary_rows = []
    for index, class_name in enumerate(names):
        tp, fp, fn = counts[index]["tp"], counts[index]["fp"], counts[index]["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        summary_rows.append({"model": name, "class": class_name, "tp": tp, "fp": fp, "fn": fn,
                             "precision": precision, "recall": recall,
                             "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0})
    model_dir = output / name
    model_dir.mkdir(parents=True, exist_ok=True)
    def save_rows(filename: str, rows: list[dict]) -> None:
        fields = list(rows[0]) if rows else []
        with (model_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if fields:
                writer.writeheader()
                writer.writerows(rows)
    save_rows("per_class.csv", summary_rows)
    save_rows("class_confusions.csv", [
        {"ground_truth": names[gt], "predicted": names[pred], "count": count}
        for (gt, pred), count in sorted(confusion.items())])
    save_rows("object_size.csv", [
        {"size": bucket, "ground_truth": size_counts[bucket]["gt"],
         "matched": size_counts[bucket]["tp"], "missed": size_counts[bucket]["fn"],
         "recall": size_counts[bucket]["tp"] / size_counts[bucket]["gt"] if size_counts[bucket]["gt"] else 0.0}
        for bucket in ("small", "medium", "large")])
    save_rows("scene_density.csv", [
        {"density": bucket, "tp": density_counts[bucket]["tp"],
         "fp": density_counts[bucket]["fp"] + density_counts[bucket]["class_mismatch"],
         "fn": density_counts[bucket]["fn"], "ground_truth": density_counts[bucket]["gt"],
         "precision": density_counts[bucket]["tp"] /
                      (density_counts[bucket]["tp"] + density_counts[bucket]["fp"] +
                       density_counts[bucket]["class_mismatch"])
                      if density_counts[bucket]["tp"] + density_counts[bucket]["fp"] +
                         density_counts[bucket]["class_mismatch"] else 0.0,
         "recall": density_counts[bucket]["tp"] / density_counts[bucket]["gt"]
                   if density_counts[bucket]["gt"] else 0.0}
        for bucket in ("sparse (0-5)", "medium (6-10)", "crowded (>10)")])
    (model_dir / "errors.json").write_text(json.dumps(error_rows, indent=2) + "\n", encoding="utf-8")
    fp_gallery = draw_gallery([row for row in error_rows if row["false_positives_or_confusions"]],
                              ground_truth, names, model_dir / "false_positive_gallery.png",
                              "FP / class mismatch")
    fn_gallery = draw_gallery([row for row in error_rows if row["false_negatives"]],
                              ground_truth, names, model_dir / "false_negative_gallery.png", "FN")
    return {"model": name, "test_images": len(ground_truth), "images_with_errors": len(error_rows),
            "fp_gallery_images": fp_gallery, "fn_gallery_images": fn_gallery,
            "confidence_threshold": confidence, "iou_threshold": iou_threshold}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pred", action="append", required=True, metavar="NAME=JSON",
                        help="COCO prediction JSON; repeat once per model")
    parser.add_argument("--output", type=Path, default=Path("results/error_analysis"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    _, _, names, images = resolve_dataset(args.data)
    ground_truth = read_ground_truth(images, names)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.yaml").write_text(
        f"data: {args.data.as_posix()}\nconfidence: {args.confidence}\niou: {args.iou}\n",
        encoding="utf-8")
    (args.output / "env.json").write_text(
        json.dumps({"python": platform.python_version()}, indent=2) + "\n", encoding="utf-8")
    summaries = []
    for spec in args.pred:
        if "=" not in spec:
            parser.error(f"Invalid --pred value {spec!r}; use NAME=path.json")
        name, raw_path = spec.split("=", 1)
        summaries.append(analyze(name, Path(raw_path), ground_truth, names, args.output,
                                 args.confidence, args.iou))
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
