"""Error analysis of COCO-format test predictions exported by src/evaluate.py.

Example (one run per seed; runs named <model>_seed<k> are also averaged):
    python src/analysis/error_analysis.py --data data/uvh26/yolo_MV/data.yaml
      --pred yolo11s_seed0=results/E1/yolo11s_seed0/test/predictions.json
      --pred rtdetr-l_seed0=results/E1/rtdetr-l_seed0/test/predictions.json

Every run uses the same confidence and IoU threshold (default 0.25 and 0.5, the
operating point of src/evaluate.py). The analysis has two steps:

1. Matching per class, in the same way as COCOeval (highest score first, each
   prediction takes the unmatched ground-truth box of its class with the highest
   IoU). TP, FP and FN therefore equal `operating_point` in test/metrics.json;
   the script checks this when a metrics.json sits next to the predictions file.
2. Each unmatched prediction gets one error type, following the definitions of
   TIDE (Bolya et al., ECCV 2020), without TIDE's weighting by AP. The checks run
   in the order below, while TIDE checks localisation first:
   class (IoU >= 0.5 with a box of another class), duplicate (IoU >= 0.5 with a
   box of its class that a higher-scoring prediction already took), localisation
   (0.1 <= IoU < 0.5 with a box of its class), class and localisation
   (0.1 <= IoU < 0.5 with a box of another class) and background (IoU < 0.1 with
   every box). Each missed box gets one type too: class (a class error points at
   it), localisation (a prediction of its class overlaps it with 0.1 <= IoU < 0.5)
   or missed (no prediction of any class overlaps it with IoU >= 0.1).

Object size uses the box width x height in pixels with the COCO limits (32^2 and
96^2), as src/evaluate.py does. Scene density counts the ground-truth boxes in
the image. Frame condition comes from results/data_analysis/frame_quality.csv.
"""

import argparse
import csv
import json
import platform
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

FP_TYPES = ("class", "duplicate", "localisation", "class+localisation", "background")
FN_TYPES = ("class", "localisation", "missed")
SIZES = ("small", "medium", "large")
DENSITIES = ("sparse (0-5)", "medium (6-10)", "crowded (>10)")
CONDITIONS = ("colour", "greyscale", "broken")
BACKGROUND_IOU = 0.1
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")  # fixed order, never cycled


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


def size_bucket(area: float) -> str:
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def density_bucket(count: int) -> str:
    return DENSITIES[0] if count <= 5 else DENSITIES[1] if count <= 10 else DENSITIES[2]


def read_frame_conditions(path: Path | None) -> dict[int, str]:
    """Image id -> greyscale or broken, from the data analysis; other frames are colour."""
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        return {int(Path(row["image"]).stem): row["kind"] for row in csv.DictReader(stream)
                if row["split"] == "test"}


def read_ground_truth(images: list[Path], names: list[str], conditions: dict[int, str]) -> dict[int, dict]:
    result = {}
    for image in images:
        image_id = int(image.stem)
        with Image.open(image) as opened:
            width, height = opened.size
        objects = []
        labels = label_path(image)
        if labels.is_file():
            for line in labels.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls, cx, cy, bw, bh = (float(value) for value in line.split()[:5])
                bw, bh = bw * width, bh * height
                objects.append({
                    "class": int(cls),
                    "box": (cx * width - bw / 2, cy * height - bh / 2,
                            cx * width + bw / 2, cy * height + bh / 2),
                    "area": bw * bh,
                })
        result[image_id] = {"path": image, "width": width, "height": height, "objects": objects,
                            "density": density_bucket(len(objects)),
                            "condition": conditions.get(image_id, "colour")}
    return result


def box_iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def read_predictions(path: Path, confidence: float) -> dict[int, list[dict]]:
    by_image = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8")):
        score = float(row["score"])
        if score < confidence:
            continue
        x, y, width, height = map(float, row["bbox"])
        by_image[int(row["image_id"])].append({
            "class": int(row["category_id"]) - 1, "box": (x, y, x + width, y + height),
            "area": width * height, "score": score,
        })
    return by_image


def match_image(gts: list[dict], preds: list[dict], iou_threshold: float) -> None:
    """Per-class greedy matching as in COCOeval; sets pred['gt'] and gt['pred'] in place."""
    for gt in gts:
        gt["pred"] = None
    # COCOeval sorts by score with a stable sort, so ties keep the file order.
    for pred in sorted(preds, key=lambda row: -row["score"]):
        pred["gt"] = None
        best, best_iou = None, min(iou_threshold, 1 - 1e-10)
        for index, gt in enumerate(gts):
            if gt["class"] != pred["class"] or gt["pred"] is not None:
                continue
            iou = box_iou(pred["box"], gt["box"])
            if iou >= best_iou:  # COCOeval keeps the last box on ties
                best, best_iou = index, iou
        if best is not None:
            pred["gt"] = best
            gts[best]["pred"] = pred


def classify_errors(gts: list[dict], preds: list[dict], iou_threshold: float) -> None:
    """Give every unmatched prediction and every missed box one error type."""
    for gt in gts:
        gt["error"] = None
        gt["blamed_by"] = None
    for pred in preds:
        pred["error"] = None
        pred["error_gt"] = None
        if pred["gt"] is not None:
            continue
        same = [(box_iou(pred["box"], gt["box"]), index) for index, gt in enumerate(gts)
                if gt["class"] == pred["class"]]
        other = [(box_iou(pred["box"], gt["box"]), index) for index, gt in enumerate(gts)
                 if gt["class"] != pred["class"]]
        # Prefer missed boxes for a class error, so that a confusion is not
        # charged to a box that another prediction already found.
        other_missed = [row for row in other if gts[row[1]]["pred"] is None]
        best_same = max(same, default=(0.0, None))
        best_other = max(other, default=(0.0, None))
        best_other_missed = max(other_missed, default=(0.0, None))
        if best_other_missed[0] >= iou_threshold:
            pred["error"], pred["error_gt"] = "class", best_other_missed[1]
        elif best_other[0] >= iou_threshold:
            pred["error"], pred["error_gt"] = "class", best_other[1]
        elif best_same[0] >= iou_threshold:
            pred["error"], pred["error_gt"] = "duplicate", best_same[1]
        elif best_same[0] >= BACKGROUND_IOU:
            pred["error"], pred["error_gt"] = "localisation", best_same[1]
        elif best_other[0] >= BACKGROUND_IOU:
            pred["error"], pred["error_gt"] = "class+localisation", best_other[1]
        else:
            pred["error"] = "background"
    for pred in sorted(preds, key=lambda row: -row["score"]):
        if pred["error"] == "class" and gts[pred["error_gt"]]["pred"] is None \
                and gts[pred["error_gt"]]["blamed_by"] is None:
            gts[pred["error_gt"]]["blamed_by"] = pred
    for gt in gts:
        if gt["pred"] is not None:
            continue
        if gt["blamed_by"] is not None:
            gt["error"] = "class"
        elif any(pred["class"] == gt["class"] and box_iou(pred["box"], gt["box"]) >= BACKGROUND_IOU
                 for pred in preds):
            gt["error"] = "localisation"
        else:
            gt["error"] = "missed"


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def prf(tp: int, fp: int, fn: int) -> dict:
    precision, recall = rate(tp, tp + fp), rate(tp, tp + fn)
    return {"precision": precision, "recall": recall,
            "f1": rate(2 * precision * recall, precision + recall)}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def crop_tile(item: dict, focus: tuple, boxes: list[tuple], caption: str, tile: int = 220) -> Image.Image:
    """Square crop around `focus` with context; boxes are (box, colour) in image pixels."""
    x1, y1, x2, y2 = focus
    side = max(x2 - x1, y2 - y1) * 1.8 + 48
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(0.0, cx - side / 2), max(0.0, item["width"] - side))
    top = min(max(0.0, cy - side / 2), max(0.0, item["height"] - side))
    region = (left, top, min(item["width"], left + side), min(item["height"], top + side))
    with Image.open(item["path"]) as opened:
        crop = opened.convert("RGB").crop(tuple(round(v) for v in region))
    scale = tile / max(crop.width, crop.height)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                       Image.Resampling.LANCZOS)
    crop_draw = ImageDraw.Draw(crop)  # drawing on the crop keeps boxes inside the tile
    for box, colour in boxes:
        crop_draw.rectangle(((box[0] - left) * scale, (box[1] - top) * scale,
                             (box[2] - left) * scale, (box[3] - top) * scale), outline=colour, width=3)
    out = Image.new("RGB", (tile, tile + 30), "white")
    out.paste(crop, ((tile - crop.width) // 2, (tile - crop.height) // 2))
    draw = ImageDraw.Draw(out)
    for line, text in enumerate(caption.split("\n")[:2]):
        draw.text((4, tile + 2 + line * 14), text, fill="#191919")
    return out


def draw_gallery(rows: list[tuple[str, list[Image.Image]]], output: Path, title: str, per_row: int) -> int:
    """One row of tiles per error type, with the type name on the left."""
    rows = [(label, tiles) for label, tiles in rows if tiles]
    if not rows:
        return 0
    tile_w, tile_h = rows[0][1][0].size
    label_w, title_h = 150, 28
    canvas = Image.new("RGB", (label_w + per_row * (tile_w + 4), title_h + len(rows) * (tile_h + 6)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="#191919")
    for r, (label, tiles) in enumerate(rows):
        y = title_h + r * (tile_h + 6)
        draw.text((8, y + tile_h // 2 - 7), label, fill="#191919")
        for c, tile in enumerate(tiles[:per_row]):
            canvas.paste(tile, (label_w + c * (tile_w + 4), y))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=85)
    return sum(min(len(tiles), per_row) for _, tiles in rows)


def galleries(model_dir: Path, name: str, ground_truth: dict, names: list[str], per_row: int) -> int:
    """FP rows: the highest-scoring errors of each type. FN rows: the largest missed boxes
    of each type. At most one tile per image in a row, so one scene cannot fill it."""
    fp_rows, fn_rows = [], []
    gt_colour, pred_colour = "#00ff66", "#ff2d2d"
    for error in FP_TYPES:
        found = [(pred["score"], image_id, pred) for image_id, item in ground_truth.items()
                 for pred in item["preds"] if pred["error"] == error]
        tiles, seen = [], set()
        for score, image_id, pred in sorted(found, key=lambda row: (-row[0], row[1])):
            if image_id in seen:
                continue
            seen.add(image_id)
            item = ground_truth[image_id]
            near = [(gt["box"], gt_colour) for gt in item["objects"]
                    if box_iou(gt["box"], pred["box"]) > 0]
            target = item["objects"][pred["error_gt"]] if pred["error_gt"] is not None else None
            truth = f"GT {names[target['class']]}" if target else "no GT box"
            tiles.append(crop_tile(item, pred["box"], near + [(pred["box"], pred_colour)],
                                   f"{image_id}: {names[pred['class']]} {score:.2f}\n{truth}"))
            if len(tiles) == per_row:
                break
        fp_rows.append((f"FP: {error}", tiles))
    for error in FN_TYPES:
        found = [(gt["area"], image_id, gt) for image_id, item in ground_truth.items()
                 for gt in item["objects"] if gt["error"] == error]
        tiles, seen = [], set()
        for area, image_id, gt in sorted(found, key=lambda row: (-row[0], row[1])):
            if image_id in seen:
                continue
            seen.add(image_id)
            item = ground_truth[image_id]
            near = [(pred["box"], pred_colour) for pred in item["preds"]
                    if box_iou(gt["box"], pred["box"]) > 0]
            extra = f"pred {names[gt['blamed_by']['class']]}" if gt["blamed_by"] else ""
            tiles.append(crop_tile(item, gt["box"], near + [(gt["box"], gt_colour)],
                                   f"{image_id}: GT {names[gt['class']]}\n{extra}"))
            if len(tiles) == per_row:
                break
        fn_rows.append((f"FN: {error}", tiles))
    count = draw_gallery(fp_rows, model_dir / "false_positive_gallery.jpg",
                         f"{name}: highest-scoring false positives of each type "
                         "(red = prediction, green = ground truth)", per_row)
    count += draw_gallery(fn_rows, model_dir / "false_negative_gallery.jpg",
                          f"{name}: largest missed ground-truth boxes of each type "
                          "(green = missed box, red = predictions)", per_row)
    # Compact figure for the report. Three tiles per row keep the labels readable on an A4 page.
    rows = dict(fp_rows + fn_rows)
    draw_gallery([(key, rows[key]) for key in ("FP: class", "FP: background", "FN: class", "FN: missed")],
                 model_dir / "error_examples.jpg", f"{name} (red = prediction, green = ground truth)", 3)
    return count


def analyze(name: str, prediction_file: Path, ground_truth: dict, names: list[str], output: Path,
            confidence: float, iou_threshold: float, per_row: int) -> dict:
    preds_by_image = read_predictions(prediction_file, confidence)
    unknown = set(preds_by_image) - set(ground_truth)
    if unknown:
        raise ValueError(f"{prediction_file}: {len(unknown)} image ids are not in the test set")

    per_class = {index: Counter() for index in range(len(names))}
    by_size, by_density, by_condition = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    fp_types, fn_types = Counter(), Counter()
    fp_types_by_class, fn_types_by_class = defaultdict(Counter), defaultdict(Counter)
    confusion = Counter()
    images = []
    for image_id, item in ground_truth.items():
        gts = [dict(gt) for gt in item["objects"]]
        preds = preds_by_image.get(image_id, [])
        match_image(gts, preds, iou_threshold)
        classify_errors(gts, preds, iou_threshold)
        item_view = {**item, "objects": gts, "preds": preds}
        images.append((image_id, item_view))
        groups = (by_density[item["density"]], by_condition[item["condition"]])
        for gt in gts:
            hit = gt["pred"] is not None
            for counter in (per_class[gt["class"]], by_size[size_bucket(gt["area"])], *groups):
                counter["gt"] += 1
                counter["tp" if hit else "fn"] += 1
            if not hit:
                fn_types[gt["error"]] += 1
                fn_types_by_class[gt["class"]][gt["error"]] += 1
        for pred in preds:
            if pred["gt"] is not None:
                continue
            for counter in (per_class[pred["class"]], by_size[size_bucket(pred["area"])], *groups):
                counter["fp"] += 1
            fp_types[pred["error"]] += 1
            fp_types_by_class[pred["class"]][pred["error"]] += 1
            if pred["error"] == "class":
                confusion[(gts[pred["error_gt"]]["class"], pred["class"])] += 1
    view = dict(images)

    model_dir = output / name
    tp = sum(c["tp"] for c in per_class.values())
    fp = sum(c["fp"] for c in per_class.values())
    fn = sum(c["fn"] for c in per_class.values())
    write_csv(model_dir / "per_class.csv", [
        {"class": names[i], "gt": c["gt"], "tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
         **prf(c["tp"], c["fp"], c["fn"]),
         **{f"fp_{t}": fp_types_by_class[i][t] for t in FP_TYPES},
         **{f"fn_{t}": fn_types_by_class[i][t] for t in FN_TYPES}}
        for i, c in per_class.items()])
    write_csv(model_dir / "class_confusions.csv", [
        {"ground_truth": names[g], "predicted": names[p], "count": n,
         "share_of_gt_class": rate(n, per_class[g]["gt"])}
        for (g, p), n in sorted(confusion.items(), key=lambda row: (-row[1], row[0]))])
    write_csv(model_dir / "error_types.csv",
              [{"error": "FP", "type": t, "count": fp_types[t], "share": rate(fp_types[t], fp)}
               for t in FP_TYPES] +
              [{"error": "FN", "type": t, "count": fn_types[t], "share": rate(fn_types[t], fn)}
               for t in FN_TYPES])
    # FP by size uses the predicted box; precision per size is therefore approximate.
    write_csv(model_dir / "object_size.csv", [
        {"size": s, "gt": by_size[s]["gt"], "tp": by_size[s]["tp"], "fn": by_size[s]["fn"],
         "fp_by_predicted_size": by_size[s]["fp"], "recall": rate(by_size[s]["tp"], by_size[s]["gt"])}
        for s in SIZES])
    for filename, key, buckets, table in (("scene_density.csv", "density", DENSITIES, by_density),
                                          ("frame_condition.csv", "condition", CONDITIONS, by_condition)):
        image_counts = Counter(item[key] for item in ground_truth.values())
        write_csv(model_dir / filename, [
            {key: b, "images": image_counts[b], "gt": table[b]["gt"], "tp": table[b]["tp"],
             "fp": table[b]["fp"], "fn": table[b]["fn"], **prf(table[b]["tp"], table[b]["fp"], table[b]["fn"])}
            for b in buckets])
    errors = []
    for image_id, item in images:
        wrong = [p for p in item["preds"] if p["gt"] is None]
        missed = [g for g in item["objects"] if g["pred"] is None]
        if wrong or missed:
            errors.append({
                "image_id": image_id, "density": item["density"], "condition": item["condition"],
                "false_positives": [{"class": names[p["class"]], "score": round(p["score"], 5),
                                     "box_xyxy": [round(v, 1) for v in p["box"]], "type": p["error"]}
                                    for p in wrong],
                "false_negatives": [{"class": names[g["class"]], "box_xyxy": [round(v, 1) for v in g["box"]],
                                     "type": g["error"]} for g in missed]})
    (model_dir / "errors.json").write_text(json.dumps(errors, indent=1) + "\n", encoding="utf-8")
    tiles = galleries(model_dir, name, view, names, per_row)

    summary = {"model": name, "predictions": str(prediction_file), "test_images": len(ground_truth),
               "confidence": confidence, "iou": iou_threshold, "tp": tp, "fp": fp, "fn": fn,
               **prf(tp, fp, fn), "images_with_errors": len(errors), "gallery_tiles": tiles}
    metrics_file = prediction_file.parent / "metrics.json"
    if metrics_file.is_file():
        point = json.loads(metrics_file.read_text(encoding="utf-8")).get("operating_point", {})
        if point.get("confidence") == confidence and point.get("iou") == iou_threshold:
            summary["matches_metrics_json"] = (point.get("tp"), point.get("fp"), point.get("fn")) == (tp, fp, fn)
            if not summary["matches_metrics_json"]:
                print(f"WARNING {name}: TP/FP/FN {tp}/{fp}/{fn} differ from {metrics_file} "
                      f"{point.get('tp')}/{point.get('fp')}/{point.get('fn')}", file=sys.stderr)
    return summary


def group_of(name: str) -> str:
    match = re.fullmatch(r"(.+)_seed\d+", name)
    return match.group(1) if match else name


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(output: Path, runs: list[str]) -> dict[str, list[str]]:
    """Mean and sample SD over the seeds of each model, for every table."""
    groups = defaultdict(list)
    for run in runs:
        groups[group_of(run)].append(run)
    tables = {"per_class.csv": ["class"], "error_types.csv": ["error", "type"],
              "object_size.csv": ["size"], "scene_density.csv": ["density"],
              "frame_condition.csv": ["condition"]}
    for filename, keys in tables.items():
        rows = []
        for group, members in groups.items():
            data = []
            for member in members:
                with (output / member / filename).open(encoding="utf-8") as stream:
                    data.append(list(csv.DictReader(stream)))
            for index, first in enumerate(data[0]):
                row = {"model": group, "seeds": len(members), **{k: first[k] for k in keys}}
                for field in first:
                    if field in keys:
                        continue
                    mean, sd = mean_sd([float(table[index][field]) for table in data])
                    row[f"{field}_mean"], row[f"{field}_sd"] = round(mean, 4), round(sd, 4)
                rows.append(row)
        write_csv(output / "aggregate" / filename, rows)
    rows = []
    for group, members in groups.items():
        found = []
        for member in members:
            with (output / member / "class_confusions.csv").open(encoding="utf-8") as stream:
                found.append({(r["ground_truth"], r["predicted"]): int(r["count"])
                              for r in csv.DictReader(stream)})
        for pair in set().union(*found):
            mean, sd = mean_sd([table.get(pair, 0) for table in found])
            rows.append({"model": group, "seeds": len(members), "ground_truth": pair[0],
                         "predicted": pair[1], "count_mean": round(mean, 2), "count_sd": round(sd, 2)})
    rows.sort(key=lambda r: (r["model"], -r["count_mean"], r["ground_truth"], r["predicted"]))
    write_csv(output / "aggregate" / "class_confusions.csv", rows)
    return dict(groups)


def plot(output: Path, groups: dict[str, list[str]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load(filename: str) -> list[dict]:
        with (output / "aggregate" / filename).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    names = list(groups)
    colours = {group: SERIES_COLOURS[i] for i, group in enumerate(names)}
    width = 0.8 / len(names)
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
             "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
             "font.size": 9}
    with plt.rc_context(style):
        error_rows = load("error_types.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [5, 3]})
        for ax, kind, types in ((axes[0], "FP", FP_TYPES), (axes[1], "FN", FN_TYPES)):
            for g, group in enumerate(names):
                rows = {r["type"]: r for r in error_rows if r["model"] == group and r["error"] == kind}
                ys = [i + (g - (len(names) - 1) / 2) * width for i in range(len(types))]
                means = [float(rows[t]["count_mean"]) for t in types]
                sds = [float(rows[t]["count_sd"]) for t in types]
                ax.barh(ys, means, height=width * 0.9, xerr=sds, color=colours[group], label=group,
                        error_kw={"ecolor": "#191919", "elinewidth": 1, "capsize": 2})
                for y, m, sd in zip(ys, means, sds):
                    ax.text(m + sd + max(means) * 0.03, y, f"{m:.0f}", va="center", fontsize=8, color="#191919")
            ax.set_yticks(range(len(types)), types)
            ax.invert_yaxis()
            ax.set_xlabel("test-set boxes, mean of seeds (whisker = SD)")
            ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
            ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
        axes[0].set_title("False positives by type", loc="left", fontsize=10)
        axes[1].set_title("Missed boxes by type", loc="left", fontsize=10)
        if len(names) > 1:
            axes[0].legend(frameon=False, loc="center right")
        fig.tight_layout()
        fig.savefig(output / "aggregate" / "error_types.png", dpi=150)
        plt.close(fig)

        panels = (("object_size.csv", "size", SIZES, "Object size (GT box area)"),
                  ("scene_density.csv", "density", DENSITIES, "Scene density (GT boxes per image)"),
                  ("frame_condition.csv", "condition", CONDITIONS, "Frame condition"))
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
        for ax, (filename, key, buckets, title) in zip(axes, panels):
            rows = load(filename)
            for g, group in enumerate(names):
                found = {r[key]: r for r in rows if r["model"] == group}
                xs = [i + (g - (len(names) - 1) / 2) * width for i in range(len(buckets))]
                means = [float(found[b]["recall_mean"]) for b in buckets]
                sds = [float(found[b]["recall_sd"]) for b in buckets]
                ax.errorbar(xs, means, yerr=sds, fmt="o", markersize=6, color=colours[group],
                            ecolor="#191919", elinewidth=1, capsize=2, label=group)
            first = {r[key]: r for r in rows if r["model"] == names[0]}
            gt_counts = [first[b]["gt_mean"] for b in buckets]
            ax.set_xticks(range(len(buckets)),
                          [f"{b}\nn={float(n):.0f}" for b, n in zip(buckets, gt_counts)])
            ax.set_xlim(-0.6, len(buckets) - 0.4)
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Recall at conf 0.25, IoU 0.5")
        axes[0].set_ylim(0, 1)
        if len(names) > 1:
            axes[0].legend(frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(output / "aggregate" / "recall_by_condition.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pred", action="append", required=True, metavar="NAME=JSON",
                        help="COCO prediction JSON; repeat once per run")
    parser.add_argument("--output", type=Path, default=Path("results/error_analysis"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--frame-quality", type=Path, default=Path("results/data_analysis/frame_quality.csv"))
    parser.add_argument("--gallery-per-row", type=int, default=6)
    args = parser.parse_args()
    specs = []
    for spec in args.pred:
        if "=" not in spec:
            parser.error(f"Invalid --pred value {spec!r}; use NAME=path.json")
        name, raw_path = spec.split("=", 1)
        specs.append((name, Path(raw_path)))

    _, _, names, images = resolve_dataset(args.data)
    conditions = read_frame_conditions(args.frame_quality)
    ground_truth = read_ground_truth(images, names, conditions)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"data": args.data.as_posix(), "confidence": args.confidence, "iou": args.iou,
              "background_iou": BACKGROUND_IOU, "frame_quality": args.frame_quality.as_posix(),
              "gallery_per_row": args.gallery_per_row,
              "runs": {name: path.as_posix() for name, path in specs}}
    (args.output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    import matplotlib
    import PIL
    (args.output / "env.json").write_text(json.dumps({
        "python": platform.python_version(), "platform": platform.platform(),
        "pillow": PIL.__version__, "matplotlib": matplotlib.__version__, "pyyaml": yaml.__version__,
        "command": " ".join(sys.argv)}, indent=2) + "\n", encoding="utf-8")

    summaries = [analyze(name, path, ground_truth, names, args.output, args.confidence, args.iou,
                         args.gallery_per_row) for name, path in specs]
    groups = aggregate(args.output, [name for name, _ in specs])
    plot(args.output, groups)
    result = {"test_images": len(ground_truth), "gt_boxes": sum(len(i["objects"]) for i in ground_truth.values()),
              "frame_conditions": dict(Counter(i["condition"] for i in ground_truth.values())),
              "groups": groups, "runs": summaries}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if any(s.get("matches_metrics_json") is False for s in summaries):
        sys.exit(1)


if __name__ == "__main__":
    main()
