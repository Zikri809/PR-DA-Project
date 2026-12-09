"""Summarize the frozen UVH-26 subset and draw annotated sample images.

Run after make_camera_splits.py and coco_to_yolo.py. Outputs include CSV
tables under results/data_analysis and docs/DATASET.md with measured counts.
"""

import argparse
import csv
import json
import platform
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def read_splits(root: Path) -> dict:
    split_dir = root.parent / "splits"
    result = {}
    for split in ("train", "val", "test"):
        path = split_dir / f"{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Freeze camera-group splits first: {path}")
        result[split] = [line.strip().replace("\\", "/")
                         for line in path.read_text(encoding="utf-8").splitlines()
                         if line.strip() and not line.lstrip().startswith("#")]
    return result


def read_list(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def reconcile(root: Path, splits: dict, manifest: dict) -> dict:
    """Fail unless the split lists, the removal lists and the manifest describe the same images."""
    split_dir = root.parent / "splits"
    lists = dict(splits)
    lists["removed_train_val_overlap"] = read_list(split_dir / "removed_train_val_overlap.txt")
    lists["removed_test_cross_view"] = read_list(split_dir / "removed_test_cross_view.txt")
    seen, problems = {}, []
    for name, members in lists.items():
        if len(set(members)) != len(members):
            problems.append(f"{name} lists an image twice")
        for rel in members:
            if rel in seen:
                problems.append(f"{rel} is in both {seen[rel]} and {name}")
            seen[rel] = name
    expected = {f"{source}/{stem}.jpg" for source in ("train_pool", "val")
                for stem in manifest["splits"][source]["files"]}
    problems += [f"{rel} is in the manifest but in no list" for rel in sorted(expected - set(seen))]
    problems += [f"{rel} is in a list but not in the manifest" for rel in sorted(set(seen) - expected)]
    for split, members in splits.items():
        problems += [f"{rel} ({split}) is missing on disk" for rel in members
                     if not (root / "images" / rel).is_file()]
    if problems:
        raise ValueError("Split lists do not match the subset manifest:\n" + "\n".join(problems[:20]))
    return {"manifest_images": len(expected), **{name: len(members) for name, members in lists.items()}}


def write_csv(path: Path, rows: list, fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/uvh26"))
    parser.add_argument("--output", type=Path, default=Path("results/data_analysis"))
    args = parser.parse_args()
    root, output = args.root, args.output
    splits = read_splits(root)
    manifest = json.loads((root / "subset_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((root.parent / "splits" / "camera_group_report.json").read_text(encoding="utf-8"))
    reconciliation = reconcile(root, splits, manifest)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(
        f"root: {root.as_posix()}\nseed: {manifest['args']['seed']}\nlabels: [MV, ST]\n",
        encoding="utf-8")
    (output / "env.json").write_text(
        json.dumps({"python": platform.python_version()}, indent=2) + "\n", encoding="utf-8")

    class_rows, summary_rows, size_rows = [], [], []
    sample_names = None
    sample_images = None
    for label_set in ("MV", "ST"):
        sources = {}
        for source in ("train_pool", "val"):
            with (root / "annotations" / f"{label_set}_{source}.json").open(encoding="utf-8") as stream:
                sources[source] = json.load(stream)
        categories = sorted(sources["train_pool"]["categories"], key=lambda row: row["id"])
        names = {row["id"]: row["name"] for row in categories}
        if label_set == "MV":
            sample_names = names
        image_names = {}
        class_counts = {split: Counter() for split in splits}
        class_images = {split: defaultdict(set) for split in splits}
        counts_per_image = {split: [] for split in splits}
        size_counts = {split: Counter() for split in splits}
        dropped = Counter()
        for source, coco in sources.items():
            image_by_id = {row["id"]: row for row in coco["images"]}
            anns_by_image = defaultdict(list)
            for ann in coco["annotations"]:
                # Same filter as coco_to_yolo.py, so these counts match the training labels.
                if ann.get("iscrowd", 0):
                    dropped["iscrowd"] += 1
                    continue
                if ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
                    dropped["nonpositive_size"] += 1
                    continue
                anns_by_image[ann["image_id"]].append(ann)
            for image_id, image in image_by_id.items():
                rel = f"{source}/{Path(image['file_name']).name}"
                image_names[rel] = (image, anns_by_image[image_id])
        if label_set == "MV":
            sample_images = image_names
        reconciliation[f"{label_set}_annotations_dropped"] = dict(dropped)
        for split, members in splits.items():
            member_set = set(members)
            for rel in sorted(member_set):
                if rel not in image_names:
                    raise ValueError(f"{rel} ({split}) has no entry in the {label_set} annotation files")
                image, anns = image_names[rel]
                counts_per_image[split].append(len(anns))
                for ann in anns:
                    name = names.get(ann["category_id"], f"unknown:{ann['category_id']}")
                    class_counts[split][name] += 1
                    class_images[split][name].add(rel)
                    # Box area, as in src/evaluate.py, not the stored COCO mask area.
                    area = float(ann["bbox"][2] * ann["bbox"][3])
                    size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
                    size_counts[split][size] += 1
        for split in splits:
            for category in categories:
                name = category["name"]
                class_rows.append({"label_set": label_set, "split": split, "class_id": category["id"],
                                   "class_name": name, "instances": class_counts[split][name],
                                   "images_with_class": len(class_images[split][name])})
            values = counts_per_image[split]
            summary_rows.append({"label_set": label_set, "split": split, "images": len(values),
                                 "images_with_boxes": sum(value > 0 for value in values),
                                 "boxes": sum(values),
                                 "mean_boxes_per_image": round(statistics.mean(values), 4) if values else 0,
                                 "median_boxes_per_image": statistics.median(values) if values else 0})
            for size in ("small", "medium", "large"):
                size_rows.append({"label_set": label_set, "split": split, "size": size,
                                  "instances": size_counts[split][size]})

    (output / "reconciliation.json").write_text(json.dumps(reconciliation, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "class_distribution.csv", class_rows,
              ["label_set", "split", "class_id", "class_name", "instances", "images_with_class"])
    write_csv(output / "split_summary.csv", summary_rows,
              ["label_set", "split", "images", "images_with_boxes", "boxes",
               "mean_boxes_per_image", "median_boxes_per_image"])
    write_csv(output / "box_sizes.csv", size_rows, ["label_set", "split", "size", "instances"])

    sample_rows = []
    for split in ("test", "val", "train"):
        for rel in splits[split]:
            if rel in sample_images:
                source, filename = rel.split("/", 1)
                image_meta, anns = sample_images[rel]
                sample_rows.append((split, source, filename, image_meta, anns))
            if len(sample_rows) >= 4:
                break
        if len(sample_rows) >= 4:
            break
    tile_w, tile_h = 640, 360
    montage = Image.new("RGB", (tile_w * 2, tile_h * 2), "white")
    canvas = ImageDraw.Draw(montage)
    for index, (split, source, filename, meta, anns) in enumerate(sample_rows):
        with Image.open(root / "images" / source / filename) as opened:
            image = opened.convert("RGB")
            image.thumbnail((tile_w, tile_h - 24), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(image)
            sx, sy = image.width / meta["width"], image.height / meta["height"]
            for ann in anns:
                x, y, width, height = ann["bbox"]
                rect = (x * sx, y * sy, (x + width) * sx, (y + height) * sy)
                draw.rectangle(rect, outline="lime", width=2)
                draw.text((rect[0], max(0, rect[1] - 12)), sample_names.get(ann["category_id"], "?"),
                          fill="lime", stroke_width=2, stroke_fill="black")
            col, row = index % 2, index // 2
            x0, y0 = col * tile_w, row * tile_h
            montage.paste(image, (x0, y0 + 22))
            canvas.text((x0 + 8, y0 + 4), f"{split} / {filename}", fill="black")
    figure = Path("docs/images/data/uvh26_sample_boxes.png")
    figure.parent.mkdir(parents=True, exist_ok=True)
    montage.save(figure)

    text = [
        "# UVH-26 Dataset and Preparation", "",
        "## Source and labels", "",
        "UVH-26 is distributed by IISc AIM on [Hugging Face](https://huggingface.co/datasets/iisc-aim/UVH-26). The project uses its majority-vote (MV) and STAPLE-consensus (ST) COCO annotations under CC BY 4.0 [1].",
        "",
        f"The subset manifest records seed {manifest['args']['seed']}, {manifest['splits']['train_pool']['n_images']} images sampled from the official training pool, and {manifest['splits']['val']['n_images']} official validation images. Images are resized to a maximum side of {manifest['args']['max_side']} pixels and encoded as JPEG at quality {manifest['args']['quality']}. Boxes are scaled with the image and converted to normalized YOLO coordinates.",
        "", "## Split and leakage control", "",
        f"Official validation images remain validation; the held-out test images are drawn from the official training pool. The split seed is {report['seed']}. Camera IDs are absent, so images showing the same fixed camera view are linked when ORB keypoint matching gives a RANSAC homography with at least {report['min_ransac_inliers']} inliers (candidates: {report['top_k_correlation_neighbours']} nearest thumbnail-correlation neighbours plus dHash matches). Linked images form groups that move between splits together; {report['removed_train_pool_same_view_as_official_val']} train-pool images that share a view with official validation are removed. Details and every verified pair are in [data/splits/camera_group_report.json](../data/splits/camera_group_report.json) and [SPLITS.md](SPLITS.md). That report describes the split before a later all-pairs audit, which compared every test image with every train and val image and removed {reconciliation['removed_test_cross_view']} more test images from a camera also in train or val ([removed_test_cross_view.txt](../data/splits/removed_test_cross_view.txt)). The final lists have {reconciliation['train']} train, {reconciliation['val']} val and {reconciliation['test']} test images; together with both removal lists they match the {reconciliation['manifest_images']} images of the subset manifest ([reconciliation.json](../results/data_analysis/reconciliation.json)). These are visual view groups, not camera IDs, so views the candidate search misses (for example night frames of a daytime view) can still leak.",
        "", "## Measured subset summary", "",
        "Counts are in [results/data_analysis/split_summary.csv](../results/data_analysis/split_summary.csv) and [results/data_analysis/class_distribution.csv](../results/data_analysis/class_distribution.csv). Counts use the same boxes as the YOLO labels (crowd boxes and boxes with no width or height are dropped). Box sizes use box width × height, as `src/evaluate.py` does, with COCO thresholds: small < 32² pixels, medium 32²–96², and large ≥ 96² on the resized images; see [box_sizes.csv](../results/data_analysis/box_sizes.csv).",
        "", "![Sample images with MV ground-truth boxes](images/data/uvh26_sample_boxes.png)", "",
        "## Limitations", "",
        "The study uses one city and daytime surveillance footage. Labels are crowdsourced with consensus processing. Camera identifiers are absent, and visual view grouping is an approximate leakage control; the split does not prove camera-disjoint generalization.",
        "", "## References", "",
        "[1] A. Sharma et al., “The Urban Vision Hackathon Dataset and Models: Towards Image Annotations and Accurate Vision Models for Indian Traffic,” arXiv:2511.02563, 2025.",
    ]
    Path("docs/DATASET.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Wrote analysis to {output} and docs/DATASET.md")


if __name__ == "__main__":
    main()
