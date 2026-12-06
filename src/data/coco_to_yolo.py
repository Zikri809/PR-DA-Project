"""Convert the downloaded UVH-26 MV/ST COCO subsets to YOLO format.

Example:
    python src/data/coco_to_yolo.py --label-set both

The converter does not modify the source COCO files or downloaded images.
It creates independent, standard Ultralytics datasets under
``data/uvh26/yolo_MV`` and ``data/uvh26/yolo_ST``.
"""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


def draw_previews(output: Path, categories: list[dict], count: int) -> int:
    """Render a few YOLO labels back onto images for a visual conversion check."""
    preview_dir = output / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    names = {index: item["name"] for index, item in enumerate(categories)}
    image_dir = output / "images" / "train"
    label_dir = output / "labels" / "train"
    rendered = 0
    for image_path in sorted(image_dir.glob("*.jpg"))[:count]:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            draw = ImageDraw.Draw(image)
            label_path = label_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    class_id, cx, cy, width, height = line.split()
                    cx, cy, width, height = (float(value) for value in (cx, cy, width, height))
                    x1 = (cx - width / 2) * image.width
                    y1 = (cy - height / 2) * image.height
                    x2 = (cx + width / 2) * image.width
                    y2 = (cy + height / 2) * image.height
                    color = "lime"
                    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
                    draw.text((x1, max(0, y1 - 13)), names[int(class_id)], fill=color, stroke_width=2, stroke_fill="black")
            image.save(preview_dir / image_path.name, quality=90)
        rendered += 1
    return rendered


def convert(root: Path, label_set: str) -> None:
    annotation_dir = root / "annotations"
    output = root / f"yolo_{label_set}"
    categories_file = annotation_dir / f"{label_set}_train_pool.json"
    if not categories_file.is_file():
        raise FileNotFoundError(f"Missing downloaded annotation file: {categories_file}")

    with categories_file.open(encoding="utf-8") as stream:
        train_coco = json.load(stream)
    categories = sorted(train_coco["categories"], key=lambda item: item["id"])
    category_ids = {item["id"]: index for index, item in enumerate(categories)}
    names = [item["name"] for item in categories]

    # Split files contain paths relative to root/images, such as
    # ``train_pool/123.jpg`` or ``val/456.jpg``. This allows camera groups
    # to move together even when a group crosses the official split boundary.
    image_index = {}
    for source_split in ("train_pool", "val"):
        annotation_path = annotation_dir / f"{label_set}_{source_split}.json"
        with annotation_path.open(encoding="utf-8") as stream:
            coco = json.load(stream)
        if [(item["id"], item["name"]) for item in sorted(coco["categories"], key=lambda x: x["id"])] != [
            (item["id"], item["name"]) for item in categories
        ]:
            raise ValueError(f"Category definitions differ in {annotation_path}")

        image_by_id = {image["id"]: image for image in coco["images"]}
        annotations = defaultdict(list)
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            annotations[ann["image_id"]].append(ann)

        for image_id, image in image_by_id.items():
            image_index[(source_split, image["file_name"])] = (image, annotations[image_id])

    split_dir = root.parent / "splits"
    frozen = all((split_dir / f"{name}.txt").is_file() for name in ("train", "val", "test"))
    destination_by_image = {}
    if frozen:
        for destination_split in ("train", "val", "test"):
            list_path = split_dir / f"{destination_split}.txt"
            for relative in list_path.read_text(encoding="utf-8").splitlines():
                relative = relative.strip().replace("\\", "/")
                if not relative or relative.startswith("#"):
                    continue
                parts = Path(relative).parts
                if len(parts) != 2 or parts[0] not in ("train_pool", "val"):
                    raise ValueError(f"Unexpected path in {list_path}: {relative}")
                key = (parts[0], parts[1])
                if key in destination_by_image:
                    raise ValueError(f"Image appears in more than one split: {relative}")
                destination_by_image[key] = destination_split
        expected = set(image_index)
        found = set(destination_by_image)
        # Camera-view overlaps with official validation are deliberately removed from train_pool.
        allowed_missing = {key for key in expected if key[0] == "train_pool"}
        if not found.issubset(expected) or not (expected - found).issubset(allowed_missing):
            raise ValueError("Frozen split files contain unknown images or omit official validation images")
    else:
        # Issue #7 can convert immediately after the download. Re-run after issue #8
        # to apply the frozen camera-group train/val/test split.
        for source_split, filename in image_index:
            destination_by_image[(source_split, filename)] = "train" if source_split == "train_pool" else "val"

    generated_paths = set()
    for (source_split, filename), destination_split in destination_by_image.items():
        generated_paths.add((Path("images") / destination_split / filename).as_posix())
        generated_paths.add((Path("labels") / destination_split / f"{Path(filename).stem}.txt").as_posix())
    conversion_manifest = output / ".conversion_manifest.json"
    if conversion_manifest.is_file():
        previous = json.loads(conversion_manifest.read_text(encoding="utf-8"))
        for relative in previous.get("files", []):
            if relative not in generated_paths:
                stale = output / relative
                if stale.is_file():
                    stale.unlink()

    for (source_split, filename), destination_split in sorted(destination_by_image.items()):
        image, anns = image_index[(source_split, filename)]
        source = root / "images" / source_split / filename
        if not source.is_file():
            raise FileNotFoundError(f"Image listed by split is missing: {source}")
        yolo_images = output / "images" / destination_split
        yolo_labels = output / "labels" / destination_split
        yolo_images.mkdir(parents=True, exist_ok=True)
        yolo_labels.mkdir(parents=True, exist_ok=True)
        target_image = yolo_images / filename
        if not target_image.exists():
            try:
                    os.link(source, target_image)
            except OSError:
                shutil.copy2(source, target_image)

        width, height = image["width"], image["height"]
        rows = []
        for ann in anns:
            x, y, box_width, box_height = ann["bbox"]
            if box_width <= 0 or box_height <= 0:
                continue
            center_x = min(1.0, max(0.0, (x + box_width / 2) / width))
            center_y = min(1.0, max(0.0, (y + box_height / 2) / height))
            norm_width = min(1.0, max(0.0, box_width / width))
            norm_height = min(1.0, max(0.0, box_height / height))
            rows.append(f"{category_ids[ann['category_id']]} {center_x:.8f} {center_y:.8f} {norm_width:.8f} {norm_height:.8f}")
        (yolo_labels / f"{Path(filename).stem}.txt").write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )

    yaml_lines = [
        f"path: {Path(os.path.relpath(output.resolve(), Path.cwd())).as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}" for index, name in enumerate(names))
    if frozen:
        yaml_lines.insert(4, "test: images/test")
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (output / "class_names.json").write_text(json.dumps(names, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    conversion_manifest.write_text(json.dumps({"files": sorted(generated_paths)}, indent=2) + "\n", encoding="utf-8")
    preview_count = draw_previews(output, categories, 5)
    print(f"Converted {label_set}: {sum(1 for _ in (output / 'labels').rglob('*.txt'))} label files -> {output}")
    print(f"Rendered {preview_count} box-check previews -> {output / 'previews'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/uvh26"))
    parser.add_argument("--label-set", choices=("MV", "ST", "both"), default="both")
    args = parser.parse_args()
    label_sets = ("MV", "ST") if args.label_set == "both" else (args.label_set,)
    for label_set in label_sets:
        convert(args.root, label_set)


if __name__ == "__main__":
    main()
