"""Summarize the frozen UVH-26 subset and write docs/DATASET.md from the measured numbers.

Run after make_camera_splits.py, audit_test_leakage.py apply and coco_to_yolo.py:
    python src/data/analyze_uvh26.py

Outputs (results/data_analysis/): class_distribution.csv, split_summary.csv,
box_sizes.csv, frame_quality.csv, reconciliation.json, config.yaml, env.json.
Figures (docs/images/data/): uvh26_class_share.png, uvh26_sample_boxes.jpg.
"""

import argparse
import csv
import json
import platform
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SPLITS = ("train", "val", "test")
LABEL_SETS = ("MV", "ST")
SIZES = ("small", "medium", "large")
# Hugging Face revision the subset was downloaded from (docs/SPLITS.md).
DATASET_REVISION = "59f82c57821e8a54dc40bc1f42e83909dbad0b70"
# Frame-quality thresholds, measured on a 320x180 thumbnail. Every frame they flagged
# in the frozen subset was checked by eye on 9 Dec 2026. In that subset the flat share is
# at least 0.57 for every broken frame and at most 0.40 for every other frame.
GREY_MAX_CHANNEL_DIFF = 3.0   # mean |R-G| + |G-B| below this: greyscale (night-mode) frame
BROKEN_MIN_FLAT_SHARE = 0.5   # share of pixels within 4 grey levels of the median: broken frame
SAMPLE_SEED = 0
FIGURE_DIR = Path("docs/images/data")
UVH26_REFERENCE = ("A. Sharma et al., “The Urban Vision Hackathon Dataset and Models: Towards Image "
                   "Annotations and Accurate Vision Models for Indian Traffic,” arXiv:2511.02563, 2025. "
                   "[Online]. Available: https://arxiv.org/abs/2511.02563")
# Series colours (blue, orange, aqua), checked for colour-blind separation.
SPLIT_COLOURS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"


def read_list(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def read_splits(root: Path) -> dict:
    split_dir = root.parent / "splits"
    result = {}
    for split in SPLITS:
        path = split_dir / f"{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Freeze camera-group splits first: {path}")
        result[split] = read_list(path)
    return result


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


def size_bin(area: float) -> str:
    return "small" if area < 32**2 else "medium" if area < 96**2 else "large"


def load_label_set(root: Path, label_set: str):
    """Return categories, {rel: (image, boxes)} and the dropped-box counts for one label set."""
    categories, index, dropped = None, {}, Counter()
    for source in ("train_pool", "val"):
        with (root / "annotations" / f"{label_set}_{source}.json").open(encoding="utf-8") as stream:
            coco = json.load(stream)
        if categories is None:
            categories = sorted(coco["categories"], key=lambda row: row["id"])
        boxes = defaultdict(list)
        for ann in coco["annotations"]:
            # Same filter as coco_to_yolo.py, so these counts match the training labels.
            if ann.get("iscrowd", 0):
                dropped["iscrowd"] += 1
                continue
            if ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
                dropped["nonpositive_size"] += 1
                continue
            boxes[ann["image_id"]].append(ann)
        for image in coco["images"]:
            index[f"{source}/{Path(image['file_name']).name}"] = (image, boxes[image["id"]])
    return categories, index, dict(dropped)


def frame_kind(path: Path) -> str:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB").resize((320, 180)), dtype=np.int16)
    grey = pixels.mean(axis=2)
    if (np.abs(grey - np.median(grey)) < 4).mean() > BROKEN_MIN_FLAT_SHARE:
        return "broken"
    channel_diff = (np.abs(pixels[..., 0] - pixels[..., 1]).mean()
                    + np.abs(pixels[..., 1] - pixels[..., 2]).mean())
    return "greyscale" if channel_diff < GREY_MAX_CHANNEL_DIFF else "colour"


def class_share_chart(counts: dict, names: list[str], path: Path) -> None:
    """Grouped horizontal bars: share of MV boxes per class, for each split."""
    order = sorted(names, key=lambda name: counts["train"][name])
    totals = {split: sum(counts[split].values()) for split in SPLITS}
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=200)
    height = 0.26
    for offset, split in zip((height, 0.0, -height), SPLITS):
        shares = [100 * counts[split][name] / totals[split] for name in order]
        ax.barh(np.arange(len(order)) + offset, shares, height=height * 0.9,
                color=SPLIT_COLOURS[split], label=f"{split} ({totals[split]:,} boxes)")
    for y, name in enumerate(order):
        share = 100 * counts["train"][name] / totals["train"]
        ax.text(max(100 * counts[s][name] / totals[s] for s in SPLITS) + 0.6, y,
                f"{share:.1f}%" if share >= 0.1 else f"{share:.2f}%",
                va="center", fontsize=7, color=INK_SECONDARY)
    ax.set_yticks(np.arange(len(order)), order, fontsize=8, color=INK)
    ax.set_xlabel("Share of MV boxes in the split (%); label = train share", fontsize=8, color=INK_SECONDARY)
    ax.tick_params(axis="x", labelsize=8, colors=INK_SECONDARY)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sample_figure(root: Path, splits: dict, index: dict, names: dict, kinds: dict, path: Path) -> list[str]:
    """Two train, one val and one test colour frame with MV boxes, chosen with a fixed seed."""
    rng = random.Random(SAMPLE_SEED)
    chosen = []
    for split, count in (("train", 2), ("val", 1), ("test", 1)):
        candidates = [rel for rel in splits[split] if kinds[rel] == "colour" and index[rel][1]]
        chosen += [(split, rel) for rel in rng.sample(candidates, count)]
    tile_w, tile_h, header = 640, 360, 22
    montage = Image.new("RGB", (tile_w * 2, (tile_h + header) * 2), "white")
    canvas = ImageDraw.Draw(montage)
    for slot, (split, rel) in enumerate(chosen):
        meta, anns = index[rel]
        with Image.open(root / "images" / rel) as opened:
            image = opened.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(image)
        sx, sy = tile_w / meta["width"], tile_h / meta["height"]
        for ann in anns:
            x, y, width, height = ann["bbox"]
            rect = (x * sx, y * sy, (x + width) * sx, (y + height) * sy)
            draw.rectangle(rect, outline="lime", width=2)
            draw.text((rect[0], max(0, rect[1] - 11)), names[ann["category_id"]],
                      fill="lime", stroke_width=2, stroke_fill="black")
        x0, y0 = (slot % 2) * tile_w, (slot // 2) * (tile_h + header)
        montage.paste(image, (x0, y0 + header))
        canvas.text((x0 + 6, y0 + 5), f"{split}: {rel} ({len(anns)} MV boxes)", fill="black")
    montage.save(path, quality=90)
    return [rel for _, rel in chosen]


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def pct(part: int, whole: int) -> str:
    if not whole:
        return "n/a"
    share = 100 * part / whole
    return f"{share:.1f}%" if share >= 0.1 or share == 0 else f"{share:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/uvh26"))
    parser.add_argument("--output", type=Path, default=Path("results/data_analysis"))
    args = parser.parse_args()
    root, output = args.root, args.output
    splits = read_splits(root)
    split_dir = root.parent / "splits"
    manifest = json.loads((root / "subset_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((split_dir / "camera_group_report.json").read_text(encoding="utf-8"))
    audit_path = Path("results/leak_audit/hits.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None
    reconciliation = reconcile(root, splits, manifest)
    output.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(
        f"root: {root.as_posix()}\nseed: {manifest['args']['seed']}\nlabels: [MV, ST]\n"
        f"dataset_revision: {DATASET_REVISION}\ngrey_max_channel_diff: {GREY_MAX_CHANNEL_DIFF}\n"
        f"broken_min_flat_share: {BROKEN_MIN_FLAT_SHARE}\nsample_seed: {SAMPLE_SEED}\n", encoding="utf-8")
    (output / "env.json").write_text(json.dumps({
        "python": platform.python_version(), "numpy": np.__version__,
        "pillow": Image.__version__, "matplotlib": matplotlib.__version__}, indent=2) + "\n", encoding="utf-8")

    # Box statistics per label set and split.
    stats, indexes, class_names = {}, {}, None
    class_rows, summary_rows, size_rows = [], [], []
    for label_set in LABEL_SETS:
        categories, index, dropped = load_label_set(root, label_set)
        names = {row["id"]: row["name"] for row in categories}
        if class_names is None:
            class_names = names
        elif names != class_names:
            raise ValueError("MV and ST use different class definitions")
        indexes[label_set] = index
        reconciliation[f"{label_set}_annotations_dropped"] = dropped
        stats[label_set] = {}
        for split, members in splits.items():
            classes, class_images, sizes, per_image = Counter(), defaultdict(set), Counter(), []
            for rel in members:
                if rel not in index:
                    raise ValueError(f"{rel} ({split}) has no entry in the {label_set} annotation files")
                anns = index[rel][1]
                per_image.append(len(anns))
                for ann in anns:
                    name = names[ann["category_id"]]
                    classes[name] += 1
                    class_images[name].add(rel)
                    # Box area, as in src/evaluate.py, not the stored COCO mask area.
                    sizes[size_bin(ann["bbox"][2] * ann["bbox"][3])] += 1
            stats[label_set][split] = {"classes": classes, "sizes": sizes, "per_image": per_image}
            for class_id, name in names.items():
                class_rows.append({"label_set": label_set, "split": split, "class_id": class_id,
                                   "class_name": name, "instances": classes[name],
                                   "images_with_class": len(class_images[name])})
            summary_rows.append({
                "label_set": label_set, "split": split, "images": len(per_image),
                "images_with_boxes": sum(value > 0 for value in per_image), "boxes": sum(per_image),
                "mean_boxes_per_image": round(statistics.mean(per_image), 2),
                "median_boxes_per_image": round(float(statistics.median(per_image)), 1),
                "p90_boxes_per_image": round(float(np.percentile(per_image, 90)), 1),
                "max_boxes_per_image": max(per_image)})
            size_rows += [{"label_set": label_set, "split": split, "size": size, "instances": sizes[size]}
                          for size in SIZES]

    # Frame quality: greyscale (night-mode) and broken frames.
    kinds = {rel: frame_kind(root / "images" / rel) for members in splits.values() for rel in members}
    quality_rows = [{"image": rel, "split": split, "kind": kinds[rel],
                     "mv_boxes": len(indexes["MV"][rel][1]), "st_boxes": len(indexes["ST"][rel][1])}
                    for split in SPLITS for rel in splits[split] if kinds[rel] != "colour"]

    (output / "reconciliation.json").write_text(json.dumps(reconciliation, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "class_distribution.csv", class_rows,
              ["label_set", "split", "class_id", "class_name", "instances", "images_with_class"])
    write_csv(output / "split_summary.csv", summary_rows, list(summary_rows[0]))
    write_csv(output / "box_sizes.csv", size_rows, ["label_set", "split", "size", "instances"])
    write_csv(output / "frame_quality.csv", quality_rows, ["image", "split", "kind", "mv_boxes", "st_boxes"])

    mv = stats["MV"]
    ordered_names = [class_names[class_id] for class_id in sorted(class_names)]
    class_share_chart({split: mv[split]["classes"] for split in SPLITS}, ordered_names,
                      FIGURE_DIR / "uvh26_class_share.png")
    samples = sample_figure(root, splits, indexes["MV"], class_names, kinds, FIGURE_DIR / "uvh26_sample_boxes.jpg")

    write_dataset_md(manifest, report, audit, reconciliation, stats, summary_rows, quality_rows,
                     ordered_names, samples)
    print(f"Wrote analysis to {output}, figures to {FIGURE_DIR} and docs/DATASET.md")


def write_dataset_md(manifest, report, audit, recon, stats, summary_rows, quality_rows, names, samples) -> None:
    mv, st = stats["MV"], stats["ST"]
    train_total = sum(mv["train"]["classes"].values())
    biggest = max(names, key=lambda name: mv["train"]["classes"][name])
    rare = [name for name in names if mv["train"]["classes"][name] < 100]
    rare_text = ", ".join(rare[:-1]) + f" and {rare[-1]}" if len(rare) > 1 else "".join(rare)
    label_gaps = sorted(((st["train"]["classes"][name] / mv["train"]["classes"][name] - 1, name)
                         for name in names if mv["train"]["classes"][name] >= 100), reverse=True)
    big_gaps = [f"{name} {gap:+.0%}" for gap, name in label_gaps if abs(gap) >= 0.2]
    st_more = sum(st["train"]["classes"].values()) / train_total - 1
    totals = {split: sum(mv[split]["classes"].values()) for split in SPLITS}
    share_gap, gap_class, gap_split = max(
        (abs(100 * mv[split]["classes"][name] / totals[split] - 100 * mv["train"]["classes"][name] / train_total),
         name, split) for name in names for split in ("val", "test"))
    quality = Counter((row["split"], row["kind"]) for row in quality_rows)
    broken_boxes = sum(row["mv_boxes"] for row in quality_rows if row["kind"] == "broken")
    broken_test = [row for row in quality_rows if row["kind"] == "broken" and row["split"] == "test"]
    broken_test_names = "".join(f", `{row['image']}`" for row in broken_test)
    broken_by_split = ", ".join(f"{quality[(split, 'broken')]} {split}" for split in SPLITS)
    n_broken = sum(quality[(split, "broken")] for split in SPLITS)
    n_grey = sum(quality[(split, "greyscale")] for split in SPLITS)
    args = manifest["args"]
    link = "../results/data_analysis/"

    text = [
        "# UVH-26 dataset and preparation", "",
        "Generated by `python src/data/analyze_uvh26.py` from the frozen split. Do not edit by hand: change the "
        f"script and run it again. Every number below is in [results/data_analysis/]({link}).", "",
        "## Source, license and citation", "",
        "- **Dataset:** UVH-26 (Urban Vision Hackathon), released by the Indian Institute of Science on "
        f"[Hugging Face](https://huggingface.co/datasets/iisc-aim/UVH-26), revision `{DATASET_REVISION}`.",
        "- **License:** CC BY 4.0. Cite [1] when the dataset or its numbers are used.",
        "- **What the full dataset contains (from its dataset card, checked 6 Dec 2026):** 26,646 frames at "
        "1920x1080 from about 2,800 Bengaluru Safe City CCTV cameras, captured 06:00–18:00 IST in "
        "February 2025, with 14 vehicle classes. It has an official train and val split and no test split.",
        "- **Two label sets for the same images:** MV (majority vote of the annotators' boxes) and ST "
        "(STAPLE consensus). Both are used: MV for training and for E1, E2 and E4, and ST for E3.", "",
        "## Subset used in this project", "",
        f"`python src/data/download_uvh26_subset.py --n-train {manifest['splits']['train_pool']['n_images']} "
        f"--n-val {manifest['splits']['val']['n_images']}`",
        "",
        *table(["Setting", "Value"], [
            ["Sampling seed", args["seed"]],
            ["Images from the official train split (train pool)", manifest["splits"]["train_pool"]["n_images"]],
            ["Images from the official val split", manifest["splits"]["val"]["n_images"]],
            ["Image size after resizing", f"longest side {args['max_side']} px (1280x720), "
                                          f"boxes scaled by {manifest['splits']['val']['scale']:.4f}"],
            ["Image format", f"JPEG, quality {args['quality']}"],
            ["Chosen file names", "`data/uvh26/subset_manifest.json`"],
        ]), "",
        "## Classes", "",
        "Box counts per class. Crowd boxes and boxes with no width or height are dropped, as in the YOLO labels "
        f"(dropped: MV {recon['MV_annotations_dropped'] or 'none'}, ST {recon['ST_annotations_dropped'] or 'none'}). "
        f"Source: [class_distribution.csv]({link}class_distribution.csv).", "",
        *table(["ID", "Class", "MV train", "MV val", "MV test", "ST train", "ST val", "ST test", "MV train share"],
               [[i + 1, name, *(mv[s]["classes"][name] for s in SPLITS), *(st[s]["classes"][name] for s in SPLITS),
                 pct(mv["train"]["classes"][name], train_total)] for i, name in enumerate(names)]),
        "",
        "![Share of MV boxes per class in each split](images/data/uvh26_class_share.png)", "",
        f"The classes are very unbalanced. {biggest} alone is {pct(mv['train']['classes'][biggest], train_total)} "
        f"of the MV train boxes, while {rare_text} have fewer than 100 train boxes each. Per-class AP for "
        "these rare classes rests on few test boxes, so the report states the test box count next to every "
        "per-class result. The class shares of val and test stay within "
        f"{share_gap:.1f} percentage points of train (largest gap: {gap_class} in {gap_split}). "
        f"ST has {st_more:.1%} more train boxes than MV. The table shows where the two label sets differ.", "",
        "## Split and leakage control", "",
        "UVH-26 gives no camera IDs, and a fixed camera produces many frames of the same view. If one view is in "
        "both train and test, test scores are too high. The split therefore groups images by camera view and keeps "
        "each group in one partition. Method and every verified pair: [SPLITS.md](SPLITS.md).", "",
        *table(["Partition", "Images", "List"], [
            ["train (from the official train pool)", recon["train"], "`data/splits/train.txt`"],
            ["val (= official val)", recon["val"], "`data/splits/val.txt`"],
            ["test (from the official train pool)", recon["test"], "`data/splits/test.txt`"],
            ["removed: same view as an official val image", recon["removed_train_val_overlap"],
             "`data/splits/removed_train_val_overlap.txt`"],
            ["removed: test image with the same camera as a train or val image (all-pairs audit)",
             recon["removed_test_cross_view"], "`data/splits/removed_test_cross_view.txt`"],
            ["total = subset manifest", recon["manifest_images"], ""],
        ]), "",
        f"- **View groups:** two images are the same view when ORB keypoint matching gives a RANSAC homography "
        f"with at least {report['min_ransac_inliers']} inliers. Candidates were the "
        f"{report['top_k_correlation_neighbours']} nearest thumbnail neighbours plus dHash matches "
        f"({report['candidate_pairs']:,} pairs, {report['verified_same_view_pairs']:,} verified). Split seed "
        f"{report['seed']}. Verified pairs that cross partitions: {report['verified_pairs_across_splits']}.",
        f"- **Official train and val share cameras:** {recon['removed_train_val_overlap']} of the "
        f"{manifest['splits']['train_pool']['n_images']:,} train-pool images show a view that is also in official "
        "val. They were removed so that val stays the official val.",
    ]
    if audit:
        text.append(
            f"- **All-pairs audit of the test set:** every one of the {audit['test_images']} test images was compared "
            f"with all {audit['compared_with']:,} train and val images ({audit['pairs']:,} pairs). "
            f"{audit['flagged_test_images']} were flagged. A check by eye kept the true matches, and "
            f"{recon['removed_test_cross_view']} test images were removed. Verdicts: "
            "`data/splits/test_leak_review.csv`.")
    text += [
        f"- **Consistency check:** the three split lists and the two removal lists hold every image of the subset "
        f"manifest exactly once, and every listed image exists on disk and in both label files "
        f"([reconciliation.json]({link}reconciliation.json)). The script stops with an error otherwise.", "",
        "## Boxes per image and box sizes", "",
        f"Source: [split_summary.csv]({link}split_summary.csv).", "",
        *table(["Labels", "Split", "Images", "Boxes", "Mean per image", "Median", "90th percentile", "Max"],
               [[r["label_set"], r["split"], r["images"], f"{r['boxes']:,}", r["mean_boxes_per_image"],
                 r["median_boxes_per_image"], r["p90_boxes_per_image"], r["max_boxes_per_image"]]
                for r in summary_rows]),
        "",
        "Box size uses width x height in pixels on the 1280x720 images, with the COCO limits (small < 32², "
        "medium 32²–96², large ≥ 96²). `src/evaluate.py` uses the same rule for "
        f"AP by size. Source: [box_sizes.csv]({link}box_sizes.csv).", "",
        *table(["Labels", "Split", "Small", "Medium", "Large"],
               [[ls, s, *(f"{stats[ls][s]['sizes'][z]:,} ({pct(stats[ls][s]['sizes'][z], sum(stats[ls][s]['sizes'].values()))})"
                          for z in SIZES)] for ls in LABEL_SETS for s in SPLITS]),
        "",
        "Small objects are rare, so AP for small objects rests on few boxes, above all in test.", "",
        "## Sample images", "",
        "![Sample images with MV boxes](images/data/uvh26_sample_boxes.jpg)", "",
        f"Two train, one val and one test image, drawn with seed {SAMPLE_SEED} from the colour frames that have "
        f"boxes: {', '.join(f'`{rel}`' for rel in samples)}.", "",
        "## Frame quality", "",
        f"The script flags two kinds of frame ([frame_quality.csv]({link}frame_quality.csv)). Every flagged frame "
        "in the frozen subset was checked by eye on 9 Dec 2026.", "",
        *table(["Kind", *SPLITS], [
            ["Broken: mostly flat grey, only some moving objects drawn", *(quality[(s, "broken")] for s in SPLITS)],
            ["Greyscale low-light (camera night mode)", *(quality[(s, "greyscale")] for s in SPLITS)],
            ["All images", *(recon[s] for s in SPLITS)],
        ]), "",
        f"- The {n_broken} broken frames carry {broken_boxes} MV boxes on objects that are mostly not visible. "
        "The original PNG of `val/110275.jpg` on Hugging Face is broken in the same way, so the fault is in the "
        "dataset, not in our resizing. They stay in the frozen split, so they add a little label noise to "
        f"training and validation, and the test set holds {len(broken_test)} of them "
        f"({sum(row['mv_boxes'] for row in broken_test)} MV boxes"
        f"{broken_test_names}). "
        "A model can hardly detect objects it cannot see, so these boxes lower test recall a little.",
        "- The check finds only frames that are broken as a whole. A frame with a partly broken image (for "
        "example `train_pool/325770.jpg`, already removed from test by the audit) is not flagged.",
        f"- The {n_grey} greyscale frames are low-light scenes in which the camera switched to its "
        "greyscale night mode. By the dataset card they fall inside the 06:00\u201318:00 capture window, so "
        "they are most likely early-morning or evening frames.", "",
        "## Limitations", "",
        "- **One city, one month, daytime hours.** All frames come from Bengaluru in February 2025, captured "
        f"06:00\u201318:00. Results say nothing about other cities, seasons or night traffic. The {n_grey} "
        "greyscale low-light frames are the only dark scenes.",
        "- **Crowd-sourced labels.** The boxes come from many annotators combined by majority vote (MV) or "
        f"STAPLE (ST). ST has {st_more:.1%} more train boxes than MV, and the gap is largest for "
        f"{', '.join(big_gaps)} (ST against MV, classes with at least 100 MV train boxes), so the labels of "
        "these classes are the least certain.",
        f"- **Class imbalance.** {biggest} dominates and {len(rare)} classes have fewer than 100 train boxes.",
        "- **Approximate leakage control.** View groups are found from image content, not camera IDs. A view "
        "that ORB cannot match can still appear in two partitions. Train and val were not compared pair by pair. "
        "See the limitations in [SPLITS.md](SPLITS.md).",
        f"- **Subset size.** We use {recon['manifest_images']:,} of 26,646 frames, resized to 1280x720, and drop "
        f"{recon['removed_train_val_overlap'] + recon['removed_test_cross_view']} of them for leakage control. "
        "Our val and test numbers are not comparable with numbers on the official UVH-26 val split.",
        f"- **Broken frames.** {n_broken} frames are broken in the source data "
        f"({broken_by_split}).", "",
        "## References", "",
        f"[1] {UVH26_REFERENCE}",
    ]
    Path("docs/DATASET.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
