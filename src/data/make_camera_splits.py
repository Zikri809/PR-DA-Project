"""Make deterministic camera-view groups and leakage-aware UVH-26 splits.

The dataset has no camera IDs. This uses a perceptual difference hash (dHash)
as a conservative visual-similarity proxy, then assigns entire groups. Any
group containing an official-val image remains in validation; the remaining
train-pool groups are split into train and test. Review the emitted group
contact sheets / report before freezing: visual hashes cannot prove camera
identity when views change substantially.

Example:
    python src/data/make_camera_splits.py --root data/uvh26 --seed 42
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageOps


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def build_groups(items: list[tuple[str, str, int]], threshold: int) -> list[list[tuple[str, str, int]]]:
    """Greedy representative clustering; avoids single-link chaining."""
    groups: list[list[tuple[str, str, int]]] = []
    representatives: list[int] = []
    for item in sorted(items, key=lambda row: (row[0], row[1])):
        best = min(range(len(representatives)), key=lambda i: distance(item[2], representatives[i]), default=None)
        if best is not None and distance(item[2], representatives[best]) <= threshold:
            groups[best].append(item)
        else:
            groups.append([item])
            representatives.append(item[2])
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/uvh26"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--hash-threshold", type=int, default=8,
                        help="maximum 64-bit dHash distance to join an existing view group")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")
    if not 0 <= args.hash_threshold <= 64:
        parser.error("--hash-threshold must be between 0 and 64")

    manifest_path = args.root / "subset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Download the subset first: {manifest_path}")
    items = []
    for source_split in ("train_pool", "val"):
        image_dir = args.root / "images" / source_split
        for image_path in sorted(image_dir.glob("*.jpg")):
            items.append((source_split, image_path.name, dhash(image_path)))
    if not items:
        raise FileNotFoundError(f"No subset JPEG images found under {args.root / 'images'}")

    groups = build_groups(items, args.hash_threshold)
    val_groups = [group for group in groups if any(item[0] == "val" for item in group)]
    eligible = [group for group in groups if not any(item[0] == "val" for item in group)]
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    target_test = round(sum(len(group) for group in eligible) * args.test_fraction)
    test_groups, train_groups, test_count = [], [], 0
    for group in eligible:
        if abs((test_count + len(group)) - target_test) <= abs(test_count - target_test):
            test_groups.append(group)
            test_count += len(group)
        else:
            train_groups.append(group)
    if not test_groups and len(eligible) > 1:
        test_groups.append(train_groups.pop())

    assignments = {}
    removed_train_pool = []
    for group in val_groups:
        for source_split, filename, _ in group:
            if source_split == "val":
                assignments[(source_split, filename)] = "val"
            else:
                removed_train_pool.append(f"{source_split}/{filename}")
    for split, selected_groups in (("test", test_groups), ("train", train_groups)):
        for group in selected_groups:
            for source_split, filename, _ in group:
                assignments[(source_split, filename)] = split

    # Audit pairwise distances too: representative clusters can still contain
    # a cross-cluster near-duplicate pair. Keep validation fixed and drop the
    # train/test member of every such pair (or test when train and test collide).
    cross_split_pairs = set()
    val_items = [item for item in items if item[0] == "val"]
    train_pool_items = [item for item in items if item[0] == "train_pool"]
    for val_item in val_items:
        for train_item in train_pool_items:
            if distance(val_item[2], train_item[2]) <= args.hash_threshold:
                cross_split_pairs.add(tuple(sorted(((val_item[0], val_item[1]),
                                                    (train_item[0], train_item[1])))))
    for index, left in enumerate(items):
        left_key = (left[0], left[1])
        if left_key not in assignments:
            continue
        for right_index in range(index + 1, len(items)):
            right = items[right_index]
            right_key = (right[0], right[1])
            if right_key not in assignments or assignments[left_key] == assignments[right_key]:
                continue
            if distance(left[2], right[2]) <= args.hash_threshold:
                cross_split_pairs.add(tuple(sorted((left_key, right_key))))

    removed_cross_split = set()
    for left_key, right_key in sorted(cross_split_pairs):
        if left_key not in assignments or right_key not in assignments:
            continue
        if assignments[left_key] == assignments[right_key]:
            continue
        left_split, right_split = assignments[left_key], assignments[right_key]
        if left_split == "val":
            drop = right_key
        elif right_split == "val":
            drop = left_key
        else:
            drop = right_key if right_split == "test" else left_key
        removed_cross_split.add(drop)
        assignments.pop(drop, None)

    removed_train_pool.extend(
        f"{source}/{filename}" for source, filename in removed_cross_split if source == "train_pool"
    )
    removed_train_pool = sorted(set(removed_train_pool))

    # Split indexes are small tracked artifacts; image data remain ignored.
    output_dir = args.root.parent / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    split_rows = {name: [] for name in ("train", "val", "test")}
    for (source_split, filename), destination in assignments.items():
        split_rows[destination].append(f"{source_split}/{filename}")
    for split, rows in split_rows.items():
        (output_dir / f"{split}.txt").write_text("\n".join(sorted(rows)) + "\n", encoding="utf-8")
    (output_dir / "removed_train_val_overlap.txt").write_text(
        "\n".join(sorted(removed_train_pool)) + ("\n" if removed_train_pool else ""), encoding="utf-8"
    )

    group_records = []
    for group_id, group in enumerate(groups):
        member_status = [
            {"path": f"{source}/{filename}",
             "split": assignments.get((source, filename), "removed_train_val_overlap")}
            for source, filename, _ in group
        ]
        assigned_splits = {row["split"] for row in member_status if row["split"] in ("train", "val", "test")}
        destination = ("val" if any(source == "val" for source, _, _ in group)
                       else next(iter(assigned_splits)) if len(assigned_splits) == 1
                       else "mixed" if assigned_splits else "removed_train_val_overlap")
        group_records.append({
            "group_id": group_id,
            "split": destination,
            "size": len(group),
            "members": member_status,
            "dhashes": {f"{source}/{filename}": f"{value:016x}" for source, filename, value in group},
        })
    report = {
        "method": "greedy representative clustering on 64-bit dHash",
        "seed": args.seed,
        "test_fraction_of_non_val_groups_by_images": args.test_fraction,
        "hash_threshold_bits": args.hash_threshold,
        "counts": {split: len(rows) for split, rows in split_rows.items()},
        "removed_train_pool_near_duplicates_of_official_val": len(removed_train_pool),
        "cross_split_near_duplicate_pairs_found": len(cross_split_pairs),
        "cross_split_near_duplicate_images_removed": len(set(removed_train_pool) |
                                                            {f"{source}/{filename}" for source, filename in removed_cross_split}),
        "group_counts": {split: sum(1 for group in group_records if group["split"] == split)
                         for split in ("train", "val", "test")},
        "groups_with_all_members_removed": sum(
            group["split"] == "removed_train_val_overlap" for group in group_records
        ),
        "note": "Official-val-containing groups are kept in val. Similar camera views with large scene changes can evade dHash clustering; inspect groups and do not describe this as guaranteed camera-ID separation.",
        "groups": group_records,
    }
    (output_dir / "camera_group_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": report["counts"], "group_counts": report["group_counts"],
                      "report": str(output_dir / "camera_group_report.json")}, indent=2))


if __name__ == "__main__":
    main()
