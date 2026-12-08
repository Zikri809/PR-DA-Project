"""Make deterministic camera-view groups and leakage-aware UVH-26 splits.

UVH-26 has no camera IDs, and its images come from fixed CCTV cameras, so the
same view appears many times with different traffic. A perceptual hash alone
(dHash, the first version of this script) missed most of these repeats: a
visual check found same-camera train/test pairs that dHash had put in
different groups. This version links two images only when their static
background matches geometrically:

1. Candidates: for every image, its top-K neighbours by normalised correlation
   of a 64x36 grayscale thumbnail, plus every pair within --hash-threshold bits
   of 64-bit dHash.
2. Verification: ORB keypoints (1500 per image at 640x360), ratio-test
   matching, RANSAC homography. A pair is the same view when the homography
   has at least --min-inliers inliers.
3. Groups are connected components of verified pairs (union-find), so a whole
   camera view moves together.
4. Any group with an official-val image stays in val; its train-pool members
   are dropped (official val is never changed). The other groups are split
   into train / test by images with a seeded shuffle.

Because groups are connected components, no verified same-view pair can cross
splits; the report records that audit and a correlation-based second check.
Candidate generation is limited to top-K neighbours, so night/IR frames of a
daytime view or views that changed a lot can still be missed: describe this as
visual camera-view grouping, not guaranteed camera-ID separation.

Example:
    python src/data/make_camera_splits.py --root data/uvh26 --seed 42
"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

THUMB = (64, 36)
ORB_SIZE = (640, 360)


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, :-1] > pixels[:, 1:]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def thumbnail(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image).resize(THUMB, Image.Resampling.BILINEAR)
    vector = np.asarray(gray, dtype=np.float32).ravel()
    vector = (vector - vector.mean()) / (vector.std() + 1e-6)
    return vector / np.sqrt(vector.size)


def orb_features(path: str):
    cv2.setNumThreads(1)
    gray = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), ORB_SIZE)
    keypoints, descriptors = cv2.ORB_create(1500).detectAndCompute(gray, None)
    return np.float32([kp.pt for kp in keypoints]), descriptors


_FEATURES = None


def _init_worker(features) -> None:
    global _FEATURES
    _FEATURES = features
    cv2.setNumThreads(1)


def ransac_inliers(pair: tuple[int, int]) -> int:
    (points_a, desc_a), (points_b, desc_b) = _FEATURES[pair[0]], _FEATURES[pair[1]]
    if desc_a is None or desc_b is None or len(desc_a) < 10 or len(desc_b) < 10:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    good = [m for m, n in (x for x in matches if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    src = points_a[[m.queryIdx for m in good]]
    dst = points_b[[m.trainIdx for m in good]]
    cv2.setRNGSeed(0)  # RANSAC sampling is reproducible per pair
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    return 0 if homography is None else int(mask.sum())


def connected_components(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/uvh26"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=40,
                        help="thumbnail-correlation neighbours per image sent to ORB verification")
    parser.add_argument("--hash-threshold", type=int, default=8,
                        help="dHash pairs within this many bits are also verified")
    parser.add_argument("--min-inliers", type=int, default=10,
                        help="RANSAC inliers needed to call two images the same camera view")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")

    manifest_path = args.root / "subset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Download the subset first: {manifest_path}")
    items: list[tuple[str, str]] = []
    for source_split in ("train_pool", "val"):
        for image_path in sorted((args.root / "images" / source_split).glob("*.jpg")):
            items.append((source_split, image_path.name))
    if not items:
        raise FileNotFoundError(f"No subset JPEG images found under {args.root / 'images'}")
    paths = [args.root / "images" / s / f for s, f in items]
    n = len(items)

    # 1. Candidate pairs.
    thumbs = np.stack([thumbnail(p) for p in paths])
    corr = thumbs @ thumbs.T
    np.fill_diagonal(corr, -np.inf)
    candidates: set[tuple[int, int]] = set()
    k = min(args.top_k, n - 1)
    for i in range(n):
        for j in np.argpartition(-corr[i], k - 1)[:k]:
            candidates.add((min(i, int(j)), max(i, int(j))))
    hashes = [dhash(p) for p in paths]
    for i in range(n):
        for j in range(i + 1, n):
            if (hashes[i] ^ hashes[j]).bit_count() <= args.hash_threshold:
                candidates.add((i, j))
    candidate_list = sorted(candidates)
    print(f"{n} images, {len(candidate_list)} candidate pairs", flush=True)

    # 2. ORB + RANSAC verification.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        features = list(pool.map(orb_features, [str(p) for p in paths], chunksize=32))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(features,)) as pool:
        inliers = list(pool.map(ransac_inliers, candidate_list, chunksize=256))
    edges = [pair for pair, count in zip(candidate_list, inliers) if count >= args.min_inliers]
    print(f"{len(edges)} verified same-view pairs (>= {args.min_inliers} inliers)", flush=True)

    # 3. Groups and split assignment.
    groups = connected_components(n, edges)
    val_groups = [g for g in groups if any(items[i][0] == "val" for i in g)]
    eligible = [g for g in groups if all(items[i][0] == "train_pool" for i in g)]
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    target_test = round(sum(len(g) for g in eligible) * args.test_fraction)
    test_groups, train_groups, test_count = [], [], 0
    for group in eligible:
        if abs((test_count + len(group)) - target_test) <= abs(test_count - target_test):
            test_groups.append(group)
            test_count += len(group)
        else:
            train_groups.append(group)

    assignment: dict[int, str] = {}
    removed: list[int] = []
    for group in val_groups:
        for i in group:
            if items[i][0] == "val":
                assignment[i] = "val"
            else:
                removed.append(i)
    for split, chosen in (("train", train_groups), ("test", test_groups)):
        for group in chosen:
            for i in group:
                assignment[i] = split

    # 4. Leakage audits on the final assignment.
    crossing_verified = [(a, b) for a, b in edges
                         if a in assignment and b in assignment and assignment[a] != assignment[b]]
    assert not crossing_verified, "connected components cannot leave verified pairs across splits"
    labels = np.array([assignment.get(i, "removed") for i in range(n)])
    correlation_audit = {}
    for a, b in (("train", "test"), ("train", "val"), ("test", "val")):
        block = corr[np.ix_(labels == a, labels == b)]
        nearest = block.max(axis=1)
        correlation_audit[f"{a}->{b}"] = {
            "median_nearest_corr": round(float(np.median(nearest)), 3),
            "p99_nearest_corr": round(float(np.quantile(nearest, 0.99)), 3),
            "images_with_nearest_corr_ge_0.9": int((nearest >= 0.9).sum()),
        }

    # Outputs: small tracked index files; images stay git-ignored.
    output_dir = args.root.parent / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    split_rows = {name: sorted(f"{items[i][0]}/{items[i][1]}" for i, s in assignment.items() if s == name)
                  for name in ("train", "val", "test")}
    for split, rows in split_rows.items():
        (output_dir / f"{split}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    removed_rows = sorted(f"{items[i][0]}/{items[i][1]}" for i in removed)
    (output_dir / "removed_train_val_overlap.txt").write_text(
        "\n".join(removed_rows) + ("\n" if removed_rows else ""), encoding="utf-8")

    sizes = [len(g) for g in groups]
    group_records = []
    for group_id, group in enumerate(groups):
        member_splits = {assignment.get(i, "removed_train_val_overlap") for i in group}
        group_records.append({
            "group_id": group_id,
            "split": "val" if "val" in member_splits else member_splits.pop(),
            "size": len(group),
            "members": [f"{items[i][0]}/{items[i][1]}" for i in group],
        })
    edge_inliers = {pair: count for pair, count in zip(candidate_list, inliers)}
    report = {
        "method": "ORB + RANSAC homography verification of thumbnail-correlation and dHash candidates; "
                  "groups are connected components of verified pairs",
        "seed": args.seed,
        "test_fraction_of_non_val_images": args.test_fraction,
        "top_k_correlation_neighbours": args.top_k,
        "dhash_candidate_threshold_bits": args.hash_threshold,
        "min_ransac_inliers": args.min_inliers,
        "opencv_version": cv2.__version__,
        "n_images": n,
        "candidate_pairs": len(candidate_list),
        "verified_same_view_pairs": len(edges),
        "counts": {split: len(rows) for split, rows in split_rows.items()},
        "removed_train_pool_same_view_as_official_val": len(removed_rows),
        "group_counts": {split: sum(1 for g in group_records if g["split"] == split)
                         for split in ("train", "val", "test", "removed_train_val_overlap")},
        "groups_total": len(groups),
        "singleton_groups": sum(1 for s in sizes if s == 1),
        "largest_groups": sorted(sizes, reverse=True)[:10],
        "verified_pairs_across_splits": len(crossing_verified),
        "correlation_audit": correlation_audit,
        "note": "Groups are visual camera-view groups, not camera IDs. Views missed by the top-K "
                "candidate search (e.g. night/IR frames of a daytime view) can still leak.",
        "verified_pairs": [[f"{items[a][0]}/{items[a][1]}", f"{items[b][0]}/{items[b][1]}",
                            edge_inliers[(a, b)]] for a, b in edges],
        "groups": group_records,
    }
    (output_dir / "camera_group_report.json").write_text(json.dumps(report, indent=1) + "\n",
                                                         encoding="utf-8")
    summary = {key: report[key] for key in ("counts", "removed_train_pool_same_view_as_official_val",
                                            "group_counts", "singleton_groups", "largest_groups",
                                            "verified_pairs_across_splits", "correlation_audit")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
