"""Check every test image against every train and val image for a shared camera view.

make_camera_splits.py only verifies each image's nearest thumbnail neighbours, so
it can miss pairs. This script runs the same ORB + RANSAC test on all pairs. At
that scale many hits are false, so a person (or a reviewer with the images open)
must confirm each one before a test image is removed. Train and val stay as they are.

    python src/data/audit_test_leakage.py scan    # slow, writes hits and contact sheets
    python src/data/audit_test_leakage.py apply   # removes confirmed images from test.txt

`scan` writes results/leak_audit/hits.json and sheets of each flagged test image
(left) with its three best partners. Record verdicts in
data/splits/test_leak_review.csv (columns: test,partner,inliers,verdict) with
verdict `same` or `different`. `apply` removes every test image that has a `same` row.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from make_camera_splits import _init_worker, orb_features, ransac_inliers

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
IMAGES = ROOT / "data" / "uvh26" / "images"
OUT = ROOT / "results" / "leak_audit"
REMOVED = SPLITS / "removed_test_cross_view.txt"


def read_split(name: str) -> list[str]:
    return [line.strip() for line in (SPLITS / f"{name}.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()]


def contact_sheets(flagged: list[tuple[str, list]], per_sheet: int = 5) -> None:
    width, height = 400, 225
    for sheet_index in range(0, len(flagged), per_sheet):
        rows = flagged[sheet_index:sheet_index + per_sheet]
        sheet = Image.new("RGB", (width * 4 + 8, height * len(rows)), "red")
        for row, (test_name, partners) in enumerate(rows):
            cells = [(test_name, f"TEST {test_name}")] + [(p, f"{n} {p}") for n, p in partners]
            for column, (name, label) in enumerate(cells):
                with Image.open(IMAGES / name) as image:
                    tile = image.convert("RGB").resize((width, height))
                draw = ImageDraw.Draw(tile)
                draw.rectangle((0, height - 14, width, height), fill="black")
                draw.text((3, height - 13), label, fill="yellow")
                sheet.paste(tile, (column * width + (8 if column else 0), row * height))
        sheet.save(OUT / f"sheet_{sheet_index // per_sheet:02d}.jpg", quality=85)


def scan(min_inliers: int, workers: int | None) -> None:
    test = read_split("test")
    others = read_split("train") + read_split("val")
    items = test + others
    with ProcessPoolExecutor(max_workers=workers) as pool:
        features = list(pool.map(orb_features, [str(IMAGES / name) for name in items], chunksize=32))
    pairs = [(i, len(test) + j) for i in range(len(test)) for j in range(len(others))]
    print(f"{len(pairs)} pairs", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(features,)) as pool:
        counts = list(pool.map(ransac_inliers, pairs, chunksize=2048))
    hits: dict[str, list] = {}
    for (a, b), count in zip(pairs, counts, strict=True):
        if count >= min_inliers:
            hits.setdefault(items[a], []).append((count, items[b]))
    flagged = [(name, sorted(found, reverse=True)) for name, found in hits.items()]
    flagged.sort(key=lambda row: -row[1][0][0])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hits.json").write_text(json.dumps(
        {"min_inliers": min_inliers, "test_images": len(test), "compared_with": len(others),
         "pairs": len(pairs), "flagged_test_images": len(flagged), "hits": dict(flagged)}, indent=1) + "\n",
        encoding="utf-8")
    contact_sheets([(name, found[:3]) for name, found in flagged])
    print(f"{len(flagged)} of {len(test)} test images have a partner with >= {min_inliers} inliers")


def apply() -> None:
    with (SPLITS / "test_leak_review.csv").open(encoding="utf-8", newline="") as stream:
        confirmed = {row["test"] for row in csv.DictReader(stream) if row["verdict"] == "same"}
    done = set(REMOVED.read_text(encoding="utf-8").split()) if REMOVED.is_file() else set()
    test = read_split("test")
    unknown = confirmed - set(test) - done
    if unknown:
        raise ValueError(f"Reviewed images that are not in the test split: {sorted(unknown)}")
    kept = [name for name in test if name not in confirmed]
    (SPLITS / "test.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
    REMOVED.write_text("".join(f"{name}\n" for name in sorted(confirmed | done)), encoding="utf-8")
    print(f"test: {len(test)} -> {len(kept)} images")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("scan", "apply"))
    parser.add_argument("--min-inliers", type=int, default=10)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if args.step == "scan":
        scan(args.min_inliers, args.workers)
    else:
        apply()


if __name__ == "__main__":
    main()
