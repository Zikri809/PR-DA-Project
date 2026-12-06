"""Download a small, reproducible subset of UVH-26 without storing the full ~90 GB.

UVH-26 (iisc-aim/UVH-26 on Hugging Face, CC BY 4.0) ships 1920x1080 PNGs of
about 3.4 MB each. This script picks a seeded random subset of image ids,
downloads a small bounded number of PNGs concurrently, re-encodes them as
resized JPEGs and deletes each PNG, limiting peak extra disk use to that number
of images. It also writes COCO JSONs
(MV and ST label sets) filtered to the subset, with boxes rescaled to the new
image size.

Example:
    python src/data/download_uvh26_subset.py --n-train 3000 --n-val 800

Output layout (git-ignored):
    data/uvh26/images/{train_pool,val}/<id>.jpg
    data/uvh26/annotations/{MV,ST}_{train_pool,val}.json
    data/uvh26/subset_manifest.json   (settings + chosen file names)

"train_pool" is drawn from the official train split. Our own test set is
carved out of it later by the camera-group split script, so official val
stays our validation set.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

REPO = "iisc-aim/UVH-26"
SPLITS = {"train_pool": "UVH-26-Train", "val": "UVH-26-Val"}
LABEL_SETS = ("MV", "ST")


def official_json(split_dir: str, label_set: str) -> str:
    kind = "Train" if split_dir.endswith("Train") else "Val"
    return f"{split_dir}/UVH-26-{label_set}-{kind}.json"


def list_image_paths(api: HfApi, split_dir: str) -> dict:
    """Map bare file name (e.g. '141253.png') -> path inside the repo."""
    paths = {}
    for entry in api.list_repo_tree(REPO, path_in_repo=f"{split_dir}/data",
                                    repo_type="dataset", recursive=True):
        if entry.path.endswith(".png"):
            paths[Path(entry.path).name] = entry.path
    return paths


def filter_coco(coco: dict, keep_file_names: set, scale: float) -> dict:
    # MV and ST share image files but may use different COCO image IDs.
    # Resolve IDs independently for each label set using globally unique names.
    keep_ids = {img["id"] for img in coco["images"]
                if Path(img["file_name"]).name in keep_file_names}
    images = []
    for img in coco["images"]:
        if img["id"] in keep_ids:
            img = dict(img)
            img["file_name"] = Path(img["file_name"]).with_suffix(".jpg").name
            img["width"] = round(img["width"] * scale)
            img["height"] = round(img["height"] * scale)
            images.append(img)
    anns = []
    for ann in coco["annotations"]:
        if ann["image_id"] in keep_ids:
            ann = dict(ann)
            ann["bbox"] = [v * scale for v in ann["bbox"]]
            ann["area"] = ann["area"] * scale * scale
            anns.append(ann)
    return {**coco, "images": images, "annotations": anns}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/uvh26"))
    ap.add_argument("--n-train", type=int, default=3000,
                    help="images drawn from the official train split")
    ap.add_argument("--n-val", type=int, default=800,
                    help="images drawn from the official val split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=1280,
                    help="resize so the longest side is at most this (0 = keep 1920)")
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality")
    ap.add_argument("--workers", type=int, default=6,
                    help="concurrent downloads (limits temporary PNG disk use)")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    api = HfApi()
    rng = random.Random(args.seed)
    tmp = Path(tempfile.mkdtemp(prefix="uvh26_"))
    previous_manifest_path = args.out / "subset_manifest.json"
    previous_manifest = {}
    if previous_manifest_path.is_file():
        previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
    manifest = {"source": REPO, "license": "CC BY 4.0", "args": {
        k: str(v) for k, v in vars(args).items()}, "splits": {}}

    try:
        for split, split_dir in SPLITS.items():
            n = args.n_train if split == "train_pool" else args.n_val
            cocos = {}
            for ls in LABEL_SETS:
                p = hf_hub_download(REPO, official_json(split_dir, ls),
                                    repo_type="dataset", local_dir=tmp)
                with open(p) as f:
                    cocos[ls] = json.load(f)
                Path(p).unlink()

            # Select from the filename intersection so MV and ST have identical
            # image subsets even when the released ST labels cover fewer files.
            st_file_names = {Path(im["file_name"]).name for im in cocos["ST"]["images"]}
            all_imgs = sorted(
                (im for im in cocos["MV"]["images"] if Path(im["file_name"]).name in st_file_names),
                key=lambda im: im["id"],
            )
            chosen = rng.sample(all_imgs, min(n, len(all_imgs)))
            keep_file_names = {Path(im["file_name"]).name for im in chosen}
            w, h = chosen[0]["width"], chosen[0]["height"]
            scale = 1.0 if not args.max_side else min(1.0, args.max_side / max(w, h))

            repo_paths = list_image_paths(api, split_dir)
            img_dir = args.out / "images" / split
            img_dir.mkdir(parents=True, exist_ok=True)

            def download_resize(index_and_image):
                i, im = index_and_image
                dst = img_dir / Path(im["file_name"]).with_suffix(".jpg").name
                if dst.exists():
                    try:
                        with Image.open(dst) as existing:
                            existing.verify()
                    except Exception:
                        dst.unlink()
                if not dst.exists():
                    src = hf_hub_download(REPO, repo_paths[im["file_name"]],
                                          repo_type="dataset", local_dir=tmp)
                    with Image.open(src) as pil:
                        pil = pil.convert("RGB")
                        if scale != 1.0:
                            pil = pil.resize((round(w * scale), round(h * scale)),
                                             Image.Resampling.LANCZOS)
                        pil.save(dst, "JPEG", quality=args.quality)
                    Path(src).unlink()  # bound temporary PNG use to active workers
                return i

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(download_resize, (i, im))
                           for i, im in enumerate(chosen, 1)]
                for future in as_completed(futures):
                    i = future.result()
                    if i % 100 == 0 or i == len(chosen):
                        print(f"[{split}] completed {i}/{len(chosen)} images")

            # If a prior successful run used a larger/different sample, prune
            # only its recorded JPEGs that are no longer part of this subset.
            old_files = set(previous_manifest.get("splits", {}).get(split, {}).get("files", []))
            selected_stems = {Path(im["file_name"]).stem for im in chosen}
            for stale_stem in old_files - selected_stems:
                stale = img_dir / f"{stale_stem}.jpg"
                if stale.is_file():
                    stale.unlink()

            ann_dir = args.out / "annotations"
            ann_dir.mkdir(parents=True, exist_ok=True)
            for ls in LABEL_SETS:
                sub = filter_coco(cocos[ls], keep_file_names, scale)
                with open(ann_dir / f"{ls}_{split}.json", "w") as f:
                    json.dump(sub, f)
            manifest["splits"][split] = {
                "official_split": split_dir, "n_images": len(chosen),
                "scale": scale, "files": sorted(Path(im["file_name"]).stem for im in chosen)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    with open(args.out / "subset_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print("done:", args.out)


if __name__ == "__main__":
    main()
