"""Pick demo inputs from the held-out test split: the most crowded images and a short video.

    python src/make_demo_video.py
    python src/make_demo_video.py --frames 20 --fps 2 --out demo/test_clip.mp4

UVH-26 has single frames, not videos, so the clip strings test frames together to
show the app's video path. It prints the most crowded test images (by MV boxes),
which show counting and overlap best. Needs the converted data in data/uvh26/.
"""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "uvh26" / "yolo_MV"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=20, help="frames in the clip (at 2 fps, 20 frames = 10 s)")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--top", type=int, default=5, help="how many crowded test images to list")
    ap.add_argument("--out", type=Path, default=Path("demo/test_clip.mp4"))
    args = ap.parse_args()

    images = sorted((DATA / "images" / "test").glob("*.jpg"))
    if not images:
        ap.exit(1, f"No test images in {DATA / 'images' / 'test'}. Run src/data/coco_to_yolo.py first.\n")

    def boxes(image: Path) -> int:
        label = DATA / "labels" / "test" / f"{image.stem}.txt"
        return sum(1 for line in label.read_text().splitlines() if line.strip()) if label.is_file() else 0

    ranked = sorted(images, key=boxes, reverse=True)
    print("Most crowded test images (MV boxes):")
    for image in ranked[:args.top]:
        print(f"  {boxes(image):3d}  {image.relative_to(ROOT)}")

    out = (ROOT / args.out) if not args.out.is_absolute() else args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for image in images[:args.frames]:
        frame = cv2.imread(str(image))
        if frame is None:
            continue
        frame = cv2.resize(frame, (1280, 720))
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1280, 720))
        writer.write(frame)
    if writer is None:
        ap.exit(1, "No readable test frames.\n")
    writer.release()
    print(f"Clip with {min(args.frames, len(images))} test frames at {args.fps} fps: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
