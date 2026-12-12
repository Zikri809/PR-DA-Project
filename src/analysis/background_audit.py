"""Check by eye a random sample of one run's false positives of one type.

Step 1 draws a fixed random sample from errors.json (written by error_analysis.py)
on one numbered contact sheet (red = prediction, green = ground-truth boxes) and writes a CSV with an empty `verdict` column:
    python src/analysis/background_audit.py --data data/uvh26/yolo_MV/data.yaml
      --errors results/error_analysis/yolo11s_seed0/errors.json

Step 2: a person opens the sheet and fills `verdict` with one of VERDICTS for
every row. Running the same command again keeps the verdicts, redraws the sheet
and writes the share of each verdict with a 95% Wilson interval.
"""

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from error_analysis import read_ground_truth, resolve_dataset

VERDICTS = {
    "unlabelled": "a whole vehicle of a UVH-26 class that has no ground-truth box",
    "partial": "a vehicle cut by the frame edge or mostly hidden, with no ground-truth box",
    "inside_gt": "part of a vehicle that has a ground-truth box (the box is too small to overlap it)",
    "not_vehicle": "no vehicle: a person, a stall, a shadow or another object",
    "unclear": "cannot tell from the image",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def inside_share(box: list[float], gt: tuple) -> float:
    """Share of the prediction's area that lies inside a ground-truth box."""
    w = max(0.0, min(box[2], gt[2]) - max(box[0], gt[0]))
    h = max(0.0, min(box[3], gt[3]) - max(box[1], gt[1]))
    area = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
    return w * h / area


def sheet(rows: list[dict], truth: dict, output: Path, tile: int = 300, per_row: int = 5) -> None:
    lines = (len(rows) + per_row - 1) // per_row
    canvas = Image.new("RGB", (per_row * (tile + 6), lines * (tile + 22)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        x1, y1, x2, y2 = json.loads(row["box_xyxy"])
        item = truth[int(row["image_id"])]
        with Image.open(item["path"]) as opened:
            image = opened.convert("RGB")
        side = max(x2 - x1, y2 - y1) * 2.2 + 64
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        left = min(max(0.0, cx - side / 2), max(0.0, image.width - side))
        top = min(max(0.0, cy - side / 2), max(0.0, image.height - side))
        crop = image.crop((round(left), round(top), round(min(image.width, left + side)),
                           round(min(image.height, top + side))))
        scale = tile / max(crop.size)
        crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
        crop_draw = ImageDraw.Draw(crop)
        for gt in item["objects"]:
            gx1, gy1, gx2, gy2 = gt["box"]
            crop_draw.rectangle(((gx1 - left) * scale, (gy1 - top) * scale,
                                 (gx2 - left) * scale, (gy2 - top) * scale), outline="#00ff66", width=2)
        crop_draw.rectangle(((x1 - left) * scale, (y1 - top) * scale,
                             (x2 - left) * scale, (y2 - top) * scale), outline="#ff2d2d", width=3)
        col, line = index % per_row, index // per_row
        canvas.paste(crop, (col * (tile + 6), line * (tile + 22)))
        draw.text((col * (tile + 6) + 2, line * (tile + 22) + tile + 4),
                  f"#{row['sample']} {row['image_id']} {row['class']} {float(row['score']):.2f}", fill="#191919")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--type", default="background")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    stem = f"{args.type}_audit"
    out_csv = args.errors.parent / f"{stem}.csv"
    found = [{"image_id": item["image_id"], "class": fp["class"], "score": fp["score"],
              "box_xyxy": json.dumps(fp["box_xyxy"])}
             for item in json.loads(args.errors.read_text(encoding="utf-8"))
             for fp in item["false_positives"] if fp["type"] == args.type]
    sample = random.Random(args.seed).sample(found, min(args.n, len(found)))
    _, _, names, images = resolve_dataset(args.data)
    truth = read_ground_truth(images, names, {})
    rows = [{"sample": i + 1, **row,
             "inside_gt_share": round(max((inside_share(json.loads(row["box_xyxy"]), gt["box"])
                                           for gt in truth[row["image_id"]]["objects"]), default=0.0), 3),
             "verdict": ""} for i, row in enumerate(sample)]
    if out_csv.is_file():  # keep the verdicts already filled in
        with out_csv.open(encoding="utf-8") as stream:
            old = {(r["image_id"], r["box_xyxy"]): r["verdict"] for r in csv.DictReader(stream)}
        for row in rows:
            row["verdict"] = old.get((str(row["image_id"]), row["box_xyxy"]), "")
    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    sheet(rows, truth, args.errors.parent / f"{stem}_sheet.jpg")

    verdicts = Counter(row["verdict"] for row in rows)
    unknown = set(verdicts) - set(VERDICTS) - {""}
    if unknown:
        raise SystemExit(f"Unknown verdicts in {out_csv}: {sorted(unknown)}; use {sorted(VERDICTS)}")
    done = sum(verdicts[v] for v in VERDICTS)
    summary = {"errors": str(args.errors), "type": args.type, "population": len(found),
               "sample": len(rows), "seed": args.seed, "judged": done,
               "verdicts": {v: {"count": verdicts[v], "share": verdicts[v] / done if done else 0.0,
                                "wilson95": wilson(verdicts[v], done), "meaning": VERDICTS[v]}
                            for v in VERDICTS}}
    (args.errors.parent / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
