"""Draw the method pipeline figure for the report.

    python src/make_pipeline_figure.py

Writes docs/images/report/pipeline.png. The boxes name the scripts that do each step,
so the figure stays true to the code. Edit STEPS and run again to change it.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path("docs/images/report/pipeline.png")
INK, MUTED, EDGE, FILL, ACCENT = "#191919", "#555555", "#8a8a8a", "#f4f4f4", "#257de0"

# (title, detail, script) for each step, left to right, top row then bottom row.
STEPS = [
    ("1. Subset", "3,000 train-pool and 800 val\nimages from UVH-26, seed 42,\nresized to 1280x720",
     "download_uvh26_subset.py"),
    ("2. Labels", "MV and ST COCO boxes\nto YOLO label files", "coco_to_yolo.py"),
    ("3. Camera-view split", "ORB + RANSAC view groups,\nall-pairs test audit:\n1,719 / 800 / 396 images",
     "make_camera_splits.py\naudit_test_leakage.py"),
    ("4. Fine-tuning", "COCO weights, 640 px,\n50 epochs, batch 4, AdamW,\nseeds 0, 1, 2",
     "train.py"),
    ("5. Test evaluation", "best.pt by val mAP@0.5:0.95,\nCOCO AP, P, R, F1,\nAP by size and class",
     "evaluate.py\nevaluate_e2.py"),
    ("6. Statistics and speed", "mean ± std over seeds,\ncamera-view bootstrap CIs,\nlatency, FPS, size",
     "stats.py\nbenchmark.py"),
    ("7. Report and app", "tables, figures,\nerror analysis,\nGradio demo",
     "make_tables.py\nerror_analysis.py\napp.py"),
]


def main() -> None:
    columns, box_w, box_h, gap_x, gap_y = 4, 2.55, 1.45, 0.55, 0.6
    rows = (len(STEPS) + columns - 1) // columns
    width = columns * box_w + (columns - 1) * gap_x
    height = rows * box_h + (rows - 1) * gap_y
    fig, ax = plt.subplots(figsize=(width * 0.95, height * 0.95 + 0.2), dpi=220)
    ax.set_xlim(-0.05, width + 0.05)
    ax.set_ylim(-0.05, height + 0.05)
    ax.axis("off")

    centres = []
    for i, (title, detail, script) in enumerate(STEPS):
        row, col = divmod(i, columns)
        x = col * (box_w + gap_x)
        y = height - (row + 1) * box_h - row * gap_y
        ax.add_patch(FancyBboxPatch((x, y), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=FILL, edgecolor=EDGE, linewidth=0.8))
        ax.text(x + 0.12, y + box_h - 0.14, title, ha="left", va="top", fontsize=8.5,
                fontweight="bold", color=INK)
        ax.text(x + 0.12, y + box_h - 0.44, detail, ha="left", va="top", fontsize=7, color=INK,
                linespacing=1.3)
        ax.text(x + 0.12, y + 0.1, script, ha="left", va="bottom", fontsize=6.3, color=ACCENT,
                family="monospace", linespacing=1.25)
        centres.append((x, y))

    for i in range(len(STEPS) - 1):
        (x0, y0), (x1, y1) = centres[i], centres[i + 1]
        if y0 == y1:  # same row: arrow from the right edge to the next left edge
            start, end = (x0 + box_w, y0 + box_h / 2), (x1, y1 + box_h / 2)
        else:  # wrap to the next row: down, left along the gap between rows, then down
            middle = y0 - gap_y / 2
            ax.plot([x0 + box_w / 2, x0 + box_w / 2, x1 + box_w / 2], [y0, middle, middle],
                    color=MUTED, linewidth=0.9, solid_capstyle="butt")
            start, end = (x1 + box_w / 2, middle), (x1 + box_w / 2, y1 + box_h)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color=MUTED,
                                     linewidth=0.9, shrinkA=0, shrinkB=2))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
