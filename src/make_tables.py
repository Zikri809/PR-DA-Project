"""Render numbered report exhibits from benchmark, statistics and evaluation outputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stats import evaluation_dir, read_json


METRICS = ("AP50", "AP50_95", "precision", "recall", "f1", "AP_small", "AP_medium", "AP_large")
CAPTIONS = {
    "E1": "YOLO11s and RT-DETR-l on the held-out UVH-26 test split",
    "E2": "COCO-pretrained and fine-tuned YOLO11s on the shared classes",
    "E3": "YOLO11s trained with majority-vote and STAPLE consensus labels, scored on MV labels",
    "E3_ST": "YOLO11s trained with majority-vote and STAPLE consensus labels, scored on ST labels",
    "E4": "YOLO11s and YOLO11n on the held-out UVH-26 test split",
}


def metric_cell(metric: dict | None) -> str:
    if metric is None:
        return ""
    mean = f"{100 * metric['mean']:.2f}"
    return mean if metric["std"] is None else f"{mean} ± {100 * metric['std']:.2f}"


def ci_cell(ci: dict) -> str:
    return "" if ci["lower"] is None else f"[{100 * ci['lower']:.2f}, {100 * ci['upper']:.2f}]"


def write_csv(path: Path, rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--table-start", type=int, default=4)
    parser.add_argument("--figure-start", type=int, default=5)
    args = parser.parse_args()
    if min(args.table_start, args.figure_start) < 1:
        parser.error("Starting numbers must be positive")
    stats_path = args.results / "stats" / "summary.json"
    benchmark_path = args.results / "benchmark" / "summary.json"
    stats = read_json(stats_path)
    benchmark = read_json(benchmark_path)["models"] if benchmark_path.is_file() else {}
    output = args.results / "report"
    output.mkdir(parents=True, exist_ok=True)
    index = {}

    def exhibit(filename: str, caption: str, *sources: Path):
        index[filename] = {"caption": caption, "sources": [path.as_posix() for path in sources]}
        return output / filename

    e1 = stats["experiments"].get("E1")
    for table_number, (experiment, caption) in enumerate(CAPTIONS.items(), args.table_start):
        if experiment not in stats["experiments"]:
            continue
        data = stats["experiments"][experiment]
        columns = ["Configuration", "Seeds", *(f"{key} (%)" for key in METRICS),
                   "AP50 95% CI", "AP50_95 95% CI", "AP50_95 delta vs baseline (pp)",
                   "Delta 95% CI (pp)", "Latency (ms/image)", "FPS", "Parameters", "Checkpoint MB",
                   "Small boxes", "Medium boxes", "Large boxes"]
        rows = [columns]
        has_benchmark = False
        for label, group in data["groups"].items():
            speed = benchmark.get(label, {})
            has_benchmark |= bool(speed)
            delta = data["paired_differences"].get(label)
            rows.append([label, len(group["runs"]),
                         *(metric_cell(group["metrics"].get(key)) for key in METRICS),
                         ci_cell(group["ci95"]["AP50"]), ci_cell(group["ci95"]["AP50_95"]),
                         "" if delta is None else f"{100 * delta['AP50_95']['difference']:+.2f}",
                         "" if delta is None else ci_cell(delta["AP50_95"]),
                         *(speed.get(key, "") for key in ("latency_ms", "fps", "parameters", "size_mb")),
                         *(group.get("gt_boxes_by_size", {}).get(key, "") for key in ("small", "medium", "large"))])
        path = exhibit(f"table_{table_number:02d}_{experiment.lower()}.csv",
                       f"Table {table_number}. {caption}", stats_path,
                       *([benchmark_path] if has_benchmark else []))
        write_csv(path, rows)

    if e1:
        rows = [["Configuration", "Class", "AP50 (%)", "AP50_95 (%)", "Seeds", "Test boxes"]]
        for label, group in e1["groups"].items():
            for category, ap in group["per_class_ultralytics"].items():
                rows.append([label, category, metric_cell(ap["AP50"]), metric_cell(ap["AP50_95"]), ap["AP50"]["n"], ap.get("gt_boxes", "")])
        table_number = args.table_start + len(CAPTIONS)
        path = exhibit(f"table_{table_number:02d}_e1_per_class.csv",
                       f"Table {table_number}. E1 per-class AP from Ultralytics", stats_path)
        write_csv(path, rows)

        fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
        for label, group in e1["groups"].items():
            ax.plot(stats["recall_grid"], group["pr50"], label=label)
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=9)
        figure_number = args.figure_start
        path = exhibit(f"figure_{figure_number:02d}_e1_pr.png",
                       f"Figure {figure_number}. E1 macro precision–recall at IoU 0.50, averaged over seeds", stats_path)
        fig.savefig(path, dpi=220)
        plt.close(fig)

        # Use the first listed seed for each method and identify it in the figure.
        matrices = [(label, group["runs"][0], evaluation_dir(args.results, group["runs"][0]) / "confusion_matrix.png")
                    for label, group in e1["groups"].items()]
        if all(path.is_file() for _, _, path in matrices):
            # Stacked, so the cell values stay readable at the width of an A4 page.
            fig, axes = plt.subplots(len(matrices), 1, figsize=(8, 6.2 * len(matrices)), squeeze=False,
                                     layout="constrained")
            for ax, (label, run, path) in zip(axes[:, 0], matrices, strict=True):
                ax.imshow(plt.imread(path))
                ax.set_title(f"{label}\n{run}", fontsize=10)
                ax.axis("off")
            figure_number = args.figure_start + 1
            path = exhibit(f"figure_{figure_number:02d}_e1_confusion.png",
                           f"Figure {figure_number}. E1 confusion matrices for the indicated runs",
                           *(path for _, _, path in matrices))
            fig.savefig(path, dpi=220)
            plt.close(fig)
        else:
            print("Skipped E1 confusion figure. Missing:", *(str(path) for _, _, path in matrices if not path.is_file()))

    plot = {}
    for experiment in ("E1", "E3", "E4"):
        for label, group in stats["experiments"].get(experiment, {}).get("groups", {}).items():
            if label in benchmark:
                plot.setdefault(label, (benchmark[label]["fps"], 100 * group["metrics"]["AP50_95"]["mean"]))
    if len(plot) >= 2:
        fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
        for label, (fps, ap) in plot.items():
            ax.scatter(fps, ap, label=label)
        ax.set(xlabel="Throughput (frames/s)", ylabel="mAP@0.5:0.95 (%)")
        ax.legend(fontsize=9)
        figure_number = args.figure_start + 2
        path = exhibit(f"figure_{figure_number:02d}_accuracy_fps.png",
                       f"Figure {figure_number}. Held-out accuracy and throughput on the reference machine",
                       stats_path, benchmark_path)
        fig.savefig(path, dpi=220)
        plt.close(fig)

    (output / "exhibits.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
