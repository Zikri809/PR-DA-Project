"""Run Qee110's six E1/E3 jobs on the team's frozen UVH-26 data."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from scoring_protocol import has_standard_operating_point


ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/uvh26")
CONFIGS = (Path("configs/E1/yolo11s.yaml"), Path("configs/E3/yolo11s_st.yaml"))
TEST_OUTPUTS = ("metrics.json", "ground_truth.json", "predictions.json")


def check_dataset(dataset: Path) -> dict:
    """Check that both conversions contain the frozen frames and the same class IDs."""
    manifest = dataset / "subset_manifest.json"
    paths = [manifest]
    counts = {}
    seen = set()
    for split in ("train", "val", "test"):
        path = dataset.parent / "splits" / f"{split}.txt"
        paths.append(path)
        entries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
        source = "val" if split == "val" else "train_pool"
        members = [Path(entry).name for entry in entries]
        names = set(members)
        if not names or len(names) != len(members) or names & seen:
            raise ValueError(f"{path} is empty or contains duplicate frames across or within splits")
        if any(Path(entry).parts != (source, name) for entry, name in zip(entries, members, strict=True)):
            raise ValueError(f"{path} contains frames outside its official source split")
        seen.update(names)
        counts[split] = len(names)
        for label in ("MV", "ST"):
            converted = dataset / f"yolo_{label}"
            images = {p.name for p in (converted / "images" / split).glob("*.jpg")}
            labels = {p.stem for p in (converted / "labels" / split).glob("*.txt")}
            if images != names or labels != {Path(name).stem for name in names}:
                raise ValueError(f"Reconvert {label}: {split} images or labels differ from {path}")
    class_maps = []
    for label in ("MV", "ST"):
        converted = dataset / f"yolo_{label}"
        data_yaml = converted / "data.yaml"
        spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        base = ROOT / spec["path"]
        for split in counts:
            if (base / spec[split]).resolve() != (converted / "images" / split).resolve():
                raise ValueError(f"{data_yaml} points outside the checked {split} directory")
        class_maps.append(spec["names"])
    if class_maps[0] != class_maps[1]:
        raise ValueError("MV and ST class IDs must match")
    fingerprints = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return {"counts": counts, "split_files_sha256": fingerprints}


def run_script(script: str, *args: str) -> None:
    subprocess.run([sys.executable, f"src/{script}.py", *args], cwd=ROOT, check=True)


def training_inputs(inputs: dict) -> dict:
    """The recorded inputs without the test split, which training never reads."""
    dataset = {key: {name: value for name, value in inputs["dataset"][key].items() if name not in ("test", "test.txt")}
               for key in ("counts", "split_files_sha256")}
    return {**inputs, "dataset": dataset}


def evaluation_ready(output: Path) -> bool:
    if not all((output / name).is_file() for name in TEST_OUTPUTS):
        return False
    try:
        metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return has_standard_operating_point(metrics)


def completed_epochs(run: Path) -> list[int]:
    with (run / "results.csv").open(encoding="utf-8", newline="") as stream:
        return [int(row["epoch"]) for row in csv.DictReader(stream)]


def run_one(config: Path, seed: int, dataset_state: dict) -> None:
    settings = yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))
    run = ROOT / "results" / settings["exp"] / f"{config.stem}_seed{seed}"
    record = run / "comparison_inputs.json"
    inputs = {"dataset": dataset_state, "settings": settings, "seed": seed}
    budget = list(range(1, settings["epochs"] + 1))
    test_changed = False
    if not run.exists():
        run.mkdir(parents=True)
        record.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
        run_script("train", "--config", str(config), "--seed", str(seed))
    else:
        recorded = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else None
        if recorded is None or training_inputs(recorded) != training_inputs(inputs):
            raise ValueError(f"{run} already exists with missing or different recorded inputs")
        test_changed = recorded != inputs
        epochs = completed_epochs(run)
        if 0 < len(epochs) < len(budget) and epochs == budget[:len(epochs)]:
            run_script("train", "--config", str(config), "--seed", str(seed), "--resume")
    if (completed_epochs(run) != budget
            or not (run / "weights" / "best.pt").is_file()
            or not (run / "source_config.yaml").is_file()):
        raise ValueError(f"{run} did not finish its epoch budget. Its existing files have been preserved.")
    # Both models are scored on both label sets, so neither is judged only by the other's labels.
    for labels, folder in (("MV", "test"), ("ST", "test_ST")):
        if test_changed or not evaluation_ready(run / folder):
            run_script("evaluate", "--run", str(run), "--data", str(DATA / f"yolo_{labels}" / "data.yaml"),
                       "--name", folder)
    if test_changed:
        record.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    print(f"Ready for reporting: {run.relative_to(ROOT)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="check the frozen dataset without training")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), action="append", help="repeat to select seeds")
    args = parser.parse_args()
    try:
        state = check_dataset(ROOT / DATA)
        print(json.dumps(state, indent=2), flush=True)
        if args.preflight:
            return
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA is required for the scheduled YOLO training runs")
        for seed in args.seed or (0, 1, 2):
            for config in CONFIGS:
                run_one(config, seed, state)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"E1/E3 workflow stopped: {error}\n")


if __name__ == "__main__":
    main()
