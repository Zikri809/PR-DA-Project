"""Run Naszrul-NZL's E2 and E4 jobs on the team's frozen UVH-26 data.

    python src/run_e2_e4.py --preflight      # check the converted data only
    python src/run_e2_e4.py --e2-only        # E2 now: COCO weights, plus any E1 YOLO11s best.pt present
    python src/run_e2_e4.py                  # E2, then E4 YOLO11n seeds 0, 1, 2
    python src/run_e2_e4.py --seed 0         # E2, then E4 seed 0 only

E2 needs no training. It scores the COCO-pretrained yolo11s.pt and each E1 YOLO11s
checkpoint found at results/E1/yolo11s_seed<k>/weights/best.pt with src/evaluate_e2.py.
A finished E2 output is kept; delete its folder to score it again.

E4 trains configs/E4/yolo11n.yaml with the same checks as the E1/E3 runner
(src/run_yolo_comparisons.py): recorded inputs, the full epoch budget, and test
evaluation on both label sets.
"""
import argparse
import json
import subprocess
from pathlib import Path

from run_yolo_comparisons import DATA, ROOT, check_dataset, run_one, run_script

E4_CONFIG = Path("configs/E4/yolo11n.yaml")
E2_RUNS = [("yolo11s.pt", "E2/coco_yolo11s")] + [
    (f"results/E1/yolo11s_seed{seed}/weights/best.pt", f"E2/finetuned_yolo11s_seed{seed}") for seed in (0, 1, 2)]


def run_e2() -> None:
    for weights, name in E2_RUNS:
        out = ROOT / "results" / name
        if weights.endswith("best.pt") and not (ROOT / weights).is_file():
            print(f"E2 skipped, checkpoint not here yet: {weights}", flush=True)
            continue
        if (out / "test" / "metrics.json").is_file():
            print(f"E2 already scored: results/{name}", flush=True)
            continue
        run_script("evaluate_e2", "--weights", weights, "--out", str(out),
                   "--data", str(DATA / "yolo_MV" / "data.yaml"))
        print(f"E2 ready for reporting: results/{name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preflight", action="store_true", help="check the frozen dataset without running")
    parser.add_argument("--e2-only", action="store_true", help="score E2 and skip E4 training")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), action="append", help="E4 seeds, repeat to select")
    args = parser.parse_args()
    try:
        state = check_dataset(ROOT / DATA)
        print(json.dumps(state, indent=2), flush=True)
        if args.preflight:
            return
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA is required. Install torch with the CUDA line in requirements.txt")
        run_e2()
        if args.e2_only:
            return
        for seed in args.seed or (0, 1, 2):
            run_one(E4_CONFIG, seed, state)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"E2/E4 workflow stopped: {error}\n")


if __name__ == "__main__":
    main()
