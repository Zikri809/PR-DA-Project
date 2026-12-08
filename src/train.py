"""Train one model for one seed from a config.

    python src/train.py --config configs/E1/yolo11s.yaml --seed 0

Writes results/<exp>/<model>_seed<k>/ with config.yaml, env.json and the
Ultralytics outputs (weights/best.pt, training curves). Evaluate with
src/evaluate.py on the same run folder.
"""
import argparse
import json
import platform
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_dir(cfg: dict, seed: int) -> Path:
    return ROOT / "results" / cfg["exp"] / f"{Path(cfg['config']).stem}_seed{seed}"


def env_info() -> dict:
    gpu = driver = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True).splitlines()[0].strip()
        except (OSError, subprocess.CalledProcessError):
            pass  # driver stays None, recorded as unknown
    return {"gpu": gpu, "driver": driver, "cuda": torch.version.cuda,
            "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "python": platform.python_version(), "os": platform.platform()}


def load_model(name: str, *, architecture: str | None = None):
    return (RTDETR if Path(architecture or name).stem.startswith("rtdetr") else YOLO)(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, help="override, for the dry run only")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        ap.exit(1, "No CUDA GPU found. Install torch with the CUDA line in requirements.txt.")
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg["config"] = args.config
    out = run_dir(cfg, args.seed)
    if args.epochs:
        cfg["epochs"] = args.epochs
        out = out.with_name(f"{out.name}_dryrun")  # never overwrite a formal run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": args.seed}))
    (out / "env.json").write_text(json.dumps(env_info(), indent=2))

    set_seed(args.seed)
    model = load_model(cfg["model"])
    mosaic_settings = {"close_mosaic": cfg["close_mosaic"]} if "close_mosaic" in cfg else {}
    model.train(data=str(ROOT / cfg["data"]), imgsz=cfg["imgsz"], epochs=cfg["epochs"],
                batch=cfg["batch"], workers=cfg["workers"], seed=args.seed,
                optimizer=cfg["optimizer"], lr0=cfg["lr0"],  # fixed: "auto" switches with dataset size
                # Ultralytics sets this to 0 only for optimizer "auto". Its default 0.1 is too high for AdamW.
                warmup_bias_lr=cfg["warmup_bias_lr"],
                deterministic=True,  # warn_only in Ultralytics, RT-DETR grid_sample stays non-deterministic
                 project=str(out.parent), name=out.name,
                exist_ok=True, **mosaic_settings)
    shutil.copy(args.config, out / "source_config.yaml")


if __name__ == "__main__":
    main()
