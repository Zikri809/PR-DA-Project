"""Measure checkpoints on the same reference machine and decoded image batches."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from ultralytics import RTDETR, YOLO

from train import env_info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Frozen test images directory")
    parser.add_argument("--model", action="append", nargs=3, required=True,
                        metavar=("LABEL", "ARCH", "CHECKPOINT"), help="ARCH is yolo or rtdetr. Repeat for each model.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--batches", type=int, default=100)
    args = parser.parse_args()
    if min(args.imgsz, args.batch, args.warmup, args.batches) < 1:
        parser.error("Image size, batch size, warm-up and batch count must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable on the reference machine")

    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    image_count = args.batch * args.batches
    if len(files) < image_count:
        parser.error(f"Need {image_count} images, found {len(files)}")
    # Choose evenly spaced frames to avoid timing only the first camera views in the list.
    chosen = [files[i] for i in np.linspace(0, len(files) - 1, image_count, dtype=int)]
    images, inputs = [], []
    for path in chosen:
        images.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        with Image.open(path) as image:
            inputs.append(image.convert("RGB"))
    batches = [inputs[i:i + args.batch] for i in range(0, image_count, args.batch)]

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    records = {}
    architectures = {"yolo": YOLO, "rtdetr": RTDETR}
    for label, architecture, name in args.model:
        if label in records or architecture not in architectures:
            parser.error(f"Use a unique label and a supported architecture for {label}")
        checkpoint = Path(name)
        if not checkpoint.is_file():
            parser.error(f"Missing checkpoint: {name}")
        with checkpoint.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        model = architectures[architecture](str(checkpoint))
        parameters = sum(parameter.numel() for parameter in model.model.parameters())
        options = {"imgsz": args.imgsz, "rect": False, "device": str(device), "batch": args.batch,
                   "verbose": False, "quantize": 32, "conf": 0.25, "max_det": 300}
        for i in range(args.warmup):
            model.predict(batches[i % len(batches)], **options)
        latencies = []
        for batch in batches:
            synchronize()
            start = perf_counter()
            model.predict(batch, **options)
            synchronize()
            latencies.append(perf_counter() - start)
        seconds = sum(latencies)
        records[label] = {"architecture": architecture, "checkpoint": str(checkpoint), "sha256": checksum,
                          "parameters": parameters, "size_mb": checkpoint.stat().st_size / 1_000_000,
                          "latency_ms": 1000 * seconds / image_count, "fps": image_count / seconds,
                          "batch_latency_ms_p50": float(1000 * np.quantile(latencies, 0.50)),
                          "batch_latency_ms_p95": float(1000 * np.quantile(latencies, 0.95))}
        print(label, json.dumps(records[label]))
        del model
    output = args.results / "benchmark" / "summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "settings": {**options, "precision": "FP32", "warmup_batches": args.warmup, "timed_batches": args.batches,
                     "timed_stages": "preprocessing, inference, and postprocessing; images decoded beforehand"},
        "environment": env_info(), "images": images, "models": records,
    }, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
