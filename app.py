"""Gradio app: detect vehicles in a traffic image or video with a trained model.

    python app.py
    python app.py --weights "YOLO11s=results/E1/yolo11s_seed0/weights/best.pt" --port 7860

Pick a model, set the confidence threshold and upload an image or a short video.
The app shows the annotated result, the count per vehicle class, every detection
with its confidence, and the inference time. Bad input gets a clear message.
Weights are not in the repository (see README, "Run the app").
"""
import argparse
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent

# Model label -> default checkpoint path. Override with --weights LABEL=PATH.
DEFAULT_WEIGHTS = {
    "YOLO11s": ROOT / "weights" / "yolo11s.pt",
    "RT-DETR-l": ROOT / "weights" / "rtdetr-l.pt",
}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_VIDEO_MB = 100
MAX_VIDEO_SECONDS = 30
MAX_IMAGE_MEGAPIXELS = 40  # a 192 MP photo took about 5 s on CPU and sent a huge image back to the browser
IMGSZ = 640
MAX_TABLE_ROWS = 1000  # a long video can have tens of thousands of boxes

COUNT_HEADERS = ["Class", "Detections", "Most in one frame"]
DETECTION_HEADERS = ["Frame", "Class", "Confidence", "x1", "y1", "x2", "y2"]

_loaded: dict[str, object] = {}
weights: dict[str, Path] = dict(DEFAULT_WEIGHTS)


def device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load(label: str):
    """Load a model once and keep it. Raises gr.Error if the checkpoint is missing or unreadable."""
    if label not in weights:
        raise gr.Error(f"Unknown model '{label}'. Choose one from the list.")
    path = weights[label]
    if not path.is_file():
        raise gr.Error(f"Weights for {label} not found at {path}. "
                       "Download them as described in the README (section 'Run the app') "
                       "or start the app with --weights.")
    key = f"{label}:{path}"
    if key not in _loaded:
        architecture = RTDETR if "detr" in (label + path.stem).lower() else YOLO
        try:
            model = architecture(str(path))
            # One warm-up pass, so the first timed request does not include model setup.
            model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, device=device(), verbose=False)
        except Exception as error:  # a truncated or wrong .pt file fails in many ways
            # Keep only the first line: Ultralytics adds a tip about its own demo model, which does not apply here.
            reason = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
            raise gr.Error(f"Could not load the {label} weights at {path}: {reason} "
                           "Download the checkpoint again as described in the README.") from error
        _loaded[key] = model
    return _loaded[key]


def file_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_TYPES:
        return "image"
    if suffix in VIDEO_TYPES:
        return "video"
    raise gr.Error(f"Unsupported file type '{suffix or 'none'}'. Upload an image "
                   f"({', '.join(sorted(IMAGE_TYPES))}) or a video ({', '.join(sorted(VIDEO_TYPES))}).")


def boxes_to_rows(result, frame: int) -> list[list]:
    names = result.names
    rows = []
    for cls, conf, xyxy in zip(result.boxes.cls.int().tolist(), result.boxes.conf.tolist(),
                               result.boxes.xyxy.tolist()):
        rows.append([frame, names[cls], round(conf, 3), *(round(v, 1) for v in xyxy)])
    return rows


def count_rows(rows: list[list]) -> list[list]:
    """Per class: all detections, and the most found in a single frame."""
    total: dict[str, int] = {}
    per_frame: dict[tuple[int, str], int] = {}
    for frame, name, *_ in rows:
        total[name] = total.get(name, 0) + 1
        per_frame[frame, name] = per_frame.get((frame, name), 0) + 1
    peak = {name: max(n for (_, c), n in per_frame.items() if c == name) for name in total}
    return [[name, total[name], peak[name]] for name in sorted(total, key=lambda c: (-total[c], c))]


def looks_truncated(path: Path) -> bool:
    """True if a JPEG or PNG is missing its end marker. OpenCV still decodes such a file and fills the
    missing part with grey, printing only a warning on the server, so the user would never know."""
    suffix = path.suffix.lower()
    with path.open("rb") as handle:
        head = handle.read(8)
        handle.seek(max(0, path.stat().st_size - 1024))
        tail = handle.read().rstrip(b"\x00")  # some cameras pad the file with zeros after the end marker
    if head.startswith(b"\xff\xd8"):  # JPEG, whatever the extension says
        return not tail.endswith(b"\xff\xd9")
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return b"IEND" not in tail[-12:]
    return False  # other formats: no cheap check, leave them to OpenCV


def detect_image(path: Path, model, conf: float):
    # OpenCV, not PIL: Ultralytics patches PIL's open to install an extra package when a file fails to decode.
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise gr.Error("The image could not be read. The file may be corrupt.")
    height, width = bgr.shape[:2]
    if height * width > MAX_IMAGE_MEGAPIXELS * 1e6:
        raise gr.Error(f"The image is {width}×{height} ({height * width / 1e6:.0f} MP). "
                       f"The limit is {MAX_IMAGE_MEGAPIXELS} MP. Upload a smaller image.")

    start = time.perf_counter()
    result = model.predict(bgr, imgsz=IMGSZ, conf=conf, device=device(), verbose=False)[0]
    seconds = time.perf_counter() - start
    annotated = Image.fromarray(result.plot()[:, :, ::-1])  # plot() returns BGR
    return annotated, boxes_to_rows(result, 0), seconds, 1


def detect_video(path: Path, model, conf: float):
    size_mb = path.stat().st_size / 1e6
    if size_mb > MAX_VIDEO_MB:
        raise gr.Error(f"The video is {size_mb:.0f} MB. The limit is {MAX_VIDEO_MB} MB. "
                       "Upload a shorter clip.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise gr.Error("The video could not be opened. The file may be corrupt or use an unsupported codec.")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frames > 0 and frames / fps > MAX_VIDEO_SECONDS:
        capture.release()
        raise gr.Error(f"The video is {frames / fps:.0f} s long. The limit is {MAX_VIDEO_SECONDS} s. "
                       "Upload a shorter clip.")

    out_path = Path(tempfile.mkdtemp()) / f"{path.stem}_detections.mp4"
    writer = None
    rows: list[list] = []
    seconds = 0.0
    index = 0
    max_frames = int(fps * MAX_VIDEO_SECONDS)  # also guards videos with no frame count in the header
    try:
        while index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            start = time.perf_counter()
            result = model.predict(frame, imgsz=IMGSZ, conf=conf, device=device(), verbose=False)[0]
            seconds += time.perf_counter() - start
            plotted = result.plot()
            if writer is None:
                height, width = plotted.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            writer.write(plotted)
            rows += boxes_to_rows(result, index)
            index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if index == 0:
        raise gr.Error("No frames could be read from the video. The file may be corrupt.")
    return str(out_path), rows, seconds, index


def run(file, label: str, conf: float):
    if file is None:
        raise gr.Error("Upload an image or a video first.")
    path = Path(file if isinstance(file, str) else file.name)
    if not path.is_file() or path.stat().st_size == 0:
        raise gr.Error("The uploaded file is empty.")
    kind = file_kind(path)
    model = load(label)

    warnings = []
    if kind == "image":
        annotated, rows, seconds, frames = detect_image(path, model, conf)
        image_out, video_out = annotated, None
        if looks_truncated(path):
            warnings.append("The image file looks cut off (its end marker is missing). Part of the image may be "
                            "grey, so detections there are missing. Upload the full file if you can.")
            gr.Warning("The image file looks incomplete.")
    else:
        annotated, rows, seconds, frames = detect_video(path, model, conf)
        image_out, video_out = None, annotated

    per_frame_ms = 1000 * seconds / frames
    timing = (f"{per_frame_ms:.1f} ms per frame" if kind == "image" else
              f"{frames} frames, {per_frame_ms:.1f} ms per frame on average ({frames / seconds:.1f} FPS)")
    status = [f"**{label}** on {device().upper()} at confidence {conf:.2f}: {len(rows)} detections. "
              f"Inference time: {timing}. This times model.predict only (preprocessing, inference and postprocessing). "
              "The report's speed numbers come from src/benchmark.py on the reference machine."]
    status += warnings
    if not rows:
        status.append("No vehicles were detected. Try a lower confidence threshold.")
        gr.Warning("No vehicles detected at this confidence threshold.")
    if len(rows) > MAX_TABLE_ROWS:
        status.append(f"The detections table shows the first {MAX_TABLE_ROWS} of {len(rows)} rows.")
    return (image_out, video_out, count_rows(rows), rows[:MAX_TABLE_ROWS], "\n\n".join(status))


def build() -> gr.Blocks:
    with gr.Blocks(title="Urban traffic vehicle detection") as demo:
        gr.Markdown("# Urban traffic vehicle detection\n"
                    "Upload a traffic camera image or a short video (at most "
                    f"{MAX_VIDEO_SECONDS} s and {MAX_VIDEO_MB} MB), choose a model and press **Detect**.")
        with gr.Row():
            with gr.Column(scale=1):
                file = gr.File(label="Image or video", file_count="single")
                label = gr.Dropdown(list(weights), value=next(iter(weights)), label="Model")
                conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
                button = gr.Button("Detect", variant="primary")
            with gr.Column(scale=2):
                image_out = gr.Image(label="Annotated image", type="pil")
                video_out = gr.Video(label="Annotated video", format="mp4")
                status = gr.Markdown()
        counts = gr.Dataframe(headers=COUNT_HEADERS, label="Count per vehicle class", interactive=False)
        detections = gr.Dataframe(headers=DETECTION_HEADERS, label="Detections", interactive=False)
        button.click(run, [file, label, conf], [image_out, video_out, counts, detections, status])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", action="append", default=[], metavar="LABEL=PATH",
                    help="checkpoint for a model, repeat for more models (default: weights/yolo11s.pt, "
                         "weights/rtdetr-l.pt)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a public Gradio link")
    args = ap.parse_args()
    for item in args.weights:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            ap.error(f"--weights needs LABEL=PATH, got '{item}'")
        weights[name] = Path(value).expanduser().resolve()
    build().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
