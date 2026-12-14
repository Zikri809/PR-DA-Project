# Deep Learning-Based Object Detection for Urban Traffic Surveillance

STTHK 3013 group project (UUM, A261). We fine-tune YOLO11 and RT-DETR detectors on the UVH-26 urban traffic camera dataset, compare them, and serve them in a Gradio app. The plan and the division of work are in [docs/WORK_PLAN.md](docs/WORK_PLAN.md), and the experiments are described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Run the app

The app (`app.py`) takes an image or a short video, runs the chosen detector and shows the annotated result, the count per vehicle class, a table of detections with confidence, and the inference time.

### 1. Install

Use Python 3.11 or newer. From a clean clone:

```text
git clone https://github.com/Zikri809/PR-DA-Project.git
cd PR-DA-Project
python -m venv .venv
```

Activate the environment: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS and Linux. Then install PyTorch first and the rest second, as the top of `requirements.txt` says:

```text
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

On macOS, leave out `--index-url ...`, because that index has no macOS wheels. The CUDA 12.6 wheels also run on a Windows or Linux machine without an NVIDIA GPU. The app then uses the CPU, which is slower. For annotated videos to play inside the browser, install [FFmpeg](https://ffmpeg.org/download.html) and make sure `ffmpeg` is on your PATH. Without it the app still works, and the annotated video can be downloaded.

### 2. Get the weights

Weights are not in the repository. Download the trained checkpoints from the group's shared Drive folder, [PR-DA-Project artifacts](https://drive.google.com/drive/folders/1wLTKSmEwN_wyyzJ-PkJ10Bh3mNwq9_nX), and save them as:

| Model in the app | File |
| --- | --- |
| YOLO11s | `weights/yolo11s.pt` |
| RT-DETR-l | `weights/rtdetr-l.pt` |

The `weights/` folder is ignored by git (all `.pt` files are). To use a checkpoint stored somewhere else, or to add a model such as YOLO11n, pass `--weights LABEL=PATH` once per model:

```text
python app.py --weights "YOLO11s=results/E1/yolo11s_seed0/weights/best.pt" --weights "RT-DETR-l=results/E1/rtdetr-l_seed0/weights/best.pt"
```

Passing a label that already exists replaces its default path. To check the app before the fine-tuned weights exist, use the COCO-pretrained [yolo11s.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) and [rtdetr-l.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt) from Ultralytics. They detect COCO classes (car, bus, truck, ...), not the UVH-26 classes.

### 3. Launch

```text
python app.py
```

Open http://127.0.0.1:7860 in a browser. Upload an image (`.jpg`, `.png`, `.bmp`, `.webp`, `.tif`) or a video (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), choose a model, set the confidence threshold and press **Detect**. Use `--port` to change the port and `--share` to get a temporary public link.

The app gives a clear message, instead of crashing, for an unsupported file type, an empty or corrupt file, missing or unreadable weights, an image over 40 megapixels, a video longer than 30 s or larger than 100 MB, and an input with no detections. A JPEG that is cut off still runs, with a warning that part of the image may be missing. The inference time shown covers `model.predict` (preprocessing, inference and postprocessing, which includes NMS for YOLO) on that machine. The speed numbers in the report come from `src/benchmark.py` on the reference machine, not from the app.

### Checked on

| Machine | Result | Date |
| --- | --- | --- |
| Linux, CPU only, Python 3.13, torch 2.15.0 (from PyPI), ultralytics 8.4.163, gradio 6.31.0, COCO weights | App launched. Image, video and every error case above checked | 9 Dec 2026 |
| Windows 11, RTX 4050 Laptop GPU, Python 3.13, pinned torch 2.14.0, ultralytics 8.4.163, gradio 6.31.0, fine-tuned RT-DETR-l (E1 seed 0) weights | Image and a 20-frame video from the test split ran on the GPU. A `.txt` file, a corrupt `.jpg`, an empty `.png` and missing weights gave their messages. A blank image gave no detections | 11 Dec 2026 |
| Windows 11, RTX 4050 Laptop GPU, Python 3.13.2, fresh clone and fresh `.venv`, pinned torch 2.14.0+cu126, ultralytics 8.4.163, gradio 6.31.0, fine-tuned YOLO11s (E1 seed 0) weights | Followed this README, except that the dataset zips (downloaded from Drive on 8 Dec) and `best.pt` were copied from a local checkout instead of downloaded again. `best.pt` matched the manifest hash. Test image gave 25 detections on the GPU. No upload, a `.txt` file and a corrupt `.jpg` gave their messages. Re-evaluation in "Reproduce a result" matched (issue #6) | 13 Dec 2026 |
| Qee110's machine: Windows, fresh Python 3.14 environment, pinned requirements, fine-tuned YOLO11s weights | Followed these steps. The app served the page, ran on a held-out test image and a three-frame MP4 and returned both annotated outputs. No upload, a text file and a corrupt image gave their messages (#67) | 13 Dec 2026 |

## Reproduce a result

These steps rebuild the test data and score one saved model again. Full experiment commands are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

1. Install as in step 1 above.
2. Get the dataset subset. Group members download the three zip files from the shared [PR-DA-Project UVH-26 subset](https://drive.google.com/drive/folders/190eRGwLPJ9gFMr8Lmy4LX8lXbJ0vWcmQ) folder and extract each one into `data/`, which gives `data/uvh26/images/` and `data/uvh26/annotations/`. Without Drive access, rebuild the same subset from the public dataset with `python src/data/download_uvh26_subset.py --n-train 3000 --n-val 800` (see [docs/SPLITS.md](docs/SPLITS.md)).
3. Convert the labels to the YOLO format with the frozen split in `data/splits/`:

   ```text
   python src/data/coco_to_yolo.py --label-set both
   ```

   The test set must have 396 images in `data/uvh26/yolo_MV/images/test/`.
4. Download a run's `weights/best.pt` from the [PR-DA-Project artifacts](https://drive.google.com/drive/folders/1wLTKSmEwN_wyyzJ-PkJ10Bh3mNwq9_nX) folder into the same path under `results/`, for example `results/E1/yolo11s_seed0/weights/best.pt`. Then check it against the recorded hash:

   ```text
   python src/check_artifacts.py
   ```

   The file you downloaded must be listed as present and matching. Files you did not download are listed as missing, which is expected.
5. Score the model on the test set:

   ```text
   python src/evaluate.py --run results/E1/yolo11s_seed0
   ```

   This overwrites `results/E1/yolo11s_seed0/test/metrics.json`. Compare it with the committed file using `git diff`. On 13 Dec 2026 a fresh clone gave mAP@0.5:0.95 of 0.4455 against the committed 0.4454. One true positive changed, because some GPU operations are not deterministic.
