# Gradio demo plan

For the live demonstration (issue #24, Rubric B "Gradio interface and live demonstration", 4 marks: "fully functional input, inference and clear output demonstration"). Presenter: Naszrul-NZL. Backup laptop: Zikri809 (see [WORK_PLAN.md](WORK_PLAN.md)). The run steps are in the [README](../README.md#run-the-app).

## Before the session

1. Put the fine-tuned checkpoints where the app looks for them. Use seed 0 of each model, the same seed for all:

   | Model in the app | Copy this file | To |
   | --- | --- | --- |
   | YOLO11s | `results/E1/yolo11s_seed0/weights/best.pt` (from Qee110) | `weights/yolo11s.pt` |
   | RT-DETR-l | `results/E1/rtdetr-l_seed0/weights/best.pt` (from Zikri809) | `weights/rtdetr-l.pt` |
   | YOLO11n | `E4/yolo11n_seed0/weights/best.pt` on the shared Drive (Zikri809's retrained run, the one in the report) | `weights/yolo11n.pt` |

2. Make the demo inputs from the held-out test split, so nothing shown was used in training:

   ```text
   python src/make_demo_video.py
   ```

   It lists the five most crowded test images and writes a 10-second clip of 20 test frames to `demo/test_clip.mp4`. Copy two of the crowded images into `demo/`. Add one error input: rename any text file to `demo/not_an_image.txt`.

3. Launch with all three models and open http://127.0.0.1:7860:

   ```text
   python app.py --weights "YOLO11n=weights/yolo11n.pt"
   ```

4. Run every step below once, so the models are loaded and the GPU is warm before the audience watches. Close other programs. Keep the laptop on the charger.

## Script (about 4 minutes)

| Step | Do | Say |
| --- | --- | --- |
| 1 | Show the empty app. | "The app takes an image or a short video, runs the chosen detector and shows the boxes, the count per class, every detection with its confidence and the inference time." |
| 2 | Upload a crowded test image, choose RT-DETR-l, confidence 0.25, press **Detect**. | Point at the count table: two-wheelers and three-wheelers, the classes COCO does not have. "This image is from our held-out test set, from a camera view the model never saw in training." |
| 3 | Same image with YOLO11s, then YOLO11n. | Compare the counts and the inference time on screen, then quote the final E1 and E4 accuracy and speed tables from the report. |
| 4 | Move the confidence slider to 0.5 and run again. | "A higher threshold removes uncertain boxes, so fewer false alarms but more misses." |
| 5 | Upload `demo/test_clip.mp4` with YOLO11s. | The annotated video plays (or downloads), and the count table shows the most vehicles in one frame. |
| 6 | Upload `demo/not_an_image.txt`. | The app shows a clear message instead of crashing. Mention the other handled cases: corrupt or empty file, missing weights, video over 30 s or 100 MB, no detections. |
| 7 | Close with one sentence of findings. | Use the final numbers from the report's results section. |

## If something fails

- **The app does not start:** run the demo on Zikri809's backup laptop.
- **A model is missing:** its message says which file is missing. Continue with the other models.
- **Video playback in the browser fails:** FFmpeg is not on the PATH. The annotated video can still be downloaded, so show the downloaded file.
- Record the full script once as a screen video beforehand, as a last resort.

## Screenshots for the report

After step 2 and step 6, take a screenshot of the full browser window (Windows: `Win + Shift + S`). Save them as `docs/images/app/detect.png` and `docs/images/app/error.png` for the Methodology "Models and Implementation" section, which asks for the app screenshot.
