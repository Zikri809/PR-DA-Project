# UVH-26 experiment protocol

## Freeze decision

The frozen subset was sampled from **3,000 official-train-pool images and 800 official validation images** with seed 42. After removing overlapping views, the split contains **1,719 train, 800 validation and 396 test images**. The team approved **50 epochs** and batch size **4** on 9 December before formal YOLO11s training started.

Use the same image manifest and camera-group train, validation and test lists for all experiments. Validation comes from official validation, and test comes from the official training pool. Archive the split lists and leakage audit with the subset manifest. If the group changes the subset before the freeze, regenerate the split once and use that split for every run.

## Comparisons

| ID | Question | Configurations | Test reference |
| --- | --- | --- | --- |
| E1 | How do the one-stage CNN and transformer compare? | COCO-initialized YOLO11s and RT-DETR-l, fine-tuned on MV | MV; all project classes |
| E2 | What does target-domain fine-tuning add? | COCO-pretrained YOLO11s and the E1 fine-tuned YOLO11s | MV, five shared classes, run with `src/evaluate_e2.py`. The proposed label map is in that script. Publish it in the report. |
| E3 | How does annotation consensus affect detection? | E1 YOLO11s trained on MV and YOLO11s trained on ST, paired by seed | Score both models on MV and ST labels. Either reference can favour the model trained on its label convention. |
| E4 | What accuracy and resource trade-off comes with the smaller YOLO model? | E1 YOLO11s and YOLO11n fine-tuned on MV | MV; all project classes |
| EA | Which objects and scenes are hardest for the E1 models? | Validation-selected checkpoints from both E1 configurations | MV; report class confusions, false positives and negatives, and performance by object size and scene density |

Use seeds 0, 1 and 2 for fine-tuning. The fixed COCO-pretrained E2 model needs a single run. Train at 640 pixels and keep the epoch budget, batch, optimizer and augmentation settings common. Record any architecture-specific settings required by the implementations. Select checkpoints using validation. Run test evaluation after selection and retain the run config, environment, predictions and metrics. Record the GPU, driver, CUDA runtime, Python, PyTorch and Ultralytics versions.

Learning rate: AdamW with `lr0` 0.001 for the YOLO models. RT-DETR-l uses 0.0001, the rate its authors use. This is an architecture-specific setting and the report must state it.

Warm-up: every config sets `warmup_bias_lr: 0.0`. Ultralytics does this by itself only for `optimizer: auto`. With a named optimizer it keeps 0.1, which is too high for AdamW. The timing runs of 8 December used 0.1.

Report mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP and AP by COCO object-size bin. Precision, recall and F1 count all boxes together at confidence 0.25 and IoU 0.5. State the number of test boxes next to per-class and size results, because some classes have very few. Include precision–recall curves and confusion matrices. Report mean and sample standard deviation over available seeds, with the seed count stated for each configuration. Use paired test-image resampling to describe uncertainty in mAP differences and keep the seed variability visible separately. Benchmark latency, FPS, parameter count and checkpoint size on the Qee110 machine, with the same images, batch, resolution and timed stages for every model.

## Smoke test and scheduling

Write timing runs to a separate output directory. Record the training and validation image counts, batch, image size, workers, seed, GPU and runtime. Share the measured one-epoch time with the group. Use the full training and validation splits for the scheduling estimate.

The original RTX 2050 small-sample probe uses `configs/smoke/yolo11s.yaml`. This config keeps mosaic active for the single epoch to match the opening epoch of formal training. Put the official YOLO11s checkpoint at `data/smoke/yolo11s.pt`. Run from the repository root and follow the two install commands at the top of `requirements.txt` for the CUDA 12.6 wheels. The small-sample timings from 8 December used the earlier stack. The full-split timing in the budget section uses the pinned stack. [Official checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt).

```text
python src/data/download_uvh26_subset.py --out data/smoke/uvh26 --n-train 128 --n-val 32
python src/data/make_camera_splits.py --root data/smoke/uvh26
python src/data/coco_to_yolo.py --root data/smoke/uvh26
python src/train.py --config configs/smoke/yolo11s.yaml --seed 0
python src/train.py --config configs/smoke/yolo11s_batch16.yaml --seed 0
python src/train.py --config configs/smoke/yolo11s_st.yaml --seed 0
python src/evaluate.py --run results/smoke/yolo11s_st_seed0 --data data/smoke/uvh26/yolo_MV/data.yaml
```

Read the first `time` value in `results/smoke/yolo11s_seed0/results.csv` for the epoch timing, `env.json` for the runtime, and `data/smoke/splits/camera_group_report.json` for the actual split counts.

Budget for the slowest machine and each owner's total runs, including validation, test evaluation and artifact export. Reuse the E1 MV runs in E3 and E4. Record the agreed values here and apply them to all training configurations before formal runs start.

| Machine | Configuration | One-epoch time |
| --- | --- | --- |
| Qee110 | YOLO11s on RTX 2050, batch 4 | **191.135 s** including validation, full frozen split, measured on 9 December |
| Zikri809 | RT-DETR-l on RTX 4050, batch 4 | **174.8 s** including validation, full frozen split with the updated rates |
| Naszrul-NZL | YOLO11n on RTX 4050, batch 4 | **70.4 s** including validation, full frozen split, measured on 11 December (`results/E4_first_run/yolo11n_seed0_dryrun/results.csv`) |

The earlier RTX 2050 probe used 102 training and 32 validation images from the smoke subset, MV labels, 640 px, batch 4, seed 0, AMP, and 0 data-loader workers. It ran with PyTorch 2.10.0+cu128, CUDA 12.8, NVIDIA driver 610.62 and Ultralytics 8.4.230. It took 23.19 s, recorded in the epoch 1 `time` value in `results/smoke/yolo11s_seed0/results.csv`. [Timing posted to issue #13](https://github.com/Zikri809/PR-DA-Project/issues/13#issuecomment-7513023663).

A second run used the same setup with batch size **16** and completed its epoch in **23.33 s**, including validation. The training log reported 4.03 GB of reserved GPU memory, so confirm memory headroom on the frozen subset. The time is saved in `results/smoke/yolo11s_batch16_seed0/results.csv`.

The ST smoke checkpoint was evaluated on the same 26 MV test frames as the MV smoke checkpoint. Both evaluations exported byte-identical ground-truth files. This checked the E3 workflow on the smoke sample.

### Batch size: RT-DETR-l memory check

Zikri809 ran one epoch on 8 December on the RTX 4050 Laptop GPU (6 GB) with the pinned stack. The check used 32 generated 1280x720 images with 70 boxes each, an untrained model, 640 px, AMP and 0 workers. It measures memory only. It is not a timing for the budget and its scores mean nothing.

| Model | Batch | GPU memory reserved (training log) |
| --- | --- | --- |
| RT-DETR-l | 16 | 11.9 GB, exceeds the 6 GB GPU |
| RT-DETR-l | 8 | 6.34 GB, exceeds the 6 GB GPU |
| RT-DETR-l | 4 | 3.33 GB, within the 6 GB GPU |

The runs at 8 and 16 did not stop with an error. Windows moved the extra data into shared system memory, which is much slower.

All E1 to E4 configs use the agreed batch size of **4**.

The same epoch on the real frozen split (1,719 train, 800 val, MV labels, COCO weights, 4 workers) gives the same answer. The real images have about 12 boxes each, fewer than the generated ones.

| Batch | GPU memory reserved | Epoch time including validation | Config |
| --- | --- | --- | --- |
| 4 | 3.6 GB | 186.8 s | `configs/smoke/rtdetr-l.yaml` |
| 8 | 6.39 GB, exceeds the 6 GB GPU | 522.3 s | `configs/smoke/rtdetr-l_b8.yaml` |

These two runs used the earlier rates (`lr0` 0.001 and the default warm-up bias rate 0.1). Each run folder records them in `source_config.yaml`. The config files now hold the new rates.

Times are the `time` value in `results/smoke/<config name>_seed0/results.csv`. At batch 4 the validation losses in that file are `nan`. Cause: during training, Ultralytics runs validation in half precision. With that checkpoint, one of the 800 validation images (`839717.jpg`) overflows and gives `nan` outputs, which turns the average validation loss into `nan`. In full precision all batches are finite. `best.pt` is chosen by mAP, not by loss, and `src/evaluate.py` runs in full precision. Training validation mAP can miss the detections of that one image.

One more epoch with the new rates (`configs/smoke/rtdetr-l_lr1e-4.yaml`) had finite validation losses. Its mAP@0.5:0.95 after that epoch was 0.063, against 0.154 with the old rates. Its epoch time was 174.8 s. One epoch inside the warm-up does not show how either rate ends after 50 epochs, and it does not rule out `nan` in a later epoch. Check `results.csv` of the first formal RT-DETR run, and do not plot a validation loss curve that contains `nan`.

Using the 174.8 s epoch with the updated rates, three RT-DETR-l seeds at 50 epochs are estimated at about 7.3 hours, excluding held-out evaluation and export.

### Budget

On the frozen split, Qee110 measured 191.135 s for one YOLO11s epoch including validation on the RTX 2050. The run used MV labels, 640 px, batch 4, four workers, seed 0, the pinned CUDA 12.6 stack and the updated warm-up bias rate. Mosaic was kept active to match the first formal epoch. The estimate for six 50-epoch runs is **15.9 hours**, excluding held-out evaluation and export. The logged epoch completed with validation metrics. The process log ends during a separate checkpoint validation after the timed epoch. [Epoch CSV](../results/smoke/qee_full_mv_seed0_dryrun/results.csv) · [Environment](../results/smoke/qee_full_mv_seed0_dryrun/env.json) · [Issue #13 timing](https://github.com/Zikri809/PR-DA-Project/issues/13#issuecomment-7538808926).

```text
python src/train.py --config configs/smoke/qee_full_mv.yaml --seed 0 --epochs 1
```

## Report generation

After the freeze, use the paired runner for E1 and E3. It checks that the MV and ST conversions contain the same frozen split members and class IDs, then trains each configuration for seeds 0, 1 and 2. It scores both configurations against MV and ST test labels in separate output folders. E3 reuses the E1 MV checkpoints and test predictions. Use `--seed 0` to select one pair or repeat `--seed` for multiple pairs. Start only one runner at a time. On a retry, it reuses completed runs and resumes an interrupted run from `weights/last.pt` when the logged epochs, recorded inputs, and training environment match. If only the test split changed, it keeps the trained weights and runs the test evaluation again.

```text
python src/run_yolo_comparisons.py --preflight
python src/run_yolo_comparisons.py
```

Ultralytics restarts the `time` column in `results.csv` when training resumes. Use the durations from each training segment if reporting total training time.

Use validation to pick the checkpoint for each configuration before benchmarking. Run every model in the same benchmark invocation with one `--model LABEL ARCH CHECKPOINT` entry per model. Match labels to the comparison manifest. The timing includes preprocessing, inference and postprocessing of already decoded images. It uses synchronized wall time and includes a separate warm-up. Checkpoint sizes use decimal MB.

```text
python src/benchmark.py --images data/uvh26/yolo_MV/images/test --model "YOLO11s MV" yolo PATH_TO_YOLO_BEST_PT --model "RT-DETR-l MV" rtdetr PATH_TO_RTDETR_BEST_PT
python src/stats.py --manifest configs/report_runs.json
python src/make_tables.py
```

The manifest lists E1, E2, E3, E3_ST and E4 output directories relative to `results/`. For an interim report, use a copy of the manifest and list the completed comparisons and seeds. In E3 and E3_ST, use the same completed seeds for both label configurations. For E2, run `src/evaluate_e2.py` on the COCO weights and on each E1 YOLO11s checkpoint. Report the resulting sample counts. Each listed run needs ground truth, predictions and metrics at the fixed confidence and IoU thresholds. Re-run evaluation for older outputs missing those settings.

The report statistics compute overall COCO AP from the exported predictions with up to 100 detections per frame. They use percentile confidence intervals from paired draws with replacement, keeping the evaluated seeds fixed. Each draw takes whole camera-view groups, because images from one view are not independent. The interval covers test-set variability for those checkpoints, not variation from retraining. Precision, recall and F1 come from `src/evaluate.py` at the fixed threshold above. Per-class AP comes from Ultralytics. The size bins use COCO AP.

The two tuned rows of Table 4 come from `src/tune_threshold.py`. Run it once per E1 run with `--run results/E1/<run>`, then once with `--summary`. It needs `best.pt`, the validation images and the saved test predictions. The summary is `results/report/tuned_threshold_e1.csv`.

Use `results/report/exhibits.json` to select the files, captions and source paths from the current report generation run. The report reserves Tables 1–3 and Figures 1–4, including the app screenshot as Figure 4. The script defaults start after those, and both starting numbers are configurable. An interim run leaves the numbers for missing tables or figures reserved so captions still match when the remaining results are added.
