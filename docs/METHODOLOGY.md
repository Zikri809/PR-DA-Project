# Methodology draft

Prepared for issue #5. This is the source text for the Methodology section of the Google Doc. Every number comes from a file in this repository, and the file is named next to it. The text is now in the Google Doc. The section "Checks" at the end records what was checked before that.

Table and figure numbers here (Figure M1, Table M1, and so on) are local to this file. Renumber them when the text goes into the report, because `src/make_tables.py` numbers the result exhibits after the report's own tables and figures (see [EXPERIMENTS.md](EXPERIMENTS.md), "Report generation").

## 1. Overview

Figure M1 shows the method. We take a fixed subset of UVH-26, split it by camera view so that no camera view is in more than one partition, fine-tune COCO-pretrained detectors with three seeds, and score every model on one held-out test set. Then we compute statistics across seeds and camera views, measure speed on one reference machine, analyse the errors and serve the models in a Gradio application. Each box in the figure names the script that does the step.

![Figure M1. Method pipeline, from the dataset subset to the report and the application.](images/report/pipeline.png)

Figure M1. Method pipeline. Built by `python src/make_pipeline_figure.py`.

## 2. Dataset and preprocessing

The dataset is UVH-26 [D1], released by the Indian Institute of Science under the CC BY 4.0 license. It contains 26,646 frames at 1920x1080 from about 2,800 Safe City CCTV cameras in Bengaluru, with 14 vehicle classes. Annotators corrected boxes proposed by a fine-tuned RT-DETR-X, and the box coordinates are averaged over the annotators [D1]. The two label sets differ in how they choose the class of a box: MV (majority vote) and ST (STAPLE consensus). The full description, with class counts, box sizes and frame quality, is in [DATASET.md](DATASET.md).

We use a subset of 3,000 images from the official train split (the train pool) and 800 images from the official val split, drawn with seed 42 by `src/data/download_uvh26_subset.py`. Each image is resized so that its longest side is 1280 px (1280x720), and its boxes are scaled by the same factor. The images are stored as JPEG at quality 90. `src/data/coco_to_yolo.py` converts the MV and ST COCO labels to YOLO label files. It drops crowd boxes and boxes with no width or height. The subset has none of these.

During training and test the detectors take 640 px input. The Ultralytics data loader resizes each image to that size and keeps its aspect ratio.

## 3. Leakage control and data split

UVH-26 gives no camera IDs, and one fixed camera produces many frames of the same view. If one view is in both the training and the test data, the test scores are too high. We therefore group images by camera view and keep each group in one partition (`src/data/make_camera_splits.py`).

- Two images show the same view when ORB keypoint matching gives a RANSAC homography with at least 10 inliers. The candidate pairs are the 40 nearest thumbnail neighbours of each image plus dHash matches.
- Val stays the official val split. 851 train-pool images show a view that is also in official val, so they are removed.
- Test comes from the train pool. After the split, every test image was compared with every train and val image (`src/data/audit_test_leakage.py`, 1,083,170 pairs). A check by eye confirmed the true matches, and 34 test images were removed. The verdicts are in `data/splits/test_leak_review.csv`.

Table M1 gives the result. The split lists are committed in `data/splits/` and are frozen for all experiments. [SPLITS.md](SPLITS.md) has the method in full.

Table M1. Partitions of the 3,800-image subset (source: `results/data_analysis/reconciliation.json`, `results/data_analysis/split_summary.csv`).

| Partition | Source | Images | MV boxes | ST boxes |
| --- | --- | --- | --- | --- |
| Train | Official train pool | 1,719 | 20,507 | 21,853 |
| Val | Official val | 800 | 9,735 | 10,413 |
| Test | Official train pool | 396 | 4,524 | 4,839 |
| Removed, same view as official val | Official train pool | 851 | | |
| Removed, same camera as train or val (test audit) | Official train pool | 34 | | |

## 4. Detection models

We compare two families of real-time detectors. Both come from Ultralytics 8.4.163 with COCO-pretrained weights, so data loading, augmentation and metrics are the same for all models.

- **YOLO11s** is a one-stage CNN detector [T7]. It predicts boxes on several feature scales and removes duplicate boxes with non-maximum suppression (NMS).
- **RT-DETR-l** is a real-time transformer detector [T2]. It uses an HGNetv2 backbone, a hybrid encoder and query selection, and it predicts a set of boxes without NMS. The first preprint reports 32 million parameters for this model [T5]. The reasons for this choice are in [TRANSFORMER_LITERATURE.md](TRANSFORMER_LITERATURE.md).
- **YOLO11n** is the smaller YOLO11 model [T7]. E4 uses it to measure the trade-off between accuracy and speed.
- **YOLO11s with COCO weights only** is the E2 baseline. It is not fine-tuned.

The parameter counts and checkpoint sizes of our fine-tuned models come from `src/benchmark.py` (section 8), not from the papers.

## 5. Training

`src/train.py` fine-tunes each model from its COCO weights. It reads one config file per configuration (`configs/E1/`, `configs/E3/`, `configs/E4/`) and saves `config.yaml`, `env.json` and all Ultralytics outputs in `results/<experiment>/<config>_seed<k>/`. Table M2 lists the settings. They come from the `args.yaml` file that Ultralytics writes for each run. The YOLO11s and RT-DETR-l runs of E1 differ only in the model and the learning rate.

Table M2. Training settings (source: `results/E1/rtdetr-l_seed0/args.yaml` and the YOLO11s `args.yaml`).

| Setting | Value |
| --- | --- |
| Input size | 640 px |
| Epochs | 50 |
| Batch size | 4 |
| Optimizer | AdamW, momentum (beta1) 0.937, weight decay 0.0005 |
| Initial learning rate | 0.001 for YOLO11s and YOLO11n, 0.0001 for RT-DETR-l |
| Learning-rate schedule | Linear decay to 0.01 of the initial rate |
| Warm-up | 3 epochs, warm-up bias learning rate 0.0 |
| Augmentation | Mosaic 1.0 (off for the last 10 epochs), horizontal flip 0.5, translate 0.1, scale 0.5, HSV 0.015 / 0.7 / 0.4, no mixup, no rotation |
| Mixed precision | On (AMP) |
| Early stopping | Patience 100, so it does not stop a 50-epoch run |
| Seeds | 0, 1 and 2 |
| Data loader workers | 4 |

Three settings need a reason:

- **Batch size 4.** RT-DETR-l needs more than the 6 GB of GPU memory on the training laptop at batch 8 (6.39 GB reserved in the smoke test, see [EXPERIMENTS.md](EXPERIMENTS.md)). All models use batch 4, so the comparison is fair.
- **Learning rate.** RT-DETR-l uses 0.0001, the rate its authors use [T2]. The YOLO models use 0.001. This is the only setting that differs between the E1 models.
- **Warm-up bias learning rate 0.0.** Ultralytics sets it to 0 only when the optimizer is `auto`. With a named optimizer it keeps 0.1, which is too high for AdamW.

**Checkpoint selection.** Ultralytics validates on the val split after each epoch and keeps the checkpoint with the highest val mAP@0.5:0.95 as `best.pt`. Its fitness weights are 0 for precision, recall and mAP@0.5, and 1 for mAP@0.5:0.95. The test split is not used until this choice is made.

**Determinism.** `src/train.py` seeds Python, NumPy and PyTorch and passes `deterministic=True` to Ultralytics. Ultralytics only warns when an operation is not deterministic, and the `grid_sample` operation in RT-DETR is one of them. Runs with the same seed can therefore differ a little. The three seeds show this variation.

The E1 YOLO11s seed 1 run was interrupted and resumed from `weights/last.pt` at epoch 40. Its `args.yaml` names `last.pt` as the model, and `results.csv` has epochs 1 to 50 with no repeats. The `time` column restarts at the resume (3559.94 s at epoch 39 and 239.33 s at epoch 40), so it is not the total training time of that run. Do not use it for cost figures.

Table M3 gives the machines. All have the same pinned stack from `requirements.txt`.

Table M3. Training machines (source: `env.json` in each run folder).

| Runs | GPU | Driver | CUDA | PyTorch | Ultralytics | Python | OS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 RT-DETR-l (seeds 0 to 2), E1 YOLO11s (seed 2), E3 YOLO11s ST (seeds 1 and 2) and E4 YOLO11n (seeds 0 to 2) | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB) | 621.14 | 12.6 | 2.14.0+cu126 | 8.4.163 | 3.13.2 | Windows 11 |
| E1 YOLO11s (seeds 0 and 1) and E3 YOLO11s ST (seed 0) | NVIDIA GeForce RTX 2050 | 610.62 | 12.6 | 2.14.0+cu126 | 8.4.163 | 3.14.6 | Windows 11 |

The seeds of E1 YOLO11s and of E3 were trained on two laptops. All other training settings are the same in their `args.yaml` files. The seed spread of these models can therefore include a small effect of the machine. In E3, the MV and ST runs of seeds 0 and 2 share a machine, and those of seed 1 do not. E2 needs no training. The fine-tuned models and the COCO weights were scored on the first laptop in Table M3, and the COCO scores were identical to those from another group member's RTX 4050 laptop.

E4 was trained twice with the same config, split and seeds. The report uses the runs on the first laptop in Table M3, because the weights and predictions of the first set were not available for the benchmark and the statistics. The first set ran on the other RTX 4050 laptop (driver 581.86, Python 3.14.8) and is kept in `results/E4_first_run/`. The two sets agree closely. The Ultralytics validator gives mAP@0.5:0.95 of 0.397 ± 0.003 for the first set and 0.400 ± 0.005 for the second set.

## 6. Experiments

Table M4 lists the experiments. All of them use the frozen split of section 3 and the settings of Table M2.

Table M4. Experiments (source: [EXPERIMENTS.md](EXPERIMENTS.md), `configs/report_runs.json`).

| ID | Question | Models | Test labels |
| --- | --- | --- | --- |
| E1 | How do a one-stage CNN detector and a transformer detector compare? | YOLO11s and RT-DETR-l, fine-tuned on MV, seeds 0 to 2 | MV, all 14 classes |
| E2 | What does fine-tuning on UVH-26 add? | YOLO11s with COCO weights only, and the E1 YOLO11s models | MV, mapped to 5 shared classes (Table M5) |
| E3 | Does the label consensus method change the results? | YOLO11s fine-tuned on MV (from E1) and on ST, paired by seed | MV and ST, each model scored on both |
| E4 | How much accuracy does the smaller model give up? | YOLO11n and the E1 YOLO11s, fine-tuned on MV | MV, all 14 classes |
| EA | Which classes, object sizes and scenes cause the most errors? | The E1 models | MV |

In E3 each model is scored on both label sets, because each label set can favour the model that was trained on it.

E2 needs a class map, because COCO has no UVH-26 classes. Table M5 gives the map from `src/evaluate_e2.py`. The ground truth and the predictions of every model are mapped to the five shared classes. NMS runs again after the mapping (IoU 0.7), so that one vehicle predicted as two classes that merge (for example Sedan and SUV) counts once. Four UVH-26 classes have no clear COCO class. Their ground-truth boxes become ignore regions, so a detection on such a vehicle is neither a true positive nor a false positive.

Table M5. Class map for E2 (source: `src/evaluate_e2.py`).

| Shared class | COCO class | UVH-26 classes |
| --- | --- | --- |
| car | car | Hatchback, Sedan, SUV, MUV |
| bus | bus | Bus, Mini-bus |
| truck | truck | Truck, LCV |
| motorcycle | motorcycle | Two-wheeler |
| bicycle | bicycle | Bicycle |
| Left out | | Three-wheeler, Tempo-traveller, Van, Others |

## 7. Evaluation metrics

`src/evaluate.py` loads `best.pt` and scores it on the 396 test images in full precision. It saves the predictions, the ground truth, the metrics and the Ultralytics plots (precision-recall curves and confusion matrices) in the run folder.

A predicted box matches a ground-truth box of the same class when their intersection over union (IoU) is high enough:

IoU = area(B_p ∩ B_g) / area(B_p ∪ B_g)  (1)

where B_p is the predicted box and B_g is the ground-truth box. Each ground-truth box can match one predicted box at most. pycocotools, which gives every metric of the report except AP per class, matches the predictions in order of confidence, highest first. A matched prediction is a true positive (TP). A prediction with no match is a false positive (FP). A ground-truth box with no match is a false negative (FN). Then:

P = TP / (TP + FP)  (2)

R = TP / (TP + FN)  (3)

F1 = 2 × P × R / (P + R)  (4)

where P is precision, R is recall and F1 is their harmonic mean.

Average precision (AP) summarises the whole precision-recall curve of one class:

AP_c,t = ∫₀¹ p_c,t(r) dr  (5)

where p_c,t(r) is the precision of class c at recall r and IoU threshold t, made monotone (each point takes the highest precision at the same or a higher recall). The integral is computed at 101 recall points, as in COCO. The mean average precision is

mAP = (1 / (|C| × |T|)) × Σ_c∈C Σ_t∈T AP_c,t  (6)

where C is the set of classes and T is the set of IoU thresholds. For mAP@0.5:0.95, T = {0.50, 0.55, ..., 0.95}. For mAP@0.5, T = {0.5}.

The report uses these measures:

- **mAP@0.5:0.95 and mAP@0.5** over all classes. `src/stats.py` computes them with pycocotools from the saved test predictions, with at most 100 detections per image. The same code gives the confidence intervals of section 8, so each value and its interval agree. mAP@0.5:0.95 is the main metric, because it rewards accurate box positions. `metrics.json` also stores the mAP of the Ultralytics validator (keys `mAP50` and `mAP50_95`). Those values use a different matching and AP integration, so they can differ a little from the report values. They are for checking only.
- **Precision, recall and F1** at one operating point: confidence 0.25 and IoU 0.5. They count every box of every class together (micro average), using COCO matching (pycocotools). The same threshold is the default of the Gradio app. `metrics.json` also stores Ultralytics' class-averaged precision, recall and F1 at the confidence with the best F1 (keys `ultralytics_*`). The report does not use those keys, because their threshold changes from model to model.
- **Tuned threshold (E1 only).** A fixed confidence does not treat two models equally, because their scores have different scales. `src/tune_threshold.py` takes, for each run, the confidence from 0.10 to 0.90 in steps of 0.05 with the highest micro F1 on the validation set, and scores the saved test predictions once at that value.
- **AP per class**, from the Ultralytics validator, with the number of test boxes of each class next to it, because some classes have very few test boxes.
- **AP by object size**, from pycocotools with the COCO limits: small below 32² px, medium from 32² to 96² px, large from 96² px. The box area is width × height in pixels on the 1280x720 images, not on the 640 px model input.
- **Confusion matrix**, from the Ultralytics validator at confidence 0.25, for seed 0 of each E1 model. It matches boxes at IoU 0.45 without regard to class, and each box is used once. Every prediction that is left over counts as background, including duplicates and poorly placed boxes. Its background counts are therefore higher than those of the error analysis (section 9), and the two must not be compared.

## 8. Statistical analysis and speed

**Seeds.** For each configuration the report gives the mean and the sample standard deviation over the seeds that finished, and states the number of seeds.

**Confidence intervals.** `src/stats.py` gives intervals for mAP@0.5 and mAP@0.5:0.95, computed as in section 7. It draws 1,000 bootstrap samples of the test set with seed 42. Each draw takes whole camera-view groups with replacement, because the images of one view are not independent. The draws are paired: every model is scored on the same draw, so the interval of a difference between two models comes from the same images. The 95% interval runs from the 2.5th to the 97.5th percentile. It covers the variation from the test images for the trained checkpoints, not the variation from training again. The seed standard deviation shows that second source.

**Speed.** `src/benchmark.py` measures every model in one run on one reference machine (Zikri809's laptop with an RTX 4050, the first row of Table M3). It takes 100 test images spaced evenly through the sorted test list and decodes them before timing. It runs 10 warm-up batches, then times each batch with synchronised wall-clock time at batch size 1, 640 px, FP32, confidence 0.25 and at most 300 detections. The time covers preprocessing, inference and postprocessing (NMS for YOLO). The script records the mean latency per image, FPS, the 50th and 95th percentile batch latency, the parameter count, the checkpoint size in decimal MB and a SHA-256 hash of each checkpoint and image. One checkpoint stands for each configuration, because the seeds share one architecture. It is seed 0, except for YOLO11s ST, which uses seed 1. The report uses the first complete run. Two repeat runs on 13 Dec, with the same checkpoints and images, gave a mean latency 0.8% to 4.8% above it. They are saved in `results/benchmark_repeats/`.

## 9. Error analysis

`src/analysis/error_analysis.py` applies the operating point of section 7 (confidence 0.25, IoU 0.5) to the saved test predictions of the E1 models. It matches boxes per class as COCOeval does, so its TP, FP and FN equal `operating_point` in `metrics.json` (the script checks this). It then gives each false positive one error type (class, duplicate, localisation, class and localisation, or background) and each missed box one type (class, localisation or missed). The types follow TIDE's definitions, but the script checks class and duplicate before localisation. It reports results per class, per object size, per scene density and per frame condition, a class confusion table, galleries of false positives and false negatives, and the mean and SD over seeds. `src/analysis/background_audit.py` draws a fixed random sample of background false positives, which a person checks by eye for missing labels. Results and details: `docs/ERROR_ANALYSIS.md`.

## 10. Application

`app.py` is a Gradio application. The user uploads an image or a video of at most 30 s and 100 MB, chooses a model and sets a confidence threshold (default 0.25). The application shows the annotated image or video, the count per vehicle class, a table of every detection with its confidence and box, and the inference time. It gives a clear message for an unsupported file type, an empty or corrupt file, missing or unreadable weights, a video that is too long or too large, and an input with no detections. The steps to run it are in the root `README.md`.

## 11. Reproducibility

- The dependencies are pinned in `requirements.txt`, and every run saves `env.json` with the GPU, driver, CUDA, PyTorch, Ultralytics and Python versions.
- Every run saves the config it used (`config.yaml`, `source_config.yaml`) and the full Ultralytics arguments (`args.yaml`).
- The subset is fixed by `data/uvh26/subset_manifest.json` and the Hugging Face revision in [DATASET.md](DATASET.md). The split lists are committed and frozen.
- Seeds are fixed for the subset (42), the split (42), training (0, 1, 2), the bootstrap (42) and the sample figure (0).
- Every table and plot in the report comes from `results/` through `src/stats.py` and `src/make_tables.py`. Weights, datasets and videos are not in git. The weights are on the group's shared Drive.

## Checks

1. **YOLO11s machine.** Done. Table M3 matches the `env.json` of every E1 and E3 run. The YOLO11s `args.yaml` files differ from the RT-DETR-l ones only in the model, the learning rate, the path keys and, for seed 1, `resume`.
2. **E2 and E4.** Done. The E2 scores are in `results/E2/` and the E4 runs are in `results/E4/`.
3. **Speed.** Done. The results are in `results/benchmark/summary.json`.
4. **COCO metric reference.** Equations 5 and 6 follow the COCO evaluation. The report cites [D2] (its reference [18]) for the COCO weights and gives no separate source for the two equations. Its title, authors, venue and pages were checked against the Crossref record of its DOI. Someone in the group should still open the paper. The AP over IoU 0.50:0.95 and the size limits may be defined on the COCO evaluation page or in pycocotools and not in the 2014 paper. If so, Equations 5 and 6 need another source.
5. **Which mAP to quote.** Done for all experiments. Quote the `src/stats.py` values in `results/report/`, not the Ultralytics validator values in `metrics.json`. For E1 RT-DETR-l, the report value of mAP@0.5:0.95 is 51.74 ± 0.95% and the validator value is 0.518 ± 0.010.
6. **Numbering.** Done. The report uses its own numbers, and this file keeps the local ones.

## References used here

The numbers in brackets point to the files where the full IEEE reference is.

- [D1] UVH-26: reference [1] in [DATASET.md](DATASET.md).
- [T2] RT-DETR (CVPR 2024): reference [2] in [TRANSFORMER_LITERATURE.md](TRANSFORMER_LITERATURE.md).
- [T5] RT-DETR preprint: reference [5] in [TRANSFORMER_LITERATURE.md](TRANSFORMER_LITERATURE.md).
- [T7] Ultralytics YOLO11: reference [7] in [TRANSFORMER_LITERATURE.md](TRANSFORMER_LITERATURE.md).
- [D2] T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in *Computer Vision – ECCV 2014*, 2014, pp. 740–755, doi: 10.1007/978-3-319-10602-1_48.
