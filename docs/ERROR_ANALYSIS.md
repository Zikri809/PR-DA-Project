# Error analysis (EA, issue #10)

**Status: final.** Both E1 models are done: YOLO11s and RT-DETR-l, seeds 0 to 2 each. The background audit covers YOLO11s seed 0 and includes Qee110's second review.

All numbers below come from `results/error_analysis/`, written by `src/analysis/error_analysis.py` and `src/analysis/background_audit.py`. Quote those files, not this page, if they change.

## Method

- **Input.** The test predictions written by `src/evaluate.py`: 396 test images and 4,524 MV boxes, using the validation-selected checkpoint of each seed. The RT-DETR-l files match the SHA-256 in `artifacts_manifest.json`.
- **Operating point.** Confidence 0.25 and IoU 0.5, as in `metrics.json`.
- **Matching.** Matching is done per class, in the same way as COCOeval, so TP, FP and FN equal `operating_point` in each run's `metrics.json`. The script checks this and fails if they differ. They match for all six runs:

  | Run | TP / FP / FN |
  |---|---|
  | YOLO11s seeds 0, 1, 2 | 3660/1917/864, 3662/1910/862, 3653/1867/871 |
  | RT-DETR-l seeds 0, 1, 2 | 4144/4552/380, 4141/4902/383, 4165/4824/359 |

- **Error types.** Each false positive gets one type, following TIDE's definitions [Bolya et al., ECCV 2020], without TIDE's weighting by AP. The script checks the types in the order below. TIDE checks localisation first, so some boxes counted here as class errors are localisation errors in TIDE:
  - **class:** IoU ≥ 0.5 with a box of another class.
  - **duplicate:** IoU ≥ 0.5 with a box of its own class that a higher-scoring prediction already took.
  - **localisation:** 0.1 ≤ IoU < 0.5 with a box of its own class.
  - **class+localisation:** 0.1 ≤ IoU < 0.5 with a box of another class.
  - **background:** IoU < 0.1 with every box.

  Each missed box also gets one type:
  - **class:** a class error points at it.
  - **localisation:** a prediction of its class overlaps it, with 0.1 ≤ IoU < 0.5.
  - **missed:** no prediction of any class overlaps it with IoU ≥ 0.1.
- **Groupings.**
  - Object size uses the box width × height in pixels, with the COCO limits 32² and 96², the same as `src/evaluate.py` and `docs/DATASET.md`.
  - Scene density counts the ground-truth boxes in the image.
  - Frame condition (colour, greyscale night mode, broken) comes from `results/data_analysis/frame_quality.csv`.
- **Spread.** Values are the mean ± sample SD over the three seeds of each model (`results/error_analysis/aggregate/`). Per-seed files are in `results/error_analysis/<model>_seed<k>/`.

Reproduce, with the six `predictions.json` files downloaded from Drive into `results/E1/<model>_seed<k>/test/`:

```bash
python src/analysis/error_analysis.py --data data/uvh26/yolo_MV/data.yaml --pred yolo11s_seed0=results/E1/yolo11s_seed0/test/predictions.json --pred yolo11s_seed1=results/E1/yolo11s_seed1/test/predictions.json --pred yolo11s_seed2=results/E1/yolo11s_seed2/test/predictions.json --pred rtdetr-l_seed0=results/E1/rtdetr-l_seed0/test/predictions.json --pred rtdetr-l_seed1=results/E1/rtdetr-l_seed1/test/predictions.json --pred rtdetr-l_seed2=results/E1/rtdetr-l_seed2/test/predictions.json
```

```bash
python src/analysis/background_audit.py --data data/uvh26/yolo_MV/data.yaml --errors results/error_analysis/yolo11s_seed0/errors.json
```

## Results

### Summary

- **RT-DETR-l finds more vehicles, YOLO11s raises fewer false alarms.** RT-DETR-l misses 374 boxes per seed against 866 for YOLO11s, but makes 4,759 false positives against 1,898.
- **Half of RT-DETR-l's extra false positives are background.** Of the 2,861 extra false positives per seed, 1,473 (51%) are background and 799 (28%) are wrong class.
- **Wrong car body type is the main confusion for both models.** It is 59 to 64% of class errors in every run.
- **RT-DETR-l closes YOLO11s's gaps on small objects and night frames.** Small-box recall is 0.93 against 0.72, and greyscale recall 0.81 against 0.56. Its recall is nearly flat across sizes and conditions, but its precision is lower everywhere.

### What kind of errors

![Error types](../results/error_analysis/aggregate/error_types.png)

| Error | Type | YOLO11s boxes per seed | Share | RT-DETR-l boxes per seed | Share |
|---|---|---:|---:|---:|---:|
| FP | class | 882.7 ± 6.5 | 46.5% | 1682.0 ± 103.2 | 35.3% |
| FP | duplicate | 106.7 ± 11.6 | 5.6% | 154.3 ± 14.0 | 3.2% |
| FP | localisation | 182.7 ± 0.6 | 9.6% | 437.0 ± 16.5 | 9.2% |
| FP | class+localisation | 109.0 ± 8.9 | 5.7% | 396.3 ± 11.7 | 8.3% |
| FP | background | 617.0 ± 23.8 | 32.5% | 2089.7 ± 91.9 | 43.9% |
| FN | class | 386.0 ± 12.5 | 44.6% | 220.0 ± 7.0 | 58.9% |
| FN | localisation | 119.0 ± 10.5 | 13.8% | 60.0 ± 10.8 | 16.0% |
| FN | missed | 360.7 ± 14.8 | 41.7% | 94.0 ± 7.8 | 25.1% |

- **YOLO11s.** Wrong class is the largest error type for both false positives (46.5%) and missed boxes (44.6%).
- **RT-DETR-l.** Background is the largest false-positive type (43.9%), followed by wrong class (35.3%). Every false-positive type is larger than for YOLO11s.
- **Missed boxes.** RT-DETR-l misses fewer boxes of every type. Its boxes with no prediction near them fall from 360.7 to 94.0 per seed (74% fewer). What remains is mostly wrong class (58.9%).
- **Where the precision gap comes from.** RT-DETR-l makes 2,861 more false positives per seed: background +1,473 (51%), class +799 (28%), class+localisation +287 (10%), localisation +254 (9%) and duplicate +48 (2%). So most of the gap is boxes where the labels have no vehicle at all. Whether those boxes are unlabelled vehicles, as for YOLO11s (see the audit below), has not been checked for RT-DETR-l.

### Class confusions

| Ground truth | Predicted as | YOLO11s boxes per seed | RT-DETR-l boxes per seed |
|---|---|---:|---:|
| Hatchback | Sedan | 99.7 ± 6.1 | 205.0 ± 26.2 |
| Hatchback | SUV | 97.7 ± 11.2 | 153.3 ± 6.0 |
| Sedan | Hatchback | 97.7 ± 13.6 | 151.3 ± 10.6 |
| SUV | Hatchback | 52.7 ± 3.8 | 103.3 ± 11.7 |
| Sedan | SUV | 44.3 ± 3.2 | 47.3 ± 3.5 |
| Hatchback | MUV | 31.7 ± 8.5 | 72.0 ± 24.3 |
| SUV | MUV | 26.3 ± 3.5 | 60.7 ± 23.1 |
| LCV | Truck | 39.0 ± 2.6 | 56.7 ± 4.0 |
| Truck | LCV | 39.0 ± 2.6 | 66.7 ± 10.5 |

Full table: `results/error_analysis/aggregate/class_confusions.csv`.

- **Car body types.** Confusions among the four car body types (Hatchback, Sedan, SUV, MUV) are 61 to 64% of class errors for YOLO11s (550 of 883, 569 of 889 and 537 of 876) and 59 to 61% for RT-DETR-l (945 of 1,604, 1,100 of 1,799 and 971 of 1,643).
- **Heavier vehicles.** Confusions among LCV, Truck, Bus, Mini-bus, Tempo-traveller and Van are a further 17% (YOLO11s) and 17 to 18% (RT-DETR-l).
- **Bicycle and Two-wheeler.** These two are confused with each other 29 to 38 times per seed by YOLO11s and 33 to 53 times by RT-DETR-l.
- **Same pattern, larger counts.** RT-DETR-l confuses the same class pairs, roughly twice as often, because it makes more predictions at this threshold.

These classes differ by shape details rather than by size or layout, and the line between them is not sharp (e.g. a compact SUV and a hatchback look alike from above). The confusion may partly reflect ambiguous labels, not only model error. This analysis cannot separate the two.

### Per class

Precision / recall / F1, mean over three seeds. The SDs are in `per_class.csv`.

| Class | GT boxes | YOLO11s P / R / F1 | RT-DETR-l P / R / F1 | YOLO11s background FP | RT-DETR-l background FP |
|---|---:|---|---|---:|---:|
| Hatchback | 423 | 0.54 / 0.71 / 0.61 | 0.37 / 0.91 / 0.53 | 43.7 | 215.0 |
| Sedan | 223 | 0.46 / 0.63 / 0.53 | 0.29 / 0.85 / 0.43 | 21.0 | 115.3 |
| SUV | 194 | 0.37 / 0.65 / 0.47 | 0.27 / 0.84 / 0.40 | 22.0 | 119.0 |
| MUV | 79 | 0.30 / 0.49 / 0.37 | 0.20 / 0.84 / 0.32 | 6.3 | 60.7 |
| Bus | 94 | 0.65 / 0.61 / 0.62 | 0.54 / 0.84 / 0.66 | 8.0 | 24.7 |
| Truck | 181 | 0.52 / 0.67 / 0.58 | 0.38 / 0.80 / 0.51 | 25.3 | 92.0 |
| Three-wheeler | 762 | 0.81 / 0.88 / 0.84 | 0.61 / 0.94 / 0.74 | 74.3 | 266.7 |
| Two-wheeler | 2214 | 0.75 / 0.89 / 0.81 | 0.58 / 0.96 / 0.72 | 360.7 | 986.0 |
| LCV | 223 | 0.57 / 0.76 / 0.65 | 0.38 / 0.89 / 0.53 | 31.3 | 123.3 |
| Mini-bus | 12 | 0.30 / 0.31 / 0.30 | 0.11 / 0.58 / 0.19 | 0.3 | 5.0 |
| Tempo-traveller | 26 | 0.58 / 0.64 / 0.61 | 0.33 / 0.92 / 0.49 | 0.7 | 7.0 |
| Bicycle | 66 | 0.52 / 0.53 / 0.52 | 0.43 / 0.68 / 0.52 | 19.7 | 34.3 |
| Van | 23 | 0.25 / 0.46 / 0.32 | 0.14 / 0.67 / 0.22 | 3.7 | 22.3 |
| Others | 4 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.0 | 18.3 |

- **Recall and precision.** RT-DETR-l has higher recall and lower precision for every class except Others, which neither model detects.
- **F1 at confidence 0.25.** RT-DETR-l has the higher F1 only for Bus (0.66 against 0.62). Bicycle is equal (0.52). YOLO11s is higher for the other eleven classes with boxes found.
- **Best classes.** Three-wheeler and Two-wheeler, the two most frequent classes, have the highest F1 for both models.
- **Two-wheeler.** For YOLO11s, 155.7 of its 248.0 missed boxes per seed have no overlapping prediction at all, and 360.7 of its 649.7 false positives are background. RT-DETR-l cuts those missed boxes to 50.7, but has 986.0 background false positives for this class, 47% of all its background false positives.
- **Car body types.** For both models, most missed car boxes are class errors, not missed vehicles.
- **Rare classes.** Mini-bus (12 boxes), Van (23) and Others (4) are too rare in the test set for stable per-class numbers. The SD of YOLO11s Mini-bus recall is 0.13. RT-DETR-l predicts Others 18.3 times per seed on background, against 0 for YOLO11s.

### Object size, scene density and frame condition

![Recall by size, density and frame condition](../results/error_analysis/aggregate/recall_by_condition.png)

| Size | GT boxes | YOLO11s recall | RT-DETR-l recall | YOLO11s FP (by predicted size) | RT-DETR-l FP (by predicted size) |
|---|---:|---:|---:|---:|---:|
| small | 184 | 0.719 ± 0.019 | 0.928 ± 0.006 | 86.3 | 496.0 |
| medium | 2206 | 0.803 ± 0.003 | 0.916 ± 0.005 | 976.7 | 2763.3 |
| large | 2134 | 0.822 ± 0.003 | 0.918 ± 0.001 | 835.0 | 1500.0 |

| Density | Images | GT boxes | YOLO11s P / R / F1 | RT-DETR-l P / R / F1 |
|---|---:|---:|---|---|
| sparse (0-5) | 88 | 320 | 0.535 / 0.778 / 0.634 | 0.371 / 0.901 / 0.525 |
| medium (6-10) | 126 | 1002 | 0.644 / 0.800 / 0.713 | 0.440 / 0.911 / 0.593 |
| crowded (>10) | 182 | 3202 | 0.678 / 0.814 / 0.740 | 0.487 / 0.921 / 0.637 |

| Condition | Images | GT boxes | YOLO11s P / R / F1 | RT-DETR-l P / R / F1 |
|---|---:|---:|---|---|
| colour | 381 | 4452 | 0.661 / 0.812 / 0.729 | 0.467 / 0.919 / 0.620 |
| greyscale | 14 | 65 | 0.463 / 0.559 / 0.506 | 0.372 / 0.810 / 0.509 |
| broken | 1 | 7 | 0.752 / 0.857 / 0.799 | 0.604 / 1.000 / 0.752 |

SDs for the density and condition tables are in `scene_density.csv` and `frame_condition.csv`.

- **Object size.** YOLO11s finds small boxes less often (recall 0.72 against 0.80 to 0.82). RT-DETR-l does not have this gap (0.93, 0.92 and 0.92). It also predicts far more small false positives (496 against 86 per seed). Small boxes are only 4% of the test boxes, so they move the totals little.
- **Scene density.** Neither model does worse in crowded scenes. For both, precision is lowest in sparse scenes and highest in crowded ones, and recall changes little. One possible reason is the unlabelled vehicles described below, which would count as false positives in scenes with few labelled boxes. This has not been tested.
- **Frame condition.** On greyscale night-mode frames, YOLO11s recall drops to 0.56 against 0.81 in colour. RT-DETR-l keeps most of its recall (0.81 against 0.92), so the two models have about the same greyscale F1 (0.51). This rests on 14 images and 65 boxes, so it is a warning sign rather than a measured effect size. The single broken test frame (`838369`, 7 boxes) supports no conclusion.

### Are the background false positives really wrong?

The FP galleries show that many high-confidence background false positives are vehicles with no ground-truth box. To estimate how many, `background_audit.py` drew a fixed random sample (seed 0) of 60 of the 635 background false positives of YOLO11s seed 0. Each one was then checked by eye on `background_audit_sheet.jpg`. On that sheet the red box is the prediction and the green boxes are the ground truth.

| Verdict | Count | Share (95% Wilson interval) |
|---|---:|---:|
| Whole vehicle with no box (`unlabelled`) | 20 | 33% (23% to 46%) |
| Vehicle cut by the frame edge or mostly hidden (`partial`) | 26 | 43% (32% to 56%) |
| Part of a vehicle that has a box (`inside_gt`) | 2 | 3% (1% to 11%) |
| Not a vehicle (`not_vehicle`) | 8 | 13% (7% to 24%) |
| Cannot tell (`unclear`) | 4 | 7% (3% to 16%) |

- **46 of 60 predictions show vehicles without a matching annotation.** The reviewed sample includes 20 whole vehicles and 26 cut-off or mostly hidden vehicles.
- **Missing labels can lower measured precision.** Both models were evaluated on the same majority-vote annotations. This audit does not estimate the amount of precision bias for either model.
- **The effect on the comparison is not known yet.** Both models are scored on the same labels, but background false positives are 44% of RT-DETR-l's false positives against 33% for YOLO11s. If RT-DETR-l's background false positives are also mostly unlabelled vehicles, its precision is underestimated more than YOLO11s's, and the precision gap between the models is smaller than measured. The audit covers YOLO11s only, so this is not shown. A second sample from `results/error_analysis/rtdetr-l_seed0/errors.json` would answer it.
- **Second review.** Qee110 rechecked all 60 crops against `background_audit_sheet.jpg` and revised nine verdicts. Samples 4, 27, 38, 43, 58 and 59 show clipped or mostly hidden vehicles. Samples 8 and 33 show pedestrians. The object in sample 22 is too blurred and obscured to identify confidently.

### Galleries

- `results/error_analysis/<run>/false_positive_gallery.jpg`: the six highest-scoring false positives of each type (at most one per image).
- `results/error_analysis/<run>/false_negative_gallery.jpg`: the six largest missed boxes of each type.
- `results/error_analysis/<run>/error_examples.jpg`: three tiles for four of these types, for the report.

Selection is deterministic, so the galleries show the clearest cases, not typical ones.

Things visible in the galleries:
- Mini-bus labelled boxes predicted as Bus (both models).
- An excavator labelled Others predicted as Bus.
- Bus roofs seen from directly above, close to the camera, missed entirely.
- In the RT-DETR-l seed 0 background row, five of the six highest-scoring false positives show a vehicle with no ground-truth box, several of them cut by the image edge. The galleries show the highest scores, not a random sample, so this does not estimate a share.

## Limitations of this analysis

- One operating point (confidence 0.25, IoU 0.5). Error shares change with the threshold. RT-DETR-l in particular may trade recall for precision at a higher threshold, which this analysis does not test.
- The error types follow TIDE's definitions but not its AP-weighted reporting, so they count boxes and do not show how much each error type costs in mAP.
- Test-set groups such as greyscale frames (14 images), small objects (184 boxes) and rare classes are small, so their numbers are uncertain.
- The labels themselves contain errors (see the audit), so part of what is counted as model error is annotation error.

## Task status

- [x] Add RT-DETR-l seeds 0 to 2 and compare the two models.
- [x] Qee110 rechecked all 60 verdicts in `background_audit.csv`.
- [x] The Error Analysis and Limitations sections of the report are written from this page (see [REPORT_DATASET_DISCUSSION.md](REPORT_DATASET_DISCUSSION.md)).

Not done: an audit of RT-DETR-l background false positives. It was optional, and the report names this limit.
