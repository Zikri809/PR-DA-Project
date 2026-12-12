# Error analysis (EA, issue #10)

**Status: draft.** YOLO11s (E1, seeds 0 to 2) is done. RT-DETR-l will be added when its `test/predictions.json` files are on the shared Drive. The script and every table are already set up for a second model.

All numbers below come from `results/error_analysis/`, written by `src/analysis/error_analysis.py` and `src/analysis/background_audit.py`. Quote those files, not this page, if they change.

## Method

- **Input.** The test predictions written by `src/evaluate.py`: 396 test images and 4,524 MV boxes, using the validation-selected checkpoint of each seed.
- **Operating point.** Confidence 0.25 and IoU 0.5, as in `metrics.json`.
- **Matching.** Matching is done per class, in the same way as COCOeval, so TP, FP and FN equal `operating_point` in each run's `metrics.json`. The script checks this and fails if they differ. For YOLO11s they match for all three seeds: 3660/1917/864, 3662/1910/862 and 3653/1867/871.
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
- **Spread.** Values are the mean ± sample SD over the three seeds (`results/error_analysis/aggregate/`). Per-seed files are in `results/error_analysis/yolo11s_seed<k>/`.

Reproduce, with the three `predictions.json` files downloaded from Drive into `results/E1/yolo11s_seed<k>/test/`:

```bash
python src/analysis/error_analysis.py --data data/uvh26/yolo_MV/data.yaml --pred yolo11s_seed0=results/E1/yolo11s_seed0/test/predictions.json --pred yolo11s_seed1=results/E1/yolo11s_seed1/test/predictions.json --pred yolo11s_seed2=results/E1/yolo11s_seed2/test/predictions.json
```

```bash
python src/analysis/background_audit.py --data data/uvh26/yolo_MV/data.yaml --errors results/error_analysis/yolo11s_seed0/errors.json
```

To add RT-DETR-l, put `--pred rtdetr-l_seed<k>=...` for each seed in the same command. The aggregate tables and figures then show both models.

## Results for YOLO11s

### What kind of errors

![Error types](../results/error_analysis/aggregate/error_types.png)

| Error | Type | Boxes per seed | Share |
|---|---|---:|---:|
| FP | class | 882.7 ± 6.5 | 46.5% |
| FP | duplicate | 106.7 ± 11.6 | 5.6% |
| FP | localisation | 182.7 ± 0.6 | 9.6% |
| FP | class+localisation | 109.0 ± 8.9 | 5.7% |
| FP | background | 617.0 ± 23.8 | 32.5% |
| FN | class | 386.0 ± 12.5 | 44.6% |
| FN | localisation | 119.0 ± 10.5 | 13.8% |
| FN | missed | 360.7 ± 14.8 | 41.7% |

Wrong class is the largest error type for both false positives (46.5%) and missed boxes (44.6%). Localisation errors (with or without a class error) and duplicates are smaller: together 21% of false positives, and localisation is 14% of missed boxes.

### Class confusions

| Ground truth | Predicted as | Boxes per seed |
|---|---|---:|
| Hatchback | Sedan | 99.7 ± 6.1 |
| Hatchback | SUV | 97.7 ± 11.2 |
| Sedan | Hatchback | 97.7 ± 13.6 |
| SUV | Hatchback | 52.7 ± 3.8 |
| Sedan | SUV | 44.3 ± 3.2 |
| LCV | Truck | 39.0 ± 2.6 |
| Truck | LCV | 39.0 ± 2.6 |
| Hatchback | MUV | 31.7 ± 8.5 |
| MUV | SUV | 30.7 ± 2.3 |
| SUV | MUV | 26.3 ± 3.5 |

Full table: `results/error_analysis/aggregate/class_confusions.csv`.

- **Car body types.** Confusions among the four car body types (Hatchback, Sedan, SUV, MUV) are 550 of 883, 569 of 889 and 537 of 876 class errors in seeds 0, 1 and 2. That is 61 to 64%.
- **Heavier vehicles.** LCV, Truck, Bus, Mini-bus, Tempo-traveller and Van account for a further 17%.
- **Bicycle and Two-wheeler.** These two are confused with each other 29 to 38 times per seed.

These classes differ by shape details rather than by size or layout, and the line between them is not sharp (e.g. a compact SUV and a hatchback look alike from above). The confusion may partly reflect ambiguous labels, not only model error. This analysis cannot separate the two.

### Per class

| Class | GT boxes | Precision | Recall | F1 | FN: missed | FN: class |
|---|---:|---:|---:|---:|---:|---:|
| Hatchback | 423 | 0.54 ± 0.01 | 0.71 ± 0.02 | 0.61 ± 0.00 | 33.3 | 84.0 |
| Sedan | 223 | 0.46 ± 0.01 | 0.63 ± 0.06 | 0.53 ± 0.02 | 16.0 | 66.7 |
| SUV | 194 | 0.37 ± 0.01 | 0.65 ± 0.04 | 0.47 ± 0.01 | 15.7 | 46.7 |
| MUV | 79 | 0.30 ± 0.02 | 0.49 ± 0.05 | 0.37 ± 0.02 | 8.0 | 32.3 |
| Bus | 94 | 0.65 ± 0.05 | 0.61 ± 0.05 | 0.62 ± 0.02 | 15.3 | 19.3 |
| Truck | 181 | 0.52 ± 0.02 | 0.67 ± 0.01 | 0.58 ± 0.02 | 26.7 | 28.7 |
| Three-wheeler | 762 | 0.81 ± 0.00 | 0.88 ± 0.01 | 0.84 ± 0.00 | 45.0 | 33.7 |
| Two-wheeler | 2214 | 0.75 ± 0.00 | 0.89 ± 0.00 | 0.81 ± 0.00 | 155.7 | 6.0 |
| LCV | 223 | 0.57 ± 0.02 | 0.76 ± 0.04 | 0.65 ± 0.02 | 22.7 | 25.7 |
| Mini-bus | 12 | 0.30 ± 0.04 | 0.31 ± 0.13 | 0.30 ± 0.09 | 1.3 | 7.0 |
| Tempo-traveller | 26 | 0.58 ± 0.02 | 0.64 ± 0.06 | 0.61 ± 0.04 | 1.3 | 8.0 |
| Bicycle | 66 | 0.52 ± 0.06 | 0.53 ± 0.02 | 0.52 ± 0.02 | 16.0 | 15.3 |
| Van | 23 | 0.25 ± 0.01 | 0.46 ± 0.03 | 0.32 ± 0.01 | 2.7 | 9.7 |
| Others | 4 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.0 | 3.0 |

- **Best classes.** Three-wheeler and Two-wheeler, the two most frequent classes, have the highest F1 (0.84 and 0.81).
- **Car body types.** For the four car body types, most missed boxes are class errors, not missed vehicles.
- **Two-wheeler.** The pattern is reversed: 155.7 of its 248.0 missed boxes per seed have no overlapping prediction at all. Also, 360.7 of its 649.7 false positives are background (`per_class.csv`).
- **Rare classes.** Mini-bus (12 boxes), Van (23) and Others (4) are too rare in the test set for stable per-class numbers. The SD of Mini-bus recall is 0.13.

### Object size, scene density and frame condition

![Recall by size, density and frame condition](../results/error_analysis/aggregate/recall_by_condition.png)

| Size | GT boxes | Recall |
|---|---:|---:|
| small | 184 | 0.719 ± 0.019 |
| medium | 2206 | 0.803 ± 0.003 |
| large | 2134 | 0.822 ± 0.003 |

| Density | Images | GT boxes | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| sparse (0-5) | 88 | 320 | 0.535 ± 0.017 | 0.778 ± 0.014 | 0.634 ± 0.016 |
| medium (6-10) | 126 | 1002 | 0.644 ± 0.015 | 0.800 ± 0.005 | 0.713 ± 0.008 |
| crowded (>10) | 182 | 3202 | 0.678 ± 0.001 | 0.814 ± 0.003 | 0.740 ± 0.002 |

| Condition | Images | GT boxes | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| colour | 381 | 4452 | 0.661 ± 0.004 | 0.812 ± 0.000 | 0.729 ± 0.002 |
| greyscale | 14 | 65 | 0.463 ± 0.039 | 0.559 ± 0.064 | 0.506 ± 0.049 |
| broken | 1 | 7 | 0.752 ± 0.109 | 0.857 ± 0.143 | 0.799 ± 0.117 |

- **Object size.** Small boxes are found less often (recall 0.72 against 0.80 to 0.82). They are only 4% of the test boxes, so they move the totals little.
- **Scene density.** Crowded scenes do not perform worse. Precision is lowest in sparse scenes (0.54) and highest in crowded ones (0.68). Recall changes little (0.78 to 0.81). One possible reason is the unlabelled vehicles described below, which would count as false positives in scenes with few labelled boxes. This has not been tested.
- **Frame condition.** Greyscale night-mode frames have clearly lower recall (0.56 against 0.81) and precision (0.46 against 0.66). This rests on 14 images and 65 boxes, so it is a warning sign rather than a measured effect size. The single broken test frame (`838369`, 7 boxes) supports no conclusion.

### Are the background false positives really wrong?

The FP gallery shows that many high-confidence background false positives are vehicles with no ground-truth box. To estimate how many, `background_audit.py` drew a fixed random sample (seed 0) of 60 of the 635 background false positives of YOLO11s seed 0. Each one was then checked by eye on `background_audit_sheet.jpg`. On that sheet the red box is the prediction and the green boxes are the ground truth.

| Verdict | Count | Share (95% Wilson interval) |
|---|---:|---:|
| Whole vehicle with no box (`unlabelled`) | 27 | 45% (33 to 58%) |
| Vehicle cut by the frame edge or mostly hidden (`partial`) | 20 | 33% (23 to 46%) |
| Part of a vehicle that has a box (`inside_gt`) | 2 | 3% (1 to 11%) |
| Not a vehicle (`not_vehicle`) | 6 | 10% (5 to 20%) |
| Cannot tell (`unclear`) | 5 | 8% (4 to 18%) |

- **Most of the sample are real vehicles.** In this sample, about four in five "background" false positives are vehicles the model found but the MV labels do not contain. Many are parked two-wheelers and vehicles at the image border.
- **Precision is probably underestimated.** Precision at this operating point is likely an underestimate for every model scored on these labels.
- **The model comparison is still fair.** Both models are scored on the same labels, so a comparison between them is still fair, but the absolute precision values should be reported with this caveat.
- **Verdicts need a second check.** The verdicts were made by one person, and some are judgement calls (`partial` against `unlabelled`). A second group member should re-check them against the sheet before the report quotes them. The verdicts are in `background_audit.csv`.

### Galleries

- `results/error_analysis/<run>/false_positive_gallery.jpg`: the six highest-scoring false positives of each type (at most one per image).
- `results/error_analysis/<run>/false_negative_gallery.jpg`: the six largest missed boxes of each type.

Selection is deterministic, so the galleries show the clearest cases, not typical ones.

Things visible in the galleries:
- Mini-bus labelled boxes predicted as Bus.
- An excavator labelled Others predicted as Bus.
- Bus roofs seen from directly above, close to the camera, missed entirely.

## Limitations of this analysis

- One operating point (confidence 0.25, IoU 0.5). Error shares change with the threshold.
- The error types follow TIDE's definitions but not its AP-weighted reporting, so they count boxes and do not show how much each error type costs in mAP.
- Test-set groups such as greyscale frames (14 images), small objects (184 boxes) and rare classes are small, so their numbers are uncertain.
- The labels themselves contain errors (see the audit), so part of what is counted as model error is annotation error.

## Still to do

- [ ] Add RT-DETR-l seeds 0 to 2 when the predictions are on Drive, and compare the two models.
- [ ] Second person to re-check `background_audit.csv`.
- [ ] Write the Discussion section (error patterns and limitations) of the report from this page.
