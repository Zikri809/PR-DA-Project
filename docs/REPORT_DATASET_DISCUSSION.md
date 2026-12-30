# Report text: Dataset, Error Analysis and Limitations

Report-ready text for the Google Doc (issue #12), built from [DATASET.md](DATASET.md), [SPLITS.md](SPLITS.md) and [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md). Every number comes from a file in `results/` named in the table at the end. Text in `[PENDING: ...]` brackets marks a result that does not exist yet. Run `python src/check_report_format.py docs/REPORT_DATASET_DISCUSSION.md` after each edit.

Reference [4] is UVH-26 as in the Literature Review. References [19] to [22] are new. They are numbered by first citation in the full report, where the COCO paper [18] is cited first, in the Methodology overview (#11). Table and figure numbers are provisional too (Qee110 numbers them).

## RESEARCH METHODOLOGY: Dataset

The study uses UVH-26, released by the Indian Institute of Science under the CC BY 4.0 license [4] (https://huggingface.co/datasets/iisc-aim/UVH-26). It contains 26,646 frames at 1920x1080 from about 2,800 Safe City CCTV cameras in Bengaluru, captured between 06:00 and 18:00 in February 2025, with 14 vehicle classes. Annotators corrected boxes proposed by a fine-tuned RT-DETR-X, and the authors averaged the box coordinates over the annotators [4]. The images have two label sets. The majority vote (MV) set gives each box the class that most annotators chose, and the STAPLE (ST) set combines the annotators' votes with the STAPLE algorithm [19], which weights each annotator by estimated reliability. MV labels are used for training and testing in E1, E2 and E4, and both sets are used in E3. The full dataset is about 90 GB of PNG files, estimated from sampled files, and training ran on the group's own GPUs, so a fixed subset was drawn with seed 42: 3,000 images from the official train split and 800 from the official val split. Every image was resized to 1280x720 and saved as JPEG at quality 90, and the boxes were scaled by the same factor. The file list and dataset revision are stored, so the subset can be rebuilt.

A fixed camera produces many frames of the same view, and UVH-26 releases no camera identifiers. If one view appears in both the training and test sets, test scores are inflated. The split therefore groups images by camera view. Two images count as the same view when ORB keypoint matching [20] gives a RANSAC homography [21] with at least 10 inliers. Candidate pairs were each image's 40 nearest neighbours by thumbnail correlation plus near-identical pairs by perceptual hash, which gave 131,105 candidate pairs and 3,351 verified same-view pairs. Connected groups of verified pairs stay in one partition. The official val split was kept as the validation set, and 851 train-pool images that share a view with it were removed. The remaining groups were split into training and test sets. An extra audit then compared each of the 430 test images with all 2,519 training and validation images, over 1,083,170 pairs. A check by eye found that 30 of the 124 flagged images show a training or validation camera. With 4 more images from their view groups, 34 were removed.

**Table 2.** Dataset partitions after the camera-view split and the leakage audit. Box sizes use the width and height of each box on the 1280x720 images, as in the evaluation, not the area stored in the COCO files.

| Partition | Images | View groups | MV boxes | ST boxes | MV boxes per image (mean) | Small / medium / large MV boxes |
|---|---:|---:|---:|---:|---:|---|
| Training | 1,719 | 1,333 | 20,507 | 21,853 | 11.93 | 5.9% / 51.0% / 43.1% |
| Validation (official val) | 800 | 654 | 9,735 | 10,413 | 12.17 | 7.4% / 51.6% / 40.9% |
| Test | 396 | 312 | 4,524 | 4,839 | 11.42 | 4.1% / 48.8% / 47.2% |
| Removed (same view as val, or found by the audit) | 885 | | | | | |

Table 2 shows the final split. The classes are very unbalanced. Two-wheeler makes up 48.1% of the MV training boxes and Three-wheeler 17.0%, while Mini-bus, Tempo-traveller and Others have only 41, 92 and 9 training boxes (Figure 2). The test set holds 12, 26 and 4 boxes of them, so their per-class results are unstable. Small boxes, below 32x32 pixels on the 1280x720 images, are only 4.1% of the test boxes, so AP for small objects also rests on few boxes. The ST set has 6.6% more training boxes than the MV set, and among classes with more than 100 training boxes the gap is largest for MUV, Bicycle and Truck, which suggests that annotators disagree most on these classes. A frame check found two kinds of unusual image. The 21 broken frames are mostly flat grey with only some vehicles drawn, a fault that is also present in the original files, and one of them is in the test set. The 56 greyscale frames come from cameras in night mode, and 14 of them are in the test set.

![Figure 2. Share of MV boxes per class in the training, validation and test sets](images/data/uvh26_class_share.png)

**Figure 2.** Share of MV boxes per class in each partition. Two-wheeler and Three-wheeler dominate, and the validation and test shares stay within 1.2 percentage points of the training shares.

![Figure 3. Sample images with MV boxes](images/data/uvh26_sample_boxes.jpg)

**Figure 3.** Sample images with their MV boxes: two training images, one validation image and one test image.

## EXPERIMENTAL RESULTS AND DISCUSSION: Error Analysis

The error analysis takes the test predictions of both E1 models, YOLO11s and RT-DETR-l with three seeds each, at the operating point used for precision and recall, a confidence of 0.25 and an IoU of 0.5. Boxes are matched per class as in the COCO evaluation, so the counts of true positives, false positives and missed boxes equal those of the main results. Each false positive then receives one error type, following the definitions of TIDE [22]. A class error overlaps a box of another class with IoU of at least 0.5. A duplicate overlaps a box that a higher-scoring prediction has already matched. A localisation error overlaps a box of its own class with IoU between 0.1 and 0.5. A background error overlaps no box with IoU of 0.1 or more. Each missed box is typed as a class error, a localisation error or a box with no prediction near it. Results are split by class, object size, boxes per image and frame condition, as means over three seeds. The counts hold for this threshold only and would change at the tuned thresholds in Table 4.

**Table 10.** Error types of both models on the test set (mean ± standard deviation over three seeds)

| Error | Type | YOLO11s boxes per seed | Share | RT-DETR-l boxes per seed | Share |
|---|---|---:|---:|---:|---:|
| False positive | Wrong class | 882.7 ± 6.5 | 46.5% | 1682.0 ± 103.2 | 35.3% |
| False positive | Duplicate | 106.7 ± 11.6 | 5.6% | 154.3 ± 14.0 | 3.2% |
| False positive | Localisation | 182.7 ± 0.6 | 9.6% | 437.0 ± 16.5 | 9.2% |
| False positive | Wrong class and localisation | 109.0 ± 8.9 | 5.7% | 396.3 ± 11.7 | 8.3% |
| False positive | Background | 617.0 ± 23.8 | 32.5% | 2089.7 ± 91.9 | 43.9% |
| Missed box | Wrong class | 386.0 ± 12.5 | 44.6% | 220.0 ± 7.0 | 58.9% |
| Missed box | Localisation | 119.0 ± 10.5 | 13.8% | 60.0 ± 10.8 | 16.0% |
| Missed box | No prediction | 360.7 ± 14.8 | 41.7% | 94.0 ± 7.8 | 25.1% |

The two models fail in different ways (Table 10). RT-DETR-l misses fewer boxes, 374 per seed against 866 for YOLO11s, and its boxes with no prediction near them fall from 360.7 to 94.0. It pays for this with 2,861 more false positives per seed. Background boxes make up 1,473 of these (51%) and wrong classes 799 (28%), so most of the precision gap comes from boxes where the labels hold no vehicle. For YOLO11s, the wrong class is the largest error, with 46.5% of the false positives and 44.6% of the missed boxes. Both models confuse the same classes. Mix-ups among the four car body types, Hatchback, Sedan, SUV and MUV, make up 61% to 64% of class errors for YOLO11s and 59% to 61% for RT-DETR-l. On average over seeds, the most frequent pair is Hatchback predicted as Sedan, with 99.7 boxes per seed for YOLO11s and 205.0 for RT-DETR-l. These classes differ in shape details rather than in size, and from a high camera a compact SUV and a hatchback look alike, so part of this error may come from ambiguous labels.

![Figure 8. Recall of YOLO11s and RT-DETR-l by object size, scene density and frame condition](../results/error_analysis/aggregate/recall_by_condition.png)

**Figure 8.** Recall of YOLO11s and RT-DETR-l at a confidence of 0.25 and an IoU of 0.5 by object size, number of boxes in the image and frame condition (mean over three seeds, whiskers show the standard deviation, n is the number of test boxes).

Figure 8 shows recall by object size, scene density and frame condition. YOLO11s finds small boxes less often, with a recall of 0.72 against 0.80 for medium and 0.82 for large boxes. RT-DETR-l has no such gap, with 0.93, 0.92 and 0.92, although small boxes are only 184 of the 4,524 test boxes. Neither model does worse in crowded scenes. For both, precision is lowest in images with at most 5 boxes and highest in images with more than 10 boxes, while recall changes little. Greyscale night-mode frames show the largest difference. YOLO11s recall falls to 0.56 against 0.81 for colour frames, while RT-DETR-l keeps 0.81 against 0.92. The precision of RT-DETR-l on these frames is only 0.37, however, so both models reach an F1 of 0.51. This rests on 14 images with 65 boxes, so it shows a weakness but not its exact size. At this confidence, RT-DETR-l has in every group the higher recall and the lower precision, and per class it has the higher F1 only for Bus (0.66 against 0.62), with Bicycle tied at 0.52.

Many confident background false positives looked like real vehicles, so a fixed random sample of 60 of the 635 background false positives of YOLO11s seed 0 was checked by eye, then re-checked by a second group member. In 20 cases (33%, 95% Wilson interval 23% to 46%) the prediction covers a whole vehicle that has no box in the labels. In another 26 cases (43%, 32% to 56%) it covers a vehicle cut by the image border or mostly hidden. Only 8 cases (13%, 7% to 24%) show no vehicle, 2 cover part of a labelled vehicle and 4 could not be judged. About three in four of these false positives (46 of 60) are therefore vehicles without a box rather than detector errors, so missing labels lower the measured precision by an unknown amount. This matters for the comparison, because background boxes are 44% of the false positives of RT-DETR-l against 33% for YOLO11s. If its background boxes are also mostly unlabelled vehicles, the precision gap between the models is smaller than measured, but the sample covers YOLO11s only. Figure 9 shows examples of these background errors, of class errors and of missed boxes.

![Figure 9](../results/error_analysis/yolo11s_seed0/error_examples.jpg)

Figure 9. Error examples of YOLO11s seed 0 at a confidence of 0.25. Red boxes are predictions and green boxes are labels. FP is a false positive and FN is a missed box. The rows show the highest-scoring false positives and the largest missed boxes of each type, so they are not typical cases.

## EXPERIMENTAL RESULTS AND DISCUSSION: Limitations

The findings have several limits that follow from the data. All frames come from one city in one month and were captured between 06:00 and 18:00, so the results say nothing about other cities, seasons or full night traffic. The only dark scenes are the greyscale night-mode frames, and the error analysis shows that the recall of YOLO11s falls from 0.81 to 0.56 on them. The labels come from crowd annotators who corrected RT-DETR-X proposals and left about 83% of the annotations unchanged [4], so they may favour RT-DETR-l. The MV and ST sets differ by 6.6% in the number of training boxes, and the audit of background false positives shows that many visible vehicles, above all two-wheelers and vehicles at the image border, have no box at all. Precision is therefore underestimated, and per-class results for the car body types partly measure label ambiguity. The classes are unbalanced, and four classes (Mini-bus, Tempo-traveller, Van and Others) have fewer than 30 test boxes each, so their results are not reliable. The study uses 3,800 of the 26,646 frames, resized to 1280x720, and its validation and test numbers are not comparable with results on the official UVH-26 val split.

The leakage control is approximate. UVH-26 gives no camera identifiers, so views were grouped by image matching, and a view that ORB cannot match, such as a night-mode frame of a camera seen by day, may still cross partitions. The audit checked the test set only, so a camera may still be shared between training and validation. Two test frames of one camera can fall into different view groups, which makes the camera-view confidence intervals slightly too narrow. One person judged the 124 flagged frames. A second group member then checked that all 128 recorded verdicts, for the 124 flagged frames and 4 more frames from their view groups, match the final split, and a visual spot check agreed with the removal and retention decisions it covered. One retained pair could not be judged, because its partner is a dark frame.

The YOLO11s seeds ran on two laptops (RTX 2050 for seeds 0 and 1, RTX 4050 for seed 2), so their seed spread may include a machine effect. The error analysis uses one operating point and counts boxes, so it does not show what each type costs in mAP. The label audit covers YOLO11s only, so it cannot show how much of the lower precision of RT-DETR-l comes from missing labels. The speed comes from one RTX 4050 laptop at batch size 1, 640 px and FP32, timed on 100 test images decoded beforehand, so it leaves out reading the image or video. Half precision, exported engines and edge devices were not tested. The two models use different learning rates, 0.001 for YOLO11s and 0.0001 for RT-DETR-l, and neither was tuned. Both models used the same images, labels and split, but RT-DETR-l has 3.5 times the parameters of YOLO11s. The result therefore compares these two models, not CNN and transformer detectors in general.

## REFERENCES (new in these sections)

[4] A. Sharma et al., "The Urban Vision Hackathon dataset and models: Towards image annotations and accurate vision models for Indian traffic," arXiv:2511.02563, 2025. [Online]. Available: https://arxiv.org/abs/2511.02563 (already in the Literature Review)

[19] S. K. Warfield, K. H. Zou, and W. M. Wells, "Simultaneous truth and performance level estimation (STAPLE): An algorithm for the validation of image segmentation," *IEEE Transactions on Medical Imaging*, vol. 23, no. 7, pp. 903–921, 2004, doi: 10.1109/TMI.2004.828354.

[20] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An efficient alternative to SIFT or SURF," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2011, pp. 2564–2571, doi: 10.1109/ICCV.2011.6126544.

[21] M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981, doi: 10.1145/358669.358692.

[22] D. Bolya, S. Foley, J. Hays, and J. Hoffman, "TIDE: A general toolbox for identifying object detection errors," in *Computer Vision – ECCV 2020*, 2020, pp. 558–573, doi: 10.1007/978-3-030-58580-8_33.

## Where each number comes from

| Number | File |
|---|---|
| Dataset facts (frames, cameras, capture window, classes, license) | UVH-26 dataset card, quoted in `docs/DATASET.md` |
| Subset settings, partitions, box counts, box sizes, class shares | `results/data_analysis/split_summary.csv`, `box_sizes.csv`, `class_distribution.csv`, `reconciliation.json` |
| Full dataset size (about 90 GB, an estimate from sampled files) | `docs/WORK_PLAN.md` (section 2) |
| View groups, candidate and verified pairs, audit counts | `docs/SPLITS.md`, `data/splits/camera_group_report.json`, `data/splits/test_leak_review.csv` |
| Broken and greyscale frames | `results/data_analysis/frame_quality.csv` |
| Error types (Table 10) | `results/error_analysis/aggregate/error_types.csv` |
| Confusions and the car body type shares | `results/error_analysis/<model>_seed<k>/class_confusions.csv`, `aggregate/class_confusions.csv` |
| Per-class F1 and missed boxes | `results/error_analysis/aggregate/per_class.csv` |
| Size, density and frame condition (Figure 8) | `results/error_analysis/aggregate/object_size.csv`, `scene_density.csv`, `frame_condition.csv` |
| Background audit | `results/error_analysis/yolo11s_seed0/background_audit_summary.json` |
| Speed settings and machine | `results/benchmark/summary.json` |
| Training machines of the YOLO11s seeds | `results/E1/yolo11s_seed{0,1,2}/env.json`, Methodology Table M3 |
| Second check of the leakage audit | `docs/UVH26_SPLIT_REVIEW.md` (Qee110, #25 and #66) |

## Before it goes in

- References [19] to [22] were checked against their Crossref records on 13 Dec (#25). Titles, authors, venues, pages and DOIs match.
- The second check of the leakage audit is recorded in `docs/UVH26_SPLIT_REVIEW.md`. Its ledger follow-up, the reconciliation of all 128 verdict rows, was merged on 13 Dec (#66).
