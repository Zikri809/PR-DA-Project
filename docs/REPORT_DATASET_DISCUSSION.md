# Report text: Dataset, Error Analysis and Limitations

Report-ready text for the Google Doc (issue #12), built from [DATASET.md](DATASET.md), [SPLITS.md](SPLITS.md) and [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md). Every number comes from a file in `results/` named in the table at the end. Text in `[PENDING: ...]` brackets marks a result that does not exist yet. Run `python src/check_report_format.py docs/REPORT_DATASET_DISCUSSION.md` after each edit.

Reference [4] is UVH-26 as in the Literature Review. References [18] to [21] are new, and their numbers are provisional until the reference list is built (#11). Table and figure numbers are provisional too (Qee110 numbers them).

## RESEARCH METHODOLOGY: Dataset

The study uses UVH-26, released by the Indian Institute of Science under the CC BY 4.0 license [4]. It contains 26,646 frames at 1920x1080 from about 2,800 Safe City CCTV cameras in Bengaluru, captured between 06:00 and 18:00 in February 2025, with 14 vehicle classes. Each image has two label sets. The majority vote (MV) set keeps the boxes that most annotators agreed on, and the STAPLE (ST) set combines the annotators' boxes with the STAPLE algorithm [18]. MV labels are used for training and testing in E1, E2 and E4, and both sets are used in E3. The full dataset is about 90 GB of PNG files, estimated from sampled files, and training ran on the group's own GPUs, so a fixed subset was drawn with seed 42: 3,000 images from the official train split and 800 from the official val split. Every image was resized to 1280x720 and saved as JPEG at quality 90, and the boxes were scaled by the same factor. The file list and dataset revision are stored, so the subset can be rebuilt.

A fixed camera produces many frames of the same view, and UVH-26 releases no camera identifiers. If one view appears in both the training and test sets, test scores are inflated. The split therefore groups images by camera view. Two images count as the same view when ORB keypoint matching [19] gives a RANSAC homography [20] with at least 10 inliers. Candidate pairs were each image's 40 nearest neighbours by thumbnail correlation plus near-identical pairs by perceptual hash, which gave 131,105 candidate pairs and 3,351 verified same-view pairs. Connected groups of verified pairs stay in one partition. The official val split was kept as the validation set, and 851 train-pool images that share a view with it were removed. The remaining groups were split into training and test sets. An extra audit then compared each of the 430 test images with all 2,519 training and validation images, over 1,083,170 pairs. Of the 124 flagged images, a check by eye found 34 that show a training or validation camera, and they were removed.

**Table 2.** Dataset partitions after the camera-view split and the leakage audit

| Partition | Images | View groups | MV boxes | ST boxes | MV boxes per image (mean) | Small / medium / large MV boxes |
|---|---:|---:|---:|---:|---:|---|
| Training | 1,719 | 1,333 | 20,507 | 21,853 | 11.93 | 5.9% / 51.0% / 43.1% |
| Validation (official val) | 800 | 654 | 9,735 | 10,413 | 12.17 | 7.4% / 51.6% / 40.9% |
| Test | 396 | 312 | 4,524 | 4,839 | 11.42 | 4.1% / 48.8% / 47.2% |
| Removed (same view as val, or found by the audit) | 885 | | | | | |

Table 2 shows the final split. The classes are very unbalanced. Two-wheeler makes up 48.1% of the MV training boxes and Three-wheeler 17.0%, while Mini-bus, Tempo-traveller and Others have only 41, 92 and 9 training boxes (Figure 2). The test set holds 12, 26 and 4 boxes of them, so their per-class results are unstable. Small boxes, below 32x32 pixels on the 1280x720 images, are only 4.1% of the test boxes, so AP for small objects also rests on few boxes. The ST set has 6.6% more training boxes than the MV set, and the gap is largest for MUV, Bicycle and Truck, which suggests that annotators disagree most on these classes. A frame check found two kinds of unusual image. The 21 broken frames are mostly flat grey with only some vehicles drawn, a fault that is also present in the original files, and one of them is in the test set. The 56 greyscale frames come from cameras in night mode, and 14 of them are in the test set.

![Figure 2. Share of MV boxes per class in the training, validation and test sets](images/data/uvh26_class_share.png)

**Figure 2.** Share of MV boxes per class in each partition. Two-wheeler and Three-wheeler dominate, and the validation and test shares stay within 1.2 percentage points of the training shares.

![Figure 3. Sample images with MV boxes](images/data/uvh26_sample_boxes.jpg)

**Figure 3.** Sample images with their MV boxes: two training images, one validation image and one test image.

## EXPERIMENTAL RESULTS AND DISCUSSION: Error Analysis

The error analysis takes the test predictions of each E1 model at the operating point used for precision and recall, a confidence of 0.25 and an IoU of 0.5. Boxes are matched per class as in the COCO evaluation, so the counts of true positives, false positives and missed boxes equal those of the main results. Each false positive then receives one error type, following the definitions of TIDE [21]. A class error overlaps a box of another class with IoU of at least 0.5. A duplicate overlaps a box that a higher-scoring prediction has already matched. A localisation error overlaps a box of its own class with IoU between 0.1 and 0.5. A background error overlaps no box with IoU of 0.1 or more. Each missed box is typed as a class error, a localisation error or a box with no prediction near it. Results are split by object size, boxes per image and frame condition, as means over three seeds. [PENDING: RT-DETR-l, whose test predictions are not yet on the shared Drive.]

**Table 7.** Error types of YOLO11s on the test set (mean ± standard deviation over three seeds)

| Error | Type | Boxes per seed | Share of the error |
|---|---|---:|---:|
| False positive | Wrong class | 882.7 ± 6.5 | 46.5% |
| False positive | Duplicate | 106.7 ± 11.6 | 5.6% |
| False positive | Localisation | 182.7 ± 0.6 | 9.6% |
| False positive | Wrong class and localisation | 109.0 ± 8.9 | 5.7% |
| False positive | Background | 617.0 ± 23.8 | 32.5% |
| Missed box | Wrong class | 386.0 ± 12.5 | 44.6% |
| Missed box | Localisation | 119.0 ± 10.5 | 13.8% |
| Missed box | No prediction | 360.7 ± 14.8 | 41.7% |

For YOLO11s, the largest error is the wrong class. It accounts for 46.5% of the false positives and 44.6% of the missed boxes (Table 7), while poor localisation and duplicate boxes are much smaller shares. Most class errors fall among the four car body types. Confusions between Hatchback, Sedan, SUV and MUV make up 61% to 64% of class errors across seeds, and the most frequent pairs are Hatchback predicted as Sedan (99.7 boxes per seed), Hatchback as SUV (97.7) and Sedan as Hatchback (97.7). LCV and Truck are confused in both directions (39.0 boxes each). These classes differ in shape details rather than in size, and from a high camera a compact SUV and a hatchback look alike, so part of this error may come from ambiguous labels rather than from the model. In F1 at this operating point, Three-wheeler and Two-wheeler, the two most frequent classes, reach 0.84 and 0.81, while SUV reaches 0.47, MUV 0.37 and Van 0.32. Two-wheeler errors differ from the car errors: most of its missed boxes have no overlapping prediction at all.

![Figure 4. Recall of YOLO11s by object size, scene density and frame condition](../results/error_analysis/aggregate/recall_by_condition.png)

**Figure 4.** Recall of YOLO11s at a confidence of 0.25 and an IoU of 0.5 by object size, number of boxes in the image and frame condition (mean over three seeds, whiskers show the standard deviation, n is the number of test boxes).

Object size, scene density and lighting affect recall in different ways (Figure 4). Small boxes reach a recall of 0.72, against 0.80 for medium and 0.82 for large boxes, but they are only 184 of the 4,524 test boxes. Crowded scenes are not harder for this model. Images with more than 10 boxes reach a precision of 0.68 and a recall of 0.81, while images with at most 5 boxes reach 0.54 and 0.78, so the sparse scenes produce relatively more false positives. Greyscale night-mode frames show the largest drop. Their recall is 0.56 and their precision 0.46, against 0.81 and 0.66 for colour frames. This result rests on only 14 images with 65 boxes, so it shows a weakness but not its exact size. The single broken test frame holds 7 boxes and supports no conclusion. Taken together, the errors point to fine class boundaries and low light as the main weaknesses, more than object size or crowding. [PENDING: whether RT-DETR-l shows the same pattern, in particular for car body types and night-mode frames.]

Many confident background false positives looked like real vehicles, so a fixed random sample of 60 of the 635 background false positives of YOLO11s seed 0 was checked by eye against the image and its labels. In 27 cases (45%, 95% Wilson interval 33% to 58%) the prediction covers a whole vehicle that has no box in the labels, often a parked two-wheeler. In another 20 cases (33%, 23% to 46%) it covers a vehicle cut by the image border or mostly hidden. Only 6 cases (10%) show no vehicle, 2 cover part of a labelled vehicle and 5 could not be judged. About four in five of these false positives are therefore missing labels rather than detector errors, so precision measured on these labels is likely too low, and the same probably holds for any model scored on them. This does not bias the comparison between the models, because both are scored on the same labels, but it means that the absolute precision values should be read as lower bounds. [PENDING: a second group member re-checks the 60 verdicts.]

## EXPERIMENTAL RESULTS AND DISCUSSION: Limitations

The findings have several limits that follow from the data. All frames come from one city in one month and were captured between 06:00 and 18:00, so the results say nothing about other cities, seasons or full night traffic. The only dark scenes are the greyscale night-mode frames, and the error analysis shows that the model is weakest on them. The labels come from crowd annotators. The MV and ST sets differ by 6.6% in the number of training boxes, and the audit of background false positives shows that many visible vehicles, above all parked two-wheelers and vehicles at the image border, have no box at all. Precision is therefore underestimated, and per-class results for the car body types partly measure label ambiguity. The classes are unbalanced, and four classes (Mini-bus, Tempo-traveller, Van and Others) have fewer than 30 test boxes each, so their results are not reliable. The study uses 3,800 of the 26,646 frames, resized to 1280x720, and its validation and test numbers are not comparable with results on the official UVH-26 val split.

The leakage control is also approximate. UVH-26 gives no camera identifiers, so views were grouped by image matching, and a view that ORB cannot match, such as a night-mode frame of a camera seen by day, may still appear in two partitions. The audit compared the test set with the training and validation sets only. A camera may still be shared between training and validation, and two test frames of one camera can fall into different view groups, which makes the camera-view confidence intervals slightly too narrow. The leakage and label audits were each judged once by one person. Finally, the error analysis uses a single operating point, and its error types count boxes, so they do not show how much each type costs in mAP. [PENDING: the hardware limits from the speed benchmark, and the model limits from the comparison of YOLO11s and RT-DETR-l.] Despite these limits, both models were trained and tested on the same images, labels and split, so the comparison between them remains fair within this setting.

## REFERENCES (new in these sections)

[4] A. Sharma et al., "The Urban Vision Hackathon dataset and models: Towards image annotations and accurate vision models for Indian traffic," arXiv:2511.02563, 2025. [Online]. Available: https://arxiv.org/abs/2511.02563 (already in the Literature Review)

[18] S. K. Warfield, K. H. Zou, and W. M. Wells, "Simultaneous truth and performance level estimation (STAPLE): An algorithm for the validation of image segmentation," *IEEE Transactions on Medical Imaging*, vol. 23, no. 7, pp. 903–921, 2004, doi: 10.1109/TMI.2004.828354.

[19] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An efficient alternative to SIFT or SURF," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2011, pp. 2564–2571, doi: 10.1109/ICCV.2011.6126544.

[20] M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, 1981, doi: 10.1145/358669.358692.

[21] D. Bolya, S. Foley, J. Hays, and J. Hoffman, "TIDE: A general toolbox for identifying object detection errors," in *Computer Vision – ECCV 2020*, 2020. [PENDING: pages and DOI]

## Where each number comes from

| Number | File |
|---|---|
| Dataset facts (frames, cameras, capture window, classes, license) | UVH-26 dataset card, quoted in `docs/DATASET.md` |
| Subset settings, partitions, box counts, box sizes, class shares | `results/data_analysis/split_summary.csv`, `box_sizes.csv`, `class_distribution.csv`, `reconciliation.json` |
| View groups, candidate and verified pairs, audit counts | `docs/SPLITS.md`, `data/splits/camera_group_report.json`, `data/splits/test_leak_review.csv` |
| Broken and greyscale frames | `results/data_analysis/frame_quality.csv` |
| Error types (Table 7) | `results/error_analysis/aggregate/error_types.csv` |
| Confusions and the 61% to 64% share | `results/error_analysis/yolo11s_seed<k>/class_confusions.csv`, `aggregate/class_confusions.csv` |
| Per-class F1 and missed boxes | `results/error_analysis/aggregate/per_class.csv` |
| Size, density and frame condition (Figure 4) | `results/error_analysis/aggregate/object_size.csv`, `scene_density.csv`, `frame_condition.csv` |
| Background audit | `results/error_analysis/yolo11s_seed0/background_audit_summary.json` |

## Before it goes in

- The error-analysis numbers come from the draft PR for #10. Merge it before these sections go into the Google Doc, and add RT-DETR-l to the analysis.
- References [18] to [21] have not been checked against the publisher pages yet, and [21] lacks pages and a DOI. Check them when the reference list is built (#11).
- The leakage-audit and label-audit verdicts need a second person before the report cites them.
