# Problem statement and measurable objectives

Prepared for issue #19. This is the source text for the Introduction in the Google Doc (issue #24) and for the problem and objectives slide. The experiments in [EXPERIMENTS.md](EXPERIMENTS.md) are mapped to these objectives in the last table, so the report can show that each objective has evidence.

## Case study

Cities install CCTV cameras at junctions and main roads to watch traffic. Operators cannot watch every feed, so the useful information (how many vehicles, of which type, where traffic builds up) has to come from automatic detection. Every later step of a surveillance system, such as counting, flow estimation, congestion alerts or tracking, starts from the boxes the detector finds. A missed or wrong detection carries through to every statistic built on it. Published systems already count vehicles from city cameras this way [S1], [S2] (references in [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md)).

Our case study is Bengaluru, India, through the UVH-26 dataset: 26,646 frames from about 2,800 of the city's Safe City CCTV cameras, labelled with 14 vehicle classes [12]. Indian city traffic is hard for detectors for four reasons:

1. **Classes that general datasets do not have.** Three-wheelers (auto-rickshaws), tempo-travellers, LCVs and many two-wheelers share the road with cars, buses and trucks. COCO, which most detectors are pretrained on, has none of these classes.
2. **Classes that look alike.** Hatchback, sedan, SUV and MUV differ in small details, as do van, tempo-traveller and mini-bus.
3. **Dense, mixed traffic.** Vehicles overlap and occlude each other, and two-wheelers far from the camera are small. Occlusion in dense traffic was the main error source of a CCTV counting system in an earlier study [S1].
4. **Fixed cameras repeat the same view.** A camera sees the same background in thousands of frames. If frames from one camera are in both training and test data, test scores are too high. UVH-26 gives no camera IDs, so this has to be controlled another way (see [SPLITS.md](SPLITS.md)).

## Problem statement

A traffic surveillance system in an Indian city needs a vehicle detector that is accurate on local, mixed vehicle classes and fast enough to run on camera feeds. Two families of real-time detectors are available: one-stage CNN detectors such as YOLO11 and transformer detectors such as RT-DETR. Published comparisons of the two use different datasets, splits and hardware and give mixed results (see the research gap in [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md)). The UVH-26 authors compare both families on Indian traffic [12], but they report one score per model, no speed measurement and a private test set, and their public split is not grouped by camera view. It is therefore unclear whether their ranking holds on unseen camera views and over repeated training runs. The same applies to the gain from fine-tuning, the effect of the way crowd labels are combined, and the accuracy that a smaller model gives up. This project answers these questions with a controlled comparison on UVH-26 and shows the result in a working Gradio application.

## Objectives

| # | Objective | Measured by | Experiment / evidence |
| --- | --- | --- | --- |
| O1 | Compare YOLO11s and RT-DETR-l, both fine-tuned from COCO weights, on the same held-out UVH-26 test set. | mAP@0.5:0.95, mAP@0.5, precision, recall, F1, per-class AP and AP by object size (mean ± standard deviation over seeds 0, 1 and 2), with paired bootstrap confidence intervals over camera-view groups for the difference. Latency, FPS, parameters and model size on one reference machine. | E1, `src/benchmark.py`, `src/stats.py` |
| O2 | Measure what fine-tuning on UVH-26 adds over a COCO-pretrained YOLO11s without fine-tuning. | mAP@0.5:0.95 and mAP@0.5 on the five classes both share (car, bus, truck, motorcycle, bicycle), using one published class map. | E2, `src/evaluate_e2.py` |
| O3 | Test whether the label consensus method (majority vote, MV, or STAPLE, ST) changes YOLO11s results. | mAP@0.5:0.95 of the MV-trained and ST-trained models, each scored on MV and on ST test labels, paired by seed. | E3 |
| O4 | Measure the accuracy and speed trade-off between YOLO11n and YOLO11s for deployment on smaller hardware. | Difference in mAP@0.5:0.95 against the change in FPS, parameters and model size. | E4 |
| O5 | Find which classes, object sizes and scenes cause the most errors for the E1 models. | Confusion matrix, false-positive and false-negative examples, AP by object size, and results for crowded and sparse scenes. | EA, `src/analysis/error_analysis.py` |
| O6 | Provide a Gradio application that detects vehicles in an uploaded image or video. | Shows the annotated output, the count per class, each detection's confidence and the inference time. Gives a clear message for each bad input listed in the README. Launches from a clean clone on a second member's machine. | `app.py`, README |

All experiments use the frozen camera-view split from [SPLITS.md](SPLITS.md) (1,719 train, 800 validation and 396 test images), 640-pixel images, the same epoch budget and seeds 0, 1 and 2, as set in [EXPERIMENTS.md](EXPERIMENTS.md). If time forces a cut, E4 goes first, and the report states any objective that was reduced.

## Draft Introduction for the Google Doc (issue #24)

> Traffic surveillance cameras are now common in large cities, but the volume of video exceeds what operators can watch. Automatic vehicle detection turns these feeds into counts, flows and alerts, and every such statistic depends on the accuracy of the detector [S1], [S2]. Most detectors are developed on general datasets such as COCO or on traffic benchmarks with a few vehicle classes [S3]. Traffic in Indian cities is different: three-wheelers, two-wheelers, tempo-travellers and light commercial vehicles mix with cars and buses in dense, overlapping scenes. The UVH-26 dataset, collected from about 2,800 CCTV cameras in Bengaluru with 14 vehicle classes, makes it possible to study detection in this setting [12].
>
> Two families of real-time detectors are candidates for such a system: one-stage CNN detectors such as YOLO11 and transformer-based detectors such as RT-DETR. Published comparisons between them use different data and protocols and do not agree [9]–[11]. The UVH-26 authors found RT-DETR models ahead of YOLO11 on their own data, but with one score per model and a private test set [12]. This study compares YOLO11s and RT-DETR-l on UVH-26 under a camera-view split that puts each camera view in only one of the training and test sets, with three training seeds per model and speed measured on one machine. The objectives are to (1) compare the accuracy and speed of the two detectors, (2) measure the gain from fine-tuning over a COCO-pretrained model, (3) test the effect of the label consensus method, (4) quantify the trade-off of a smaller YOLO model, (5) analyse the main error patterns, and (6) deliver a Gradio application that demonstrates the detector on uploaded images and videos.

The numbers in brackets follow the merged table in [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md). Replace them with the final IEEE numbers of the report.
