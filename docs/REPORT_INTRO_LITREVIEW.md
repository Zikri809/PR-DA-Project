# Report text: Introduction and Literature Review

Text of the Google Doc report (issues #19, #23 and #24), built from [PROBLEM_AND_OBJECTIVES.md](PROBLEM_AND_OBJECTIVES.md), [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md) and the owners' literature files. It matches the Doc as of 30 Dec 2026. These two sections come first in the report, so the references are numbered [1] to [17] in order of first citation, as IEEE style needs. Later sections continue from [18]. Table 1 keeps the six studies closest to this one, so that it fits on one page. The full comparison of all studies is in [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md), which also names the owner's notes file behind every number.

## INTRODUCTION

Traffic surveillance cameras are now common in large cities, but the volume of video exceeds what operators can watch. Automatic vehicle detection turns these feeds into counts, flows and alerts, and every such statistic depends on the accuracy of the detector [1], [2]. Most detectors are developed on general datasets such as COCO or on traffic benchmarks with a few vehicle classes [3]. Traffic in Indian cities is different: three-wheelers, two-wheelers, tempo-travellers and light commercial vehicles mix with cars and buses in dense, overlapping scenes. The UVH-26 dataset, collected from about 2,800 CCTV cameras in Bengaluru with 14 vehicle classes, makes it possible to study detection in this setting [4].

Two families of real-time detectors are candidates for such a system: one-stage CNN detectors such as YOLO11 [5] and transformer-based detectors such as RT-DETR [6]. Published comparisons between them use different data and protocols and do not agree [6]–[8]. The UVH-26 authors found RT-DETR models ahead of YOLO11 on their own data, but with one score per model and a private test set [4]. This study compares YOLO11s and RT-DETR-l on UVH-26 under a camera-view split that puts each camera view in only one of the training and test sets, with three training seeds per model and speed measured on one machine. It also measures the gain from fine-tuning over a COCO-pretrained model, the effect of the label consensus method and the cost of a smaller YOLO model, and it delivers a Gradio application that runs the detectors on uploaded images and videos.

### Problem Statement

Indian city traffic is hard for detectors for four reasons. First, it contains classes that general datasets do not have: COCO, on which most detectors are pretrained, has no three-wheeler, tempo-traveller or light commercial vehicle class. Second, several classes look alike, such as hatchback, sedan, SUV and MUV, or van, tempo-traveller and mini-bus. Third, traffic is dense and mixed, so vehicles occlude each other and distant two-wheelers are small. Occlusion in dense traffic was the main error source of an earlier CCTV counting system [1]. Fourth, a fixed camera sees the same background in thousands of frames, so test scores are inflated when frames of one camera appear in both training and test data, and UVH-26 releases no camera identifiers that would make this easy to prevent.

A traffic surveillance system in an Indian city therefore needs a vehicle detector that is accurate on local, mixed vehicle classes and fast enough to run on camera feeds. Published comparisons of CNN and transformer detectors use different datasets, splits and hardware and give mixed results. The UVH-26 authors compare both families on Indian traffic [4], but they report one score per model, no speed measurement and a private test set, and their public split is not grouped by camera view. It is therefore unclear whether their ranking holds on unseen camera views and over repeated training runs. The same applies to the gain from fine-tuning, the effect of the way crowd labels are combined, and the accuracy that a smaller model gives up. This project answers these questions with a controlled comparison on UVH-26 and shows the result in a working Gradio application.

### Research Objectives

1. **O1.** Compare YOLO11s and RT-DETR-l, both fine-tuned from COCO weights, on the same held-out UVH-26 test set, using mAP@0.5:0.95, mAP@0.5, precision, recall, F1, per-class AP and AP by object size (mean ± standard deviation over three seeds, with paired bootstrap confidence intervals over camera-view groups), and latency, FPS, parameters and model size on one reference machine.
2. **O2.** Measure what fine-tuning on UVH-26 adds over a COCO-pretrained YOLO11s, using mAP@0.5:0.95 and mAP@0.5 on the five classes both models share (car, bus, truck, motorcycle and bicycle) under one published class map.
3. **O3.** Test whether the label consensus method, majority vote (MV) or STAPLE (ST), changes YOLO11s results, by scoring MV-trained and ST-trained models on both test label sets, paired by seed.
4. **O4.** Measure the accuracy and speed trade-off between YOLO11n and YOLO11s for deployment on smaller hardware, as the difference in mAP@0.5:0.95 against the change in FPS, parameters and model size.
5. **O5.** Find which classes, object sizes and scenes cause the most errors for the O1 models, using a confusion matrix, false-positive and false-negative examples, AP by object size, and results for crowded and sparse scenes.
6. **O6.** Provide a Gradio application that detects vehicles in an uploaded image or video, shows the annotated output, the count per class, each detection's confidence and the inference time, and gives a clear message for each invalid input.

## LITERATURE REVIEW

Vision-based traffic surveillance systems usually combine a CNN detector with tracking and counting. Fedorov et al. counted vehicles at one crossroad with Faster R-CNN and SORT, with a counting error (MAPE) of 7.25% against human counts [1], and Chen et al. ran YOLOv5 and Faster R-CNN over about 800 UK traffic cameras [2]. Benchmarks such as UA-DETRAC [3] and MIO-TCD [9] standardized vehicle detection from fixed cameras, and most YOLO-based improvements are reported on UA-DETRAC [10]–[12]. Transformer detectors offer an alternative: DETR removed hand-designed components such as non-maximum suppression (NMS) [13], and RT-DETR made the design fast enough for real-time use [6]. Results on traffic data are mixed: RT-DETR led in a roadside CCTV study [7] and in the UVH-26 report [4], while YOLO11s scored higher than RT-DETR-R18 on UA-DETRAC [8]. Indian datasets capture mixed traffic [14]–[16] but mostly from moving vehicles, while UVH-26 offers frames from fixed city cameras with India-specific classes [4]. Table 1 summarizes these studies. Its values come from each paper's own datasets, labels, splits, IoU thresholds and hardware, so they are context and not baselines for this study.

*Table 1. Comparison of the related studies closest to this study*

| Study | Dataset | Method | Metrics | Reported result | Limitation for this study |
| --- | --- | --- | --- | --- | --- |
| Fedorov et al. (2019) [1] | One CCTV camera at a crossroad in Russia, 982 frames | Faster R-CNN, SORT tracking and counting | AP, counting MAPE | AP 59.2, MAPE 7.25% | One camera, same view in training and validation |
| Wen et al. (2020), UA-DETRAC [3] | 100 videos from 24 locations in China, 4 classes | Joint detection and tracking benchmark | AP at IoU 0.7, MOT metrics | Best detector 85.35% AP | Few classes, structured traffic |
| Sharma et al. (2025), UVH-26 [4] | 26,646 frames from about 2,800 Bengaluru CCTV cameras, 14 classes | YOLO11, RT-DETRv2 and DAMO-YOLO fine-tuned on UVH-26 | mAP at IoU 0.50, 0.75 and 0.50:0.95 | mAP@0.5:0.95 on 14 classes: RT-DETR-S 0.536, YOLO11-S 0.339 | Private test set, one score per model, no speed, no camera IDs |
| Zhao et al. (2024), RT-DETR [6] | COCO val2017 | Hybrid encoder, query selection, no NMS | COCO AP, FPS on T4 | RT-DETR-R50 53.1 AP at 108 FPS, YOLOv8-L 52.9 AP at 71 FPS | ResNet models, not RT-DETR-l, COCO speed |
| Bihanda et al. (2024) [7] | Roadside CCTV survey, 46,610 frames, 12 classes, day and night | RT-DETR and ByteTrack, compared with YOLOX and YOLOv9 | mAP@0.5, mAP@0.5:0.95, F1, counting | RT-DETR-R101 0.891 mAP@0.5:0.95, best in the study | Frame-level split, R101 not real-time |
| Zheng et al. (2025), YOLO-RC [8] | UA-DETRAC sample, DAIR-V2X-I | Modified YOLOv8, baselines include YOLO11s and RT-DETR-R18 | mAP@0.5, mAP@0.5:0.95, parameters | UA-DETRAC: YOLO11s 77.3%, RT-DETR-R18 76.1% mAP@0.5:0.95 | No FPS, no repeated seeds |

### Research Gap and Technique Justification

Table 1 shows three gaps. First, systems are built and tested on one place at a time. Fedorov et al. use one camera [1], Chen et al. use UK feeds [2], and most YOLO-based studies report on UA-DETRAC [8], [10]–[12], which has four classes and structured traffic [3]. MIO-TCD has more classes, but they are North American [9]. None of these covers the vehicle mix of South Asian cities, such as three-wheelers and tempo-travellers. UVH-26 does [4], while earlier Indian datasets mostly use moving cameras [14]–[16]. Second, the CNN versus transformer comparison on surveillance data is unsettled. RT-DETR beats YOLO models of similar speed on COCO [6] and led in one roadside CCTV study [7] and on UVH-26 [4], but YOLO11s beat the smaller RT-DETR-R18 on UA-DETRAC [8]. These studies differ in splits, schedules and hardware. Third, leakage control and run-to-run variation receive little attention. Fedorov et al. validate on the camera view they train on [1], Bihanda et al. split video frames 80/20 [7], Zheng et al. report no repeated seeds [8], and the UVH-26 report gives one score per model [4]. UA-DETRAC splits by video sequence [3], but UVH-26 has no camera identifiers, so views must be grouped another way.

This study addresses these gaps with a controlled comparison of YOLO11s and RT-DETR-l on UVH-26, using a camera-view split, three seeds per model and speed measured on one machine. YOLO11 and RT-DETR were chosen for four reasons. They represent the two main families of real-time detectors: YOLO11 is a one-stage CNN detector that relies on NMS, while RT-DETR is a transformer detector that predicts a set of boxes without NMS [6]. Both target real-time use, which a surveillance system needs. RT-DETR was designed for real-time speed [6], unlike the original DETR with its long training schedule and weak small-object accuracy [13], and YOLO models are the usual choice in vehicle detection studies [2], [8], [10]–[12]. The UVH-26 report favours RT-DETR [4], but its single scores do not show how much that ranking depends on the test views or the training run. Finally, the Ultralytics library provides both models with COCO-pretrained weights [5], [17], so data loading, augmentation and evaluation are identical for both. The two models still differ in size and use different learning rates, which the Methodology reports.

## REFERENCES (first 17)

[1] A. Fedorov, K. Nikolskaia, S. Ivanov, V. Shepelev, and A. Minbaleev, "Traffic flow estimation with data from a video surveillance camera," *Journal of Big Data*, vol. 6, Art. no. 73, 2019, doi: 10.1186/s40537-019-0234-z.

[2] L. Chen et al., "Estimating vehicle and pedestrian activity from town and city traffic cameras," *Sensors*, vol. 21, no. 13, Art. no. 4564, 2021, doi: 10.3390/s21134564.

[3] L. Wen et al., "UA-DETRAC: A new benchmark and protocol for multi-object detection and tracking," *Computer Vision and Image Understanding*, vol. 193, Art. no. 102907, 2020, doi: 10.1016/j.cviu.2020.102907.

[4] A. Sharma et al., "The Urban Vision Hackathon dataset and models: Towards image annotations and accurate vision models for Indian traffic," arXiv:2511.02563, 2025. [Online]. Available: https://arxiv.org/abs/2511.02563

[5] Ultralytics, "Ultralytics YOLO11." Accessed: Dec. 8, 2026. [Online]. Available: https://docs.ultralytics.com/models/yolo11/

[6] Y. Zhao et al., "DETRs beat YOLOs on real-time object detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 16965–16974, doi: 10.1109/CVPR52733.2024.01605.

[7] Y. G. Bihanda, C. Fatichah, and A. Yuniarti, "Multi-vehicle tracking and counting framework in average daily traffic survey using RT-DETR and ByteTrack," *IEEE Access*, vol. 12, pp. 121723–121737, 2024, doi: 10.1109/ACCESS.2024.3453249.

[8] Z. Zheng, J. Zhao, J. Fan, R. Bai, J. Zhao, and J. Liu, "A complex roadside object detection model based on multi-scale feature pyramid network," *Scientific Reports*, vol. 15, Art. no. 15992, 2025, doi: 10.1038/s41598-025-99544-1.

[9] Z. Luo et al., "MIO-TCD: A new benchmark dataset for vehicle classification and localization," *IEEE Transactions on Image Processing*, vol. 27, no. 10, pp. 5129–5141, 2018, doi: 10.1109/TIP.2018.2848705.

[10] J. Zhu, X. Li, P. Jin, Q. Xu, Z. Sun, and X. Song, "MME-YOLO: Multi-sensor multi-level enhanced YOLO for robust vehicle detection in traffic surveillance," *Sensors*, vol. 21, no. 1, Art. no. 27, 2021, doi: 10.3390/s21010027.

[11] D. Yu, Z. Yuan, X. Wu, Y. Wang, and X. Liu, "Real-time monitoring method for traffic surveillance scenarios based on enhanced YOLOv7," *Applied Sciences*, vol. 14, no. 16, Art. no. 7383, 2024, doi: 10.3390/app14167383.

[12] M. Zhang and Z. Zhang, "Research on vehicle target detection method based on improved YOLOv8," *Applied Sciences*, vol. 15, no. 10, Art. no. 5546, 2025, doi: 10.3390/app15105546.

[13] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in *Computer Vision – ECCV 2020*, 2020, pp. 213–229, doi: 10.1007/978-3-030-58452-8_13.

[14] G. Varma, A. Subramanian, A. Namboodiri, M. Chandraker, and C. V. Jawahar, "IDD: A dataset for exploring problems of autonomous navigation in unconstrained environments," in *Proc. IEEE Winter Conf. Applications of Computer Vision (WACV)*, 2019, pp. 1743–1751, doi: 10.1109/WACV.2019.00190.

[15] P. K. Khoba, C. Parikh, R. Saluja, R. K. Sarvadevabhatla, and C. V. Jawahar, "A fine-grained vehicle detection (FGVD) dataset for unconstrained roads," in *Proc. 13th Indian Conf. Computer Vision, Graphics and Image Processing (ICVGIP)*, 2022, Art. no. 83, doi: 10.1145/3571600.3571626.

[16] B. A. Paranjape and A. A. Naik, "DATS_2022: A versatile Indian dataset for object detection in unstructured traffic conditions," *Data in Brief*, vol. 43, Art. no. 108470, 2022, doi: 10.1016/j.dib.2022.108470.

[17] Ultralytics, "Baidu's RT-DETR: A vision transformer-based real-time object detector." Accessed: Dec. 8, 2026. [Online]. Available: https://docs.ultralytics.com/models/rtdetr/
