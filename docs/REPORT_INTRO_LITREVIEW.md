# Report text: Introduction and Literature Review

Report-ready text for the Google Doc (issues #19, #23 and #24), built from [PROBLEM_AND_OBJECTIVES.md](PROBLEM_AND_OBJECTIVES.md), [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md) and the owners' literature files. These two sections come first in the report, so the references are numbered [1] to [17] in order of first citation, as IEEE style needs. Later sections continue from [18]. Every number in Table 1 comes from the owner's notes file named in [SURVEILLANCE_LITERATURE.md](SURVEILLANCE_LITERATURE.md).

## INTRODUCTION

Traffic surveillance cameras are now common in large cities, but the volume of video exceeds what operators can watch. Automatic vehicle detection turns these feeds into counts, flows and alerts, and every such statistic depends on the accuracy of the detector [1], [2]. Most detectors are developed on general datasets such as COCO or on traffic benchmarks with a few vehicle classes [3]. Traffic in Indian cities is different: three-wheelers, two-wheelers, tempo-travellers and light commercial vehicles mix with cars and buses in dense, overlapping scenes. The UVH-26 dataset, collected from about 2,800 CCTV cameras in Bengaluru with 14 vehicle classes, makes it possible to study detection in this setting [4].

Two families of real-time detectors are candidates for such a system: one-stage CNN detectors such as YOLO11 [5] and transformer-based detectors such as RT-DETR [6]. Published comparisons between them use different data and protocols and do not agree [6]–[8]. This study compares YOLO11s and RT-DETR-l on UVH-26 under a camera-view split that puts each camera view in only one of the training and test sets, with three training seeds per model and speed measured on one machine. It also measures the gain from fine-tuning over a COCO-pretrained model, the effect of the label consensus method and the cost of a smaller YOLO model, and it delivers a Gradio application that runs the detectors on uploaded images and videos.

### Problem Statement

Indian city traffic is hard for detectors for four reasons. First, it contains classes that general datasets do not have: COCO, on which most detectors are pretrained, has no three-wheeler, tempo-traveller or light commercial vehicle class. Second, several classes look alike, such as hatchback, sedan, SUV and MUV, or van, tempo-traveller and mini-bus. Third, traffic is dense and mixed, so vehicles occlude each other and distant two-wheelers are small. Occlusion in dense traffic was the main error source of an earlier CCTV counting system [1]. Fourth, a fixed camera sees the same background in thousands of frames, so test scores are inflated when frames of one camera appear in both training and test data, and UVH-26 releases no camera identifiers to prevent this.

A traffic surveillance system in an Indian city therefore needs a vehicle detector that is accurate on local, mixed vehicle classes and fast enough to run on camera feeds. Published comparisons of CNN and transformer detectors use different datasets, splits and hardware, give mixed results, and do not cover Indian mixed traffic. It is also unclear how much fine-tuning on local data adds over a COCO-pretrained model, whether the way crowd labels are combined changes the results, and how much accuracy a smaller model gives up. This project answers these questions with a controlled comparison on UVH-26 and shows the result in a working Gradio application.

### Research Objectives

1. **O1.** Compare YOLO11s and RT-DETR-l, both fine-tuned from COCO weights, on the same held-out UVH-26 test set, using mAP@0.5:0.95, mAP@0.5, precision, recall, F1, per-class AP and AP by object size (mean ± standard deviation over three seeds, with paired bootstrap confidence intervals over camera-view groups), and latency, FPS, parameters and model size on one reference machine.
2. **O2.** Measure what fine-tuning on UVH-26 adds over a COCO-pretrained YOLO11s, using mAP@0.5:0.95 and mAP@0.5 on the five classes both models share (car, bus, truck, motorcycle and bicycle) under one published class map.
3. **O3.** Test whether the label consensus method, majority vote (MV) or STAPLE (ST), changes YOLO11s results, by scoring MV-trained and ST-trained models on both test label sets, paired by seed.
4. **O4.** Measure the accuracy and speed trade-off between YOLO11n and YOLO11s for deployment on smaller hardware, as the difference in mAP@0.5:0.95 against the change in FPS, parameters and model size.
5. **O5.** Find which classes, object sizes and scenes cause the most errors for the O1 models, using a confusion matrix, false-positive and false-negative examples, AP by object size, and results for crowded and sparse scenes.
6. **O6.** Provide a Gradio application that detects vehicles in an uploaded image or video, shows the annotated output, the count per class, each detection's confidence and the inference time, and gives a clear message for each invalid input.

## LITERATURE REVIEW

Vision-based traffic surveillance systems usually combine a CNN detector with tracking and counting. Fedorov et al. counted vehicles by direction at one crossroad with Faster R-CNN and SORT, with an average counting error (MAPE) of 7.25% against human counts [1], and Chen et al. ran YOLOv5 and Faster R-CNN over about 800 UK traffic cameras to estimate activity [2]. Benchmarks such as UA-DETRAC [3] and MIO-TCD [9] standardized vehicle detection from fixed cameras, and most YOLO-based improvements are reported on UA-DETRAC [10]–[12]. Transformer detectors offer an alternative: DETR removed hand-designed components such as non-maximum suppression (NMS) [13], and RT-DETR made the design fast enough for real-time use [6]. Results on traffic data are mixed: RT-DETR led in a roadside CCTV study [7], while YOLO11s scored higher than RT-DETR-R18 on UA-DETRAC [8]. These benchmarks have few vehicle classes and structured traffic. Indian datasets capture mixed traffic [14]–[16] but mostly from moving vehicles, while UVH-26 provides a large set of frames from fixed city cameras with India-specific classes [4]. Table 1 summarizes these studies. The values come from each paper's own evaluation. Datasets, labels, splits, IoU thresholds and hardware differ, so they are context and not baselines for this study.

*Table 1. Comparison of related studies*

| Ref. | Study | Dataset | Method | Metrics | Reported result | Limitation for this study |
| --- | --- | --- | --- | --- | --- | --- |
| [1] | Fedorov et al. (2019) | One CCTV camera at a crossroad in Russia, 982 frames | Faster R-CNN, SORT tracking and counting | AP, counting MAPE | AP 59.2, MAPE 7.25% | One camera, same view in training and validation |
| [2] | Chen et al. (2021) | About 800 UK traffic cameras, one image every 10 minutes | Vision API, Faster R-CNN, YOLOv5s/x, ensemble | mAP by object size, ms per image, count correlation | YOLOv5s 14 ms per image, correlation up to 0.96 | Low resolution, accuracy hard to measure |
| [3] | Wen et al. (2020), UA-DETRAC | 100 videos from 24 locations in China, 4 classes | Joint detection and tracking benchmark | AP at IoU 0.7, MOT metrics | Best detector 85.35% AP | Few classes, structured traffic |
| [4] | Sharma et al. (2025), UVH-26 | 26,646 frames from about 2,800 Bengaluru CCTV cameras, 14 classes | YOLO and DETR variants fine-tuned on UVH-26 | mAP at IoU 0.50, 0.75 and 0.50:0.95 | Domain fine-tuning beats COCO-only baselines | 06:00–18:00 capture, one city, no camera IDs |
| [6] | Zhao et al. (2024), RT-DETR | COCO val2017 | Hybrid encoder, query selection, no NMS | COCO AP, FPS on T4 | RT-DETR-R50 53.1 AP at 108 FPS, YOLOv8-L 52.9 AP at 71 FPS | ResNet models, not RT-DETR-l, COCO speed |
| [7] | Bihanda et al. (2024) | Roadside CCTV survey, 46,610 frames, 12 classes, day and night | RT-DETR and ByteTrack, compared with YOLOX and YOLOv9 | mAP@0.5, mAP@0.5:0.95, F1, counting | RT-DETR-R101 0.891 mAP@0.5:0.95, best in the study | Frame-level split, R101 not real-time |
| [8] | Zheng et al. (2025), YOLO-RC | UA-DETRAC sample, DAIR-V2X-I | Modified YOLOv8, baselines include YOLO11s and RT-DETR-R18 | mAP@0.5, mAP@0.5:0.95, parameters | UA-DETRAC: YOLO11s 77.3%, RT-DETR-R18 76.1% mAP@0.5:0.95 | No FPS, no repeated seeds |
| [9] | Luo et al. (2018), MIO-TCD | 786,702 frames from North American traffic cameras, 11 classes | Classification and localization benchmark | Accuracy, Kappa, mAP | Over 96% accuracy, 77% localization mAP | North American classes |
| [10] | Zhu et al. (2021), MME-YOLO | LSVH, UA-DETRAC, private roadside data | E-YOLO with cross-level attention and sensor fusion | mAP, AP by scale, FPS | 92.99% mAP at 28.89 FPS on UA-DETRAC | Fusion needs sensors beyond RGB |
| [11] | Yu et al. (2024), ETS-YOLOv7 | UA-DETRAC | YOLOv7 with attention and a weighted IoU loss | mAP@0.5:0.95, FPS, per-class AP | 90.2% mAP@0.5:0.95 at 149 FPS | Coarse classes, hardware-specific speed |
| [12] | Zhang and Zhang (2025), YOLO-AL | UA-DETRAC | YOLOv8n with ADown and a light shared head | mAP@0.5, parameters, FLOPs, FPS | 92.0% mAP@0.5, 2.0 M parameters, 289.6 FPS | IoU 0.5 only, not tested on mixed traffic |
| [13] | Carion et al. (2020), DETR | COCO 2017 | Transformer set prediction, no NMS | COCO AP, AP by size, FPS | 42.0 AP, small-object AP 20.5 against 26.6 for Faster R-CNN | 500-epoch schedule, weak on small objects |
| [14] | Varma et al. (2019), IDD | 10,004 images from Indian driving sequences, 34 classes | Semantic segmentation benchmark | mIoU, AP (instance segmentation) | DRN-D-38 66.6% mIoU at level 3, a Cityscapes-trained model drops from 76 to 34 mIoU on IDD | Vehicle-mounted view, segmentation |
| [15] | Khoba et al. (2022), FGVD | 5,502 Indian road images, 210 fine-grained labels | Detection with hierarchical classification | mAP per label level | YOLOv5l 61.70%, 42.40% and 32.75% mAP at levels 1–3 | Moving camera, make and model labels |
| [16] | Paranjape and Naik (2022), DATS_2022 | Indian urban, rural and highway scenes, 1,000 public images, 45 classes | Dataset paper | None standardized | No detector benchmark | Small public subset, phone camera |

### Research Gap and Technique Justification

Three gaps follow from Table 1. First, surveillance systems are built and tested on one place at a time. Fedorov et al. use one camera [1], Chen et al. use UK feeds sampled every 10 minutes [2], and most YOLO-based vehicle detection studies report on UA-DETRAC [8], [10]–[12], which has four classes and structured traffic [3]. MIO-TCD has more classes, but they are North American [9]. None of these covers the vehicle mix of South Asian cities, such as three-wheelers, tempo-travellers and light commercial vehicles. UVH-26 does [4], and the Indian datasets before it are mostly moving-camera views [14]–[16]. Second, the comparison of CNN and transformer detectors on surveillance data is not settled. RT-DETR beats YOLO models of similar speed on COCO [6] and led in one roadside CCTV study [7], but YOLO11s beat the smaller RT-DETR-R18 on UA-DETRAC [8]. These studies use different splits, schedules and hardware, and none uses UVH-26's mixed classes. Third, leakage control and run-to-run variation receive little attention. Fedorov et al. validate on frames from the camera view they train on [1], Bihanda et al. describe an 80/20 split of video frames [7], and Zheng et al. describe neither repeated seeds nor a split by video sequence [8]. UA-DETRAC splits by video sequence [3], but UVH-26 has no camera identifiers, so views have to be grouped another way.

This study addresses these gaps with a controlled comparison of YOLO11s and RT-DETR-l on UVH-26, using a camera-view split, three seeds per model and speed measured on one machine. YOLO11 and RT-DETR were chosen for four reasons. They represent the two main families of real-time detectors: YOLO11 is a one-stage CNN detector that relies on NMS, while RT-DETR is a transformer detector that predicts a set of boxes without NMS [6]. Both target real-time use, which a surveillance system needs. RT-DETR was designed for real-time speed [6], unlike the original DETR with its long training schedule and weak small-object accuracy [13], and YOLO models are the usual choice in vehicle detection studies [2], [8], [10]–[12]. The literature does not predict which family wins on this kind of data, as the second gap shows. Finally, the Ultralytics library provides both models with COCO-pretrained weights [5], [17], so data loading, augmentation and evaluation are identical for both. The two models still differ in size and use different learning rates, which the Methodology reports.

## REFERENCES (first 17)

[1] A. Fedorov, K. Nikolskaia, S. Ivanov, V. Shepelev, and A. Minbaleev, "Traffic flow estimation with data from a video surveillance camera," *Journal of Big Data*, vol. 6, Art. no. 73, 2019, doi: 10.1186/s40537-019-0234-z.

[2] L. Chen, I. Grimstead, D. Bell, J. Karanka, L. Dimond, P. James, L. Smith, and A. Edwardes, "Estimating vehicle and pedestrian activity from town and city traffic cameras," *Sensors*, vol. 21, no. 13, Art. no. 4564, 2021, doi: 10.3390/s21134564.

[3] L. Wen, D. Du, Z. Cai, Z. Lei, M.-C. Chang, H. Qi, J. Lim, M.-H. Yang, and S. Lyu, "UA-DETRAC: A new benchmark and protocol for multi-object detection and tracking," *Computer Vision and Image Understanding*, vol. 193, Art. no. 102907, 2020, doi: 10.1016/j.cviu.2020.102907.

[4] A. Sharma et al., "The Urban Vision Hackathon dataset and models: Towards image annotations and accurate vision models for Indian traffic," arXiv:2511.02563, 2025. [Online]. Available: https://arxiv.org/abs/2511.02563

[5] Ultralytics, "Ultralytics YOLO11." Accessed: Dec. 8, 2026. [Online]. Available: https://docs.ultralytics.com/models/yolo11/

[6] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, "DETRs beat YOLOs on real-time object detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 16965–16974, doi: 10.1109/CVPR52733.2024.01605.

[7] Y. G. Bihanda, C. Fatichah, and A. Yuniarti, "Multi-vehicle tracking and counting framework in average daily traffic survey using RT-DETR and ByteTrack," *IEEE Access*, vol. 12, pp. 121723–121737, 2024, doi: 10.1109/ACCESS.2024.3453249.

[8] Z. Zheng, J. Zhao, J. Fan, R. Bai, J. Zhao, and J. Liu, "A complex roadside object detection model based on multi-scale feature pyramid network," *Scientific Reports*, vol. 15, Art. no. 15992, 2025, doi: 10.1038/s41598-025-99544-1.

[9] Z. Luo, F. Branchaud-Charron, C. Lemaire, J. Konrad, S. Li, A. Mishra, A. Achkar, J. Eichel, and P.-M. Jodoin, "MIO-TCD: A new benchmark dataset for vehicle classification and localization," *IEEE Transactions on Image Processing*, vol. 27, no. 10, pp. 5129–5141, 2018, doi: 10.1109/TIP.2018.2848705.

[10] J. Zhu, X. Li, P. Jin, Q. Xu, Z. Sun, and X. Song, "MME-YOLO: Multi-sensor multi-level enhanced YOLO for robust vehicle detection in traffic surveillance," *Sensors*, vol. 21, no. 1, Art. no. 27, 2021, doi: 10.3390/s21010027.

[11] D. Yu, Z. Yuan, X. Wu, Y. Wang, and X. Liu, "Real-time monitoring method for traffic surveillance scenarios based on enhanced YOLOv7," *Applied Sciences*, vol. 14, no. 16, Art. no. 7383, 2024, doi: 10.3390/app14167383.

[12] M. Zhang and Z. Zhang, "Research on vehicle target detection method based on improved YOLOv8," *Applied Sciences*, vol. 15, no. 10, Art. no. 5546, 2025, doi: 10.3390/app15105546.

[13] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, "End-to-end object detection with transformers," in *Computer Vision – ECCV 2020*, 2020, pp. 213–229, doi: 10.1007/978-3-030-58452-8_13.

[14] G. Varma, A. Subramanian, A. Namboodiri, M. Chandraker, and C. V. Jawahar, "IDD: A dataset for exploring problems of autonomous navigation in unconstrained environments," in *Proc. IEEE Winter Conf. Applications of Computer Vision (WACV)*, 2019, pp. 1743–1751.

[15] P. K. Khoba, C. Parikh, R. Saluja, R. K. Sarvadevabhatla, and C. V. Jawahar, "A fine-grained vehicle detection (FGVD) dataset for unconstrained roads," in *Proc. 13th Indian Conf. Computer Vision, Graphics and Image Processing (ICVGIP)*, 2022, Art. no. 83, doi: 10.1145/3571600.3571626.

[16] B. A. Paranjape and A. A. Naik, "DATS_2022: A versatile Indian dataset for object detection in unstructured traffic conditions," *Data in Brief*, vol. 43, Art. no. 108470, 2022, doi: 10.1016/j.dib.2022.108470.

[17] Ultralytics, "Baidu's RT-DETR: A vision transformer-based real-time object detector." Accessed: Dec. 8, 2026. [Online]. Available: https://docs.ultralytics.com/models/rtdetr/

## Before it goes in

- [9] still needs its volume, issue and pages from IEEE Xplore (the notes file has only the DOI).
- Table 1 shortens the owners' rows. wan4qil checked the dataset rows ([4], [14]–[16]) in #41. Zikri809 and Qee110 should check the transformer rows ([6]–[8], [13]) and the YOLO rows ([10]–[12]).
