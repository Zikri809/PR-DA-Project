# Transformer detectors and vehicle detection

The values below come from the papers' own evaluations. Differences in labels, datasets, hardware and timing protocols limit direct numerical comparisons. Experiment E1 compares YOLO11s with RT-DETR-l on one frozen UVH-26 split.

| Study | Dataset | Method | Metrics | Reported result | Limitation for this project |
| --- | --- | --- | --- | --- | --- |
| Carion et al. [1] | COCO 2017 | DETR treats detection as set prediction. It uses a CNN backbone, a transformer encoder and decoder, and bipartite matching. It needs no anchors and no non-maximum suppression (NMS). | COCO AP, AP by object size, parameters, GFLOPs and FPS | DETR with ResNet-50 reached 42.0 AP, 28 FPS and 41 million parameters. Faster R-CNN-FPN+ also reached 42.0 AP. DETR had lower small-object AP, 20.5 versus 26.6 (Table 1). | The comparison used a 500-epoch schedule, which is far above our 50-epoch plan. Weak small-object AP matters for distant two-wheelers in traffic frames. |
| Zhao et al. [2] | COCO val2017, plus Objects365 for pretraining experiments | RT-DETR adds a hybrid encoder (attention inside one scale, convolution across scales) and a new query selection step. It keeps the NMS-free output. | COCO AP, AP by object size, parameters, GFLOPs and end-to-end FPS on a T4 GPU | RT-DETR-R50 reached 53.1 AP at 108 FPS. YOLOv8-L reached 52.9 AP at 71 FPS (Table 2). | The authors state that small-object performance is still below strong real-time detectors. The table covers ResNet models, not the HGNetv2 model "L" that we train. COCO speed does not transfer to our hardware. |
| Bihanda et al. [3] | Roadside CCTV frames from a daily traffic survey: 46,610 frames, 12 vehicle classes, day and night | RT-DETR detection with ByteTrack tracking for vehicle counting. The detector is compared with YOLOX and YOLOv9. | mAP@0.5, mAP@0.5:0.95, F1, per-class AP and counting accuracy | RT-DETR with ResNet-101 reached 0.992 mAP@0.5 and 0.891 mAP@0.5:0.95, the best mAP@0.5:0.95 in the comparison. YOLOv9-e was better on the pickup, bus and truck classes. The authors state that RT-DETR-R101 was not fast enough for real-time video. | The text describes an 80/20 split of video frames and does not mention a split by video or camera, so similar frames may be in both sets. RT-DETR-R101 has 76 million parameters [2], more than twice the 32 million of RT-DETR-l [5]. Only values stated in the text are quoted here, because the result tables were not readable in the copy we checked. |
| Zheng et al. [4] | UA-DETRAC (5,435 sampled frames) and DAIR-V2X-I roadside images | The paper proposes YOLO-RC, a modified YOLOv8, and compares it with other detectors that include RT-DETR-R18 and YOLO11s. | mAP@0.5, mAP@0.5:0.95 and parameters | On UA-DETRAC, YOLO11s reached 77.3% mAP@0.5:0.95 with 9.94 million parameters. RT-DETR-R18 reached 76.1% with 19.88 million (Table 3). On DAIR-V2X-I, the values were 64.2% and 59.9% (Table 2). | RT-DETR-R18 is not RT-DETR-l. The comparison tables give no FPS. The paper does not describe repeated seeds, separate tuning for RT-DETR, or a split by video sequence. Its hardware description and reference list contain errors, so treat its baselines with caution. |

## Why RT-DETR-l is the transformer model in E1

E1 needs a detector that differs in design from YOLO11s and still fits a surveillance use case. DETR gives that design: set prediction with attention and no NMS [1]. Its long training schedule and weak small-object AP make the original model a poor choice for this project [1]. RT-DETR keeps the set-prediction design and targets real-time speed [2]. We use RT-DETR-l, the HGNetv2 model that the first preprint reports at 53.0 AP, 114 FPS on a T4 GPU, 32 million parameters and 110 GFLOPs [5]. Ultralytics provides it with COCO weights [6], so both E1 models use the same data pipeline and metrics. It also trained on our 6 GB GPU at batch 4 (see [EXPERIMENTS.md](EXPERIMENTS.md)).

The choice has limits that the report must state.

- The two models are not matched in size. Ultralytics lists YOLO11s at 9.4 million parameters and 21.6 GFLOPs [7]. E1 compares two practical models and cannot assign a difference to attention alone.
- The literature does not settle the winner. RT-DETR led in the CCTV study [3] and in the UVH-26 report (arXiv:2511.02563), but YOLO11s scored higher than the smaller RT-DETR-R18 in the roadside study [4].
- E1 uses initial learning rate 0.001 for YOLO11s and 0.0001 for RT-DETR-l, the rate its authors use [2]. Neither rate was tuned on our data.

## IEEE references

[1] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko, “End-to-end object detection with transformers,” in *Computer Vision – ECCV 2020*, 2020, pp. 213–229, doi: [10.1007/978-3-030-58452-8_13](https://doi.org/10.1007/978-3-030-58452-8_13). Checked text: [arXiv:2005.12872v3](https://arxiv.org/abs/2005.12872).

[2] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, “DETRs beat YOLOs on real-time object detection,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 16965–16974, doi: [10.1109/CVPR52733.2024.01605](https://doi.org/10.1109/CVPR52733.2024.01605). Checked text: [arXiv:2304.08069v3](https://arxiv.org/abs/2304.08069).

[3] Y. G. Bihanda, C. Fatichah, and A. Yuniarti, “Multi-vehicle tracking and counting framework in average daily traffic survey using RT-DETR and ByteTrack,” *IEEE Access*, vol. 12, pp. 121723–121737, 2024, doi: [10.1109/ACCESS.2024.3453249](https://doi.org/10.1109/ACCESS.2024.3453249).

[4] Z. Zheng, J. Zhao, J. Fan, R. Bai, J. Zhao, and J. Liu, “A complex roadside object detection model based on multi-scale feature pyramid network,” *Scientific Reports*, vol. 15, Art. no. 15992, 2025, doi: [10.1038/s41598-025-99544-1](https://doi.org/10.1038/s41598-025-99544-1).

[5] W. Lv, S. Xu, Y. Zhao, G. Wang, J. Wei, C. Cui, Y. Du, Q. Dang, and Y. Liu, “DETRs beat YOLOs on real-time object detection,” arXiv:2304.08069v1, 2023. [Online]. Available: [https://arxiv.org/abs/2304.08069v1](https://arxiv.org/abs/2304.08069v1)

[6] Ultralytics, “Baidu's RT-DETR: A vision transformer-based real-time object detector.” Accessed: Dec. 8, 2026. [Online]. Available: [https://docs.ultralytics.com/models/rtdetr/](https://docs.ultralytics.com/models/rtdetr/)

[7] Ultralytics, “Ultralytics YOLO11.” Accessed: Dec. 8, 2026. [Online]. Available: [https://docs.ultralytics.com/models/yolo11/](https://docs.ultralytics.com/models/yolo11/)
