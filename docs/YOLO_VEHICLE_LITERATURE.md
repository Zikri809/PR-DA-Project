# YOLO studies for vehicle detection

The values below come from the papers' own evaluations. Differences in labels, datasets, hardware and timing protocols limit direct numerical comparisons. The UVH-26 experiments address the comparison on one frozen image split and one reference machine.

| Study | Dataset | Method | Metrics | Reported result | Limitation for this project |
| --- | --- | --- | --- | --- | --- |
| Zhu et al. [1] | LSVH and UA-DETRAC for the image-detector experiment, plus a private roadside dataset for sensor fusion | E-YOLO adds cross-level attention and an ensemble inference head to a YOLO detector. MME-YOLO extends the system with roadside sensor fusion. | mAP, scale-specific AP and FPS | On UA-DETRAC, E-YOLO reached 92.99% mAP and 28.89 FPS. YOLOv3 reached 88.11% mAP and 51.26 FPS in the same paper (Tables 1–2). | The private sensor-fusion results require inputs beyond UVH-26 RGB frames. The source's scale bins and mAP protocol should be kept separate from our COCO metrics. |
| Yu et al. [2] | UA-DETRAC | ETS-YOLOv7 adds convolutional attention, lightweight feature aggregation and a weighted IoU loss. | mAP@0.5:0.95, FPS and per-class AP | ETS-YOLOv7 reached 90.2% mAP@0.5:0.95 and 149 FPS in the authors' comparison (Table 3). In the ablation, the base model reached 87.2% and 156 FPS (Table 1). | UA-DETRAC's car, bus, van and other categories provide less granularity than UVH-26. The reported throughput depends on the study's hardware and pipeline. |
| Zhang and Zhang [3] | UA-DETRAC | YOLO-AL modifies YOLOv8n with ADown and a lightweight shared convolutional detection head. | mAP@0.5, parameters, FLOPs and FPS | YOLO-AL reached 92.0% mAP@0.5, 2.0 million parameters and 289.6 FPS versus 90.0%, 3.0 million and 252.0 FPS for YOLOv8n (Table 5). | The main comparison reports AP at IoU 0.50. The accuracy gain needs a stricter localization test and independent evaluation on mixed traffic before it can inform UVH-26 deployment. |

## IEEE references

[1] J. Zhu, X. Li, P. Jin, Q. Xu, Z. Sun, and X. Song, “MME-YOLO: Multi-sensor multi-level enhanced YOLO for robust vehicle detection in traffic surveillance,” *Sensors*, vol. 21, no. 1, Art. no. 27, 2021, doi: [10.3390/s21010027](https://doi.org/10.3390/s21010027).

[2] D. Yu, Z. Yuan, X. Wu, Y. Wang, and X. Liu, “Real-time monitoring method for traffic surveillance scenarios based on enhanced YOLOv7,” *Applied Sciences*, vol. 14, no. 16, Art. no. 7383, 2024, doi: [10.3390/app14167383](https://doi.org/10.3390/app14167383).

[3] M. Zhang and Z. Zhang, “Research on vehicle target detection method based on improved YOLOv8,” *Applied Sciences*, vol. 15, no. 10, Art. no. 5546, 2025, doi: [10.3390/app15105546](https://doi.org/10.3390/app15105546).
