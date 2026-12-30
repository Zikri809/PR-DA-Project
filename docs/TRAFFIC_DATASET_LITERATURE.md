# Traffic Dataset Literature Notes

Prepared for GitHub issue #11. These four sources were opened and checked.
The comparison rows below can be forwarded to Naszrul-NZL for the report's
related-work table.

## Comparison rows

| Study | Dataset and setting | Task / evaluation | Limitation or relevance to this project |
|---|---|---|---|
| Sharma et al. (2025), UVH-26 | 26,646 1080p frames sampled from about 2,800 Bengaluru Safe-City CCTV cameras. It has 14 India-specific vehicle classes, 316,220 MV and approximately 283,000 ST consensus boxes. | The technical report evaluates multiple YOLO and DETR variants using mAP at IoU 0.50, 0.75, and 0.50:0.95. It reports gains from domain-specific fine-tuning over COCO-only baselines. On all 14 classes of its private test set, RT-DETR-S scores 0.536 mAP@0.5:0.95 and YOLO11-S 0.339 (Table 7). Each model has one score, and no speed is given. | Directly matches fixed urban traffic cameras and mixed Indian vehicle categories. The release contains daytime footage from one city and gives no camera IDs. The paper says camera text overlays are hidden, but some images in our subset still show parts of timestamps or location names. The project therefore derives approximate groups from image appearance. |
| Varma et al. (2019), IDD | 10,004 images from 182 driving sequences on Indian roads, with 34 semantic classes and unstructured road conditions. | Semantic segmentation and analysis of a four-level label hierarchy; the paper reports lower accuracy for existing segmentation methods than on structured benchmarks. | Useful evidence that Indian traffic differs from structured-road benchmarks. Images are vehicle-mounted driving views and the task is segmentation, so it is not a direct fixed-camera detection comparison. |
| Khoba et al. (2022), FGVD | 5,502 unconstrained road-scene images from a moving vehicle camera, with 210 fine-grained labels organized hierarchically. | Detection and hierarchical classification; the reported YOLOv5l baseline mAP is 61.70%, 42.40%, and 32.75% at levels 1, 2, and 3. | Shows fine-grained classes and occlusion are difficult; its camera viewpoint and make/model hierarchy differ from UVH-26’s static surveillance and broad vehicle classes. |
| Paranjape and Naik (2022), DATS_2022 | Indian urban, rural, and highway scenes collected in Maharashtra; the public Mendeley release includes 1,000 of the reported 10,000+ images, with 45 object classes and bounding-box annotations. | Dataset paper describing localization-oriented images and XML, TXT, and JSON labels; it does not establish a standardized detector benchmark comparable to the project’s fixed test split. | Covers varied road conditions and local road users, but the public subset is small, captured from a moving phone camera, and differs from city surveillance CCTV. |

## Synthesis for the report

Prior Indian-road datasets show why evaluation on generic vehicle categories alone can miss the traffic mix found in South Asia. IDD and DATS_2022 emphasize unstructured, moving-camera road scenes, while FGVD adds fine-grained vehicle identity labels. UVH-26 is the closest match to this project because its source images are fixed traffic-camera frames and its labels include India-specific vehicle types. That match does not remove the need for leakage control: UVH-26 releases no camera identifiers, and the current study can only group views by image appearance (ORB keypoint matching, see [SPLITS.md](SPLITS.md)).

The published scores in these papers come from different datasets, label definitions, splits, model versions, and evaluation protocols. They are context for the dataset choice, not direct baselines for the project's controlled YOLO11 / RT-DETR comparison.

## IEEE references

[1] A. Sharma et al., “The Urban Vision Hackathon Dataset and Models: Towards Image Annotations and Accurate Vision Models for Indian Traffic,” arXiv:2511.02563, 2025. [Online]. Available: https://arxiv.org/abs/2511.02563

[2] G. Varma, A. Subramanian, A. Namboodiri, M. Chandraker, and C. V. Jawahar, “IDD: A Dataset for Exploring Problems of Autonomous Navigation in Unconstrained Environments,” in Proc. IEEE Winter Conf. Applications of Computer Vision (WACV), 2019, pp. 1743–1751. [Online]. Available: https://arxiv.org/abs/1811.10200

[3] P. K. Khoba, C. Parikh, R. Saluja, R. K. Sarvadevabhatla, and C. V. Jawahar, “A Fine-Grained Vehicle Detection (FGVD) Dataset for Unconstrained Roads,” in Proc. 13th Indian Conf. Computer Vision, Graphics and Image Processing (ICVGIP), 2022, Art. no. 83. doi: 10.1145/3571600.3571626.

[4] B. A. Paranjape and A. A. Naik, “DATS_2022: A versatile Indian dataset for object detection in unstructured traffic conditions,” Data in Brief, vol. 43, Art. no. 108470, 2022, doi: 10.1016/j.dib.2022.108470.
