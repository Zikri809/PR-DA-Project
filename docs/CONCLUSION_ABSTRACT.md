# Conclusion and Abstract draft

Prepared for issue #5. This is the source text for the Conclusion and the Abstract of the Google Doc. The table at the end names the file and key of every result number. Other facts come from `docs/DATASET.md` or from `args.yaml` and are named in the text. Text in `[PENDING: ...]` brackets marks a result that does not exist yet. Do not remove a marker until the result is in `results/`. Run `python src/check_report_format.py` to list the markers that remain.

Notes for the group, which do not go into the report:

- The E1, E2 and E3 values are the `src/stats.py` values, as in Tables 4 to 7 of `results/report/`. The E4 values are still the Ultralytics validator values from `metrics.json`. Replace them when `src/stats.py` has run for E4. Do not compare an E4 value with a `src/stats.py` value.
- Name the metric whenever the report names a winner, because the ranking of the two models depends on the metric.
- E1, E3, E4 and the fine-tuned half of E2 have three seeds. The COCO baseline has no training, so it has one run.
- Use the terms majority vote (MV) and STAPLE (ST) in the same way throughout.

## Abstract (draft)

Automatic vehicle detection from fixed CCTV cameras supports traffic counting and monitoring. Indian city traffic is hard for this task, because it mixes vehicle classes that general datasets do not have. This study compares a one-stage CNN detector (YOLO11s) and a transformer detector (RT-DETR-l) on a subset of UVH-26, a dataset of 14 vehicle classes from Bengaluru CCTV cameras. The images are split by camera view to reduce leakage, and each model is fine-tuned with three seeds. On 396 held-out test images, RT-DETR-l reached 51.74% mAP@0.5:0.95 and YOLO11s reached 44.91%, a difference of 6.83 points (95% interval 4.28 to 8.90). At a fixed confidence of 0.25, YOLO11s had the higher F1 score (72.58% against 61.79%), because RT-DETR-l had lower precision. Fine-tuning raised YOLO11s by 23.95 points over its COCO weights on five shared classes. Two label consensus methods gave no clear difference. [PENDING: one sentence on speed from `src/benchmark.py`.] A Gradio application runs the models on uploaded images and videos.

Keywords: vehicle detection, traffic surveillance, YOLO11, RT-DETR, UVH-26, mixed traffic

## Conclusion

On the held-out test set, RT-DETR-l scored higher mAP@0.5:0.95 than YOLO11s, with 51.74 ± 0.95% against 44.91 ± 0.62% over three seeds. The difference is 6.83 points, and its 95% interval from the camera-view bootstrap runs from 4.28 to 8.90. The interval excludes zero, so the test images support a real advantage for these trained models. The ranking depends on the metric. Pooled over all boxes at confidence 0.25 and IoU 0.5, RT-DETR-l had recall 91.73% but precision 46.59%, which gives F1 61.79%. YOLO11s had precision 65.84%, recall 80.87% and F1 72.58%. A system that counts vehicles at this fixed threshold would see many more false alarms from RT-DETR-l unless it raises the threshold. RT-DETR-l also had the higher mean AP on small objects, 45.81 ± 2.39% against 41.64 ± 4.08%, but the spread over seeds is large and the test set has only 184 small boxes. [PENDING: the latency and FPS from `src/benchmark.py`.]

Two of the other three comparisons are complete. Fine-tuning has the largest effect in this study. On the five shared classes, YOLO11s rose from 37.78% mAP@0.5:0.95 with COCO weights to 61.74 ± 0.33% after fine-tuning, a gain of 23.95 points (95% interval 21.35 to 26.73). Part of the gain on two-wheelers and bicycles comes from the labels, because UVH-26 boxes include the rider and COCO boxes do not. For label consensus, the ST-trained model scored 0.45 points higher on MV labels (interval -1.18 to 1.70) and 0.84 points higher on ST labels (interval -0.37 to 1.79). Both intervals include zero, so the test shows no clear difference. It does not prove that the two label sets are equal. For model size, YOLO11n scored 39.75 ± 0.26% against 44.89 ± 0.63% for YOLO11s, both from the Ultralytics validator. [PENDING: the E4 interval from `src/stats.py`, and the speed, parameter and size figures that show what this loss buys.]

The results have limits that the reader must keep in mind. The test set has 396 images from one city, captured in one month between 06:00 and 18:00. The only dark scenes are 56 greyscale low-light frames in the subset. The camera-view split rests on image matching, because UVH-26 gives no camera IDs, so a few views may still cross partitions. Some classes are rare. Mini-bus, Tempo-traveller and Others have few training boxes (41, 92 and 9), and only 12, 26 and 4 test boxes, so their per-class AP is unstable. The two models also differ in learning rate (0.0001 for RT-DETR-l and 0.001 for YOLO11s), and neither rate was tuned. All fine-tuned runs use 50 epochs, batch size 4 and 1,719 training images. The YOLO11s seeds were trained on two laptops with different GPUs. The intervals cover the choice of test images, not the variation from training again. [PENDING: speed, which comes from one reference machine, and the error patterns from the error analysis.]

Three steps would strengthen these findings. First, tune the learning rate of each model and train on more of the 26,646 UVH-26 frames. This tests whether the RT-DETR-l advantage holds with a fair recipe and more data. Second, add camera identifiers or a stricter grouping, and test on a second city or on night scenes. Third, measure speed with half precision or an exported engine on the target hardware, and add tracking so that the detector counts vehicles over time and not only in single frames. The Gradio application already shows the count per class and the confidence of each detection, so it can serve as the base for such a counting system. Each step needs new runs, so none of them changes the results reported here. The report should also say which of these steps the group could not finish in the course time.

## Where each number comes from

| Number | File | Key |
| --- | --- | --- |
| E1 mAP@0.5:0.95, precision, recall, F1, AP small, difference and interval | `results/report/table_04_e1.csv`, from `results/stats/summary.json` | `AP50_95`, `precision`, `recall`, `f1`, `AP_small`, `AP50_95 delta vs baseline (pp)`, `Delta 95% CI (pp)` |
| E4 YOLO11n 39.75 ± 0.26% and YOLO11s 44.89 ± 0.63% (Ultralytics validator) | `results/E4/yolo11n_seed{0,1,2}/test/metrics.json`, `results/E1/yolo11s_seed{0,1,2}/test/metrics.json` | `mAP50_95` |
| E2 37.78%, 61.74 ± 0.33%, difference and interval | `results/report/table_05_e2.csv` | same keys as E1 |
| E3 differences and intervals on MV and ST labels | `results/report/table_06_e3.csv`, `table_07_e3_st.csv` | `AP50_95 delta vs baseline (pp)`, `Delta 95% CI (pp)` |
| 184 small test boxes | `results/report/table_04_e1.csv` | `Small boxes` |
| Two training laptops for the YOLO11s seeds | `results/E1/yolo11s_seed{0,1,2}/env.json` | `gpu` |
| 396 test images, 1,719 training images, 26,646 frames, capture hours, 56 low-light frames, rare-class box counts | `docs/DATASET.md` | |
| Learning rates, 50 epochs, batch 4 | `results/E1/*/args.yaml` | `lr0`, `epochs`, `batch` |

Mean ± standard deviation uses the sample standard deviation over three seeds.
