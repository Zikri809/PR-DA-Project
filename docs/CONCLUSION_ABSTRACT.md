# Conclusion and Abstract draft

Prepared for issue #5. This is the source text for the Conclusion and the Abstract of the Google Doc. The table at the end names the file and key of every result number. Other facts come from `docs/DATASET.md` or from `args.yaml` and are named in the text. Every result is now in `results/`, so no `PENDING` marker remains. Run `python src/check_report_format.py` after each edit.

Notes for the group, which do not go into the report:

- The accuracy values are the `src/stats.py` values, as in Tables 4 to 8 of `results/report/`. The speed values are from `results/benchmark/summary.json`. Do not mix them with the Ultralytics validator values in `metrics.json`.
- Name the metric whenever the report names a winner, because the F1 ranking of the two models changes with the confidence threshold. Name the threshold with every F1 value.
- E1, E3, E4 and the fine-tuned half of E2 have three seeds. The COCO baseline has no training, so it has one run.
- Use the terms majority vote (MV) and STAPLE (ST) in the same way throughout.

## Abstract (draft)

Automatic vehicle detection from fixed CCTV cameras supports traffic counting and monitoring. Indian city traffic is hard for this task, because it mixes vehicle classes that general datasets do not have. This study compares a CNN detector (YOLO11s) and a transformer detector (RT-DETR-l) on a subset of UVH-26, which has 14 vehicle classes from Bengaluru cameras. The images are split by camera view to reduce leakage, and each model is fine-tuned with three seeds. On 396 held-out test images, RT-DETR-l reached 51.74% mAP@0.5:0.95 and YOLO11s reached 44.91%, a difference of 6.83 points (95% interval 4.28 to 8.90). At a fixed confidence of 0.25, YOLO11s had the higher F1 score (72.58% against 61.79%), but with thresholds tuned on the validation set RT-DETR-l led (78.03% against 74.78%). Fine-tuning raised YOLO11s by 23.95 points over its COCO weights on five shared classes. Two label consensus methods gave no clear difference. On an RTX 4050 laptop, YOLO11s ran at 98.6 frames per second and RT-DETR-l at 36.8. A Gradio application runs the models on uploaded images and videos.

Keywords: vehicle detection, traffic surveillance, YOLO11, RT-DETR, UVH-26, mixed traffic

## Conclusion

On the held-out test set, RT-DETR-l scored higher mAP@0.5:0.95 than YOLO11s, with 51.74 ± 0.95% against 44.91 ± 0.62% over three seeds. The difference is 6.83 points, and its 95% interval from the camera-view bootstrap runs from 4.28 to 8.90. The interval excludes zero. The ranking in F1 depends on the confidence threshold. At the default of 0.25, YOLO11s leads with 72.58% against 61.79%, because RT-DETR-l gives many more false alarms. With thresholds tuned on the validation set, RT-DETR-l leads with 78.03% against 74.78%. RT-DETR-l also had the higher mean AP on small objects, 45.81 ± 2.39% against 41.64 ± 4.08%, but the spread over seeds is large and the test set has only 184 small boxes. RT-DETR-l is also slower. It took 27.16 ms per image (36.8 FPS) on the reference laptop, and YOLO11s took 10.14 ms (98.6 FPS). RT-DETR-l with a threshold near 0.65 therefore suits a system where accuracy matters most and this speed is enough. YOLO11s suits a system that needs higher throughput or a smaller model.

Fine-tuning has the largest effect in this study. On the five shared classes, YOLO11s rose from 37.78% mAP@0.5:0.95 with COCO weights to 61.74 ± 0.33% after fine-tuning, a gain of 23.95 points (95% interval 21.35 to 26.73). Part of the gain on two-wheelers and bicycles comes from the labels, because UVH-26 boxes include the rider and COCO boxes do not. For label consensus, the ST-trained model scored 0.45 points higher on MV labels (interval -1.18 to 1.70) and 0.84 points higher on ST labels (interval -0.37 to 1.79). Both intervals include zero, so the test shows no clear difference. For model size, YOLO11n scored 40.10 ± 0.60%, which is 4.81 points below YOLO11s (interval 2.49 to 6.88). It has 2.6 million parameters against 9.4 million, and a 5.5 MB file against 19.2 MB. Its speed is almost the same, 102.4 FPS against 98.6 FPS, so on this laptop it saves storage and not time.

The results have limits that the reader must keep in mind. The test set has 396 images from one city, captured in one month between 06:00 and 18:00. The camera-view split rests on image matching, because UVH-26 gives no camera IDs, so a few views may still cross partitions. Mini-bus, Tempo-traveller and Others have only 12, 26 and 4 test boxes, so their per-class AP is unstable. The labels are not complete. In a checked sample of 60 YOLO11s background false positives, 46 show a vehicle with no matching box, so the measured precision may be too low. The car body types are also hard to separate, and confusions among them make up 59% to 64% of the class errors in every E1 run. The labels started from RT-DETR-X proposals, which may favour RT-DETR-l. The two models differ in size and learning rate, and neither rate was tuned. The YOLO11s seeds were trained on two laptops with different GPUs. The speed values come from one laptop at batch size 1 and full precision. The intervals cover the choice of test images, not the variation from training again.

Three steps would strengthen these findings. First, tune the learning rate of each model and train on more of the 26,646 UVH-26 frames. This tests whether the RT-DETR-l advantage holds with a fair recipe and more data. Second, add camera identifiers or a stricter grouping, and test on a second city or on night scenes. Third, measure speed with half precision or an exported engine on the target hardware, and add tracking so that the detector counts vehicles over time and not only in single frames. The Gradio application already shows the count per class and the confidence of each detection, so it can serve as the base for such a counting system. Such a system should use the tuned threshold of its model and not the default of 0.25. These steps remain future work.

## Where each number comes from

| Number | File | Key |
| --- | --- | --- |
| E1 mAP@0.5:0.95, precision, recall, F1, AP small, difference and interval | `results/report/table_04_e1.csv`, from `results/stats/summary.json` | `AP50_95`, `precision`, `recall`, `f1`, `AP_small`, `AP50_95 delta vs baseline (pp)`, `Delta 95% CI (pp)` |
| E1 F1 at the tuned thresholds, 78.03% and 74.78% | `results/report/tuned_threshold_e1.csv`, from `results/E1/<run>/tuned_threshold/metrics.json` | `F1 (%)` |
| E4 YOLO11n 40.10 ± 0.60%, difference and interval | `results/report/table_08_e4.csv` | same keys as E1 |
| Latency, FPS, parameters and file size | `results/benchmark/summary.json` | `latency_ms`, `fps`, `parameters`, `size_mb` |
| 46 of 60 background false positives | `results/error_analysis/yolo11s_seed0/background_audit_summary.json` | |
| Car body types, 59% to 64% of class errors | `docs/ERROR_ANALYSIS.md`, from `results/error_analysis/<model>_seed<k>/class_confusions.csv` | |
| E2 37.78%, 61.74 ± 0.33%, difference and interval | `results/report/table_05_e2.csv` | same keys as E1 |
| E3 differences and intervals on MV and ST labels | `results/report/table_06_e3.csv`, `table_07_e3_st.csv` | `AP50_95 delta vs baseline (pp)`, `Delta 95% CI (pp)` |
| 184 small test boxes | `results/report/table_04_e1.csv` | `Small boxes` |
| Two training laptops for the YOLO11s seeds | `results/E1/yolo11s_seed{0,1,2}/env.json` | `gpu` |
| 396 test images, 1,719 training images, 26,646 frames, capture hours, 56 low-light frames, rare-class box counts | `docs/DATASET.md` | |
| Learning rates, 50 epochs, batch 4 | `results/E1/*/args.yaml` | `lr0`, `epochs`, `batch` |

Mean ± standard deviation uses the sample standard deviation over three seeds.
