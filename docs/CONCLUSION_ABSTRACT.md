# Conclusion and Abstract draft

Prepared for issue #5. This is the source text for the Conclusion and the Abstract of the Google Doc. The table at the end names the file and key of every result number. Other facts come from `docs/DATASET.md` or from `args.yaml` and are named in the text. Text in `[PENDING: ...]` brackets marks a result that does not exist yet. Do not remove a marker until the result is in `results/`. Run `python src/check_report_format.py` to list the markers that remain.

Notes for the group, which do not go into the report:

- The accuracy values are the Ultralytics validator and pycocotools values stored in `metrics.json`. [METHODOLOGY.md](METHODOLOGY.md) (open item 5) says the report must quote the `src/stats.py` values. `src/stats.py` has produced output only for E3 seed 0 (`results/report/interim_seed0_table_06_e3.csv` and `interim_seed0_table_07_e3_st.csv`). Replace the other numbers when the full run exists.
- Name the metric whenever the report names a winner, because the ranking of the two models depends on the metric.
- Every number that rests on two seeds or one seed must say so next to the number.
- Use the terms majority vote (MV) and STAPLE (ST) in the same way throughout.

## Abstract (draft, write last)

Automatic vehicle detection from fixed CCTV cameras supports traffic counting and monitoring. Indian city traffic is hard for this task, because it mixes vehicle classes that general datasets do not have, such as three-wheelers and tempo-travellers. This study compares a one-stage CNN detector (YOLO11s) and a transformer detector (RT-DETR-l) on a subset of UVH-26, a dataset of 14 vehicle classes from Bengaluru CCTV cameras. The images are split by camera view to reduce leakage, and each model is fine-tuned from COCO weights with several seeds. A COCO-only baseline, two label consensus methods and the smaller YOLO11n are also tested. On 396 held-out test images, RT-DETR-l reached 0.518 ± 0.010 mAP@0.5:0.95 over three seeds, and YOLO11s reached 0.445 over two seeds. At a fixed confidence of 0.25, YOLO11s had the higher F1 score (0.725 against 0.618), because RT-DETR-l had lower precision. [PENDING: the YOLO11s result with three seeds, and one sentence on speed from `src/benchmark.py`.] A Gradio application runs the models on uploaded images and videos.

Keywords: vehicle detection, traffic surveillance, YOLO11, RT-DETR, UVH-26, mixed traffic

## Conclusion

On the held-out test set, RT-DETR-l scored higher mAP@0.5:0.95 than YOLO11s. The values were 0.518 ± 0.010 over three seeds and 0.445 over two seeds, and the seed spread of YOLO11s was below 0.001. The gap of 0.073 is much larger than the seed spread of either model, so seed variation is unlikely to explain it. The ranking depends on the metric. Pooled over all boxes at confidence 0.25 and IoU 0.5, RT-DETR-l had recall 0.917 but precision 0.466, which gives F1 0.618. YOLO11s had precision 0.657, recall 0.809 and F1 0.725. Averaged over classes at the best confidence of each model, RT-DETR-l had the higher F1 (0.574 against 0.515). A system that counts vehicles at one fixed threshold would see many more false alarms from RT-DETR-l unless it raises the threshold. RT-DETR-l also had the higher AP on small objects, 0.458 against 0.393. [PENDING: the YOLO11s seed 2 run, the camera-view bootstrap intervals from `src/stats.py`, and the latency and FPS from `src/benchmark.py`.]

The other objectives are only partly answered. For the COCO baseline, YOLO11s without fine-tuning scored 0.552 mAP@0.5 and 0.378 mAP@0.5:0.95 on the five shared classes. [PENDING: the fine-tuned score on the same classes, which needs the E1 YOLO11s checkpoints.] Until then, the report cannot state how much fine-tuning adds. For label consensus, one finished pair (seed 0) shows the ST-trained model above the MV-trained model on both test label sets. The mAP@0.5:0.95 difference was +0.84 points on MV labels (95% interval from -1.51 to 2.73) and +1.19 points on ST labels (interval from -0.67 to 2.62). Both intervals include zero, so one seed gives no evidence of a real difference. [PENDING: E3 seeds 1 and 2.] For model size, YOLO11n scored 0.397 ± 0.003, which is 0.048 below YOLO11s. [PENDING: the speed, parameter and size figures that show what this loss buys.]

The results have limits that the reader must keep in mind. The test set has 396 images from one city, captured in one month between 06:00 and 18:00. The only dark scenes are 56 greyscale low-light frames in the subset. The camera-view split rests on image matching, because UVH-26 gives no camera IDs, so a few views may still cross partitions. Some classes are rare. Mini-bus, Tempo-traveller and Others have few training boxes (41, 92 and 9), and only 12, 26 and 4 test boxes, so their per-class AP is unstable. The two models also differ in learning rate (0.0001 for RT-DETR-l and 0.001 for YOLO11s), and neither rate was tuned. All fine-tuned runs use 50 epochs, batch size 4 and 1,719 training images. RT-DETR training is not fully deterministic. The comparison covers two model families only. [PENDING: speed, which comes from one reference machine, and the error patterns from the error analysis.]

Three steps would strengthen these findings. First, tune the learning rate of each model and train on more of the 26,646 UVH-26 frames. This tests whether the RT-DETR-l advantage holds with a fair recipe and more data. Second, add camera identifiers or a stricter grouping, and test on a second city or on night scenes. Third, measure speed with half precision or an exported engine on the target hardware, and add tracking so that the detector counts vehicles over time and not only in single frames. The Gradio application already shows the count per class and the confidence of each detection, so it can serve as the base for such a counting system. Each step needs new runs, so none of them changes the results reported here. The report should also say which of these steps the group could not finish in the course time.

## Where each number comes from

| Number | File | Key |
| --- | --- | --- |
| RT-DETR-l mAP@0.5:0.95 0.518 ± 0.010, precision 0.466, recall 0.917, F1 0.618, AP small 0.458, class-averaged F1 0.574 | `results/E1/rtdetr-l_seed{0,1,2}/test/metrics.json` | `mAP50_95`, `precision`, `recall`, `f1`, `AP_small`, `ultralytics_f1` |
| YOLO11s mAP@0.5:0.95 0.445, precision 0.657, recall 0.809, F1 0.725, AP small 0.393, class-averaged F1 0.515 (two seeds) | `results/E1/yolo11s_seed{0,1}/test/metrics.json` | same keys |
| YOLO11n mAP@0.5:0.95 0.397 ± 0.003 | `results/E4/yolo11n_seed{0,1,2}/test/metrics.json` | `mAP50_95` |
| COCO YOLO11s 0.552 and 0.378 on five classes | `results/E2/coco_yolo11s/test/metrics.json` | `mAP50`, `mAP50_95` |
| E3 seed 0 differences and intervals | `results/report/interim_seed0_table_06_e3.csv`, `interim_seed0_table_07_e3_st.csv` | `AP50_95 delta vs baseline (pp)`, `Delta 95% CI (pp)` |
| 396 test images, 1,719 training images, 26,646 frames, capture hours, 56 low-light frames, rare-class box counts | `docs/DATASET.md` | |
| Learning rates, 50 epochs, batch 4 | `results/E1/*/args.yaml` | `lr0`, `epochs`, `batch` |

Mean ± standard deviation uses the sample standard deviation. YOLO11s has two seeds, so its spread is a weak estimate.
