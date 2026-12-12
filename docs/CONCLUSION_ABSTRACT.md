# Conclusion and Abstract draft

Prepared for issue #5. This is the source text for the Conclusion and the Abstract of the Google Doc. Every number comes from a file in `results/`, and the table at the end names the file. Text in `[PENDING ...]` brackets marks a result that does not exist yet. Do not remove a marker until the result is in `results/`. Run `python src/check_report_format.py` to list the markers that remain.

The accuracy values here are the Ultralytics validator values and the pycocotools values stored in `metrics.json`. [METHODOLOGY.md](METHODOLOGY.md) (open item 5) says the report must quote the `src/stats.py` values. `src/stats.py` has not produced output yet. Replace every number when it does.

## Abstract (draft, write last)

Automatic vehicle detection from fixed CCTV cameras supports traffic counting and monitoring. Indian city traffic is hard for this task, because it mixes vehicle classes that general datasets do not have, such as three-wheelers and tempo-travellers. This study compares a one-stage CNN detector (YOLO11s) and a transformer detector (RT-DETR-l) on a subset of UVH-26, a dataset of 14 vehicle classes from Bengaluru CCTV cameras. The images are split by camera view to prevent leakage, and each model is fine-tuned from COCO weights with three seeds. A COCO-only baseline, two label consensus methods and the smaller YOLO11n are also tested. On 396 held-out test images, RT-DETR-l reached 0.518 ± 0.010 mAP@0.5:0.95 and YOLO11s reached 0.445 ± 0.0003. At a fixed confidence of 0.25, YOLO11s had the higher F1 score (0.725 against 0.618), because RT-DETR-l had lower precision. [PENDING: one sentence on speed from `src/benchmark.py`, and the final YOLO11s values with three seeds.] A Gradio application runs the models on uploaded images and videos.

Keywords: vehicle detection, traffic surveillance, YOLO11, RT-DETR, UVH-26, mixed traffic

## Conclusion

On the held-out test set, RT-DETR-l scored higher mAP@0.5:0.95 than YOLO11s. The values were 0.518 ± 0.010 over three seeds and 0.445 ± 0.0003 over two seeds. The gap of 0.073 is much larger than the seed spread of either model, so training noise does not explain it. The ranking changed at the fixed operating point of confidence 0.25. RT-DETR-l had recall 0.917 but precision 0.466, which gives F1 0.618. YOLO11s had precision 0.657, recall 0.809 and F1 0.725. A system that counts vehicles at one fixed threshold would therefore see many more false alarms from RT-DETR-l unless it raises the threshold. RT-DETR-l also had the higher AP on small objects, 0.458 against 0.393. The report must therefore name the metric whenever it names a winner. [PENDING: the YOLO11s seed 2 run, the camera-view bootstrap intervals from `src/stats.py`, and the latency and FPS from `src/benchmark.py`. The speed result decides whether the accuracy gain of RT-DETR-l is worth its cost.]

The other objectives are only partly answered. For the COCO baseline, YOLO11s without fine-tuning scored 0.552 mAP@0.5 and 0.378 mAP@0.5:0.95 on the five shared classes. [PENDING: the fine-tuned score on the same classes, which needs the E1 YOLO11s checkpoints.] Until then, the report cannot state how much fine-tuning adds. For label consensus, one finished pair (seed 0) shows the model trained on STAPLE labels above the model trained on majority-vote labels on both test label sets: 0.454 against 0.445 on MV labels and 0.436 against 0.425 on ST labels. One seed cannot separate a difference of about 0.01 from training noise. [PENDING: E3 seeds 1 and 2.] For model size, YOLO11n scored 0.397 ± 0.003, which is 0.048 below YOLO11s. [PENDING: the speed, parameter and size figures that show what this loss buys.] Each of these three answers is provisional, and the report should say so next to every number it quotes.

The results have limits that the reader must keep in mind. The test set has 396 images from one city, and the UVH-26 capture hours cover daylight only. The camera-view split rests on image matching, because UVH-26 gives no camera IDs, so a few views may still cross partitions. Some classes are rare: Mini-bus, Tempo-traveller and Others have fewer than 100 training boxes each, so their per-class AP is unstable. The two families also differ in learning rate (0.0001 for RT-DETR-l and 0.001 for YOLO11s), and neither rate was tuned. All runs use 50 epochs, batch size 4 and a subset of 1,719 training images. RT-DETR training is not fully deterministic. Speed comes from one machine. These limits do not remove the main finding, but they restrict it to this dataset and these training settings. [PENDING: the error patterns from the error analysis, which show which classes and scenes cause the most mistakes.]

Three steps would strengthen these findings. First, tune the learning rate of each model and train on more of the 26,646 UVH-26 frames, to test whether the RT-DETR-l advantage holds with a fair recipe and more data. Second, add camera identifiers or a stricter grouping, and test on a second city or on night scenes. Third, measure speed with half precision or an exported engine on the target hardware, and add tracking so that the detector counts vehicles over time and not only in single frames. The Gradio application already shows the count per class and the confidence of each detection, so it can serve as the base for such a counting system. Each step needs new training or measurement runs, so none of them changes the numbers reported in this study or the conclusions drawn from them. The comparison also covers two model families only, not every detector of each family.

## Where each number comes from

| Number | File in `results/` | Key |
| --- | --- | --- |
| RT-DETR-l mAP@0.5:0.95 0.518 ± 0.010, precision 0.466, recall 0.917, F1 0.618, AP small 0.458 | `E1/rtdetr-l_seed{0,1,2}/test/metrics.json` | `mAP50_95`, `precision`, `recall`, `f1`, `AP_small` |
| YOLO11s mAP@0.5:0.95 0.445 ± 0.0003, precision 0.657, recall 0.809, F1 0.725, AP small 0.393 (two seeds) | `E1/yolo11s_seed{0,1}/test/metrics.json` | same keys |
| YOLO11n mAP@0.5:0.95 0.397 ± 0.003 | `E4/yolo11n_seed{0,1,2}/test/metrics.json` | `mAP50_95` |
| COCO YOLO11s 0.552 and 0.378 on five classes | `E2/coco_yolo11s/test/metrics.json` | `mAP50`, `mAP50_95` |
| E3 seed 0: MV model 0.445 (MV), 0.425 (ST). ST model 0.454 (MV), 0.436 (ST) | `E1/yolo11s_seed0/test{,_ST}/metrics.json`, `E3/yolo11s_st_seed0/test{,_ST}/metrics.json` | `mAP50_95` |
| Rare classes, test size, 14 classes | `docs/DATASET.md`, `docs/METHODOLOGY.md` | |

Mean ± standard deviation uses the sample standard deviation. YOLO11s has two seeds, so its spread is a weak estimate.
