# Work Plan and Task Division

Group: **Zikri809** (lead), **wan4qil**, **Qee110**, **Naszrul-NZL**
Title: **Deep Learning-Based Object Detection for Urban Traffic Surveillance** (Title 1, decided 6 Dec 2026)
Internal deadline: **Thursday 17 Dec 2026** for the report and code. The official submission date is still to be announced.
Presentation and live demo: done, in the 29 to 30 Dec 2026 slot ([issue #72](https://github.com/Zikri809/PR-DA-Project/issues/72)).
Sources: [STTHK3013_Final_Project_Brief.md](STTHK3013_Final_Project_Brief.md) (requirements, rubrics) and [JICT_Report_Template.md](JICT_Report_Template.md) (report format, with IEEE references).

The marks are mostly for evaluation: 55 of the 100 Rubric A marks are for dataset/experimental design, quantitative evaluation and critical interpretation. The work is split equally (section 4), and everyone has a share of the evaluation. The Gradio UI is kept functional but simple.

## 1. Decisions so far

| Item | Decision |
|---|---|
| Title | Title 1, Deep Learning-Based Object Detection for Urban Traffic Surveillance |
| Dataset | **UVH-26** (confirmed 6 Dec), see section 2 |
| Report | **[Google Doc](https://docs.google.com/document/d/1cM7hq8jkJ_NBu25knTggaRa99G4oHMVQt9V8TYe9G_Q/edit)** (shared with all members). It has a JICT skeleton with each section's owner and issue number. Code, configs, results and figures stay in this repo. |
| Tasks | **[GitHub issues](https://github.com/Zikri809/PR-DA-Project/issues)** #1–#26, one per task, with milestones M1 (8 Dec) to M4 (17 Dec), and M5 for the presentation (29 or 30 Dec). Close an issue from the PR that finishes it (`Closes #n`). |
| Kickoff | Done 6 Dec: roles and dataset confirmed; collaborators invited. |
| GPUs | **Zikri809, Qee110, Naszrul-NZL** have local GPUs and each trains their own models. **wan4qil** has no GPU, so takes the data pipeline and error analysis, which run on a CPU. |
| Framework | Ultralytics (YOLO11 and RT-DETR in one pipeline, so both use identical data loading, augmentation and metrics). Pin the exact versions in `requirements.txt`. |

## 2. Dataset: UVH-26 (Urban Vision Hackathon, IISc Bengaluru)

Why this dataset: it is a less common choice (released Nov 2025, unlike COCO/BDD100K/UA-DETRAC), it was captured by real **urban traffic surveillance cameras**, which matches the title exactly, and it has mixed-traffic classes that general datasets don't have (three-wheeler, tempo-traveller, LCV, ...).

Checked facts (from the dataset card and the Hugging Face API on 6 Dec 2026):
- 26,646 frames at 1080p from about 2,800 Bengaluru Safe City CCTV cameras, captured 06:00–18:00 IST in Feb 2025. It has 14 classes, with 316,220 majority-vote boxes (about 1.8M boxes drawn by annotators before consensus).
- Official split is **train (80%) / val (20%) only, with no test set**. COCO JSON format.
- Two label sets for the same images: **MV** (majority vote) and **ST** (STAPLE consensus).
- License **CC BY 4.0**, not gated. Hugging Face: `iisc-aim/UVH-26`. Cite arXiv:2511.02563 (Sharma et al., IISc technical report, 2025).
- **Disk:** the full set is roughly 90 GB of PNGs (estimate from sampled files), so **we never download all of it**. `src/data/download_uvh26_subset.py` fetches one PNG at a time, saves a 1280x720 JPEG (about 265 KB, measured on a 30-image test) and deletes the PNG. Disk use at a time stays at one image.
  - Default subset: 3,000 train-pool + 800 val images, which is **about 1 GB on disk** (estimate from the test). Download traffic is about 13 GB, since each PNG still has to be fetched once.
  - Command: `python src/data/download_uvh26_subset.py --n-train 3000 --n-val 800` (seed 42; the chosen files are recorded in `data/uvh26/subset_manifest.json`).
- **Known limitations for the report:** lighting conditions are not systematically labeled, footage comes from one city, and labels are crowdsourced. Camera IDs are unavailable, so the same view can appear across splits (section 4).

## 3. Experiments (agree before training; write down in `docs/EXPERIMENTS.md`)

All runs use the same frozen split, image size 640, the same epoch budget, the same seeds (0, 1, 2) and the same evaluation script on the **held-out test set**.

| ID | Comparison | Why it matters | Runs on |
|---|---|---|---|
| E1 | **YOLO11s (CNN, one-stage) vs RT-DETR-l (transformer)**, both fine-tuned from COCO weights | The main comparison of two techniques: accuracy vs speed vs size | YOLO11s: Qee110. RT-DETR-l: Zikri809 |
| E2 | **COCO-pretrained, no fine-tuning vs fine-tuned YOLO11s**, on the classes both share (car, bus, truck, motorcycle/two-wheeler, bicycle) | Shows whether training on local data is needed | Naszrul-NZL |
| E3 | **MV vs ST labels** for YOLO11s | Unique to this dataset: does the way labels were combined change the results? | Qee110 |
| E4 | **YOLO11n vs YOLO11s** | Trade-off for edge deployment | First runs: Naszrul-NZL. Report runs: Zikri809 |
| EA | **Error analysis** of the best E1 models | Where and why models fail (classes, object size, crowding) | wan4qil (CPU, uses exported predictions) |

Metrics: mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP, confusion matrix, and AP for small/medium/large objects. Efficiency: parameters, model size (MB), latency/FPS. Report **mean ± std over seeds**. If a model gets fewer than 3 seeds because of time, say so in the report.

Fairness rules:
- Each experiment's seeds run on the same machine. Exception: E1 YOLO11s seed 2 and E3 ST seeds 1 and 2 ran on Zikri809's laptop, not on Qee110's. E4 was retrained on Zikri809's laptop on 12 Dec. The Methodology states this.
- **All speed measurements run on one reference machine** (Zikri809's RTX 4050 laptop, changed from Qee110's on 12 Dec) with the same batch size and image size, because the three GPUs differ.
- Record GPU, driver, CUDA, torch and ultralytics versions for every run.
- Measure the first epoch's time on day 1; if the full plan doesn't fit by 11 Dec, reduce the subset size for **all** runs equally, not per model.

## 4. Equal division of work

Each member gets the same kinds of work, so nobody only writes and nobody only codes:

| Share | Zikri809 | wan4qil | Qee110 | Naszrul-NZL |
|---|---|---|---|---|
| **Code module** (own folder, own PR) | `src/train.py`, `src/evaluate.py`, `configs/` | `src/data/` (download, convert, split, leakage check, data analysis) | `src/benchmark.py`, `src/stats.py`, `src/make_tables.py` | `app.py` (Gradio) + README run steps |
| **Experiment / analysis** | E1: RT-DETR-l, 3 seeds, and YOLO11s seed 2. E3: ST seeds 1 and 2. E2: fine-tuned scores. E4: report runs. Speed benchmark and statistics runs | EA: error analysis (CPU) | E1: YOLO11s seeds 0 and 1. E3: ST seed 0. Checks every generated table and figure | E2: COCO baseline. E4: first YOLO11n runs, 3 seeds |
| **Report sections** (about 1/4 each) | Abstract; Methodology (pipeline, implementation, experimental setup); Conclusion | Methodology: Dataset (source, subset, split, leakage); Discussion: error patterns and limitations | Experimental Results (all tables and plots); Discussion: trade-offs | Introduction (problem, case study, measurable objectives); Literature Review write-up and gap |
| **Literature (3–4 checked papers each)** | Transformer detectors (DETR, RT-DETR) | Traffic datasets and mixed-traffic studies (UVH-26, Indian/Asian traffic) | YOLO family for vehicle detection | Traffic surveillance systems; merges everyone's papers into the comparison table |
| **Report finishing job** | Overall JICT formatting and consistency | IEEE reference list (checks every citation) | Figure and table numbering and captions, each linked to its `results/` file | Proofreading of the whole document |
| **Presentation slot** (Rubric B) | Problem, objectives, methodology (3 marks) | Critical discussion and limitations (4) | Results and evaluation (6) | Live Gradio demo (4) |
| **Review** (15 Dec) | Reviews Qee110 | Reviews Naszrul-NZL | Reviews wan4qil | Reviews Zikri809 |

The lead role adds only the kickoff, creating the Google Doc and the clean-clone check. To balance that, Zikri809 has one training model (RT-DETR) and no separate literature synthesis.

If E4 is cut for time, Naszrul-NZL helps Qee110 with the bootstrap confidence intervals instead, so the shares stay even.

All tasks below are finished, and their GitHub issues are closed. Some runs changed hands, so the table above shows who ran what.

### Zikri809
- [x] **6 Dec:** Kickoff, repo access, Google Doc skeleton with section owners, GitHub issues.
- [x] Assign Naszrul-NZL to #19–#24 once they accept the repo invite.
- [x] **7 Dec:** `src/train.py` and `src/evaluate.py`, driven by configs. Fixed seeds. Every run saves its config, environment info, metrics JSON and plots to `results/<exp>/<model>_seed<k>/`. Pin torch, ultralytics and gradio in `requirements.txt` once the three GPU machines agree on versions.
- [x] **8–11 Dec:** E1 RT-DETR-l, 3 seeds; export test-set predictions for wan4qil.
- [x] **Literature:** 3–4 papers on DETR/RT-DETR, used to justify the transformer model.
- [x] **Report:** Abstract, Methodology (pipeline figure, implementation, experimental setup table), Conclusion. Final JICT formatting pass.
- [x] **16 Dec:** Run everything from a clean clone following the README.

### wan4qil
- [x] **6–7 Dec:** Run `src/data/download_uvh26_subset.py` and share the `data/uvh26/` folder (about 1 GB) with the three GPU owners. Write `src/data/coco_to_yolo.py` to turn the MV and ST JSONs into YOLO label files.
- [x] **7 Dec:** Leakage control. There are no camera IDs, so group images by camera view (e.g. perceptual hash or a background embedding, then clustering). Split by these groups into train / val / **test**, where test is carved out of the official train pool and official val is our val. Fixed seed. Commit `data/splits/*.txt`. Check for near-duplicates across splits and record the result.
- [x] **8 Dec (hand-off):** Freeze the splits and announce them; nobody changes them after this.
- [x] **8–10 Dec:** Data analysis (class distribution, boxes per image, box sizes, sample images with boxes drawn); write `docs/DATASET.md`.
- [x] **12–13 Dec:** EA error analysis from the exported predictions: false-positive/false-negative galleries, the most common class confusions (e.g. Hatchback/Sedan/SUV, Van/Tempo-traveller/Mini-bus), small vs large objects, crowded vs sparse scenes.
- [x] **Literature:** 3–4 papers on traffic datasets and mixed-traffic detection, used to explain why UVH-26 is a good choice.
- [x] **Report:** Dataset subsection and discussion of error patterns and limitations (lighting, one city, crowdsourced labels, subset size). Build and check the IEEE reference list.

### Qee110
- [x] **6–7 Dec:** Write `docs/EXPERIMENTS.md` from section 3; one-epoch smoke test on your GPU and collect the other two machines' timings, then agree the epoch budget and subset size with the group.
- [x] **8–11 Dec:** E1 YOLO11s and E3 (MV vs ST labels), 3 seeds each; export test predictions.
- [x] **11–12 Dec:** `src/benchmark.py`: speed for **all** models (Zikri809 runs it on the reference machine). `src/stats.py`: mean ± std across seeds plus bootstrap confidence intervals over test images. `src/make_tables.py`: builds every report table and plot (comparison table, PR curves, confusion matrices, accuracy-vs-FPS) from `results/`.
- [x] **Literature:** 3–4 papers on YOLO models for vehicle detection.
- [x] **Report:** Experimental Results; Discussion of the accuracy/speed/size trade-offs. Number and caption every figure and table, each linked to its `results/` file.

### Naszrul-NZL
- [x] **6–8 Dec:** Problem statement and measurable objectives (e.g. "compare YOLO11s and RT-DETR-l on mAP@0.5:0.95 and FPS on the same held-out test set").
- [x] **8–10 Dec:** E2 (COCO-pretrained vs fine-tuned, with a class-mapping table) and E4 (YOLO11n, 3 seeds).
- [x] **9–12 Dec:** `app.py` with Gradio:
  - Input: image or video upload, model selector (YOLO11s / RT-DETR-l), confidence slider.
  - Output: annotated image/video, count per vehicle class, table of detections with confidence, inference time.
  - Error handling: wrong file type, corrupt file, no detections, missing weights, oversized video, each with a clear message.
- [x] **13 Dec:** "How to run the app" in the README, tested on a second member's machine.
- [x] **Literature:** 3–4 papers on traffic surveillance systems, then merge all 12–16 papers from the group into one comparison table (study, dataset, method, metrics, limitation) and write the gap.
- [x] **Report:** Introduction, Literature Review; app screenshots. Proofread the whole document on 15 Dec.

## 5. Timeline (6 → 17 Dec 2026, presentation 29 or 30 Dec)

| Date | Milestone | Hand-off |
|---|---|---|
| Sun 6 | Kickoff; repo skeleton; Google Doc created; download starts; literature search starts | |
| Mon 7 | Subset downloaded and converted; draft splits; smoke tests on 3 GPUs; `EXPERIMENTS.md` agreed | timings → wan4qil (subset size) |
| **Tue 8** | **Splits frozen**; full training starts | wan4qil → all |
| Wed 9 – Fri 11 | Training E1–E4; data analysis; first app version on early weights | |
| **Fri 11** | All training finished; test predictions exported | GPU owners → wan4qil, Qee110 |
| Sat 12 | Speed benchmark, final tables/plots; app uses final weights | Qee110 → report |
| Sun 13 – Mon 14 | Error analysis; all report sections drafted in the Google Doc | everyone → Google Doc |
| Tue 15 | Cross-review (section 6); finishing jobs (formatting, references, captions, proofreading); each member makes the slides for their own slot | |
| Wed 16 | Run everything from a clean clone | |
| **Thu 17** | **Internal deadline**: report and code final | |
| A few days before the presentation | Slides final; full rehearsal including the live demo | |
| **29 or 30 Dec** | **Presentation and live demo** (done) | |

If training slips past Fri 11, cut E4 first, then reduce RT-DETR to fewer seeds (and say so in the report). Never cut the test-set evaluation or the error analysis.

## 6. Cross-review pairs (15 Dec)

- Zikri809 reviews Qee110: do the report numbers match `results/`? Are the comparisons fair?
- Qee110 reviewed wan4qil's frozen split and dataset counts. The [review](UVH26_SPLIT_REVIEW.md#frozen-split-cross-review-for-issue-25) includes the removal-ledger reconciliation, visual spot checks and residual leakage limits.
- wan4qil reviews Naszrul-NZL: does the app handle bad input? Are the references real and in IEEE format?
- Naszrul-NZL reviews Zikri809: can a newcomer reproduce everything from the README?

## 7. Rubric coverage

Every criterion has one accountable owner, and each member owns a similar share of the marks.

| Rubric A criterion (marks) | Owner | Support | Evidence |
|---|---|---|---|
| Problem, objectives, case-study relevance (10) | Naszrul-NZL | Zikri809 | Introduction, measurable objectives |
| Literature review and technique justification (10) | Naszrul-NZL (synthesis) | All (3–4 papers each) | Comparison table, gap, YOLO11 vs RT-DETR justification |
| Dataset preparation and experimental design (15) | wan4qil | Qee110 | `docs/DATASET.md`, `data/splits/`, camera-group leakage control, `docs/EXPERIMENTS.md` |
| Implementation and Gradio (15) | Zikri809 (pipeline) | Naszrul-NZL (app) | `src/`, `app.py`, README |
| Quantitative evaluation and comparison (25) | Qee110 | Zikri809, Naszrul-NZL (E1, E2, E4 runs) | E1–E4 tables, mean ± std, CIs, PR curves, speed benchmark |
| Critical interpretation, limitations, conclusions (15) | wan4qil (errors, limitations) | Qee110 (trade-offs), Zikri809 (conclusion) | Failure galleries, per-class/size analysis, Conclusion |
| Report quality and reproducibility (10) | Zikri809 | All (finishing jobs, section 4) | Google Doc in JICT format, IEEE references, pinned environment, configs |

| Rubric B criterion (marks) | Presenter |
|---|---|
| Problem, objectives, methodology (3) | Zikri809 |
| Results and performance evaluation (6) | Qee110 |
| Critical discussion and justification (4) | wan4qil |
| Gradio interface and live demo (4) | Naszrul-NZL (Zikri809 keeps a backup laptop ready) |
| Presentation clarity and Q&A (3) | Everyone answers questions on their own part |

## 8. Rules everyone follows

From `AGENTS.md` and the brief:
- Work on your own branch and open a PR into `main`.
- Commit under your own GitHub identity, with no AI co-author or "generated with" lines.
- Every number in the Google Doc must come from a file in `results/`; put that file's path in a comment on the table.
- Cite only papers you have opened and checked.
- Never commit data, weights or videos; share weights through a shared Drive folder.
- Add new libraries to `requirements.txt` with pinned versions.

## 9. Definition of done (17 Dec)

- [x] Dataset source, license, classes, subset, split and leakage control are documented in [DATASET.md](DATASET.md) and [SPLITS.md](SPLITS.md).
- [x] E1–E3 use the frozen 396-image test split. The [statistics](../results/stats/summary.json) record the runs and mean ± standard deviation for the three-seed configurations. The E2 COCO baseline uses the pretrained checkpoint without fine-tuning, so it has one evaluation and no variation across training seeds. The [speed benchmark](../results/benchmark/summary.json) uses one RTX 4050 laptop.
- [x] Results tables and plots are generated from `results/`. Tables 4–9 were regenerated and compared with the tracked CSVs. The [merged numbering PR](https://github.com/Zikri809/PR-DA-Project/pull/65) aligns the plot filenames with Figures 5–7 in the report and preserves the images.
- [x] The [error analysis](ERROR_ANALYSIS.md) includes false-positive and false-negative galleries for both models. The shared report includes Error Analysis and Limitations sections covering the split, labels, operating point and hardware.
- [x] The Gradio app launches from a clean clone, accepts images and videos, and handles invalid input. Zikri809 [verified the clean clone on 13 Dec](https://github.com/Zikri809/PR-DA-Project/issues/6#issuecomment-7674861786). The [README test log](../README.md#checked-on) records Qee110's independent Windows image, video, and invalid-input checks with a fine-tuned checkpoint ([issue #22](https://github.com/Zikri809/PR-DA-Project/issues/22)).
- [x] The [shared report](https://docs.google.com/document/d/1cM7hq8jkJ_NBu25knTggaRa99G4oHMVQt9V8TYe9G_Q/edit) contains the author line, Abstract through References, and 22 IEEE references in citation order. The exported A4 report keeps the captions with Tables 2, 4, and 10. The literature table fits on one page, and the 30 Dec export no longer shows the equation font problem ([issue #5](https://github.com/Zikri809/PR-DA-Project/issues/5)).
- [x] The slides and the live demo were presented in the 29 to 30 Dec slot ([issue #72](https://github.com/Zikri809/PR-DA-Project/issues/72)). They were not part of the 17 Dec submission. Qee110's Results and Evaluation slides are recorded in [issue #18](https://github.com/Zikri809/PR-DA-Project/issues/18). The [demo script](DEMO.md) lists the live run-through.
