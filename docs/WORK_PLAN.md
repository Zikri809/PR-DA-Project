# Work Plan and Task Division

Group: **Zikri809** (lead), **wan4qil**, **Qee110**, **Naszrul-NZL**
Title: **Deep Learning-Based Object Detection for Urban Traffic Surveillance** (Title 1, decided 6 Dec 2026)
Internal deadline: **Thursday 17 Dec 2026**. The official submission date is still to be announced.
Sources: [STTHK3013_Final_Project_Brief.md](STTHK3013_Final_Project_Brief.md) (requirements, rubrics) and [JICT_Report_Template.md](JICT_Report_Template.md) (report format, with IEEE references).

The marks are mostly for evaluation: 55 of the 100 Rubric A marks are for dataset/experimental design, quantitative evaluation and critical interpretation. So two people own evaluation, and the Gradio UI is kept functional but simple.

## 1. Decisions so far

| Item | Decision |
|---|---|
| Title | Title 1, Deep Learning-Based Object Detection for Urban Traffic Surveillance |
| Dataset | **UVH-26** (proposed; confirm at the kickoff), see section 2 |
| Report | Written in **Google Docs**, formatted with the JICT template. Zikri809 creates and shares it. Code, configs, results and figures stay in this repo. |
| GPUs | **Zikri809, Qee110, Naszrul-NZL** have local GPUs and do all training. **wan4qil** has no GPU, so owns the data pipeline and error analysis, which run on a CPU. |
| Framework | Ultralytics (YOLO11 and RT-DETR in one pipeline, so both use identical data loading, augmentation and metrics). Pin the exact versions in `requirements.txt`. |

## 2. Dataset: UVH-26 (Urban Vision Hackathon, IISc Bengaluru)

Why this dataset: it is a less common choice (released Nov 2025, unlike COCO/BDD100K/UA-DETRAC), it was captured by real **urban traffic surveillance cameras**, which matches the title exactly, and it has mixed-traffic classes that general datasets don't have (three-wheeler, tempo-traveller, LCV, ...).

Checked facts (from the dataset card and the Hugging Face API on 6 Dec 2026):
- 26,646 frames at 1080p from about 2,800 Bengaluru Safe City CCTV cameras, captured 06:00–18:00 IST in Feb 2025; about 1.8M boxes in 14 classes.
- Official split is **train (80%) / val (20%) only, with no test set**. COCO JSON format.
- Two label sets for the same images: **MV** (majority vote) and **ST** (STAPLE consensus).
- License **CC BY 4.0**, not gated. Hugging Face: `iisc-aim/UVH-26`. Cite arXiv:2511.02563 (Sharma et al., IISc technical report, 2025).
- **Disk:** the full set is roughly 90 GB of PNGs (estimate from sampled files), so **we never download all of it**. `src/data/download_uvh26_subset.py` fetches one PNG at a time, saves a 1280x720 JPEG (about 265 KB, measured on a 30-image test) and deletes the PNG. Disk use at a time stays at one image.
  - Default subset: 3,000 train-pool + 800 val images, which is **about 1 GB on disk** (estimate from the test). Download traffic is about 13 GB, since each PNG still has to be fetched once.
  - Command: `python src/data/download_uvh26_subset.py --n-train 3000 --n-val 800` (seed 42; the chosen files are recorded in `data/uvh26/subset_manifest.json`).
- **Known limitations for the report:** daytime only (no night frames); one city; labels are crowd-sourced; **no camera ID is given**, so the same camera view can appear in both train and test unless we control for it (section 4).

## 3. Experiments (agree before training; write down in `docs/EXPERIMENTS.md`)

All runs use the same frozen split, image size 640, the same epoch budget, the same seeds (0, 1, 2) and the same evaluation script on the **held-out test set**.

| ID | Comparison | Why it matters | GPU owner |
|---|---|---|---|
| E1 | **YOLO11s (CNN, one-stage) vs RT-DETR-l (transformer)**, both fine-tuned from COCO weights | The main comparison of two techniques: accuracy vs speed vs size | YOLO11s: Qee110. RT-DETR-l: Zikri809 |
| E2 | **COCO-pretrained, no fine-tuning vs fine-tuned YOLO11s**, on the classes both share (car, bus, truck, motorcycle/two-wheeler, bicycle) | Shows whether training on local data is needed | Naszrul-NZL |
| E3 | **MV vs ST labels** for YOLO11s | Unique to this dataset: does the way labels were combined change the results? | Qee110 |
| E4 (if time) | **YOLO11n vs YOLO11s** | Trade-off for edge deployment | Naszrul-NZL |

Metrics: mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP, confusion matrix, and AP for small/medium/large objects. Efficiency: parameters, model size (MB), latency/FPS. Report **mean ± std over seeds**. If a model gets fewer than 3 seeds because of time, say so in the report.

Fairness rules:
- Each experiment's seeds run on the same machine.
- **All speed measurements run on one reference machine** (Qee110's) with the same batch size and image size, because the three GPUs differ.
- Record GPU, driver, CUDA, torch and ultralytics versions for every run.
- Measure the first epoch's time on day 1; if the full plan doesn't fit by 11 Dec, reduce the subset size for **all** runs equally, not per model.

## 4. Tasks per member

### Zikri809: lead, integration, RT-DETR runs
- [ ] 6 Dec: Run a 30-minute kickoff call to confirm the roles, UVH-26 and the experiment table, and set a daily check-in time.
- [ ] 6 Dec: Repo skeleton: `requirements.txt` (pinned), `configs/`, `src/`, `results/`, `.gitignore` for data, weights and videos. Make sure all three collaborators have write access. Consider making the repo private until submission.
- [ ] 6 Dec: Create the Google Doc from the JICT template with every section heading and its owner's name, and share it with all members.
- [ ] 7 Dec: Shared `src/train.py` / `src/evaluate.py`, driven by configs: fixed seeds; each run saves its config, environment info, metrics JSON/CSV and plots to `results/<exp>/<model>_seed<k>/`.
- [ ] 8–11 Dec: Train RT-DETR-l (E1) for 3 seeds; export test predictions for wan4qil.
- [ ] 12 Dec: Combine everything with `src/make_tables.py`, which builds every report table and plot from `results/`.
- [ ] Report: Abstract, Methodology (pipeline figure, experimental setup table), Conclusion. Final pass for JICT format, IEEE references, and that every number matches `results/`.
- [ ] 16 Dec: Run everything from a clean clone; lead the slides and rehearsal.

### wan4qil: data pipeline and error analysis (CPU only)
- [ ] 6–7 Dec: Run `src/data/download_uvh26_subset.py` (already written and tested). Each GPU owner can run it too, or copy wan4qil's `data/uvh26/` folder (about 1 GB). Increase `--n-train` only if the first-epoch timing and disk space allow, and everyone must use the same subset.
- [ ] 7 Dec: `src/data/coco_to_yolo.py` converts the subset's MV and ST JSONs (`data/uvh26/annotations/`) to YOLO label files.
- [ ] 7 Dec: **Leakage control.** There are no camera IDs, so group images by camera view (e.g. perceptual hash or a background embedding, then clustering). Split by these groups into train / val / **test**, where test is carved out of the official train set and the official val set is used as our val. Fixed seed. Commit `data/splits/*.txt`. Check for near-duplicates across splits and report the result.
- [ ] **8 Dec (hand-off):** Freeze the splits and announce them; nobody changes them after this.
- [ ] 7–8 Dec: Data analysis: class distribution (it will be imbalanced, which matters for per-class AP), boxes per image, box size distribution, sample images with boxes drawn. Write `docs/DATASET.md`.
- [ ] 12–13 Dec: Error analysis from the exported predictions: false-positive/false-negative galleries, the most common class confusions (e.g. Hatchback/Sedan/SUV, Van/Tempo-traveller/Mini-bus), small vs large objects, crowded vs sparse scenes.
- [ ] Report: Dataset subsection (table, sample figure, split and leakage controls); Discussion of error patterns, dataset bias and limitations (daytime only, one city, crowd-sourced labels).

### Qee110: evaluation lead, YOLO11s runs
- [ ] 6–7 Dec: Write `docs/EXPERIMENTS.md` from section 3 with Naszrul-NZL; agree the epoch budget.
- [ ] 7 Dec: One-epoch smoke test on all three GPU machines; share the timings so the subset size can be fixed.
- [ ] 8–11 Dec: Train YOLO11s for E1 (MV labels) and E3 (ST labels), 3 seeds each; export test predictions.
- [ ] 11–12 Dec: Run the speed benchmark for **all** models on your machine (the reference machine).
- [ ] 12 Dec: Check whether differences between models are real: std across seeds, plus bootstrap confidence intervals over test images for mAP. Produce the main comparison table and the PR curves, confusion matrices, and accuracy-vs-FPS plot.
- [ ] Report: Experimental Results section; discussion of the trade-offs.

### Naszrul-NZL: problem, literature, Gradio app, E2/E4 runs
- [ ] 6–9 Dec: Problem statement and measurable objectives. Literature review of about 10–15 checked papers on traffic-surveillance detection (YOLO family, DETR/RT-DETR, Indian/Asian mixed-traffic datasets), with a comparison table (study, dataset, method, metrics, limitation) and the gap. Justify YOLO11 vs RT-DETR.
- [ ] 8–10 Dec: Run E2 (COCO-pretrained vs fine-tuned, with a class-mapping table) and E4 (YOLO11n) if time allows.
- [ ] 9–12 Dec: `app.py` with Gradio:
  - Input: image or video upload, model selector (YOLO11s / RT-DETR-l), confidence slider.
  - Output: annotated image/video, count per vehicle class, table of detections with confidence, inference time.
  - Error handling: wrong file type, corrupt file, no detections, missing weights, oversized video, each with a clear message.
- [ ] 13 Dec: "How to run the app" in the README, tested on a second machine.
- [ ] Report: Introduction, Literature Review, technique justification; app screenshots.

## 5. Timeline (6 → 17 Dec 2026)

| Date | Milestone | Hand-off |
|---|---|---|
| Sun 6 | Kickoff; repo skeleton; Google Doc created; download starts; literature search starts | |
| Mon 7 | Subset downloaded and converted; draft splits; smoke tests on 3 GPUs; `EXPERIMENTS.md` agreed | timings → wan4qil (subset size) |
| **Tue 8** | **Splits frozen**; full training starts | wan4qil → all |
| Wed 9 – Fri 11 | Training E1–E3 (E4 if time); first app version on early weights | |
| **Fri 11** | All training finished; test predictions exported | GPU owners → wan4qil, Qee110 |
| Sat 12 | Speed benchmark, final tables/plots; app uses final weights | Qee110 → report |
| Sun 13 – Mon 14 | Error analysis; all report sections drafted in the Google Doc | everyone → Zikri809 |
| Tue 15 | Cross-review (section 6); slides | |
| Wed 16 | Run everything from a clean clone; full rehearsal including the live demo | |
| **Thu 17** | **Internal deadline**: report, code and slides final | |

If training slips past Fri 11, cut E4 first, then reduce RT-DETR to fewer seeds (and say so in the report). Never cut the test-set evaluation or the error analysis.

## 6. Cross-review pairs (15 Dec)

- Zikri809 reviews Qee110: do the report numbers match `results/`? Are the comparisons fair?
- Qee110 reviews wan4qil: is the split leakage-free? Is the data analysis correct?
- wan4qil reviews Naszrul-NZL: does the app handle bad input? Are the references real and in IEEE format?
- Naszrul-NZL reviews Zikri809: can a newcomer reproduce everything from the README?

## 7. Rubric coverage

| Rubric A criterion (marks) | Owner | Support | Evidence |
|---|---|---|---|
| Problem, objectives, case-study relevance (10) | Naszrul-NZL | Zikri809 | Introduction, measurable objectives |
| Literature review and technique justification (10) | Naszrul-NZL | Qee110 | Comparison table, gap, YOLO11 vs RT-DETR justification |
| Dataset preparation and experimental design (15) | wan4qil | Qee110 | `docs/DATASET.md`, `data/splits/`, camera-group leakage control, `docs/EXPERIMENTS.md` |
| Implementation and Gradio (15) | Zikri809 (pipeline), Naszrul-NZL (app) | Qee110 | `src/`, `app.py`, README |
| Quantitative evaluation and comparison (25) | Qee110 | Zikri809 | E1–E3 tables, mean ± std, CIs, PR curves, speed benchmark |
| Critical interpretation, limitations, conclusions (15) | wan4qil (errors, limits), Qee110 (trade-offs) | Zikri809 | Failure galleries, per-class/size analysis, Conclusion |
| Report quality and reproducibility (10) | Zikri809 | All | Google Doc in JICT format, IEEE references, pinned environment, configs |

| Rubric B criterion (marks) | Presenter |
|---|---|
| Problem, objectives, methodology (3) | Naszrul-NZL (problem), wan4qil (dataset, split) |
| Results and performance evaluation (6) | Qee110 |
| Critical discussion and justification (4) | wan4qil |
| Gradio interface and live demo (4) | Naszrul-NZL demos; Zikri809 runs a backup laptop |
| Presentation clarity and Q&A (3) | Everyone answers on their own part; Zikri809 opens and closes |

## 8. Rules everyone follows

From `AGENTS.md` and the brief:
- Work on your own branch and open a PR into `main`.
- Commit under your own GitHub identity, with no AI co-author or "generated with" lines.
- Every number in the Google Doc must come from a file in `results/`; put that file's path in a comment on the table.
- Cite only papers you have opened and checked.
- Never commit data, weights or videos; share weights through a shared Drive folder.
- Add new libraries to `requirements.txt` with pinned versions.

## 9. Definition of done (17 Dec)

- [ ] Dataset source, license, classes, subset, split and leakage control documented.
- [ ] E1–E3 done on the same frozen split, with mean ± std; speed measured on one reference machine.
- [ ] All tables and plots generated from `results/`.
- [ ] Error analysis with example images; limitations stated honestly.
- [ ] Gradio app launches from a clean clone and handles bad input.
- [ ] Google Doc report complete (Abstract to References) in JICT format with IEEE references.
- [ ] Slides done; every member has rehearsed their part and the demo.
