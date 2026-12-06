# Work Plan and Task Division

Group: **Zikri809** (lead), **wan4qil**, **Qee110**, **Naszrul-NZL**
Source of requirements: [STTHK3013_Final_Project_Brief.md](STTHK3013_Final_Project_Brief.md). Report format: [JICT_Report_Template.md](JICT_Report_Template.md) (IEEE references).

The marks are mostly for evaluation. In Rubric A, 55 of 100 marks are for dataset/experimental design, quantitative evaluation and critical interpretation. The Gradio UI is part of one 15-mark criterion. So two people own evaluation, and the UI is kept functional but simple.

## 1. Roles at a glance

| Member | Role | Owns (Rubric A criterion, marks) | Report sections (writes first draft) |
|---|---|---|---|
| **Zikri809** | Project lead, integration and reproducibility | Report quality and reproducibility (10); co-owns Implementation (15, pipeline half) | Abstract, Research Methodology (system pipeline, experimental setup), Conclusion; final editing |
| **wan4qil** | Data lead and error analysis | Dataset preparation and experimental design (15); co-owns Critical interpretation (15) | Methodology: Dataset subsection; Discussion: error patterns and limitations |
| **Qee110** | Modelling and evaluation lead | Quantitative evaluation and comparison (25); co-owns Critical interpretation (15) | Experimental Results (tables, plots, comparison) and the trade-off part of the Discussion |
| **Naszrul-NZL** | Literature and Gradio app | Problem and objectives (10); Literature review and technique justification (10); co-owns Implementation (15, Gradio half) | Introduction, Literature Review, Methodology: technique justification, Appendix/README for the app |

Everyone reviews one other person's work (see section 5) and presents their own part (section 6).

## 2. Detailed tasks per member

### Zikri809: lead, integration, reproducibility
- [ ] Run the title decision in Week 1 (see section 4), then update the **Chosen title** line in `AGENTS.md`.
- [ ] Set up the repo skeleton (section 7): `requirements.txt` with pinned versions, `configs/`, `src/`, `results/`, `.gitignore` for data, weights and videos.
- [ ] Write the shared training/evaluation runner, driven by config files: fixed seeds (Python, NumPy, framework), each run's settings and environment (Python, library, GPU/CPU) saved next to its outputs.
- [ ] Integrate Qee110's trained models and Naszrul-NZL's app; make sure `python app.py` works from a clean clone by following the README.
- [ ] Record the hardware and runtime used for every reported number, because inference speed and size are part of the comparison.
- [ ] Report: Abstract, Methodology (pipeline diagram, experimental setup table), Conclusion. Do the final pass for JICT format, IEEE citations, figure/table numbering, and that every number in the text matches a file in `results/`.
- [ ] Prepare the slides and lead the demo rehearsal.

### wan4qil: dataset and error analysis
- [ ] Find the real-world dataset(s) for the chosen title. Record the source URL, licence, citation, size, class list and annotation format.
- [ ] Write `docs/DATASET.md`: source, labels/class definitions, preprocessing steps, class distribution, image resolution stats, and how to download it (data is not committed).
- [ ] Do any annotation, cleaning or format conversion (e.g. to YOLO format) with a script in `src/data/`, not by hand.
- [ ] Build the **train/val/test split** with a fixed seed and save the split lists (`data/splits/*.txt`, these are small and committed).
- [ ] **Leakage controls**: split by source video/scene/location, not by frame, so near-duplicate frames don't end up in both train and test. Check for duplicate images (e.g. perceptual hash) across splits and document the result. Keep the test set untouched until final evaluation.
- [ ] Tag test images with conditions that matter for the title (e.g. day/night, object size small/medium/large, occlusion, crowd density) so results can be broken down by condition.
- [ ] Error analysis after Qee110's runs: false-positive/false-negative galleries, per-condition and per-class results, and the most common failure types with example images.
- [ ] Report: Dataset subsection (with a dataset table and sample images); Discussion on error patterns, dataset bias and limitations.

### Qee110: models, metrics, comparison
- [ ] With Naszrul-NZL, fix the **comparison design** before training (write it in `docs/EXPERIMENTS.md`):
  - Technique A = baseline, Technique B = proposed (e.g. two YOLO versions/sizes, or YOLO vs a non-YOLO detector, or two classifiers for title 13/14).
  - At least one controlled ablation on the proposed method (e.g. input size, augmentation, image enhancement on/off, pretrained vs scratch). Change one variable at a time.
  - Controlled variables: same split, same epoch/time budget, same image size (unless that is the variable), same hardware, same metrics script.
- [ ] Train each configuration with **at least 3 seeds** if compute allows and report mean ± std; if not, say so in the report and explain why.
- [ ] Evaluate on the held-out test set with metrics that fit the task:
  - Detection: mAP@0.5, mAP@0.5:0.95, precision, recall, F1, per-class AP, confusion matrix, PR curves.
  - Tracking/counting (titles 4, 6, 12): MOTA/IDF1/ID switches and counting error (MAE) against manual counts.
  - Classification (titles 5, 13, 14): accuracy, macro-F1, per-class precision/recall, confusion matrix, stratified k-fold CV.
  - Efficiency for all: parameters, model size (MB), inference time/FPS on stated hardware.
- [ ] Check whether differences between techniques are meaningful (std across seeds, or bootstrap confidence intervals on the test set), not just which number is bigger.
- [ ] Save all outputs to `results/<experiment_name>/` (metrics CSV/JSON, curves, confusion matrices, config used). Produce the summary comparison table and plots with a script, not by hand.
- [ ] Hand the best weights to Zikri809/Naszrul-NZL for the app (shared via Drive/Release, not committed).
- [ ] Report: Experimental Results section; the accuracy vs speed vs size trade-off discussion.

### Naszrul-NZL: problem, literature, Gradio
- [ ] Write the problem statement and **measurable objectives** (e.g. "compare A and B on mAP@0.5:0.95 and FPS on the same test set", "build a Gradio app that ...").
- [ ] Literature review: about 10–15 relevant, recent papers (IEEE/Scopus/arXiv). Build a comparison table (study, dataset, method, metrics, result, limitation) and state the gap this project addresses. Use only real, checked references.
- [ ] Justify the chosen technique against alternatives using the literature (accuracy, speed, suitability for the case study).
- [ ] Build `app.py` with Gradio:
  - Input: image upload (and video if the title needs it), model selector (Technique A / B) and confidence threshold slider.
  - Output: annotated image/video, object counts per class, confidence table, inference time.
  - Error handling: missing/corrupt file, wrong file type, no detections, missing weights, all with clear messages instead of crashes.
- [ ] Add a short "How to run the app" section to the README and test it on a machine other than your own.
- [ ] Report: Introduction, Literature Review, technique justification; app screenshots for the Methodology/Results.

## 3. Rubric coverage check

Each criterion has one owner who is accountable for reaching the top band, plus support.

| Rubric A criterion (marks) | Owner | Support | What the top band needs (from the brief) | Evidence in repo/report |
|---|---|---|---|---|
| Problem, objectives, case-study relevance (10) | Naszrul-NZL | Zikri809 | Precise, measurable objectives; strong case-study justification | Introduction; objectives list |
| Literature review and technique justification (10) | Naszrul-NZL | Qee110 | Critically compares studies, defensible gap, justified method | Lit review comparison table |
| Dataset preparation and experimental design (15) | wan4qil | Qee110 | Reproducible source, labels, splits, leakage controls, fair baselines, controlled variables | `docs/DATASET.md`, `data/splits/`, `docs/EXPERIMENTS.md` |
| Implementation and Gradio (15) | Zikri809 (pipeline), Naszrul-NZL (app) | Qee110 | Working reproducible pipeline; Gradio input, inference, prediction display, error handling | `src/`, `app.py`, README run steps |
| Quantitative evaluation and comparison (25) | Qee110 | wan4qil | Appropriate metrics, fair comparison of ≥2 techniques/configs, clear tables/plots, strong evidence | `results/`, comparison tables and plots |
| Critical interpretation, limitations, conclusions (15) | wan4qil (errors, limits), Qee110 (trade-offs) | Zikri809 | Evidence-based trade-offs, error patterns, limitations, justified conclusions | Discussion, failure galleries, Conclusion |
| Report quality and reproducibility (10) | Zikri809 | All | Full structure, coherent writing, IEEE citations, clear figures, reproducible settings | Final report, pinned requirements, configs |

| Rubric B criterion (marks) | Presenter |
|---|---|
| Problem, objectives, methodology (3) | Naszrul-NZL (problem, objectives), wan4qil (dataset, split) |
| Results and performance evaluation (6) | Qee110 |
| Critical discussion and justification (4) | wan4qil |
| Gradio interface and live demo (4) | Naszrul-NZL demos; Zikri809 runs the backup |
| Presentation clarity and Q&A (3) | Everyone answers questions on their own part; Zikri809 opens and closes |

## 4. Timeline

The submission date has not been announced yet. Weeks are counted from when the group starts; adjust once the date is on the UUM Learning Portal.

| Week | Milestone | Main owners |
|---|---|---|
| 1 | Pick the title and technique; repo skeleton; candidate datasets listed; literature search started | All (decision), Zikri809, wan4qil, Naszrul-NZL |
| 2 | Dataset final, cleaned, split and documented; leakage checks done; `EXPERIMENTS.md` agreed; baseline trains end to end | wan4qil, Qee110, Zikri809 |
| 3 | All configurations trained (multiple seeds); first Gradio version working with the baseline | Qee110, Naszrul-NZL |
| 4 | Test-set evaluation, comparison tables/plots, error analysis; app uses the final models | Qee110, wan4qil, Naszrul-NZL, Zikri809 |
| 5 | Full report draft; cross-review; slides | All |
| 6 | Final edit, reproducibility check from a clean clone, demo rehearsal, submit | Zikri809 (lead), all |

**Hand-offs to watch:** split files (wan4qil → Qee110, end of Week 2); trained weights and metrics (Qee110 → Naszrul-NZL, wan4qil, Zikri809, Week 3–4); all report sections (everyone → Zikri809, end of Week 5).

## 5. Cross-review pairs

Each member reviews another member's PR and report section, so nobody checks their own work:

- Zikri809 reviews Qee110 (are results reproducible and do the numbers match `results/`?)
- Qee110 reviews wan4qil (does the split allow fair evaluation, any leakage?)
- wan4qil reviews Naszrul-NZL (does the app work on unusual inputs; are the references real and correctly cited?)
- Naszrul-NZL reviews Zikri809 (can a newcomer run everything from the README?)

## 6. Rules everyone follows

These come from `AGENTS.md` and the brief:

- Work on your own branch and open a PR into `main`; no direct pushes to `main`.
- Commit under your own GitHub identity. Do not add AI co-author lines or "generated with" text anywhere.
- Never type in a number that did not come from an actual run, and never cite a paper you have not checked.
- Do not commit datasets, weights or videos; document how to get them instead.
- Add any new library to `requirements.txt` with a pinned version.

## 7. Proposed repo layout

```
app.py                 # Gradio app (Naszrul-NZL)
requirements.txt       # pinned dependencies (Zikri809)
configs/               # one config per experiment (Qee110)
src/data/              # download, convert, split, leakage checks (wan4qil)
src/train.py, src/evaluate.py  # shared runner (Zikri809, Qee110)
data/splits/           # committed split lists; raw data is git-ignored
results/<experiment>/  # metrics, plots, configs used (Qee110)
docs/DATASET.md, docs/EXPERIMENTS.md, docs/report/
```

## 8. Definition of done (before submission)

- [ ] Title and technique justified in the report and recorded in `AGENTS.md`.
- [ ] Dataset source, licence, labels, preprocessing, split and leakage controls documented.
- [ ] At least two techniques/configurations compared on the same data, split and metrics, with mean ± std or confidence intervals.
- [ ] Tables and plots generated from files in `results/`; every number in the report traceable to them.
- [ ] Error analysis with example failure cases; limitations stated honestly.
- [ ] Gradio app launches from a clean clone and handles bad input without crashing.
- [ ] Report follows the JICT template, has every required section (Abstract to References), and uses IEEE references.
- [ ] Slides ready; every member has rehearsed their part and the live demo.
