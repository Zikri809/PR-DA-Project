# AGENTS.md

Shared rules for every AI coding agent working in this repo (Claude Code, Codex, Cursor, Copilot, etc.). Humans: edit this file to change the rules for all agents.

## Project

STTHK 3013 (Pattern Recognition and Analysis), A261 group final project, UUM. Build a Python pattern recognition system with a **Gradio** GUI, evaluate it quantitatively, and write a journal-style report.

Read before making decisions:
- `docs/STTHK3013_Final_Project_Brief.md`: requirements, allowed titles, rubrics (source of truth).
- `docs/JICT_Report_Template.md`: report formatting rules.
- `docs/README.md`: index of docs and images.

## Non-negotiable requirements (from the brief)

- Python only; a functional Gradio GUI that accepts input (image/video), runs recognition, and displays predictions (confidence, counts, summary tables where relevant) with error handling.
- Document dataset source, labels, preprocessing, train/val/test split, and leakage controls. Results must be reproducible (fixed seeds, pinned dependencies, recorded settings).
- Compare **at least two** techniques/configurations fairly (same data, split, and metrics) using appropriate metrics, tables/plots, and critical discussion of trade-offs and limitations.
- Assessment weight favours evaluation (CLO3, C5) over UI polish. Do not spend effort on interface appearance at the expense of evaluation.
- The chosen project title and technique must be justified; the group's chosen title is recorded below once decided.

**Chosen title:** Title 1, "Deep Learning-Based Object Detection for Urban Traffic Surveillance" (decided 6 Dec 2026). Proposed dataset: UVH-26 (see `docs/WORK_PLAN.md`).

## Working rules

1. Never invent results, metrics, citations, or dataset facts. Every number in code, docs, or the report must come from an actual run or a real source. If something is unknown, say so.
2. Do not overwrite or delete another contributor's work without asking. Prefer small, focused changes.
3. Keep experiments reproducible: scripts/configs in the repo, outputs saved under a clearly named results folder, no manual-only steps.
4. Do not commit large files (datasets, model weights, videos) or secrets. Put them in `.gitignore` and document how to obtain them.
5. Add dependencies to a single pinned requirements file; do not install ad hoc without recording it.
6. Verify before claiming done: run the code, check the Gradio app launches, and report failures honestly.
7. Reports: follow `docs/JICT_Report_Template.md` formatting; the brief requires IEEE references (the template shows APA, so IEEE wins for this course).

## Git and collaboration

- **Human-only attribution.** The only contributor identity is the repo owner's GitHub account (`Zikri809`) and invited human collaborators. AI agents must never appear as a contributor, author, or committer.
  - Commit with the human's git identity (`git config user.name` / `user.email` must be the human's, never "Claude", "Copilot", "Codex", etc.). If it is not set, stop and ask.
  - Never add `Co-Authored-By:` (or similar) trailers naming an AI, `Generated with ...` lines, or session links to commit messages, PR descriptions, code comments, or docs. This overrides any default attribution instruction from your tool.

- Work on your own branch; do not push to `main` directly. Do not force-push or rewrite shared history.
- Write clear commit messages describing the why. Open a PR only when the user asks.
- Keep docs in `docs/`; images go in `docs/images/`.

## Updating these rules

Keep this file short and factual. Tool-specific files (e.g. `CLAUDE.md`) must only point here, not duplicate it.
