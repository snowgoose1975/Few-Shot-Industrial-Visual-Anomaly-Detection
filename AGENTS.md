# Project working rules

- Keep Part 1 source under `src/intro_to_cv/`, tests under `tests/`, and frozen experiment settings under `configs/`.
- Keep AnomalyDINO implementation and its original upstream attribution under `AnomalyDINO/`. Keep locally run outputs under `outputs/` and dataset files under `data/`.
- Keep the curated, provenance-labelled tables and cases under `reports/`, the CVPR manuscript and its figures under `paper/`, and the single-image demo under `demo/`.
- Use descriptive filenames and distinct run IDs. Preserve historical experiments, raw inputs, and archived results. A new run must use a fresh output directory when its source or configuration changes.
- Run the relevant existing tests and verify generated documents and tables. Public release, git push, and submission require the user's confirmation.
