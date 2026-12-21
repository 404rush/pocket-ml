# Changelog

All notable changes to Pocket ML. Dates are in YYYY-MM-DD format.

## Unreleased

### Fixed

- scikit-learn 1.10 deprecated `C` on `LogisticRegression` in favour of `alpha` (`alpha = 1 / C`), which failed seven sheets and projects. Every logistic regression now uses `alpha`, including the grid searches (`logisticregression__alpha`), the MLflow example and the churn service; the explanations describe `alpha` (larger means stronger regularisation).
- The L1 feature-selection example no longer sets the deprecated `liblinear` solver.
- `CalibrationDisplay` sets `strategy="uniform"` explicitly, because its default changes in scikit-learn 1.12.
- `requirements.txt` now asks for `scikit-learn>=1.10`.

## 2.2.0 (2026-12-10)

Practice material, so the path covers doing as well as reading.

### Added

- Exercises at the end of all 25 sheets: five or six each, with a hidden solution, an explanation and a check block that tells you whether your own answer is right.
- Eleven projects with solutions. Six guided projects, one per stage: Expense Tracker, Sales Data Analysis, A/B Test Analysis, Customer Churn Model, Handwritten Digit Classifier and Ship the Churn Model. Five challenges: Clean a Messy Customer File, Customer Segmentation, Demand Forecasting, Support Ticket Router and Ask the Cheat Sheets.
- A new sheet, **ML Interview Prep**, in a new eighth stage, "Getting hired".
- For every stage on the home page: a time estimate, a "ready to move on when you can" checklist and free courses for going deeper.
- `tests/check_site.py` now checks that every code block has a walkthrough and every sheet has at least five exercises.

### Changed

- The test harness runs `projects/` as well as `cheatsheets/`, solutions included, and keeps MLflow from making network calls.
- Deprecation warnings that scikit-learn, XGBoost, LightGBM, CatBoost and UMAP raise about how they're called now fail the tests. Before, only warnings raised in the sheet's own code did, so a few outdated calls slipped through. Those are fixed:
  - LightGBM: `eval_X` and `eval_y` instead of `eval_set` (needs LightGBM 4.7).
  - scikit-learn: `SVC` without `probability=True`, `l1_ratio=1.0` instead of `penalty="l1"`, `TargetEncoder(cv=...)` instead of `random_state`, and an explicit `copy` for `HDBSCAN` (needs scikit-learn 1.9).
  - UMAP: an explicit `compatibility_layout` (needs umap-learn 0.6).

## 2.1.0 (2026-12-09)

Enough material to go from no Python at all to a deployed model.

### Added

- Eight new sheets: **Python Fundamentals**, **Command Line, Git & Jupyter**, **Math for ML**, **Unsupervised Learning**, **Computer Vision**, **LLMs & RAG**, **Big Data: Polars, DuckDB & Spark** and **Deploying Models & MLOps**.
- A **How it works** explanation after every code block in all 24 sheets. The site shows it as a panel attached to the block.
- A new home page: a seven-stage learning path from Python basics to production, with checkboxes, a progress bar and a "Continue" button. Progress is kept in the browser.
- A "Mark as done" button at the end of each sheet, and ticks for finished sheets in the sidebar.
- New libraries in `requirements.txt` for the new sheets, and Java in CI for Spark.

### Changed

- The sidebar and the Gradio app follow the learning path instead of the old topic groups.

### Fixed

- The `/` search shortcut works again after ticking a checkbox.
- Regex sheet: "Gotchas" renamed to Common Mistakes, so every sheet ends the same way. The ML Project Workflow sheet gained its missing Common Mistakes section.

## 2.0.0 (2026-12-09)

The project's relaunch as Pocket ML.

### Added

- Four new sheets: **PyTorch**, **Time Series**, **NLP & Text** and **ML Project Workflow**.
- A Setup block of sample data on every sheet, so each one runs top to bottom.
- A **Common Mistakes** section and "which one when" tables across the sheets.
- `tests/run_sheets.py`, which runs every code block and fails on deprecation warnings, plus a GitHub Actions workflow running it on every push and weekly.
- A new website: search across all sheets, copy buttons, section links, outline, dark mode, mobile layout and print styles.
- Brand: logo, favicon, README banner, social preview, 404 page and web manifest.
- Vercel deployment config with security headers.
- CONTRIBUTING, Code of Conduct, issue and pull request templates.

### Fixed

- About 25 incorrect snippets, including an invalid `CalibratedClassifierCV` method, threshold tuning on the test set, a colorbar with no mappable, a mismatched confidence-interval method and a broken formula table.
- Outdated APIs replaced for pandas 3, scikit-learn 1.7+, Keras 3, seaborn 0.13, SciPy and statsmodels.

### Changed

- Sheets regrouped into Start here, Foundations, Data, Models and Deep learning.
- Over-broad claims ("every plot", "all metrics") replaced with accurate descriptions.

## 1.x

The original twelve sheets.
