# Changelog

All notable changes to Pocket ML. Dates are in YYYY-MM-DD format.

## Unreleased

Nothing yet.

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
