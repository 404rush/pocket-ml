<div align="center">

<img src="assets/brand/banner.png" alt="Pocket ML: Python ML cheat sheets that actually run" width="100%" />

<br />
<br />

[![Sheets tested](https://github.com/404rush/pocket-ml/actions/workflows/test-sheets.yml/badge.svg)](https://github.com/404rush/pocket-ml/actions/workflows/test-sheets.yml)
[![Live site](https://img.shields.io/website?url=https%3A%2F%2Fpocket-ml.vercel.app&label=site&up_message=online&color=1f77b4)](https://pocket-ml.vercel.app)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f77b4.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1f77b4.svg)](requirements.txt)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-2ca02c.svg)](CONTRIBUTING.md)

**[Open the site](https://pocket-ml.vercel.app)** &nbsp;&nbsp;&nbsp; **[Browse the sheets](#whats-inside)** &nbsp;&nbsp;&nbsp; **[Contribute](CONTRIBUTING.md)**

</div>

---

Pocket ML is sixteen Python ML cheat sheets, from NumPy and pandas to PyTorch, plus a website to search them. Every code block runs on current library versions, and CI runs all of them on every change and once a week. That means you can paste any snippet into a notebook and it works.

<p align="center">
  <img src="assets/demo.gif" alt="Searching for groupby, opening the pandas GroupBy section, copying a snippet and switching to dark mode" width="900" />
</p>

## Features

- **Code that runs.** Each sheet starts with a small Setup block of sample data, so the whole sheet runs top to bottom. Deprecation warnings count as test failures, so outdated APIs get caught.
- **Search everything.** Press `/` or `Ctrl+K` to search the headings and code of all sixteen sheets, then jump straight to the matching section.
- **Built for lookup.** Copy buttons on every block, an outline of the current sheet, links to individual sections, and "Which one when?" tables where there's a real choice to make.
- **Common Mistakes.** Every sheet ends with the errors people actually make, like data leakage, wrong metrics and pandas 3 surprises.
- **Light, dark, mobile and print.** The site follows your system theme, works on a phone, and prints a clean copy of any sheet.
- **No build step.** The website is one static `index.html` that reads the Markdown files directly, and it deploys to Vercel as-is.

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/home-light.png" alt="Home page in light mode with the sheets grouped by topic" /></td>
    <td width="50%"><img src="assets/screenshots/sheet-dark.png" alt="Model Evaluation sheet in dark mode with the on-this-page outline" /></td>
  </tr>
  <tr>
    <td><img src="assets/screenshots/search.png" alt="Search dialog showing window functions results from pandas and SQL" /></td>
    <td align="center"><img src="assets/screenshots/mobile.png" alt="PyTorch sheet on a phone" width="45%" /></td>
  </tr>
</table>

## What's Inside

### Start here

| Sheet | What you'll find |
|-------|------------------|
| [ML Project Workflow](cheatsheets/16_ml_workflow.md) | The full path from framing a problem to a saved model, a leakage checklist and a debugging table |

### Foundations

| Sheet | What you'll find |
|-------|------------------|
| [NumPy](cheatsheets/01_numpy.md) | Arrays, axes, broadcasting, views vs copies, linear algebra, random generators |
| [Pandas](cheatsheets/02_pandas.md) | Selecting, groupby, merges, reshaping, strings, dates, method chaining, pandas 3 changes |
| [Matplotlib & Seaborn](cheatsheets/04_matplotlib_seaborn.md) | Which chart when, subplots, annotations, ML diagnostic plots |
| [Statistics for ML](cheatsheets/09_statistics_for_ml.md) | Distributions, hypothesis tests, confidence intervals, A/B tests, regression inference |

### Data

| Sheet | What you'll find |
|-------|------------------|
| [SQL for Data Science](cheatsheets/11_sql_data_science.md) | Joins, CTEs, window functions, analytics queries, a SQL to pandas table |
| [Regex for Data Cleaning](cheatsheets/10_regex_data_cleaning.md) | Syntax, groups, lookarounds, pandas `.str` cleaning and extraction recipes |
| [Data Preprocessing](cheatsheets/05_data_preprocessing.md) | Imputation, outliers, scaling, encoding, class imbalance, all without leakage |
| [Feature Engineering](cheatsheets/06_feature_engineering.md) | Ratios, group aggregates, dates, lags, geo and text features, PCA, selection |

### Models

| Sheet | What you'll find |
|-------|------------------|
| [Scikit-learn](cheatsheets/03_scikit_learn.md) | Estimator API, model guide, pipelines, cross-validation, tuning, clustering |
| [Model Evaluation](cheatsheets/07_model_evaluation.md) | Which metric when, threshold tuning, calibration, model comparison, SHAP |
| [XGBoost / LightGBM / CatBoost](cheatsheets/12_xgboost_lightgbm_catboost.md) | Early stopping, categoricals, imbalance, tuning order, monotonic constraints |
| [Time Series](cheatsheets/14_time_series.md) | Resampling, decomposition, stationarity, ETS, SARIMA, ML forecasting |
| [NLP & Text](cheatsheets/15_nlp_text.md) | Cleaning, TF-IDF pipelines, similarity, topics, embeddings, Hugging Face |

### Deep learning

| Sheet | What you'll find |
|-------|------------------|
| [Keras](cheatsheets/08_deep_learning_keras.md) | Keras 3 APIs, callbacks, CNNs, RNNs, transformers, transfer learning, saving |
| [PyTorch](cheatsheets/13_pytorch.md) | Tensors, autograd, `nn.Module`, the training loop, DataLoaders, saving |

File numbers are permanent IDs, not reading order, so links to a sheet never break. New to ML? Start with the workflow sheet and go down the groups.

## Quick Start

Run the site locally. It loads the Markdown files over HTTP, so serve the folder rather than opening the file directly:

```bash
git clone https://github.com/404rush/pocket-ml.git
cd pocket-ml
python -m http.server 8000
```

Then open http://localhost:8000. Links like `/#/pandas/groupby` open a specific section.

Or skip the site and read the Markdown in [`cheatsheets/`](cheatsheets): every sheet renders on GitHub.

## Deploy Your Own

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2F404rush%2Fpocket-ml&project-name=pocket-ml&repository-name=pocket-ml)

Pocket ML is a static site, so there's nothing to build:

1. Import the repo in Vercel (or click the button above).
2. Keep the framework preset on **Other** and leave the build and output settings empty.
3. Deploy. `vercel.json` sets security headers and the Markdown content type, and `.vercelignore` keeps the Python files out of the deployment.

With the CLI:

```bash
npm i -g vercel
vercel          # preview deployment
vercel --prod   # production
```

Any static host works too (GitHub Pages, Netlify, Cloudflare Pages): upload the repo as it is.

If your site ends up on a different address, update the `og:url` and `og:image` tags in `index.html` and the "Open the site" links in this README.

## Tested Code

[`tests/run_sheets.py`](tests/run_sheets.py) pulls every Python block out of each sheet and runs them in order, one sheet per process. A block fails if it raises an error **or** a deprecation or future warning.

```bash
pip install -r requirements.txt -r requirements-dl.txt
python tests/run_sheets.py          # every sheet
python tests/run_sheets.py 02 13    # only pandas and PyTorch
```

A few blocks need a model download, a GPU or your own files. They're marked `<!-- norun -->` in the Markdown, shown with a note on the site, and skipped by the test.

Last full run: Python 3.13, NumPy 2.5, pandas 3.1, scikit-learn 1.9, SciPy 1.18, statsmodels 0.15, Matplotlib 3.11, seaborn 0.13, XGBoost 3.4, LightGBM 4.7, CatBoost 1.2, SHAP 0.54, Keras 3.16 (TensorFlow 2.22) and PyTorch 2.15.

## Project Structure

```
pocket-ml/
├── index.html              the website: one static file, no build step
├── 404.html                not-found page
├── site.webmanifest        app name and icons
├── vercel.json             headers and settings for Vercel
├── cheatsheets/            the 16 sheets, plain Markdown
├── assets/
│   ├── brand/              logo, favicon, banner, social preview (+ banner.html source)
│   ├── screenshots/        images used in this README
│   └── demo.gif
├── tests/run_sheets.py     runs every code block in every sheet
├── scripts/render_brand.py re-renders the banner PNGs from banner.html
├── app.py                  optional Gradio viewer
├── requirements.txt        libraries the sheets use
├── requirements-dl.txt     Keras and PyTorch
└── requirements-app.txt    Gradio, only for app.py
```

## Brand

| Asset | File |
|-------|------|
| Logo | [`assets/brand/logo.svg`](assets/brand/logo.svg) |
| Favicon | [`assets/brand/favicon.svg`](assets/brand/favicon.svg) |
| README banner (1280×400) | [`assets/brand/banner.png`](assets/brand/banner.png) |
| Social preview (1280×640) | [`assets/brand/social-preview.png`](assets/brand/social-preview.png) |

The logo is a jeans pocket holding Python's `>>>` prompt. Colors come from Matplotlib's default `tab10` palette: blue `#1f77b4` for the brand, and blue, orange, green, purple and cyan for the sheet groups. Type is IBM Plex Sans and IBM Plex Mono.

To use the social preview on GitHub, open **Settings → General → Social preview** and upload `assets/brand/social-preview.png`.

## Contributing

Found a wrong snippet or a missing topic? Read [CONTRIBUTING.md](CONTRIBUTING.md), run the sheet you changed through the test, and open a pull request. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). Changes are listed in the [Changelog](CHANGELOG.md).

## License

[MIT](LICENSE). Use, share and adapt freely, with the copyright notice kept.

<div align="center">
<br />
Made by <a href="https://github.com/404rush">Arush Giri</a>
<br />
<sub>﹏𓊝﹏</sub>
</div>
