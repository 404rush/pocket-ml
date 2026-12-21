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

Pocket ML is 25 Python ML cheat sheets and 11 hands-on projects that take you from your first line of Python to a model running behind an API, plus a website that lays them out as an eight-stage learning path. Every code block is followed by a short explanation of what it does, every sheet ends with exercises, and every project comes with a full solution. CI re-runs the code, solutions included, on every change and once a week against the newest library versions, so you can paste a snippet into a notebook and it works.

<p align="center">
  <img src="assets/demo.gif" alt="Ticking off a sheet on the learning path, searching for groupby, copying a snippet, reading its explanation and switching to dark mode" width="900" />
</p>

## Features

- **A path from zero.** The home page is an eight-stage learning path, from Python basics to production and interviews, with a time estimate for each stage. Tick sheets off as you finish them and the site remembers where you got to (in your browser, nothing is sent anywhere).
- **Practice, not just reading.** Every sheet ends with five or six exercises. Each has a hidden solution with an explanation and a check block that tells you whether your own answer is right.
- **Projects with solutions.** Six guided projects, one per stage, build from a command-line app to a churn model shipped as a tested API with a Docker image and drift monitoring. Five challenge projects give you a brief and milestones, with solutions to compare against.
- **Know when you're ready.** Each stage lists the skills you should have before moving on, and free courses for going deeper.
- **Every block explained.** A "How it works" note under each code block walks through what the code does and why, so the sheets teach as well as remind.
- **Code that runs.** Each sheet starts with a small Setup block of sample data, so the whole sheet runs top to bottom. Deprecation warnings count as test failures, so outdated APIs get caught.
- **Search everything.** Press `/` or `Ctrl+K` to search the headings and code of every sheet and project, then jump straight to the matching section.
- **Built for lookup.** Copy buttons on every block, an outline of the current sheet, links to individual sections, and "Which one when?" tables where there's a real choice to make.
- **Common Mistakes.** Every sheet has a section on the errors people actually make, like data leakage, wrong metrics and pandas 3 surprises.
- **Light, dark, mobile and print.** The site follows your system theme, works on a phone, and prints a clean copy of any sheet.
- **No build step.** The website is one static `index.html` that reads the Markdown files directly, and it deploys to Vercel as-is.

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/home-light.png" alt="Home page in light mode showing the learning path and progress" /></td>
    <td width="50%"><img src="assets/screenshots/sheet-dark.png" alt="Docker section of the MLOps sheet in dark mode, with the How it works panel under each block" /></td>
  </tr>
  <tr>
    <td><img src="assets/screenshots/search.png" alt="Search dialog showing window functions results from pandas and SQL" /></td>
    <td align="center"><img src="assets/screenshots/mobile.png" alt="PyTorch sheet on a phone" width="45%" /></td>
  </tr>
</table>

## What's Inside

Read the stages in order if you're starting out, at about 10 hours a week; the whole path takes roughly seven to ten months. For each sheet: read it, run the code, then do the exercises without looking at the solutions. Finish each stage with its project. If you already know the basics, jump straight to the sheet you need.

### 1. Python basics

| Sheet | What you'll find |
|-------|------------------|
| [Python Fundamentals](cheatsheets/17_python_fundamentals.md) | Types, strings, lists, dicts, loops, comprehensions, functions, errors, files, classes |
| [Command Line, Git & Jupyter](cheatsheets/18_command_line_git_jupyter.md) | Terminal basics, virtual environments, Git and GitHub, notebooks, turning a notebook into a script |
| **Project:** [Expense Tracker](projects/p01_expense_tracker.md) | A tested command-line app with subcommands, JSON storage and reports |

### 2. Working with data

| Sheet | What you'll find |
|-------|------------------|
| [NumPy](cheatsheets/01_numpy.md) | Arrays, axes, broadcasting, views vs copies, linear algebra, random generators |
| [Pandas](cheatsheets/02_pandas.md) | Selecting, groupby, merges, reshaping, strings, dates, method chaining, pandas 3 changes |
| [Matplotlib & Seaborn](cheatsheets/04_matplotlib_seaborn.md) | Which chart when, subplots, annotations, ML diagnostic plots |
| [SQL for Data Science](cheatsheets/11_sql_data_science.md) | Joins, CTEs, window functions, analytics queries, a SQL to pandas table |
| [Regex for Data Cleaning](cheatsheets/10_regex_data_cleaning.md) | Syntax, groups, lookarounds, pandas `.str` cleaning and extraction recipes |
| **Project:** [Sales Data Analysis](projects/p02_sales_analysis.md) | Clean a messy orders export, answer business questions in pandas and SQL, chart and summarise |

### 3. Maths & statistics

| Sheet | What you'll find |
|-------|------------------|
| [Math for ML](cheatsheets/19_math_for_ml.md) | Vectors, matrices, linear regression and PCA from scratch, gradients, gradient descent, activations and losses, probability, all in NumPy |
| [Statistics for ML](cheatsheets/09_statistics_for_ml.md) | Distributions, hypothesis tests, confidence intervals, A/B tests, regression inference |
| **Project:** [A/B Test Analysis](projects/p03_ab_test.md) | Power, sample ratio checks, intervals, segments with corrections, why peeking fails, a decision memo |

### 4. Preparing data

| Sheet | What you'll find |
|-------|------------------|
| [Data Preprocessing](cheatsheets/05_data_preprocessing.md) | Imputation, outliers, scaling, encoding, class imbalance, all without leakage |
| [Feature Engineering](cheatsheets/06_feature_engineering.md) | Ratios, group aggregates, dates, lags, geo and text features, PCA, selection |
| [Big Data: Polars, DuckDB & Spark](cheatsheets/23_big_data.md) | Lazy queries in Polars, SQL on Parquet files with DuckDB, PySpark DataFrames, when to reach for which |
| **Challenge:** [Clean a Messy Customer File](projects/p04_messy_data.md) | Duplicates, mixed date formats, income strings, a cleaning log and a validation schema |

### 5. Machine learning

| Sheet | What you'll find |
|-------|------------------|
| [ML Project Workflow](cheatsheets/16_ml_workflow.md) | The full path from framing a problem to a saved model, a leakage checklist and a debugging table |
| [Scikit-learn](cheatsheets/03_scikit_learn.md) | Estimator API, model guide, pipelines, cross-validation, tuning, clustering |
| [Model Evaluation](cheatsheets/07_model_evaluation.md) | Which metric when, threshold tuning, calibration, model comparison, SHAP |
| [XGBoost / LightGBM / CatBoost](cheatsheets/12_xgboost_lightgbm_catboost.md) | Early stopping, categoricals, imbalance, tuning order, monotonic constraints |
| [Unsupervised Learning](cheatsheets/20_unsupervised_learning.md) | K-means, DBSCAN, hierarchical clustering, Gaussian mixtures, choosing k, PCA, UMAP, anomaly detection |
| [Time Series](cheatsheets/14_time_series.md) | Resampling, decomposition, stationarity, ETS, SARIMA, ML forecasting |
| **Project:** [Customer Churn Model](projects/p05_churn_model.md) | Baselines, cross-validated model choice, a profit-based threshold, explanations, a saved model |
| **Challenge:** [Customer Segmentation](projects/p06_segmentation.md) | RFM features, choosing k, stability checks and a segment playbook |
| **Challenge:** [Demand Forecasting](projects/p07_forecasting.md) | A backtest, seasonal baselines, Holt-Winters and a calendar-aware boosting model with a range |

### 6. Deep learning

| Sheet | What you'll find |
|-------|------------------|
| [PyTorch](cheatsheets/13_pytorch.md) | Tensors, autograd, `nn.Module`, the training loop, DataLoaders, saving |
| [Keras](cheatsheets/08_deep_learning_keras.md) | Keras 3 APIs, callbacks, CNNs, RNNs, transformers, transfer learning, saving |
| [Computer Vision](cheatsheets/21_computer_vision.md) | Image tensors, torchvision transforms and augmentation, a CNN from scratch, transfer learning, detection |
| [NLP & Text](cheatsheets/15_nlp_text.md) | Cleaning, TF-IDF pipelines, similarity, topics, embeddings, Hugging Face |
| [LLMs & RAG](cheatsheets/22_llms_and_rag.md) | Calling an LLM API, prompt templates, chunking, vector search with FAISS, a RAG pipeline and its evaluation, structured output, tool use |
| **Project:** [Handwritten Digit Classifier](projects/p08_digit_classifier.md) | A PyTorch CNN with augmentation and early stopping, error analysis, a prediction function |
| **Challenge:** [Support Ticket Router](projects/p09_ticket_router.md) | Text classification, an urgency detector with a recall target, a human-review fallback |
| **Challenge:** [Ask the Cheat Sheets](projects/p10_ask_the_sheets.md) | RAG over Pocket ML itself: chunking, retrieval evaluation, an improvement you can prove, cited answers |

### 7. Production

| Sheet | What you'll find |
|-------|------------------|
| [Deploying Models & MLOps](cheatsheets/24_deploying_models_mlops.md) | Saving models with metadata, MLflow tracking, a FastAPI service, Docker, batch scoring, data validation, tests, CI and drift checks |
| **Project:** [Ship the Churn Model](projects/p11_ship_the_model.md) | Training script with MLflow, a tested FastAPI service, a batch job, a quality gate, Docker, CI and a drift report |

### 8. Getting hired

| Sheet | What you'll find |
|-------|------------------|
| [ML Interview Prep](cheatsheets/25_ml_interview_prep.md) | Python, pandas and SQL questions with solutions, ML and statistics answers, logistic regression and k-means from scratch, system design, portfolio and resume advice |

File numbers are permanent IDs, not reading order, so links to a sheet never break. On the site, each stage also lists the skills to check before moving on and free courses for going deeper.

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

[`tests/run_sheets.py`](tests/run_sheets.py) pulls every Python block out of each sheet and project, exercise solutions included, and runs them in order, one file per process. A block fails if it raises an error **or** a deprecation or future warning, whether from its own code or from scikit-learn, XGBoost, LightGBM, CatBoost or UMAP about how they're called. The Spark examples also need Java 17 or newer.

```bash
pip install -r requirements.txt -r requirements-dl.txt
python tests/run_sheets.py          # every sheet and project
python tests/run_sheets.py 02 13    # only pandas and PyTorch
python tests/run_sheets.py p05      # only the churn project
```

Some blocks need an API key, a model download, a GPU, a server or your own files. They're marked `<!-- norun -->` in the Markdown, shown with a note on the site, and skipped by the test.

Last full run: Python 3.13, NumPy 2.5, pandas 3.1, scikit-learn 1.10, SciPy 1.18, statsmodels 0.15, Matplotlib 3.11, seaborn 0.13, XGBoost 3.5, LightGBM 4.7, CatBoost 1.2, SHAP 0.54, Polars 2.2, DuckDB 2.0, PySpark 4.3, FAISS 1.16, MLflow 3.19, FastAPI 0.166, pandera 0.36, Keras 3.16 (TensorFlow 2.22), PyTorch 2.15 and torchvision 0.29.

## Project Structure

```
pocket-ml/
├── index.html              the website: one static file, no build step
├── 404.html                not-found page
├── site.webmanifest        app name and icons
├── vercel.json             headers and settings for Vercel
├── cheatsheets/            the 25 sheets, plain Markdown, each ending with exercises
├── projects/               11 projects with solutions
├── assets/
│   ├── brand/              logo, favicon, banner, social preview (+ banner.html source)
│   ├── screenshots/        images used in this README
│   └── demo.gif
├── tests/run_sheets.py     runs every code block in every sheet and project
├── tests/check_site.py     checks links, file lists, walkthroughs and exercises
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

The logo is a jeans pocket holding Python's `>>>` prompt. Colors come from Matplotlib's default `tab10` palette: blue `#1f77b4` for the brand, and one tab10 color for each of the eight learning-path stages. Type is IBM Plex Sans and IBM Plex Mono.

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
