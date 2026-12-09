# Contributing to Pocket ML

Fixes and new material are welcome, from a one-character typo to a whole new sheet. By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Quick Start

1. Fork the repo and create a branch: `git checkout -b fix/pandas-merge-example`
2. Make your change.
3. Run the sheet you touched: `python tests/run_sheets.py 02`
4. Open a pull request saying what changed and why. The template will ask for the rest.

## Set Up Locally

You need Python 3.11 or newer.

```bash
git clone https://github.com/<you>/pocket-ml.git
cd pocket-ml
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # add -r requirements-dl.txt for the Keras and PyTorch sheets
```

Preview the website while you edit:

```bash
python -m http.server 8000         # then open http://localhost:8000
```

The site reads the Markdown files directly, so a refresh shows your change. There's nothing to build.

## What Helps Most

- A snippet that's wrong, outdated or raises a warning on current library versions
- A missing function or technique that people look up often
- A clearer explanation, table or "which one when" guide
- A new sheet (ideas below)

Not sure whether something fits? Open an issue first and ask.

## Sheets We'd Love

- MLflow and experiment tracking
- Docker and FastAPI for serving models
- Polars and DuckDB
- Recommender systems
- Computer vision with torchvision
- LLM APIs and retrieval-augmented generation

## Rules for Code

- **Every block runs.** Blocks in a sheet run top to bottom in one namespace. Use the data from the sheet's Setup block or create your own small sample data, and don't read files that aren't in the repo.
- **No warnings.** The test treats `DeprecationWarning` and `FutureWarning` from sheet code as failures, so use current APIs.
- If a block can't run in CI (model download, GPU, a real database), put `<!-- norun -->` on the line right before its opening fence. The website then shows a note on it.
- Keep it to one idea per block, short enough to copy and paste. Use descriptive names, not `a`, `b`, `c`.
- Comment the *why* or the output, not what the code obviously does.
- Seed randomness (`np.random.default_rng(42)`, `random_state=42`) so the outputs in comments stay true.
- If you write an output in a comment (`# [1 2 3]`), check that it's what the code prints.

## Sheet Format

````markdown
# Topic Name Cheat Sheet

> One sentence on what the sheet covers.

---

## Setup

```python
import ...
# small sample data used by the rest of the sheet
```

---

## Section Name

```python
# code
```

| Option | Use when |
|--------|----------|
| ... | ... |

---

## Common Mistakes

- The mistake, and what to do instead.
````

## Adding a New Sheet

1. Add `cheatsheets/NN_topic.md` with the next free number. Numbers are permanent IDs, so never renumber existing files.
2. Add it to `GROUPS` in `index.html` (id, label, file, one-line description), in the group where it belongs.
3. Add it to `CHEATSHEETS` in `app.py`.
4. Add a row to the matching table in `README.md`.
5. Add any new libraries to `requirements.txt` (or `requirements-dl.txt`).
6. Run `python tests/run_sheets.py NN`.

## Working on the Website

- Everything lives in `index.html`: styles at the top, markup in the middle, script at the end. Keep it a single file with no build step.
- Libraries load only from `cdn.jsdelivr.net` and `cdnjs.cloudflare.com`. If you add another host, add it to the `Content-Security-Policy` in `vercel.json` too, or the browser will block it.
- Check light mode, dark mode, a phone-width window and keyboard use (`/`, arrow keys, `Enter`, `Esc`) before opening a pull request.
- Every pull request gets a Vercel preview link, so you can check the change live.

## Brand Assets

The logo and favicon are hand-written SVGs in `assets/brand/`. The banner and social preview are rendered from `assets/brand/banner.html`:

```bash
pip install playwright && python -m playwright install chromium
python scripts/render_brand.py
```

## Pull Request Checklist

- [ ] `python tests/run_sheets.py <sheet numbers>` passes for every sheet you changed
- [ ] New libraries are added to the right requirements file
- [ ] New sheets are listed in `index.html`, `app.py` and `README.md`
- [ ] Website changes are checked in light, dark and mobile views
- [ ] The CHANGELOG has a line under "Unreleased"

## Writing Style

Plain, direct sentences. Short tables for comparisons. No filler intros, and no claims like "everything you'll ever need".

## Questions?

Open an issue or start a discussion.

<!-- ﹏𓊝﹏ -->
