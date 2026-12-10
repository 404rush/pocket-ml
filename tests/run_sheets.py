"""Pocket ML: run every ```python block in the cheat sheets and projects, top to bottom, one file per process.

Blocks in a sheet share one namespace, so a sheet's "Setup" block feeds the rest.
Put <!-- norun --> on the line right before a fence to skip a block that needs
the network, a GPU, a real database or a file you don't have.

Deprecation and future warnings raised by sheet code count as failures, so the
sheets stay current with the libraries.

Usage:
    python tests/run_sheets.py                 # all sheets and projects
    python tests/run_sheets.py 02 07           # files whose name starts with 02 or 07
    python tests/run_sheets.py p05             # one project
"""
# ﹏𓊝﹏
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHEETS = ROOT / "cheatsheets"
PROJECTS = ROOT / "projects"
FENCE = re.compile(r"(<!--\s*norun\s*-->\s*\n)?```python\n(.*?)```", re.S)

RUNNER = r'''
import sys, warnings, traceback, json, os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # no network calls from the MLflow examples
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")

# Warnings raised in the sheet's own code, or by these libraries about how they're called, fail the block.
OWN_OR_API = r"^(sheet|sklearn|lightgbm|xgboost|catboost|umap)(\.|$)"
for cat in (DeprecationWarning, PendingDeprecationWarning, FutureWarning):
    warnings.filterwarnings("error", category=cat, module=OWN_OR_API)
# Library default changes that need no action from the reader
warnings.filterwarnings("ignore", message=".*default engine for reading.*")

blocks = json.load(open(sys.argv[1]))
ns = {"__name__": "sheet"}
for i, (line, code) in enumerate(blocks):
    try:
        exec(compile(code, f"block@line{line}", "exec"), ns)
    except Exception as e:
        print(f"FAIL block at line {line}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=-3)
        sys.exit(1)
    plt.close("all")
print(f"OK {len(blocks)} blocks")
'''


def blocks_of(path):
    text = path.read_text(encoding="utf-8")
    out, skipped = [], 0
    for m in FENCE.finditer(text):
        if m.group(1):
            skipped += 1
            continue
        line = text.count("\n", 0, m.start(2)) + 1
        out.append((line, m.group(2)))
    return out, skipped


def main(prefixes):
    import json
    files = sorted(SHEETS.glob("*.md")) + sorted(PROJECTS.glob("*.md"))
    if prefixes:
        files = [f for f in files if f.name.startswith(tuple(prefixes))]
    failed = []
    for f in files:
        blocks, skipped = blocks_of(f)
        with tempfile.TemporaryDirectory() as tmp:
            bj = Path(tmp) / "blocks.json"
            bj.write_text(json.dumps(blocks))
            rp = Path(tmp) / "runner.py"
            rp.write_text(RUNNER)
            (Path(tmp) / "cheatsheets").symlink_to(SHEETS)   # projects may read the sheets
            t0 = time.time()
            p = subprocess.run([sys.executable, "-I", str(rp), str(bj)], cwd=tmp,
                               capture_output=True, text=True, timeout=1800)
            dt = time.time() - t0
        status = "pass" if p.returncode == 0 else "FAIL"
        print(f"[{status}] {f.name}: {len(blocks)} run, {skipped} skipped, {dt:.0f}s")
        if p.returncode != 0:
            failed.append(f.name)
            out = (p.stdout + p.stderr).strip().splitlines()
            head = [l for l in out if l.startswith("FAIL block")]
            print("    " + "\n    ".join(head + out[-6:]))
    print(f"\n{len(files) - len(failed)}/{len(files)} files passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
