"""Pocket ML: fast checks for the website, run in CI before the slower sheet tests.

- every sheet and project listed in index.html exists, and every file is listed
- app.py lists the same files
- every code block is followed by a "How it works" walkthrough (check blocks and text output excepted)
- every cheat sheet ends with an Exercises section of at least five exercises
- vercel.json and site.webmanifest are valid JSON, and the files they point to exist
"""
# ﹏𓊝﹏
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
errors = []

html = (ROOT / "index.html").read_text(encoding="utf-8")
listed = set(re.findall(r'file: "((?:cheatsheets|projects)/[^"]+\.md)"', html))
on_disk = {f"{d}/{p.name}" for d in ("cheatsheets", "projects") for p in (ROOT / d).glob("*.md")}
errors += [f"index.html lists a missing file: {f}" for f in sorted(listed - on_disk)]
errors += [f"sheet not listed in index.html: {f}" for f in sorted(on_disk - listed)]

app = (ROOT / "app.py").read_text(encoding="utf-8")
in_app = set(re.findall(r'"((?:cheatsheets|projects)/[^"]+\.md)"', app))
errors += [f"app.py and index.html disagree on: {f}" for f in sorted(in_app ^ listed)]

for name in ("vercel.json", "site.webmanifest"):
    try:
        data = json.loads((ROOT / name).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        errors.append(f"{name} is not valid JSON: {e}")
        continue
    if name == "site.webmanifest":
        errors += [f"manifest icon missing: {i['src']}" for i in data["icons"] if not (ROOT / i["src"]).exists()]

for ref in re.findall(r'(?:href|src)="((?:assets|cheatsheets)/[^"#?]+)"', html):
    if not (ROOT / ref).exists():
        errors.append(f"index.html references a missing file: {ref}")

FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n", re.S | re.M)
for rel in sorted(on_disk):
    text = (ROOT / rel).read_text(encoding="utf-8")
    for m in FENCE.finditer(text):
        lang, body = m.group(1), m.group(2)
        if lang == "text" or body.startswith("# Check your answer"):
            continue
        after = text[m.end():m.end() + 80].lstrip()
        if not after.startswith("**How it works**"):
            errors.append(f"{rel}:{text.count(chr(10), 0, m.start()) + 1} code block has no How it works walkthrough")
    if rel.startswith("cheatsheets/"):
        ex = re.search(r"^## Exercises\n(.*?)(?=^## |\Z)", text, re.S | re.M)
        if not ex:
            errors.append(f"{rel}: no Exercises section")
        elif len(re.findall(r"^### ", ex.group(1), re.M)) < 5:
            errors.append(f"{rel}: fewer than five exercises")

files = len(listed)
print("\n".join(errors) or f"site ok: {files} sheets and projects, walkthroughs and exercises present")
sys.exit(1 if errors else 0)
