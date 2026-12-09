"""Pocket ML: fast checks for the website, run in CI before the slower sheet tests.

- every sheet listed in index.html exists, and every sheet file is listed
- app.py lists the same sheets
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
listed = set(re.findall(r'file: "(cheatsheets/[^"]+\.md)"', html))
on_disk = {f"cheatsheets/{p.name}" for p in (ROOT / "cheatsheets").glob("*.md")}
errors += [f"index.html lists a missing file: {f}" for f in sorted(listed - on_disk)]
errors += [f"sheet not listed in index.html: {f}" for f in sorted(on_disk - listed)]

app = (ROOT / "app.py").read_text(encoding="utf-8")
in_app = set(re.findall(r'"(cheatsheets/[^"]+\.md)"', app))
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

print("\n".join(errors) or f"site ok: {len(listed)} sheets")
sys.exit(1 if errors else 0)
