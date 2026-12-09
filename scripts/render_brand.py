"""Render the README banner and social preview PNGs from assets/brand/banner.html.

    pip install playwright && python -m playwright install chromium
    python scripts/render_brand.py

Writes assets/brand/banner.png (1280x400) and assets/brand/social-preview.png (1280x640),
both at 2x pixel density for sharp text.  ﹏𓊝﹏
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

BRAND = Path(__file__).resolve().parent.parent / "assets" / "brand"
SHOTS = {"banner.png": ("readme", 400), "social-preview.png": ("social", 640)}


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for name, (variant, height) in SHOTS.items():
            page = browser.new_page(viewport={"width": 1280, "height": height}, device_scale_factor=2)
            page.goto(f"{(BRAND / 'banner.html').as_uri()}#{variant}")
            page.wait_for_load_state("networkidle")
            page.evaluate("document.fonts.ready")
            page.screenshot(path=BRAND / name, clip={"x": 0, "y": 0, "width": 1280, "height": height})
            print("wrote", BRAND / name)
        browser.close()


if __name__ == "__main__":
    main()
