#!/usr/bin/env python3
"""Fig. 7 of the report: a screenshot of the HUB demo page (out/demo/index.html).

Opens the page in headless Chromium (Playwright), selects the NatureCube E1 recorder
on the map, waits for the satellite tiles and writes out/demo/hub_demo.png: 1400 CSS
px wide at 1.5x (2100 px), cut below the per-recorder table of the indicator. Needs internet for
the map tiles.

    make screenshot          # after make demo
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "out" / "demo" / "index.html"
OUT = ROOT / "out" / "demo" / "hub_demo.png"
WIDTH = 1400       # CSS px; the PNG is 2100 px wide
SITE = "E1"          # suffix of the NatureCube recorder shown in the side panel


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH, "height": 1200}, device_scale_factor=2100 / WIDTH)
        page.goto(PAGE.as_uri(), wait_until="networkidle")
        site = page.evaluate(
            "s => DATA.sites.find(x => x.kind !== 'camera' && x.id.endsWith(s)).id", SITE)
        page.evaluate("id => showSite(id)", site)
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1500)                    # tile fade-in
        table = page.locator("table", has_text="Minutes recorded").last.bounding_box()
        bottom = table["y"] + table["height"] + 14
        page.screenshot(path=str(OUT), full_page=True,
                        clip={"x": 0, "y": 0, "width": WIDTH, "height": bottom})
        browser.close()
    print(f"-> {OUT} (site {site})")


if __name__ == "__main__":
    main()
