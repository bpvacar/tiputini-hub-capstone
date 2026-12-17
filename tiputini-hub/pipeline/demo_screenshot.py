#!/usr/bin/env python3
"""Figs. 9 and 10 of the final document: screenshots of the HUB demo page (out/demo/index.html).

Opens the page in headless Chromium (Playwright), selects the NatureCube E1 recorder
on the map, waits for the satellite tiles and writes two panels, 1000 CSS px wide at
2.1x (2100 px), so that the labels stay legible at the printed width:

  out/demo/hub_demo_sites.png      header, map, species list and sites without coordinates
  out/demo/hub_demo_indicator.png  the partial indicator, cut below its per-recorder table

Needs internet for the map tiles.

    make screenshot          # after make demo
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "out" / "demo" / "index.html"
OUT = ROOT / "out" / "demo"
WIDTH = 1000       # CSS px; the PNGs are 2100 px wide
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
        # the species list scrolls: cut it below its last whole row, not mid-row
        page.evaluate("""() => {
            const list = document.querySelector('.list');
            const top = list.getBoundingClientRect().top;
            let h = 0;
            for (const r of list.querySelectorAll('tr')) {
                const b = r.getBoundingClientRect().bottom - top;
                if (b <= list.clientHeight) h = b;
            }
            if (h) list.style.maxHeight = h + 'px';
        }""")
        sections = page.locator("main > section")
        sites = sections.nth(0).bounding_box()
        indicator = sections.nth(1).bounding_box()
        table = page.locator("table", has_text="Minutes recorded").last.bounding_box()
        split = sites["y"] + sites["height"] + 8
        top = indicator["y"] - 8
        bottom = table["y"] + table["height"] + 14
        page.screenshot(path=str(OUT / "hub_demo_sites.png"), full_page=True,
                        clip={"x": 0, "y": 0, "width": WIDTH, "height": split})
        page.screenshot(path=str(OUT / "hub_demo_indicator.png"), full_page=True,
                        clip={"x": 0, "y": top, "width": WIDTH, "height": bottom - top})
        browser.close()
    print(f"-> {OUT}/hub_demo_sites.png, hub_demo_indicator.png (site {site})")


if __name__ == "__main__":
    main()
