#!/usr/bin/env python3
"""Parse a saved Drive `embeddedfolderview` page into manifest.csv (drive_id, filename).

Usage: python src/parse_listing.py <folder.html> manifest.csv
"""
import csv
import html
import re
import sys

page = open(sys.argv[1], encoding="utf-8").read()
entries = re.findall(
    r'<a href="https://drive\.google\.com/file/d/([A-Za-z0-9_-]+)/view[^"]*"[^>]*>.*?'
    r'<div class="flip-entry-title">(.*?)</div>', page, flags=re.S)
rows = sorted({(i, html.unescape(t).strip()) for i, t in entries}, key=lambda r: r[1])
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["drive_id", "filename"])
    w.writerows(rows)
print(f"{len(rows)} files, {len({r[1] for r in rows})} distinct names")
