#!/usr/bin/env python3
"""Download every file in manifest.csv from the public Drive folder into audio/.

Skips files already present. Fails a file if Drive answers with an HTML page
(quota or confirmation screen) instead of the file itself.

Usage: python src/download.py manifest.csv audio/
"""
import csv
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
manifest, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader(open(manifest)))


def fetch(row):
    dest = out / row["filename"]
    if dest.exists() and dest.stat().st_size > 0:
        return "skip", row["filename"]
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(row["drive_id"]), timeout=120) as r:
                data = r.read()
                ctype = r.headers.get("Content-Type", "")
            if ctype.startswith("text/html"):
                raise RuntimeError(f"got HTML ({len(data)} B)")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return "ok", row["filename"]
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 ** attempt)
    return f"fail: {err}", row["filename"]


t0, done, fails = time.time(), 0, []
with ThreadPoolExecutor(8) as ex:
    for status, name in ex.map(fetch, rows):
        done += 1
        if status.startswith("fail"):
            fails.append((name, status))
        if done % 200 == 0 or done == len(rows):
            print(f"{done}/{len(rows)}  {time.time() - t0:.0f} s  fails {len(fails)}", flush=True)
for name, status in fails:
    print(name, status)
sys.exit(1 if fails else 0)
