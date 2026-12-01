#!/usr/bin/env python3
"""Table IV of the report: BirdNET detections on the 576-clip sample, by time of day.

Reads out/birdnet/clips.csv and out/birdnet/detections.csv (written by
run_birdnet_tbs.py) and writes out/birdnet/table_by_band.csv. Time of day uses
the same local-hour cuts as the sampling frame (sampling_frame.DIEL_BINS); the
LIFEPLAN timestamps are UTC, so they are shifted to UTC-5 first.

    python3 pipeline/table_by_band.py [--threshold 0.5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BIRDNET = ROOT / "out" / "birdnet"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sampling_frame import UTC_OFFSET_H, diel  # noqa: E402

BANDS = ["amanecer", "dia", "atardecer", "noche"]
LABELS = {"amanecer": "Dawn", "dia": "Day", "atardecer": "Dusk", "noche": "Night"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.5)
    thr = ap.parse_args().threshold

    clips = pd.read_csv(BIRDNET / "clips.csv", parse_dates=["event_time"])
    clips = clips[clips.status == "ok"]
    assert clips.site_id.str.startswith("LIFEPLAN").all(), "the E1 sample is LIFEPLAN only"
    local = clips.event_time + pd.Timedelta(hours=UTC_OFFSET_H["LIFEPLAN"])
    clips["band"] = diel(local.dt.hour).values

    det = pd.read_csv(BIRDNET / "detections.csv")
    det = det[det.confidence >= thr].merge(clips[["record_id", "band"]], on="record_id")

    rows = []
    for b in BANDS:
        d = det[det.band == b]
        rows.append({"time_of_day": LABELS[b], "clips": int((clips.band == b).sum()),
                     "detections": len(d), "species": d.scientific_name.nunique()})
    rows.append({"time_of_day": "Total", "clips": len(clips), "detections": len(det),
                 "species": det.scientific_name.nunique()})
    table = pd.DataFrame(rows)
    out = BIRDNET / ("table_by_band.csv" if thr == 0.5 else f"table_by_band_{thr:g}.csv")
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nthreshold {thr}; written {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
