#!/usr/bin/env python3
"""Background noise of the E1 sample by local hour, and what it does to the indicator.

The 576 one-minute LIFEPLAN clips of the Deliverable 1 sample (four AudioMoths, one clip
every 10 min over the local day of 5 Oct 2022), listed in
../tiputini-hub/out/birdnet/clips.csv and decoded with ../tiputini-hub/src/lifeplan_dat.py.
For each clip: the full-band RMS level in dBFS, the same RMS that `at_snr` uses, so X dB
more background is X dB less SNR for a bird singing at a constant level.

LIFEPLAN file names and headers are UTC; Ecuador is UTC-5 all year, so every hour here
is local time (the same shift as ../tiputini-hub/pipeline/sampling_frame.py).

Illustration (Discussion of the final document): a bird that sings the same all day and
reaches +10 dB of SNR in the quietest hour. Each hour's SNR is 10 dB minus that hour's
noise above the minimum, and the ratio of estimated to true activity is interpolated
between the SNR steps measured on the synthetic set (results/eval/indicator_by_k.csv,
from `make evaluate`), clipped to +10..-15 dB.

    make noise-by-hour          # ~10 s; needs the E1 sample in ~/tbs-muestra

Writes results/noise/noise_by_clip.csv and results/noise/activity_by_hour.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import HUB, RESULTS, read_audio

LOCAL_OFFSET_H = -5            # LIFEPLAN timestamps are UTC; Ecuador is UTC-5
ANCHOR_DB = 10.0               # SNR of the constant bird in the quietest hour
SNR_STEPS = {"snr+10": 10, "snr+5": 5, "snr+0": 0, "snr-5": -5, "snr-10": -10, "snr-15": -15}
MODELS = [("birdnet", 0)] + [(m, k) for m in ("local", "local+aug") for k in (1, 2, 4, 8)]


def clip_levels(root: Path) -> pd.DataFrame:
    clips = pd.read_csv(HUB / "out" / "birdnet" / "clips.csv")
    clips = clips[clips["status"] == "ok"].drop_duplicates("record_id")
    rows = []
    for c in clips.itertuples():
        path = root / Path(c.local_path).parent.name / Path(c.local_path).name
        pcm, sr = read_audio(str(path))               # fixed key 0x55, as in the pipeline
        y = pcm.astype(np.float64) / 32768.0
        y = y - y.mean()
        utc = pd.Timestamp(c.event_time)
        local = utc + pd.Timedelta(hours=LOCAL_OFFSET_H)
        rows.append({"record_id": c.record_id, "recorder": c.site_id, "file": path.name,
                     "utc_time": utc, "local_time": local, "local_hour": local.hour,
                     "level_dbfs": round(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12), 2),
                     "seconds": round(len(y) / sr, 1)})
    return pd.DataFrame(rows)


def activity_by_hour(levels: pd.DataFrame) -> pd.DataFrame:
    per = levels.groupby(["local_hour", "recorder"]).level_dbfs.median().unstack()
    med = per.median(axis=1)
    floor = med.min()
    out = pd.DataFrame({"noise_db": med - floor,
                        "noise_lo_db": per.min(axis=1) - floor,
                        "noise_hi_db": per.max(axis=1) - floor})
    out["snr_db"] = ANCHOR_DB - out["noise_db"]
    sint = pd.read_csv(RESULTS / "eval" / "indicator_by_k.csv")
    steps = sorted(SNR_STEPS.items(), key=lambda t: t[1])
    xs = [db for _, db in steps]
    snr = np.clip(out["snr_db"].to_numpy(), xs[0], xs[-1])
    for model, k in MODELS:
        d = sint[(sint["model"] == model) & (sint["k"] == k)].set_index("condition")
        name = f"{model.replace('+', '_')}_k{k}"
        out[name] = np.interp(snr, xs, [d.loc[c, "activity_ratio"] for c, _ in steps])
    return out.round(3).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=Path.home() / "tbs-muestra",
                    help="folder with the E1 sample (one subfolder per recorder)")
    args = ap.parse_args()

    out_dir = RESULTS / "noise"
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = clip_levels(args.root)
    levels.to_csv(out_dir / "noise_by_clip.csv", index=False)
    hourly = activity_by_hour(levels)
    hourly.to_csv(out_dir / "activity_by_hour.csv", index=False)

    q, l = hourly.loc[hourly.noise_db.idxmin()], hourly.loc[hourly.noise_db.idxmax()]
    print(f"{len(levels)} clips from {levels.recorder.nunique()} recorders; "
          f"noise spans {hourly.noise_db.max():.1f} dB: quietest at "
          f"{int(q.local_hour):02d}:00, loudest at {int(l.local_hour):02d}:00 local time")
    for col in ("birdnet_k0", "local_k1", "local_k8"):
        print(f"  {col}: estimated/true activity {q[col]:.2f} at {int(q.local_hour):02d}:00, "
              f"{l[col]:.2f} at {int(l.local_hour):02d}:00")


if __name__ == "__main__":
    main()
