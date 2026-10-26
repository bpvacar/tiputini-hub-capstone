"""Clip table for the NatureCube export of the Soundscape Baselines Project.

One row per 5 s mp3 clip. The export has one Perch 2.0 detection per clip, and
`label_status` says what a human did with it:

    verified    the Perch species was confirmed           -> status "verified"
    modified    the Perch species was rejected: the label  -> status "rejected"
                was cleared (105) or lowered to "Aves" (26)
    ai_derived  nobody looked at it                        -> status "unreviewed"

The original Perch label is the first "AI prediction" event in
`segment_history`. For verified clips it always equals the final label
(checked on the 29 Sep 2026 export), so `species` is only set for verified clips.

Two traps in the export:

* `start_timestamp` ends in "Z" but is local time (UTC-5): the file name says
  `20231127T090000-0500` and the export says `2023-11-27T09:00:00Z`. Date and
  hour are taken from the file name.
* It is the start of the 30-min WAV, not of the clip. The `_0000`, `_0001`
  suffix is a counter, not a position, so the clip offset is unknown.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXPORT_CSV = DATA / "audio_detections.csv"
CLIPS_DIR = DATA / "clips"
RESULTS = ROOT / "results"

STATUS = {"verified": "verified", "modified": "rejected", "ai_derived": "unreviewed"}
_RECORDER = re.compile(r"^101(E\d)ARU\d$")
_WAV_TIME = re.compile(r"_(\d{8})T(\d{6})([+-]\d{4})_")


def _perch_label(history: str) -> str | None:
    for event in json.loads(history):
        if event["action"] == "AI prediction":
            return event["label"]
    return None


def load_clips(export_csv: Path = EXPORT_CSV, aru_only: bool = True) -> pd.DataFrame:
    """Clip table with the columns the rest of the project relies on.

    `aru_only` drops the 49 detections from the audio of camera trap videos
    (`101E?WC?`, Aug-Sep 2023, all unreviewed): other device, other period.
    """
    raw = pd.read_csv(export_csv)
    df = pd.DataFrame({
        "clip_id": raw["media"].str.removeprefix("media/Bioacoustics/"),
        "device_id": raw["device_id"],
        "recorder": raw["device_id"].str.extract(_RECORDER, expand=False),
        "status": raw["label_status"].map(STATUS),
        "perch_label": raw["segment_history"].map(_perch_label),
        "perch_score": raw["prediction_accuracy"],
        "species": raw["species"].where(raw["label_status"] == "verified"),
        "common_name": raw["common_name"].where(raw["label_status"] == "verified"),
        "family": raw["family"],
        "wav_name": raw["media_file_reference_location"].str.split("/").str[-1],
        "latitude": raw["latitude"],
        "longitude": raw["longitude"],
    })
    if df["status"].isna().any():
        unknown = sorted(raw.loc[df["status"].isna(), "label_status"].unique())
        raise ValueError(f"unknown label_status values: {unknown}")

    t = df["wav_name"].str.extract(_WAV_TIME)
    df["wav_start_local"] = pd.to_datetime(t[0] + t[1], format="%Y%m%d%H%M%S")
    df["utc_offset"] = t[2]
    df["date"] = df["wav_start_local"].dt.date.astype(str)
    df["hour"] = df["wav_start_local"].dt.hour
    df["path"] = [str(CLIPS_DIR / "Bioacoustics" / c) for c in df["clip_id"]]

    if aru_only:
        df = df[df["recorder"].notna()].reset_index(drop=True)
    return df


def add_split(clips: pd.DataFrame, split: str) -> tuple[pd.DataFrame, list]:
    """Hold-out groups: one recorder per fold, or 10-day date blocks.

    `recorder` is the design of the thesis: the model never hears the test site.
    `date` keeps the sites and holds out time, so it is less strict (a model can
    learn each recorder's background); it is here as a sensitivity check.
    """
    clips = clips.copy()
    if split == "recorder":
        clips["fold"] = clips["recorder"]
    elif split == "date":
        day = (pd.to_datetime(clips["date"]) - pd.Timestamp("2023-10-31")).dt.days
        clips["fold"] = "days " + (day // 10 * 10).astype(str) + "-" + (day // 10 * 10 + 9).astype(str)
    else:
        raise ValueError(f"unknown split {split!r}")
    return clips, sorted(clips["fold"].unique())


def eligible_folds(verified: pd.DataFrame, folds: list, k: int) -> dict[str, list]:
    """Per species, the folds where it has >= k training positives and >= 1 test positive.

    Evaluating a species only on these folds keeps its test set fixed across the
    whole curve (1..k), which is what makes the points of the curve comparable.
    """
    out = {}
    for sp, g in verified.groupby("species"):
        cnt = g["fold"].value_counts().reindex(folds, fill_value=0)
        out[sp] = [f for f in folds if len(g) - cnt[f] >= k and cnt[f] > 0]
    return out


def birdnet_index(labels: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    """BirdNET label position by scientific name and by common name (lowercase)."""
    by_sci, by_common = {}, {}
    for i, label in enumerate(labels):
        sci, _, common = label.partition("_")
        by_sci.setdefault(sci.strip().lower(), i)
        by_common.setdefault(common.strip().lower(), i)
    return by_sci, by_common
