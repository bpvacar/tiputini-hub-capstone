#!/usr/bin/env python3
"""Where factory BirdNET's top species differs from the species the lab verified.

For every NatureCube clip the Sound Forest Lab verified (1,322), the species BirdNET
ranks first for the clip (max over windows, results/birdnet/top5.csv from `make birdnet`)
against the verified species. Synonyms between the two taxonomies count as differences,
so the HUB's synonym table can be checked against this list.

    make confusions

Writes results/confusions.csv: one row per (verified species, BirdNET's top species)
pair that differs, with the number of clips.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data import load_clips

ROOT = Path(__file__).resolve().parents[1]
TOP5 = ROOT / "results" / "birdnet" / "top5.csv"
OUT = ROOT / "results" / "confusions.csv"


def main() -> None:
    clips = load_clips()
    verified = clips.loc[clips["status"] == "verified", ["clip_id", "species"]]
    top = pd.read_csv(TOP5, usecols=["clip_id", "label_1"])
    v = verified.merge(top, on="clip_id", how="inner")
    assert len(v) == len(verified), "every verified clip needs a BirdNET top-5 row"
    v["birdnet_top1"] = v["label_1"].str.split("_").str[0]
    diff = v[v["birdnet_top1"] != v["species"]]
    pairs = (diff.groupby(["species", "birdnet_top1"]).size().rename("clips").reset_index()
             .sort_values(["clips", "species"], ascending=[False, True]))
    pairs.to_csv(OUT, index=False)
    print(f"{len(diff)} of {len(v)} verified clips ({len(diff) / len(v):.1%}): "
          f"BirdNET's top species is not the verified one; {len(pairs)} pairs -> {OUT.name}")
    print(pairs.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
