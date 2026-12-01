#!/usr/bin/env python3
"""Build the HUB demo: one self-contained HTML page with a map, species lists and the indicator.

    out/demo/index.html     open it in a browser; needs internet only for the map tiles

What it shows, and where each piece comes from:

* **Map.** Every georeferenced site in out/hub.sqlite (camera trap stations) plus
  the six NatureCube recorders (E1-E6, coordinates from the NatureCube export).
  Sites without coordinates (11 LIFEPLAN AudioMoths, 6 Mecheros sites) are listed
  beside the map: the HUB keeps them, it just cannot place them yet.
* **Species list per site.** Camera traps: taxa identified in the station's own
  folders and file names (records.taxon, species rank with a GBIF key), counted in
  files, not individuals. NatureCube: species whose Perch detections a human
  verified, counted in 5 s clips.
* **Indicator.** For the four AudioMoths of the E1 sample (one day, 5 Oct 2022,
  one 60 s clip every 10 min): observed richness R and relative vocal activity
  A_i = minutes with a detection / minutes recorded, from factory BirdNET V2.4 at
  a threshold the user picks. Detections are unvalidated. Optional filters: the
  Tiputini species list (waorani guide + NatureCube), and time of day.
* **Noise correction (illustrative).** Divides A_i by the ratio between estimated
  and true activity that BirdNET showed on the synthetic soundscapes at a given
  SNR (../synthetic-soundscapes). The SNR of each recorder is not measured yet,
  so the user picks it.

Usage:
    python3 pipeline/hub_demo.py
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TESIS = ROOT.parent
OUT = ROOT / "out" / "demo"

sys.path.insert(0, str(TESIS / "naturecube-benchmark" / "src"))
from data import load_clips  # noqa: E402

SNR_LABELS = {"clean": "no added noise", "snr+10": "+10 dB", "snr+5": "+5 dB", "snr+0": "0 dB",
              "snr-5": "-5 dB", "snr-10": "-10 dB", "snr-15": "-15 dB"}


def camera_sites(con) -> tuple[list[dict], list[dict]]:
    # NatureCube recorders are in `sites` since load_observations.py; naturecube_sites()
    # adds them from the export with their verified species, so they are skipped here
    sites = pd.read_sql("select * from sites where site_id not like 'NATURECUBE-%'", con)
    taxa = pd.read_sql("""
        select r.site_id, r.taxon, count(*) as n
        from records r
        where r.taxon_rank = 'species' and r.taxon_gbif_key not in ('', '0')
          and r.taxon_gbif_key is not null and r.modality in ('image', 'video')
          and (r.is_duplicate = 0 or r.is_duplicate is null)
        group by r.site_id, r.taxon""", con)
    # records carry the camera code (TBS-H1650); a site groups its cameras in `note`
    alias = {}
    for s in sites.itertuples():
        if isinstance(s.note, str) and s.note.startswith("camaras:"):
            for cam in s.note.removeprefix("camaras:").split(","):
                alias[f"TBS-{cam.strip()}"] = s.site_id
    taxa["site_id"] = taxa["site_id"].map(lambda x: alias.get(x, x))
    taxa = taxa.groupby(["site_id", "taxon"], as_index=False)["n"].sum()
    placed, unplaced = [], []
    for s in sites.itertuples():
        row = {"id": s.site_id, "label": s.site_label, "modalities": s.modalities,
               "n_records": int(s.n_records), "note": s.note or ""}
        if pd.notna(s.lat):
            t = taxa[taxa["site_id"] == s.site_id].sort_values("n", ascending=False)
            row.update(lat=s.lat, lon=s.lon, kind="camera", source=s.coord_source,
                       species=[{"name": r.taxon, "n": int(r.n)} for r in t.itertuples()],
                       unit="files")
            placed.append(row)
        else:
            unplaced.append(row)
    # camera stations whose photos carry species but that have no row in `sites`
    known = set(sites["site_id"])
    extra = taxa[~taxa["site_id"].isin(known) & (taxa["site_id"] != "")]
    for sid, g in extra.groupby("site_id"):
        unplaced.append({"id": sid, "label": sid.removeprefix("TBS-"), "modalities": "image,video",
                         "n_records": int(g["n"].sum()),
                         "note": f"camera station, {len(g)} species identified; no coordinates in the inventory"})
    return placed, unplaced


def naturecube_sites() -> list[dict]:
    c = load_clips()
    v = c[c["status"] == "verified"]
    out = []
    for rec, g in v.groupby("recorder"):
        sp = g.groupby(["species", "common_name"]).size().sort_values(ascending=False)
        out.append({"id": f"NATURECUBE-{rec}", "label": f"NatureCube {rec}", "kind": "acoustic",
                    "lat": float(g["latitude"].iloc[0]), "lon": float(g["longitude"].iloc[0]),
                    "modalities": "audio", "n_records": int((c["recorder"] == rec).sum()),
                    "note": "Perch 2.0 detections verified by the Sound Forest Lab, Oct-Nov 2023",
                    "source": "NatureCube export", "unit": "verified clips",
                    "species": [{"name": s, "common": cn, "n": int(n)} for (s, cn), n in sp.items()]})
    return out


def lifeplan_sample() -> dict:
    clips = pd.read_csv(ROOT / "out" / "birdnet" / "clips.csv")
    clips = clips[clips["status"] == "ok"].drop_duplicates("record_id")
    frame = pd.read_csv(ROOT / "out" / "e1_sample.csv")[["record_id", "event_time_local", "diel"]]
    clips = clips.merge(frame, on="record_id", how="left")
    det = pd.read_csv(ROOT / "out" / "birdnet" / "detections.csv")
    det = det[det["confidence"] >= 0.1]
    best = det.groupby(["record_id", "scientific_name", "common_name"])["confidence"].max().reset_index()
    names = sorted(best["scientific_name"].unique())
    idx = {n: i for i, n in enumerate(names)}
    common = dict(zip(best["scientific_name"], best["common_name"]))
    # confidences are truncated, not rounded, to 3 decimals: rounding would lift 0.4998
    # to 0.5 and the page would count it at the 0.5 threshold (Table IV does not)
    minutes = []
    for c in clips.sort_values(["site_id", "event_time"]).itertuples():
        b = best[best["record_id"] == c.record_id]
        minutes.append({"site": c.site_id, "t": str(c.event_time_local)[11:16], "diel": c.diel,
                        "d": [[idx[r.scientific_name], math.floor(float(r.confidence) * 1000) / 1000]
                              for r in b.itertuples()]})
    return {"species": names, "common": [common[n] for n in names], "minutes": minutes,
            "date": "2022-10-05"}


def tiputini_list() -> list[str]:
    """Waorani guide (if present: it is not in the repository) + NatureCube verified species."""
    sp = set()
    mapping = TESIS / "guia-waorani" / "mapping.csv"
    if mapping.exists():
        guide = pd.read_csv(mapping)
        sp = {str(l).split("_")[0] for l in guide["birdnet_label"].dropna()}
    else:
        print(f"warning: {mapping} not found; the Tiputini list is NatureCube only")
    c = load_clips()
    sp |= set(c.loc[c["status"] == "verified", "species"].dropna())
    return sorted(sp)


def noise_factors() -> list[dict]:
    p = TESIS / "synthetic-soundscapes" / "results" / "eval" / "indicator_summary.csv"
    ind = pd.read_csv(p)
    ind = ind[(ind["model"] == "birdnet") & ind["condition"].isin(SNR_LABELS)]
    order = list(SNR_LABELS)
    ind = ind.set_index("condition").loc[order]
    return [{"key": k, "label": SNR_LABELS[k], "ratio": round(float(r), 3)}
            for k, r in ind["activity_ratio_median"].items()]


def main() -> None:
    con = sqlite3.connect(ROOT / "out" / "hub.sqlite")
    placed, unplaced = camera_sites(con)
    uniq = "where is_duplicate = 0 or is_duplicate is null"     # exact duplicates are dropped
    n_records = con.execute(f"select count(*) from records {uniq}").fetchone()[0]
    by_mod = dict(con.execute(f"select modality, count(*) from records {uniq} group by modality").fetchall())
    acoustic = naturecube_sites()
    data = {
        "sites": placed + acoustic,
        "unplaced": unplaced,
        "lifeplan": lifeplan_sample(),
        "tiputini_list": tiputini_list(),
        "noise": noise_factors(),
        "summary": {"records": int(n_records), "audio": int(by_mod.get("audio", 0)),
                    "image": int(by_mod.get("image", 0)), "video": int(by_mod.get("video", 0)),
                    "sites": len(placed) + len(acoustic) + len(unplaced),
                    "placed": len(placed) + len(acoustic)},
    }
    template = (Path(__file__).with_name("hub_demo_template.html")).read_text()
    html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    assert "/*__DATA__*/" not in html
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(html)
    kb = len(html.encode()) / 1024
    print(f"-> {OUT / 'index.html'}  ({kb:.0f} KB; {len(data['sites'])} sites on the map, "
          f"{len(unplaced)} without coordinates, {len(data['lifeplan']['minutes'])} sample minutes)")


if __name__ == "__main__":
    main()
