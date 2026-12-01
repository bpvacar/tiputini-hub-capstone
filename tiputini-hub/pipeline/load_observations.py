#!/usr/bin/env python3
"""Fill the `detections` and `annotations` tables of out/hub.sqlite (schema/hub.sql).

Two sources, each replaced in full on every run:

* **BirdNET on the 576-clip E1 sample** (out/birdnet/detections.csv, written by
  run_birdnet_tbs.py): model detections on records the hub already holds.
* **NatureCube** (Soundscape Baselines Project, Sound Forest Lab): a third-party
  contribution. Its 2,920 recorder clips enter as records with their own sites
  (the six recorders, with coordinates) and deployments; each clip's Perch 2.0
  prediction is a detection, and the lab's review of it (confirmed or rejected) is
  an annotation that points to that detection. Clips nobody reviewed have a
  detection and no annotation. The 49 clips from camera-trap videos are left out,
  as in the benchmark.

Ends with PRAGMA foreign_key_check and stops if any key does not resolve.

    python pipeline/load_observations.py      # after src/normalize.py; `make observations`
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "out" / "hub.sqlite"
BIRDNET = ROOT / "out" / "birdnet"
NC_EXPORT = Path(os.environ.get(
    "NATURECUBE_EXPORT", ROOT.parent / "naturecube-benchmark" / "data" / "audio_detections.csv"))
sys.path.insert(0, str(ROOT.parent / "naturecube-benchmark" / "src"))

from data import load_clips  # noqa: E402

NC_DATASET = "Soundscape Baselines Project (NatureCube)"
NC_SOURCE = "NatureCube export (Sound Forest Lab)"
NC_FOLDER = "NatureCube_2023/"          # path under the TBS data root, as on /NAS
E1_SOURCE = "tiputini-hub (E1 sample)"
WAV_MINUTES = 30                         # a clip lies somewhere inside its 30-min WAV
REVIEW = {"verified", "update", "updated label", "unverified"}


def hid(*parts) -> str:
    """16-hex id, the same scheme as records.record_id."""
    return hashlib.sha1("|".join("" if p is None else str(p) for p in parts).encode()).hexdigest()[:16]


def birdnet_e1() -> pd.DataFrame:
    d = pd.read_csv(BIRDNET / "detections.csv")
    out = pd.DataFrame({
        "record_id": d["record_id"], "model": "BirdNET V2.4", "run": "out/birdnet/run_config.json",
        "start_s": d["start_s"], "end_s": d["end_s"], "taxon": d["scientific_name"],
        "taxon_verbatim": d["scientific_name"] + "_" + d["common_name"],
        "confidence": d["confidence"].round(6), "detected_at": None, "source": E1_SOURCE})
    out["detection_id"] = [hid(*r) for r in
                           out[["record_id", "model", "start_s", "end_s", "taxon_verbatim"]].itertuples(index=False)]
    return out.drop_duplicates("detection_id")


def naturecube() -> dict[str, pd.DataFrame]:
    clips = load_clips(NC_EXPORT)                                   # ARU clips only
    raw = pd.read_csv(NC_EXPORT)
    raw["clip_id"] = raw["media"].str.removeprefix("media/Bioacoustics/")
    c = clips.merge(raw[["clip_id", "media", "file_size", "duration_in_seconds",
                         "prediction_accuracy", "segment_history"]], on="clip_id", how="left")
    c["source_path"] = NC_FOLDER + c["media"]
    c["record_id"] = c["source_path"].map(hid)
    c["site_id"] = "NATURECUBE-" + c["recorder"]
    c["deployment_id"] = "NC-" + c["recorder"]
    start = c["wav_start_local"]
    end = start + pd.Timedelta(minutes=WAV_MINUTES)
    iso = lambda s: s.dt.strftime("%Y-%m-%d %H:%M:%S")            # noqa: E731

    sites = (c.groupby("site_id").agg(lat=("latitude", "first"), lon=("longitude", "first"),
                                      n_records=("record_id", "size")).reset_index())
    sites["site_label"] = sites["site_id"].str.removeprefix("NATURECUBE-")
    sites["coord_source"] = "NatureCube export"
    sites["coord_status"] = "resolved"
    sites["modalities"] = "audio"
    sites["note"] = "Soundscape Baselines Project recorder (Sound Forest Lab)"

    g = c.assign(end=end).groupby("deployment_id")
    deployments = pd.DataFrame({
        "deployment_id": g.size().index, "project": "Soundscape Baselines Project",
        "modality": "audio", "device_id": g["device_id"].first().values,
        "site_id": g["site_id"].first().values, "position": None,
        "start_ts": iso(g["wav_start_local"].min()).values, "end_ts": iso(g["end"].max()).values,
        "n_files": g.size().values, "bytes": g["file_size"].sum().astype(int).values,
        "duration_h": None, "in_duplicates_folder": 0, "source_folder": NC_FOLDER.rstrip("/")})

    records = pd.DataFrame({
        "record_id": c["record_id"], "source_path": c["source_path"], "dataset": NC_DATASET,
        "modality": "audio", "media_format": "mp3", "bytes": c["file_size"].astype(int),
        "content_hash": None, "lat": c["latitude"], "lon": c["longitude"],
        "coord_source": "NatureCube export", "taxon_verbatim": None, "taxon": None,
        "taxon_rank": None, "taxon_gbif_key": None, "taxon_source": None, "taxon_confidence": None,
        "is_system_file": 0, "event_time": iso(start), "time_min": iso(start), "time_max": iso(end),
        "time_source": "filename", "time_precision": "interval", "time_evidence": c["wav_name"],
        "time_note": "clip offset inside the 30-min WAV unknown", "exif_agrees": None,
        "exif_time": None, "time_trusted": 1, "deployment_id": c["deployment_id"],
        "site_id": c["site_id"], "device_id": c["device_id"], "is_duplicate": 0,
        "canonical_record_id": None})
    record_audio = pd.DataFrame({
        "record_id": c["record_id"], "duration_s_inferred": c["duration_in_seconds"],
        "sample_rate_hz_assumed": None, "channels_assumed": None, "bit_depth_assumed": None,
        "container": "mp3"})

    det_rows, ann_rows = [], []
    for r in c.itertuples():
        hist = json.loads(r.segment_history)
        pred = next(e for e in hist if e["action"] == "AI prediction")
        det_id = hid(r.record_id, "Perch 2.0", pred["label"])
        conf = None if pd.isna(r.prediction_accuracy) else round(float(r.prediction_accuracy) / 100, 6)
        det_rows.append({"detection_id": det_id, "record_id": r.record_id, "model": "Perch 2.0",
                         "run": "NatureCube pipeline (Sound Forest Lab)", "start_s": None,
                         "end_s": None, "taxon": pred["label"], "taxon_verbatim": pred["label"],
                         "confidence": conf, "detected_at": pred["timestamp"], "source": NC_SOURCE})
        if r.status not in ("verified", "rejected"):
            continue
        reviews = [e for e in hist if e["action"] in REVIEW]
        last = reviews[-1] if reviews else {}
        verified = r.status == "verified"
        ann_rows.append({
            "annotation_id": hid(r.record_id, "review", pred["label"]), "record_id": r.record_id,
            "detection_id": det_id, "start_s": None, "end_s": None,
            "taxon": r.species if verified else pred["label"],
            "status": "present" if verified else "absent",
            "annotator": last.get("actor") or "Sound Forest Lab", "annotated_at": last.get("timestamp"),
            "protocol": "review of a Perch 2.0 detection: the proposed species is confirmed or rejected",
            "source": NC_SOURCE})
    return {"sites": sites, "deployments": deployments, "records": records,
            "record_audio": record_audio, "detections": pd.DataFrame(det_rows),
            "annotations": pd.DataFrame(ann_rows)}


def main() -> None:
    con = sqlite3.connect(DB)
    cols = {t: [r[1] for r in con.execute(f"pragma table_info({t})")]
            for t in ("sites", "deployments", "records", "record_audio", "detections", "annotations")}
    if not cols["detections"]:
        raise SystemExit("out/hub.sqlite has no detections table: rebuild it with src/normalize.py")
    # replace both sources in full (children first)
    con.execute("delete from annotations where source in (?, ?)", (NC_SOURCE, E1_SOURCE))
    con.execute("delete from detections where source in (?, ?)", (NC_SOURCE, E1_SOURCE))
    con.execute("delete from record_audio where record_id in (select record_id from records where dataset = ?)",
                (NC_DATASET,))
    con.execute("delete from records where dataset = ?", (NC_DATASET,))
    con.execute("delete from deployments where project = 'Soundscape Baselines Project'")
    con.execute("delete from sites where site_id like 'NATURECUBE-%'")

    nc = naturecube()
    for t in ("sites", "deployments", "records", "record_audio", "detections", "annotations"):
        nc[t][cols[t]].to_sql(t, con, index=False, if_exists="append")
    e1 = birdnet_e1()
    e1[cols["detections"]].to_sql("detections", con, index=False, if_exists="append")
    bad = con.execute("PRAGMA foreign_key_check").fetchall()
    if bad:
        con.rollback(); con.close()
        raise SystemExit(f"{len(bad)} foreign keys do not resolve, e.g. {bad[:5]}")
    con.commit()
    for q, label in [
        ("select source, model, count(*) from detections group by 1, 2", "detections"),
        ("select source, status, count(*) from annotations group by 1, 2", "annotations"),
    ]:
        print(label)
        for r in con.execute(q):
            print("  ", *r)
    print(f"NatureCube: {len(nc['records']):,} records in {len(nc['sites'])} sites")
    con.close()


if __name__ == "__main__":
    main()
