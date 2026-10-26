#!/usr/bin/env python3
"""Experimento 1 — corre BirdNET off-the-shelf sobre todas las grabaciones.

Guarda las detecciones CRUDAS. No decide nada aqui: no aplica umbral final, no
colapsa a una prediccion por grabacion, no descarta detecciones. Todo eso pasa
en `evaluate_birdnet.py`, para que el barrido de umbrales (Experimento 2) no
obligue a volver a correr el modelo.

Salidas
-------
results/predictions/birdnet_detections.csv
    Una fila por (grabacion, ventana de 3 s, especie detectada). BirdNET emite
    varias especies por ventana; se conservan todas por encima de `min_conf`.
    Columnas: recording_id, true_species, predicted_species, common_name,
              confidence, start_time, end_time, label

results/predictions/birdnet_recordings.csv
    Una fila por grabacion: duracion, n de ventanas, n de detecciones, si la
    especie verdadera aparece en el vocabulario de BirdNET.

results/metrics/birdnet_run_config.json
    Version del modelo y parametros congelados de la corrida.

results/metrics/species_coverage.csv
    Que especies del pilot existen en las 6522 etiquetas de BirdNET. Que una
    especie NO este es un resultado, no un bug: el modelo off-the-shelf
    estructuralmente no puede acertarla.

Uso
---
    python src/run_birdnet.py
    python src/run_birdnet.py --min-conf 0.01 --overwrite
    python src/run_birdnet.py --use-location     # activa el filtro geografico
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from birdnet_backend import (analyze_file, birdnet_species_index,  # noqa: E402
                             birdnet_version, make_analyzer)
from config import (BIRDNET_CONF, METADATA_CSV, METRICS_DIR, PRED_DIR)  # noqa: E402
from dataset import dataset_summary, load_metadata  # noqa: E402

DETECTIONS_CSV = PRED_DIR / "birdnet_detections.csv"
RECORDINGS_CSV = PRED_DIR / "birdnet_recordings.csv"
RUN_CONFIG_JSON = METRICS_DIR / "birdnet_run_config.json"
COVERAGE_CSV = METRICS_DIR / "species_coverage.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=str(METADATA_CSV))
    ap.add_argument("--min-conf", type=float, default=BIRDNET_CONF["min_conf"],
                    help="umbral MINIMO de almacenamiento, no el de evaluacion. "
                         "Bajarlo guarda mas detecciones y permite barrer umbrales "
                         "mas bajos sin re-correr el modelo.")
    ap.add_argument("--overlap", type=float, default=BIRDNET_CONF["overlap"],
                    help="solape entre ventanas de 3 s (BirdNET admite 0-2.9)")
    ap.add_argument("--sensitivity", type=float, default=BIRDNET_CONF["sensitivity"])
    ap.add_argument("--use-location", action="store_true",
                    help="activa el filtro geografico/estacional de BirdNET usando "
                         "lat/lon/date de la metadata. Apagado por defecto: el "
                         "meta-model puede suprimir especies amazonicas validas.")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="solo N grabaciones (debug)")
    args = ap.parse_args()

    df = load_metadata(Path(args.metadata))
    if args.limit:
        df = df.groupby("species", group_keys=False).head(
            max(1, args.limit // max(1, df["species"].nunique())))
    print(f"Dataset: {len(df)} grabaciones, {df['species'].nunique()} especies "
          f"[{df.attrs.get('source','?')}]")
    print(dataset_summary(df).to_string(index=False))

    if DETECTIONS_CSV.exists() and not args.overwrite:
        sys.exit(f"\n{DETECTIONS_CSV} ya existe. Usa --overwrite para re-correr.")

    analyzer = make_analyzer(num_threads=args.threads)
    version = birdnet_version(analyzer)
    print(f"\nBirdNET {version['version']} | {version['n_labels']} etiquetas | "
          f"{version['model_file']}")

    # --- Cobertura: que especies del pilot conoce BirdNET? -----------------
    index = birdnet_species_index(analyzer)
    cov = []
    for sp in sorted(df["species"].unique()):
        label = index.get(sp.lower())
        cov.append({"species": sp, "in_birdnet": label is not None,
                    "birdnet_label": label or "",
                    "n_recordings": int((df["species"] == sp).sum())})
    cov_df = pd.DataFrame(cov)
    cov_df.to_csv(COVERAGE_CSV, index=False)
    n_missing = int((~cov_df["in_birdnet"]).sum())
    print(f"\nCobertura de especies en BirdNET: "
          f"{len(cov_df)-n_missing}/{len(cov_df)} presentes")
    if n_missing:
        print("  AUSENTES de BirdNET (recall maximo alcanzable = 0 para estas):")
        for s in cov_df.loc[~cov_df["in_birdnet"], "species"]:
            print(f"    - {s}")

    # --- Pasada principal --------------------------------------------------
    det_rows, rec_rows = [], []
    t_start = time.time()
    for i, row in enumerate(df.itertuples(index=False), 1):
        kw = {}
        if args.use_location and str(getattr(row, "lat", "")) not in ("", "nan"):
            try:
                kw = {"lat": float(row.lat), "lon": float(row.lon)}
                if str(row.date).strip():
                    kw["date"] = pd.to_datetime(row.date).to_pydatetime()
            except (ValueError, TypeError):
                kw = {}
        try:
            dets, duration = analyze_file(
                analyzer, row.abs_path, min_conf=args.min_conf,
                sensitivity=args.sensitivity, overlap=args.overlap, **kw)
        except Exception as exc:  # audio corrupto, formato raro, etc.
            print(f"  [{i}/{len(df)}] FALLO {row.recording_id}: {type(exc).__name__}: {exc}")
            rec_rows.append({"recording_id": row.recording_id, "true_species": row.species,
                             "duration_s": None, "n_windows": 0, "n_detections": 0,
                             "error": f"{type(exc).__name__}: {exc}"})
            continue

        for d in dets:
            det_rows.append({
                "recording_id": row.recording_id,
                "true_species": row.species,
                "predicted_species": d["scientific_name"],
                "common_name": d["common_name"],
                "confidence": d["confidence"],
                "start_time": d["start_time"],
                "end_time": d["end_time"],
                "label": d["label"],
            })
        n_windows = len({(d["start_time"], d["end_time"]) for d in dets}) or None
        rec_rows.append({
            "recording_id": row.recording_id, "true_species": row.species,
            "duration_s": duration,
            "n_windows": int(duration // 3) if duration else 0,
            "n_windows_with_detection": n_windows or 0,
            "n_detections": len(dets),
            "true_species_in_birdnet": bool(index.get(row.species.lower())),
            "error": "",
        })
        if i % 10 == 0 or i == len(df):
            el = time.time() - t_start
            print(f"  [{i}/{len(df)}] {el:.0f}s transcurridos, "
                  f"{el/i:.2f}s/grabacion, {len(det_rows)} detecciones")

    det_df = pd.DataFrame(det_rows)
    rec_df = pd.DataFrame(rec_rows)
    det_df.to_csv(DETECTIONS_CSV, index=False)
    rec_df.to_csv(RECORDINGS_CSV, index=False)

    cfg = {
        "birdnet": version,
        "run": {
            "min_conf_stored": args.min_conf,
            "overlap": args.overlap,
            "sensitivity": args.sensitivity,
            "location_filter": args.use_location,
            "n_recordings": len(df),
            "n_species": int(df["species"].nunique()),
            "n_detections": len(det_df),
            "total_audio_minutes": round(float(rec_df["duration_s"].fillna(0).sum()) / 60, 1),
            "wall_seconds": round(time.time() - t_start, 1),
        },
        "note": ("min_conf_stored es solo el umbral de ALMACENAMIENTO. El umbral "
                 "de evaluacion se aplica despues, en evaluate_birdnet.py."),
    }
    RUN_CONFIG_JSON.write_text(json.dumps(cfg, indent=2))

    print(f"\n{len(det_df)} detecciones sobre {len(rec_df)} grabaciones "
          f"({cfg['run']['total_audio_minutes']} min de audio) "
          f"en {cfg['run']['wall_seconds']}s")
    print(f"  -> {DETECTIONS_CSV}")
    print(f"  -> {RECORDINGS_CSV}")
    print(f"  -> {RUN_CONFIG_JSON}")
    if len(det_df):
        top = (det_df.groupby("predicted_species")["confidence"].max()
               .sort_values(ascending=False).head(8))
        print("\nEspecies con mayor confianza maxima en todo el corpus:")
        print(top.to_string())


if __name__ == "__main__":
    main()
