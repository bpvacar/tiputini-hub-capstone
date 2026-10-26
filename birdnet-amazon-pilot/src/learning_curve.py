#!/usr/bin/env python3
"""Experimento 6 — curva de aprendizaje del clasificador local.

Responde la version pilot de la pregunta de tesis:

    cuantas grabaciones etiquetadas por especie hacen falta para que un
    clasificador local sobre embeddings de BirdNET alcance a BirdNET
    off-the-shelf?

Diseno
------
* El TEST SET ES FIJO en todas las corridas. Es el mismo split held-out del
  Experimento 5, agrupado, y BirdNET se evalua sobre exactamente esas
  grabaciones. Si el test cambiara con el tamano de train, la curva mezclaria
  dos efectos y no significaria nada.
* Para cada tamano n se muestrean n grabaciones por especie del pool de train,
  con varias semillas, y se reporta media +- SD del macro F1. Con datasets
  pequenos la varianza entre submuestras es enorme: la SD es parte del
  resultado, no decoracion.
* Solo se prueban tamanos que el pool de train soporta de verdad para TODAS
  las especies. No se extrapola.

Lo que esta curva NO permite decir
----------------------------------
No permite fijar "el punto de cruce" con autoridad. Con este n, las bandas se
solapan. Es una ESTIMACION PILOT del orden de magnitud, y asi hay que
presentarla.

Uso
---
    python src/learning_curve.py
    python src/learning_curve.py --seeds 1 2 3 4 5 6 7 8 9 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plots  # noqa: E402
from config import (LEARNING_CURVE_SEEDS, METADATA_CSV, METRICS_DIR,  # noqa: E402
                    PRED_DIR, RANDOM_STATE)
from dataset import grouped_split, load_metadata  # noqa: E402
from metrics import classification_metrics, top1_predictions  # noqa: E402
from train_local_classifier import (EMB_INDEX, EMB_NPZ,  # noqa: E402
                                    aggregate_to_recording, build_models,
                                    score_matrix, subsample_windows)

CANDIDATE_SIZES = [2, 3, 5, 8, 10, 15, 20, 30]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--group-key", default="recording_id")
    ap.add_argument("--max-windows-per-recording", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=LEARNING_CURVE_SEEDS)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--sizes", type=int, nargs="+", default=None)
    args = ap.parse_args()

    if not EMB_NPZ.exists():
        sys.exit("Faltan embeddings. Corre primero: python src/extract_embeddings.py")

    X_all = np.load(EMB_NPZ)["X"]
    idx_full = pd.read_csv(EMB_INDEX)
    meta = load_metadata(Path(METADATA_CSV), strict=False)
    species = sorted(meta["species"].unique())

    train_meta, test_meta, gkey = grouped_split(
        meta, test_size=args.test_size, group_key=args.group_key,
        random_state=RANDOM_STATE)
    te_ids = set(test_meta["recording_id"])
    truth = dict(zip(meta["recording_id"].astype(str), meta["species"]))

    keep = subsample_windows(idx_full, args.max_windows_per_recording, RANDOM_STATE)
    idx = idx_full.loc[keep].reset_index(drop=True)
    X = X_all[keep]
    te_m = idx["recording_id"].isin(te_ids).to_numpy()
    Xte, rec_te = X[te_m], idx.loc[te_m, "recording_id"].to_numpy()

    pool = train_meta.groupby("species")["recording_id"].apply(list).to_dict()
    avail = {s: len(v) for s, v in pool.items()}
    max_n = min(avail.values())
    sizes = args.sizes or [n for n in CANDIDATE_SIZES if n <= max_n]
    if not sizes:
        sys.exit(f"Pool de train demasiado pequeno: {avail}")

    print(f"Split agrupado por `{gkey}`: train={len(train_meta)}, "
          f"test={len(test_meta)} (FIJO)")
    print(f"Grabaciones de train disponibles por especie: {avail}")
    print(f"Tamanos evaluables: {sizes}  (tope = {max_n}, el de la especie mas escasa)")
    print(f"Semillas: {args.seeds}\n")

    # --- referencia BirdNET sobre el MISMO test --------------------------
    det = pd.read_csv(PRED_DIR / "birdnet_detections.csv")
    rec = pd.read_csv(PRED_DIR / "birdnet_recordings.csv")
    rec_t = rec[rec["recording_id"].astype(str).isin(te_ids)]
    det_t = det[det["recording_id"].astype(str).isin(te_ids)]
    refs = {}
    for mode in ("open", "restricted"):
        pr = top1_predictions(det_t, rec_t, species, args.threshold, mode)
        refs[mode] = classification_metrics(pr["true_species"],
                                            pr["predicted_species"], species)[1]["macro_f1"]
        print(f"Referencia BirdNET {mode:11s} macro F1 = {refs[mode]:.3f}")

    # --- barrido ----------------------------------------------------------
    rows = []
    for n in sizes:
        for seed in args.seeds:
            rng = np.random.default_rng(seed * 1000 + n)
            chosen = []
            for sp, ids in pool.items():
                chosen += list(rng.choice(ids, size=min(n, len(ids)), replace=False))
            tr_m = idx["recording_id"].isin(set(chosen)).to_numpy()
            Xtr, ytr = X[tr_m], idx.loc[tr_m, "species"].to_numpy()
            if len(set(ytr)) < len(species):
                continue          # alguna especie se quedo sin ventanas
            for name, model in build_models(seed).items():
                try:
                    model.fit(Xtr, ytr)
                    scores, classes = score_matrix(model, Xte)
                    agg = aggregate_to_recording(scores, rec_te, classes)
                    agg["true_species"] = agg["recording_id"].astype(str).map(truth)
                    _, cs = classification_metrics(agg["true_species"],
                                                   agg["predicted_species"], species)
                    rows.append({"n_per_species": n, "seed": seed, "model": name,
                                 "macro_f1": cs["macro_f1"], "accuracy": cs["accuracy"],
                                 "n_train_windows": int(tr_m.sum())})
                except Exception as exc:
                    print(f"  n={n} seed={seed} {name}: {type(exc).__name__}")
        done = [r for r in rows if r["n_per_species"] == n]
        if done:
            print(f"  n={n:2d}/especie: {len(done)} corridas, "
                  f"macro F1 = {np.mean([r['macro_f1'] for r in done]):.3f}")

    raw = pd.DataFrame(rows)
    raw.to_csv(METRICS_DIR / "learning_curve_raw.csv", index=False)
    curve = (raw.groupby(["model", "n_per_species"])
             .agg(mean_macro_f1=("macro_f1", "mean"),
                  std_macro_f1=("macro_f1", "std"),
                  min_macro_f1=("macro_f1", "min"),
                  max_macro_f1=("macro_f1", "max"),
                  n_runs=("macro_f1", "size"),
                  mean_train_windows=("n_train_windows", "mean"))
             .reset_index().fillna({"std_macro_f1": 0.0}))
    curve.to_csv(METRICS_DIR / "learning_curve.csv", index=False)

    print("\n=== Curva de aprendizaje ===")
    print(curve.round(3).to_string(index=False))

    ref = refs["restricted"]
    plots.fig_learning_curve(curve, birdnet_ref=ref,
                             birdnet_label="BirdNET off-the-shelf (restricted)")

    # --- cruce (con toda la cautela) --------------------------------------
    crossings = {}
    for model, g in curve.groupby("model"):
        g = g.sort_values("n_per_species")
        above = g[g["mean_macro_f1"] >= ref]
        if len(above) == 0:
            crossings[model] = None
        else:
            n_star = int(above.iloc[0]["n_per_species"])
            row = above.iloc[0]
            # el cruce solo es creible si la banda +-1SD no cubre la referencia
            robust = bool(row["mean_macro_f1"] - row["std_macro_f1"] > ref)
            crossings[model] = {"n_per_species": n_star,
                                "mean_macro_f1": float(row["mean_macro_f1"]),
                                "std": float(row["std_macro_f1"]),
                                "separated_by_1sd": robust}
    print("\n=== Cruce estimado (ESTIMACION PILOT, no un resultado definitivo) ===")
    for m, c in crossings.items():
        if c is None:
            print(f"  {m}: no alcanza a BirdNET ({ref:.3f}) con "
                  f"<= {max(sizes)} grabaciones/especie")
        else:
            flag = "" if c["separated_by_1sd"] else "  <- la banda +-1SD toca la referencia"
            print(f"  {m}: >= {c['n_per_species']} grabaciones/especie "
                  f"(F1={c['mean_macro_f1']:.3f} +-{c['std']:.3f}){flag}")

    (METRICS_DIR / "learning_curve_summary.json").write_text(json.dumps({
        "group_key": gkey, "sizes": sizes, "seeds": args.seeds,
        "n_test_recordings": len(test_meta),
        "available_train_per_species": avail,
        "birdnet_reference": refs, "crossings": crossings,
        "caveat": ("Estimacion pilot. Las bandas +-1SD se solapan con la "
                   "referencia en varios puntos; no afirmar un punto de cruce."),
    }, indent=2))
    print(f"\n-> {METRICS_DIR/'learning_curve.csv'}")


if __name__ == "__main__":
    main()
