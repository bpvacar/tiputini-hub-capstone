#!/usr/bin/env python3
"""Experimentos 1-4 — evaluacion de BirdNET off-the-shelf.

Exp 1  metricas globales y por especie (protocolo `presence`, el Modo A)
Exp 2  barrido de umbral de confianza (descriptivo)
Exp 3  por especie: tabla, barras de F1, matriz de confusion, calibracion
Exp 4  stress test por condicion acustica (si hay columna `condition`)

UMBRAL PRIMARIO
---------------
Se fija a priori en 0.25, que es el `MIN_CONFIDENCE` por defecto del software
BirdNET-Analyzer. No se elige mirando estos resultados. El Experimento 2
recorre otros umbrales de forma explicitamente DESCRIPTIVA: si algun dia se
quiere fijar un punto de operacion, hay que hacerlo sobre un set de validacion
aparte, no sobre este test.

Uso
---
    python src/evaluate_birdnet.py
    python src/evaluate_birdnet.py --threshold 0.5
    python src/evaluate_birdnet.py --thresholds 0.05 0.1 0.25 0.5 0.75 0.9
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plots  # noqa: E402
from config import DEFAULT_THRESHOLDS, METRICS_DIR, PRED_DIR  # noqa: E402
from dataset import dataset_summary, has_conditions, load_metadata  # noqa: E402
from metrics import (bootstrap_macro_f1, classification_metrics,  # noqa: E402
                     confusion, presence_metrics, threshold_sweep,
                     top1_predictions)

PRIMARY_THRESHOLD = 0.25   # default del software BirdNET-Analyzer, fijado a priori


def load_run() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    det = pd.read_csv(PRED_DIR / "birdnet_detections.csv")
    rec = pd.read_csv(PRED_DIR / "birdnet_recordings.csv")
    rec = rec[rec["error"].isna() | (rec["error"] == "")].copy()
    species = sorted(rec["true_species"].unique())
    return det, rec, species


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, default=PRIMARY_THRESHOLD)
    ap.add_argument("--thresholds", type=float, nargs="+", default=None)
    ap.add_argument("--condition-col", default="condition",
                    help="usa 'condition_auto' para las etiquetas heuristicas")
    args = ap.parse_args()

    tau = args.threshold
    sweep_ts = sorted(set((args.thresholds or DEFAULT_THRESHOLDS) + [tau]))

    det, rec, species = load_run()
    meta = load_metadata(strict=False)
    print(f"{len(rec)} grabaciones evaluables | {len(species)} especies | "
          f"{len(det)} detecciones almacenadas")

    plots.fig_dataset_overview(dataset_summary(meta))

    # ---------------- Exp 1: presence ------------------------------------
    per_sp, summary = presence_metrics(det, rec, species, tau)
    per_sp.to_csv(METRICS_DIR / "birdnet_per_species.csv", index=False)
    print(f"\n=== Exp 1 — protocolo `presence` (Modo A), threshold={tau:g} ===")
    print(per_sp[["species", "n", "tp", "fp", "fn",
                  "precision", "recall", "f1"]].round(3).to_string(index=False))
    print(f"  macro F1 = {summary['macro_f1']:.3f} | "
          f"micro F1 = {summary['micro_f1']:.3f}")

    # ---------------- Exp 3: top-1, ambas variantes ----------------------
    results = {"presence": summary}
    for mode in ("open", "restricted"):
        pred = top1_predictions(det, rec, species, tau, mode)
        pred.to_csv(PRED_DIR / f"birdnet_top1_{mode}.csv", index=False)
        pc, cs = classification_metrics(pred["true_species"],
                                        pred["predicted_species"], species)
        boot = bootstrap_macro_f1(pred["true_species"],
                                  pred["predicted_species"], species)
        cs.update({k: boot[k] for k in ("ci_low", "ci_high")})
        cs["threshold"] = tau
        results[f"top1_{mode}"] = cs
        pc.to_csv(METRICS_DIR / f"birdnet_per_species_top1_{mode}.csv", index=False)
        cm = confusion(pred["true_species"], pred["predicted_species"], species)
        cm.to_csv(METRICS_DIR / f"birdnet_confusion_{mode}.csv")
        ci = (f" [IC95 {cs['ci_low']:.2f}-{cs['ci_high']:.2f}]"
              if cs["ci_low"] is not None else "")
        print(f"\n=== Exp 3 — top-1 `{mode}`, threshold={tau:g} ===")
        print(f"  accuracy={cs['accuracy']:.3f}  macro F1={cs['macro_f1']:.3f}{ci}"
              f"  abstenciones={cs['n_abstentions']}"
              f"  fuera-de-vocabulario={cs['n_out_of_vocab']}")
        title = ("BirdNET open-set (6522 clases posibles)" if mode == "open"
                 else f"BirdNET restringido a las {len(species)} especies del pilot")
        plots.fig_confusion(cm, f"{title}\nthreshold = {tau:g}",
                            f"fig_confusion_birdnet_{mode}.png")
        if mode == "open":
            plots.fig_confidence_distribution(pred, threshold=tau)

    plots.fig_species_f1(per_sp, tau, subtitle="protocolo presence")

    # ---------------- Exp 2: barrido de umbral ---------------------------
    sweep = threshold_sweep(det, rec, species, sweep_ts)
    sweep.to_csv(METRICS_DIR / "birdnet_threshold_metrics.csv", index=False)
    print(f"\n=== Exp 2 — barrido de umbral (descriptivo) ===")
    show = sweep[sweep["protocol"] == "presence"][
        ["threshold", "macro_precision", "macro_recall", "macro_f1",
         "n_accepted_detections"]]
    print(show.round(3).to_string(index=False))
    plots.fig_threshold_sweep(sweep, "presence")
    plots.fig_threshold_sweep(sweep, "top1_open",
                              name="fig2b_threshold_sweep_top1_open.png")

    # ---------------- Exp 4: condiciones acusticas -----------------------
    col = args.condition_col
    cond_out = None
    if col in meta.columns and (meta[col].astype(str).str.strip() != "").any():
        cmap = dict(zip(meta["recording_id"].astype(str), meta[col].astype(str)))
        rec2 = rec.copy()
        rec2["condition"] = rec2["recording_id"].astype(str).map(cmap).fillna("")
        rec2 = rec2[rec2["condition"].str.strip() != ""]
        rows = []
        for cond, g in rec2.groupby("condition"):
            sub_det = det[det["recording_id"].isin(g["recording_id"])]
            sp_here = sorted(g["true_species"].unique())
            ps, sm = presence_metrics(sub_det, g, sp_here, tau)
            pr = top1_predictions(sub_det, g, species, tau, "open")
            rows.append({
                "condition": cond, "n": len(g), "n_species": len(sp_here),
                "precision": sm["macro_precision"], "recall": sm["macro_recall"],
                "f1": sm["macro_f1"],
                "top1_open_accuracy": float(pr["correct"].mean()),
            })
        cond_out = pd.DataFrame(rows).sort_values("f1", ascending=False)
        cond_out.to_csv(METRICS_DIR / "birdnet_by_condition.csv", index=False)
        print(f"\n=== Exp 4 — condicion acustica (columna `{col}`) ===")
        print(cond_out.round(3).to_string(index=False))
        small = cond_out[cond_out["n"] < 10]
        if len(small):
            print(f"  AVISO: {len(small)} condicion(es) con n<10 "
                  f"({', '.join(small['condition'])}). No interpretar.")
        plots.fig_condition_f1(cond_out, tau)
    else:
        print(f"\n=== Exp 4 — OMITIDO: no hay etiquetas en la columna `{col}` ===")
        print("  Llena `condition` a mano en data/metadata.csv, o corre")
        print("  `python scripts/annotate_conditions.py` para etiquetas heuristicas.")

    out = {"primary_threshold": tau, "sweep_thresholds": sweep_ts,
           "n_recordings": len(rec), "n_species": len(species),
           "species": species, "results": results,
           "condition_column_used": col if cond_out is not None else None,
           "protocol_notes": {
               "presence": "por (grabacion, especie); detecta S si alguna ventana de 3s tiene S >= tau",
               "top1_open": "argmax sobre las 6522 clases de BirdNET (uso honesto off-the-shelf)",
               "top1_restricted": "argmax restringido al vocabulario del pilot (comparable al clasificador local)",
           }}
    (METRICS_DIR / "birdnet_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nMetricas -> {METRICS_DIR}\nFiguras  -> {plots.FIG_DIR}")


if __name__ == "__main__":
    main()
