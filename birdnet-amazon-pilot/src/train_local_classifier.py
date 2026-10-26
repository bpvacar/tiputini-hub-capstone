#!/usr/bin/env python3
"""Experimento 5b — clasificador local sobre embeddings de BirdNET.

    audio -> embedding BirdNET (1024-d, congelado) -> clasificador lineal -> especie

Se entrena solo la cabeza. No se reentrena BirdNET ni se construye una CNN.

DECISIONES QUE AFECTAN LA VALIDEZ DE LA COMPARACION
---------------------------------------------------
1. **Split agrupado.** Se parte a nivel de GRABACION, agrupando por
   `observer` (persona/equipo/sesion) cuando la metadata lo permite. Ninguna
   ventana de 3 s de una grabacion cae en train y test a la vez. Un split
   aleatorio por ventana daria F1 mucho mas alto y seria mentira.

2. **Submuestreo de ventanas.** Unas pocas grabaciones largas aportan cientos
   de ventanas (en este corpus, Lipaugus vociferans aporta el 74% de todas).
   Sin tope, el modelo aprende "esa grabacion" y la clase mayoritaria. Se
   toman como mucho `--max-windows-per-recording` ventanas por grabacion,
   repartidas uniformemente a lo largo del archivo.

3. **La unidad de evaluacion es la GRABACION, no la ventana.** El clasificador
   predice por ventana; se promedian las probabilidades de todas las ventanas
   de la grabacion y se toma el argmax. Asi la metrica es directamente
   comparable con la de BirdNET, que tambien se evalua por grabacion.

4. **Sin tuning.** Hiperparametros por defecto de scikit-learn. Buscar C sobre
   el test seria seleccionar sobre el conjunto de evaluacion.

5. **Espacios de etiquetas distintos.** El clasificador local es CERRADO: solo
   puede responder una de las N especies del pilot. BirdNET off-the-shelf es
   ABIERTO: elige entre 6522. Por eso se reportan las dos versiones de BirdNET
   (`open` y `restricted`) y la comparacion justa es contra `restricted`.

Uso
---
    python src/train_local_classifier.py
    python src/train_local_classifier.py --test-size 0.3 --group-key observer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plots  # noqa: E402
from config import METADATA_CSV, METRICS_DIR, PRED_DIR, RANDOM_STATE  # noqa: E402
from dataset import grouped_split, load_metadata, split_description  # noqa: E402
from metrics import (bootstrap_macro_f1, classification_metrics,  # noqa: E402
                     confusion, top1_predictions)

EMB_NPZ = PRED_DIR / "embeddings.npz"
EMB_INDEX = PRED_DIR / "embeddings_index.csv"


def subsample_windows(idx: pd.DataFrame, max_per_rec: int,
                      seed: int = RANDOM_STATE) -> np.ndarray:
    """Indices de fila a conservar: <= max_per_rec por grabacion, repartidas.

    Se toman uniformemente a lo largo del archivo (no las primeras N) para no
    sesgar hacia el comienzo de la grabacion.
    """
    keep = []
    for _, g in idx.groupby("recording_id", sort=False):
        pos = g.index.to_numpy()
        if len(pos) <= max_per_rec:
            keep.append(pos)
        else:
            sel = np.linspace(0, len(pos) - 1, max_per_rec).round().astype(int)
            keep.append(pos[np.unique(sel)])
    return np.sort(np.concatenate(keep))


def aggregate_to_recording(scores: np.ndarray, rec_ids: np.ndarray,
                           classes: np.ndarray) -> pd.DataFrame:
    """Promedia los scores por ventana dentro de cada grabacion y toma argmax."""
    df = pd.DataFrame(scores, columns=classes)
    df["recording_id"] = rec_ids
    m = df.groupby("recording_id").mean()
    return pd.DataFrame({
        "recording_id": m.index,
        "predicted_species": m.values.argmax(axis=1).astype(object),
        "score": m.values.max(axis=1),
    }).assign(predicted_species=lambda d: [classes[i] for i in
                                           m.values.argmax(axis=1)])


def build_models(seed: int) -> dict:
    """Sin tuning: defaults de sklearn. class_weight balanced por el desbalance."""
    return {
        "BirdNET embeddings + Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced",
                               random_state=seed)),
        "BirdNET embeddings + Linear SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(class_weight="balanced", random_state=seed)),
    }


def score_matrix(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (scores, classes). Probabilidades si hay, si no decision_function."""
    est = model[-1]
    if hasattr(est, "predict_proba"):
        return model.predict_proba(X), est.classes_
    d = model.decision_function(X)
    if d.ndim == 1:                      # caso binario
        d = np.column_stack([-d, d])
    return d, est.classes_


def evaluate_split(X_all, idx, meta, species, gkey, args, verbose=True):
    """Corre BirdNET y los modelos locales sobre UN split. Devuelve (comp, extras)."""
    train_meta, test_meta, key_used = grouped_split(
        meta, test_size=args.test_size, group_key=gkey, random_state=args.seed)
    desc = split_description(key_used, args.test_size, len(train_meta), len(test_meta))
    tr_ids = set(train_meta["recording_id"])
    te_ids = set(test_meta["recording_id"])

    keep = subsample_windows(idx, args.max_windows_per_recording, args.seed)
    idx_s = idx.loc[keep].reset_index(drop=True)
    X_s = X_all[keep]
    tr_m = idx_s["recording_id"].isin(tr_ids).to_numpy()
    te_m = idx_s["recording_id"].isin(te_ids).to_numpy()
    Xtr, ytr = X_s[tr_m], idx_s.loc[tr_m, "species"].to_numpy()
    Xte = X_s[te_m]
    rec_te = idx_s.loc[te_m, "recording_id"].to_numpy()

    if verbose:
        print(f"\n{'='*78}\nSPLIT agrupado por `{key_used}`\n{'='*78}")
        print(desc)
        print(f"\nTrain {len(train_meta)} grabaciones / Test {len(test_meta)}  "
              f"| ventanas: {tr_m.sum()} / {te_m.sum()} "
              f"(tope {args.max_windows_per_recording}/grabacion)")
        cross = pd.DataFrame({
            "train": train_meta["species"].value_counts(),
            "test": test_meta["species"].value_counts()}).fillna(0).astype(int)
        print(cross.to_string())

    truth = dict(zip(meta["recording_id"].astype(str), meta["species"]))
    comparison, per_species_tables, extra = [], {}, {}

    det = pd.read_csv(PRED_DIR / "birdnet_detections.csv")
    rec = pd.read_csv(PRED_DIR / "birdnet_recordings.csv")
    rec_test = rec[rec["recording_id"].astype(str).isin(te_ids)]
    det_test = det[det["recording_id"].astype(str).isin(te_ids)]

    for mode, label_space in [("open", f"abierto (6522 clases)"),
                              ("restricted", f"cerrado ({len(species)} clases)")]:
        pr = top1_predictions(det_test, rec_test, species, args.threshold, mode)
        pc, cs = classification_metrics(pr["true_species"], pr["predicted_species"], species)
        boot = bootstrap_macro_f1(pr["true_species"], pr["predicted_species"], species)
        name = f"BirdNET off-the-shelf ({mode})"
        comparison.append({"model": name, "macro_f1": cs["macro_f1"],
                           "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                           "accuracy": cs["accuracy"],
                           "macro_precision": cs["macro_precision"],
                           "macro_recall": cs["macro_recall"],
                           "n_test_recordings": cs["n"], "label_space": label_space,
                           "n_train_recordings": 0, "group_key": key_used})
        per_species_tables[name] = pc
        if mode == "restricted":
            extra["birdnet_restricted_cm"] = confusion(
                pr["true_species"], pr["predicted_species"], species)

    for name, model in build_models(args.seed).items():
        model.fit(Xtr, ytr)
        scores, classes = score_matrix(model, Xte)
        agg = aggregate_to_recording(scores, rec_te, classes)
        agg["true_species"] = agg["recording_id"].astype(str).map(truth)
        pc, cs = classification_metrics(agg["true_species"], agg["predicted_species"], species)
        boot = bootstrap_macro_f1(agg["true_species"], agg["predicted_species"], species)
        comparison.append({"model": name, "macro_f1": cs["macro_f1"],
                           "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                           "accuracy": cs["accuracy"],
                           "macro_precision": cs["macro_precision"],
                           "macro_recall": cs["macro_recall"],
                           "n_test_recordings": cs["n"],
                           "label_space": f"cerrado ({len(species)} clases)",
                           "n_train_recordings": len(train_meta), "group_key": key_used})
        per_species_tables[name] = pc
        tag = "logreg" if "Logistic" in name else "svm"
        if verbose:
            ci = (f" [IC95 {boot['ci_low']:.2f}-{boot['ci_high']:.2f}]"
                  if boot["ci_low"] is not None else "")
            print(f"\n--- {name} ---")
            print(f"  accuracy={cs['accuracy']:.3f}  macro F1={cs['macro_f1']:.3f}{ci}")
            print(pc.round(3).to_string(index=False))
        if key_used == args.primary_group:
            agg.to_csv(PRED_DIR / f"local_{tag}_test_predictions.csv", index=False)
            if "Logistic" in name:
                extra["local_cm"] = confusion(agg["true_species"],
                                              agg["predicted_species"], species)

    comp = pd.DataFrame(comparison)
    return comp, extra, per_species_tables, desc, key_used, len(train_meta), len(test_meta), int(tr_m.sum()), int(te_m.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--primary-group", default="recording_id",
                    help="grupo del analisis principal. `recording_id` es el "
                         "minimo exigido (ninguna ventana compartida). ")
    ap.add_argument("--robustness-group", default="observer",
                    help="segundo split, mas estricto. '' para desactivarlo.")
    ap.add_argument("--max-windows-per-recording", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.25,
                    help="umbral de BirdNET para la comparacion")
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = ap.parse_args()

    if not EMB_NPZ.exists():
        sys.exit("Faltan embeddings. Corre primero: python src/extract_embeddings.py")

    X_all = np.load(EMB_NPZ)["X"]
    idx = pd.read_csv(EMB_INDEX)
    meta = load_metadata(Path(METADATA_CSV), strict=False)
    species = sorted(meta["species"].unique())

    (comp, extra, per_sp, desc, gkey, ntr, nte,
     wtr, wte) = evaluate_split(X_all, idx, meta, species, args.primary_group, args)
    comp = comp.sort_values("macro_f1", ascending=False)
    comp.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    print("\n=== COMPARACION PRINCIPAL (mismas grabaciones de test) ===")
    print(comp[["model", "label_space", "macro_f1", "ci_low", "ci_high",
                "accuracy", "n_test_recordings"]].round(3).to_string(index=False))
    print("\nOJO: `abierto` y `cerrado` NO son el mismo problema. La comparacion")
    print("justa contra el modelo local es BirdNET `restricted`.")

    pd.concat([t.assign(model=m) for m, t in per_sp.items()]
              ).to_csv(METRICS_DIR / "per_species_all_models.csv", index=False)
    for k, cm in extra.items():
        cm.to_csv(METRICS_DIR / f"confusion_{k}.csv")
    if "local_cm" in extra:
        plots.fig_confusion(extra["local_cm"],
                            "Clasificador local (embeddings BirdNET + Logistic Regression)"
                            f"\ntest = {nte} grabaciones held-out",
                            "fig_confusion_local.png")
    plots.fig_model_comparison(comp)

    # ---- robustez: split mas estricto -----------------------------------
    rob = None
    if args.robustness_group:
        try:
            rc = evaluate_split(X_all, idx, meta, species,
                                args.robustness_group, args)[0]
            rob = rc.sort_values("macro_f1", ascending=False)
            rob.to_csv(METRICS_DIR / "split_robustness.csv", index=False)
            print(f"\n=== ROBUSTEZ: mismo analisis agrupando por "
                  f"`{args.robustness_group}` ===")
            print(rob[["model", "macro_f1", "accuracy",
                       "n_train_recordings", "n_test_recordings"]
                      ].round(3).to_string(index=False))
            print("\nSi el modelo local cae mucho aqui, parte de su ventaja era")
            print("reconocer al recordista/equipo, no a la especie.")
        except Exception as exc:
            print(f"\nRobustez omitida ({type(exc).__name__}: {exc})")

    (METRICS_DIR / "local_classifier_config.json").write_text(json.dumps({
        "primary_group_key": gkey, "split_description": desc,
        "robustness_group_key": args.robustness_group or None,
        "test_size": args.test_size,
        "n_train_recordings": ntr, "n_test_recordings": nte,
        "max_windows_per_recording": args.max_windows_per_recording,
        "n_train_windows": wtr, "n_test_windows": wte,
        "birdnet_threshold": args.threshold, "seed": args.seed,
        "embedding_dim": int(X_all.shape[1]),
        "hyperparameters": "defaults de scikit-learn, sin tuning (evita seleccionar sobre el test)",
        "evaluation_unit": "grabacion (media de probabilidades sobre sus ventanas)",
    }, indent=2))
    print(f"\n-> {METRICS_DIR/'model_comparison.csv'}")


if __name__ == "__main__":
    main()
