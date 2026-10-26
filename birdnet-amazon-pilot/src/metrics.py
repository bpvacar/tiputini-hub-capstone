"""Metricas y protocolos de evaluacion.

Este archivo define COMO se convierte la salida cruda de BirdNET en numeros.
Es la parte metodologicamente delicada del pilot, asi que las reglas estan
escritas explicitamente y se reportan junto con los resultados.

BirdNET produce, por cada ventana de 3 s, una lista de especies con confianza.
Hay que colapsar eso a una unidad de evaluacion. Implementamos DOS protocolos
distintos y NO los tratamos como equivalentes.

---------------------------------------------------------------------------
PROTOCOLO 1 — `presence`  (el "Modo A" del enunciado)
---------------------------------------------------------------------------
Unidad = el par (grabacion, especie del pilot). Deteccion binaria:

    BirdNET detecta la especie S en la grabacion r
        <=>  existe alguna ventana de r con especie S y confianza >= tau

    y_true[r,S] = 1 si la especie verdadera de r es S
    y_pred[r,S] = 1 si BirdNET detecto S en r

De ahi salen TP/FP/FN por especie y precision/recall/F1.

Supuestos que hay que decir en voz alta:
  * Cada grabacion esta etiquetada con UNA especie focal. Si una grabacion de
    la especie A contiene ademas a la especie B de fondo (comun en un coro
    amazonico), detectar B cuenta como falso positivo aunque BirdNET tenga
    razon. Esto SUBESTIMA la precision.
  * Solo se evaluan las especies del pilot. BirdNET conoce 6522; sus
    detecciones de especies fuera del pilot no cuentan como error porque no
    hay ground truth para ellas.

---------------------------------------------------------------------------
PROTOCOLO 2 — `top1`  (clasificacion de etiqueta unica)
---------------------------------------------------------------------------
Unidad = la grabacion. Una sola prediccion, para poder hacer matriz de
confusion y para comparar contra el clasificador local. Dos variantes:

  `open`        argmax de confianza sobre las 6522 especies de BirdNET.
                Es el uso HONESTO de BirdNET off-the-shelf: no sabe que el
                problema tiene solo 6 clases.

  `restricted`  argmax restringido al vocabulario del pilot.
                Es la unica comparacion JUSTA contra un clasificador local
                entrenado sobre esas mismas 6 clases, porque iguala el espacio
                de etiquetas.

En ambas, si ninguna deteccion alcanza tau la prediccion es `no_detection`
(abstencion), que cuenta como error de recall pero NO contamina la precision
de ninguna especie.

Reportar solo `restricted` inflaria BirdNET; reportar solo `open` lo castigaria
en una comparacion que el clasificador local no enfrenta. Reportamos las dos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

NO_DETECTION = "no_detection"


# ---------------------------------------------------------------------------
# Colapso de detecciones
# ---------------------------------------------------------------------------
def max_conf_per_recording_species(det_df: pd.DataFrame) -> pd.DataFrame:
    """Confianza maxima de cada especie en cada grabacion (sobre las ventanas)."""
    if det_df.empty:
        return pd.DataFrame(columns=["recording_id", "predicted_species", "confidence"])
    return (det_df.groupby(["recording_id", "predicted_species"], as_index=False)
            ["confidence"].max())


# ---------------------------------------------------------------------------
# PROTOCOLO 1 — presence
# ---------------------------------------------------------------------------
def presence_metrics(det_df: pd.DataFrame, rec_df: pd.DataFrame,
                     species: list[str], threshold: float) -> tuple[pd.DataFrame, dict]:
    """Metricas de deteccion binaria por especie. Devuelve (por_especie, resumen)."""
    best = max_conf_per_recording_species(det_df)
    hits = set(map(tuple, best.loc[best["confidence"] >= threshold,
                                   ["recording_id", "predicted_species"]].values))
    truth = dict(zip(rec_df["recording_id"], rec_df["true_species"]))

    rows = []
    for sp in species:
        tp = fp = fn = tn = 0
        for rid, true_sp in truth.items():
            detected = (rid, sp) in hits
            if true_sp == sp:
                tp += detected
                fn += not detected
            else:
                fp += detected
                tn += not detected
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"species": sp, "n": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                     "tn": tn, "precision": prec, "recall": rec, "f1": f1})
    per_sp = pd.DataFrame(rows)

    TP, FP, FN = per_sp[["tp", "fp", "fn"]].sum()
    micro_p = TP / (TP + FP) if (TP + FP) else 0.0
    micro_r = TP / (TP + FN) if (TP + FN) else 0.0
    summary = {
        "threshold": threshold,
        "macro_precision": per_sp["precision"].mean(),
        "macro_recall": per_sp["recall"].mean(),
        "macro_f1": per_sp["f1"].mean(),
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": (2 * micro_p * micro_r / (micro_p + micro_r)
                     if (micro_p + micro_r) else 0.0),
        "n_accepted_detections": int((det_df["confidence"] >= threshold).sum())
        if not det_df.empty else 0,
        "n_recordings": len(truth),
    }
    return per_sp, summary


# ---------------------------------------------------------------------------
# PROTOCOLO 2 — top1
# ---------------------------------------------------------------------------
def top1_predictions(det_df: pd.DataFrame, rec_df: pd.DataFrame,
                     species: list[str], threshold: float,
                     mode: str = "open") -> pd.DataFrame:
    """Una prediccion por grabacion. mode: 'open' | 'restricted'."""
    if mode not in ("open", "restricted"):
        raise ValueError("mode debe ser 'open' o 'restricted'")
    d = det_df[det_df["confidence"] >= threshold]
    if mode == "restricted":
        d = d[d["predicted_species"].isin(species)]

    rows = []
    if not d.empty:
        idx = d.groupby("recording_id")["confidence"].idxmax()
        best = d.loc[idx].set_index("recording_id")
    else:
        best = pd.DataFrame()
    for r in rec_df.itertuples(index=False):
        if len(best) and r.recording_id in best.index:
            b = best.loc[r.recording_id]
            pred, conf = b["predicted_species"], float(b["confidence"])
        else:
            pred, conf = NO_DETECTION, 0.0
        rows.append({"recording_id": r.recording_id, "true_species": r.true_species,
                     "predicted_species": pred, "confidence": conf,
                     "correct": pred == r.true_species})
    return pd.DataFrame(rows)


def classification_metrics(y_true, y_pred, labels: list[str]) -> tuple[pd.DataFrame, dict]:
    """Precision/recall/F1 por clase y macro, sobre `labels`.

    `labels` son las especies del pilot. Las predicciones fuera de esa lista
    (incluido `no_detection`) no crean una clase nueva: cuentan como fallo de
    recall de la clase verdadera y no aportan a la precision de nadie.
    """
    y_true = list(y_true)
    y_pred = list(y_pred)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = pd.DataFrame({"species": labels, "n": s, "precision": p,
                              "recall": r, "f1": f})
    summary = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f)),
        "n": len(y_true),
        "n_abstentions": int(sum(1 for x in y_pred if x == NO_DETECTION)),
        "n_out_of_vocab": int(sum(1 for x in y_pred
                                  if x != NO_DETECTION and x not in labels)),
    }
    return per_class, summary


def confusion(y_true, y_pred, labels: list[str],
              include_other: bool = True) -> pd.DataFrame:
    """Matriz de confusion. Colapsa todo lo no-pilot en `no_detection`/`other`.

    Sin esto la matriz tendria 6522 columnas y seria ilegible.
    """
    lab = list(labels)
    yp = []
    for x in y_pred:
        if x in lab:
            yp.append(x)
        elif x == NO_DETECTION:
            yp.append(NO_DETECTION)
        else:
            yp.append("other_species")
    cols = lab + ([NO_DETECTION, "other_species"] if include_other else [])
    cols = [c for c in cols if c in set(yp) | set(lab)]
    cm = confusion_matrix(list(y_true), yp, labels=cols)
    return pd.DataFrame(cm, index=cols, columns=cols).loc[lab]


# ---------------------------------------------------------------------------
# Incertidumbre
# ---------------------------------------------------------------------------
def bootstrap_macro_f1(y_true, y_pred, labels: list[str], n_boot: int = 2000,
                       seed: int = 42, alpha: float = 0.05) -> dict:
    """IC bootstrap percentil para macro F1, remuestreando GRABACIONES.

    La grabacion es la unidad independiente del pilot, asi que se remuestrea
    a ese nivel. Con n pequeno el intervalo sale ancho: eso es informacion,
    no un defecto. Con menos de 20 grabaciones ni lo intentamos.
    """
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    n = len(y_true)
    if n < 20:
        return {"macro_f1": float(np.mean(precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0)[2])),
            "ci_low": None, "ci_high": None, "n_boot": 0,
            "note": f"n={n} < 20: IC bootstrap omitido por no ser informativo"}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(set(y_true[idx])) < 2:      # remuestreo degenerado
            continue
        vals.append(np.mean(precision_recall_fscore_support(
            y_true[idx], y_pred[idx], labels=labels, zero_division=0)[2]))
    vals = np.array(vals)
    point = float(np.mean(precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)[2]))
    return {"macro_f1": point,
            "ci_low": float(np.percentile(vals, 100 * alpha / 2)),
            "ci_high": float(np.percentile(vals, 100 * (1 - alpha / 2))),
            "n_boot": len(vals),
            "note": "bootstrap percentil sobre grabaciones"}


def threshold_sweep(det_df: pd.DataFrame, rec_df: pd.DataFrame,
                    species: list[str], thresholds) -> pd.DataFrame:
    """Experimento 2. Barrido DESCRIPTIVO, no seleccion de umbral optimo."""
    rows = []
    for t in thresholds:
        _, pres = presence_metrics(det_df, rec_df, species, t)
        pres["protocol"] = "presence"
        rows.append(pres)
        for mode in ("open", "restricted"):
            pred = top1_predictions(det_df, rec_df, species, t, mode)
            _, cm = classification_metrics(pred["true_species"],
                                           pred["predicted_species"], species)
            cm.update({"threshold": t, "protocol": f"top1_{mode}",
                       "n_accepted_detections": int((det_df["confidence"] >= t).sum())})
            rows.append(cm)
    return pd.DataFrame(rows)
