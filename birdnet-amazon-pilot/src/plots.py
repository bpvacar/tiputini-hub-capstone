"""Figuras listas para presentacion.

Todas las funciones devuelven la ruta del PNG guardado. Estilo unico para que
las 5 figuras del deck se vean como una familia.

Idioma: las etiquetas van en espanol con los terminos tecnicos en ingles
(precision, recall, threshold, embeddings). Cambia LANG a "en" si necesitas
las figuras en ingles para el documento escrito.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import FIG_DIR  # noqa: E402

LANG = "es"

T = {
    "es": {
        "f1": "F1", "precision": "Precision", "recall": "Recall",
        "species": "Especie", "threshold": "Umbral de confianza BirdNET",
        "condition": "Condicion acustica", "confidence": "Confianza BirdNET",
        "n_rec": "grabaciones", "correct": "Correctas", "incorrect": "Incorrectas",
        "predicted": "Prediccion BirdNET", "true": "Especie verdadera",
        "count": "Numero de grabaciones", "density": "Densidad",
        "macro_f1": "Macro F1", "train_size": "Grabaciones etiquetadas por especie",
        "model": "Modelo", "accepted": "Detecciones aceptadas",
    },
    "en": {
        "f1": "F1", "precision": "Precision", "recall": "Recall",
        "species": "Species", "threshold": "BirdNET confidence threshold",
        "condition": "Acoustic condition", "confidence": "BirdNET confidence",
        "n_rec": "recordings", "correct": "Correct", "incorrect": "Incorrect",
        "predicted": "BirdNET prediction", "true": "True species",
        "count": "Number of recordings", "density": "Density",
        "macro_f1": "Macro F1", "train_size": "Labelled recordings per species",
        "model": "Model", "accepted": "Accepted detections",
    },
}


def t(key: str) -> str:
    return T[LANG][key]


PALETTE = {
    "birdnet": "#2E6F9E",
    "birdnet_alt": "#7FB2D5",
    "local": "#C1533C",
    "local_alt": "#E3927D",
    "neutral": "#6B6B6B",
    "grid": "#D8D8D8",
    "accent": "#E0A458",
}


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 220, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.7,
        "grid.alpha": 0.8, "legend.frameon": False, "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig, name: str) -> Path:
    path = Path(FIG_DIR) / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _short(sp: str) -> str:
    """`Ramphastos tucanus` -> `R. tucanus`, para que quepa en el eje."""
    parts = sp.split()
    return f"{parts[0][0]}. {' '.join(parts[1:])}" if len(parts) > 1 else sp


# --------------------------------------------------------------------------
# Figura 1 — F1 de BirdNET por especie
# --------------------------------------------------------------------------
def fig_species_f1(per_species: pd.DataFrame, threshold: float,
                   name: str = "fig1_birdnet_f1_by_species.png",
                   subtitle: str = "") -> Path:
    _style()
    d = per_species.sort_values("f1", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(d) + 2.6))
    y = np.arange(len(d))
    ax.barh(y, d["f1"], color=PALETTE["birdnet"], height=0.62, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{_short(s)}\n(n={int(n)})"
                        for s, n in zip(d["species"], d["n"])], fontsize=10)
    for i, (f1, p, r) in enumerate(zip(d["f1"], d["precision"], d["recall"])):
        ax.text(min(f1 + 0.02, 0.99), i, f"{f1:.2f}", va="center", fontsize=10,
                fontweight="bold", color=PALETTE["birdnet"])
        ax.text(0.012, i, f"P={p:.2f}  R={r:.2f}", va="center", fontsize=8.5,
                color="white" if f1 > 0.30 else PALETTE["neutral"])
    ax.set_xlim(0, 1.06)
    ax.set_xlabel(t("f1"))
    ax.set_title(f"BirdNET off-the-shelf: {t('f1')} por especie"
                 f"\n(threshold = {threshold:g}{', ' + subtitle if subtitle else ''})")
    ax.set_axisbelow(True)
    ax.xaxis.grid(True); ax.yaxis.grid(False)
    return _save(fig, name)


# --------------------------------------------------------------------------
# Figura 2 — barrido de umbral
# --------------------------------------------------------------------------
def fig_threshold_sweep(sweep: pd.DataFrame, protocol: str = "presence",
                        name: str = "fig2_threshold_sweep.png") -> Path:
    _style()
    d = sweep[sweep["protocol"] == protocol].sort_values("threshold")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.15]})
    for col, color, marker, lab in [
        ("macro_precision", PALETTE["birdnet"], "o", t("precision")),
        ("macro_recall", PALETTE["local"], "s", t("recall")),
        ("macro_f1", "#3F7D3F", "^", t("f1")),
    ]:
        ax.plot(d["threshold"], d[col], marker=marker, color=color, lw=2.2,
                ms=7, label=f"{lab} (macro)", zorder=3)
    ax.set_ylabel("Macro " + t("f1") + " / " + t("precision") + " / " + t("recall"))
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="best", ncols=3)
    ax.set_title("Sensibilidad de BirdNET al umbral de confianza\n"
                 f"(protocolo: {protocol} — analisis descriptivo, "
                 "no seleccion de umbral optimo)")
    ax2.plot(d["threshold"], d["n_accepted_detections"], marker="o",
             color=PALETTE["neutral"], lw=2, ms=6)
    ax2.set_yscale("log")
    ax2.set_ylabel(t("accepted") + "\n(log)", fontsize=9.5)
    ax2.set_xlabel(t("threshold"))
    return _save(fig, name)


# --------------------------------------------------------------------------
# Figura 3 — F1 por condicion acustica
# --------------------------------------------------------------------------
def fig_condition_f1(cond: pd.DataFrame, threshold: float,
                     name: str = "fig3_f1_by_condition.png",
                     min_n_warn: int = 10) -> Path:
    _style()
    d = cond.sort_values("f1", ascending=False)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.6 * len(d) + 3), 5.4))
    x = np.arange(len(d))
    colors = [PALETTE["birdnet"] if n >= min_n_warn else PALETTE["accent"]
              for n in d["n"]]
    ax.bar(x, d["f1"], color=colors, width=0.6, zorder=3)
    for i, (f1, n) in enumerate(zip(d["f1"], d["n"])):
        ax.text(i, f1 + 0.025, f"{f1:.2f}", ha="center", fontweight="bold", fontsize=10)
        ax.text(i, 0.02, f"n={int(n)}", ha="center", fontsize=9,
                color="white" if f1 > 0.15 else PALETTE["neutral"])
    ax.set_xticks(x); ax.set_xticklabels(d["condition"], fontsize=10)
    ax.set_ylim(0, 1.10); ax.set_ylabel(t("f1")); ax.set_xlabel(t("condition"))
    ax.set_title(f"BirdNET {t('f1')} por condicion acustica (threshold = {threshold:g})")
    ax.xaxis.grid(False); ax.set_axisbelow(True)
    if (d["n"] < min_n_warn).any():
        ax.text(0.5, -0.20, f"Naranja = menos de {min_n_warn} grabaciones: "
                            "no interpretar la diferencia",
                transform=ax.transAxes, ha="center", fontsize=9.5,
                color=PALETTE["accent"], style="italic")
    return _save(fig, name)


# --------------------------------------------------------------------------
# Figura 4 — comparacion de modelos
# --------------------------------------------------------------------------
def fig_model_comparison(comp: pd.DataFrame,
                         name: str = "fig4_model_comparison.png") -> Path:
    _style()
    d = comp.sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 0.72 * len(d) + 3.0))
    y = np.arange(len(d))
    colors = [PALETTE["birdnet"] if "BirdNET" in m and "embed" not in m.lower()
              else PALETTE["local"] for m in d["model"]]
    has_ci = {"ci_low", "ci_high"}.issubset(d.columns)
    if has_ci:
        lo = d["macro_f1"] - d["ci_low"].fillna(d["macro_f1"])
        hi = d["ci_high"].fillna(d["macro_f1"]) - d["macro_f1"]
        ax.barh(y, d["macro_f1"], color=colors, height=0.6, zorder=3,
                xerr=[lo, hi], error_kw=dict(ecolor="#444", capsize=4, lw=1.3))
    else:
        ax.barh(y, d["macro_f1"], color=colors, height=0.6, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d["model"], fontsize=10)
    # la etiqueta va DESPUES del extremo de la barra de error, si la hay,
    # para que no se solape con el capuchon
    ends = (d["ci_high"].fillna(d["macro_f1"]) if has_ci else d["macro_f1"])
    for i, (v, e) in enumerate(zip(d["macro_f1"], ends)):
        ax.text(max(v, e) + 0.025, i, f"{v:.2f}", va="center",
                fontweight="bold", fontsize=10)
    ax.set_xlim(0, 1.20); ax.set_xlabel(t("macro_f1"))
    ax.set_title("BirdNET off-the-shelf vs clasificador local sobre embeddings"
                 "\nBarras de error = IC bootstrap 95%" if has_ci else
                 "BirdNET off-the-shelf vs clasificador local sobre embeddings")
    ax.yaxis.grid(False); ax.set_axisbelow(True)
    return _save(fig, name)


# --------------------------------------------------------------------------
# Figura 5 — curva de aprendizaje
# --------------------------------------------------------------------------
def fig_learning_curve(curve: pd.DataFrame, birdnet_ref: float | None = None,
                       birdnet_label: str = "BirdNET off-the-shelf",
                       name: str = "fig5_learning_curve.png") -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for model, g in curve.groupby("model"):
        g = g.sort_values("n_per_species")
        color = PALETTE["local"] if "Logistic" in model else PALETTE["accent"]
        ax.plot(g["n_per_species"], g["mean_macro_f1"], marker="o", lw=2.3,
                ms=7, color=color, label=model, zorder=3)
        ax.fill_between(g["n_per_species"],
                        g["mean_macro_f1"] - g["std_macro_f1"],
                        g["mean_macro_f1"] + g["std_macro_f1"],
                        color=color, alpha=0.16, zorder=2)
    if birdnet_ref is not None:
        ax.axhline(birdnet_ref, ls="--", lw=2, color=PALETTE["birdnet"],
                   label=f"{birdnet_label} ({birdnet_ref:.2f})", zorder=4)
    ax.set_xlabel(t("train_size")); ax.set_ylabel(t("macro_f1"))
    ax.set_ylim(0, 1.05)
    ax.set_xticks(sorted(curve["n_per_species"].unique()))
    ax.legend(loc="lower right")
    ax.set_title("Cuanta supervision local hace falta?\n"
                 "Banda = ±1 SD sobre re-muestreos con distintas semillas")
    return _save(fig, name)


# --------------------------------------------------------------------------
# Extras: matriz de confusion y distribucion de confianza
# --------------------------------------------------------------------------
def fig_confusion(cm: pd.DataFrame, title: str, name: str) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(1.05 * len(cm.columns) + 4.2,
                                    0.75 * len(cm.index) + 3.4))
    arr = cm.values.astype(float)
    norm = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)))
    ax.set_xticklabels([_short(c) if " " in c else c for c in cm.columns],
                       rotation=40, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(cm.index)))
    ax.set_yticklabels([f"{_short(i)}" for i in cm.index], fontsize=9.5)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] > 0:
                ax.text(j, i, int(arr[i, j]), ha="center", va="center",
                        fontsize=10, fontweight="bold",
                        color="white" if norm[i, j] > 0.55 else "#222")
    ax.set_xlabel(t("predicted")); ax.set_ylabel(t("true"))
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Proporcion de la fila")
    return _save(fig, name)


def fig_confidence_distribution(pred: pd.DataFrame,
                                name: str = "fig_confidence_distribution.png",
                                threshold: float | None = None) -> Path:
    """Confianza de BirdNET en predicciones correctas vs incorrectas."""
    _style()
    ok = pred.loc[pred["correct"], "confidence"]
    bad = pred.loc[~pred["correct"] & (pred["confidence"] > 0), "confidence"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    bins = np.linspace(0, 1, 21)
    ax.hist(ok, bins=bins, alpha=0.78, color=PALETTE["birdnet"],
            label=f"{t('correct')} (n={len(ok)})", zorder=3)
    ax.hist(bad, bins=bins, alpha=0.78, color=PALETTE["local"],
            label=f"{t('incorrect')} (n={len(bad)})", zorder=3)
    if threshold is not None:
        ax.axvline(threshold, ls="--", color="#333", lw=1.8,
                   label=f"threshold = {threshold:g}")
    ax.set_xlabel(t("confidence")); ax.set_ylabel(t("count"))
    ax.set_title("Esta calibrada la confianza de BirdNET?\n"
                 "Distribucion en predicciones correctas vs incorrectas")
    ax.legend()
    n_abst = int((pred["confidence"] == 0).sum())
    if n_abst:
        ax.text(0.99, 0.55, f"{n_abst} grabaciones sin ninguna\ndeteccion "
                            "(no aparecen aqui)", transform=ax.transAxes,
                ha="right", fontsize=9, color=PALETTE["neutral"], style="italic")
    return _save(fig, name)


def fig_dataset_overview(summary: pd.DataFrame, cov: pd.DataFrame | None = None,
                         name: str = "fig0_dataset_overview.png") -> Path:
    _style()
    d = summary.sort_values("n_recordings", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(d) + 2.6))
    y = np.arange(len(d))
    ax.barh(y, d["n_recordings"], color=PALETTE["neutral"], height=0.6, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([_short(s) for s in d["species"]])
    for i, v in enumerate(d["n_recordings"]):
        ax.text(v + 0.3, i, str(int(v)), va="center", fontsize=10)
    ax.set_xlabel(t("count")); ax.set_title("Dataset del pilot")
    ax.yaxis.grid(False)
    return _save(fig, name)
