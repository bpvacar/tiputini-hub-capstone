#!/usr/bin/env python3
"""Fig. 3 of the report: the two learning curves (one recorder held out, 10-day blocks
held out) in one column, local model against factory BirdNET.

Reads results/curve-recorder and results/curve-date (it does not recompute them) and
writes results/figures/learning_curve_<lang>.pdf, or --out.

    make figure                  # both languages
    python src/figure_curve.py --lang en --out path/to/fig.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 7})          # one IEEE column (3.5 in)

BENCH = Path(__file__).resolve().parents[1] / "results"

TEXTOS = {
    "es": dict(paneles=["Una grabadora fuera", "Bloques de 10 días fuera"], local="Local (regresión logística)",
               birdnet="BirdNET de fábrica", x="Positivos por especie ($k$)", especies="especies",
               y="Precisión promedio (macro)"),
    "en": dict(paneles=["One recorder held out", "10-day blocks held out"], local="Local (logistic regression)",
               birdnet="Factory BirdNET", x="Positives per species ($k$)", especies="species",
               y="Macro average precision"),
}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=sorted(TEXTOS), default="es")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    lang = args.lang
    T = TEXTOS[lang]
    PANELES = list(zip(["curve-recorder", "curve-date"], T["paneles"]))
    salida = args.out or BENCH / "figures" / f"learning_curve_{lang}.pdf"
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
    for ax, (carpeta, titulo) in zip(axes, PANELES):
        curva = pd.read_csv(BENCH / carpeta / "curve.csv")
        resumen = json.loads((BENCH / carpeta / "summary.json").read_text())
        birdnet = resumen["birdnet_macro_ap"]
        ax.plot(curva.k, curva.macro_ap, "o-", color="#1f6f8b",
                label=T["local"])
        ax.fill_between(curva.k, curva.macro_ap - curva.sd_ap, curva.macro_ap + curva.sd_ap,
                        color="#1f6f8b", alpha=0.2, linewidth=0)
        ax.axhline(birdnet, ls="--", color="#b03a2e", label=T["birdnet"])
        ax.set_xscale("log", base=2)
        ax.set_xticks(curva.k, [str(k) for k in curva.k])
        ax.set_xlabel(T["x"])
        ax.set_title(f"{titulo}\n({resumen['n_focal']} {T['especies']})", fontsize=7)
        ax.set_ylim(0.6, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(T["y"])
    axes[1].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida)
    print(f"written {salida}")


if __name__ == "__main__":
    main()
