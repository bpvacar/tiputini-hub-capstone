#!/usr/bin/env python3
"""Figures for the report, from results/eval/ and results/synthetic/examples/.

    results/figures/degradation.pdf   macro AP vs SNR, plus the other conditions (with the
                                      fine-tuned BirdNET of finetune_eval.py)
    results/figures/indicator.pdf     richness and activity error vs SNR
    results/figures/indicator_by_k.pdf  activity error vs annotation level k (A6), with
                                      the recording-bootstrap 95 % interval
    results/figures/spectrograms.png  one call under several conditions, with a photo of
                                      the species (assets/, CC BY, see assets/CREDITS.md)

Labels are in Spanish by default (the report is in Spanish); `--lang en` writes the
same figures with English labels and an `_en` suffix.
"""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, SR  # noqa: E402

import argparse  # noqa: E402

EV = RESULTS / "eval"
PHOTO = RESULTS.parent / "assets" / "cyanoloxia_rothschildii_inat_159912803.jpg"
PHOTO_CROP = (300, 110, 660, 740)   # left, top, right, bottom in the 1022 x 768 original: the bird only
OUT = RESULTS / "figures"
TEXT = {
    "es": dict(birdnet="BirdNET de fábrica", noise="sin\nruido",
               snr_axis="SNR del canto frente al ruido del bosque (dB)",
               ap="Precisión promedio (macro)", plus5="Con ruido a +5 dB",
               rich="Riqueza observada / real", act="Actividad vocal estimada / real",
               overlap2="2 especies", overlap3="3 especies", lowpass4k="Pasa-bajos 4 kHz",
               lowpass2k="Pasa-bajos 2 kHz", crop="Recorte 2.5 s", clean="Sin ruido",
               other_sp="Con otra especie", k_axis="Positivos anotados por especie ($k$)",
               minus15="Ruido a $-15$ dB", local="Local", local_aug="Local + augmentation",
               ft="BirdNET + última capa reentrenada, k = 8"),
    "en": dict(birdnet="Factory BirdNET", noise="no\nnoise",
               snr_axis="SNR of the call against forest noise (dB)",
               ap="Macro average precision", plus5="With noise at +5 dB",
               rich="Observed / true richness", act="Estimated / true vocal activity",
               overlap2="2 species", overlap3="3 species", lowpass4k="Low-pass 4 kHz",
               lowpass2k="Low-pass 2 kHz", crop="Crop 2.5 s", clean="No noise",
               other_sp="With another species", k_axis="Annotated positives per species ($k$)",
               minus15="Noise at $-15$ dB", local="Local", local_aug="Local + augmentation",
               ft="BirdNET + fine-tuned last layer, k = 8"),
}
T = dict(TEXT["es"])
STYLE = {"birdnet": ("BirdNET de fábrica", "#b5452c", "s--"),
         "local": ("Local, k = 8", "#1f6f8b", "o-"),
         "local+aug": ("Local + augmentation, k = 8", "#5a9e4b", "^-")}
SNR = [("clean", None), ("snr+10", 10), ("snr+5", 5), ("snr+0", 0), ("snr-5", -5),
       ("snr-10", -10), ("snr-15", -15)]
# BirdNET with its last layer fine-tuned on the local clips (finetune_eval.py): only in the
# degradation figure; the rule and the indicator were not recomputed for it
FT_STYLE = ("#6b4c9a", "D-")
OTHER_KEYS = ["overlap2", "overlap3", "lowpass4k", "lowpass2k", "crop"]


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--lang", choices=sorted(TEXT), default="es")
    lang = ap_.parse_args().lang
    T.update(TEXT[lang])
    STYLE["birdnet"] = (T["birdnet"],) + STYLE["birdnet"][1:]
    OTHER = [(k, T[k]) for k in OTHER_KEYS]
    sfx = "" if lang == "es" else f"_{lang}"
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})
    ap = pd.read_csv(EV / "ap_macro.csv")
    ft = pd.read_csv(EV / "ap_macro_ft.csv")
    ap = pd.concat([ap, ft[ft["k"] == 8].assign(k=8)])
    ap = ap[ap["k"].isin([0, 8])].set_index(["condition", "model"])
    models = list(STYLE.items()) + [("birdnet-ft", (T["ft"],) + FT_STYLE)]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
    xs = [s if s is not None else 20 for _, s in SNR]
    for m, (lab, col, fmt) in models:
        y = [ap.loc[(c, m), "mean"] for c, _ in SNR]
        a1.plot(xs, y, fmt, color=col, label=lab, ms=4 if m != "birdnet-ft" else 3.5)
        if m != "birdnet":
            sd = np.array([ap.loc[(c, m), "std"] for c, _ in SNR])
            a1.fill_between(xs, np.array(y) - sd, np.array(y) + sd, color=col, alpha=0.15, lw=0)
    a1.set_xticks(xs, [T["noise"]] + [f"{s:+d}" for _, s in SNR[1:]])
    a1.invert_xaxis()
    a1.set_xlabel(T["snr_axis"])
    a1.set_ylabel(T["ap"])
    a1.set_ylim(0, 1)
    a1.legend(fontsize=7, loc="lower left")
    w = 0.2
    for i, (m, (lab, col, _)) in enumerate(models):
        y = [ap.loc[(c, m), "mean"] for c, _ in OTHER]
        a2.bar(np.arange(len(OTHER)) + (i - 1.5) * w, y, w, color=col, label=lab)
    a2.set_xticks(np.arange(len(OTHER)), [l for _, l in OTHER], rotation=30, ha="right")
    a2.set_ylim(0, 1)
    a2.set_title(T["plus5"], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"degradation{sfx}.pdf")
    fig.savefig(OUT / f"degradation{sfx}.png", dpi=200)

    ind = pd.read_csv(EV / "indicator_summary.csv").set_index(["condition", "model"])
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for m, (lab, col, fmt) in STYLE.items():
        rt = [ind.loc[(c, m), "richness_true"] for c, _ in SNR]
        rh = [ind.loc[(c, m), "richness_hat"] for c, _ in SNR]
        b1.plot(xs, np.array(rh) / np.array(rt), fmt, color=col, label=lab, ms=4)
        b2.plot(xs, [ind.loc[(c, m), "activity_ratio_median"] for c, _ in SNR], fmt,
                color=col, ms=4)
    for b, t in ((b1, T["rich"]), (b2, T["act"])):
        b.set_xticks(xs, [T["noise"]] + [f"{s:+d}" for _, s in SNR[1:]])
        b.invert_xaxis()
        b.axhline(1, color="k", lw=0.8)
        b.set_ylabel(t)
        b.set_xlabel("SNR (dB)")
    b1.set_ylim(0, 1.1)
    b1.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / f"indicator{sfx}.pdf")
    fig.savefig(OUT / f"indicator{sfx}.png", dpi=200)

    byk = pd.read_csv(EV / "indicator_by_k.csv")
    fig, axs_k = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for a, (c, title) in zip(axs_k, [("clean", T["clean"]), ("snr-15", T["minus15"])]):
        d = byk[byk["condition"] == c]
        bn = d[d["model"] == "birdnet"].iloc[0]
        a.axhline(bn["activity_ratio"], color=STYLE["birdnet"][1], ls="--", lw=1,
                  label=T["birdnet"])
        a.axhspan(bn["activity_ratio_lo"], bn["activity_ratio_hi"], color=STYLE["birdnet"][1],
                  alpha=0.1, lw=0)
        for m, lab in (("local", T["local"]), ("local+aug", T["local_aug"])):
            dm = d[d["model"] == m].sort_values("k")
            _, col, fmt = STYLE[m]
            a.plot(dm["k"], dm["activity_ratio"], fmt, color=col, ms=4, label=lab)
            a.fill_between(dm["k"], dm["activity_ratio_lo"], dm["activity_ratio_hi"],
                           color=col, alpha=0.15, lw=0)
        a.axhline(1, color="k", lw=0.8)
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        a.set_xlabel(T["k_axis"])
        a.set_title(title, fontsize=8)
        a.set_ylim(0, 1.1)
    axs_k[0].set_ylabel(T["act"])
    axs_k[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"indicator_by_k{sfx}.pdf")
    fig.savefig(OUT / f"indicator_by_k{sfx}.png", dpi=200)

    import soundfile as sf
    from scipy.signal import spectrogram
    ex = RESULTS / "synthetic" / "examples"
    panels = [("clean", T["clean"]), ("snr+0", "0 dB"), ("snr-10", "−10 dB"),
              ("overlap2", T["other_sp"]), ("lowpass2k", T["lowpass2k"]),
              ("crop", T["crop"])]
    from PIL import Image
    fig = plt.figure(figsize=(7.2, 1.85))
    gp = fig.add_gridspec(1, 1, left=0.005, right=0.105, bottom=0.22, top=0.84)
    gs = fig.add_gridspec(1, len(panels), left=0.165, right=0.995, bottom=0.22, top=0.84, wspace=0.12)
    ap_photo = fig.add_subplot(gp[0, 0])
    ap_photo.imshow(Image.open(PHOTO).crop(PHOTO_CROP))
    ap_photo.set_title("Cyanoloxia\nrothschildii", fontsize=7, style="italic")
    ap_photo.axis("off")
    axs = [fig.add_subplot(gs[0, 0])]
    axs += [fig.add_subplot(gs[0, i], sharey=axs[0]) for i in range(1, len(panels))]
    for a in axs[1:]:
        a.tick_params(labelleft=False)
    for a, (c, t) in zip(axs, panels):
        y, sr = sf.read(ex / f"{c}_1.wav")
        f, tt, Sxx = spectrogram(y, fs=sr, nperseg=1024, noverlap=768)
        keep = f <= 12000
        a.pcolormesh(tt, f[keep] / 1000, 10 * np.log10(Sxx[keep] + 1e-12), shading="auto",
                     cmap="magma", vmin=-120, vmax=-50)
        a.set_title(t, fontsize=7)
        a.set_xlabel("s")
        a.grid(False)
    axs[0].set_ylabel("kHz")
    axs[0].set_yticks([0, 5, 10])
    fig.savefig(OUT / f"spectrograms{sfx}.png", dpi=200)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
