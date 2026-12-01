#!/usr/bin/env python3
"""Spectrograms of a species' guide segments next to NatureCube verified clips.

Usage:
    python src/plot_spectrograms.py "Willisornis poecilinotus" out.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from curve_with_guide import BENCH_RESULTS, load_clips  # noqa: E402

SR, SEG_S = 48000, 5.0


def spec(ax, y, title):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-70, vmax=0,
              extent=[0, len(y) / SR, 0, SR / 2000])
    ax.set_ylim(0, 12)
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=6)


def main() -> None:
    sp, out = sys.argv[1], Path(sys.argv[2])
    label = dict(pd.read_csv(BENCH_RESULTS / "focal_species.csv")[["species", "birdnet_label"]].values)[sp]
    with np.load(ROOT / "results" / "embeddings.npz") as z:
        g = {k: z[k] for k in z.files if k != "X"}
    starts = {}
    for i, name in enumerate(g["file_name"]):
        s, n = int(g["file_start"][i]), int(g["file_n"][i])
        if str(g["file_label"][i]) != label or n == 0:
            continue
        m = min(3, n)
        run = np.convolve(g["target_score"][s:s + n], np.ones(m) / m, mode="valid")
        starts[str(name)] = float(g["window_start"][s + int(np.nanargmax(run))])
    files = sorted(starts)
    clips = load_clips()
    pos = clips[(clips.status == "verified") & (clips.species == sp)].sample(
        n=min(8, (clips.species == sp).sum()), random_state=0)
    ncol = 4
    nrow = -(-len(files) // ncol) + -(-len(pos) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 1.9 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, files):
        y, _ = librosa.load(ROOT / "audio" / f, sr=SR, mono=True, offset=starts[f],
                            duration=SEG_S, res_type="kaiser_fast")
        ax.axis("on"); spec(ax, y, f"GUIDE {f[:40]} @{starts[f]:.0f}s")
    first = -(-len(files) // ncol) * ncol
    for ax, (_, r) in zip(list(axes.flat)[first:], pos.iterrows()):
        y, _ = librosa.load(r["path"], sr=SR, mono=True, res_type="kaiser_fast")
        ax.axis("on"); spec(ax, y, f"NATURECUBE {r['recorder']} {r['clip_id'][-28:]}")
    fig.suptitle(f"{sp}: guide segments (top) vs NatureCube verified clips (bottom), kHz", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()
