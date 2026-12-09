#!/usr/bin/env python3
"""Per-window BirdNET embeddings of the synthetic test clips, for the fine-tuned head.

make_synthetic.py keeps one embedding per clip, the mean of its three 3 s windows.
Factory BirdNET scores a clip with the max over windows, so a fine-tuned copy of its
last layer has to see each window to be scored the same way (and to equal factory
BirdNET when no local data is added). This script re-renders the `test` and `noise`
sets from the same recipes (same seed as make_synthetic.py) and stores the window
embeddings in results/synthetic/<set>_windows.npz.

Checks, per set: the recipes match <set>.csv, the mean of the window embeddings
matches the stored clip embedding, and the max-over-windows sigmoid matches the
stored focal scores.

    python src/window_embeddings.py          # ~15 min on an M-series Mac
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

from common import BENCH, PILOT_SRC, RESULTS, TRAIN_NOISE, annotated_clips, focal_table
import make_synthetic as ms

SEED = 20261122                     # make_synthetic.py's default


def main() -> None:
    rng = np.random.default_rng(SEED)
    clips = annotated_clips()
    focal = focal_table()
    pool = ms.noise_pool(focal["species"].tolist(), 0.1)
    folds = sorted(clips["fold"].unique())
    sets = {"test": ms.test_recipes(clips, pool, rng),
            "noise": ms.noise_recipes(pool, folds, rng)}
    ms.aug_recipes(clips, pool, rng)                        # keep the RNG stream identical
    ms.noise_recipes(pool, folds, rng, TRAIN_NOISE, "trainnoise")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.append(str(PILOT_SRC))
    from birdnet_backend import EmbeddingAnalyzer
    spec = importlib.util.spec_from_file_location("bench_run_birdnet", BENCH / "src" / "run_birdnet.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    an = EmbeddingAnalyzer(num_threads=8)
    interp, out_idx = an.interpreter, an.output_layer_index
    lab_pos = {l: i for i, l in enumerate(an.labels)}
    cols = [lab_pos[l] for l in focal["birdnet_label"]]
    shape = [None]

    def infer(y):
        w, _ = rb.windows(y)
        if shape[0] != w.shape:
            interp.resize_tensor_input(an.input_layer_index, list(w.shape))
            interp.allocate_tensors()
            shape[0] = w.shape
        interp.set_tensor(an.input_layer_index, w)
        interp.invoke()
        return interp.get_tensor(out_idx)[:, cols], interp.get_tensor(out_idx - 1)

    out = RESULTS / "synthetic"
    t0 = time.time()
    for name, recipes in sets.items():
        meta = pd.read_csv(out / f"{name}.csv", keep_default_na=False)
        same = (len(meta) == len(recipes)
                and all(m == r["condition"] for m, r in zip(meta["condition"], recipes))
                and all(str(m) == str(r["noise_path"] or "") for m, r in zip(meta["noise_path"], recipes))
                and all(int(m) == int(r["noise_seg"]) for m, r in zip(meta["noise_seg"], recipes)))
        assert same, f"recipes of {name} differ from {name}.csv"
        ref = np.load(out / f"{name}.npz")
        Ew = np.zeros((len(recipes), 3, 1024), np.float16)
        S = np.zeros((len(recipes), len(cols)), np.float32)
        for j, r in enumerate(recipes):
            logits, e = infer(ms.render(r, clips))
            Ew[j] = e
            S[j] = rb.sigmoid(logits).max(axis=0)
            if (j + 1) % 2000 == 0:
                el = time.time() - t0
                print(f"  {name} {j + 1:,}/{len(recipes):,}  {el / 60:.1f} min", flush=True)
        d_e = float(np.abs(Ew.astype(np.float32).mean(axis=1) - ref["E"].astype(np.float32)).max())
        d_s = float(np.abs(S - ref["S"]).max())
        print(f"{name}: {len(recipes):,} clips; max |mean(windows) - E| = {d_e:.2e}, "
              f"max |S - stored S| = {d_s:.2e}", flush=True)
        assert d_e < 5e-2 and d_s < 1e-4, (d_e, d_s)
        np.savez_compressed(out / f"{name}_windows.npz", Ew=Ew)
    print(f"-> {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
