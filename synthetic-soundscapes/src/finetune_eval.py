#!/usr/bin/env python3
"""Fine-tuned BirdNET last layer on the synthetic soundscapes (Part 1 of evaluate.py).

Adds the model `birdnet-ft` to the average-precision results of evaluate.py:
BirdNET's own last-layer row for each focal species, fine-tuned on the same k
clean NatureCube positives and negatives as `local` (warm_head.fit_warm in
../naturecube-benchmark, C = 1 fixed beforehand). Training uses the clip
embedding (mean over windows), as `local` does; test clips are scored like factory
BirdNET, with the max logit over the three windows (results/synthetic/*_windows.npz,
from window_embeddings.py). With k = 0 the model is factory BirdNET; the script
checks that.

Same folds, focal species, eligible folds, seeds and draws of k as evaluate.py; a
reproduction check refits `local` for seed 0 and compares it with ap_raw.csv.

Outputs in results/eval/: ap_raw_ft.csv, ap_macro_ft.csv (same layout as
ap_macro.csv, model = birdnet-ft).

    python src/finetune_eval.py
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from common import RESULTS, annotated_clips, focal_table
from data import eligible_folds
from evaluate import fit, label_matrix, load_set
from warm_head import fit_warm, head_row, load_head

SYN = RESULTS / "synthetic"
OUT = RESULTS / "eval"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    k_max = max(args.ks)
    t0 = time.time()

    clips = annotated_clips()
    folds = sorted(clips["fold"].unique())
    test, S_te, E_te, focal = load_set("test")
    noise, S_no, E_no, _ = load_set("noise")
    Ew_te = np.load(SYN / "test_windows.npz")["Ew"]
    Ew_no = np.load(SYN / "noise_windows.npz")["Ew"]
    tab = focal_table()
    assert focal == tab["species"].tolist()
    bn_label = dict(zip(tab["species"], tab["birdnet_label"]))
    head = load_head()

    clean = test[test["condition"] == "clean"]
    src = clean["sources"].astype(int).to_numpy()
    X = np.zeros((len(clips), 1024), np.float32)
    X[src] = E_te[clean.index]

    species_arr = clips["species"].to_numpy()
    fold_arr = clips["fold"].to_numpy()
    verified = clips[clips["status"] == "verified"]
    elig = eligible_folds(verified, folds, k_max)
    focal_eval = [sp for sp in focal if elig.get(sp)]

    pool = pd.concat([test[["condition", "fold"]], noise[["condition", "fold"]]], ignore_index=True)
    E_pool = np.vstack([E_te, E_no])
    Ew_pool = np.vstack([Ew_te, Ew_no]).astype(np.float32)
    S_pool = np.vstack([S_te, S_no])
    Y_pool = np.vstack([label_matrix(test, focal), label_matrix(noise, focal)])
    conditions = list(test["condition"].unique())
    is_bg = (pool["condition"] == "noise_only").to_numpy()
    pool_fold = pool["fold"].to_numpy()
    pool_cond = pool["condition"].to_numpy()

    def selections(sp):
        in_f = np.isin(pool_fold, elig[sp])
        for c in conditions + ["clean_nobg"]:
            yield c, (in_f & ((pool_cond == c) | is_bg) if c != "clean_nobg"
                      else in_f & (pool_cond == "clean"))

    def run(sp, k, seed):
        j = focal.index(sp)
        w0, b0 = head_row(head, bn_label[sp])
        rng = np.random.default_rng(seed * 1000 + k)        # evaluate.py's draws
        s_ft = np.full(len(pool), np.nan)
        s_loc = np.full(len(pool), np.nan)
        for f in elig[sp]:
            tr = fold_arr != f
            pos_pool = np.flatnonzero(tr & (species_arr == sp))
            kk = min(k, len(pos_pool))
            chosen = rng.choice(pos_pool, size=kk, replace=False)
            neg = np.flatnonzero(tr & (species_arr != sp))
            idx = np.concatenate([chosen, neg])
            y = np.r_[np.ones(kk), np.zeros(len(neg))]
            te = pool_fold == f
            w, b = fit_warm(X[idx], y, w0, b0, C=args.C)
            s_ft[te] = (Ew_pool[te] @ w).max(axis=1) + b
            if seed == 0:                                   # reproduction check only
                sc = StandardScaler().fit(X[tr])
                s_loc[te] = fit(sc.transform(X[idx]), y).predict_proba(sc.transform(E_pool[te]))[:, 1]
        rows = []
        for c, sel in selections(sp):
            yy = Y_pool[sel, j]
            rows.append({"species": sp, "condition": c, "model": "birdnet-ft", "k": k,
                         "seed": seed, "ap": average_precision_score(yy, s_ft[sel])})
            if seed == 0:
                rows.append({"species": sp, "condition": c, "model": "local-check", "k": k,
                             "seed": 0, "ap": average_precision_score(yy, s_loc[sel])})
        return rows

    jobs = [(sp, k, s) for sp in focal_eval for k in args.ks for s in range(args.seeds)]
    print(f"{len(focal_eval)} focal species, {len(jobs)} jobs, C={args.C}", flush=True)
    res = Parallel(n_jobs=args.jobs)(delayed(run)(*j) for j in jobs)
    raw = pd.DataFrame([r for rr in res for r in rr])

    # k = 0: BirdNET's own layer on the windows must give factory BirdNET
    k0 = []
    for sp in focal_eval:
        j = focal.index(sp)
        w0, b0 = head_row(head, bn_label[sp])
        s0 = (Ew_pool @ w0).max(axis=1) + b0
        for c, sel in selections(sp):
            yy = Y_pool[sel, j]
            k0.append({"species": sp, "condition": c,
                       "ft0": average_precision_score(yy, s0[sel]),
                       "factory": average_precision_score(yy, S_pool[sel, j])})
    k0 = pd.DataFrame(k0)
    d0 = float((k0["ft0"] - k0["factory"]).abs().max())
    d0_macro = float((k0.groupby("condition")[["ft0", "factory"]].mean().diff(axis=1)["factory"]).abs().max())
    print(f"k = 0 vs factory BirdNET: max |AP diff| per species {d0:.2e}, per condition (macro) {d0_macro:.2e}")
    assert d0_macro < 5e-3, d0_macro
    raw = pd.concat([raw, pd.DataFrame([{"species": r.species, "condition": r.condition,
                                         "model": "birdnet-ft", "k": 0, "seed": s, "ap": r.ft0}
                                        for r in k0.itertuples() for s in range(args.seeds)])],
                    ignore_index=True)

    ref = pd.read_csv(OUT / "ap_raw.csv")
    chk = raw[raw.model == "local-check"].merge(
        ref[(ref.model == "local") & (ref.seed == 0)][["species", "condition", "k", "ap"]],
        on=["species", "condition", "k"], suffixes=("", "_ref"))
    dmax = float((chk["ap"] - chk["ap_ref"]).abs().max())
    print(f"reproduction of local (seed 0, {len(chk)} rows): max |AP diff| = {dmax:.2e}")
    assert len(chk) == len(focal_eval) * len(args.ks) * (len(conditions) + 1) and dmax < 1e-6, dmax

    raw = raw[raw.model == "birdnet-ft"]
    raw.to_csv(OUT / "ap_raw_ft.csv", index=False)
    macro = (raw.groupby(["condition", "model", "k", "seed"])["ap"].mean()
             .groupby(["condition", "model", "k"]).agg(["mean", "std"]).reset_index())
    macro.to_csv(OUT / "ap_macro_ft.csv", index=False)
    old = pd.read_csv(OUT / "ap_macro.csv")
    both = pd.concat([old, macro])
    tab8 = both[both["k"].isin([0, k_max]) & ~((both.model == "birdnet-ft") & (both.k == 0))]
    pd.set_option("display.width", 160)
    print(tab8.pivot(index="condition", columns="model", values="mean").round(3).to_string())
    print(f"-> {OUT}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
