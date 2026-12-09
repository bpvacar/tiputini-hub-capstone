#!/usr/bin/env python3
"""Learning curve of BirdNET with its last layer fine-tuned on the local clips.

Adds a third model to the learning curve of `learning_curve.py`:

    birdnet      factory BirdNET V2.4 (max over windows of its sigmoid)
    local        logistic regression from zero on standardised embeddings
                 (learning_curve.py; its results are read, not recomputed)
    birdnet-ft   BirdNET's own last-layer row for the species, fine-tuned with
                 the same k positives and negatives (warm_head.fit_warm)

Same split, focal species, eligible folds, seeds and random draws of k as
learning_curve.py: the k positives of every (species, k, seed, fold) are the same
clips for `local` and `birdnet-ft`, so the comparison is paired. A reproduction
check refits `local` for seed 0 and compares it with curve-<split>/raw.csv.

Training uses the clip embedding (mean over its three 3 s windows), as the local
model does. Test clips are scored like factory BirdNET: the fine-tuned layer is
applied to each window and the clip gets the max logit (the sigmoid is monotonic,
so the ranking is the same). Then k = 0, BirdNET's layer with no local data, is
exactly factory BirdNET, which the script checks. `birdnet-ft-mean` scores the
mean embedding instead, as the local model does.

Ablation `scratch-raw`: the same objective and features as `birdnet-ft` but
centred on zero instead of BirdNET's weights. The gap birdnet-ft - scratch-raw is
what the starting point is worth.

Outputs in results/curve-<split>-ft/: raw.csv, curve.csv, per_species.csv,
summary.json.

    python src/finetune_curve.py --split recorder
    python src/finetune_curve.py --split date
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from data import RESULTS, add_split, eligible_folds, load_clips
from warm_head import fit_warm, head_row, load_head


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["recorder", "date"], default="recorder")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--min-test", type=int, default=5)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    k_max = max(args.ks)
    t0 = time.time()

    clips = load_clips()
    clips = clips[clips["status"].isin(["verified", "rejected"])].reset_index(drop=True)
    clips, folds = add_split(clips, args.split)
    emb = np.load(RESULTS / "birdnet" / "embeddings.npz", allow_pickle=False)
    sc = np.load(RESULTS / "birdnet" / "scores.npz", allow_pickle=False)

    def rows(ids):
        pos = {c: i for i, c in enumerate(ids)}
        return np.array([pos[c] for c in clips["clip_id"]])

    X32 = emb["X_mean"][rows(emb["clip_id"])]          # dtype as in learning_curve.py
    X = X32.astype(np.float64)
    Xw = emb["X"][rows(emb["clip_id"])].astype(np.float64)   # per 3 s window, (n, 3, 1024)
    S = sc["S"][rows(sc["clip_id"])].astype(np.float32)
    tab = pd.read_csv(RESULTS / "focal_species.csv")
    bn_col = dict(zip(tab["species"], tab["birdnet_label"]))
    label_pos = {str(l): i for i, l in enumerate(sc["labels"])}
    head = load_head()

    verified = clips[clips["status"] == "verified"]
    elig = eligible_folds(verified, folds, k_max)
    n_test = {sp: int(verified[(verified.species == sp) & verified.fold.isin(f)].shape[0])
              for sp, f in elig.items()}
    focal = sorted(sp for sp, f in elig.items()
                   if n_test[sp] >= args.min_test and isinstance(bn_col.get(sp), str))
    print(f"split={args.split}  focal species: {len(focal)}  C={args.C}", flush=True)

    scalers = {f: StandardScaler().fit(X32[(clips["fold"] != f).to_numpy()]) for f in folds}
    fold_arr = clips["fold"].to_numpy()
    species_arr = clips["species"].to_numpy()

    def run(sp: str, k: int, seed: int) -> list[dict]:
        w0, b0 = head_row(head, bn_col[sp])
        test_m = np.isin(fold_arr, elig[sp])
        test_rows = np.flatnonzero(test_m)
        y_test = (species_arr[test_m] == sp).astype(int)
        rng = np.random.default_rng(seed * 1000 + k)            # learning_curve.py's draws
        s = {m: np.zeros(len(test_rows))
             for m in ("birdnet-ft", "birdnet-ft-mean", "scratch-raw", "local")}
        for f in elig[sp]:
            tr = fold_arr != f
            pos_pool = np.flatnonzero(tr & (species_arr == sp))
            chosen = rng.choice(pos_pool, size=k, replace=False)
            neg = np.flatnonzero(tr & (species_arr != sp))
            idx = np.concatenate([chosen, neg])
            y = np.r_[np.ones(k), np.zeros(len(neg))]
            te = fold_arr[test_rows] == f
            Xte, Xte_w = X[test_rows[te]], Xw[test_rows[te]]
            w, b = fit_warm(X[idx], y, w0, b0, C=args.C)
            s["birdnet-ft"][te] = (Xte_w @ w).max(axis=1) + b      # scored like factory BirdNET
            s["birdnet-ft-mean"][te] = Xte @ w + b
            w, b = fit_warm(X[idx], y, np.zeros_like(w0), 0.0, C=args.C)
            s["scratch-raw"][te] = (Xte_w @ w).max(axis=1) + b
            if seed == 0:                                       # reproduction check only
                m = LogisticRegression(class_weight="balanced", max_iter=2000)
                m.fit(scalers[f].transform(X32[idx]), y)
                s["local"][te] = m.predict_proba(scalers[f].transform(X32[test_rows[te]]))[:, 1]
        out = [{"species": sp, "k": k, "seed": seed, "model": m,
                "ap": average_precision_score(y_test, v)}
               for m, v in s.items() if m != "local" or seed == 0]
        return out

    jobs = [(sp, k, s) for sp in focal for k in args.ks for s in range(args.seeds)]
    res = Parallel(n_jobs=args.jobs)(delayed(run)(*j) for j in jobs)
    raw = pd.DataFrame([r for rr in res for r in rr])

    # k = 0: BirdNET's last layer on the mean embedding, no local data; and factory BirdNET
    for sp in focal:
        w0, b0 = head_row(head, bn_col[sp])
        test_m = np.isin(fold_arr, elig[sp])
        y_test = (species_arr[test_m] == sp).astype(int)
        for seed in range(args.seeds):
            raw = pd.concat([raw, pd.DataFrame([
                {"species": sp, "k": 0, "seed": seed, "model": "birdnet-ft",
                 "ap": average_precision_score(y_test, (Xw[test_m] @ w0).max(axis=1) + b0)},
                {"species": sp, "k": 0, "seed": seed, "model": "birdnet-ft-mean",
                 "ap": average_precision_score(y_test, X[test_m] @ w0 + b0)},
                {"species": sp, "k": 0, "seed": seed, "model": "birdnet",
                 "ap": average_precision_score(y_test, S[test_m, label_pos[bn_col[sp]]])}])])

    # k = 0 of the fine-tuned model must be factory BirdNET
    k0 = raw[(raw.k == 0) & (raw.seed == 0)].pivot(index="species", columns="model", values="ap")
    d0 = float((k0["birdnet-ft"] - k0["birdnet"]).abs().max())
    print(f"k = 0, BirdNET's layer on window embeddings vs factory scores: max |AP diff| = {d0:.2e}")
    assert d0 < 5e-3, d0     # float32 factory scores saturate at 1.0 (ties); logits do not

    # reproduction check against learning_curve.py
    ref = pd.read_csv(RESULTS / f"curve-{args.split}" / "raw.csv")
    chk = raw[raw.model == "local"].merge(ref[ref.seed == 0][["species", "k", "ap"]],
                                         on=["species", "k"], suffixes=("", "_ref"))
    max_diff = float((chk["ap"] - chk["ap_ref"]).abs().max())
    print(f"reproduction of local (seed 0, {len(chk)} species x k): max |AP diff| = {max_diff:.2e}")
    assert len(chk) == len(focal) * len(args.ks) and max_diff < 1e-6, max_diff

    # local from learning_curve.py, all seeds
    loc = ref[["species", "k", "seed", "ap"]].assign(model="local")
    raw = pd.concat([raw[raw.model != "local"], loc], ignore_index=True)

    out = RESULTS / f"curve-{args.split}-ft{args.out_suffix}"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "raw.csv", index=False)
    macro = raw.groupby(["model", "k", "seed"])["ap"].mean().reset_index()
    curve = (macro.groupby(["model", "k"])["ap"].agg(macro_ap="mean", sd_ap="std").reset_index())
    curve.to_csv(out / "curve.csv", index=False)
    per = raw.groupby(["species", "model", "k"])["ap"].mean().unstack(["model", "k"])
    per.columns = [f"{m}_k{k}" for m, k in per.columns]
    per.round(3).to_csv(out / "per_species.csv")

    # paired difference fine-tuned - local, per species, at each k
    wide = raw.pivot_table(index=["species", "k", "seed"], columns="model", values="ap").reset_index()
    pair = {}
    for k in args.ks:
        d = wide[wide.k == k].groupby("species")[["birdnet-ft", "local"]].mean()
        diff = d["birdnet-ft"] - d["local"]
        bn = raw[(raw.model == "birdnet") & (raw.seed == 0)].set_index("species")["ap"]
        pair[k] = {"ft_minus_local": round(float(diff.mean()), 4),
                   "ft_better": int((diff > 0.001).sum()), "ft_worse": int((diff < -0.001).sum()),
                   "ft_beats_birdnet": int((d["birdnet-ft"] > bn[d.index] + 0.001).sum()),
                   "ft_below_birdnet": int((d["birdnet-ft"] < bn[d.index] - 0.001).sum())}
    pd.set_option("display.width", 160)
    print(curve.pivot(index="k", columns="model", values="macro_ap").round(3).to_string())
    print("paired, per species (mean over seeds):", json.dumps(pair, indent=1))
    (out / "summary.json").write_text(json.dumps({
        "split": args.split, "C": args.C, "ks": args.ks, "seeds": args.seeds,
        "n_focal": len(focal), "focal": focal, "local_reproduction_max_diff": max_diff,
        "k0_vs_factory_max_diff": d0,
        "curve": curve.to_dict(orient="records"), "paired": pair,
        "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
