#!/usr/bin/env python3
"""Preliminary learning curve: local classifier on frozen BirdNET embeddings vs factory BirdNET.

    clip -> BirdNET embedding (1024-d, frozen, mean of 3 windows) -> logistic regression

Design
------
* **Hold-out by recorder** (default): each fold holds out one of E1-E6. A species
  is only evaluated on its eligible folds (>= k_max training positives and >= 1
  test positive, see `data.eligible_folds`), and on the *same* folds for every
  k, so every point of its curve uses the same test clips.
* **One binary model per species and fold.** Positives: k verified clips of the
  species, sampled from the training recorders. Negatives: every other annotated
  clip from the training recorders (verified clips of other species and Perch
  rejections). The species' unsampled positives are left out of training.
* **Test set**: every annotated clip (verified + rejected) of the held-out
  recorder. Scores of the eligible folds are pooled, and the metric is average
  precision (AP) per species. Factory BirdNET is scored on exactly the same
  clips with its own sigmoid for that species (max over windows), so no
  restricted/open label space issue arises.
* No tuning: scikit-learn defaults plus class_weight="balanced".

What this does NOT measure
--------------------------
Every positive was selected by Perch with a high score (median 99.8) and
confirmed by a human: easy, clear calls. Each clip has one label, so a clip
verified for species A counts as a negative for B even if B is also singing.
The result is how well each model separates confirmed Perch detections of one
species from those of others, not recall on a soundscape. That needs the test
set annotated in full, without model predictions.

Factory Perch 2.0 is scored on the same test clips whenever results/perch/
exists (src/run_perch.py). Its AP is optimistic here: the NatureCube positives
are Perch 2.0 detections. `--model perch` trains the local classifier on Perch
embeddings instead of BirdNET ones, with the same focal species, folds, seeds
and draws of k.

Outputs in results/curve-<split>/ (or curve-<split>-perch with --model perch):
raw.csv (species x k x seed), curve.csv (macro AP), per_species.csv, curve.png,
summary.json.

Usage:
    python src/learning_curve.py
    python src/learning_curve.py --split date
    python src/learning_curve.py --model perch
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RESULTS, add_split, eligible_folds, load_clips  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["recorder", "date"], default="recorder")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--model", choices=["birdnet", "perch"], default="birdnet",
                    help="whose frozen embeddings the local classifier uses")
    ap.add_argument("--min-test", type=int, default=5,
                    help="minimum test positives over a species' eligible folds")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    k_max = max(args.ks)

    clips = load_clips()
    clips = clips[clips["status"].isin(["verified", "rejected"])].reset_index(drop=True)
    clips, folds = add_split(clips, args.split)

    emb = np.load(RESULTS / args.model / "embeddings.npz", allow_pickle=False)
    sc = np.load(RESULTS / "birdnet" / "scores.npz", allow_pickle=False)

    def rows(ids):
        pos = {c: i for i, c in enumerate(ids)}
        return np.array([pos[c] for c in clips["clip_id"]])

    X = emb["X_mean"][rows(emb["clip_id"])]
    S = sc["S"][rows(sc["clip_id"])].astype(np.float32)
    perch_file = RESULTS / "perch" / "scores.npz"
    if perch_file.exists():
        pc = np.load(perch_file, allow_pickle=False)
        P = pc["S"][rows(pc["clip_id"])].astype(np.float32)
        perch_pos = {str(l): i for i, l in enumerate(pc["labels"])}
    else:
        P, perch_pos = None, {}

    tab = pd.read_csv(RESULTS / "focal_species.csv")
    bn_col = dict(zip(tab["species"], tab["birdnet_label"]))
    label_pos = {str(l): i for i, l in enumerate(sc["labels"])}

    verified = clips[clips["status"] == "verified"]
    elig = eligible_folds(verified, folds, k_max)
    n_test = {sp: int(verified[(verified.species == sp) & verified.fold.isin(f)].shape[0])
              for sp, f in elig.items()}
    focal = sorted(sp for sp, f in elig.items()
                   if n_test[sp] >= args.min_test and isinstance(bn_col.get(sp), str))
    print(f"split={args.split}  folds={folds}")
    print(f"annotated clips: {len(clips):,} ({(clips.status == 'verified').sum():,} verified, "
          f"{(clips.status == 'rejected').sum():,} rejected)")
    print(f"focal species (>= {k_max} train positives, >= {args.min_test} test positives, "
          f"in BirdNET): {len(focal)}")

    # the scaler does not see labels: one per fold
    scalers = {f: StandardScaler().fit(X[(clips["fold"] != f).to_numpy()]) for f in folds}
    fold_arr = clips["fold"].to_numpy()
    species_arr = clips["species"].to_numpy()

    raw, t0 = [], time.time()
    for sp in focal:
        test_m = np.isin(fold_arr, elig[sp])
        y_test = (species_arr[test_m] == sp).astype(int)
        bn_scores = S[test_m, label_pos[bn_col[sp]]]
        bn_ap = average_precision_score(y_test, bn_scores)
        bn_auc = roc_auc_score(y_test, bn_scores)
        perch_ap = (average_precision_score(y_test, P[test_m, perch_pos[sp]])
                    if P is not None and sp in perch_pos else np.nan)
        for k in args.ks:
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed * 1000 + k)
                scores = np.zeros(test_m.sum())
                test_rows = np.flatnonzero(test_m)
                for f in elig[sp]:
                    tr = fold_arr != f
                    pos_pool = np.flatnonzero(tr & (species_arr == sp))
                    chosen = rng.choice(pos_pool, size=k, replace=False)
                    neg = np.flatnonzero(tr & (species_arr != sp))
                    idx = np.concatenate([chosen, neg])
                    y = np.r_[np.ones(k), np.zeros(len(neg))]
                    sc_f = scalers[f]
                    model = LogisticRegression(class_weight="balanced", max_iter=2000)
                    model.fit(sc_f.transform(X[idx]), y)
                    te = fold_arr[test_rows] == f
                    scores[te] = model.predict_proba(sc_f.transform(X[test_rows[te]]))[:, 1]
                raw.append({"species": sp, "k": k, "seed": seed,
                            "ap": average_precision_score(y_test, scores),
                            "auc": roc_auc_score(y_test, scores),
                            "birdnet_ap": bn_ap, "birdnet_auc": bn_auc, "perch_ap": perch_ap,
                            "n_test": int(test_m.sum()), "n_test_pos": int(y_test.sum()),
                            "folds": len(elig[sp])})
        print(f"  {sp:<30s} test {int(y_test.sum()):>2d}+/{int(test_m.sum()):>4d}  "
              f"BirdNET AP {bn_ap:.3f}  local AP@{k_max} "
              f"{np.mean([r['ap'] for r in raw if r['species'] == sp and r['k'] == k_max]):.3f}"
              f"  ({time.time() - t0:.0f} s)", flush=True)

    raw = pd.DataFrame(raw)
    out = RESULTS / (f"curve-{args.split}" + ("" if args.model == "birdnet" else f"-{args.model}"))
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "raw.csv", index=False)

    # macro over species within each seed, then mean/SD over seeds
    macro = raw.groupby(["k", "seed"]).agg(ap=("ap", "mean"), auc=("auc", "mean")).reset_index()
    curve = macro.groupby("k").agg(macro_ap=("ap", "mean"), sd_ap=("ap", "std"),
                                   macro_auc=("auc", "mean"), sd_auc=("auc", "std")).reset_index()
    bn = raw.drop_duplicates("species")
    bn_macro_ap, bn_macro_auc = float(bn["birdnet_ap"].mean()), float(bn["birdnet_auc"].mean())
    perch_macro_ap = float(bn["perch_ap"].mean()) if bn["perch_ap"].notna().all() else None
    curve.to_csv(out / "curve.csv", index=False)

    per = (raw.groupby(["species", "k"]).agg(ap=("ap", "mean"), birdnet_ap=("birdnet_ap", "first"),
                                            perch_ap=("perch_ap", "first"),
                                            n_test_pos=("n_test_pos", "first"))
           .reset_index())
    per["local_wins"] = per["ap"] > per["birdnet_ap"]
    per_wide = per.pivot(index="species", columns="k", values="ap").add_prefix("ap_k")
    per_wide = per_wide.join(per.drop_duplicates("species").set_index("species")[
        ["birdnet_ap", "perch_ap", "n_test_pos"]])
    per_wide.round(3).to_csv(out / "per_species.csv")

    print(f"\nfactory BirdNET: macro AP {bn_macro_ap:.3f}, macro ROC-AUC {bn_macro_auc:.3f}")
    if perch_macro_ap is not None:
        print(f"factory Perch 2.0: macro AP {perch_macro_ap:.3f} (optimistic: it selected the positives)")
    print(curve.round(3).to_string(index=False))
    wins = per.groupby("k")["local_wins"].sum()
    print("species where the local model beats BirdNET (AP):",
          {int(k): f"{int(v)}/{len(focal)}" for k, v in wins.items()})

    crossing = None
    for r in curve.itertuples():
        if r.macro_ap >= bn_macro_ap:
            crossing = {"k": int(r.k), "macro_ap": float(r.macro_ap), "sd": float(r.sd_ap),
                        "separated_by_1sd": bool(r.macro_ap - r.sd_ap > bn_macro_ap)}
            break
    print("crossing:", crossing or f"none up to k={k_max}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve["k"], curve["macro_ap"], "o-", color="#1f6f8b",
            label=f"Logistic regression on {'BirdNET' if args.model == 'birdnet' else 'Perch 2.0'} embeddings")
    ax.fill_between(curve["k"], curve["macro_ap"] - curve["sd_ap"],
                    curve["macro_ap"] + curve["sd_ap"], color="#1f6f8b", alpha=0.2, lw=0)
    ax.axhline(bn_macro_ap, ls="--", color="#b5452c", label="Factory BirdNET V2.4")
    if perch_macro_ap is not None:
        ax.axhline(perch_macro_ap, ls=":", color="#5b3f7a", label="Factory Perch 2.0 (selected the positives)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.ks, [str(k) for k in args.ks])
    ax.set_xlabel("Training positives per species (k)")
    ax.set_ylabel(f"Macro average precision ({len(focal)} species)")
    ax.set_ylim(0, 1)
    held = "one recorder held out" if args.split == "recorder" else "10-day blocks held out"
    ax.set_title(f"NatureCube SBP 2023, Perch-verified clips ({held})", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=150)

    (out / "summary.json").write_text(json.dumps({
        "split": args.split, "folds": folds, "ks": args.ks, "seeds": args.seeds,
        "n_focal": len(focal), "focal": focal,
        "model": args.model, "birdnet_macro_ap": bn_macro_ap, "birdnet_macro_auc": bn_macro_auc,
        "perch_macro_ap": perch_macro_ap,
        "curve": curve.to_dict(orient="records"), "crossing": crossing,
        "caveat": ("Positives are Perch detections with high scores confirmed by a human; "
                   "one label per clip. Not recall on soundscapes."),
    }, indent=2))
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
