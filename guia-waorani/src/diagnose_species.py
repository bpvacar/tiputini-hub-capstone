#!/usr/bin/env python3
"""Why does the guide hurt a species? Leave-one-guide-file-out on the same folds,
seeds and k draws as curve_with_guide.py, plus the NatureCube negatives the
+guide model ranks highest.

For each species: AP of +guide (k = 0 and k = 8) with all its guide files, and
with each file dropped in turn. A file whose removal raises AP is the one hurting.

Usage:
    python src/diagnose_species.py --split date "Platyrinchus coronatus" ...
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from curve_with_guide import BENCH_RESULTS, add_split, eligible_folds, guide_segments, load_clips  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species", nargs="+")
    ap.add_argument("--split", choices=["recorder", "date"], default="date")
    ap.add_argument("--selection", choices=["birdnet", "energy"], default="birdnet")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="guide file name prefixes to drop together, e.g. 416-5 416-6")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    clips = load_clips()
    clips = clips[clips["status"].isin(["verified", "rejected"])].reset_index(drop=True)
    clips, folds = add_split(clips, args.split)
    emb = np.load(BENCH_RESULTS / "birdnet" / "embeddings.npz", allow_pickle=False)
    pos = {c: i for i, c in enumerate(emb["clip_id"])}
    X = emb["X_mean"][np.array([pos[c] for c in clips["clip_id"]])]
    bn_col = dict(pd.read_csv(BENCH_RESULTS / "focal_species.csv")[["species", "birdnet_label"]].values)
    elig = eligible_folds(clips[clips["status"] == "verified"], folds, 8)
    scalers = {f: StandardScaler().fit(X[(clips["fold"] != f).to_numpy()]) for f in folds}
    fold_arr, species_arr = clips["fold"].to_numpy(), clips["species"].to_numpy()
    seg = guide_segments(ROOT / "results" / "embeddings.npz", args.selection)
    GX, g_label = seg.attrs["X"], seg["label"].to_numpy()

    for sp in args.species:
        test_m = np.isin(fold_arr, elig[sp])
        test_rows = np.flatnonzero(test_m)
        y_test = (species_arr[test_m] == sp).astype(int)
        g_pos = np.flatnonzero(g_label == bn_col[sp])

        def run(k: int, guide: np.ndarray, keep_scores: bool = False):
            aps, last = [], None
            for seed in range(args.seeds if k else 1):
                rng = np.random.default_rng(seed * 1000 + k)
                draws = {}
                for f in elig[sp]:
                    pool = np.flatnonzero((fold_arr != f) & (species_arr == sp))
                    draws[f] = rng.choice(pool, size=k, replace=False) if k else pool[:0]
                scores = np.zeros(test_m.sum())
                for f in elig[sp]:
                    tr = fold_arr != f
                    neg = np.flatnonzero(tr & (species_arr != sp))
                    sc = scalers[f]
                    A = sc.transform(np.vstack([X[np.concatenate([draws[f], neg])], GX[guide]]))
                    y = np.concatenate([np.ones(k), np.zeros(len(neg)), np.ones(len(guide))])
                    m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(A, y)
                    te = fold_arr[test_rows] == f
                    scores[te] = m.predict_proba(sc.transform(X[test_rows[te]]))[:, 1]
                aps.append(average_precision_score(y_test, scores))
                last = scores
            return float(np.mean(aps)), last

        print(f"\n=== {sp}  ({len(g_pos)} guide files, {y_test.sum()} test positives, "
              f"folds {list(elig[sp])})")
        base0, s0 = run(0, g_pos, True)
        base8, _ = run(8, g_pos)
        loc8, _ = run(8, g_pos[:0])
        print(f"  all files: k=0 {base0:.3f}   k=8 {base8:.3f}   (local k=8 {loc8:.3f})")
        drop = np.array([any(seg["file"][j].startswith(p) for p in args.exclude) for j in g_pos], bool)
        if drop.any():
            a0, _ = run(0, g_pos[~drop])
            a8, _ = run(8, g_pos[~drop])
            print(f"  without {sorted(seg['file'][g_pos[drop]])}: k=0 {a0:.3f}  k=8 {a8:.3f}")
        for j in g_pos:
            rest = g_pos[g_pos != j]
            a0, _ = run(0, rest)
            a8, _ = run(8, rest)
            print(f"  drop {seg['file'][j][:46]:46s} score {seg['target_score'][j]:.2f}  "
                  f"k=0 {a0 - base0:+.3f}  k=8 {a8 - base8:+.3f}")
        # which NatureCube negatives does the guide-only model rank above the positives?
        test_sp = species_arr[test_m]
        order = np.argsort(-s0)
        top = order[:40]
        n_pos_top = int(y_test[top].sum())
        fp = pd.Series(test_sp[top][y_test[top] == 0]).value_counts().head(6)
        print(f"  k=0 top-40 test clips: {n_pos_top} positives; negatives by species:")
        for name, c in fp.items():
            print(f"      {c:3d}  {name}")


if __name__ == "__main__":
    main()
