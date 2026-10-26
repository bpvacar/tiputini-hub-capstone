#!/usr/bin/env python3
"""Candidate focal species: which verified species can carry the learning curve.

A species can be focal when:

1. **BirdNET knows it.** Otherwise factory BirdNET scores zero by construction
   and the comparison says nothing. Matched by scientific name, then by English
   common name (taxonomy drift between Perch 2.0 / NatureCube and BirdNET V2.4).
2. **It has enough positives to train and to test.** The curve holds out one
   recorder at a time (E1-E6), so the training pool for a species is its
   verified clips minus those of the held-out recorder. `min_train_pool` is the
   worst case over the six folds, and `max_k` the largest step of the curve
   (4/8/16/32/64) that every fold supports. Since detections of a species
   cluster in one or two recorders, the worst fold is harsh: on the 29 Sep 2026
   export no species reaches 16 in every fold. So the criterion is per fold:
   `folds_k` counts the folds where the species has >= k training positives
   and >= 1 test positive, and `test_pos_k` the positives it can be tested on
   there. Focal = in BirdNET and `test_pos_k >= --min-test`.

The BirdNET columns describe factory BirdNET on the clips humans verified for
that species. They are **not** recall: every verified clip was picked by Perch
with a high score, so these are easy, confirmed calls.

Output: results/focal_species.csv (one row per verified species).

Usage:
    python src/focal_species.py
    python src/focal_species.py --k 8 --min-test 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RESULTS, add_split, birdnet_index, eligible_folds, load_clips  # noqa: E402

K_STEPS = [4, 8, 16, 32, 64]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=8, help="largest step of the curve")
    ap.add_argument("--min-test", type=int, default=5,
                    help="minimum test positives over the eligible folds")
    args = ap.parse_args()

    clips, folds = add_split(load_clips(), "recorder")
    elig = eligible_folds(clips[clips["status"] == "verified"], folds, args.k)
    sc = np.load(RESULTS / "birdnet" / "scores.npz", allow_pickle=False)
    labels = [str(x) for x in sc["labels"]]
    row = {c: i for i, c in enumerate(sc["clip_id"])}
    S = sc["S"].astype(np.float32)
    top1 = S.argmax(axis=1)
    by_sci, by_common = birdnet_index(labels)
    recorders = sorted(clips["recorder"].unique())

    ver = clips[clips["status"] == "verified"]
    rows = []
    for sp, g in ver.groupby("species"):
        per_rec = g["recorder"].value_counts().reindex(recorders, fill_value=0)
        common = g["common_name"].iloc[0]
        k = by_sci.get(sp.lower())
        match = "scientific" if k is not None else None
        if k is None and isinstance(common, str):
            k = by_common.get(common.lower())
            match = "common name" if k is not None else None
        pool = int(len(g) - per_rec.max())
        ok = elig[sp]
        r = {
            "species": sp, "common_name": common, "family": g["family"].iloc[0],
            "n_verified": len(g), "n_recorders": int((per_rec > 0).sum()),
            **{f"n_{rec}": int(n) for rec, n in per_rec.items()},
            "min_train_pool": pool,
            "max_k": max([s for s in K_STEPS if s <= pool], default=0),
            f"folds_k{args.k}": len(ok),
            f"test_pos_k{args.k}": int(per_rec[ok].sum()),
            "n_rejected": int(((clips.status == "rejected") & (clips.perch_label == sp)).sum()),
            "n_unreviewed": int(((clips.status == "unreviewed") & (clips.perch_label == sp)).sum()),
            "perch_median": round(float(g["perch_score"].median()), 1),
            "n_hours": g["hour"].nunique(),
            "birdnet_label": labels[k] if k is not None else None,
            "birdnet_match": match or "none",
        }
        if k is not None:
            idx = [row[c] for c in g["clip_id"]]
            s = S[idx, k]
            r.update(birdnet_median=round(float(np.median(s)), 3),
                     birdnet_ge_05=round(float((s >= 0.5).mean()), 3),
                     birdnet_top1=round(float((top1[idx] == k).mean()), 3))
        rows.append(r)

    tab = pd.DataFrame(rows).sort_values(["n_verified", "species"], ascending=[False, True])
    tab["focal"] = ((tab["birdnet_match"] != "none")
                    & (tab[f"test_pos_k{args.k}"] >= args.min_test))
    out = RESULTS / "focal_species.csv"
    tab.to_csv(out, index=False)

    print(f"verified species: {len(tab)}  (clips: {len(ver):,})")
    print("BirdNET match:", tab["birdnet_match"].value_counts().to_dict())
    for m in ("common name", "none"):
        sub = tab[tab["birdnet_match"] == m]
        if len(sub):
            print(f"  {m}:")
            for t in sub.itertuples():
                print(f"    {t.species:<32s} {t.common_name!s:<30s} n={t.n_verified:<3d} "
                      f"-> {t.birdnet_label}")
    known = tab["birdnet_match"] != "none"
    print("\nspecies in BirdNET, by largest k every fold supports:")
    for k in K_STEPS:
        print(f"  k >= {k:>2d}: {int((known & (tab['max_k'] >= k)).sum()):>3d}")
    cols = ["species", "common_name", "n_verified", "n_recorders", f"folds_k{args.k}",
            f"test_pos_k{args.k}", "n_rejected", "n_hours", "birdnet_median",
            "birdnet_ge_05", "birdnet_top1"]
    print(f"\nproposed focal set (in BirdNET, >= {args.min_test} test positives in folds "
          f"with >= {args.k} training positives): {int(tab['focal'].sum())} species")
    print(tab.loc[tab["focal"], cols].to_string(index=False))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
