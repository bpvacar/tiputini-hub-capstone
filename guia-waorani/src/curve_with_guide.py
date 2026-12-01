#!/usr/bin/env python3
"""Does the Waorani guide save local annotations? The NatureCube learning curve
with and without the guide's focal recordings as extra training data.

Everything not about the guide is ../naturecube-benchmark/src/learning_curve.py:
same clips, folds, eligible folds, focal species, seeds, the same RNG draw for
the k local positives (so every variant sees the same local clips), the same
per-fold scaler, model and metric. `local` must reproduce that script's curve;
the run stops if it does not.

Variants, per species and fold:
    local       k local positives vs every other annotated training clip
    +guide      the same, plus one 5 s segment from each guide file of the species
                as extra positives; k = 0 means guide positives only
    +guide±     +guide, plus one segment from every guide file of *other*
                species as extra negatives. Without them every guide clip is a
                positive, and the model can learn "clean focal recording" instead
                of the species.

A guide segment is three consecutive 3 s windows (the same 5 s / 3-window
representation as a NatureCube clip, mean embedding). Which segment:
    birdnet     the one where BirdNET scores the file's species highest
    energy      the loudest one among windows BirdNET does not call human voice
                (the guide may have spoken announcements)
`birdnet` uses factory BirdNET to choose the positive, so the comparison favours
BirdNET's view of the species; `energy` is the check that does not.

Only species with guide files are compared (the others have no +guide variant).
The test set is NatureCube, never the guide: BirdNET has probably heard the
guide's xeno-canto clips in training, which is fine for training data but would
invalidate any test on them.

Usage:
    python src/curve_with_guide.py --split recorder
    python src/curve_with_guide.py --split date --selection energy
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
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT.parent / "naturecube-benchmark"
sys.path.insert(0, str(BENCH / "src"))
from data import RESULTS as BENCH_RESULTS, add_split, eligible_folds, load_clips  # noqa: E402

SEG = 3  # windows per segment, as for a 5 s NatureCube clip


def guide_segments(npz: Path, selection: str, drop: frozenset[str] = frozenset()) -> pd.DataFrame:
    """One segment (mean embedding) per guide file whose species is in BirdNET,
    skipping the files named in `drop`."""
    with np.load(npz, allow_pickle=False) as z:  # NpzFile re-reads an array on every access
        g = {k: z[k] for k in z.files}
    labels = g["labels"]
    human = np.array([i for i, l in enumerate(labels) if l.startswith("Human")])
    rows, X = [], []
    for i, name in enumerate(g["file_name"]):
        s, n, lab = int(g["file_start"][i]), int(g["file_n"][i]), str(g["file_label"][i])
        if n == 0 or not lab or str(name) in drop:
            continue
        w = slice(s, s + n)
        m = min(SEG, n)
        if selection == "birdnet":
            v = g["target_score"][w]
        else:
            v = np.where(np.isin(g["top_label"][w], human), -np.inf, g["rms"][w])
        run = np.convolve(v, np.ones(m) / m, mode="valid")
        if not np.isfinite(run).any():
            continue
        b = int(np.nanargmax(run))
        X.append(g["X"][s + b:s + b + m].astype(np.float32).mean(axis=0))
        rows.append({"file": str(name), "label": lab,
                     "target_score": float(g["target_score"][s + b:s + b + m].max())})
    out = pd.DataFrame(rows)
    out.attrs["X"] = np.stack(X)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["recorder", "date"], default="recorder")
    ap.add_argument("--selection", choices=["birdnet", "energy"], default="birdnet")
    ap.add_argument("--curated", choices=["none", "all", "positives"], default="none",
                    help="drop the files curation.csv rejects (src/curate_guide.py): from "
                         "the whole guide, or only from a species' own positives")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--rules", nargs="+", default=["name", "calls", "birdnet"],
                    help="which curation.csv reasons count as a rejection")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--min-test", type=int, default=5)
    ap.add_argument("--embeddings", default=str(ROOT / "results" / "embeddings.npz"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    k_max = max(args.ks)

    # ---- NatureCube, exactly as learning_curve.py ----
    clips = load_clips()
    clips = clips[clips["status"].isin(["verified", "rejected"])].reset_index(drop=True)
    clips, folds = add_split(clips, args.split)
    emb = np.load(BENCH_RESULTS / "birdnet" / "embeddings.npz", allow_pickle=False)
    pos = {c: i for i, c in enumerate(emb["clip_id"])}
    X = emb["X_mean"][np.array([pos[c] for c in clips["clip_id"]])]
    tab = pd.read_csv(BENCH_RESULTS / "focal_species.csv")
    bn_col = dict(zip(tab["species"], tab["birdnet_label"]))
    verified = clips[clips["status"] == "verified"]
    elig = eligible_folds(verified, folds, k_max)
    n_test = {sp: int(verified[(verified.species == sp) & verified.fold.isin(f)].shape[0])
              for sp, f in elig.items()}
    focal = sorted(sp for sp, f in elig.items()
                   if n_test[sp] >= args.min_test and isinstance(bn_col.get(sp), str))
    scalers = {f: StandardScaler().fit(X[(clips["fold"] != f).to_numpy()]) for f in folds}
    fold_arr, species_arr = clips["fold"].to_numpy(), clips["species"].to_numpy()

    # ---- guide ----
    drop = frozenset()
    if args.curated != "none":
        cur = pd.read_csv(ROOT / "curation.csv")
        hit = cur["reason"].fillna("").str.split("+").map(lambda r: bool(set(r) & set(args.rules)))
        drop = frozenset(cur.loc[hit, "file"])
    seg = guide_segments(Path(args.embeddings), args.selection,
                         drop if args.curated == "all" else frozenset())
    rejected = seg["file"].isin(drop).to_numpy()
    GX = seg.attrs["X"]
    g_label = seg["label"].to_numpy()
    covered = [sp for sp in focal if (g_label == bn_col[sp]).any()]
    print(f"split={args.split} selection={args.selection} curated={args.curated}: {len(focal)} focal species, "
          f"{len(covered)} with guide files; guide segments {len(seg):,}")
    print("  without guide:", sorted(set(focal) - set(covered)))

    raw, t0 = [], time.time()
    for sp in covered:
        test_m = np.isin(fold_arr, elig[sp])
        test_rows = np.flatnonzero(test_m)
        y_test = (species_arr[test_m] == sp).astype(int)
        g_pos = np.flatnonzero((g_label == bn_col[sp]) & ~rejected)
        g_neg = np.flatnonzero(g_label != bn_col[sp])
        variants = {"local": (False, False), "+guide": (True, False), "+guide±": (True, True)}
        for k in [0] + args.ks:
            for seed in range(args.seeds if k else 1):
                rng = np.random.default_rng(seed * 1000 + k)
                draws = {}
                for f in elig[sp]:          # same draw order as learning_curve.py
                    tr = fold_arr != f
                    pool = np.flatnonzero(tr & (species_arr == sp))
                    draws[f] = rng.choice(pool, size=k, replace=False) if k else pool[:0]
                for vname, (use_pos, use_neg) in variants.items():
                    if k == 0 and not use_pos:
                        continue
                    scores = np.zeros(test_m.sum())
                    for f in elig[sp]:
                        tr = fold_arr != f
                        neg = np.flatnonzero(tr & (species_arr != sp))
                        sc_f = scalers[f]
                        # same row order as learning_curve.py: chosen positives, then negatives
                        parts = [sc_f.transform(X[np.concatenate([draws[f], neg])])]
                        y = [np.ones(k), np.zeros(len(neg))]
                        if use_pos:
                            parts.append(sc_f.transform(GX[g_pos])); y.append(np.ones(len(g_pos)))
                        if use_neg:
                            parts.append(sc_f.transform(GX[g_neg])); y.append(np.zeros(len(g_neg)))
                        model = LogisticRegression(class_weight="balanced", max_iter=2000)
                        model.fit(np.vstack(parts), np.concatenate(y))
                        te = fold_arr[test_rows] == f
                        scores[te] = model.predict_proba(sc_f.transform(X[test_rows[te]]))[:, 1]
                    raw.append({"species": sp, "variant": vname, "k": k, "seed": seed,
                                "ap": average_precision_score(y_test, scores),
                                "n_guide": len(g_pos), "n_test_pos": int(y_test.sum())})
        r = pd.DataFrame([x for x in raw if x["species"] == sp])
        msg = r.groupby(["variant", "k"])["ap"].mean().unstack().round(2)
        print(f"  {sp:<28s} guide {len(g_pos):>2d}  k=0 +guide {msg.loc['+guide', 0]:.2f}  "
              f"k=8 local {msg.loc['local', 8]:.2f} +guide {msg.loc['+guide', 8]:.2f} "
              f"+guide± {msg.loc['+guide±', 8]:.2f}  ({time.time() - t0:.0f} s)", flush=True)

    raw = pd.DataFrame(raw)
    out = ROOT / "results" / f"curve-{args.split}-{args.selection}{'' if args.curated == 'none' else '-curated-' + args.curated}{'' if len(args.rules) == 3 else '-' + '-'.join(sorted(args.rules))}{'-' + args.tag if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "raw.csv", index=False)

    # check: `local` must equal learning_curve.py's per-species APs on the same species
    ref = pd.read_csv(BENCH_RESULTS / f"curve-{args.split}" / "raw.csv")
    mine = raw[raw.variant == "local"].merge(ref, on=["species", "k", "seed"], suffixes=("", "_ref"))
    gap = float((mine["ap"] - mine["ap_ref"]).abs().max())
    print(f"reproduces learning_curve.py: max |AP diff| = {gap:.2e} over {len(mine)} rows")
    if gap > 1e-9:
        sys.exit("local variant does not reproduce the benchmark; refusing to report")

    bn = ref.drop_duplicates("species").set_index("species")["birdnet_ap"]
    bn_macro = float(bn[covered].mean())
    macro = raw.groupby(["variant", "k", "seed"])["ap"].mean().reset_index()
    curve = (macro.groupby(["variant", "k"])["ap"].agg(["mean", "std"]).fillna(0)
             .reset_index().rename(columns={"mean": "macro_ap", "std": "sd"}))
    curve.to_csv(out / "curve.csv", index=False)

    # paired difference vs local, per species, averaged over seeds
    per = raw.groupby(["species", "variant", "k"])["ap"].mean().unstack("variant")
    per["birdnet_ap"] = bn.reindex(per.index.get_level_values("species")).to_numpy()
    per.round(3).to_csv(out / "per_species.csv")
    paired = {}
    for v in ["+guide", "+guide±"]:
        d = (per[v] - per["local"]).dropna().groupby("k")
        paired[v] = {int(k): {"mean": float(s.mean()), "better": int((s > 0).sum()),
                              "worse": int((s < 0).sum())} for k, s in d}
    wide = curve.pivot(index="k", columns="variant", values="macro_ap").round(3)
    print(f"\nfactory BirdNET on these {len(covered)} species: macro AP {bn_macro:.3f}")
    print(wide.to_string())
    print("paired AP difference vs local (species better/worse):",
          json.dumps(paired, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style = {"local": ("#1f6f8b", "o-"), "+guide": ("#c08a1e", "s-"), "+guide±": ("#5b8a3a", "^-")}
    xs = {k: (k if k else 0.5) for k in [0] + args.ks}
    for v, (col, mk) in style.items():
        c = curve[curve.variant == v]
        x = [xs[k] for k in c.k]
        ax.plot(x, c.macro_ap, mk, color=col, label={
            "local": "Local positives only",
            "+guide": "+ guide positives",
            "+guide±": "+ guide positives and negatives"}[v])
        ax.fill_between(x, c.macro_ap - c.sd, c.macro_ap + c.sd, color=col, alpha=0.15, lw=0)
    ax.axhline(bn_macro, ls="--", color="#b5452c", label="Factory BirdNET V2.4")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(xs.values()), [str(k) for k in xs])
    ax.set_xlabel("Local training positives per species (k)")
    ax.set_ylabel(f"Macro average precision ({len(covered)} species)")
    ax.set_ylim(0, 1)
    held = "one recorder held out" if args.split == "recorder" else "10-day blocks held out"
    ax.set_title(f"NatureCube SBP 2023 + Waorani guide ({held}, {args.selection} segment{'' if args.curated == 'none' else ', curated: ' + args.curated})",
                 fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curve.png", dpi=150)

    (out / "summary.json").write_text(json.dumps({
        "split": args.split, "selection": args.selection, "ks": [0] + args.ks,
        "seeds": args.seeds, "n_species": len(covered), "species": covered,
        "excluded_no_guide": sorted(set(focal) - set(covered)),
        "birdnet_macro_ap": bn_macro, "curve": curve.to_dict(orient="records"),
        "paired_vs_local": paired, "reproduction_max_abs_diff": gap,
    }, indent=2))
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
