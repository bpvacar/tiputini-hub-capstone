#!/usr/bin/env python3
"""Evaluate factory BirdNET vs the local classifier on the synthetic soundscapes.

Three models per focal species, all scored on the same synthetic test clips:

    birdnet      factory BirdNET V2.4, its own sigmoid for the species
    local        logistic regression on frozen BirdNET embeddings, trained on the
                 clean NatureCube clips (exactly the benchmark of 30 Sep 2026)
    local+aug    the same, plus the 3 augmented copies of every training clip
                 (forest noise from the TRAIN_NOISE recorders). The augmented
                 copies of the k positives do not count as extra positives: k is
                 the number of distinct annotated calls.

Design (same as ../naturecube-benchmark): hold-out by recorder E1-E6; a species
is evaluated only on the folds where it has >= 8 training positives and >= 1 test
positive; the k positives are drawn with the benchmark's RNG, so `local` on the
`clean` condition without background clips reproduces the benchmark.

Test set of a condition = the synthetic clips of that condition built from the
held-out recorder, plus the background-only clips assigned to that fold (noise
from TEST_NOISE recorders, never seen in training or validation).

Part 1, threshold-free: average precision per species and condition, k = 1..8,
10 seeds.

Part 2, the comparison rule of the E2 (k = 8, 5 seeds): per species and model,
the threshold is the lowest one with precision >= P* = 0.9 on a validation set
that never touches the test recorder or the test noise: the training recorders'
clean clips, their augmented copies and the TRAIN_NOISE background clips. The
local model's validation scores are out-of-fold (5 folds grouped by source clip).
That threshold is applied unchanged to every test condition, so the experiment
also shows what happens when the acoustic conditions change after deployment.

Part 3, propagation to the indicator: each (held-out recorder, condition) is one
synthetic deployment. Relative vocal activity A_i = fraction of its clips with
species i, and observed richness R = number of focal species detected at least
once, computed from the ground truth and from each model's thresholded output.

Outputs in results/eval/.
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

from common import RESULTS, annotated_clips, focal_table
from data import eligible_folds

P_STAR = 0.9
N_INNER = 5
SYN = RESULTS / "synthetic"
OUT = RESULTS / "eval"


def load_set(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    meta = pd.read_csv(SYN / f"{name}.csv", keep_default_na=False)
    d = np.load(SYN / f"{name}.npz")
    return meta, d["S"], d["E"].astype(np.float32), list(d["focal"])


def label_matrix(meta: pd.DataFrame, focal: list[str]) -> np.ndarray:
    sets = [set(s.split("|")) if s else set() for s in meta["labels"]]
    return np.array([[sp in s for sp in focal] for s in sets], dtype=bool)


def threshold_at(y: np.ndarray, s: np.ndarray, p_star: float) -> float:
    """Lowest score t with precision(score >= t) >= p_star; inf if none reaches it."""
    if y.sum() == 0:
        return np.inf
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    # only cut where the score changes, so ties fall on the same side
    last = np.r_[ss[1:] != ss[:-1], True]
    ok = np.flatnonzero((prec >= p_star) & last)
    return float(ss[ok[-1]]) if len(ok) else np.inf


def fit(X, y, seed=0):
    m = LogisticRegression(class_weight="balanced", max_iter=2000)
    m.fit(X, y)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rule-seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    k_max = max(args.ks)
    t0 = time.time()

    clips = annotated_clips()
    folds = sorted(clips["fold"].unique())
    test, S_te, E_te, focal = load_set("test")
    noise, S_no, E_no, _ = load_set("noise")
    aug, S_au, E_au, _ = load_set("trainaug")
    tnoise, S_tn, E_tn, _ = load_set("trainnoise")
    assert focal == focal_table()["species"].tolist()

    # clean embeddings of the source clips = the "clean" test condition
    clean = test[test["condition"] == "clean"]
    src = clean["sources"].astype(int).to_numpy()
    assert (np.sort(src) == np.arange(len(clips))).all()
    X = np.zeros((len(clips), 1024), np.float32)
    X[src] = E_te[clean.index]
    S_clean = np.zeros((len(clips), len(focal)), np.float32)
    S_clean[src] = S_te[clean.index]
    aug_src = aug["sources"].astype(int).to_numpy()

    species_arr = clips["species"].to_numpy()
    fold_arr = clips["fold"].to_numpy()
    verified = clips[clips["status"] == "verified"]
    elig = eligible_folds(verified, folds, k_max)
    focal_eval = [sp for sp in focal if elig.get(sp)]
    print(f"{len(clips):,} source clips, {len(focal_eval)} focal species, folds {folds}")

    # test pool: synthetic clips + background clips, with fold and condition
    pool = pd.concat([test[["condition", "fold"]], noise[["condition", "fold"]]],
                     ignore_index=True)
    E_pool = np.vstack([E_te, E_no])
    S_pool = np.vstack([S_te, S_no])
    Y_pool = np.vstack([label_matrix(test, focal), label_matrix(noise, focal)])
    conditions = [c for c in test["condition"].unique()]
    is_bg = (pool["condition"] == "noise_only").to_numpy()
    pool_fold = pool["fold"].to_numpy()
    pool_cond = pool["condition"].to_numpy()

    # validation pool (training side only): clean clips, augmented copies, train noise
    Y_aug = label_matrix(aug, focal)
    Y_tn = label_matrix(tnoise, focal)

    def train_rows(sp, f, k, rng, exclude=()):
        tr = (fold_arr != f) & ~np.isin(fold_arr, exclude)
        pos_pool = np.flatnonzero(tr & (species_arr == sp))
        kk = min(k, len(pos_pool))
        chosen = rng.choice(pos_pool, size=kk, replace=False) if kk else np.array([], int)
        neg = np.flatnonzero(tr & (species_arr != sp))
        return np.concatenate([chosen, neg]), np.r_[np.ones(kk), np.zeros(len(neg))], tr

    def design(idx, y, variant):
        if variant == "local":
            return X[idx], y
        m = np.isin(aug_src, idx)
        lab = dict(zip(idx, y))
        y_a = np.array([lab[s] for s in aug_src[m]])
        return np.vstack([X[idx], E_au[m]]), np.r_[y, y_a]

    # ---- Part 1: AP per species, condition, model, k, seed --------------------
    def part1(sp, k, seed):
        j = focal.index(sp)
        rng = np.random.default_rng(seed * 1000 + k)       # the benchmark's draws
        rows = []
        scores = {v: np.full(len(pool), np.nan) for v in ("local", "local+aug")}
        for f in elig[sp]:
            idx, y, tr = train_rows(sp, f, k, rng)
            te = pool_fold == f
            for v in scores:
                Xd, yd = design(idx, y, v)
                base = X[tr] if v == "local" else np.vstack([X[tr], E_au[np.isin(aug_src, np.flatnonzero(tr))]])
                sc = StandardScaler().fit(base)
                m = fit(sc.transform(Xd), yd)
                scores[v][te] = m.predict_proba(sc.transform(E_pool[te]))[:, 1]
        in_f = np.isin(pool_fold, elig[sp])
        for c in conditions + ["clean_nobg"]:
            sel = in_f & ((pool_cond == c) | is_bg) if c != "clean_nobg" else in_f & (pool_cond == "clean")
            y = Y_pool[sel, j]
            for v, s in scores.items():
                rows.append({"species": sp, "condition": c, "model": v, "k": k, "seed": seed,
                             "ap": average_precision_score(y, s[sel]), "n_pos": int(y.sum()),
                             "n": int(sel.sum())})
        return rows

    jobs = [(sp, k, s) for sp in focal_eval for k in args.ks for s in range(args.seeds)]
    print(f"part 1: {len(jobs)} jobs", flush=True)
    res = Parallel(n_jobs=args.jobs, backend="threading")(delayed(part1)(*j) for j in jobs)
    ap_rows = [r for rr in res for r in rr]
    # factory BirdNET: one value per species and condition
    for sp in focal_eval:
        j = focal.index(sp)
        in_f = np.isin(pool_fold, elig[sp])
        for c in conditions + ["clean_nobg"]:
            sel = in_f & ((pool_cond == c) | is_bg) if c != "clean_nobg" else in_f & (pool_cond == "clean")
            ap_rows.append({"species": sp, "condition": c, "model": "birdnet", "k": 0, "seed": 0,
                            "ap": average_precision_score(Y_pool[sel, j], S_pool[sel, j]),
                            "n_pos": int(Y_pool[sel, j].sum()), "n": int(sel.sum())})
    ap_df = pd.DataFrame(ap_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    ap_df.to_csv(OUT / "ap_raw.csv", index=False)
    print(f"part 1 done ({time.time() - t0:.0f} s)", flush=True)

    # ---- Part 2: thresholds at P* on validation, recall/precision on test -----
    def part2(sp, seed):
        j = focal.index(sp)
        k = k_max
        out = {}
        for f in elig[sp]:
            rng = np.random.default_rng(seed * 1000 + k)
            tr_folds = [g for g in folds if g != f]
            # validation rows of the training recorders
            v_clean = np.flatnonzero(fold_arr != f)
            v_aug = np.flatnonzero(np.isin(aug["fold"].to_numpy(), tr_folds))
            v_tn = np.flatnonzero(np.isin(tnoise["fold"].to_numpy(), tr_folds))
            yv = np.r_[species_arr[v_clean] == sp, Y_aug[v_aug, j], Y_tn[v_tn, j]]
            thr = {"birdnet": threshold_at(yv, np.r_[S_clean[v_clean, j], S_au[v_aug, j],
                                                     S_tn[v_tn, j]], P_STAR)}
            for v in ("local", "local+aug"):
                # out-of-fold validation scores: 5 folds grouped by source clip inside
                # the training recorders (an augmented copy stays with its source).
                # Leaving one more recorder out is not possible here: most species
                # have their positives in one or two recorders.
                g_rng = np.random.default_rng(seed * 7919 + folds.index(f))
                grp = np.full(len(clips), -1)
                is_pos = species_arr[v_clean] == sp
                for part in (v_clean[is_pos], v_clean[~is_pos]):
                    perm = g_rng.permutation(part)
                    grp[perm] = np.arange(len(perm)) % N_INNER
                g_of = np.r_[grp[v_clean], grp[aug_src[v_aug]],
                             g_rng.integers(0, N_INNER, len(v_tn))]
                sv = np.full(len(yv), np.nan)
                Ev = np.vstack([X[v_clean], E_au[v_aug], E_tn[v_tn]])
                for g in range(N_INNER):
                    tr_in = (fold_arr != f) & (grp != g) & (grp >= 0)
                    pos_pool = np.flatnonzero(tr_in & (species_arr == sp))
                    kk = min(k, len(pos_pool))
                    if kk == 0:
                        continue
                    chosen = g_rng.choice(pos_pool, size=kk, replace=False)
                    neg = np.flatnonzero(tr_in & (species_arr != sp))
                    Xd, yd = design(np.r_[chosen, neg], np.r_[np.ones(kk), np.zeros(len(neg))], v)
                    sc = StandardScaler().fit(Xd)
                    m = fit(sc.transform(Xd), yd)
                    sv[g_of == g] = m.predict_proba(sc.transform(Ev[g_of == g]))[:, 1]
                ok = ~np.isnan(sv)
                thr[v] = threshold_at(yv[ok], sv[ok], P_STAR)
            # final models on every training recorder, scored on the test fold
            idx, y, tr = train_rows(sp, f, k, rng)
            te = pool_fold == f
            sc_f = {"birdnet": S_pool[te, j]}
            for v in ("local", "local+aug"):
                Xd, yd = design(idx, y, v)
                base = X[tr] if v == "local" else np.vstack([X[tr], E_au[np.isin(aug_src, np.flatnonzero(tr))]])
                sc = StandardScaler().fit(base)
                sc_f[v] = fit(sc.transform(Xd), yd).predict_proba(sc.transform(E_pool[te]))[:, 1]
            out[f] = {"thr": thr, "pred": {m_: sc_f[m_] >= thr[m_] for m_ in sc_f},
                      "rows": np.flatnonzero(te)}
        return sp, seed, out

    jobs2 = [(sp, s) for sp in focal_eval for s in range(args.rule_seeds)]
    print(f"part 2: {len(jobs2)} jobs", flush=True)
    res2 = Parallel(n_jobs=args.jobs, backend="threading")(delayed(part2)(*j) for j in jobs2)
    models = ("birdnet", "local", "local+aug")
    rule_rows, thr_rows = [], []
    # prediction matrix per seed: rows of the pool x focal species (NaN = not evaluated)
    P = {(m, s): np.full((len(pool), len(focal)), np.nan) for m in models
         for s in range(args.rule_seeds)}
    for sp, seed, out in res2:
        j = focal.index(sp)
        for f, o in out.items():
            thr_rows.append({"species": sp, "seed": seed, "fold": f, **{f"thr_{m}": o["thr"][m] for m in models}})
            for m in models:
                P[(m, seed)][o["rows"], j] = o["pred"][m]
    for sp in focal_eval:
        j = focal.index(sp)
        in_f = np.isin(pool_fold, elig[sp])
        for c in conditions:
            sel = in_f & ((pool_cond == c) | is_bg)
            y = Y_pool[sel, j]
            for m in models:
                for s in range(args.rule_seeds):
                    pr = P[(m, s)][sel, j].astype(bool)
                    tp = int((pr & y).sum())
                    rule_rows.append({"species": sp, "condition": c, "model": m, "seed": s,
                                      "recall": tp / max(1, y.sum()),
                                      "precision": tp / pr.sum() if pr.sum() else np.nan,
                                      "n_pos": int(y.sum()), "n_pred": int(pr.sum())})
    rule = pd.DataFrame(rule_rows)
    rule.to_csv(OUT / "rule_raw.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(OUT / "thresholds.csv", index=False)

    # bootstrap of the macro recall difference (local+aug - birdnet and local - birdnet).
    # Unit = the source recording: the 30-min NatureCube WAV that a positive clip was cut
    # from. Several clips can come from one WAV, and in the overlap conditions one source
    # clip is a positive in more than one synthetic clip, so resampling clips would treat
    # dependent rows as independent. Each draw resamples the WAVs of the condition with
    # replacement and weights every positive by the number of times its WAV was drawn;
    # a species with no drawn WAV is left out of that draw's macro mean.
    # The clip-level interval of the E3 report is kept as diff_lo_clip/diff_hi_clip.
    wav_arr = clips["wav_name"].to_numpy()
    src_lists = ([[int(s) for s in v.split("|")] for v in test["sources"].astype(str)]
                 + [[] for _ in range(len(noise))])

    def pos_wav(row: int, sp: str) -> str:
        for s in src_lists[row]:
            if species_arr[s] == sp:
                return wav_arr[s]
        raise ValueError(f"pool row {row} is labelled {sp} but has no source of it")

    rng_clip = np.random.default_rng(0)     # same stream as the E3 run
    rng = np.random.default_rng(1)
    boot_rows = []
    hit = {m: np.mean([P[(m, s)] for s in range(args.rule_seeds)], axis=0) for m in models}
    for c in conditions:
        pos_sets = []
        for sp in focal_eval:
            j = focal.index(sp)
            sel = np.flatnonzero(np.isin(pool_fold, elig[sp]) & ((pool_cond == c) | is_bg))
            pos = sel[Y_pool[sel, j]]
            pos_sets.append((j, pos, np.array([pos_wav(r, sp) for r in pos])))
        wavs = np.unique(np.concatenate([w for _, _, w in pos_sets]))
        w_idx = [np.searchsorted(wavs, w) for _, _, w in pos_sets]
        for m in ("local", "local+aug"):
            d_sp = [hit[m][pos, j] - hit["birdnet"][pos, j] for j, pos, _ in pos_sets]
            clip_diffs = [np.mean([rng_clip.choice(d, size=len(d)).mean() for d in d_sp])
                          for _ in range(args.boot)]
            diffs = np.empty(args.boot)
            for b in range(args.boot):
                cnt = np.bincount(rng.integers(0, len(wavs), len(wavs)), minlength=len(wavs))
                per_sp = [(cnt[wi] * d).sum() / cnt[wi].sum()
                          for d, wi in zip(d_sp, w_idx) if cnt[wi].sum()]
                diffs[b] = np.mean(per_sp)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            lo_c, hi_c = np.percentile(clip_diffs, [2.5, 97.5])
            boot_rows.append({"condition": c, "model": m, "diff": float(np.mean([d.mean() for d in d_sp])),
                              "diff_lo": lo, "diff_hi": hi, "n_wavs": len(wavs),
                              "diff_lo_clip": lo_c, "diff_hi_clip": hi_c})
    boot = pd.DataFrame(boot_rows)
    print(f"part 2 done ({time.time() - t0:.0f} s)", flush=True)

    # ---- Part 3: the indicator per synthetic deployment ----------------------
    ind_rows = []
    for f in folds:
        sps = [sp for sp in focal_eval if f in elig[sp]]
        if not sps:
            continue
        js = [focal.index(sp) for sp in sps]
        for c in conditions:
            sel = (pool_fold == f) & ((pool_cond == c) | is_bg)
            y = Y_pool[np.ix_(sel, js)]
            a_true = y.mean(axis=0)
            for m in models:
                for s in range(args.rule_seeds):
                    pr = P[(m, s)][np.ix_(sel, js)].astype(bool)
                    a_hat = pr.mean(axis=0)
                    for sp, at, ah, npred, fp in zip(sps, a_true, a_hat, pr.sum(0), (pr & ~y).sum(0)):
                        ind_rows.append({"fold": f, "condition": c, "model": m, "seed": s,
                                         "species": sp, "a_true": at, "a_hat": ah,
                                         "detected": bool(npred > 0), "present": bool(at > 0),
                                         "n_pred": int(npred), "false_pos": int(fp),
                                         "n_clips": int(sel.sum())})
    ind = pd.DataFrame(ind_rows)
    ind.to_csv(OUT / "indicator_raw.csv", index=False)

    # ---- summaries ----------------------------------------------------------
    ap_macro = (ap_df.groupby(["condition", "model", "k", "seed"])["ap"].mean()
                .groupby(["condition", "model", "k"]).agg(["mean", "std"]).reset_index())
    ap_macro.to_csv(OUT / "ap_macro.csv", index=False)
    rule_macro = (rule.groupby(["condition", "model", "seed"])[["recall", "precision"]].mean()
                  .groupby(["condition", "model"]).mean().reset_index())
    rule_macro = rule_macro.merge(boot, on=["condition", "model"], how="left")
    rule_macro.to_csv(OUT / "rule_macro.csv", index=False)
    g = ind.groupby(["condition", "model", "seed", "fold"])
    dep = g.apply(lambda d: pd.Series({
        "richness_true": int(d["present"].sum()),
        "richness_hat": int(d["detected"].sum()),
        "activity_mae_pp": 100 * float(np.abs(d["a_hat"] - d["a_true"]).mean()),
        "activity_ratio_median": float(np.median(d["a_hat"] / d["a_true"].where(d["a_true"] > 0))),
        "false_pos_share": float(d["false_pos"].sum() / max(1, d["n_pred"].sum())),
    }), include_groups=False).reset_index()
    ind_sum = dep.groupby(["condition", "model"]).agg(
        richness_true=("richness_true", "sum"), richness_hat=("richness_hat", "mean"),
        activity_mae_pp=("activity_mae_pp", "mean"),
        activity_ratio_median=("activity_ratio_median", "mean"),
        false_pos_share=("false_pos_share", "mean")).reset_index()
    # richness_true summed over folds once per seed: divide by seeds
    ind_sum["richness_true"] = ind_sum["richness_true"] / args.rule_seeds
    ind_sum["richness_hat"] = dep.groupby(["condition", "model"])["richness_hat"].sum().values / args.rule_seeds
    ind_sum.to_csv(OUT / "indicator_summary.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps({
        "n_focal": len(focal_eval), "focal": focal_eval, "folds": folds, "ks": args.ks,
        "seeds": args.seeds, "rule_seeds": args.rule_seeds, "p_star": P_STAR,
        "conditions": conditions, "seconds": round(time.time() - t0),
    }, indent=2))
    pd.set_option("display.width", 200)
    k8 = ap_macro[(ap_macro["k"].isin([0, k_max]))].pivot(index="condition", columns="model", values="mean")
    print("\nmacro AP (k = 8 for local models):\n", k8.round(3))
    print("\nrule (P* = 0.9 on validation):\n", rule_macro.round(3).to_string(index=False))
    print("\nindicator:\n", ind_sum.round(3).to_string(index=False))
    print(f"-> {OUT}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
