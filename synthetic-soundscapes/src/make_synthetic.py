#!/usr/bin/env python3
"""Build synthetic soundscape clips with known labels and score them with BirdNET.

Each synthetic clip is 5 s at 48 kHz: one or more human-reviewed NatureCube
clips (the signal, with known species) mixed into real Tiputini background
from the LIFEPLAN sample (the noise). Four operations, as discussed with the
tutor on 16 Nov 2026:

    noise     add forest background at a controlled SNR (dB, RMS-based)
    overlap   mix 2 or 3 clips of different species (multi-label)
    waveform  low-pass filter the call (distance / canopy attenuation)
    crop      keep only the loudest 2.5 s of the call, at a random position

Three sets, written to results/synthetic/:

    test.npz      every annotated clip x every test condition, noise from
                  TEST_NOISE recorders only
    noise.npz     background-only clips from TEST_NOISE (negatives for all)
    trainnoise.npz background-only clips from TRAIN_NOISE (negatives for the
                  validation set that fixes the thresholds)
    trainaug.npz  3 augmented copies of every annotated clip, noise from
                  TRAIN_NOISE recorders, random SNR in [-10, +10] dB and, with
                  probability 0.3 each, low-pass (2-6 kHz) and crop

Every set stores the recipe (source clips, noise segment, operation, SNR), the
labels, BirdNET V2.4 scores for the focal species, and the 1024-d embedding.

Noise selection: 5 s segments of the 576 LIFEPLAN clips where BirdNET gives
none of the focal species a confidence >= 0.1 in any overlapping window. This
uses BirdNET to clean the noise, so BirdNET's false positives on background are
slightly underestimated; the threshold is low to keep that effect small.

Usage:
    python src/make_synthetic.py              # ~25 min on the M-series Mac
    python src/make_synthetic.py --limit 30   # smoke test
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import soundfile as sf

from common import (HUB, N, RESULTS, SR, TEST_NOISE, TRAIN_NOISE, annotated_clips, at_snr,
                    focal_table, load_noise, load_signal, loudest_segment, lowpass,
                    make_birdnet, unclip)

NOISE_SNR = 5.0           # background level for the non-SNR conditions
TEST_CONDITIONS = (
    ["clean"]
    + [f"snr{s:+d}" for s in (10, 5, 0, -5, -10, -15)]
    + ["overlap2", "overlap3", "lowpass4k", "lowpass2k", "crop"]
)
N_AUG = 3


def noise_pool(focal: list[str], max_conf: float) -> pd.DataFrame:
    clips = pd.read_csv(HUB / "out" / "birdnet" / "clips.csv")
    clips = clips[clips["status"] == "ok"].drop_duplicates("record_id")
    det = pd.read_csv(HUB / "out" / "birdnet" / "detections.csv")
    det = det[det["scientific_name"].isin(focal) & (det["confidence"] >= max_conf)]
    bad = set()
    for r in det.itertuples():
        for seg in range(int(r.start_s // 5), int((r.end_s - 1e-6) // 5) + 1):
            bad.add((r.record_id, seg))
    rows = []
    for c in clips.itertuples():
        for seg in range(int(c.duration_s // 5)):
            if (c.record_id, seg) not in bad:
                rows.append({"record_id": c.record_id, "site_id": c.site_id,
                             "path": c.local_path, "seg": seg,
                             "hour": pd.Timestamp(c.event_time).hour})
    pool = pd.DataFrame(rows)
    print(f"noise pool: {len(pool):,} segments of 5 s "
          f"({len(bad):,} dropped for a focal detection >= {max_conf})")
    return pool


def render(recipe: dict, clips: pd.DataFrame) -> np.ndarray:
    src = [load_signal(clips.at[i, "path"]) for i in recipe["sources"]]
    op = recipe["op"]
    if op == "noise_only":
        return unclip(load_noise(recipe["noise_path"], recipe["noise_seg"]))
    x = src[0].copy()
    if op == "overlap":
        for s in src[1:]:                      # every partner at 0 dB against the source
            x = x + at_snr(src[0], s, 0.0)
    elif op == "lowpass":
        x = lowpass(x, recipe["cutoff"])
    elif op == "crop":
        seg = loudest_segment(x, recipe["crop_s"])
        x = np.zeros(N, dtype=np.float32)
        x[recipe["crop_at"]:recipe["crop_at"] + len(seg)] = seg
        # SNR is measured against the call, not against the zero padding
        n = load_noise(recipe["noise_path"], recipe["noise_seg"])
        return unclip(x + at_snr(seg, n, recipe["snr"]))
    if recipe["snr"] is None:
        return unclip(x)
    n = load_noise(recipe["noise_path"], recipe["noise_seg"])
    return unclip(x + at_snr(x, n, recipe["snr"]))


def test_recipes(clips: pd.DataFrame, pool: pd.DataFrame, rng) -> list[dict]:
    test_pool = pool[pool["site_id"].isin(TEST_NOISE)].reset_index(drop=True)
    verified = clips[clips["status"] == "verified"]
    out = []
    for i, c in clips.iterrows():
        partners = verified[(verified["fold"] == c["fold"]) & (verified.index != i)]
        for cond in TEST_CONDITIONS:
            nz = test_pool.iloc[rng.integers(len(test_pool))]
            r = {"set": "test", "condition": cond, "fold": c["fold"], "sources": [i],
                 "op": "noise", "snr": NOISE_SNR, "cutoff": None, "crop_s": None,
                 "crop_at": None, "noise_path": nz["path"], "noise_seg": int(nz["seg"]),
                 "noise_site": nz["site_id"]}
            if cond == "clean":
                r.update(op="clean", snr=None, noise_path=None, noise_seg=-1, noise_site=None)
            elif cond.startswith("snr"):
                r["snr"] = float(cond[3:])
            elif cond.startswith("overlap"):
                taken = {c["species"]}
                for _ in range(int(cond[-1]) - 1):
                    cand = partners[~partners["species"].isin(taken)]
                    if cand.empty:                 # only in --limit smoke tests
                        break
                    j =int(cand.index[rng.integers(len(cand))])
                    r["sources"].append(j)
                    taken.add(clips.at[j, "species"])
                r["op"] = "overlap"
            elif cond.startswith("lowpass"):
                r.update(op="lowpass", cutoff=float(cond[7:-1]) * 1000)
            elif cond == "crop":
                r.update(op="crop", crop_s=2.5, crop_at=int(rng.integers(0, N - int(2.5 * SR))))
            out.append(r)
    return out


def noise_recipes(pool: pd.DataFrame, folds: list[str], rng, sites=TEST_NOISE,
                  name: str = "noise") -> list[dict]:
    test_pool = pool[pool["site_id"].isin(sites)].reset_index(drop=True)
    return [{"set": name, "condition": "noise_only", "fold": folds[rng.integers(len(folds))],
             "sources": [], "op": "noise_only", "snr": None, "cutoff": None, "crop_s": None,
             "crop_at": None, "noise_path": r.path, "noise_seg": int(r.seg),
             "noise_site": r.site_id} for r in test_pool.itertuples()]


def aug_recipes(clips: pd.DataFrame, pool: pd.DataFrame, rng) -> list[dict]:
    train_pool = pool[pool["site_id"].isin(TRAIN_NOISE)].reset_index(drop=True)
    out = []
    for i, c in clips.iterrows():
        for a in range(N_AUG):
            nz = train_pool.iloc[rng.integers(len(train_pool))]
            r = {"set": "trainaug", "condition": f"aug{a}", "fold": c["fold"], "sources": [i],
                 "op": "noise", "snr": float(rng.uniform(-10, 10)), "cutoff": None,
                 "crop_s": None, "crop_at": None, "noise_path": nz["path"],
                 "noise_seg": int(nz["seg"]), "noise_site": nz["site_id"]}
            u = rng.random()
            if u < 0.3:
                r.update(op="lowpass", cutoff=float(rng.uniform(2000, 6000)))
            elif u < 0.6:
                r.update(op="crop", crop_s=2.5, crop_at=int(rng.integers(0, N - int(2.5 * SR))))
            out.append(r)
    return out


def labels_of(recipe: dict, clips: pd.DataFrame) -> str:
    sp = [clips.at[i, "species"] for i in recipe["sources"]]
    return "|".join(sorted({s for s in sp if isinstance(s, str)}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="source clips (smoke test)")
    ap.add_argument("--noise-max-conf", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--examples", type=int, default=3, help="WAVs per condition to keep")
    ap.add_argument("--sets", nargs="+", default=None,
                    help="only these sets (test noise trainaug trainnoise); recipes are drawn "
                         "for all of them so the seed gives the same clips either way")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    clips = annotated_clips()
    if args.limit:
        clips = clips.groupby("fold").head(max(1, args.limit // 6)).reset_index(drop=True)
    focal = focal_table()
    pool = noise_pool(focal["species"].tolist(), args.noise_max_conf)
    folds = sorted(clips["fold"].unique())

    sets = {"test": test_recipes(clips, pool, rng),
            "noise": noise_recipes(pool, folds, rng),
            "trainaug": aug_recipes(clips, pool, rng),
            "trainnoise": noise_recipes(pool, folds, rng, TRAIN_NOISE, "trainnoise")}
    if args.limit:
        sets["noise"] = sets["noise"][:args.limit]
        sets["trainnoise"] = sets["trainnoise"][:args.limit]
    if args.sets:
        sets = {k: v for k, v in sets.items() if k in args.sets}

    infer, labels = make_birdnet()
    lab_pos = {l: i for i, l in enumerate(labels)}
    focal_cols = [lab_pos[l] for l in focal["birdnet_label"]]
    out_dir = RESULTS / "synthetic"
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)

    total = sum(len(v) for v in sets.values())
    print(f"{total:,} synthetic clips to render and score "
          f"({', '.join(f'{k}: {len(v):,}' for k, v in sets.items())})", flush=True)
    t0, done, kept = time.time(), 0, {}
    for name, recipes in sets.items():
        S = np.zeros((len(recipes), len(focal_cols)), dtype=np.float32)
        E = np.zeros((len(recipes), 1024), dtype=np.float16)
        for j, r in enumerate(recipes):
            y = render(r, clips)
            s, e = infer(y)
            S[j], E[j] = s[focal_cols], e
            key = r["condition"]
            if kept.get(key, 0) < args.examples and r["sources"] and \
                    clips.at[r["sources"][0], "species"] in set(focal["species"]):
                kept[key] = kept.get(key, 0) + 1
                sf.write(out_dir / "examples" / f"{key}_{kept[key]}.wav", y, SR)
            done += 1
            if done % 500 == 0 or done == total:
                el = time.time() - t0
                print(f"  {done:,}/{total:,}  {el / done * 1000:.0f} ms/clip  "
                      f"ETA {(total - done) * el / done / 60:.0f} min", flush=True)
        meta = pd.DataFrame(recipes)
        meta["labels"] = [labels_of(r, clips) for r in recipes]
        meta["source_ids"] = ["|".join(clips.loc[r["sources"], "clip_id"]) for r in recipes]
        meta["sources"] = meta["sources"].map(lambda s: "|".join(map(str, s)))
        meta.to_csv(out_dir / f"{name}.csv", index=False)
        np.savez_compressed(out_dir / f"{name}.npz", S=S, E=E,
                            focal=np.array(focal["species"].tolist()))
    (out_dir / f"run_config_{'-'.join(sets)}.json").write_text(json.dumps({
        "seed": args.seed, "limit": args.limit, "test_conditions": TEST_CONDITIONS,
        "noise_snr_for_other_conditions_db": NOISE_SNR, "n_aug": N_AUG,
        "test_noise": TEST_NOISE, "train_noise": TRAIN_NOISE,
        "noise_max_focal_conf": args.noise_max_conf, "n_noise_pool": int(len(pool)),
        "n_source_clips": int(len(clips)), "seconds": round(time.time() - t0),
    }, indent=2))
    print(f"-> {out_dir}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
