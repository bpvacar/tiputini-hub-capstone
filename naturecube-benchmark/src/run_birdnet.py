#!/usr/bin/env python3
"""Run factory BirdNET (V2.4) over the NatureCube clips: scores and embeddings.

One pass of the TFLite interpreter per batch of windows gives both outputs,
because the pilot's `EmbeddingAnalyzer` keeps every tensor: the output layer
(6522 logits) and the layer before it (1024-d embedding).

Windowing. BirdNET reads 3 s; the clips are 5 s (Perch's window). Instead of
birdnetlib's default (0-3 s plus a zero-padded 3-5 s), each clip is read as
three full windows starting at 0, 1 and 2 s, so no window is padding.

    clip score     = max over windows of sigmoid(logit)   (as BirdNET reports)
    clip embedding = mean over windows

Audio loading and the sigmoid are birdnetlib's: `librosa.load(sr=48000,
mono=True, res_type="kaiser_fast")` and `1 / (1 + exp(-clip(x, -15, 15)))`.
No location or date filter: the score is the model's, for all 6522 classes.

Outputs in `results/birdnet/`:

    scores.npz       clip_id, labels, S (clips x 6522, float16, max over windows)
    embeddings.npz   clip_id, window_start, X (clips x windows x 1024), X_mean
    top5.csv         the five highest BirdNET labels per clip, for reading
    run_config.json

Usage:
    python src/run_birdnet.py
    python src/run_birdnet.py --limit 20 --check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import RESULTS, ROOT, load_clips  # noqa: E402

PILOT_SRC = Path(os.environ.get("BIRDNET_PILOT_SRC",
                                ROOT.parent / "birdnet-amazon-pilot" / "src"))
SR = 48000
WIN_S = 3.0
HOP_S = 1.0


def window_starts(duration: float) -> list[float]:
    """Full 3 s windows every second, the last one flush with the end of the clip."""
    if duration <= WIN_S:
        return [0.0]
    starts = list(np.arange(0.0, duration - WIN_S + 1e-6, HOP_S))
    if starts[-1] + WIN_S < duration - 1e-3:
        starts.append(duration - WIN_S)
    return [round(float(s), 3) for s in starts]


def windows(y: np.ndarray) -> tuple[np.ndarray, list[float]]:
    n = int(WIN_S * SR)
    starts = window_starts(len(y) / SR)
    out = np.zeros((len(starts), n), dtype=np.float32)
    for i, s in enumerate(starts):
        chunk = y[int(round(s * SR)):int(round(s * SR)) + n]
        out[i, :len(chunk)] = chunk
    return out, starts


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RESULTS / "birdnet"))
    ap.add_argument("--threads", type=int, default=8)
    # With preserve_all_tensors, big batches are slow (335 ms/window with 8 clips vs
    # 95 with 1) and allocate_tensors() on every call dominates. One clip per call and
    # a fixed shape: 67 ms/clip on the M-series Mac.
    ap.add_argument("--batch", type=int, default=1, help="clips per interpreter call")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true",
                    help="compare the first clip against birdnetlib's own predict()")
    ap.add_argument("--all-devices", action="store_true",
                    help="also the 49 clips from camera trap video audio")
    args = ap.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.insert(0, str(PILOT_SRC))
    import librosa  # noqa: E402
    from birdnet_backend import EmbeddingAnalyzer  # noqa: E402

    clips = load_clips(aru_only=not args.all_devices)
    if args.limit:
        clips = clips.head(args.limit)
    missing = [p for p in clips["path"] if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} clips missing under data/clips, e.g. {missing[0]}")

    an = EmbeddingAnalyzer(num_threads=args.threads)
    labels = list(an.labels)
    interp = an.interpreter
    out_idx = an.output_layer_index
    emb_idx = out_idx - 1
    print(f"BirdNET {an.version}: {len(labels)} classes, {len(clips):,} clips")

    shape = [None]

    def infer(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if shape[0] != batch.shape:                  # reallocating on every call is slow
            interp.resize_tensor_input(an.input_layer_index, list(batch.shape))
            interp.allocate_tensors()
            shape[0] = batch.shape
        interp.set_tensor(an.input_layer_index, batch)
        interp.invoke()
        logits = interp.get_tensor(out_idx)
        emb = interp.get_tensor(emb_idx)
        assert logits.shape == (len(batch), len(labels)), logits.shape
        assert emb.shape == (len(batch), 1024), emb.shape
        return logits, emb

    S, E, starts_ref = [], [], None
    t0 = time.time()
    paths = clips["path"].tolist()
    for b in range(0, len(paths), args.batch):
        wins, owners = [], []
        for j, p in enumerate(paths[b:b + args.batch]):
            y, _ = librosa.load(p, sr=SR, mono=True, res_type="kaiser_fast")
            w, starts = windows(y)
            if starts_ref is None:
                starts_ref = starts
            if len(starts) != len(starts_ref):       # every clip must give the same windows
                sys.exit(f"{p}: {len(y)/SR:.2f} s gives windows {starts}, not {starts_ref}")
            wins.append(w)
            owners += [j] * len(starts)
        logits, emb = infer(np.concatenate(wins))
        owners = np.array(owners)
        for j in range(len(wins)):
            m = owners == j
            S.append(sigmoid(logits[m]).max(axis=0))
            E.append(emb[m])
        done = min(b + args.batch, len(paths))
        if done % 200 == 0 or done == len(paths):
            el = time.time() - t0
            print(f"  {done:,}/{len(paths):,}  {el/done*1000:.0f} ms/clip  "
                  f"ETA {(len(paths)-done)*el/done/60:.0f} min", flush=True)

    S = np.stack(S).astype(np.float16)
    E = np.stack(E).astype(np.float32)

    if args.check:
        # birdnetlib's predict() on the first window of the first clip must match
        y, _ = librosa.load(paths[0], sr=SR, mono=True, res_type="kaiser_fast")
        ref = an.predict(windows(y)[0][0], sensitivity=1.0)[0]
        mine = sigmoid(infer(windows(y)[0][:1])[0])[0]
        print(f"check vs birdnetlib predict(): max |diff| = {np.abs(ref - mine).max():.2e}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = clips["clip_id"].to_numpy(dtype=str)    # not object: loads without pickle
    np.savez_compressed(out / "scores.npz", clip_id=ids, labels=np.array(labels), S=S)
    np.savez_compressed(out / "embeddings.npz", clip_id=ids,
                        window_start=np.array(starts_ref, dtype=np.float32),
                        X=E, X_mean=E.mean(axis=1))

    top = np.argsort(-S.astype(np.float32), axis=1)[:, :5]
    rows = []
    for i, cid in enumerate(ids):
        row = {"clip_id": cid}
        for r, k in enumerate(top[i], 1):
            row[f"label_{r}"] = labels[k]
            row[f"score_{r}"] = round(float(S[i, k]), 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "top5.csv", index=False)

    (out / "run_config.json").write_text(json.dumps({
        "model": f"BirdNET {an.version}", "model_file": Path(an.model_path).name,
        "n_labels": len(labels), "n_clips": int(len(ids)),
        "window_s": WIN_S, "window_starts_s": starts_ref,
        "clip_score": "max over windows of sigmoid(logit), sensitivity 1.0",
        "clip_embedding": "mean over windows (per-window vectors also saved)",
        "location_filter": None, "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
