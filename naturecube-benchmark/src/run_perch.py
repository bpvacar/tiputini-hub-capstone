#!/usr/bin/env python3
"""Run factory Perch 2.0 over the NatureCube clips: scores and embeddings.

Perch 2.0 (Google, `google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1`
on Kaggle, Apache 2.0) reads 5 s at 32 kHz, which is exactly one NatureCube clip,
so each clip is one window: no pooling over windows.

Audio: `librosa.load(sr=32000, mono=True)`, cut or zero-padded to 160 000 samples.

Outputs in `results/perch/`, in the same layout as `results/birdnet/` so
`learning_curve.py --model perch` can read them:

    scores.npz       clip_id, labels, S (clips x 14795 logits, float16)
    embeddings.npz   clip_id, X_mean (clips x 1536)
    top5.csv         the five highest Perch labels per clip, and the label the
                     NatureCube pipeline gave (a sanity check: it was Perch 2.0)
    run_config.json

Caveat: the NatureCube positives are Perch 2.0 detections that a human confirmed,
so Perch is scored on clips it selected itself. Its factory AP here is optimistic.

Usage:
    python src/run_perch.py [--model-dir DIR] [--limit 20]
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
from data import RESULTS, load_clips  # noqa: E402

SR = 32000
N = 5 * SR
DEFAULT_MODEL = Path.home() / ".cache/kagglehub/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default=str(RESULTS / "perch"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import librosa  # noqa: E402
    import tensorflow as tf  # noqa: E402

    model_dir = Path(args.model_dir)
    labels = pd.read_csv(model_dir / "assets" / "labels.csv").iloc[:, 0].astype(str).tolist()
    infer = tf.saved_model.load(str(model_dir)).signatures["serving_default"]

    clips = load_clips()
    if args.limit:
        clips = clips.head(args.limit)
    print(f"Perch 2.0: {len(labels)} classes, {len(clips):,} clips")

    S, X, t0 = [], [], time.time()
    paths = clips["path"].tolist()
    for i in range(0, len(paths), args.batch):
        batch = np.zeros((len(paths[i:i + args.batch]), N), dtype=np.float32)
        for j, p in enumerate(paths[i:i + args.batch]):
            y, _ = librosa.load(p, sr=SR, mono=True)
            batch[j, :min(N, len(y))] = y[:N]
        out = infer(inputs=tf.constant(batch))
        S.append(out["label"].numpy())
        X.append(out["embedding"].numpy())
        if (i // args.batch) % 20 == 0:
            print(f"  {i + len(batch):>5d}/{len(paths)}  ({time.time() - t0:.0f} s)", flush=True)
    S, X = np.concatenate(S), np.concatenate(X)
    if S.shape[1] != len(labels):
        sys.exit(f"label count mismatch: {S.shape[1]} logits vs {len(labels)} labels")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "scores.npz", clip_id=clips["clip_id"].to_numpy().astype(str),
                        labels=np.array(labels), S=S.astype(np.float16))
    np.savez_compressed(out / "embeddings.npz", clip_id=clips["clip_id"].to_numpy().astype(str), X_mean=X)
    top = np.argsort(-S, axis=1)[:, :5]
    pd.DataFrame({"clip_id": clips["clip_id"], "naturecube_perch_label": clips["perch_label"],
                  **{f"top{r + 1}": [labels[t] for t in top[:, r]] for r in range(5)}}
                 ).to_csv(out / "top5.csv", index=False)
    agree = float((pd.Series([labels[t] for t in top[:, 0]]) == clips["perch_label"].reset_index(drop=True)).mean())
    (out / "run_config.json").write_text(json.dumps({
        "model": "Perch 2.0, google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1",
        "tensorflow": tf.__version__, "sample_rate": SR, "window_s": 5, "n_clips": len(clips),
        "top1_equals_naturecube_label": agree, "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print(f"top-1 equals the NatureCube (Perch) label on {agree:.1%} of clips")
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
