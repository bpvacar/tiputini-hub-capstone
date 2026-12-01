#!/usr/bin/env python3
"""BirdNET V2.4 embeddings for every window of every guide recording.

Same model, loader and windowing as ../naturecube-benchmark/src/run_birdnet.py:
3 s windows every 1 s, the last one flush with the end, 48 kHz mono via
librosa (kaiser_fast). Unlike the NatureCube clips (5 s each), guide files run
from a few seconds to minutes, so every window is kept and the choice of which
5 s to use as a positive is left to the learning curve.

Per window it stores the 1024-d embedding (float16), BirdNET's sigmoid for the
file's own species (from mapping.csv by file number, or relabel.csv for files
filed under the wrong number; NaN if the species is not in BirdNET),
the top-1 label and its score, and the RMS of the window.

Output: results/embeddings.npz with a flat window table and, per file, its
first window row (`file_start`) and number of windows (`file_n`).

Usage:
    python src/embed_guide.py                 # all files in manifest.csv
    python src/embed_guide.py --limit 20
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_SRC = ROOT.parent / "naturecube-benchmark" / "src"
PILOT_SRC = ROOT.parent / "birdnet-amazon-pilot" / "src"
BATCH = 3  # windows per interpreter call, fixed shape (see run_birdnet.py on batch size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=str(ROOT / "audio"))
    ap.add_argument("--manifest", default=str(ROOT / "manifest.csv"))
    ap.add_argument("--mapping", default=str(ROOT / "mapping.csv"))
    ap.add_argument("--relabel", default=str(ROOT / "relabel.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "embeddings.npz"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path[:0] = [str(BENCH_SRC), str(PILOT_SRC)]
    import librosa  # noqa: E402
    from birdnet_backend import EmbeddingAnalyzer  # noqa: E402
    from run_birdnet import SR, sigmoid, windows  # noqa: E402

    label_of = {int(r["number"]): r["birdnet_label"] for r in csv.DictReader(open(args.mapping))}
    relabel = ({r["file"]: r["birdnet_label"] for r in csv.DictReader(open(args.relabel))}
               if Path(args.relabel).exists() else {})
    files = sorted(r["filename"] for r in csv.DictReader(open(args.manifest))
                   if not r["filename"].endswith(".odt"))
    if args.limit:
        files = files[:args.limit]

    an = EmbeddingAnalyzer(num_threads=args.threads)
    labels = list(an.labels)
    lpos = {l: i for i, l in enumerate(labels)}
    interp, out_idx = an.interpreter, an.output_layer_index
    interp.resize_tensor_input(an.input_layer_index, [BATCH, int(3.0 * SR)])
    interp.allocate_tensors()

    def infer(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(w)
        pad = np.zeros((BATCH, w.shape[1]), dtype=np.float32)
        logits, emb = [], []
        for b in range(0, n, BATCH):
            chunk = w[b:b + BATCH]
            pad[:] = 0
            pad[:len(chunk)] = chunk
            interp.set_tensor(an.input_layer_index, pad)
            interp.invoke()
            logits.append(interp.get_tensor(out_idx)[:len(chunk)].copy())
            emb.append(interp.get_tensor(out_idx - 1)[:len(chunk)].copy())
        return np.concatenate(logits), np.concatenate(emb)

    E, tgt, top_i, top_s, rms, starts = [], [], [], [], [], []
    f_start, f_n, f_num, f_label, f_dur, f_err = [], [], [], [], [], []
    t0, n_win = time.time(), 0
    for i, name in enumerate(files):
        num = int(re.match(r"^(\d+)", name).group(1))
        label = relabel.get(name, label_of.get(num, ""))
        f_num.append(num)
        f_label.append(label)
        f_start.append(n_win)
        try:
            y, _ = librosa.load(str(Path(args.audio) / name), sr=SR, mono=True,
                                res_type="kaiser_fast")
            if len(y) < SR // 2:
                raise ValueError(f"only {len(y) / SR:.2f} s of audio")
            w, st = windows(y)
            logits, emb = infer(w)
            p = sigmoid(logits)
            E.append(emb.astype(np.float16))
            tgt.append(p[:, lpos[label]] if label else np.full(len(w), np.nan, np.float32))
            top_i.append(p.argmax(axis=1))
            top_s.append(p.max(axis=1))
            rms.append(np.sqrt((w ** 2).mean(axis=1)))
            starts.append(np.array(st, dtype=np.float32))
            f_n.append(len(w))
            f_dur.append(len(y) / SR)
            f_err.append("")
            n_win += len(w)
        except Exception as e:  # noqa: BLE001
            f_n.append(0)
            f_dur.append(0.0)
            f_err.append(str(e)[:200])
        if (i + 1) % 100 == 0 or i + 1 == len(files):
            el = time.time() - t0
            print(f"  {i + 1:,}/{len(files):,} files  {n_win:,} windows  "
                  f"{el / max(n_win, 1) * 1000:.0f} ms/window  ETA {(len(files) - i - 1) * el / (i + 1) / 60:.0f} min",
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, labels=np.array(labels),
        file_name=np.array(files), file_number=np.array(f_num), file_label=np.array(f_label),
        file_start=np.array(f_start), file_n=np.array(f_n), file_duration=np.array(f_dur),
        file_error=np.array(f_err),
        X=np.concatenate(E), target_score=np.concatenate(tgt).astype(np.float32),
        top_label=np.concatenate(top_i).astype(np.int16),
        top_score=np.concatenate(top_s).astype(np.float32),
        rms=np.concatenate(rms).astype(np.float32),
        window_start=np.concatenate(starts))
    bad = [(f, e) for f, e in zip(files, f_err) if e]
    print(f"-> {out}: {len(files) - len(bad):,} files, {n_win:,} windows, "
          f"{sum(f_dur) / 3600:.1f} h, {time.time() - t0:.0f} s; {len(bad)} failed")
    for f, e in bad:
        print("  failed:", f, e)


if __name__ == "__main__":
    main()
