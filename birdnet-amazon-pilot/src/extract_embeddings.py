#!/usr/bin/env python3
"""Experimento 5a — extrae los embeddings de BirdNET (1024-d por ventana de 3 s).

Se usa el MISMO modelo .tflite oficial que la pasada de clasificacion; lo unico
que cambia es que se lee la penultima capa (features) en vez de la ultima
(logits de 6522 clases). Ver `src/birdnet_backend.py` para el detalle del
arreglo que hace falta en TensorFlow >= 2.16.

Salidas
-------
results/predictions/embeddings.npz     X float32 (n_ventanas, 1024)
results/predictions/embeddings_index.csv
    recording_id, species, start_time, end_time, window_idx  (misma fila que X)

Uso
---
    python src/extract_embeddings.py
    python src/extract_embeddings.py --overwrite
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from birdnet_backend import embed_file, make_analyzer  # noqa: E402
from config import METADATA_CSV, PRED_DIR  # noqa: E402
from dataset import load_metadata  # noqa: E402

EMB_NPZ = PRED_DIR / "embeddings.npz"
EMB_INDEX = PRED_DIR / "embeddings_index.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=str(METADATA_CSV))
    ap.add_argument("--overlap", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="ignora audio mas alla de N segundos por grabacion. "
                         "Util porque unas pocas grabaciones largas pueden "
                         "aportar cientos de ventanas y dominar el train set.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if EMB_NPZ.exists() and not args.overwrite:
        sys.exit(f"{EMB_NPZ} ya existe. Usa --overwrite.")

    df = load_metadata(Path(args.metadata), strict=False)
    analyzer = make_analyzer(for_embeddings=True, num_threads=args.threads)
    print(f"Extrayendo embeddings de {len(df)} grabaciones...")

    X, rows = [], []
    t0 = time.time()
    for i, r in enumerate(df.itertuples(index=False), 1):
        try:
            emb = embed_file(analyzer, r.abs_path, overlap=args.overlap)
        except Exception as exc:
            print(f"  [{i}/{len(df)}] FALLO {r.recording_id}: {type(exc).__name__}: {exc}")
            continue
        for w, e in enumerate(emb):
            if args.max_seconds and e["start_time"] >= args.max_seconds:
                break
            X.append(np.asarray(e["embeddings"], dtype=np.float32))
            rows.append({"recording_id": r.recording_id, "species": r.species,
                         "start_time": e["start_time"], "end_time": e["end_time"],
                         "window_idx": w,
                         "site": getattr(r, "site", ""), "date": getattr(r, "date", ""),
                         "observer": getattr(r, "observer", "")})
        if i % 10 == 0 or i == len(df):
            el = time.time() - t0
            print(f"  [{i}/{len(df)}] {el:.0f}s, {len(X)} ventanas, "
                  f"{el/max(i,1):.2f}s/grabacion")

    if not X:
        sys.exit("No se extrajo ningun embedding.")
    Xa = np.vstack(X)
    idx = pd.DataFrame(rows)
    np.savez_compressed(EMB_NPZ, X=Xa)
    idx.to_csv(EMB_INDEX, index=False)

    print(f"\nX = {Xa.shape}  ({Xa.nbytes/1e6:.1f} MB en memoria)")
    print(f"  -> {EMB_NPZ}\n  -> {EMB_INDEX}")
    print(f"\nVentanas por especie:")
    print(idx["species"].value_counts().to_string())
    per_rec = idx.groupby("recording_id").size()
    print(f"\nVentanas por grabacion: mediana={per_rec.median():.0f}, "
          f"max={per_rec.max()}, min={per_rec.min()}")
    if per_rec.max() > 10 * per_rec.median():
        print("  AVISO: hay grabaciones muy largas que aportan muchisimas mas "
              "ventanas que el resto.\n  El entrenamiento las submuestrea "
              "(--max-windows-per-recording) para que no dominen.")


if __name__ == "__main__":
    main()
