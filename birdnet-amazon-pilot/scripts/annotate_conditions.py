#!/usr/bin/env python3
"""Etiquetas HEURISTICAS de condicion acustica para el Experimento 4.

ADVERTENCIA METODOLOGICA — LEER ANTES DE CITAR ESTOS NUMEROS
------------------------------------------------------------
Esto NO es anotacion experta. Son proxies calculados desde la senal, sin que
nadie haya escuchado el audio. Sirven para tener una version ejecutable del
Experimento 4 hoy y para mostrar la maquinaria; NO sirven para afirmar que
"BirdNET falla con lluvia". Para la tesis hay que reemplazarlas escuchando y
etiquetando a mano en la columna `condition`.

Se escriben en una columna aparte, `condition_auto`, para no pisar nunca la
anotacion humana de `condition`.

Como se decide
--------------
Por archivo se calculan cuatro descriptores estandar de bioacustica:

  snr_proxy     dB entre el percentil 95 y el percentil 5 de la energia por
                frame. Alto = eventos destacados sobre un fondo silencioso.
  flatness      spectral flatness mediana. Cerca de 1 = ruido blanco/banda
                ancha (lluvia); cerca de 0 = tonal.
  hf_ratio      energia en 4-11 kHz sobre energia total. Los insectos
                (cigarras, grillos) viven ahi.
  hf_steady     estabilidad temporal de esa banda alta. Los insectos son
                continuos; un ave es intermitente.
  aci           Acoustic Complexity Index (Pieretti et al. 2011). Alto =
                muchos eventos espectrales cambiantes = coro / solapamiento.

Los cortes son PERCENTILES DENTRO DE ESTE CORPUS, no valores absolutos. Es
decir, las categorias son relativas: "de los mas ruidosos de este dataset".
Se decide con la primera regla que se cumpla:

  rain      flatness alto Y banda ancha estable
  insects   hf_ratio alto Y banda alta estable
  overlap   ACI alto (mucha actividad simultanea)
  clean     snr_proxy alto y nada de lo anterior
  other     el resto

`overlap` se calcula desde ACI y NO desde las detecciones de BirdNET, a
proposito: definir la condicion con la salida del modelo que se esta evaluando
seria circular.

Uso
---
    python scripts/annotate_conditions.py
    python scripts/annotate_conditions.py --write-condition   # pisa `condition`
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

SR = 22050          # basta para estos descriptores y es mas rapido que 48k
MAX_SECONDS = 120   # analiza como mucho los primeros 2 min de cada archivo


def acoustic_complexity_index(S: np.ndarray) -> float:
    """ACI de Pieretti et al. (2011) sobre un espectrograma de magnitud."""
    d = np.abs(np.diff(S, axis=1))
    denom = S[:, :-1] + S[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        aci = np.where(denom > 0, d / denom, 0.0)
    return float(aci.sum())


def features(path: str) -> dict:
    y, sr = librosa.load(path, sr=SR, mono=True, duration=MAX_SECONDS)
    if len(y) < sr:                       # menos de 1 s
        y = np.pad(y, (0, sr - len(y)))
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    power = S ** 2
    frame_e = power.sum(axis=0) + 1e-12

    p95, p05 = np.percentile(frame_e, 95), np.percentile(frame_e, 5)
    snr_proxy = 10 * np.log10(p95 / max(p05, 1e-12))

    flatness = float(np.median(librosa.feature.spectral_flatness(S=S)))

    hf = (freqs >= 4000) & (freqs <= 11000)
    hf_e = power[hf].sum(axis=0) + 1e-12
    hf_ratio = float(hf_e.sum() / power.sum())
    hf_steady = float(1.0 / (1.0 + hf_e.std() / (hf_e.mean() + 1e-12)))

    aci = acoustic_complexity_index(S) / max(S.shape[1], 1)

    return {"snr_proxy_db": float(snr_proxy), "flatness": flatness,
            "hf_ratio": hf_ratio, "hf_steady": hf_steady, "aci": float(aci),
            "duration_s": float(len(y) / sr)}


def classify(df: pd.DataFrame) -> pd.Series:
    q = lambda c, p: df[c].quantile(p)  # noqa: E731
    out = []
    for r in df.itertuples(index=False):
        if r.flatness >= q("flatness", 0.80) and r.hf_steady >= q("hf_steady", 0.55):
            out.append("rain")
        elif r.hf_ratio >= q("hf_ratio", 0.70) and r.hf_steady >= q("hf_steady", 0.50):
            out.append("insects")
        elif r.aci >= q("aci", 0.75):
            out.append("overlap")
        elif r.snr_proxy_db >= q("snr_proxy_db", 0.50):
            out.append("clean")
        else:
            out.append("other_noise")
    return pd.Series(out, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default=str(ROOT / "data" / "metadata.csv"))
    ap.add_argument("--write-condition", action="store_true",
                    help="ademas de condition_auto, escribe en `condition` "
                         "(solo donde este vacia)")
    args = ap.parse_args()

    from dataset import load_metadata
    meta = load_metadata(Path(args.metadata), strict=False)
    print(f"Calculando descriptores acusticos de {len(meta)} grabaciones...")

    rows = []
    for i, r in enumerate(meta.itertuples(index=False), 1):
        try:
            f = features(r.abs_path)
        except Exception as exc:
            print(f"  fallo {r.recording_id}: {type(exc).__name__}")
            f = {"snr_proxy_db": np.nan, "flatness": np.nan, "hf_ratio": np.nan,
                 "hf_steady": np.nan, "aci": np.nan, "duration_s": np.nan}
        f["recording_id"] = r.recording_id
        rows.append(f)
        if i % 25 == 0:
            print(f"  {i}/{len(meta)}")

    feat = pd.DataFrame(rows).dropna(subset=["flatness"])
    feat["condition_auto"] = classify(feat)
    feat.to_csv(ROOT / "results" / "metrics" / "acoustic_features.csv", index=False)

    raw = pd.read_csv(args.metadata, dtype=str)
    cmap = dict(zip(feat["recording_id"], feat["condition_auto"]))
    raw["condition_auto"] = raw["recording_id"].map(cmap).fillna("")
    if args.write_condition:
        if "condition" not in raw.columns:
            raw["condition"] = ""
        empty = raw["condition"].fillna("").str.strip() == ""
        raw.loc[empty, "condition"] = raw.loc[empty, "condition_auto"]
        print("`condition` rellenada donde estaba vacia.")
    raw.to_csv(args.metadata, index=False)

    print(f"\nDistribucion de condition_auto:")
    print(feat["condition_auto"].value_counts().to_string())
    print(f"\nDescriptores medios por categoria:")
    print(feat.groupby("condition_auto")[
        ["snr_proxy_db", "flatness", "hf_ratio", "hf_steady", "aci"]
    ].mean().round(3).to_string())
    print(f"\n-> {args.metadata} (columna condition_auto)")
    print("RECORDATORIO: son proxies sin validar, no anotacion experta.")


if __name__ == "__main__":
    main()
