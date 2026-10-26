#!/usr/bin/env python3
"""Marco de muestreo del experimento BirdNET, derivado de las tablas del hub.

Sale de aqui **toda** decision de que audio se procesa y con que particion, para
que el diseno quede fijado antes de ver un solo resultado y no se pueda elegir
el split despues de mirar las metricas.

Dos particiones, las dos exigidas por el diseno de tesis (nunca por clip):

    fold_site   leave-one-recorder-out. Es la unica generalizacion espacial
                posible hoy: las grabadoras no tienen coordenadas, pero el
                codigo de grabadora identifica el lugar.
    fold_time   por semana ISO. Generalizacion temporal.

Salidas
-------
out/frame_audio.parquet   marco completo, una fila por clip
out/pull_list.csv         subconjunto piloto a descargar primero, con ruta Dropbox

Uso
---
    python pipeline/sampling_frame.py
    python pipeline/sampling_frame.py --pilot 600 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"

# Tiputini esta a 0.6 S: amanecer ~06:10 y atardecer ~18:15 todo el ano, asi que
# los cortes diel son fijos y no hace falta efemerides.
DIEL_BINS = [(0, 5, "noche"), (5, 8, "amanecer"), (8, 16, "dia"),
             (16, 19, "atardecer"), (19, 24, "noche")]

# Ecuador continental es UTC-5 todo el ano, sin horario de verano. Los cortes diel
# de arriba estan en hora local, asi que hay que llevar cada timestamp a local
# ANTES de calcular hora, fecha, franja y semana.
#
# Offset horario del timestamp del nombre de archivo respecto a hora local:
#   LIFEPLAN  UTC. Verificado el 11 sep 2026 en 20221009_190000.DAT: la cabecera
#             de AudioMoth dice "Recorded at 19:00:00 09/10/2022 (UTC)".
#   Mecheros  hora local, SIN VERIFICAR. Los ARU graban de 05:45 a 08:59; si fuera
#             UTC serian las 00:45 locales, que no tiene sentido para un muestreo
#             de coro del amanecer. Confirmar con la config del ARU o con Herrera.
UTC_OFFSET_H = {"LIFEPLAN": -5, "Mecheros": 0}
TZ_SOURCE = {"LIFEPLAN": "utc_verified_header", "Mecheros": "local_assumed"}

# Muestra del Entregable 1 (27 sep 2026): un dia local completo de las cuatro
# grabadoras del lote 20221009, las unicas cuyo CONFIG.txt documenta el protocolo.
# Mismo dia en las cuatro, asi que lo que cambia entre ellas es el lugar y no la
# fecha. En la web de Dropbox cada dia es un rango contiguo de archivos (UTC
# 20221005_050000 -> 20221006_045000): un shift-click y un ZIP por grabadora.
E1_DEPLOYMENTS = ["20221009_PBS0W6_A", "20221009_PGZHGN_A",
                  "20221009_PU9JWW_A", "20221009_PWGL5W_A"]
E1_DAY = "2022-10-05"


def diel(hour: pd.Series) -> pd.Series:
    out = pd.Series("noche", index=hour.index, dtype="object")
    for lo, hi, name in DIEL_BINS:
        out[(hour >= lo) & (hour < hi)] = name
    return out


def build_frame() -> pd.DataFrame:
    rec = pd.read_parquet(OUT / "records.parquet")
    aud = pd.read_parquet(OUT / "record_audio.parquet")

    f = rec[(rec.modality == "audio") & (~rec.is_duplicate) & (~rec.is_system_file)]
    f = f.merge(aud, on="record_id", how="left")
    # la carpeta "Duplicados de Audio recorder" tiene copias que NO comparten hash
    # con su original en el inventario, asi que hay que excluirla por ruta tambien.
    f = f[~f.source_path.str.contains("Duplicados", case=False)]
    f = f[f.event_time.notna() & f.site_id.notna()].copy()

    f["project"] = np.where(f.site_id.str.startswith("LIFEPLAN"), "LIFEPLAN", "Mecheros")
    # event_time queda tal como viene del nombre de archivo; todo lo derivado usa local
    f["event_time_local"] = f.event_time + pd.to_timedelta(
        f.project.map(UTC_OFFSET_H), unit="h")
    f["tz_source"] = f.project.map(TZ_SOURCE)

    f["date"] = f.event_time_local.dt.date
    f["hour"] = f.event_time_local.dt.hour
    f["diel"] = diel(f["hour"])
    f["iso_week"] = f.event_time_local.dt.strftime("%G-W%V")

    # --- folds -------------------------------------------------------------
    f["fold_site"] = f["site_id"]                       # leave-one-recorder-out
    f["fold_time"] = f["iso_week"]                      # leave-one-week-out

    cols = ["record_id", "source_path", "project", "site_id", "device_id",
            "deployment_id", "event_time", "event_time_local", "tz_source",
            "date", "hour", "diel", "iso_week",
            "duration_s_inferred", "container", "bytes", "fold_site", "fold_time"]
    return f[cols].sort_values(["site_id", "event_time"]).reset_index(drop=True)


def pilot_subset(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Muestra estratificada por grabadora x franja diel, reproducible.

    Sirve para dos cosas a la vez: verificar el pipeline extremo a extremo, y
    ser la **lista concreta de archivos a bajar** cuando no se pueden mover 1.1 TB.
    """
    lp = frame[(frame.project == "LIFEPLAN") & (frame.duration_s_inferred.between(55, 65))]
    strata = lp.groupby(["site_id", "diel"])
    per = max(1, n // max(1, strata.ngroups))
    rng = np.random.default_rng(seed)
    parts = [g.sample(min(per, len(g)), random_state=rng.integers(1 << 31))
             for _, g in strata]
    return pd.concat(parts).sort_values(["site_id", "event_time"]).reset_index(drop=True)


def e1_subset(frame: pd.DataFrame) -> pd.DataFrame:
    """Los clips de 60 s de `E1_DAY` en `E1_DEPLOYMENTS`. Los `...T.DAT` del mismo
    rango son el canal oportunista de 384 kHz y quedan fuera."""
    folder = frame.source_path.str.split("/").str[-2]
    s = frame[folder.isin(E1_DEPLOYMENTS)
              & (frame.date.astype(str) == E1_DAY)
              & frame.duration_s_inferred.between(55, 65)]
    return s.sort_values(["site_id", "event_time"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=600, help="clips del subconjunto piloto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    frame = build_frame()
    frame.to_parquet(OUT / "frame_audio.parquet", index=False)
    print(f"marco de muestreo: {len(frame):,} clips  "
          f"({frame.duration_s_inferred.sum()/3600:,.0f} h)")
    print(f"  grabadoras/sitios : {frame.site_id.nunique()}  "
          f"({frame.fold_site.nunique()} folds espaciales)")
    print(f"  semanas ISO       : {frame.fold_time.nunique()} folds temporales")
    print("\n  clips por franja diel:")
    for k, v in frame.diel.value_counts().items():
        print(f"    {k:<11s} {v:>7,}")

    pilot = pilot_subset(frame, args.pilot, args.seed)
    pilot.to_csv(OUT / "pull_list.csv", index=False)
    print(f"\nlista de descarga piloto: {len(pilot):,} clips, "
          f"{pilot.bytes.sum()/1e9:.1f} GB, "
          f"{pilot.duration_s_inferred.sum()/3600:.1f} h  -> out/pull_list.csv")
    print(pilot.groupby(['site_id', 'diel']).size().unstack(fill_value=0).to_string())

    e1 = e1_subset(frame)
    e1.to_csv(OUT / "e1_sample.csv", index=False)
    print(f"\nmuestra del Entregable 1: {len(e1):,} clips, "
          f"{e1.bytes.sum()/1e9:.2f} GB, "
          f"{e1.duration_s_inferred.sum()/3600:.1f} h  -> out/e1_sample.csv")
    print(e1.groupby(['site_id', 'diel']).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
