#!/usr/bin/env python3
"""Corre BirdNET sobre el marco de muestreo del hub.

Diferencias con `birdnet-amazon-pilot/src/run_birdnet.py`, que corre sobre 113
grabaciones de iNaturalist con especie conocida:

* aqui **no hay etiquetas**. Se guardan detecciones crudas y, opcionalmente,
  embeddings de 1024-d; la evaluacion vive despues, contra las anotaciones que
  todavia hay que conseguir.
* el audio no esta en el repo: se resuelve una ruta de Dropbox a una ruta local
  con `--root`, para que el mismo marco corra en el portatil, en el DGX o donde
  se monte el Dropbox. Si la ruta completa no existe, se busca el archivo por
  `<carpeta de deployment>/<nombre>` en cualquier nivel bajo `--root`, que es lo
  que queda al descomprimir un ZIP bajado de la web de Dropbox.
* los `.DAT` de LIFEPLAN **no** son WAV (corregido el 23 sep 2026): el audio va
  ofuscado con XOR 0x55 detras de un header propio de 432 B. Se decodifican a un
  WAV temporal en `--cache` con `src/lifeplan_dat.py`, se analizan y se borran,
  salvo con `--keep-wav`. Los `.WAV` de Mecheros pasan directo, despues de
  comprobar que de verdad empiezan con RIFF.
* solo se analiza audio de 48 kHz. Los `.DAT` con sufijo `T` son el canal
  oportunista de 384 kHz (murcielagos): quedan en `clips.csv` como `skipped_sr`.

Salidas en `--out` (por defecto `out/birdnet/`):

    clips.csv          una fila por clip procesado: estado, header, conteos.
                       Es lo que usa la reanudacion.
    detections.csv     todas las detecciones por ventana de 3 s >= min_conf
    embeddings.npz     record_id, start_s, X (n_ventanas x 1024)
    run_config.json

Uso
---
    python pipeline/run_birdnet_tbs.py --root ~/tbs-muestra --frame out/e1_sample.csv --dry-run
    python pipeline/run_birdnet_tbs.py --root ~/tbs-muestra --frame out/e1_sample.csv --embeddings
    python pipeline/run_birdnet_tbs.py --root /mnt/tbs-dropbox --embeddings   # pull_list.csv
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
# the pilot is a sibling project in the same repository
PILOT_SRC = Path(os.environ.get("PILOT_SRC", ROOT.parent / "birdnet-amazon-pilot" / "src"))
sys.path.insert(0, str(ROOT / "src"))

import lifeplan_dat  # noqa: E402

# min_conf bajo a proposito, misma decision que el pilot: se guarda todo y el
# umbral se aplica en la evaluacion, para no re-correr el modelo por cada barrido.
MIN_CONF = 0.03
BIRDNET_SR = 48000
FLUSH_EVERY = 25                        # clips entre escrituras a disco
# orden fijo: clips.csv se escribe por anexos y cada tanda trae campos distintos
CLIP_COLS = ["record_id", "site_id", "event_time", "local_path", "status",
             "sample_rate", "duration_s", "device_serial", "recorded_utc",
             "temperature_c", "battery_v", "triggered", "xor_key",
             "n_detections", "n_windows", "error"]


def load_frame(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    need = {"record_id", "source_path", "site_id", "event_time"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"al marco le faltan columnas: {sorted(missing)}")
    return df


def index_local(root: Path) -> dict[tuple[str, str], Path]:
    """(carpeta, nombre) -> ruta, para todo archivo de audio bajo `root`."""
    idx: dict[tuple[str, str], Path] = {}
    for dirpath, _, files in os.walk(root):
        parent = Path(dirpath).name
        for fn in files:
            if fn.lower().endswith((".dat", ".wav")):
                idx.setdefault((parent, fn), Path(dirpath) / fn)
    return idx


def resolve(source_path: str, root: Path, idx: dict) -> Path | None:
    """`/INVESTIGACIÓN TBS/DATA/.../<deployment>/<archivo>` -> ruta local o None."""
    full = root / source_path.lstrip("/")
    if full.exists():
        return full
    parts = source_path.rstrip("/").split("/")
    return idx.get((parts[-2], parts[-1]))


def stage(local: Path, cache: Path) -> tuple[Path, dict, bool]:
    """Deja el clip listo para BirdNET: (wav, metadatos, es_temporal)."""
    if local.suffix.lower() == ".wav":
        with local.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"RIFF":
            raise ValueError(f"{local.name} dice .wav pero empieza con {magic!r}")
        return local, {}, False

    hdr = lifeplan_dat.read_header(local)
    meta = {"sample_rate": hdr["sample_rate"], "duration_s": hdr["duration_s"],
            "device_serial": hdr["device_id"], "recorded_utc": hdr["recorded_utc"],
            "temperature_c": hdr["temperature_c"], "battery_v": hdr["battery_v"],
            "triggered": hdr["triggered"]}
    key = lifeplan_dat.check_key(local)
    meta["xor_key"] = f"0x{key:02X}"
    # 0x54 es la misma clave con el bit 0 cambiado: en audio fuerte (coros de
    # insectos al atardecer) el byte alto se reparte parejo entre 00/FF/01/FE y
    # check_key no distingue. Verificado el 23 oct 2026 en 3 clips de PU9JWW: con
    # 0x55 la energia sobre 20 kHz es la mitad que con 0x54. Se decodifica con 0x55
    # y queda la clave detectada en xor_key.
    if key not in (lifeplan_dat.XOR_KEY, lifeplan_dat.XOR_KEY ^ 1):
        raise ValueError(f"clave XOR detectada 0x{key:02X}, no 0x55: no se decodifica")
    if hdr["sample_rate"] != BIRDNET_SR:
        return local, meta, False                      # el caller lo marca skipped_sr
    wav = cache / f"{local.parent.name}__{local.stem}.wav"
    lifeplan_dat.to_wav(local, wav)
    return wav, meta, True


def consolidate_embeddings(outdir: Path) -> int:
    """Junta embeddings.npz previo + las partes de esta corrida en un solo archivo."""
    parts = sorted((outdir / "embeddings_parts").glob("part-*.npz"))
    final = outdir / "embeddings.npz"
    if not parts:
        return 0
    chunks = ([np.load(final, allow_pickle=False)] if final.exists() else []) + \
             [np.load(p, allow_pickle=False) for p in parts]
    ids = np.concatenate([c["record_id"] for c in chunks])
    st = np.concatenate([c["start_s"] for c in chunks])
    X = np.vstack([c["X"] for c in chunks])
    tmp = outdir / "embeddings.tmp.npz"
    np.savez_compressed(tmp, record_id=ids, start_s=st, X=X)
    tmp.replace(final)
    for p in parts:
        p.unlink()
    return X.shape[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="carpeta local con el audio bajado")
    ap.add_argument("--frame", default=str(OUT / "pull_list.csv"))
    ap.add_argument("--out", default=str(OUT / "birdnet"))
    ap.add_argument("--cache", default=str(ROOT / ".cache/wav"))
    ap.add_argument("--embeddings", action="store_true", help="ademas extrae 1024-d")
    ap.add_argument("--keep-wav", action="store_true", help="no borrar los WAV decodificados")
    ap.add_argument("--min-conf", type=float, default=MIN_CONF)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="verifica rutas y headers, sin correr BirdNET")
    args = ap.parse_args()

    root = Path(os.path.expanduser(args.root)).resolve()
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache); cache.mkdir(parents=True, exist_ok=True)
    frame = load_frame(Path(args.frame))
    if args.limit:
        frame = frame.head(args.limit)

    idx = index_local(root)
    frame["local_path"] = [resolve(p, root, idx) for p in frame.source_path]
    frame["exists"] = frame.local_path.notna()
    n_ok = int(frame.exists.sum())
    print(f"marco: {len(frame):,} clips  |  presentes bajo {root}: {n_ok:,}")
    if n_ok < len(frame):
        faltan = frame[~frame.exists].source_path.str.split("/").str[-2].value_counts()
        print("  faltan, por carpeta de deployment:")
        for k, v in faltan.items():
            print(f"    {k:<28s} {v:>5,}")
        print("  Cada archivo se busca como <carpeta de deployment>/<nombre> en "
              "cualquier nivel bajo --root.")

    if args.dry_run:
        rows = []
        for r in frame[frame.exists].itertuples():
            row = {"record_id": r.record_id, "local_path": str(r.local_path)}
            try:
                if Path(r.local_path).suffix.lower() == ".dat":
                    h = lifeplan_dat.read_header(r.local_path)
                    row.update(sample_rate=h["sample_rate"], duration_s=h["duration_s"],
                               xor_key=f"0x{lifeplan_dat.check_key(r.local_path):02X}")
                row["status"] = "ok"
            except Exception as exc:
                row.update(status="error", error=str(exc)[:200])
            rows.append(row)
        chk = pd.DataFrame(rows)
        chk.to_csv(outdir / "path_check.csv", index=False)
        if len(chk):
            print(f"\nheaders leidos: {(chk.status == 'ok').sum():,} ok, "
                  f"{(chk.status != 'ok').sum():,} con error")
            if "xor_key" in chk:
                print("  clave XOR:", chk.xor_key.value_counts().to_dict())
            if "sample_rate" in chk:
                print("  sample rate:", chk.sample_rate.value_counts().to_dict())
        print(f"escrito {outdir/'path_check.csv'}")
        return
    if n_ok == 0:
        sys.exit(1)

    sys.path.insert(0, str(PILOT_SRC))
    try:
        from birdnet_backend import EmbeddingAnalyzer  # type: ignore
        from birdnetlib import Recording  # type: ignore
    except ImportError as e:
        sys.exit(f"no se pudo importar el backend del pilot ({e}).\n"
                 f"Usar el venv de {PILOT_SRC.parent} (Python 3.11).")

    analyzer = EmbeddingAnalyzer(num_threads=args.threads)
    print(f"BirdNET V2.4 cargado: {len(analyzer.labels)} clases")

    # CSV, no parquet: el venv del pilot (Python 3.11 + birdnetlib) no trae
    # pyarrow, y una corrida de dias tiene que poder reanudarse en cualquier maquina.
    det_path, clips_path = outdir / "detections.csv", outdir / "clips.csv"
    parts_dir = outdir / "embeddings_parts"; parts_dir.mkdir(exist_ok=True)
    n_prev = consolidate_embeddings(outdir)              # partes de una corrida cortada
    if n_prev:
        print(f"embeddings de una corrida anterior consolidados: {n_prev:,} ventanas")

    done: set[str] = set()
    if clips_path.exists():
        prev = pd.read_csv(clips_path, usecols=["record_id", "status"])
        done = set(prev[prev.status.isin(["ok", "skipped_sr"])].record_id)
        print(f"reanudando: {len(done):,} clips ya procesados")

    dets, clips, embs = [], [], []
    part_no = len(list(parts_dir.glob("part-*.npz")))

    def flush() -> None:
        nonlocal dets, clips, embs, part_no
        if dets:
            pd.DataFrame(dets).to_csv(det_path, mode="a", header=not det_path.exists(),
                                      index=False)
        if clips:
            pd.DataFrame(clips).reindex(columns=CLIP_COLS).to_csv(
                clips_path, mode="a", header=not clips_path.exists(), index=False)
        if embs:
            part_no += 1
            np.savez(parts_dir / f"part-{part_no:05d}.npz",
                     record_id=np.array([e[0] for e in embs]),
                     start_s=np.array([e[1] for e in embs], dtype=np.float32),
                     X=np.vstack([e[2] for e in embs]))
        dets, clips, embs = [], [], []

    todo = frame[frame.exists & ~frame.record_id.isin(done)]
    t0, n = time.time(), 0
    for r in todo.itertuples():
        clip = {"record_id": r.record_id, "site_id": r.site_id,
                "event_time": r.event_time, "local_path": str(r.local_path)}
        wav, temp = None, False
        try:
            wav, meta, temp = stage(Path(r.local_path), cache)
            clip.update(meta)
            if meta.get("sample_rate", BIRDNET_SR) != BIRDNET_SR:
                clip["status"] = "skipped_sr"
            else:
                rc = Recording(analyzer, str(wav), min_conf=args.min_conf)
                rc.analyze()
                for d in rc.detections:
                    dets.append({
                        "record_id": r.record_id, "site_id": r.site_id,
                        "event_time": r.event_time,
                        "start_s": d["start_time"], "end_s": d["end_time"],
                        "scientific_name": d["scientific_name"],
                        "common_name": d["common_name"],
                        "confidence": d["confidence"],
                    })
                clip["n_detections"] = len(rc.detections)
                if args.embeddings:
                    # por la Recording, no por el analyzer: extract_embeddings_for_recording
                    # deja el resultado en analyzer.embeddings y rc.embeddings queda vacio
                    rc.extract_embeddings()
                    for e in rc.embeddings:
                        embs.append((r.record_id, e["start_time"],
                                     np.asarray(e["embeddings"], dtype=np.float32)))
                    clip["n_windows"] = len(rc.embeddings)
                clip["status"] = "ok"
        except Exception as exc:                      # una grabacion mala no para la corrida
            clip.update(status="error", error=str(exc)[:200])
        finally:
            if temp and wav is not None and not args.keep_wav:
                wav.unlink(missing_ok=True)
        clips.append(clip)
        n += 1
        if n % FLUSH_EVERY == 0:
            flush()
            el = time.time() - t0
            print(f"  {n:,}/{len(todo):,}  {el/n:.2f} s/clip  "
                  f"ETA {(len(todo)-n)*el/n/60:.0f} min", flush=True)
    flush()

    log = pd.read_csv(clips_path) if clips_path.exists() else pd.DataFrame()
    if len(log):                                       # los errores se reintentan: vale el ultimo
        last = log.drop_duplicates("record_id", keep="last")
        print(f"\nclips: {last.status.value_counts().to_dict()}")
    n_det = sum(1 for _ in det_path.open()) - 1 if det_path.exists() else 0
    print(f"detecciones >= {args.min_conf}: {n_det:,} -> {det_path}")
    if args.embeddings:
        n_win = consolidate_embeddings(outdir)
        if n_win:
            print(f"embeddings: {n_win:,} ventanas x 1024-d -> {outdir/'embeddings.npz'}")

    (outdir / "run_config.json").write_text(json.dumps({
        "model": "BirdNET-Analyzer V2.4", "min_conf": args.min_conf,
        "root": str(root), "frame": args.frame, "n_clips_this_run": int(n),
        "embeddings": args.embeddings,
        "lifeplan_decoder": "src/lifeplan_dat.py (header 432 B, XOR 0x55)",
        "note": "sin filtro geografico: las grabadoras no tienen coordenadas todavia",
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
