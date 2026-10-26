#!/usr/bin/env python3
"""Lector del formato `.DAT` de LIFEPLAN (AudioMoth con `enableProprietaryFileFormat: 1`).

El formato se resolvio el 23 sep 2026 sobre `20221009_190000.DAT` (deployment
`20221009_PU9JWW_A`). Es el mismo header que AudioMoth escribe en sus WAV, sin el
envoltorio RIFF, y con el audio ofuscado byte a byte con XOR 0x55:

    0x000   8 B   magic b"LIFEPLAN"
    0x008   4 B   uint32 LE  sample rate (48000 en el canal estandar)
    0x00C 384 B   comentario de AudioMoth, ASCII null-padded (hora UTC, device,
                  ganancia, bateria, temperatura)
    0x18C  32 B   artista, "AudioMoth <device id>"
    0x1AC   4 B   uint32 LE  bytes de payload hasta EOF
    0x1B0   ...   payload: PCM int16 LE mono, cada byte XOR 0x55

Por que se sabe que la clave es 0x55: en el payload crudo los bytes altos de cada
muestra se agrupan en 0x55/0x54/0x57 y 0xAA/0xAB/0xA8, que son 0x00/0x01/0x02 y
0xFF/0xFE/0xFD (audio de baja amplitud alrededor de cero) con XOR 0x55. Un barrido
de las 256 claves posibles, midiendo la suavidad de la senal, elige 0x55 para el
byte alto y para el bajo. Decodificado: RMS 7 % de escala (crudo: 67 %), 90 % de
la energia bajo 10 kHz, espectrograma con bandas de insectos, y BirdNET lo lee y
devuelve embeddings.

`check_key()` repite la deteccion por archivo. Si algun `.DAT` no da 0x55, el
runner lo marca en vez de decodificarlo en silencio con la clave equivocada.

Los archivos con sufijo `T` (`20221006_000105T.DAT`) son del canal oportunista del
CONFIG.txt: disparo por umbral, 384 kHz, maximo 180 s y 1024 MiB por noche. El
sample rate se lee del header, nunca se asume.

Uso
---
    python src/lifeplan_dat.py --info  ARCHIVO.DAT [...]
    python src/lifeplan_dat.py -o salida/ ARCHIVO.DAT [...]     # escribe WAV
"""
from __future__ import annotations

import argparse
import re
import struct
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MAGIC = b"LIFEPLAN"
XOR_KEY = 0x55
HEADER_LEN = 0x1B0                      # 432 B
_OFF_RATE, _OFF_COMMENT, _OFF_ARTIST, _OFF_SIZE = 0x008, 0x00C, 0x18C, 0x1AC
_CHUNK = 1 << 24                        # 16 MiB por bloque al convertir

_RE_TIME = re.compile(r"Recorded at (\d{2}:\d{2}:\d{2}) (\d{2}/\d{2}/\d{4}) \(UTC\)")
_RE_GAIN = re.compile(r"at ([a-z-]+) gain")
_RE_BATT = re.compile(r"battery state was ([\d.]+)V")
_RE_TEMP = re.compile(r"temperature was (-?[\d.]+)C")


class NotLifeplan(ValueError):
    """El archivo no empieza con el magic LIFEPLAN."""


def _cstr(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


def read_header(path: str | Path) -> dict:
    """Metadatos del header, sin tocar el audio. Son 432 B por archivo."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as fh:
        h = fh.read(HEADER_LEN)
    if h[:8] != MAGIC:
        raise NotLifeplan(f"{path.name}: magic {h[:8]!r}, se esperaba {MAGIC!r}")

    sample_rate = struct.unpack_from("<I", h, _OFF_RATE)[0]
    payload = struct.unpack_from("<I", h, _OFF_SIZE)[0]
    comment = _cstr(h[_OFF_COMMENT:_OFF_ARTIST])
    artist = _cstr(h[_OFF_ARTIST:_OFF_SIZE])
    if size - payload != HEADER_LEN:
        raise ValueError(f"{path.name}: header de {size - payload} B, se esperaban "
                         f"{HEADER_LEN} (tamano {size}, payload declarado {payload})")

    out = {
        "file": path.name,
        "sample_rate": sample_rate,
        "n_samples": payload // 2,
        "duration_s": payload / 2 / sample_rate if sample_rate else None,
        "device_id": artist.removeprefix("AudioMoth ").strip() or None,
        "triggered": path.stem.upper().endswith("T"),
        "recorded_utc": None, "gain": None, "battery_v": None, "temperature_c": None,
        "comment": comment,
    }
    if m := _RE_TIME.search(comment):
        out["recorded_utc"] = datetime.strptime(
            f"{m[1]} {m[2]}", "%H:%M:%S %d/%m/%Y").replace(tzinfo=timezone.utc)
    if m := _RE_GAIN.search(comment):
        out["gain"] = m[1]
    if m := _RE_BATT.search(comment):
        out["battery_v"] = float(m[1])
    if m := _RE_TEMP.search(comment):
        out["temperature_c"] = float(m[1])
    return out


def _payload(path: Path) -> np.memmap:
    return np.memmap(path, dtype=np.uint8, mode="r", offset=HEADER_LEN)


def check_key(path: str | Path, n_bytes: int = 1 << 20) -> int:
    """Clave XOR mas probable para este archivo, estimada del byte alto.

    En audio real el byte alto de int16 se concentra en 0x00 y 0xFF (valores
    chicos alrededor de cero). Con XOR k esos dos valores pasan a k y k^0xFF, asi
    que la clave es el k que maximiza count(k) + count(k ^ 0xFF).
    """
    hi = np.asarray(_payload(Path(path))[1:n_bytes:2])
    counts = np.bincount(hi, minlength=256)
    return int(np.argmax(counts + counts[np.arange(256) ^ 0xFF]))


def read_audio(path: str | Path, key: int = XOR_KEY) -> tuple[np.ndarray, int]:
    """(int16 mono, sample_rate). Carga todo en memoria: para los archivos de
    horas usar `to_wav`, que convierte por bloques."""
    hdr = read_header(path)
    raw = np.asarray(_payload(Path(path))) ^ np.uint8(key)
    return raw.view("<i2"), hdr["sample_rate"]


def to_wav(path: str | Path, out: str | Path, key: int = XOR_KEY) -> dict:
    """Decodifica a WAV PCM 16 bit por bloques de 16 MiB. Devuelve el header."""
    hdr = read_header(path)
    src = _payload(Path(path))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(hdr["sample_rate"])
        for i in range(0, len(src), _CHUNK):          # _CHUNK es par: no parte muestras
            w.writeframes((np.asarray(src[i:i + _CHUNK]) ^ np.uint8(key)).tobytes())
    tmp.replace(out)                                   # nunca queda un WAV a medias
    return hdr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--info", action="store_true", help="solo imprime el header y la clave")
    ap.add_argument("-o", "--out", type=Path, default=Path("."), help="carpeta de salida")
    args = ap.parse_args()

    bad = 0
    for f in args.files:
        try:
            hdr = read_header(f)
            key = check_key(f)
        except (NotLifeplan, ValueError) as e:
            print(f"ERROR {e}", file=sys.stderr)
            bad += 1
            continue
        flag = "" if key == XOR_KEY else f"  <-- clave detectada 0x{key:02X}, no 0x55"
        print(f"{f.name}: {hdr['sample_rate']} Hz, {hdr['duration_s']:.2f} s, "
              f"device {hdr['device_id']}, {hdr['recorded_utc']:%Y-%m-%d %H:%M:%S} UTC, "
              f"gain {hdr['gain']}, {hdr['battery_v']} V, {hdr['temperature_c']} C, "
              f"{'disparo' if hdr['triggered'] else 'ciclo'}{flag}")
        if key != XOR_KEY:
            bad += 1
        elif not args.info:
            dst = args.out / (f.stem + ".wav")
            to_wav(f, dst)
            print(f"  -> {dst}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
