"""Fecha de captura del EXIF de cada foto y video del Dropbox de TBS.

Corre **en la H200**, contra la copia del Dropbox en `/NAS` (NFS del Synology de
Daniel). Solo lee: abre cada archivo en modo lectura, lee la cabecera con `pread`
y no escribe nada ni en `/NAS` ni en disco. No necesita dependencias: la H200 no
tiene PIL ni exiftool.

    ssh h200 'python3 - --root /NAS' < pipeline/exif_nas.py | gzip > ../tbs-exif-nas-AAAA-MM-DD.tsv.gz

Salida TSV, una fila por archivo:
    ruta (relativa a --root, empieza con /)  tipo  fecha  marca  modelo  error

- JPEG: `DateTimeOriginal` (0x9003) del IFD Exif; si no, `DateTime` (0x0132).
- AVI: chunk `IDIT` (Reconyx, Bushnell, Browning lo escriben ahi).
- MP4/MOV: `creation_time` de `mvhd`. Muchas camaras lo dejan en cero o en UTC:
  se marca aparte (`tipo = mvhd`) para no mezclarlo con el EXIF.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

EXT_JPG = {".jpg", ".jpeg"}
EXT_AVI = {".avi"}
EXT_MP4 = {".mp4", ".mov", ".m4v"}
HEAD = 64 * 1024


def _read(fd, off, n):
    return os.pread(fd, n, off)


def _tiff_dates(t: bytes):
    """TIFF embebido en APP1 -> (fecha, marca, modelo)."""
    if t[:2] == b"II":
        e = "<"
    elif t[:2] == b"MM":
        e = ">"
    else:
        return None, None, None

    def ifd(off):
        if off + 2 > len(t):
            return {}
        n = struct.unpack(e + "H", t[off:off + 2])[0]
        out = {}
        for i in range(min(n, 512)):
            p = off + 2 + 12 * i
            if p + 12 > len(t):
                break
            tag, typ, cnt = struct.unpack(e + "HHI", t[p:p + 8])
            val = t[p + 8:p + 12]
            out[tag] = (typ, cnt, val)
        return out

    def ascii_(ent):
        typ, cnt, val = ent
        if typ != 2:
            return None
        if cnt <= 4:
            raw = val[:cnt]
        else:
            o = struct.unpack(e + "I", val)[0]
            raw = t[o:o + cnt]
        return raw.split(b"\0", 1)[0].decode("ascii", "replace").strip() or None

    ifd0 = ifd(struct.unpack(e + "I", t[4:8])[0])
    make = ascii_(ifd0[0x010F]) if 0x010F in ifd0 else None
    model = ascii_(ifd0[0x0110]) if 0x0110 in ifd0 else None
    dt = None
    if 0x8769 in ifd0:
        sub = ifd(struct.unpack(e + "I", ifd0[0x8769][2])[0])
        for tag in (0x9003, 0x9004):
            if tag in sub:
                dt = ascii_(sub[tag])
                if dt:
                    break
    if not dt and 0x0132 in ifd0:
        dt = ascii_(ifd0[0x0132])
    return dt, make, model


def jpeg(fd):
    b = _read(fd, 0, HEAD)
    if b[:2] != b"\xff\xd8":
        return "jpg", None, None, None, "no_jpeg"
    p = 2
    while p + 4 <= len(b):
        if b[p] != 0xFF:
            return "jpg", None, None, None, "sin_marker"
        mk = b[p + 1]
        ln = struct.unpack(">H", b[p + 2:p + 4])[0]
        if mk == 0xE1:
            seg = b[p + 4:p + 2 + ln]
            if len(seg) < ln - 2:
                seg = _read(fd, p + 4, ln - 2)
            if seg[:6] == b"Exif\0\0":
                dt, make, model = _tiff_dates(seg[6:])
                return "exif", dt, make, model, None if dt else "exif_sin_fecha"
        if mk in (0xDA, 0xD9):
            break
        p += 2 + ln
    return "jpg", None, None, None, "sin_exif"


def avi(fd):
    b = _read(fd, 0, HEAD)
    if b[:4] != b"RIFF":
        return "avi", None, None, None, "no_riff"
    i = b.find(b"IDIT")
    if i < 0:
        return "avi", None, None, None, "sin_idit"
    n = struct.unpack("<I", b[i + 4:i + 8])[0]
    s = b[i + 8:i + 8 + n].split(b"\0", 1)[0].decode("ascii", "replace").strip()
    return "idit", s or None, None, None, None if s else "idit_vacio"


def mp4(fd):
    b = _read(fd, 0, HEAD)
    i = b.find(b"mvhd")
    if i < 0:
        size = os.fstat(fd).st_size
        tail = _read(fd, max(0, size - 4 * HEAD), 4 * HEAD)   # moov al final
        j = tail.find(b"mvhd")
        if j < 0:
            return "mvhd", None, None, None, "sin_mvhd"
        b, i = tail, j
    ver = b[i + 4]
    if ver == 1:
        secs = struct.unpack(">Q", b[i + 8:i + 16])[0]
    else:
        secs = struct.unpack(">I", b[i + 8:i + 12])[0]
    if secs == 0:
        return "mvhd", None, None, None, "mvhd_cero"
    t = datetime(1904, 1, 1) + timedelta(seconds=secs)
    return "mvhd", t.strftime("%Y:%m:%d %H:%M:%S"), None, None, None


def one(path, root):
    ext = os.path.splitext(path)[1].lower()
    fn = jpeg if ext in EXT_JPG else avi if ext in EXT_AVI else mp4
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            kind, dt, make, model, err = fn(fd)
        finally:
            os.close(fd)
    except Exception as ex:                      # archivo truncado, permisos, etc.
        kind, dt, make, model, err = "error", None, None, None, type(ex).__name__
    rel = path[len(root):]
    clean = lambda s: "" if s is None else str(s).replace("\t", " ").replace("\n", " ")
    return "\t".join([rel, kind, clean(dt), clean(make), clean(model), clean(err)])


def walk(root, dirs):
    for d in dirs:
        for base, subdirs, files in os.walk(os.path.join(root, d)):
            subdirs[:] = [s for s in subdirs if s != "#recycle"]
            for f in files:
                if f.startswith("._"):
                    continue
                if os.path.splitext(f)[1].lower() in EXT_JPG | EXT_AVI | EXT_MP4:
                    yield os.path.join(base, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/NAS")
    ap.add_argument("--dirs", nargs="*", default=["INVESTIGACIÓN TBS", "MULTIMEDIA"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    paths = walk(a.root, a.dirs)
    if a.limit:
        paths = (p for i, p in zip(range(a.limit), paths))
    out = sys.stdout
    out.write("ruta\ttipo\tfecha\tmarca\tmodelo\terror\n")
    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for line in ex.map(lambda p: one(p, a.root), paths, chunksize=64):
            out.write(line + "\n")
            n += 1
            if n % 20000 == 0:
                print(f"{n:,}", file=sys.stderr, flush=True)
    print(f"total {n:,}", file=sys.stderr)


if __name__ == "__main__":
    main()
