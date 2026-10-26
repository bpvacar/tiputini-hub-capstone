"""Fecha de captura de cada archivo del Dropbox de TBS, desde su ruta y su nombre.

Cada archivo recibe un **intervalo** `[time_min, time_max]` donde la captura cae,
un punto `event_time`, la procedencia (`time_source`), la resolucion
(`time_precision`) y el texto que la produjo (`time_evidence`). Una carpeta
`Pictures 2015` dice "en algun momento de 2015": se guarda como el intervalo de ese
año, no como el 1 de enero.

Las reglas salen de mirar el inventario completo, y las convenciones ambiguas se
verificaron contra carpetas donde los archivos traen hora del grabador (sep 2026):

- **Una fecha en la carpeta de una camara o grabadora es la del retiro de la
  tarjeta**, no la de captura. En las 2010 del proyecto jaguares
  (`P150-A-10-07-10`) y en las 68 carpetas de audio LIFEPLAN, el ultimo archivo
  cae el mismo dia de la carpeta o antes. Las fotos de esa visita caen entre la
  visita anterior de la misma estacion y esta: `precision = service`.
- **LIFEPLAN escribe la fecha de cuatro formas.** `120422 PP0742` es MMDDYY (los
  clips terminan el 4 dic 2022), `20221127_PC5ZY3_A` es YYYYMMDD, y
  `20220611_PF3FEP_A` es **YYYYDDMM** (clips hasta el 6 nov, no el 11 jun). Las
  camaras (`LNUB7P 260323`) usan DDMMYY desde feb 2023 y MMDDYY en dic–ene. Las
  ambiguas se resuelven contra las fechas de visita verificadas con audio, y si no,
  por la convencion de la epoca (DDMMYY).
- **`2026.01-03` es un rango de meses**, no el 3 de enero.
- **`01160006.JPG` es MMDD + contador** (Browning/Bushnell); el año lo pone la
  carpeta, y si el mes cae despues del retiro es del año anterior.
- Si el reloj de la camara contradice la carpeta (fotos de 2008 en una tarjeta
  retirada en 2010), **gana la carpeta** y queda `time_note = reloj_inconsistente`.

Las carpetas cuya fecha no es de captura (tarjetas entregadas, respaldos de GPS,
etiquetas de SD, premios, cursos) se saltan.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

PLAUSIBLE = (pd.Timestamp("1970-01-01"), pd.Timestamp("2026-09-03"))
LIFEPLAN_WINDOW = (pd.Timestamp("2022-09-01"), pd.Timestamp("2023-12-31"))
# Holgura para retiros: una carpeta "2026.03" traia fotos hasta el 3 de abril.
SLACK = pd.Timedelta(days=15)
# Duplicados entre visitas corren el reloj unas semanas; un reloj sin configurar,
# años. Por debajo de esto gana el reloj; por encima, la carpeta.
CLOCK_TOL = pd.Timedelta(days=180)
DAY = pd.Timedelta(days=1)
EPS = pd.Timedelta(seconds=1)

_MON = {
    "ene": 1, "enero": 1, "jan": 1, "january": 1,
    "feb": 2, "febrero": 2, "february": 2,
    "mar": 3, "marzo": 3, "march": 3,
    "abr": 4, "abril": 4, "apr": 4, "april": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "junio": 6, "june": 6,
    "jul": 7, "julio": 7, "july": 7,
    "ago": 8, "agosto": 8, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "set": 9, "septiembre": 9, "setiembre": 9, "september": 9,
    "oct": 10, "octubre": 10, "october": 10,
    "nov": 11, "noviembre": 11, "november": 11,
    "dic": 12, "diciembre": 12, "dec": 12, "december": 12,
}
_MON_RE = "|".join(sorted(_MON, key=len, reverse=True))

# Carpetas con la fecha mal tipeada. Cada una verificada a mano.
MANUAL_SERVICE = {
    # 7 digitos; las otras camaras se visitaron el 26 feb 2023
    "LPOFZ9 2702023": pd.Timestamp("2023-02-27"),
    # 5 digitos; el 8 ene 2023 hubo visita (audio de 5 grabadoras retirado ese dia)
    "LGCDXE 01823": pd.Timestamp("2023-01-08"),
}
# Variantes de OCR / tipeo del mismo codigo de camara LIFEPLAN
CAMERA_ALIASES = {"L49WMD": "L4W9MD", "LKLL6R": "LXLL6R", "L1Y3YK": "L1YEYK", "PB80W6": "PBSOW6",
                  "PBS0WS": "PBSOW6"}


def _ts(y, m, d=1, H=0, M=0, S=0):
    try:
        t = pd.Timestamp(int(y), int(m), int(d), int(H), int(M), int(S))
    except (ValueError, TypeError):
        return None
    return t if PLAUSIBLE[0] <= t <= PLAUSIBLE[1] else None


def _yy(y2: str) -> int:
    return 2000 + int(y2)


def _day_end(t):
    return t + DAY - EPS


def _month_end(t):
    return t + pd.offsets.MonthEnd(0) + DAY - EPS


@dataclass
class Hit:
    tmin: pd.Timestamp | None
    tmax: pd.Timestamp | None
    source: str
    precision: str
    evidence: str
    station: str | None = None                       # visitas de servicio
    cands: list = field(default_factory=list)        # LIFEPLAN: lecturas posibles de la fecha


# ----------------------------------------------------------------- nombre de archivo
_F_YMD_HMS = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?!\d)")
_F_DJI = re.compile(r"DJI_((?:19|20)\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)")
_F_ISO = re.compile(r"(?<!\d)((?:19|20)\d{2})[-._](\d{2})[-._](\d{2})(?!\d)"
                    r"(?:\D{1,4}(\d{2})[.:\-](\d{2})[.:\-](\d{2}))?")
# CS-A-05-01-20-1832-Tapter.jpg · HS-C-08-02-07-145543-Taypec.JPG   (YY-MM-DD-HHMM[SS])
_F_CT = re.compile(r"(?<!\d)(\d{2})-(\d{2})-(\d{2})-(\d{2})(\d{2})(\d{2})?(?!\d)")
# PS-A-050116-1528-Alosen.jpg   (YYMMDD-HHMM)
_F_CT6 = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})-(\d{2})(\d{2})(?!\d)")
# Hawk 10-09-14 14-30.AVI   (DD-MM-YY H-MM; "RB Deer 31-07-13" descarta YY-MM-DD)
_F_VID = re.compile(r"(?<![\d-])(\d{2})-(\d{2})-(\d{2}) (\d{1,2})-(\d{2})(?=\D*\.\w+$)")
# Parrots-SaltlickII-feb-03-14-vid100.AVI · SpiMon-Salt-II-Closeup-may-22-2014-(16-13).AVI
_F_MONNAME = re.compile(rf"(?i)(?<![a-z])({_MON_RE})-(\d{{1,2}})-(\d{{4}}|\d{{2}})(?!\d)"
                        r"(?:-\((\d{2})-(\d{2})\))?")
_F_YMD = re.compile(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)")
_F_YM = re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{2})(?![\d-])")
# 01160006.JPG: MMDD + contador. El año lo pone la carpeta.
F_MMDD = re.compile(r"^(\d{2})(\d{2})\d{4}(?: \d+)?\.(?:jpe?g|mp4|avi)$", re.I)


def from_filename(name: str) -> Hit | None:
    m = _F_YMD_HMS.search(name) or _F_DJI.search(name)
    if m and (t := _ts(*m.groups())) is not None:
        return Hit(t, t, "filename", "second", m.group(0))
    m = _F_CT.search(name)
    if m:
        y, mo, d, H, M, S = m.groups()
        if (t := _ts(_yy(y), mo, d, H, M, S or 0)) is not None:
            return Hit(t, t, "filename", "second" if S else "minute", m.group(0))
    m = _F_CT6.search(name)
    if m:
        y, mo, d, H, M = m.groups()
        if (t := _ts(_yy(y), mo, d, H, M)) is not None:
            return Hit(t, t, "filename", "minute", m.group(0))
    m = _F_VID.search(name)
    if m:
        d, mo, y, H, M = m.groups()
        if (t := _ts(_yy(y), mo, d, H, M)) is not None:
            return Hit(t, t, "filename", "minute", m.group(0))
    m = _F_MONNAME.search(name)
    if m:
        mon, d, y, H, M = m.groups()
        y = int(y) if len(y) == 4 else _yy(y)
        if (t := _ts(y, _MON[mon.lower()], d, H or 0, M or 0)) is not None:
            if H:
                return Hit(t, t, "filename", "minute", m.group(0))
            return Hit(t, _day_end(t), "filename", "day", m.group(0))
    m = _F_ISO.search(name)
    if m:
        y, mo, d, H, M, S = m.groups()
        if H and (t := _ts(y, mo, d, H, M, S)) is not None:
            return Hit(t, t, "filename", "second", m.group(0))
        if (t := _ts(y, mo, d)) is not None:
            return Hit(t, _day_end(t), "filename", "day", m.group(0))
    m = _F_YMD.search(name)
    if m and (t := _ts(*m.groups())) is not None:
        return Hit(t, _day_end(t), "filename", "day", m.group(0))
    m = _F_YM.search(name)
    if m and (t := _ts(*m.groups())) is not None:
        return Hit(t, _month_end(t), "filename", "month", m.group(0))
    return None


# ------------------------------------------------------------------------ carpetas
_BLOCK = re.compile(r"entregad|respaldo -|- respaldo|sandisk|premio|curso_", re.I)

_P_DJI = re.compile(r"DJI_((?:19|20)\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(?!\d)")
_P_LP_A = re.compile(r"^(?P<code>[A-Z0-9]{6})\s+(?P<d>\d{5,8})$")
_P_LP_B = re.compile(r"^(?P<d>\d{6,8})[_ ](?P<code>[A-Z0-9]{6})(?:_A)?(?: \(\d+\))?$")
_P_ST = re.compile(r"^(?P<st>[A-Z]{1,2}\s?\d+(?:-\d+)?-[AB])-(?P<y>\d{2})-(?P<m>\d{2})-(?P<d>\d{2})\b")
_P_MRANGE = re.compile(r"(?<!\d)((?:19|20)\d{2})\.(0[1-9]|1[0-2])-(0[1-9]|1[0-2])(?![.\d])")
_P_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[.\-_/](0[1-9]|1[0-2])(?:[.\-_/](0[1-9]|[12]\d|3[01]))?(?!\d)")
_P_DMY = re.compile(r"^(?P<d>\d{6}|\d{8})[a-z]?\s+(?P<st>.+)$")
_P_DMY_DASH = re.compile(r"^(\d{2})-(\d{2})-(\d{2})(?:\s|$)")
# Insectos: "31.01.25 (1 night)"
_P_DMY_DOT = re.compile(r"^(\d{2})\.(\d{2})\.(\d{2})(?:\s|$)")
# Mes sin año: "7.- Julio" · "01 Enero". El año lo pone una carpeta mas arriba.
_P_MONONLY = re.compile(rf"(?i)^(?:\d{{1,2}}[.\-\s]*)*(?P<mon>{_MON_RE})$")
_MEDIA = re.compile(r"\.(?:jpe?g|png|avi|mp4|mov|mts)$", re.I)
_P_MONNAME = re.compile(
    rf"(?i)(?:(?<!\d)(?P<d1>\d{{1,2}})(?:\s*(?:-|y)\s*(?P<d2>\d{{1,2}}))?\s+)?"
    rf"(?<![a-z])(?P<mon>{_MON_RE})(?![a-z])[\s_,-]*(?:(?P<d3>\d{{1,2}})[\s_,-]+)?"
    r"(?P<y>(?:19|20)\d{2})(?!\d)")
_P_RANGE = re.compile(r"(?<![A-Za-z0-9])((?:19|20)\d{2})\s*[-_]\s*((?:19|20)\d{2})(?!\d)")
_P_YEAR = re.compile(r"(?<![A-Za-z0-9])((?:19|20)\d{2})(?!\d)")


def _lp_code(code: str) -> str:
    c = code.upper()
    c = CAMERA_ALIASES.get(c, c)
    return c.replace("O", "0")


def _lp_candidates(d: str) -> list[pd.Timestamp]:
    """Todas las lecturas posibles de la fecha de una carpeta LIFEPLAN."""
    if len(d) == 6:
        c = [_ts(_yy(d[4:]), d[2:4], d[:2]), _ts(_yy(d[4:]), d[:2], d[2:4])]      # DDMMYY, MMDDYY
    elif len(d) == 8:
        c = [_ts(d[:4], d[4:6], d[6:]), _ts(d[:4], d[6:], d[4:6])]                # YYYYMMDD, YYYYDDMM
    else:
        c = []
    c = [t for t in dict.fromkeys(c) if t is not None and LIFEPLAN_WINDOW[0] <= t <= LIFEPLAN_WINDOW[1]]
    return c


def from_segment(seg: str, deeper: str | None) -> Hit | None:
    """Fecha de un segmento de carpeta. `deeper` es el segmento de abajo (la
    camara, cuando la carpeta es un respaldo por fecha)."""
    m = _P_DJI.search(seg)
    if m and (t := _ts(*m.groups())) is not None:
        return Hit(t, t, "path", "minute", m.group(0))
    m = _P_LP_A.match(seg) or _P_LP_B.match(seg)
    if m:
        st = "LP-" + _lp_code(m.group("code"))
        if seg in MANUAL_SERVICE:
            return Hit(None, None, "path_service", "service", seg, st, [MANUAL_SERVICE[seg]])
        c = _lp_candidates(m.group("d"))
        if c:
            return Hit(None, None, "path_service", "service", seg, st, c)
        return None
    m = _P_ST.match(seg)
    if m and (t := _ts(_yy(m.group("y")), m.group("m"), m.group("d"))) is not None:
        return Hit(None, _day_end(t), "path_service", "service", m.group(0), "CT-" + m.group("st").replace(" ", ""))
    m = _P_MRANGE.search(seg)
    if m:
        y, m0, m1 = m.groups()
        t0, t1 = _ts(y, m0), _ts(y, m1)
        if t0 is not None and t1 is not None and t1 >= t0:
            st = "BK-" + deeper if deeper else None
            return Hit(t0, _month_end(t1), "path", "months", m.group(0), st)
    m = _P_DATE.search(seg)
    if m:
        y, mo, d = m.groups()
        if (t := _ts(y, mo, d or 1)) is not None:
            st = "BK-" + deeper if deeper else None
            if d:
                return Hit(t, _day_end(t), "path", "day", m.group(0), st)
            return Hit(t, _month_end(t), "path", "month", m.group(0), st)
    m = _P_DMY.match(seg)
    if m:
        s = m.group("d")
        if len(s) == 8:
            t = _ts(s[4:], s[2:4], s[:2])
        else:   # OFFSPRING: todas las no ambiguas son DDMMYY
            t = _ts(_yy(s[4:]), s[2:4], s[:2]) or _ts(_yy(s[4:]), s[:2], s[2:4])
        if t is not None:
            return Hit(None, _day_end(t), "path_service", "service", seg, "OF-" + m.group("st").strip().lower())
    m = _P_DMY_DASH.match(seg) or _P_DMY_DOT.match(seg)
    if m:
        d, mo, y = m.groups()
        if (t := _ts(_yy(y), mo, d)) is not None:
            return Hit(t, _day_end(t), "path", "day", m.group(0))
    m = _P_MONNAME.search(seg)
    if m:
        y, mo = int(m.group("y")), _MON[m.group("mon").lower()]
        d1 = m.group("d1") or m.group("d3")
        if d1:
            t0 = _ts(y, mo, d1)
            t1 = _ts(y, mo, m.group("d2")) if m.group("d2") else t0
            if t0 is not None and t1 is not None:
                return Hit(t0, _day_end(t1), "path", "day", m.group(0))
        if (t := _ts(y, mo)) is not None:
            return Hit(t, _month_end(t), "path", "month", m.group(0))
    m = _P_RANGE.search(seg)
    if m:
        y0, y1 = int(m.group(1)), int(m.group(2))
        t0, t1 = _ts(y0, 1), _ts(y1, 12, 31, 23, 59, 59)
        if 0 < y1 - y0 <= 25 and t0 is not None and t1 is not None:
            return Hit(t0, t1, "path", "years", m.group(0))
    m = _P_YEAR.search(seg)
    if m:
        t0, t1 = _ts(m.group(1), 1), _ts(m.group(1), 12, 31, 23, 59, 59)
        if t0 is not None and t1 is not None:
            return Hit(t0, t1, "path", "year", m.group(0))
    return None


_CAMERA_CTX = re.compile(r"c[aá]mara|camera|trap", re.I)


def from_path(path: str) -> tuple[Hit | None, Hit | None]:
    """(nombre de archivo, carpeta con fecha).

    Gana la carpeta mas profunda con fecha; una mas alta solo la reemplaza si su
    intervalo es mas angosto y cabe dentro (`2026.01-03/.../Pictures 2026`).
    En contexto de camara trampa, una fecha de carpeta con la camara debajo
    (`Respaldos por meses/2026.01.27/M3350V`) es la del retiro, no la de captura.
    """
    parts = path.split("/")
    fn = from_filename(parts[-1])
    camera = bool(_CAMERA_CTX.search(path))
    folder = None
    month_only = None
    dirs = parts[1:-1]
    for i in range(len(dirs) - 1, -1, -1):
        seg = dirs[i]
        if _BLOCK.search(seg):
            continue
        h = from_segment(seg, dirs[i + 1] if i + 1 < len(dirs) else None)
        if h is None:
            m = _P_MONONLY.match(seg.strip())
            if m and folder is None and month_only is None:
                month_only = (_MON[m.group("mon").lower()], seg)
            continue
        if month_only and h.precision == "year":
            t = _ts(h.tmin.year, month_only[0])
            if t is not None:
                h = Hit(t, _month_end(t), "path", "month", f"{month_only[1]} + {h.evidence}")
            month_only = None
        if h.station and h.station.startswith("BK-"):
            if camera and h.precision in ("day", "month", "months"):
                h.source = "path_service"
                h.precision = "service"
                h.tmin = None
            else:
                h.station = None
        if folder is None:
            folder = h
            if folder.source == "path_service":
                break
            continue
        if (h.source == "path" and h.tmin is not None and folder.tmin is not None
                and h.tmin >= folder.tmin and h.tmax <= folder.tmax
                and (h.tmax - h.tmin) < (folder.tmax - folder.tmin)):
            folder = h
    return fn, folder


# ----------------------------------------------------------------------- resolucion
def _choose_lp(h: Hit, clip_max: pd.Timestamp | None, visits: set) -> tuple[pd.Timestamp | None, str | None]:
    c = h.cands
    if len(c) == 1:
        return c[0], None
    if clip_max is not None and not pd.isna(clip_max):
        ok = [t for t in c if t >= clip_max.normalize() - DAY]
        if ok:
            return min(ok, key=lambda t: t - clip_max.normalize()), None
    hit = [t for t in c if t in visits]
    if len(hit) == 1:
        return hit[0], "fecha_ambigua_resuelta_por_visita"
    # DDMMYY es la primera lectura de 6 digitos y la convencion desde feb 2023
    return c[0], "fecha_ambigua_resuelta_por_convencion"


def capture_times(paths: pd.Series) -> pd.DataFrame:
    """Una fila por ruta: event_time, time_min, time_max, time_source,
    time_precision, time_evidence, time_note."""
    paths = paths.reset_index(drop=True)
    hits = [from_path(p) for p in paths]
    fn = [h[0] for h in hits]
    fo = [h[1] for h in hits]
    # Las carpetas LIFEPLAN y de servicio se comparten entre archivos: cada Hit se
    # resuelve una vez por carpeta, asi que se trabaja sobre copias independientes.
    fo = [None if o is None else Hit(o.tmin, o.tmax, o.source, o.precision, o.evidence,
                                     o.station, list(o.cands)) for o in fo]

    # 1. LIFEPLAN: elegir la lectura de cada carpeta. Con audio adentro, la que
    #    cae justo despues del ultimo clip; sin audio, la que coincide con una visita.
    seg_clip: dict[str, pd.Timestamp] = {}
    for f, o in zip(fn, fo):
        if o is not None and o.cands and f is not None and f.source == "filename":
            if o.evidence not in seg_clip or f.tmax > seg_clip[o.evidence]:
                seg_clip[o.evidence] = f.tmax
    visits: set = set()
    chosen: dict[str, tuple] = {}
    lp_hits = {o.evidence: o for o in fo if o is not None and o.cands}
    for seg, h in lp_hits.items():
        if seg in seg_clip:
            t, _ = _choose_lp(h, seg_clip[seg], set())
            chosen[seg] = (t, None)
            visits.add(t)
        elif len(h.cands) == 1:
            chosen[seg] = (h.cands[0], None)
            visits.add(h.cands[0])
    for seg, h in lp_hits.items():
        if seg not in chosen:
            chosen[seg] = _choose_lp(h, None, visits)
    for o in fo:
        if o is not None and o.cands:
            t, _ = chosen[o.evidence]
            o.tmax = _day_end(t)

    # 2. intervalos de servicio: la visita anterior de la misma estacion
    svc: dict[str, set] = {}
    for o in fo:
        if o is not None and o.source == "path_service" and o.station:
            svc.setdefault(o.station, set()).add(o.tmax)
    prev: dict[tuple, pd.Timestamp] = {}
    for st, ts in svc.items():
        ts = sorted(ts)
        for a, b in zip(ts[:-1], ts[1:]):
            prev[(st, b)] = a + EPS
    for o in fo:
        if o is not None and o.source == "path_service":
            o.tmin = prev.get((o.station, o.tmax))
            if o.tmin is None:
                o.precision = "service_open"

    # 3. combinar nombre y carpeta
    out = []
    for p, f, o in zip(paths, fn, fo):
        note = None
        if o is not None and o.cands:
            note = chosen[o.evidence][1]
        name = p.rsplit("/", 1)[-1]
        if f is None and o is not None:
            m = F_MMDD.match(name)
            if m and o.tmax is not None:
                ref = o.tmax
                t = _ts(ref.year, m.group(1), m.group(2))
                if t is not None and t > ref + SLACK:
                    t = _ts(ref.year - 1, m.group(1), m.group(2))
                if t is not None:
                    f = Hit(t, _day_end(t), "filename_mmdd", "day", f"{m.group(1)}{m.group(2)} + {o.evidence}")
        if f is not None:
            # El reloj de la camara manda salvo que se salga por mas de medio año
            # del intervalo de su carpeta: ahi el reloj no estaba configurado.
            lo = (o.tmin - CLOCK_TOL) if (o is not None and o.tmin is not None) else None
            hi = (o.tmax + CLOCK_TOL) if (o is not None and o.tmax is not None) else None
            # Solo fotos y videos: un logger (`DATA_20230913.csv` en `Junio_2024/`)
            # vuelca todo su historial, y ahi la fecha del nombre es la correcta.
            # Y solo contra una carpeta de retiro: `Keith Hayward 2012/20110407-...mp4`
            # es un video de 2011 compartido en 2012, no un reloj mal puesto.
            if (_MEDIA.search(name) and o is not None and o.source == "path_service"
                    and ((lo is not None and f.tmin < lo) or (hi is not None and f.tmax > hi))):
                h, note = o, "reloj_inconsistente"
            else:
                h = f
        else:
            h = o
        if h is None:
            out.append((pd.NaT, pd.NaT, pd.NaT, "none", None, None, note))
            continue
        tmin = h.tmin if h.tmin is not None else pd.NaT
        tmax = h.tmax if h.tmax is not None else pd.NaT
        ev = tmin if not pd.isna(tmin) else tmax
        out.append((ev, tmin, tmax, h.source, h.precision, h.evidence, note))
    return pd.DataFrame(out, columns=["event_time", "time_min", "time_max", "time_source",
                                      "time_precision", "time_evidence", "time_note"])


# ---------------------------------------------------------------------------- EXIF
# `pipeline/exif_nas.py` lee el EXIF de la copia del Dropbox en la H200 (`/NAS`).
# El reloj de la camara vale lo mismo que un nombre de archivo con hora: se
# contrasta contra el intervalo de la carpeta con la misma tolerancia. Sin carpeta
# con fecha no hay contra que contrastarlo, y queda anotado.
EXACT = {"second", "minute"}
EXIF_KINDS = {"exif": "DateTimeOriginal", "idit": "AVI IDIT", "mvhd": "MP4 mvhd"}


def load_exif(path) -> pd.DataFrame:
    """TSV de `exif_nas.py` -> ruta NFC + fecha. Descarta relojes sin configurar."""
    import unicodedata
    e = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    e = e[e.fecha.ne("")].copy()
    e["t"] = pd.to_datetime(e.fecha.str.slice(0, 19), format="%Y:%m:%d %H:%M:%S", errors="coerce")
    e = e[e.t.between(pd.Timestamp("1995-01-01"), PLAUSIBLE[1])]
    e["ruta"] = e.ruta.map(lambda s: unicodedata.normalize("NFC", s))
    return e[["ruta", "tipo", "t", "marca", "modelo"]].drop_duplicates("ruta")


def apply_exif(cap: pd.DataFrame, paths: pd.Series, exif: pd.DataFrame) -> pd.DataFrame:
    import unicodedata
    cap = cap.copy()
    key = paths.reset_index(drop=True).map(lambda s: unicodedata.normalize("NFC", s))
    m = pd.DataFrame({"ruta": key}).merge(exif, on="ruta", how="left")
    t, kind = m["t"], m["tipo"]
    has = t.notna()

    prec = cap["time_precision"].fillna("")
    lo = cap["time_min"] - CLOCK_TOL
    hi = cap["time_max"] + CLOCK_TOL
    inside = (lo.isna() | (t >= lo)) & (hi.isna() | (t <= hi))
    bounded = cap["time_min"].notna() | cap["time_max"].notna()
    exact = prec.isin(EXACT)

    # 1. ya habia hora del nombre: se queda, y el EXIF solo sirve de control
    agree = has & exact & ((t - cap["event_time"]).abs() <= pd.Timedelta(hours=1))
    cap["exif_agrees"] = pd.Series(pd.NA, index=cap.index, dtype="boolean")
    cap.loc[has & exact, "exif_agrees"] = agree[has & exact]

    # 2. intervalo (dia, mes, año, retiro): el EXIF lo reemplaza si cae dentro.
    #    Contra un año de carpeta gana el reloj aunque caiga fuera, igual que con
    #    los nombres: `Pictures Study On and Off trails (2014)` son 5 386 fotos con
    #    EXIF de 2013, que es cuando se hizo el estudio. Solo una carpeta de retiro
    #    (intervalo entre visitas) le gana al reloj; `mvhd` nunca se usa sin contraste.
    svc = cap["time_source"].eq("path_service")
    clock = kind.isin(["exif", "idit"])
    use = has & ~exact & bounded & inside
    over = has & ~exact & bounded & ~inside & ~svc & clock
    # 3. sin fecha de carpeta: EXIF sin contraste (mvhd no, suele venir en UTC o en cero)
    bare = has & cap["time_source"].eq("none") & clock
    # 4. fuera del intervalo de un retiro: reloj sin configurar, se queda la carpeta
    off = has & ~exact & bounded & ~inside & (svc | ~clock)

    for sel, note in ((use, None), (over, "exif_contradice_año_de_carpeta"), (bare, "exif_sin_contraste")):
        cap.loc[sel, "event_time"] = t[sel]
        cap.loc[sel, "time_min"] = t[sel]
        cap.loc[sel, "time_max"] = t[sel]
        cap.loc[sel, "time_source"] = "exif"
        cap.loc[sel, "time_precision"] = "second"
        cap.loc[sel, "time_evidence"] = kind[sel].map(EXIF_KINDS)
        cap.loc[sel, "time_note"] = note
    cap.loc[off, "time_note"] = "exif_fuera_de_intervalo"
    cap["exif_time"] = t.values
    return cap
