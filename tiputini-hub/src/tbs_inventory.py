"""Lectura y parsing del inventario crudo del Dropbox de TBS.

Todo lo que sabe interpretar rutas, nombres de archivo y codigos de sitio vive
aqui. El resto del repo consume `load_inventory()` y las tablas normalizadas,
nunca el CSV crudo.

El CSV lo produjo un tercero (`tbs-dropbox-full-inventory-enriched-2026-09-02.csv`,
427 669 filas). Es **read-only**: no se reescribe ni se mueve.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

# The 242 MB inventory is not versioned; by default it sits next to the repository
# root. Set TBS_INVENTORY_CSV to read it from somewhere else.
DEFAULT_CSV = Path(os.environ.get(
    "TBS_INVENTORY_CSV",
    Path(__file__).resolve().parents[2] / "tbs-dropbox-full-inventory-enriched-2026-09-02.csv"))

# ---------------------------------------------------------------- audio specs
# Deducido de la aritmetica exacta de los tamanos: PCM 16-bit mono @ 48 kHz.
#
#   .DAT  5 760 488 B  = 488 + 60 s  x 96 000 B/s   (67 430 archivos)
#   .WAV 57 600 750 B  = 750 + 600 s x 96 000 B/s   (1 006 archivos)
#
# Los 488 bytes de cabecera son la firma del **WAV de AudioMoth** (RIFF + un
# chunk LIST/ICMT con el comentario de configuracion del grabador). O sea: los
# `.DAT` de LIFEPLAN son archivos WAV con la extension cambiada, y BirdNET los
# lee con solo renombrarlos. **Confirmar con `file` / `soxi` sobre una muestra
# antes de darlo por hecho.**
BYTES_PER_SECOND_48K_MONO16 = 96_000


def audio_duration_s(size_bytes: pd.Series) -> pd.Series:
    """Duracion nominal asumiendo PCM 48 kHz / 16 bit / mono.

    Inferida del tamano, no leida de la cabecera. La cabecera (488-750 B) pesa
    menos de 0.01 s, asi que se ignora y se redondea.
    """
    return (size_bytes / BYTES_PER_SECOND_48K_MONO16).round(2)


# ------------------------------------------------------- codigos de grabadora
# Las carpetas de LIFEPLAN traen el codigo del AudioMoth con variantes de OCR
# (O/0, S/6, 8/S) y de mayusculas. Sin canonizar, 11 grabadoras se cuentan como 17
# y el hold-out por sitio se rompe.
RECORDER_ALIASES = {
    "PBSOW6": "PBSOW6", "PBS0W6": "PBSOW6", "PBS0WS": "PBSOW6", "PB80W6": "PBSOW6",
    "PPO742": "PPO742", "PP0742": "PPO742",
    "PGZHGN": "PGZHGN",
    "PK9FPK": "PK9FPK",
    "PWGL5W": "PWGL5W",
    "PU9JWW": "PU9JWW",
    "PC5ZY3": "PC5ZY3",
    "PM6MG2": "PM6MG2",
    "PZ79MN": "PZ79MN",
    "PF3FEP": "PF3FEP",
}

# Carpetas de deployment en dos convenciones:
#   "20221127_PC5ZY3_A"  (YYYYMMDD_CODIGO_A)
#   "122522 PM6MG2"      (MMDDYY CODIGO)
_DEP_ISO = re.compile(r"^(?P<d>\d{8})_(?P<code>.+?)(?:_A)?$")
_DEP_US = re.compile(r"^(?P<d>\d{6})\s+(?P<code>.+)$")


def parse_lifeplan_deployment(folder: str) -> dict:
    """Nombre de carpeta -> {retrieval_date, recorder_id, position, raw}."""
    out = {"raw": folder, "retrieval_date": pd.NaT, "recorder_id": None,
           "position": None, "code_verbatim": None}
    m = _DEP_ISO.match(folder)
    if m:
        out["retrieval_date"] = pd.to_datetime(m.group("d"), format="%Y%m%d", errors="coerce")
        code = m.group("code")
    else:
        m = _DEP_US.match(folder)
        if not m:
            return out
        out["retrieval_date"] = pd.to_datetime(m.group("d"), format="%m%d%y", errors="coerce")
        code = m.group("code")

    code = code.strip()
    out["code_verbatim"] = code
    # "PGZHGN MIDDLE" / "PU9JWW MIDDLE" -> el sufijo es estrato vertical, no grabadora
    parts = code.split()
    token = parts[0].upper()
    if len(parts) > 1:
        out["position"] = " ".join(parts[1:]).upper()
    out["recorder_id"] = RECORDER_ALIASES.get(token, token)
    return out


_TS_FILE = re.compile(r"(\d{8})_(\d{6})")


def parse_file_timestamp(names: pd.Series) -> pd.Series:
    """`20230101_203000.DAT` / `ARU_ID_9_LOMA_20241031_054500.WAV` -> datetime.

    Es hora local del sitio (UTC-5, Ecuador continental); no se convierte aqui.
    """
    ex = names.str.extract(_TS_FILE)
    return pd.to_datetime(ex[0] + ex[1], format="%Y%m%d%H%M%S", errors="coerce")


# El proyecto Mecheros (Herrera) guarda sitio y grabadora **en la ruta**:
#   .../Recordings/Grabaciones <Sitio>/<n>/ARU_ID_<n>_<SITIO>_<fecha>_<hora>.WAV
# El nombre de archivo repite lo mismo, pero solo en 730 de 1 085 archivos: en
# `Grabaciones Río Abajo` y `Grabaciones ECY` los nombres son solo el timestamp.
# La ruta cubre el 100 %, asi que es la fuente; el nombre queda de contraste.
_ARU_NAME = re.compile(r"^ARU_ID_(?P<aru>\d+)_(?P<site>.+?)_\d{8}_\d{6}", re.I)
_MECH_FOLDER = re.compile(r"^Grabaciones\s+(?P<site>.+)$")

_ACCENTS = str.maketrans("ÁÉÍÓÚÜÑáéíóúüñ", "AEIOUUNAEIOUUN")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", text.upper().translate(_ACCENTS)).strip("_")


def parse_aru_name(name: str) -> dict:
    """Nombres del proyecto Mecheros: `ARU_ID_9_LOMA_20241031_054500.WAV`."""
    m = _ARU_NAME.match(name)
    if not m:
        return {"aru_id": None, "site_token": None}
    return {"aru_id": f"ARU{int(m.group('aru')):02d}",
            "site_token": _slug(m.group("site"))}


# La subcarpeta bajo el sitio es la grabadora. Dos formas: `7` en cuatro sitios,
# y `NPF 5` / `TRA 4` en ECY y Rio Abajo, donde el prefijo es el bloque de muestreo.
_MECH_UNIT = re.compile(r"^(?:(?P<plot>[A-Z]+)\s*)?(?P<n>\d+)$", re.I)


def parse_mecheros_path(path: str) -> dict:
    """Sitio, bloque y grabadora desde la ruta. Cubre los 1 085 archivos; el
    nombre de archivo solo 730, y con abreviaturas que no coinciden con la
    carpeta (`HAR` -> `Grabaciones TBS`, `EPF` -> `Grabaciones El Edén`)."""
    parts = path.split("/")
    site = aru = plot = None
    for i, seg in enumerate(parts):
        m = _MECH_FOLDER.match(seg)
        if not m:
            continue
        site = _slug(m.group("site"))
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        u = _MECH_UNIT.match(nxt)
        if u:
            aru = f"ARU{int(u.group('n')):02d}"
            plot = (u.group("plot") or "").upper() or None
        break
    return {"aru_id": aru, "site_token": site, "plot": plot}


def load_inventory(csv_path: Path | str = DEFAULT_CSV) -> pd.DataFrame:
    """Carga el CSV crudo, tipa lo numerico y deja solo `type == file`."""
    df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    df["size_bytes"] = pd.to_numeric(df["size_bytes"], errors="coerce").fillna(0).astype("int64")
    df["folder_depth"] = pd.to_numeric(df["folder_depth"], errors="coerce")
    df["is_system_file"] = df["is_system_file"].astype(str).str.lower().eq("true")
    files = df[df["type"] == "file"].copy()
    files["ext"] = files["extension"].str.lower().fillna("")
    return files


def is_macos_resource_fork(paths: pd.Series) -> pd.Series:
    """`._foo.jpg` y `.DS_Store` no son datos. En `original_db/` eran 122 446."""
    base = paths.str.rsplit("/", n=1).str[-1]
    return base.str.startswith("._") | base.isin({".DS_Store", "Thumbs.db", "Icon\r"})


# ------------------------------------------------------------- fechas de ruta
# `extracted_date` del CSV enriquecido NO es confiable: discrepa de la fecha que
# esta en la propia ruta en 27 030 de 27 078 casos donde ambas existen. Confunde
# el orden de los componentes ("Respaldos por meses/2025.09.28" -> 2028-09-25) y
# se traga horas como si fueran fechas ("WhatsApp Image 2024-02-12 at 20.10.36"
# -> 2036-10-20). Se conserva como ultimo recurso y siempre marcada.
_PATH_DATE = re.compile(
    r"(?<!\d)(?P<y>20[0-2]\d)[.\-_/](?P<m>0[1-9]|1[0-2])(?:[.\-_/](?P<d>0[1-9]|[12]\d|3[01]))?(?!\d)"
)

# Rango plausible para cualquier fecha de este archivo. TBS opera desde 1994 y el
# inventario se corrio el 2026-09-02.
PLAUSIBLE = (pd.Timestamp("1994-01-01"), pd.Timestamp("2026-09-03"))


def parse_path_date(paths: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Primera fecha `YYYY.MM[.DD]` de la ruta -> (datetime, precision)."""
    m = paths.str.extract(_PATH_DATE)
    day = m["d"].fillna("01")
    ts = pd.to_datetime(m["y"] + "-" + m["m"] + "-" + day, errors="coerce")
    prec = pd.Series(pd.NA, index=paths.index, dtype="object")
    prec[m["y"].notna()] = "month"
    prec[m["d"].notna()] = "day"
    return ts, prec


def plausible(ts: pd.Series) -> pd.Series:
    return ts.between(*PLAUSIBLE)
