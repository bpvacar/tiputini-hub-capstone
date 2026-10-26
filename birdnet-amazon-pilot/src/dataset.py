"""Carga y validacion del dataset, y splits sin data leakage.

Dos formas de declarar el dataset, ambas soportadas:

1. **Solo carpetas** — `data/raw/<Species_Name>/<archivo>.wav`. El nombre de la
   carpeta es la especie (guiones bajos -> espacios).
2. **CSV de metadata** — `data/metadata.csv`, que ademas permite `site`,
   `date` y `condition`.

Si existe el CSV manda el CSV. `build_metadata_from_raw()` genera un CSV
plantilla a partir de las carpetas para no escribirlo a mano.

REGLA METODOLOGICA CENTRAL (leakage)
------------------------------------
La unidad de evaluacion de BirdNET es la *grabacion*, pero el clasificador
local se entrena sobre *ventanas de 3 s* extraidas de esas grabaciones. Varias
ventanas de la misma grabacion son casi-duplicados: comparten individuo,
microfono, distancia, fondo acustico y a veces la misma vocalizacion. Si unas
caen en train y otras en test, el clasificador local aprende a reconocer *esa
grabacion*, no *esa especie*, y su score sube de forma artificial.

Por eso TODOS los splits de este proyecto se agrupan. El grupo por defecto es
`recording_id`. Si hay metadata mejor (`site`, `date`) se puede agrupar por
ahi, que es mas estricto: exige generalizar a una sesion o a un sitio nuevo.
Nunca se usa un split aleatorio a nivel de ventana.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from config import AUDIO_EXTS, METADATA_CSV, RAW_DIR, RANDOM_STATE

REQUIRED_COLS = ["recording_id", "audio_path", "species"]
OPTIONAL_COLS = ["site", "date", "condition", "notes"]
VALID_GROUP_KEYS = ["recording_id", "site", "date", "observer"]


def species_from_dirname(name: str) -> str:
    """`Tinamus_major` -> `Tinamus major`. Deja intactos nombres con espacios."""
    return re.sub(r"[_]+", " ", name).strip()


def dirname_from_species(species: str) -> str:
    return re.sub(r"\s+", "_", species.strip())


def build_metadata_from_raw(raw_dir: Path = RAW_DIR, out_csv: Path = METADATA_CSV,
                            overwrite: bool = False) -> pd.DataFrame:
    """Recorre data/raw/<Species>/ y escribe un metadata.csv plantilla.

    `condition` queda vacia a proposito: es la columna que Benjamin llena a
    mano (clean / insects / rain / overlap / dawn_chorus). Sin ella el
    Experimento 4 simplemente se salta.
    """
    raw_dir = Path(raw_dir)
    rows = []
    for sp_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        species = species_from_dirname(sp_dir.name)
        for f in sorted(sp_dir.iterdir()):
            if f.suffix not in AUDIO_EXTS or f.name.startswith("."):
                continue
            rows.append({
                "recording_id": f.stem,
                "audio_path": str(f.relative_to(raw_dir.parent.parent)),
                "species": species,
                "site": "",
                "date": "",
                "condition": "",
            })
    df = pd.DataFrame(rows, columns=REQUIRED_COLS + ["site", "date", "condition"])
    if df.empty:
        raise SystemExit(
            f"No se encontro audio en {raw_dir}.\n"
            f"Esperado: {raw_dir}/<Nombre_Especie>/archivo.wav"
        )
    # recording_id debe ser unico globalmente, no solo dentro de la especie
    dupes = df["recording_id"].duplicated(keep=False)
    if dupes.any():
        df.loc[dupes, "recording_id"] = (
            df.loc[dupes, "species"].map(dirname_from_species)
            + "__" + df.loc[dupes, "recording_id"]
        )
    out_csv = Path(out_csv)
    if out_csv.exists() and not overwrite:
        raise SystemExit(f"{out_csv} ya existe. Usa --overwrite para regenerarlo.")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def load_metadata(csv_path: Path = METADATA_CSV, raw_dir: Path = RAW_DIR,
                  strict: bool = True) -> pd.DataFrame:
    """Devuelve el dataset validado, con `audio_path` absoluto en `abs_path`."""
    csv_path = Path(csv_path)
    if csv_path.exists():
        df = pd.read_csv(csv_path, dtype=str)
        source = f"CSV ({csv_path})"
    else:
        warnings.warn(f"{csv_path} no existe; construyendo desde {raw_dir}.")
        df = build_metadata_from_raw(raw_dir, csv_path)
        source = f"carpetas ({raw_dir})"

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Faltan columnas obligatorias en {csv_path}: {missing}")
    for c in OPTIONAL_COLS:
        if c not in df.columns:
            df[c] = ""
    df = df.fillna("")
    df["species"] = df["species"].str.strip()
    df["recording_id"] = df["recording_id"].astype(str).str.strip()

    root = csv_path.parent.parent
    df["abs_path"] = df["audio_path"].map(
        lambda p: str(Path(p) if Path(p).is_absolute() else (root / p).resolve())
    )
    exists = df["abs_path"].map(lambda p: Path(p).exists())
    if not exists.all():
        bad = df.loc[~exists, "audio_path"].tolist()
        msg = f"{(~exists).sum()} archivos no existen, p.ej. {bad[:3]}"
        if strict:
            raise SystemExit(msg)
        warnings.warn(msg)
        df = df[exists].copy()

    if df["recording_id"].duplicated().any():
        dup = df.loc[df["recording_id"].duplicated(), "recording_id"].tolist()
        raise SystemExit(f"recording_id duplicados (rompe el agrupado): {dup[:5]}")

    df.attrs["source"] = source
    return df.reset_index(drop=True)


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla n por especie, con conteo de condiciones si existen."""
    g = df.groupby("species").agg(
        n_recordings=("recording_id", "count"),
        n_sites=("site", lambda s: s.replace("", pd.NA).nunique()),
        n_dates=("date", lambda s: s.replace("", pd.NA).nunique()),
    )
    return g.sort_values("n_recordings", ascending=False).reset_index()


def has_conditions(df: pd.DataFrame) -> bool:
    return "condition" in df.columns and (df["condition"].str.strip() != "").any()


def choose_group_key(df: pd.DataFrame, requested: str = "auto") -> str:
    """Elige la columna de agrupado mas estricta que el dataset soporte.

    Preferencia: site > date > recording_id, siempre que la columna tenga
    suficientes grupos distintos por especie como para poder partir.
    """
    if requested != "auto":
        if requested not in VALID_GROUP_KEYS:
            raise SystemExit(f"group_key invalido: {requested}. Usa {VALID_GROUP_KEYS}")
        return requested
    # Orden de preferencia: el grupo mas parecido a "una unidad de grabacion".
    # `observer` va primero porque agrupa persona + equipo + sesion, que es lo
    # que la literatura recomienda dejar fuera (Metcalf/Ghani: hold out whole
    # recorder units or dates). `site` va despues porque en datos de ciencia
    # ciudadana suele venir como pais y encima mal normalizado
    # (Brazil / Brasil / BR son el mismo sitio).
    for key in ("observer", "site", "date"):
        if key not in df.columns:
            continue
        col = df[key].astype(str).str.strip()
        if (col != "").all() and col.nunique() >= 4:
            # exige >=2 grupos por especie, si no no se puede partir por especie
            per_sp = df.assign(_k=col).groupby("species")["_k"].nunique()
            if (per_sp >= 2).all():
                return key
    return "recording_id"


def grouped_split(df: pd.DataFrame, test_size: float = 0.3, group_key: str = "auto",
                  random_state: int = RANDOM_STATE,
                  min_test_per_species: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split train/test agrupado. Devuelve (train_df, test_df, group_key_usado).

    Por que NO basta GroupShuffleSplit
    ----------------------------------
    `GroupShuffleSplit(test_size=0.3)` reparte el 30% de los GRUPOS, no de las
    filas. Con grupos muy desiguales (aqui un solo observador aporta 40 de 113
    grabaciones) eso puede dar un test mas grande que el train, y dejar alguna
    especie con una sola grabacion de test, lo que vuelve el macro F1 pura
    varianza.

    Por eso se buscan varios splits candidatos con StratifiedGroupKFold, que
    respeta los grupos e intenta ademas balancear las clases, y se elige el
    mejor segun, en este orden:
      1. que todas las especies esten a ambos lados,
      2. que ninguna especie tenga menos de `min_test_per_species` en test,
      3. que la fraccion real de test se parezca a `test_size`.

    Si ningun candidato cumple (2), se avisa y se devuelve el mejor disponible:
    el dataset es demasiado pequeno y hay que decirlo, no taparlo.
    """
    key = choose_group_key(df, group_key)
    groups = df[key].astype(str)
    y = df["species"]
    n_species = y.nunique()
    n_splits = max(2, min(10, round(1 / max(test_size, 0.05))))

    best, best_score = None, None
    for seed in range(random_state, random_state + 25):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=seed)
            candidates = list(sgkf.split(df, y, groups))
        except ValueError:
            continue
        for tr_idx, te_idx in candidates:
            tr, te = df.iloc[tr_idx], df.iloc[te_idx]
            if tr["species"].nunique() != n_species or te["species"].nunique() != n_species:
                continue
            min_te = int(te["species"].value_counts().min())
            min_tr = int(tr["species"].value_counts().min())
            frac = len(te) / len(df)
            score = (min(min_te, min_test_per_species), min(min_tr, min_test_per_species),
                     -abs(frac - test_size))
            if best_score is None or score > best_score:
                best_score, best = score, (tr, te)

    if best is None:
        warnings.warn(
            f"StratifiedGroupKFold no pudo separar por '{key}' con las "
            f"{n_species} especies a ambos lados; se cae a GroupShuffleSplit."
        )
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                random_state=random_state)
        tr_idx, te_idx = next(gss.split(df, groups=groups))
        best = (df.iloc[tr_idx], df.iloc[te_idx])
        best_score = (0, 0, 0)

    tr, te = best
    if best_score[0] < min_test_per_species:
        warnings.warn(
            f"La especie mas escasa tiene solo {best_score[0]} grabacion(es) en "
            f"test agrupando por '{key}'. El macro F1 sera muy inestable para "
            f"esa clase: reportar n por especie siempre."
        )
    return tr.reset_index(drop=True), te.reset_index(drop=True), key


def split_description(group_key: str, test_size: float, n_train: int, n_test: int) -> str:
    """Frase lista para meter en el README y en PILOT_RESULTS.md."""
    unit = {
        "recording_id": "grabacion original",
        "site": "sitio",
        "date": "fecha/sesion",
        "observer": "persona que grabo (proxy de equipo y sesion)",
    }[group_key]
    frac = n_test / max(n_train + n_test, 1)
    return (
        f"StratifiedGroupKFold agrupado por **{group_key}** ({unit}), "
        f"objetivo test_size={test_size:.0%} -> {n_train} grabaciones de train / "
        f"{n_test} de test ({frac:.0%} real). "
        f"Ninguna ventana de 3 s de una misma {unit} aparece en train y test a la vez, "
        f"asi que el clasificador local no puede memorizar la grabacion en lugar de "
        f"la especie. La fraccion real se desvia del objetivo porque los grupos son "
        f"de tamano desigual y no se pueden partir."
    )
