"""Inventario crudo -> tablas canonicas del hub.

Produce cinco tablas que respetan el contrato de ingesta (`schema/ingest_contract.md`),
con las claves y los valores permitidos de `schema/hub.sql`:

    sites          gazetteer: un lugar, sus coordenadas y de donde salieron
    deployments    una grabadora/camara en un sitio durante un intervalo
    records        el nucleo comun a TODA modalidad
    record_audio   extension de audio
    record_camtrap extension de camara trampa

El nucleo NO conoce audio. Si manana entra LiDAR o satelital, entra por `records`
y una extension nueva; no se toca nada de lo anterior.

    python src/normalize.py [--csv RUTA] [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import sqlite3
from pathlib import Path

import pandas as pd

import capture_time as ct
import tbs_inventory as inv

SCHEMA = Path(__file__).resolve().parents[1] / "schema" / "hub.sql"

# --------------------------------------------------------------------- modalidad
MODALITY = {
    "Acoustic Data": "audio", "Audio": "audio",
    "Photo": "image", "RGB Imagery": "image", "Orthomosaic": "image",
    "Video": "video",
    "Raster/GeoTIFF": "raster", "Digital Surface Model": "raster",
    "NetCDF Climate Data": "raster",
    "Shapefile": "vector", "Geodatabase": "vector", "Geodatabase Component": "vector",
    "GPS Exchange Format": "vector", "GNSS Observation": "vector",
    "GNSS Navigation": "vector",
    "Spreadsheet": "tabular", "Data File": "tabular", "Text File": "tabular",
    "PDF Document": "document", "Document": "document", "Presentation": "document",
    "Web Document": "document",
}

AUDIO_PROJECTS = {"LIFEPLAN Acoustic Monitoring", "Flare Project"}


def record_id(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------- sites
def build_sites(f: pd.DataFrame) -> pd.DataFrame:
    """Un sitio por par de coordenadas distinto + un sitio por grabadora acustica.

    Las camaras trampa traen coordenadas (17 waypoints resueltos por el enriquecido).
    Las grabadoras acusticas NO: entran al gazetteer sin geometria, marcadas para
    resolver contra el equipo de TBS.
    """
    rows = []

    geo = f[f["xref_latitude"].notna()].copy()
    geo["lat"] = pd.to_numeric(geo["xref_latitude"], errors="coerce").round(6)
    geo["lon"] = pd.to_numeric(geo["xref_longitude"], errors="coerce").round(6)
    for (lat, lon), g in geo.groupby(["lat", "lon"]):
        cams = sorted(c for c in g["camera_id"].dropna().unique())
        label = cams[0].split("-")[0] if cams else f"WPT_{lat:.4f}_{lon:.4f}"
        rows.append({
            "site_id": f"TBS-{label}",
            "site_label": label,
            "lat": lat, "lon": lon,
            "coord_source": g["xref_source"].dropna().iloc[0] if g["xref_source"].notna().any() else None,
            "coord_status": "resolved",
            "modalities": "image,video",
            "n_records": len(g),
            "note": f"camaras: {', '.join(cams[:8])}" if cams else None,
        })

    # grabadoras LIFEPLAN: el codigo es el unico identificador de lugar que existe
    dat = f[f["ext"] == ".dat"].copy()
    if len(dat):
        dat["dep_folder"] = dat["path"].str.split("/").str[6]
        parsed = dat["dep_folder"].map(inv.parse_lifeplan_deployment).apply(pd.Series)
        dat = pd.concat([dat.reset_index(drop=True), parsed.reset_index(drop=True)], axis=1)
        for rid, g in dat.groupby("recorder_id"):
            rows.append({
                "site_id": f"LIFEPLAN-{rid}",
                "site_label": rid, "lat": None, "lon": None,
                "coord_source": None, "coord_status": "MISSING",
                "modalities": "audio", "n_records": len(g),
                "note": "codigo de AudioMoth LIFEPLAN; falta georreferencia",
            })

    # ARU del proyecto Mecheros: sitio y grabadora salen de la ruta
    aru = f[(f["project"] == "Flare Project") & (f["ext"] == ".wav")].copy()
    if len(aru):
        pa = aru["path"].map(inv.parse_mecheros_path).apply(pd.Series)
        aru = pd.concat([aru.reset_index(drop=True), pa.reset_index(drop=True)], axis=1)
        for tok, g in aru.groupby("site_token"):
            plots = sorted(g["plot"].dropna().unique())
            note = "sitio del proyecto Mecheros (Herrera)"
            if tok == "TBS":
                note += "; este si esta en Tiputini"
            if plots:
                note += f"; bloques {', '.join(plots)}"
            rows.append({
                "site_id": f"MECHEROS-{tok}",
                "site_label": tok, "lat": None, "lon": None,
                "coord_source": None, "coord_status": "MISSING",
                "modalities": "audio", "n_records": len(g),
                "note": note,
            })

    return pd.DataFrame(rows).sort_values("site_id").reset_index(drop=True)


# --------------------------------------------------------------- deployments
def build_deployments(f: pd.DataFrame) -> pd.DataFrame:
    rows = []

    dat = f[f["ext"] == ".dat"].copy()
    dat["dep_folder"] = dat["path"].str.split("/").str[6]
    parsed = dat["dep_folder"].map(inv.parse_lifeplan_deployment).apply(pd.Series)
    dat = pd.concat([dat.reset_index(drop=True), parsed.reset_index(drop=True)], axis=1)
    dat["ts"] = inv.parse_file_timestamp(dat["name"])
    dat["dup_folder"] = dat["path"].str.contains("Duplicados", case=False)

    for (folder, rid), g in dat.groupby(["dep_folder", "recorder_id"], dropna=False):
        rows.append({
            "deployment_id": f"LP-{folder}".replace(" ", "_"),
            "project": "LIFEPLAN",
            "modality": "audio",
            "device_id": rid,
            "site_id": f"LIFEPLAN-{rid}" if pd.notna(rid) else None,
            "position": g["position"].iloc[0],
            "start_ts": g["ts"].min(), "end_ts": g["ts"].max(),
            "n_files": len(g),
            "bytes": int(g["size_bytes"].sum()),
            "duration_h": round(float(inv.audio_duration_s(g["size_bytes"]).sum()) / 3600, 1),
            "in_duplicates_folder": bool(g["dup_folder"].all()),
            "source_folder": g["parent_folder"].iloc[0],
        })

    aru = f[(f["project"] == "Flare Project") & (f["ext"] == ".wav")].copy()
    if len(aru):
        p = aru["path"].map(inv.parse_mecheros_path).apply(pd.Series)
        aru = pd.concat([aru.reset_index(drop=True), p.reset_index(drop=True)], axis=1)
        aru["ts"] = inv.parse_file_timestamp(aru["name"])
        for (site, a), g in aru.groupby(["site_token", "aru_id"], dropna=False):
            rows.append({
                "deployment_id": f"MECH-{site}-{a}",
                "project": "Mecheros",
                "modality": "audio",
                "device_id": a,
                "site_id": f"MECHEROS-{site}",
                "position": g["plot"].iloc[0],
                "start_ts": g["ts"].min(), "end_ts": g["ts"].max(),
                "n_files": len(g),
                "bytes": int(g["size_bytes"].sum()),
                "duration_h": round(float(inv.audio_duration_s(g["size_bytes"]).sum()) / 3600, 1),
                "in_duplicates_folder": False,
                "source_folder": g["parent_folder"].iloc[0],
            })

    cam = f[f["camera_id"].notna()].copy()
    if len(cam):
        # misma fecha que `build_records`: intervalo de captura, nunca `extracted_date`
        cap = ct.capture_times(cam["path"])
        cam["ts"] = cap["event_time"].values
        cam["ts_end"] = cap["time_max"].fillna(cap["event_time"]).values
        for cid, g in cam.groupby("camera_id"):
            lat = pd.to_numeric(g["xref_latitude"], errors="coerce").round(6).dropna()
            label = cid.split("-")[0]
            rows.append({
                "deployment_id": f"CT-{cid}",
                "project": "Camera Trap",
                "modality": "image",
                "device_id": cid,
                "site_id": f"TBS-{label}",
                "position": g["zone"].dropna().iloc[0] if g["zone"].notna().any() else None,
                "start_ts": g["ts"].min(), "end_ts": g["ts_end"].max(),
                "n_files": len(g), "bytes": int(g["size_bytes"].sum()),
                "duration_h": None,
                "in_duplicates_folder": False,
                "source_folder": g["parent_folder"].iloc[0],
            })

    return pd.DataFrame(rows).sort_values(["project", "deployment_id"]).reset_index(drop=True)


# ------------------------------------------------------------------- records
def build_records(f: pd.DataFrame, exif: pd.DataFrame | None = None) -> pd.DataFrame:
    r = pd.DataFrame({
        "record_id": f["path"].map(record_id),
        "source_path": f["path"],
        "dataset": f["project"],
        "modality": f["data_type"].map(MODALITY).fillna("other"),
        "media_format": f["ext"].str.lstrip("."),
        "bytes": f["size_bytes"],
        "content_hash": f["content_hash"],
        "lat": pd.to_numeric(f["xref_latitude"], errors="coerce").round(6),
        "lon": pd.to_numeric(f["xref_longitude"], errors="coerce").round(6),
        "coord_source": f["xref_source"],
        "taxon_verbatim": f["taxa_verbatim"],
        "taxon": f["species"],
        "taxon_rank": f["taxa_rank"],
        "taxon_gbif_key": f["taxa_gbif_key"],
        "taxon_source": f["species_source"],
        "taxon_confidence": f["taxa_match_confidence"],
        "is_system_file": f["is_system_file"] | inv.is_macos_resource_fork(f["path"]),
    }).reset_index(drop=True)

    # --- timestamp -------------------------------------------------------
    # Intervalo de captura desde nombre y ruta (`capture_time.py`): un año de
    # carpeta queda como [ene, dic], y la carpeta de una camara, como el tramo
    # entre dos retiros. `extracted_date` del CSV enriquecido discrepa de la
    # ruta en el 99.8 % de los casos comprobables: entra solo como ultimo
    # recurso, sin intervalo, y queda marcado en `time_source`.
    cap = ct.capture_times(f["path"])
    if exif is not None:
        cap = ct.apply_exif(cap, f["path"], exif)
    ts_enr = pd.to_datetime(f["extracted_date"], errors="coerce").reset_index(drop=True)
    ts_enr[~inv.plausible(ts_enr)] = pd.NaT       # 2036-10-20 no es una fecha, es una hora
    enr = cap["time_source"].eq("none") & ts_enr.notna()
    cap.loc[enr, "event_time"] = ts_enr[enr]
    cap.loc[enr, "time_source"] = "inventory_extracted_date"
    cap.loc[enr, "time_precision"] = f["date_precision"].reset_index(drop=True)[enr]
    for c in cap.columns:
        r[c] = cap[c]
    # verificable = leida del grabador o de la ruta; la resolucion la da
    # `time_precision`, y el hold-out temporal tiene que filtrar por ella
    r["time_trusted"] = r["time_source"].isin(["filename", "filename_mmdd", "exif", "path", "path_service"])

    # --- deployment / site ---
    dep = pd.Series(pd.NA, index=r.index, dtype="object")
    site = pd.Series(pd.NA, index=r.index, dtype="object")
    dev = pd.Series(pd.NA, index=r.index, dtype="object")

    ext = f["ext"].reset_index(drop=True)
    path = f["path"].reset_index(drop=True)
    proj = f["project"].reset_index(drop=True)
    name = f["name"].reset_index(drop=True)
    camid = f["camera_id"].reset_index(drop=True)

    m = ext == ".dat"
    folders = path[m].str.split("/").str[6]
    pl = folders.map(inv.parse_lifeplan_deployment).apply(pd.Series)
    dep.loc[m] = ("LP-" + folders).str.replace(" ", "_")
    dev.loc[m] = pl["recorder_id"].values
    site.loc[m] = ("LIFEPLAN-" + pl["recorder_id"]).values

    m = (proj == "Flare Project") & (ext == ".wav")
    pa = path[m].map(inv.parse_mecheros_path).apply(pd.Series)
    dep.loc[m] = ("MECH-" + pa["site_token"] + "-" + pa["aru_id"]).values
    dev.loc[m] = pa["aru_id"].values
    site.loc[m] = ("MECHEROS-" + pa["site_token"]).values

    m = camid.notna()
    dep.loc[m] = "CT-" + camid[m]
    dev.loc[m] = camid[m]
    site.loc[m] = "TBS-" + camid[m].str.split("-").str[0]

    r["deployment_id"], r["site_id"], r["device_id"] = dep, site, dev

    # --- duplicados exactos: se conserva la primera copia por hash ---
    r["is_duplicate"] = r["content_hash"].notna() & r.duplicated("content_hash", keep="first")
    first = r[r["content_hash"].notna()].drop_duplicates("content_hash")[["content_hash", "record_id"]]
    first = first.rename(columns={"record_id": "canonical_record_id"})
    r = r.merge(first, on="content_hash", how="left")
    r.loc[~r["is_duplicate"], "canonical_record_id"] = pd.NA
    return r


def build_record_audio(f: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    a = f[f["data_type"].isin(["Acoustic Data", "Audio"])].copy()
    out = pd.DataFrame({
        "record_id": a["path"].map(record_id),
        "duration_s_inferred": inv.audio_duration_s(a["size_bytes"]),
        "sample_rate_hz_assumed": 48000,
        "channels_assumed": 1,
        "bit_depth_assumed": 16,
        "container": a["ext"].str.lstrip("."),
    })
    return out.reset_index(drop=True)


def build_record_camtrap(f: pd.DataFrame) -> pd.DataFrame:
    c = f[(f["data_type"].isin(["Photo", "Video"])) & (f["project"] == "Camera Trap Project")].copy()
    return pd.DataFrame({
        "record_id": c["path"].map(record_id),
        "camera_id": c["camera_id"],
        "zone": c["zone"],
        "sequence_number": c["sequence_number"],
        "equipment": c["equipment"],
    }).reset_index(drop=True)


# ------------------------------------------------------------- claves de sitio
def fix_site_keys(tables: dict[str, pd.DataFrame]) -> None:
    """Que todo `site_id` de `records` y `deployments` exista en `sites`.

    Tres casos, los tres vistos al imponer las claves foraneas (30 nov 2026):
    - una camara que `build_sites` ya agrupo en un sitio por compartir coordenadas
      (la nota "camaras: H1600, H1650, ...") apunta a ese sitio, no a uno propio;
    - un waypoint que llega de dos fuentes con coordenadas que difieren en el sexto
      decimal es un solo sitio;
    - una estacion de camara sin coordenadas en el inventario sigue siendo un sitio,
      con `coord_status = MISSING`, como las grabadoras LIFEPLAN.
    """
    sites = tables["sites"]
    alias = {}
    for s in sites.itertuples():
        if isinstance(s.note, str) and s.note.startswith("camaras:"):
            for cam in s.note.removeprefix("camaras:").split(","):
                code = f"TBS-{cam.strip().split('-')[0]}"
                if code != s.site_id:
                    alias[code] = s.site_id
    for name in ("records", "deployments"):
        tables[name]["site_id"] = tables[name]["site_id"].map(lambda x: alias.get(x, x))

    dup = sites["site_id"].duplicated(keep=False)
    if dup.any():
        merged = (sites[dup].groupby("site_id", as_index=False)
                  .agg({"site_label": "first", "lat": "first", "lon": "first",
                        "coord_source": lambda s: "; ".join(s.dropna().unique()),
                        "coord_status": "first", "modalities": "first",
                        "n_records": "sum", "note": "first"}))
        sites = pd.concat([sites[~dup], merged])

    rec = tables["records"]
    used = pd.concat([rec["site_id"], tables["deployments"]["site_id"]]).dropna().unique()
    missing = sorted(set(used) - set(sites["site_id"]))
    rows = []
    for sid in missing:
        r = rec[rec["site_id"] == sid]
        rows.append({"site_id": sid, "site_label": sid.removeprefix("TBS-"), "lat": None,
                     "lon": None, "coord_source": None, "coord_status": "MISSING",
                     "modalities": ",".join(sorted(r["modality"].unique())),
                     "n_records": len(r),
                     "note": "estacion de camara sin coordenadas en el inventario"})
    tables["sites"] = (pd.concat([sites, pd.DataFrame(rows)])
                       .sort_values("site_id").reset_index(drop=True))
    print(f"  claves de sitio: {len(alias)} camaras al sitio de su grupo, "
          f"{int(dup.sum())} filas duplicadas fusionadas, {len(missing)} sitios sin coordenadas")


def write_db(tables: dict[str, pd.DataFrame], db: Path) -> None:
    """Crea `hub.sqlite` desde `schema/hub.sql` y falla si alguna clave no resuelve."""
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(SCHEMA.read_text())
    for name, t in tables.items():
        t.astype({c: str for c in t.columns if str(t[c].dtype).startswith("datetime")}) \
         .to_sql(name, con, index=False, if_exists="append")
    bad = con.execute("PRAGMA foreign_key_check").fetchall()
    con.commit(); con.close()
    if bad:
        raise SystemExit(f"{len(bad)} claves foraneas sin resolver, p. ej. {bad[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(inv.DEFAULT_CSV))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "out"))
    ap.add_argument("--exif", default=None,
                    help="TSV de pipeline/exif_nas.py (por defecto, el mas nuevo junto al CSV)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    print(f"leyendo {args.csv} ...")
    f = inv.load_inventory(args.csv)
    print(f"  {len(f):,} archivos")

    exif_path = args.exif or max(Path(args.csv).parent.glob("tbs-exif-nas-*.tsv.gz"), default=None)
    exif = None
    if exif_path:
        exif = ct.load_exif(exif_path)
        print(f"  EXIF: {len(exif):,} fechas de {Path(exif_path).name}")

    tables = {
        "sites": build_sites(f),
        "deployments": build_deployments(f),
        "records": build_records(f, exif),
    }
    tables["record_audio"] = build_record_audio(f, tables["records"])
    tables["record_camtrap"] = build_record_camtrap(f)
    fix_site_keys(tables)

    for name, t in tables.items():
        t.to_parquet(out / f"{name}.parquet", index=False)
        print(f"  {name:16s} {len(t):>8,} filas")
    write_db(tables, out / "hub.sqlite")

    sites = tables["sites"]
    geo = sites[sites["lat"].notna()]
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "Point", "coordinates": [row.lon, row.lat]},
         "properties": {k: (None if pd.isna(v) else v) for k, v in row._asdict().items()
                        if k not in ("Index", "lat", "lon")}}
        for row in geo.itertuples()]}
    import json
    (out / "sites.geojson").write_text(json.dumps(fc, ensure_ascii=False, indent=1))
    print(f"\nescrito en {out}/  (hub.sqlite, *.parquet, sites.geojson)")


if __name__ == "__main__":
    main()
