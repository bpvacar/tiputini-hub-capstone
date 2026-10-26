"""Reporte de aptitud del inventario -> out/READINESS.md.

Contesta el objetivo especifico 1 de la tesis: **inventariar lo entregado y
verificar que traiga grabadora, sitio y timestamp**. Sin esos tres campos el
hold-out por sitio o por fecha se cae.

    python src/readiness.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import tbs_inventory as inv

OUT = Path(__file__).resolve().parents[1] / "out"


def _tb(x) -> str:
    return f"{x/1e12:.2f} TB" if x >= 1e12 else f"{x/1e9:.1f} GB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)

    rec = pd.read_parquet(out / "records.parquet")
    dep = pd.read_parquet(out / "deployments.parquet")
    sites = pd.read_parquet(out / "sites.parquet")
    aud = pd.read_parquet(out / "record_audio.parquet")

    real = rec[~rec["is_system_file"]]
    L: list[str] = []
    add = L.append

    add("---\ntipo: reporte\nfuente: tbs-dropbox-full-inventory-enriched-2026-09-02.csv\n"
        "generado_por: tiputini-hub/src/readiness.py\n---\n")
    add("# Aptitud del inventario TBS para el hub y para BirdNET\n")
    add("Generado desde el inventario del Dropbox de TBS. **El inventario no es la "
        "data**: son rutas, tamanos y hashes. Todo lo que dependa del contenido "
        "(sample rate real, especie en la foto) esta marcado como *inferido*.\n")

    # ---------------------------------------------------------------- 1
    add("## 1. Que hay\n")
    g = real.groupby("modality").agg(archivos=("record_id", "size"), bytes=("bytes", "sum"))
    g = g.sort_values("archivos", ascending=False)
    add("| Modalidad | Archivos | Volumen |\n|---|---:|---:|")
    for m, row in g.iterrows():
        add(f"| {m} | {row.archivos:,} | {_tb(row.bytes)} |")
    add(f"| **total** | **{len(real):,}** | **{_tb(real.bytes.sum())}** |\n")

    g = real.groupby("dataset").agg(archivos=("record_id", "size"), bytes=("bytes", "sum")) \
            .sort_values("archivos", ascending=False)
    add("| Proyecto | Archivos | Volumen |\n|---|---:|---:|")
    for m, row in g.iterrows():
        add(f"| {m} | {row.archivos:,} | {_tb(row.bytes)} |")
    add("")

    # ---------------------------------------------------------------- 2
    add("## 2. Los tres campos que decide el hold-out\n")
    add("Un registro sirve para el diseno experimental solo si trae **dispositivo**, "
        "**sitio con coordenadas** y **timestamp**. Por modalidad:\n")
    add("| Modalidad | n | con dispositivo | con sitio | con **coordenadas** | con fecha | fecha **confiable** |\n"
        "|---|---:|---:|---:|---:|---:|---:|")
    for m, g in real.groupby("modality"):
        if len(g) < 100:
            continue
        add(f"| {m} | {len(g):,} | {g.device_id.notna().mean():.0%} | "
            f"{g.site_id.notna().mean():.0%} | {g.lat.notna().mean():.0%} | "
            f"{g.event_time.notna().mean():.0%} | {g.time_trusted.mean():.0%} |")
    add("")
    add("*Fecha confiable* = leida del nombre de archivo o de una carpeta con fecha "
        "explicita. Lo que sale solo de `extracted_date` del CSV enriquecido no cuenta; "
        "ver seccion 6.\n")

    a = real[real.modality == "audio"]
    add(f"**Audio ({len(a):,} archivos):** dispositivo y timestamp al "
        f"{a.device_id.notna().mean():.0%} y {(a.time_source=='filename').mean():.0%} "
        f"— el timestamp sale del **nombre de archivo**, no de una heuristica. "
        f"Coordenadas: **{a.lat.notna().sum():,}**.\n")
    add("> **Este es el bloqueo.** Hay grabadora y hora al segundo, pero ni una sola "
        "coordenada de grabadora en todo el inventario. El hold-out **por sitio** es "
        "viable usando el codigo de grabadora como sitio; lo que no se puede todavia "
        "es ubicar esas grabadoras en el mapa ni cruzarlas con las camaras. Es lo "
        "primero que hay que pedir a TBS.\n")

    # ---------------------------------------------------------------- 3
    add("## 3. Audio disponible\n")
    da = dep[dep.modality == "audio"].copy()
    lp = da[da.project == "LIFEPLAN"]
    mech = da[da.project == "Mecheros"]
    dup = lp[lp.in_duplicates_folder]
    add(f"- **LIFEPLAN** (AudioMoth, TBS): {lp.n_files.sum():,} archivos, "
        f"{lp.duration_h.sum():,.0f} h inferidas, {_tb(lp.bytes.sum())}, "
        f"{lp.deployment_id.nunique()} deployments, "
        f"{lp.device_id.nunique()} grabadoras, "
        f"{lp.start_ts.min():%Y-%m-%d} -> {lp.end_ts.max():%Y-%m-%d}.")
    add(f"- **Mecheros** (Herrera, ARU): {mech.n_files.sum():,} archivos, "
        f"{mech.duration_h.sum():,.0f} h, {_tb(mech.bytes.sum())}, "
        f"{mech.site_id.nunique()} sitios x {mech.device_id.nunique()} ARUs, "
        f"{mech.start_ts.min():%Y-%m-%d} -> {mech.end_ts.max():%Y-%m-%d}.")
    if len(dup):
        add(f"- Carpeta `Duplicados de Audio recorder`: {dup.n_files.sum():,} archivos "
            f"({_tb(dup.bytes.sum())}) que ya estan en otro lado. Excluir.")
    add("")
    add("Duracion de los clips (inferida del tamano, PCM 48 kHz/16 bit/mono):\n")
    d = aud.duration_s_inferred.round(0).value_counts().head(6)
    add("| Duracion | Archivos |\n|---:|---:|")
    for s, n in d.items():
        add(f"| {s/60:.0f} min | {n:,} |")
    add("\n> La duracion es **inferida del tamano**, no leida de la cabecera. "
        "Confirmar con `soxi` sobre una muestra antes de citarla.\n")

    add("### Grabadoras LIFEPLAN\n")
    add("| Grabadora | Deployments | Archivos | Horas | Primer registro | Ultimo |\n|---|---:|---:|---:|---|---|")
    for did, g in lp.groupby("device_id"):
        add(f"| {did} | {len(g)} | {g.n_files.sum():,} | {g.duration_h.sum():,.0f} | "
            f"{g.start_ts.min():%Y-%m-%d} | {g.end_ts.max():%Y-%m-%d} |")
    add("")
    add("Los codigos venian con variantes de OCR y de mayusculas "
        "(`PBSOW6`/`PBS0W6`/`PBS0WS`/`PB80W6`, `PPO742`/`PP0742`, `Pz79mn`). "
        "`tbs_inventory.RECORDER_ALIASES` los canoniza; sin eso, 11 grabadoras se "
        "cuentan como 17 y el hold-out por sitio queda contaminado.\n")

    # ---------------------------------------------------------------- 4
    add("## 4. Camaras trampa — la segunda modalidad del hub\n")
    ct = real[(real.dataset == "Camera Trap Project")]
    lab = ct[ct.taxon.notna()]
    add(f"- {len(ct):,} archivos, {_tb(ct.bytes.sum())}, "
        f"{ct.event_time.min():%Y} -> {ct.event_time.max():%Y}.")
    add(f"- **{len(lab):,} con taxon ya resuelto** en el inventario, "
        f"{lab.taxon.nunique()} taxones distintos.")
    add(f"- {ct.lat.notna().sum():,} con coordenadas, sobre "
        f"{sites[sites.lat.notna()].shape[0]} puntos GPS.")
    add(f"- {ct.device_id.nunique()} camaras identificadas "
        "(codigo de sendero + metro + A/B), con estrato canopy/understory.\n")
    add("Top taxones:\n")
    add("| Taxon | Registros |\n|---|---:|")
    for t, n in lab.taxon.value_counts().head(12).items():
        add(f"| *{t}* | {n:,} |")
    add("")
    add("> Ojo: estas etiquetas salen del **nombre de archivo y de las planillas** "
        "(`species_source`), no de una revision experta caja por caja. Son otra cosa "
        "que las 10 729 imagenes con especie de los proyectos MATLAB. Antes de usarlas "
        "como ground truth hay que ver el solape entre las dos fuentes.\n")

    # ---------------------------------------------------------------- 5
    add("## 5. Duplicados\n")
    d = real[real.is_duplicate]
    add(f"- {d.record_id.nunique():,} archivos son copia exacta (mismo `content_hash`) "
        f"de otro del inventario: **{_tb(d.bytes.sum())} redundantes**.")
    add(f"- Por modalidad: " + ", ".join(f"{k} {v:,}" for k, v in d.modality.value_counts().head(5).items()))
    add("- `records.canonical_record_id` apunta a la copia que se conserva. Cualquier "
        "conteo o muestreo debe filtrar `is_duplicate == False`.\n")

    # ------------------------------------------------------ 6: calidad fechas
    add("## 6. `extracted_date` del CSV enriquecido no sirve para fechar\n")
    add("El inventario trae una columna `extracted_date` con la fecha inferida de "
        "cada archivo. **Contradice la fecha que esta escrita en la propia ruta en "
        "27 030 de los 27 078 casos donde ambas existen** (99.8 %). Dos modos de "
        "fallo, los dos reproducibles:\n")
    add("| Ruta | `extracted_date` dice | Deberia ser |\n|---|---|---|")
    add("| `Respaldos por meses/2025.09.28/H700V/IMG_0002.AVI` | 2028-09-25 | 2025-09-28 |")
    add("| `Respaldos por meses/2026.01/2026.01.10/H700V/IMG_0001.AVI` | 2010-01-26 | 2026-01-10 |")
    add("| `WhatsApp Image 2024-02-12 at 20.10.36 (1).jpeg` | 2036-10-20 | 2024-02-12 |")
    add("")
    add("El primero y el segundo permutan los componentes; el tercero lee **la hora** "
        "como si fuera la fecha. 2 756 registros quedan fuera de cualquier rango "
        "posible (2027, 2028, 2036).\n")
    add("`normalize.py` no la usa como fuente primaria. `capture_time.py` lee la fecha "
        "del **nombre de archivo** (reloj del grabador o de la camara) y, si no hay, de "
        "la **carpeta**, y guarda un **intervalo** `[time_min, time_max]` con su "
        "resolucion en `time_precision`: una carpeta `Pictures 2015` da todo 2015, y "
        "la carpeta de retiro de una camara (`P150-A-10-07-10`, `LNUB7P 260323`) da el "
        "tramo entre la visita anterior y esa. `extracted_date` queda como ultimo "
        "recurso y fuera de `time_trusted`.\n")
    add(f"Cobertura resultante: {real.time_trusted.mean():.0%} de los registros tiene "
        f"fecha verificable; el audio, {real[real.modality=='audio'].time_trusted.mean():.0%}. "
        "Verificable no es lo mismo que precisa:\n")
    add("| Resolucion | Registros |\n|---|---:|")
    for p, n in real[real.time_trusted].time_precision.value_counts().items():
        add(f"| `{p}` | {n:,} |")
    add("")
    add("Un hold-out temporal por semana solo puede usar `second`, `minute` y `day`.\n")
    add("> Vale avisarle a quien genero el CSV. El bug afecta a cualquiera que use "
        "ese inventario, no solo a esta tesis.\n")

    # ---------------------------------------------------------------- 7
    add("## 7. Que pedirle a TBS\n")
    add("En orden de cuanto desbloquean:\n")
    add("1. **Coordenadas de las 11 grabadoras LIFEPLAN** (`PBSOW6`, `PF3FEP`, "
        "`PGZHGN`, `PK9FPK`, `PWGL5W`, `PU9JWW`, `PC5ZY3`, `PM6MG2`, `PZ79MN`, "
        "`PPO742`, y el `20221009_AM` sin resolver) + que significa el sufijo "
        "`MIDDLE` de `PGZHGN MIDDLE` y `PU9JWW MIDDLE` (estrato vertical?). "
        "Sin esto el audio no entra al mapa del hub.")
    add("2. **Anotaciones expertas de audio, si existen.** El inventario no tiene "
        "ni un archivo de anotacion acustica: ni Raven `.txt` de seleccion, ni "
        "Audacity labels, ni una planilla de especies por clip. Si nadie anoto "
        "nunca este audio, la curva de aprendizaje hay que construirla anotando, "
        "y eso cambia el cronograma.")
    add("3. **El protocolo LIFEPLAN de esta estacion**: sample rate y ganancia "
        "configuradas, y por que hay tres duraciones de clip (1 min, 24 min, 12 h).")
    add("4. **Acceso de lectura al Dropbox** o una copia en el DGX. 1.1 TB de audio "
        "no se bajan a un portatil; el pipeline tiene que correr donde vive la data.")
    add("5. Las **coordenadas de los 6 sitios Mecheros** (El Eden, Loma del Tigre, "
        "San Jacinto, Rio Abajo, ECY y TBS) y que significan los bloques `NPF` y "
        "`TRA` de ECY y Rio Abajo. Uno de los seis se llama `TBS`: si de verdad "
        "esta en Tiputini, hay audio de 2024-2025 del mismo sitio que LIFEPLAN "
        "grabo en 2022-2023, con otro equipo — un contraste de dominio dentro del "
        "mismo lugar.")
    add("6. Confirmar que `LIFEPLAN (Grace R. va revisar)` esta cerrado — el nombre "
        "de la carpeta sugiere que alguien todavia lo esta depurando.\n")

    add("## 8. Sitios\n")
    add("| site_id | lat | lon | coordenadas | registros | nota |\n|---|---:|---:|---|---:|---|")
    for r in sites.itertuples():
        lat = f"{r.lat:.6f}" if pd.notna(r.lat) else "—"
        lon = f"{r.lon:.6f}" if pd.notna(r.lon) else "—"
        flag = "ok" if r.coord_status == "resolved" else "**FALTA**"
        add(f"| {r.site_id} | {lat} | {lon} | {flag} | {r.n_records:,} | {r.note or ''} |")
    add("")

    p = out / "READINESS.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"escrito {p}  ({len(L)} lineas)")


if __name__ == "__main__":
    main()
