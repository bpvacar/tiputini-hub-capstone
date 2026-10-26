#!/usr/bin/env python3
"""Descarga audio de aves con licencia abierta para el pilot.

Dos backends:

* `inaturalist` (DEFAULT, **no necesita API key**). Observaciones research-grade
  con sonido, filtradas por bounding box amazonico. Trae `place_guess`,
  `observed_on`, coordenadas y el usuario que grabo -> sirve para agrupar los
  splits por sitio / fecha / observador.

* `xenocanto` (necesita `--xc-key`). La API v2 de Xeno-canto fue retirada; la
  v3 exige una key gratuita ligada a una cuenta (https://xeno-canto.org/account).
  Si tienes key, este backend es el que mas se parece a la literatura.

Por que iNaturalist es el default y ademas es cientificamente conveniente
------------------------------------------------------------------------
BirdNET V2.4 se entreno principalmente con Xeno-canto y Macaulay. Evaluar
BirdNET sobre Xeno-canto arriesga **leakage de preentrenamiento**: parte del
audio de test pudo estar en su training set, lo que inflaria las metricas.
iNaturalist es un corpus mayormente distinto, asi que ese riesgo baja (no
desaparece: algunas grabaciones se suben a los dos sitios).

A cambio, el audio de iNaturalist es de celular/mano, mas ruidoso y peor
encuadrado que el de Xeno-canto. Para esta tesis eso es una ventaja: se parece
mas a un soundscape real que una grabacion curada de archivo.

Licencias
---------
Solo se descargan grabaciones con licencia Creative Commons explicita. El
recordista, la licencia y la URL quedan en `data/metadata.csv` y en
`data/ATTRIBUTION.csv` para poder citarlos.

Uso
---
    python scripts/fetch_xenocanto.py --max-per-species 20
    python scripts/fetch_xenocanto.py --species "Tinamus major" "Cacicus cela"
    python scripts/fetch_xenocanto.py --backend xenocanto --xc-key TU_KEY
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data" / "raw"

UA = "birdnet-amazon-pilot/0.1 (USFQ undergraduate thesis pilot; contact via GitHub)"

# Amazonia occidental y central. Yasuni/Tiputini cae dentro.
AMAZON_BBOX = dict(swlat=-14.0, swlng=-79.0, nelat=4.0, nelng=-50.0)

# 6 especies elegidas para cubrir los contrastes que la revision marca como
# relevantes (Metcalf et al. 2025: paseriformes peor; rendimiento sube con
# cantidad de material de referencia disponible).
#   orden          | grupo          | audio iNat en la Amazonia
DEFAULT_SPECIES = [
    "Tinamus major",        # Tinamiformes  | no paseriforme, silbo grave |  28
    "Ramphastos tucanus",   # Piciformes    | no paseriforme              | 711
    "Megascops choliba",    # Strigiformes  | no paseriforme, nocturno    |  34
    "Lipaugus vociferans",  # Passeriformes | suboscine, muy sonoro       | 394
    "Cyanocorax violaceus", # Passeriformes | oscine, llamados asperos    |  32
    "Cacicus cela",         # Passeriformes | oscine, imitador            |  23
]

OPEN_LICENSES = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nc-sa"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".wv", ".aac"}


def get_json(url: str, tries: int = 3) -> dict:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r)
        except Exception as exc:
            if attempt == tries - 1:
                raise
            print(f"    reintento {attempt+1} tras {type(exc).__name__}: {exc}")
            time.sleep(2 * (attempt + 1))
    return {}


def download(url: str, dest: Path, tries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 2000:
        return True
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            if dest.stat().st_size < 2000:
                dest.unlink(missing_ok=True)
                return False
            return True
        except Exception as exc:
            if attempt == tries - 1:
                print(f"    fallo descarga {url[:70]}: {type(exc).__name__}")
                dest.unlink(missing_ok=True)
                return False
            time.sleep(2 * (attempt + 1))
    return False


def slug(species: str) -> str:
    return species.replace(" ", "_")


# --------------------------------------------------------------------------
# Backend iNaturalist
# --------------------------------------------------------------------------
def fetch_inaturalist(species: str, max_n: int, bbox: dict, sleep: float,
                      quality: str = "research") -> list[dict]:
    """Devuelve registros listos para descargar, uno por observacion."""
    out, page, seen_sound = [], 1, set()
    while len(out) < max_n and page <= 6:
        params = {
            "taxon_name": species, "sounds": "true", "per_page": 100,
            "page": page, "order_by": "votes", "order": "desc", **bbox,
        }
        if quality:
            params["quality_grade"] = quality
        url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
        data = get_json(url)
        results = data.get("results", [])
        if not results:
            break
        for o in results:
            sounds = o.get("sounds") or []
            if not sounds:
                continue
            s = sounds[0]  # una sola por observacion: evita casi-duplicados
            lic = (s.get("license_code") or "").lower()
            if lic not in OPEN_LICENSES:
                continue
            file_url = s.get("file_url") or ""
            ext = Path(urllib.parse.urlparse(file_url).path).suffix.lower()
            if ext not in AUDIO_EXT:
                continue
            if s.get("id") in seen_sound:
                continue
            seen_sound.add(s.get("id"))
            user = (o.get("user") or {})
            geo = o.get("geojson") or {}
            coords = geo.get("coordinates") or [None, None]
            out.append({
                "recording_id": f"inat{o['id']}",
                "url": file_url,
                "ext": ext,
                "species": species,
                "site": (o.get("place_guess") or "").split(",")[-1].strip() or "unknown",
                "place_full": o.get("place_guess") or "",
                "date": o.get("observed_on") or "",
                "observer": user.get("login") or "unknown",
                "license": lic,
                "source_url": f"https://www.inaturalist.org/observations/{o['id']}",
                "lat": coords[1], "lon": coords[0],
                "quality_grade": o.get("quality_grade") or "",
                "source": "inaturalist",
            })
            if len(out) >= max_n:
                break
        page += 1
        time.sleep(sleep)
    return out


# --------------------------------------------------------------------------
# Backend Xeno-canto v3 (requiere key)
# --------------------------------------------------------------------------
def fetch_xenocanto(species: str, max_n: int, key: str, sleep: float,
                    country: str | None = None) -> list[dict]:
    q = f'sp:"{species}"'
    if country:
        q += f' cnt:"{country}"'
    out, page = [], 1
    while len(out) < max_n and page <= 5:
        url = ("https://xeno-canto.org/api/3/recordings?"
               + urllib.parse.urlencode({"query": q, "key": key, "page": page}))
        data = get_json(url)
        recs = data.get("recordings", [])
        if not recs:
            break
        for r in recs:
            lic = (r.get("lic") or "")
            if "creativecommons" not in lic:
                continue
            file_url = r.get("file") or ""
            if not file_url:
                continue
            ext = Path(urllib.parse.urlparse(file_url).path).suffix.lower() or ".mp3"
            out.append({
                "recording_id": f"XC{r.get('id')}",
                "url": file_url, "ext": ext if ext in AUDIO_EXT else ".mp3",
                "species": species,
                "site": (r.get("cnt") or "unknown"),
                "place_full": f"{r.get('loc','')}, {r.get('cnt','')}",
                "date": r.get("date") or "",
                "observer": r.get("rec") or "unknown",
                "license": lic.split("/licenses/")[-1].rstrip("/") if "/licenses/" in lic else lic,
                "source_url": r.get("url") or "",
                "lat": r.get("lat"), "lon": r.get("lng"),
                "quality_grade": r.get("q") or "",
                "source": "xenocanto",
            })
            if len(out) >= max_n:
                break
        page += 1
        time.sleep(sleep)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["inaturalist", "xenocanto"], default="inaturalist")
    ap.add_argument("--species", nargs="+", default=DEFAULT_SPECIES)
    ap.add_argument("--max-per-species", type=int, default=20)
    ap.add_argument("--xc-key", default=None, help="API key de Xeno-canto v3")
    ap.add_argument("--country", default=None, help="solo backend xenocanto, p.ej. Ecuador")
    ap.add_argument("--sleep", type=float, default=1.0, help="segundos entre llamadas a la API")
    ap.add_argument("--quality", default="research",
                    help="iNat quality_grade; '' para no filtrar")
    ap.add_argument("--global-scope", action="store_true",
                    help="no restringir al bounding box amazonico")
    ap.add_argument("--out-csv", default=str(ROOT / "data" / "metadata.csv"))
    args = ap.parse_args()

    if args.backend == "xenocanto" and not args.xc_key:
        sys.exit("El backend xenocanto necesita --xc-key "
                 "(gratis en https://xeno-canto.org/account). La API v2 fue retirada.")

    bbox = {} if args.global_scope else AMAZON_BBOX
    rows = []
    for sp in args.species:
        print(f"\n=== {sp} ===")
        if args.backend == "inaturalist":
            recs = fetch_inaturalist(sp, args.max_per_species, bbox, args.sleep, args.quality)
        else:
            recs = fetch_xenocanto(sp, args.max_per_species, args.xc_key, args.sleep, args.country)
        print(f"  {len(recs)} grabaciones con licencia abierta")
        sp_dir = RAW / slug(sp)
        sp_dir.mkdir(parents=True, exist_ok=True)
        ok = 0
        for r in recs:
            dest = sp_dir / f"{r['recording_id']}{r['ext']}"
            if download(r["url"], dest):
                r["audio_path"] = str(dest.relative_to(ROOT))
                rows.append(r)
                ok += 1
            time.sleep(0.35)
        print(f"  {ok} descargadas -> {sp_dir}")

    if not rows:
        sys.exit("No se descargo nada. Revisa conectividad o afloja los filtros.")

    cols = ["recording_id", "audio_path", "species", "site", "date", "condition",
            "observer", "license", "source", "source_url", "place_full",
            "lat", "lon", "quality_grade"]
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r.setdefault("condition", "")   # se llena a mano o con annotate_conditions.py
            w.writerow(r)

    att = out_csv.parent / "ATTRIBUTION.csv"
    with open(att, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["recording_id", "species", "observer",
                                          "license", "source", "source_url"],
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\n{len(rows)} grabaciones en total")
    print(f"metadata    -> {out_csv}")
    print(f"atribucion  -> {att}")
    by_sp: dict[str, int] = {}
    for r in rows:
        by_sp[r["species"]] = by_sp.get(r["species"], 0) + 1
    for k, v in sorted(by_sp.items()):
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
