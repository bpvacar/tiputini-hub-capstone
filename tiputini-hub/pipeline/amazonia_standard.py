"""Plan the Amazon.ia standard view of the TBS camera-trap photos and audio on /NAS.

Runs on the Mac. Reads the NAS file listing (`find -printf '%i\t%n\t%s\t%T@\t%p'`),
`out/hub.sqlite` (dates, dedup hashes, taxa, audio deployments), the site sheets
and the NatureCube exports, and writes to `out/amazonia/`:

    manifest.tsv          src (absolute /NAS path) -> dst (relative to /NAS/Amazon.ia)
    camera-traps/         Camtrap DP 1.0.2 package (deployments, media, observations)
    acoustics/            Darwin Core Archive: Event core + Humboldt, Audubon Core
                          multimedia and Occurrence extensions
    pending.csv           files that cannot meet the standard yet, and why
    duplicates.csv        exact copies left out (same Dropbox content_hash)
    summary.json          counts for the README, the wiki and the thesis

`pipeline/amazonia_link.py` then creates the hard links on the A100. Nothing here
writes to /NAS.

Rules (same as hub-labelstudio/tools/export_camtrapdp.py, so there is one convention):
- deployment = station x year; start/end = first/last photo (no install dates).
- coordinates are never invented: site sheet, then hub sites; otherwise pending.
- timestamps need second/minute precision; local time, UTC-05:00.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
OUT = HUB / "out" / "amazonia"
# site coordinate sheets (camera traps and Mecheros ARUs), versioned in data/sites
SITES = Path(os.environ.get("HUB_SITES_DIR", HUB / "data" / "sites"))
DATA = "/NAS/INVESTIGACIÓN TBS/DATA/"
NC = DATA + "Soundscape Baselines - Sound Forest Lab/NatureCube_2023/"
TZ = "-05:00"
CAMTRAP = "https://raw.githubusercontent.com/tdwg/camtrap-dp/1.0.2/"

PHOTO_SOURCES = {  # path prefix under DATA -> deploymentGroups
    "Proyecto Cámaras Trampa - Jaguares/": "Jaguar project (Blake & Mosquera)",
    "Monitoreos TBS/Cámaras Trampa TBS/": "TBS camera-trap monitoring",
    "LIFEPLAN (Grace R. va revisar)/Lifeplan/Camera Trap/": "LIFEPLAN",
    "Respaldos varios/Cámaras trampa/": "TBS camera-trap backups",
    "Respaldos varios/Franz tarjetas abandonas sep 26/": "Soundscape Baselines Project (SBP)",
    "Soundscape Baselines - Sound Forest Lab/NatureCube_2023/media/Cameras/": "Soundscape Baselines Project (NatureCube)",
}
PHOTO_EXTRA = {"/NAS/MULTIMEDIA/Panthera_onca_2021/": "Panthera onca 2021 (multimedia)"}
AUDIO_EXT = {".dat": "application/octet-stream", ".wav": "audio/wav", ".mp3": "audio/mpeg"}
ALIASES = {"H750": "H700", "H1600": "H1650"}  # same point, two names (wiki: Sitios de camaras trampa)
STATION = re.compile(r"^(Pu|SCh|SH|SP|H|M|P)\s?(\d{3,4})(?![\d.])")
SBP_CARD = re.compile(r"^E([1-6])\.\d+$")
NC_DEVICE = re.compile(r"^0101E([1-6])(WC|ARU)\d$")
MECHEROS = {"Grabaciones TBS": "HAR", "Grabaciones El Edén": "EPF", "Grabaciones Loma del Tigre": "LOMA"}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def mid(path: str) -> str:
    """Same id as tiputini-hub records.record_id: sha1 of the Dropbox path, 16 hex."""
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


def iso(local: str) -> str:
    return local.replace(" ", "T")[:19] + TZ


def write_csv(path: Path, rows: list[dict], fields: list[str], sep=","):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, delimiter=sep, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- inputs

def load_sites(db) -> dict[str, tuple[float, float, str]]:
    sites = {}
    for r in csv.DictReader(open(SITES / "tbs_camera_trap_sites.csv", encoding="utf-8")):
        code = r["codigo"].split("/")[0].strip()
        if r["lat"] and r["lon"]:
            sites[code] = (float(r["lat"]), float(r["lon"]), "TBS site sheet (Inventario, Sitios de estudio y Metadatos.xlsx)")
    for sid, lat, lon, src in db.execute("select site_id, lat, lon, coord_source from sites where lat is not null"):
        code = sid.removeprefix("TBS-")
        code = ALIASES.get(code, code)
        if not code.startswith("WPT_") and code not in sites:
            sites[code] = (lat, lon, f"tiputini-hub sites: {src}")
    for r in csv.DictReader(open(SITES / "tbs_aru_points_mecheros.csv", encoding="utf-8")):
        if r["aru_id"] != "SAN_JAC-00":  # nine points share one id: ambiguous
            sites[r["aru_id"]] = (float(r["lat"]), float(r["lon"]), "ARU_ID_Database.xlsx (Mecheros)")
    return sites


def load_hub(db) -> dict[str, dict]:
    cols = ["source_path", "modality", "content_hash", "event_time", "time_precision", "time_source",
            "time_note", "taxon", "taxon_source", "deployment_id", "site_id", "device_id", "bytes"]
    q = f"select {','.join(cols)} from records where modality in ('image','audio')"
    return {nfc(r[0]): dict(zip(cols, r)) for r in db.execute(q)}


def load_exif(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8", errors="replace"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3 and f[1] == "exif" and f[2][:4].isdigit() and "1970" < f[2][:4] < "2027":
                out["/NAS" + nfc(f[0])] = f[2][:10].replace(":", "-") + " " + f[2][11:19]  # EXIF: 2023:11:30 13:36:08
    return out


def load_corrections() -> set[str]:
    p = HUB / "out/cleanup-2026-10-16/date_corrections.csv"
    return {nfc(r["path"]) for r in csv.DictReader(open(p, encoding="utf-8"))}


def load_nc(name: str) -> dict[str, dict]:
    p = OUT.parent / f"naturecube_{name}.csv"  # copied from the NAS by the Makefile step
    return {NC + r["media"]: r for r in csv.DictReader(open(p, encoding="utf-8"))} if p.exists() else {}


# ---------------------------------------------------------------- classification

def photo_group(p: str) -> str | None:
    for prefix, group in PHOTO_SOURCES.items():
        if p.startswith(DATA + prefix):
            return group
    for prefix, group in PHOTO_EXTRA.items():
        if p.startswith(prefix):
            return group
    return None


COORD_DIR = re.compile(r"^(-0\.\d{4,}),\s*(-7\d\.\d{4,})$")  # 2026.06 folders are named by their GPS point
SBP_DIR = re.compile(r"\bE([1-6])SBP\b")
SALADEROS = {"Harpia1800": "SH1800", "Chorongo": "SCh500"}


def nearest(sites, lat, lon, max_m=30.0):
    best = min(sites.items(), key=lambda kv: (kv[1][0] - lat) ** 2 + (kv[1][1] - lon) ** 2)
    d = 111_320 * ((best[1][0] - lat) ** 2 + (best[1][1] - lon) ** 2) ** 0.5
    return best[0] if d <= max_m else None


def station_of(p: str, sites=None) -> str | None:
    for part in reversed(p.split("/")[:-1]):
        m = COORD_DIR.match(part)
        if m and sites is not None:
            lat, lon = float(m.group(1)), float(m.group(2))
            code = nearest(sites, lat, lon)
            if not code:
                code = f"GPS{lat:.5f}{lon:.5f}"
                sites[code] = (lat, lon, "coordinates written in the folder name")
            return code
        if part in SALADEROS and "/Saladeros/" in p:
            return SALADEROS[part]
        m = NC_DEVICE.match(part) or SBP_CARD.match(part) or SBP_DIR.search(part)
        if m:
            return f"E{m.group(1)}"
        m = STATION.match(part)
        if m:
            code = m.group(1) + m.group(2)
            return ALIASES.get(code, code)
    return None


def slug(reason: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", reason.lower()).strip("-")


def main(listing: str, exif_path: str):
    db = sqlite3.connect(HUB / "out/hub.sqlite")
    sites, hub = load_sites(db), load_hub(db)
    exif, corrected = load_exif(Path(exif_path)), load_corrections()
    nc_cam, nc_aud = load_nc("camera_detections"), load_nc("audio_detections")

    photos, audios = [], []
    for line in open(listing, encoding="utf-8", errors="surrogateescape"):
        ino, nlink, size, mtime, p = line.rstrip("\n").split("\t", 4)
        p = nfc(p)
        name = os.path.basename(p)
        ext = os.path.splitext(name)[1].lower()
        if name.startswith("._") or "/@eaDir/" in p:
            continue
        if ext in (".jpg", ".jpeg"):
            group = photo_group(p)
            if group:
                photos.append(dict(path=p, size=int(size), group=group, hub=hub.get(p[4:])))
        elif ext in AUDIO_EXT and p.startswith(DATA):
            audios.append(dict(path=p, size=int(size), ext=ext, hub=hub.get(p[4:])))

    manifest, pending, duplicates = [], [], []
    summary: dict = {"generated": datetime.now().isoformat(timespec="seconds")}

    def pend(modality, f, reason):
        rel = f["path"].removeprefix(DATA).removeprefix("/NAS/")
        dst = f"pending/{modality}/{slug(reason)}/{rel}"
        pending.append(dict(modality=modality, reason=reason, source=f["path"], link=dst))
        manifest.append((f["path"], dst))

    # ---------------- camera traps
    for f in photos:
        h = f["hub"] or {}
        f["hash"] = h.get("content_hash")
        f["station"] = station_of(f["path"], sites)
        nc = nc_cam.get(f["path"])
        ts, problem = None, None
        if nc and nc["start_timestamp"]:
            # stored with a Z, but it is the camera's local clock: the 22 human photos fall at 06-12 h
            ts = nc["start_timestamp"][:19].replace("T", " ")
        elif f["path"] in corrected:
            problem = "camera clock error (date is an interval)"
        elif h.get("event_time") and h.get("time_precision") in ("second", "minute"):
            ts = h["event_time"]
        elif f["path"] in exif:
            ts = exif[f["path"]].replace("T", " ")
        elif h.get("event_time"):
            problem = "timestamp not precise to the minute"
        else:
            problem = "no timestamp"
        f["ts"] = iso(ts) if ts else None
        if f["ts"] and not problem:
            if f["group"] == "LIFEPLAN":
                problem = "camera without coordinates (LIFEPLAN)"
            elif not f["station"]:
                problem = "station not identifiable from the path"
            elif f["station"] not in sites:
                problem = "station without coordinates"
        f["problem"] = problem

    # exact copies: keep one per content hash, preferring the copy that meets the standard
    by_hash = defaultdict(list)
    for f in photos:
        if f["hash"]:
            by_hash[f["hash"]].append(f)
    drop = set()
    for group in by_hash.values():
        if len(group) > 1:
            group.sort(key=lambda f: (f["problem"] is not None, f["path"]))
            for g in group[1:]:
                drop.add(g["path"])
                duplicates.append(dict(modality="camera-traps", kept=group[0]["path"], duplicate=g["path"]))

    deps, media, obs = {}, [], []
    for f in photos:
        if f["path"] in drop:
            continue
        if f["problem"]:
            pend("camera-traps", f, f["problem"])
            continue
        st, year = f["station"], f["ts"][:4]
        dep_id = f"{st}_{year}"
        lat, lon, csrc = sites[st]
        d = deps.setdefault(dep_id, dict(deploymentID=dep_id, locationID=st, locationName=st, latitude=lat,
                                         longitude=lon, coordinateUncertainty=30, deploymentStart=f["ts"],
                                         deploymentEnd=f["ts"], groups=set(), csrc=csrc))
        d["deploymentStart"] = min(d["deploymentStart"], f["ts"])
        d["deploymentEnd"] = max(d["deploymentEnd"], f["ts"])
        d["groups"].add(f["group"])
        media_id = mid(f["path"][4:])
        name = os.path.basename(f["path"])
        dst = f"camera-traps/media/{dep_id}/{f['ts'][:19].replace(':', '').replace('-', '')}_{media_id[:8]}{os.path.splitext(name)[1].lower()}"
        manifest.append((f["path"], dst))
        media.append(dict(mediaID=media_id, deploymentID=dep_id, captureMethod="activityDetection",
                          timestamp=f["ts"], filePath=dst.removeprefix("camera-traps/"), filePublic="false",
                          fileName=name, fileMediatype="image/jpeg",
                          mediaComments=f"source: {f['path'].removeprefix('/NAS')}"))
        base = dict(deploymentID=dep_id, mediaID=media_id, eventStart=f["ts"], eventEnd=f["ts"],
                    observationLevel="media")
        nc = nc_cam.get(f["path"])
        h = f["hub"] or {}
        if nc:
            reviewed = nc["label_status"] in ("verified", "modified")
            sci = nc["species"] or nc["label"]
            otype = "blank" if nc["blank"] == "True" else "human" if sci == "Homo sapiens" else "animal" if sci else "unknown"
            obs.append(dict(base, observationID=f"{media_id}-nc", observationType=otype,
                            scientificName="" if otype in ("blank", "human") else sci,
                            count=nc["number_of_individuals"] if otype == "animal" else "",
                            classificationMethod="human" if reviewed else "machine",
                            classifiedBy="Sound Forest Lab (shared NatureCube account)" if reviewed else "NatureCube pipeline",
                            classificationProbability="" if reviewed else round(float(nc["prediction_accuracy"] or 0) / 100, 4),
                            observationComments=f"NatureCube label_status={nc['label_status']}"))
        elif h.get("taxon") and h.get("taxon_source") in ("camera_trap_filename", "camera_trap_filename_dictionary",
                                                          "filename", "path"):
            human = h["taxon"] == "Homo sapiens"
            obs.append(dict(base, observationID=f"{media_id}-1", observationType="human" if human else "animal",
                            scientificName="" if human else h["taxon"], classificationMethod="human",
                            observationComments=f"species written by the original team in the {h['taxon_source'].replace('_', ' ')}; "
                                                "annotator not recorded"))
    deployments = []
    for d in deps.values():
        deployments.append(dict(d, deploymentGroups=" | ".join(sorted(d["groups"])),
                                deploymentComments=("Deployment = station x year. Start and end are the first and last photo: "
                                                    f"installation dates are not recorded. Coordinates: {d['csrc']}.")))
    write_camtrap(deployments, media, obs)
    summary["camera_traps"] = dict(
        photos_in_scope=len(photos), duplicates_left_out=len(drop), standard=len(media),
        pending=sum(1 for p in pending if p["modality"] == "camera-traps"),
        deployments=len(deployments), stations=len({d["locationID"] for d in deployments}),
        observations=len(obs), observations_by_method=dict(Counter(o["classificationMethod"] for o in obs)),
        pending_by_reason=dict(Counter(p["reason"] for p in pending if p["modality"] == "camera-traps")),
        standard_by_group=dict(Counter(f["group"] for f in photos if f["path"] not in drop and not f["problem"])))

    # ---------------- acoustics
    events, multimedia, occurrences, humboldt = [], [], [], {}
    for f in audios:
        p, h = f["path"], f["hub"] or {}
        rel = p.removeprefix(DATA)
        nc = nc_aud.get(p)
        loc = when = None
        if nc:
            dev = nc["device_id"]                       # 101E1ARU1
            loc = f"E{dev[4]}"
            m = re.search(r"_(\d{8}T\d{6})-0500_", p)
            when = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").strftime("%Y-%m-%d %H:%M:%S") if m else None
            dataset, protocol, rec_id = "Soundscape Baselines Project (NatureCube export)", \
                "Passive acoustic monitoring, BAR-LT recorders, 30-min WAV files; this file is a 5 s mp3 clip", dev
        elif "Proyecto_Mecheros" in p:
            parts = rel.split("/")
            prefix = MECHEROS.get(parts[3])
            loc = f"{prefix}-{int(parts[4]):03d}" if prefix and parts[4].isdigit() else None
            when = h.get("event_time") if h.get("time_precision") in ("second", "minute") else None
            dataset, protocol, rec_id = "Flare Project (Mecheros), Juan Fco. Herrera", \
                "Passive acoustic monitoring, 10-min recordings every 15 min from 05:45 to 08:00, two mornings per point", loc
        else:
            dataset = protocol = rec_id = None
        reason = None
        if "LIFEPLAN" in p:
            reason = "recorder without coordinates (LIFEPLAN)"
        elif not dataset:
            reason = "not a passive acoustic monitoring deployment"
        elif not loc or loc not in sites:
            reason = "recorder without coordinates"
        elif not when:
            reason = "no timestamp"
        if reason:
            pend("acoustics", f, reason)
            continue
        lat, lon, csrc = sites[loc]
        dep_id = f"{rec_id}_{when[:4]}"
        if dep_id not in humboldt:
            humboldt[dep_id] = dict(eventID=dep_id, start=when, end=when, seconds=0.0, n=0, dataset=dataset,
                                    loc=loc, lat=lat, lon=lon, csrc=csrc, protocol=protocol)
        hb = humboldt[dep_id]
        hb["start"], hb["end"] = min(hb["start"], when), max(hb["end"], when)
        hb["n"] += 1
        if f["ext"] == ".wav":
            hb["seconds"] += max(f["size"] - 44, 0) / 96000  # 48 kHz, 16-bit, mono (checked for Mecheros)
        rec_event = mid(p[4:])
        dst = f"acoustics/media/{dep_id}/{os.path.basename(p)}"
        manifest.append((p, dst))
        events.append(dict(eventID=rec_event, parentEventID=dep_id, eventType="Recording", eventDate=iso(when),
                           locationID=loc, decimalLatitude=lat, decimalLongitude=lon, geodeticDatum="EPSG:4326",
                           samplingProtocol=protocol, datasetName=dataset,
                           eventRemarks=f"source: {p.removeprefix('/NAS')}"))
        multimedia.append(dict(eventID=rec_event, identifier=dst.removeprefix("acoustics/"), type="Sound",
                               format=AUDIO_EXT[f["ext"]], created=iso(when), source=p.removeprefix("/NAS")))
        if nc and nc["blank"] != "True" and (nc["species"] or nc["label"]):
            reviewed = nc["label_status"] == "verified"
            occurrences.append(dict(
                eventID=rec_event, occurrenceID=f"{rec_event}-1", basisOfRecord="MachineObservation",
                occurrenceStatus="present", scientificName=nc["species"] or nc["label"], kingdom="Animalia",
                **{k: nc[k] for k in ("class", "order", "family", "genus")}, vernacularName=nc["common_name"],
                identifiedBy="Sound Forest Lab (shared NatureCube account)" if reviewed else "Perch 2.0 (NatureCube pipeline)",
                identificationVerificationStatus="verified" if reviewed else nc["label_status"],
                identificationRemarks=f"Perch 2.0 score {float(nc['prediction_accuracy'] or 0):.1f}/100"))
    parents = []
    for hb in humboldt.values():
        parents.append(dict(eventID=hb["eventID"], eventType="Deployment",
                            eventDate=f"{iso(hb['start'])}/{iso(hb['end'])}", locationID=hb["loc"],
                            decimalLatitude=hb["lat"], decimalLongitude=hb["lon"], geodeticDatum="EPSG:4326",
                            samplingProtocol=hb["protocol"], datasetName=hb["dataset"],
                            eventRemarks=f"Recorder x year. Coordinates: {hb['csrc']}."))
        hb.update({"eco:isAbsenceReported": "false", "eco:protocolNames": "passive acoustic monitoring",
                   "eco:samplingEffortValue": round(hb["seconds"] / 3600, 2) if hb["seconds"] else "",
                   "eco:samplingEffortUnit": "recording hours" if hb["seconds"] else "",
                   "eco:isSamplingEffortReported": "true" if hb["seconds"] else "false"})
    write_dwca(parents + events, list(humboldt.values()), multimedia, occurrences)
    summary["acoustics"] = dict(
        files_in_scope=len(audios), standard=len(events), deployments=len(parents),
        occurrences=len(occurrences),
        occurrences_verified=sum(1 for o in occurrences if o["identificationVerificationStatus"] == "verified"),
        pending=sum(1 for p in pending if p["modality"] == "acoustics"),
        pending_by_reason=dict(Counter(p["reason"] for p in pending if p["modality"] == "acoustics")))

    write_csv(OUT / "pending.csv", pending, ["modality", "reason", "source", "link"])
    write_csv(OUT / "duplicates.csv", duplicates, ["modality", "kept", "duplicate"])
    dsts = [d for _, d in manifest]
    assert len(dsts) == len(set(dsts)), "two files would land on the same link"
    with open(OUT / "manifest.tsv", "w", encoding="utf-8") as f:
        for s, d in manifest:
            f.write(f"{s}\t{d}\n")
    summary["links"] = len(manifest)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- writers

DEP_F = ["deploymentID", "locationID", "locationName", "latitude", "longitude", "coordinateUncertainty",
         "deploymentStart", "deploymentEnd", "setupBy", "cameraID", "cameraModel", "cameraDelay", "cameraHeight",
         "cameraDepth", "cameraTilt", "cameraHeading", "detectionDistance", "timestampIssues", "baitUse",
         "featureType", "habitat", "deploymentGroups", "deploymentTags", "deploymentComments"]
MED_F = ["mediaID", "deploymentID", "captureMethod", "timestamp", "filePath", "filePublic", "fileName",
         "fileMediatype", "exifData", "favorite", "mediaComments"]
OBS_F = ["observationID", "deploymentID", "mediaID", "eventID", "eventStart", "eventEnd", "observationLevel",
         "observationType", "cameraSetupType", "scientificName", "count", "lifeStage", "sex", "behavior",
         "individualID", "individualPositionRadius", "individualPositionAngle", "individualSpeed", "bboxX", "bboxY",
         "bboxWidth", "bboxHeight", "classificationMethod", "classifiedBy", "classificationTimestamp",
         "classificationProbability", "observationTags", "observationComments"]


def write_camtrap(deployments, media, obs):
    d = OUT / "camera-traps"
    write_csv(d / "deployments.csv", deployments, DEP_F)
    write_csv(d / "media.csv", media, MED_F)
    write_csv(d / "observations.csv", obs, OBS_F)
    lats, lons = [x["latitude"] for x in deployments], [x["longitude"] for x in deployments]
    taxa = sorted({o["scientificName"] for o in obs if o["scientificName"]})
    pkg = {
        "profile": CAMTRAP + "camtrap-dp-profile.json",
        "name": "tbs-camera-traps",
        "id": "tbs-camera-traps-amazonia",
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "title": "Tiputini Biodiversity Station camera traps (Amazon.ia standard view of the TBS workspace)",
        "contributors": [{"title": "Tiputini Biodiversity Station, Universidad San Francisco de Quito",
                          "role": "publisher", "organization": "Universidad San Francisco de Quito"}],
        "description": ("Camera-trap photos from the TBS workspace (/NAS), as hard links. Built by "
                        "tiputini-hub/pipeline/amazonia_standard.py. Not for publication: licence, rights holder "
                        "and contributors are still to be confirmed with TBS."),
        "version": "0.1",
        "project": {"id": "tbs-camera-traps", "title": "TBS camera traps (all projects)",
                    "samplingDesign": "targeted", "captureMethod": ["activityDetection"],
                    "individualAnimals": False, "observationLevel": ["media"]},
        "coordinatePrecision": 0.0001,
        "spatial": {"type": "Polygon", "coordinates": [[[min(lons), min(lats)], [max(lons), min(lats)],
                                                        [max(lons), max(lats)], [min(lons), max(lats)],
                                                        [min(lons), min(lats)]]]},
        "temporal": {"start": min(x["deploymentStart"] for x in deployments)[:10],
                     "end": max(x["deploymentEnd"] for x in deployments)[:10]},
        "taxonomic": [{"scientificName": t} for t in taxa],
        "resources": [{"name": n, "path": f"{n}.csv", "profile": "tabular-data-resource", "format": "csv",
                       "mediatype": "text/csv", "encoding": "utf-8", "schema": CAMTRAP + f"{n}-table-schema.json"}
                      for n in ("deployments", "media", "observations")],
    }
    (d / "datapackage.json").write_text(json.dumps(pkg, indent=2, ensure_ascii=False))


DWC, AC, DC, ECO = "http://rs.tdwg.org/dwc/terms/", "http://rs.tdwg.org/ac/terms/", "http://purl.org/dc/terms/", \
    "http://rs.tdwg.org/eco/terms/"
EVENT_F = [("eventID", DWC), ("parentEventID", DWC), ("eventType", DWC), ("eventDate", DWC), ("locationID", DWC),
           ("decimalLatitude", DWC), ("decimalLongitude", DWC), ("geodeticDatum", DWC), ("samplingProtocol", DWC),
           ("datasetName", DWC), ("eventRemarks", DWC)]
HUMB_F = [("eventID", None), ("isAbsenceReported", ECO), ("protocolNames", ECO), ("samplingEffortValue", ECO),
          ("samplingEffortUnit", ECO), ("isSamplingEffortReported", ECO)]
MM_F = [("eventID", None), ("identifier", DC), ("type", DC), ("format", DC), ("created", DC), ("source", DC)]
OCC_F = [("eventID", None), ("occurrenceID", DWC), ("basisOfRecord", DWC), ("occurrenceStatus", DWC),
         ("scientificName", DWC), ("kingdom", DWC), ("class", DWC), ("order", DWC), ("family", DWC), ("genus", DWC),
         ("vernacularName", DWC), ("identifiedBy", DWC), ("identificationVerificationStatus", DWC),
         ("identificationRemarks", DWC)]


def write_dwca(events, humboldt, multimedia, occurrences):
    d = OUT / "acoustics"
    write_csv(d / "event.txt", events, [k for k, _ in EVENT_F], sep="\t")
    hrows = [{k.removeprefix("eco:"): v for k, v in h.items()} for h in humboldt]
    write_csv(d / "humboldt.txt", hrows, [k for k, _ in HUMB_F], sep="\t")
    write_csv(d / "multimedia.txt", multimedia, [k for k, _ in MM_F], sep="\t")
    write_csv(d / "occurrence.txt", occurrences, [k for k, _ in OCC_F], sep="\t")

    def block(tag, row_type, fname, fields):
        idx = '<id index="0"/>' if tag == "core" else '<coreid index="0"/>'
        flds = "\n".join(f'    <field index="{i}" term="{ns}{k}"/>' for i, (k, ns) in enumerate(fields) if ns)
        return (f'  <{tag} encoding="UTF-8" fieldsTerminatedBy="\\t" linesTerminatedBy="\\n" fieldsEnclosedBy="" '
                f'ignoreHeaderLines="1" rowType="{row_type}">\n    <files><location>{fname}</location></files>\n'
                f'    {idx}\n{flds}\n  </{tag}>')

    meta = "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<archive xmlns="http://rs.tdwg.org/dwc/text/">',
        block("core", DWC + "Event", "event.txt", EVENT_F),
        block("extension", ECO + "Event", "humboldt.txt", HUMB_F),
        block("extension", AC + "Multimedia", "multimedia.txt", MM_F),
        block("extension", DWC + "Occurrence", "occurrence.txt", OCC_F),
        "</archive>", ""])
    (d / "meta.xml").write_text(meta, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
