"""What the audio labeler reads from Label Studio's database (read-only `exporter` role).

Annotations are the truth: the labeler keeps no identifications of its own, only
which segments were rejected for which species and how long people spent.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import psycopg

FILES = Path(os.environ.get("LS_FILES", "/label-studio/files"))  # Label Studio's document root
SPECIES_CONTROL = "especie"      # Taxonomy name in configs/audio.xml, stored in every annotation
CLASS_CONTROL = "clase"          # Labels name in configs/audio.xml
NOT_TAXA = {"falso positivo", "No estoy seguro", "Sin identificar"}


def connect():
    return psycopg.connect(os.environ["EXPORT_DSN"])


def projects() -> dict[int, dict]:
    with connect() as con:
        return {p: {"org": o, "title": t, "config": c} for p, o, t, c in con.execute(
            "SELECT id, organization_id, title, label_config FROM public.project")}


def vocabulary(config: str) -> list[dict]:
    """The Taxonomy choices: what the annotation stores (alias, else value) and a
    display name. Audio vocabularies store the scientific name as value and the
    English name as hint; camtrap ones, the Spanish name as value and the scientific
    one as alias."""
    root = ET.fromstring(config)
    tax = root.find(f".//Taxonomy[@name='{SPECIES_CONTROL}']")
    out = []
    for c in (tax.iter("Choice") if tax is not None else []):
        value, alias, hint = c.get("value"), c.get("alias"), c.get("hint") or ""
        if not value or value in NOT_TAXA:
            continue
        key = alias or value
        english = hint.split(" · ")[1] if " · " in hint else hint
        out.append({"scientific_name": key, "label": value,
                    "english": english or (value if alias else ""), "hint": hint})
    return out


def classes(config: str) -> list[str]:
    root = ET.fromstring(config)
    return [l.get("value") for l in root.findall(f".//Labels[@name='{CLASS_CONTROL}']/Label")]


def task_file(data: dict) -> str | None:
    """'datos/audio/…/clip.mp3' from a task's data (`/data/local-files/?d=…`)."""
    for v in (data or {}).values():
        if isinstance(v, str) and v.startswith("/data/local-files/"):
            d = parse_qs(urlparse(v).query).get("d")
            if d:
                return unquote(d[0])
    return None


def tasks(project: int) -> list[tuple[int, str]]:
    with connect() as con:
        rows = con.execute("SELECT id, data FROM public.task WHERE project_id = %s ORDER BY id",
                           (project,)).fetchall()
    return [(t, f) for t, d in rows if (f := task_file(d))]


def regions(result: list[dict]) -> list[dict]:
    """Time regions of an annotation or prediction, with their species if any."""
    by_id: dict[str, dict] = {}
    for r in result or []:
        v = r.get("value") or {}
        if "start" not in v or "end" not in v:
            continue
        g = by_id.setdefault(r.get("id"), {"id": r.get("id"), "start": float(v["start"]),
                                            "end": float(v["end"]), "species": None,
                                            "score": r.get("score")})
        if r.get("type") == "taxonomy":
            path = v.get("taxonomy") or [[]]
            g["species"] = path[0][-1] if path and path[0] else None
    return list(by_id.values())


def annotations(project: int) -> dict[int, list[dict]]:
    """task → its human regions with species: who, when, start, end, species."""
    out: dict[int, list[dict]] = {}
    with connect() as con:
        for task, result, at, email in con.execute("""
                SELECT a.task_id, a.result, coalesce(a.updated_at, a.created_at), u.email
                FROM public.task_completion a JOIN public.task t ON t.id = a.task_id
                LEFT JOIN public.htx_user u ON u.id = a.completed_by_id
                WHERE t.project_id = %s AND NOT a.was_cancelled""", (project,)):
            for g in regions(result):
                if g["species"] and g["species"] not in NOT_TAXA:
                    out.setdefault(task, []).append(
                        {**g, "by": email, "at": at.isoformat() if at else None})
    return out


def predictions(project: int) -> list[dict]:
    """Model predictions stored in Label Studio (Perch, BirdNET via `hub birdnet`):
    one row per region with a species."""
    out = []
    with connect() as con:
        for task, result, score, model in con.execute("""
                SELECT p.task_id, p.result, p.score, p.model_version
                FROM public.prediction p JOIN public.task t ON t.id = p.task_id
                WHERE t.project_id = %s""", (project,)):
            for g in regions(result):
                if g["species"]:
                    s = g["score"] if g["score"] is not None else score
                    out.append({"task": task, "start": g["start"], "end": g["end"],
                                "species": g["species"], "score": float(s) if s is not None else None,
                                "model": model})
    return out
