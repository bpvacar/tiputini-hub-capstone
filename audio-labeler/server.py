#!/usr/bin/env python3
"""The audio labeler: a grid of candidate segments to confirm or reject by species.

The species search for camera traps (search/server.py) applied to sound. Pick a
species; the grid shows segments of the project's recordings, each with its
spectrogram and a play button, ranked by one of four sources:

  birdnet      BirdNET V2.4's score for the species, on its 3 s windows
  similar      similarity of BirdNET embeddings to the segments people confirmed
  predictions  model predictions already in Label Studio (Perch, `hub birdnet`)
  events       what the model-free event detector found, ranked by similarity to
               the confirmed segments (or by BirdNET's score while there are none)

What is confirmed is written to Label Studio under the name of whoever confirms it,
with their session, as a region (start, end) with the species in the clip's
annotation. Rejections and the effort log stay here (search-data/), because Label
Studio has no place for them.

    docker compose --profile audio up -d audio      # https://<server>:8081/hub/audio/

Same rules as the species search: no accounts or tokens of its own, a person only
sees the projects of their active HUB space, and writes go through the guard.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import secrets
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import effort  # noqa: E402
import events  # noqa: E402
import hubdata  # noqa: E402
import sound  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
HUB_CSS = Path(os.environ.get("HUB_CSS", "/app/hub.css"))   # search/web/styles.css
PUBLIC = os.environ.get("LS_PUBLIC_URL", "").rstrip("/")
TOP = 3                     # the similarity score is the mean of the TOP most similar examples
SAME_REGION = 0.5           # overlap (of the shorter) that makes two time spans the same
REFRESH = 300               # s between re-reads of the annotations
WHOAMI_TTL = 60
PAD = 0.5                   # s of context played and drawn around a segment
CARD = (360, 150)           # spectrogram card, px
VIEW_MAX = 30.0             # s of recording drawn in the panel
CLASS = os.environ.get("AUDIO_CLASS", "Ave")   # value of the `clase` label written on confirm
SOURCES = ("birdnet", "similar", "predictions", "events")
CREATED, ADDED, ALREADY_LABELED = "created", "added", "already_labeled"

# Writing a region is read-modify-write on the clip's annotation: two confirms of the
# same clip at once would both see "no annotation" and each create one (it happened to
# the species search on 2026-11-13..15). One lock per task, shared by every request.
_task_locks: defaultdict[int, threading.Lock] = defaultdict(threading.Lock)
_task_locks_guard = threading.Lock()


def task_lock(task) -> threading.Lock:
    with _task_locks_guard:
        return _task_locks[int(task)]


def overlap(a0, a1, b0, b1) -> float:
    """Overlap as a fraction of the shorter span."""
    inter = min(a1, b1) - max(a0, b0)
    return max(0.0, inter) / max(1e-6, min(a1 - a0, b1 - b0))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LRU(OrderedDict):
    def __init__(self, size):
        super().__init__()
        self.size, self.lock = size, threading.Lock()

    def get_or(self, key, make):
        with self.lock:
            if key in self:
                self.move_to_end(key)
                return self[key]
        value = make()
        with self.lock:
            self[key] = value
            while len(self) > self.size:
                self.popitem(last=False)
        return value


_images = LRU(4000)


# --------------------------------------------------------------------- state --
class State:
    """One audio project's index, loaded once, plus its annotations (refreshed)."""

    def __init__(self, a, project: int, info: dict):
        self.project, self.title = project, info["title"]
        folder = Path(a.index) / f"audio-p{project}"
        with open(folder / "segments.csv", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        for r in self.rows:
            r["task"] = int(r["task"])
            for k in ("start", "end", "window"):
                r[k] = float(r[k])
            for k in ("fmin", "fmax", "strength"):
                r[k] = float(r[k]) if r[k] else None
        with open(folder / "files.csv", encoding="utf-8") as f:
            self.files = {int(r["task"]): {"file": r["file"], "duration": float(r["duration"]),
                                           "sr": int(r["sr"]), "events": int(r["events"])}
                          for r in csv.DictReader(f)}
        self.vectors = np.load(folder / "embeddings.npy").astype(np.float32)
        self.scores = np.load(folder / "scores.npy")
        top = np.load(folder / "top.npz")
        self.top_index, self.top_score = top["index"], top["score"]
        self.birdnet_labels = (folder / "labels.txt").read_text(encoding="utf-8").splitlines()
        sp = json.loads((folder / "species.json").read_text(encoding="utf-8"))
        self.columns = {s: i for i, s in enumerate(sp["columns"])}
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.by_id = {r["id"]: i for i, r in enumerate(self.rows)}
        self.by_task: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(self.rows):
            self.by_task[r["task"]].append(i)
        self.kind = np.array([r["kind"] for r in self.rows])
        self.taxa = hubdata.vocabulary(info["config"])
        self.species_names = {t["scientific_name"] for t in self.taxa}
        self.rejections = effort.Rejections(Path(a.data) / "audio-rejections.db")
        self.lock = threading.Lock()
        self.regions: dict[int, list[dict]] = {}     # task → human regions with species
        self.predicted: list[dict] = []
        self.refresh()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            time.sleep(REFRESH)
            self.refresh()

    def refresh(self) -> int:
        try:
            regions = hubdata.annotations(self.project)
            predicted = hubdata.predictions(self.project)
        except Exception as e:                                       # noqa: BLE001
            print(f"could not read project {self.project}: {e}", file=sys.stderr)
            return sum(len(v) for v in self.regions.values())
        # predictions become segments of their own, on the fly (they have no embedding)
        for p in predicted:
            p["id"] = f"t{p['task']}-p{round(p['start'] * 1000)}-{round(p['end'] * 1000)}"
        with self.lock:
            self.regions, self.predicted = regions, predicted
            self.predicted_by_id = {p["id"]: p for p in predicted}
        return sum(len(v) for v in regions.values())

    # ---------------------------------------------------------------- lookup --
    def segment(self, sid: str) -> dict | None:
        i = self.by_id.get(sid)
        if i is not None:
            return self.rows[i]
        p = self.predicted_by_id.get(sid)
        if p:
            return {"id": sid, "task": p["task"], "kind": "prediction", "start": p["start"],
                    "end": p["end"], "fmin": None, "fmax": None, "strength": None,
                    "window": p["start"]}
        return None

    def identification(self, seg: dict) -> dict | None:
        """The human region this segment falls in, if any."""
        best, best_ov = None, 0.0
        for g in self.regions.get(seg["task"], []):
            ov = overlap(seg["start"], seg["end"], g["start"], g["end"])
            if ov > best_ov:
                best, best_ov = g, ov
        if best and best_ov >= SAME_REGION:
            return {"scientific_name": best["species"], "by": best.get("by"), "at": best.get("at")}
        return None

    def examples(self, species: str) -> list[int]:
        """Index rows that fall in a region people labeled as `species`."""
        out = []
        for task, regs in self.regions.items():
            for g in regs:
                if g["species"] != species:
                    continue
                for i in self.by_task.get(task, []):
                    r = self.rows[i]
                    if overlap(r["start"], r["end"], g["start"], g["end"]) >= SAME_REGION:
                        out.append(i)
        return out

    def taxon(self, species: str) -> dict | None:
        return next((t for t in self.taxa if t["scientific_name"] == species), None)

    # ---------------------------------------------------------------- search --
    def search(self, species: str, source: str, identified="no", limit=300) -> dict:
        taxon = self.taxon(species)
        rejected = self.rejections.for_species(self.project, species)
        examples = self.examples(species)
        col = self.columns.get(species)
        note = None

        if source == "predictions":
            with self.lock:
                cands = [p for p in self.predicted if p["species"] == species]
            items = sorted(((self.segment(p["id"]), p["score"] or 0.0) for p in cands),
                           key=lambda x: -x[1])
            ranked_by = "model score in Label Studio"
            if not cands:
                note = "no model prediction of this species in Label Studio"
        else:
            if source == "events":
                idx = np.flatnonzero(self.kind == "event")
            else:
                idx = np.flatnonzero(self.kind == "window")
            use_examples = source in ("similar", "events") and examples
            if use_examples:
                E = self.vectors[idx]
                sims = E @ self.vectors[np.array(examples)].T
                k = min(TOP, len(examples))
                score = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)
                ranked_by = f"similarity to {len(examples)} confirmed segments"
            elif col is not None:
                score = self.scores[idx, col].astype(np.float32)
                ranked_by = "BirdNET score"
                if source == "similar":
                    note = "no confirmed segments of this species yet: ranked by BirdNET"
            else:
                score = (np.array([self.rows[i]["strength"] or 0 for i in idx], np.float32)
                         if source == "events" else np.zeros(len(idx), np.float32))
                ranked_by = "detector strength" if source == "events" else "nothing"
                note = "BirdNET does not know this species and nobody has confirmed it yet"
            order = np.argsort(-score)
            items = [(self.rows[idx[o]], float(score[o])) for o in order]

        results, total = [], 0
        ex = set(examples)
        kept: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for seg, score in items:
            if seg is None:
                continue
            if seg["kind"] == "window":
                # BirdNET's windows overlap (3 s every second): of the windows of a
                # recording that overlap, only the best ranked one is shown
                if any(seg["start"] < b and a < seg["end"] for a, b in kept[seg["task"]]):
                    continue
                kept[seg["task"]].append((seg["start"], seg["end"]))
            ident = self.identification(seg)
            if identified == "no" and (ident or seg["id"] in rejected):
                continue
            if identified == "yes" and not (ident and ident["scientific_name"] == species):
                continue
            if self.by_id.get(seg["id"]) in ex and identified == "no":
                continue
            total += 1
            if len(results) < limit:
                results.append(self.card(seg, score, ident, len(results) + 1))
        return {"source": source, "ranked_by": ranked_by, "examples": len(examples),
                "total": total, "taxon": taxon, "note": note, "results": results}

    def card(self, seg: dict, score: float, ident, rank: int) -> dict:
        f = self.files.get(seg["task"], {})
        return {"rank": rank, "id": seg["id"], "kind": seg["kind"], "task": seg["task"],
                "start": seg["start"], "end": seg["end"], "fmin": seg["fmin"], "fmax": seg["fmax"],
                "score": round(score, 4), "file": f.get("file"), "duration": f.get("duration"),
                "sr": f.get("sr"),
                "identification": ident}

    def species_summary(self) -> list[dict]:
        with self.lock:
            count = Counter(g["species"] for regs in self.regions.values() for g in regs)
            predicted = Counter(p["species"] for p in self.predicted)
        return sorted(({**t, "labeled": count.get(t["scientific_name"], 0),
                        "predicted": predicted.get(t["scientific_name"], 0),
                        "birdnet": t["scientific_name"] in self.columns} for t in self.taxa),
                      key=lambda e: (-e["labeled"], -e["predicted"], e["scientific_name"]))

    # ---------------------------------------------------------------- detail --
    def detail(self, sid: str) -> dict | None:
        seg = self.segment(sid)
        if seg is None:
            return None
        f = self.files.get(seg["task"], {})
        dur = f.get("duration", seg["end"])
        a = max(0.0, (seg["start"] + seg["end"]) / 2 - VIEW_MAX / 2)
        b = min(dur, a + VIEW_MAX)
        a = max(0.0, b - VIEW_MAX)
        evs = [self.rows[i] for i in self.by_task.get(seg["task"], [])
               if self.rows[i]["kind"] == "event" and self.rows[i]["end"] > a and self.rows[i]["start"] < b]
        i = self.by_id.get(sid)
        top = []
        if i is not None:
            top = [{"label": self.birdnet_labels[int(k)], "score": round(float(s), 3)}
                   for k, s in zip(self.top_index[i], self.top_score[i])]
        with self.lock:
            regs = list(self.regions.get(seg["task"], []))
            preds = [p for p in self.predicted if p["task"] == seg["task"]]
        return {
            "segment": {k: seg[k] for k in ("id", "kind", "task", "start", "end", "fmin", "fmax", "strength")},
            "identification": self.identification(seg),
            "file": f.get("file"), "duration": dur, "sample_rate": f.get("sr"),
            "view": {"start": round(a, 3), "end": round(b, 3), "fmax": sound.F_MAX},
            "events": [{k: e[k] for k in ("id", "start", "end", "fmin", "fmax", "strength")} for e in evs],
            "regions": regs, "predictions": preds, "birdnet_top": top,
            "label_studio": f"{PUBLIC}/projects/{self.project}/data?task={seg['task']}",
            "detector": self.meta.get("detector"),
        }

    def path(self, task: int) -> str:
        return str(hubdata.FILES / self.files[task]["file"])


# ------------------------------------------------- spectrograms and audio --
def card_png(s: State, seg: dict) -> bytes:
    """The segment with PAD s each side, its own colour scale."""
    def make():
        dur = s.files[seg["task"]]["duration"]
        a, b = max(0.0, seg["start"] - PAD), min(dur, seg["end"] + PAD)
        y, sr = sound.read(s.path(seg["task"]), a, b)
        S, freqs, _ = sound.spectrogram(y, sr)
        return sound.png(sound.image(S, *CARD))
    return _images.get_or(("card", s.project, seg["id"]), make)


def view_png(s: State, task: int, a: float, b: float, width: int) -> bytes:
    """A stretch of the recording for the panel, with the detector's frame score drawn
    as a strip under it: the figure of what the detector sees."""
    def make():
        y, sr = sound.read(s.path(task), a, b)
        S, freqs, _ = sound.spectrogram(y, sr)
        h, strip = 260, 46
        img = Image.new("RGB", (width, h + strip), (18, 18, 24))
        img.paste(sound.image(S, width, h), (0, 0))
        score, _, _, dt = events.score(y, sr)
        if len(score):
            xs = np.linspace(0, width - 1, len(score))
            top = max(float(score.max()), events.HIGH * 1.5)
            pts = [(float(x), h + strip - 4 - max(0.0, float(v)) / top * (strip - 8))
                   for x, v in zip(xs, score)]
            d = ImageDraw.Draw(img)
            for thr, col in ((events.LOW, (120, 120, 140)), (events.HIGH, (200, 160, 90))):
                yy = h + strip - 4 - thr / top * (strip - 8)
                d.line([(0, yy), (width, yy)], fill=col, width=1)
            d.line(pts, fill=(95, 211, 243), width=2)
        return sound.png(img)
    return _images.get_or(("view", s.project, task, round(a, 2), round(b, 2), width), make)


def clip_wav(s: State, seg: dict) -> bytes:
    dur = s.files[seg["task"]]["duration"]
    a, b = max(0.0, seg["start"] - PAD), min(dur, seg["end"] + PAD)
    y, sr = sound.read(s.path(seg["task"]), a, b)
    return sound.wav(y, sr)


# ------------------------------------------------------- Label Studio (API) --
def api(path: str, auth: dict[str, str], method="GET", body=None, timeout=120):
    """Label Studio API call as the person (session cookie + CSRF), as in search/server.py."""
    url = os.environ.get("LS_URL", "http://nginx:8085") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in auth.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail")
        except Exception:                                         # noqa: BLE001
            detail = None
        raise RuntimeError(detail or f"Label Studio answered {e.code}") from None


def parse_cookies(raw: str) -> dict[str, str]:
    return dict(p.strip().split("=", 1) for p in raw.split(";") if "=" in p)


def ls_auth(cookies: dict[str, str]) -> dict[str, str]:
    session = cookies.get("sessionid")
    if not session:
        return {}
    csrf = cookies.get("csrftoken", "")
    auth = {"Cookie": f"sessionid={session}" + (f"; csrftoken={csrf}" if csrf else "")}
    if csrf:
        auth["X-CSRFToken"] = csrf
    return auth


def region(seg: dict, species: str, duration: float) -> list[dict]:
    """One segment = two results with the same id: its class and its species."""
    base = dict(start=round(seg["start"], 3), end=round(seg["end"], 3), channel=0)
    common = dict(id=secrets.token_hex(5), to_name="audio", original_length=round(duration, 3))
    return [dict(common, from_name=hubdata.CLASS_CONTROL, type="labels",
                 value={**base, "labels": [CLASS]}),
            dict(common, from_name=hubdata.SPECIES_CONTROL, type="taxonomy",
                 value={**base, "taxonomy": [[species]]})]


def write(s: State, auth, seg: dict, species: str) -> tuple[str, str | None]:
    """Adds the segment with its species to the clip's annotation (or creates it).
    A region of the same species over the same span is not written twice."""
    task = seg["task"]
    new = region(seg, species, s.files[task]["duration"])
    with task_lock(task):
        t = api(f"/api/tasks/{task}", auth)
        anns = [a for a in (t.get("annotations") or []) if not a.get("was_cancelled")]
        if not anns:
            api(f"/api/tasks/{task}/annotations/", auth, "POST", {"result": new, "was_cancelled": False})
            return CREATED, new[0]["id"]
        an = anns[0]
        for g in hubdata.regions(an.get("result")):
            if g["species"] == species and overlap(seg["start"], seg["end"], g["start"], g["end"]) >= SAME_REGION:
                return ALREADY_LABELED, None
        api(f"/api/annotations/{an['id']}/", auth, "PATCH", {"result": (an.get("result") or []) + new})
        return ADDED, new[0]["id"]


def unwrite(s: State, auth, seg: dict, region_id: str) -> None:
    """Undoes write(): takes the region out, or deletes the annotation if it was all it had."""
    with task_lock(seg["task"]):
        for an in api(f"/api/tasks/{seg['task']}", auth).get("annotations") or []:
            result = an.get("result") or []
            keep = [r for r in result if r.get("id") != region_id]
            if len(keep) == len(result):
                continue
            if keep:
                api(f"/api/annotations/{an['id']}/", auth, "PATCH", {"result": keep})
            else:
                api(f"/api/annotations/{an['id']}/", auth, "DELETE")
            return


# -------------------------------------------------------------------- server --
class Handler(BaseHTTPRequestHandler):
    states: dict[int, State] = {}
    projects: dict[int, dict] = {}
    sessions: dict[str, tuple[float, dict | None]] = {}
    log: effort.Log | None = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if not self.path.startswith(("/spec/", "/clip/", "/hub.css", "/audio.css", "/app.js", "/api/beat")):
            print(f"{self.address_string()} {fmt % args}", flush=True)

    def respond(self, code: int, body: bytes, content_type="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def json(self, code: int, data, headers=None):
        self.respond(code, json.dumps(data, ensure_ascii=False).encode(),
                     "application/json; charset=utf-8", headers)

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def session(self, fresh=False) -> dict | None:
        auth = ls_auth(parse_cookies(self.headers.get("Cookie", "")))
        if not auth:
            return None
        key = hashlib.sha256(auth["Cookie"].split(";")[0].encode()).hexdigest()
        now = time.time()
        hit = self.sessions.get(key)
        if hit and hit[0] > now and not fresh:
            who = hit[1]
        else:
            try:
                who = api("/api/current-user/whoami", {"Cookie": auth["Cookie"]}, timeout=10)
            except RuntimeError:
                who = None
            if len(self.sessions) > 5000:
                self.sessions.clear()
            self.sessions[key] = (now + (WHOAMI_TTL if who else 5), who)
        if not who:
            return None
        return {"user": who.get("email", "?"), "id": who.get("id"), "auth": auth,
                "org": who.get("active_organization")}

    def allowed(self, session) -> list[int]:
        return [p for p in self.states if self.projects.get(p, {}).get("org") == session["org"]]

    def pick(self, session, project) -> State | None:
        ok = self.allowed(session)
        p = int(project) if str(project or "").isdigit() else None
        return self.states[p] if p in ok else (self.states[ok[0]] if ok else None)

    def owner(self, session, sid: str) -> tuple[State, dict] | tuple[None, None]:
        for p in self.allowed(session):
            seg = self.states[p].segment(sid)
            if seg:
                return self.states[p], seg
        return None, None

    def file(self, path: Path, content_type: str):
        if not path.is_file():
            return self.json(404, {"error": "not found"})
        self.respond(200, path.read_bytes(), content_type)

    # ---------------------------------------------------------------- routes --
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/index.html": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/audio.css": ("audio.css", "text/css; charset=utf-8"),
                  "/hub.css": ("hub.css", "text/css; charset=utf-8")}
        if url.path in static:
            name, ct = static[url.path]
            # hub.css is the species search's stylesheet, mounted next to the app
            return self.file(HUB_CSS if name == "hub.css" else WEB / name, ct)
        if url.path == "/api/health":
            return self.json(200, {"ok": True, "segments": sum(len(s.rows) for s in self.states.values())})

        session = self.session(fresh=url.path == "/api/state")
        if not session:
            return self.json(401, {"error": "Sign in to Label Studio first."})

        if url.path.startswith(("/spec/", "/clip/", "/api/segment/")):
            sid = Path(url.path).name.rsplit(".", 1)[0] if not url.path.startswith("/api/") else Path(url.path).name
            s, seg = self.owner(session, sid)
            if s is None:
                return self.json(404, {"error": "no such segment in your space"})
            try:
                if url.path.startswith("/spec/"):
                    return self.respond(200, card_png(s, seg), "image/png", {"Cache-Control": "max-age=86400"})
                if url.path.startswith("/clip/"):
                    return self.respond(200, clip_wav(s, seg), "audio/wav", {"Cache-Control": "max-age=86400"})
            except OSError as e:
                return self.json(404, {"error": f"could not read the recording: {e}"})
            return self.json(200, s.detail(sid))

        s = self.pick(session, q.get("project"))
        if url.path == "/api/state":
            projects = [{"id": p, "title": self.projects[p]["title"]} for p in self.allowed(session)]
            if s is None:
                return self.json(200, {"user": session["user"], "project": None, "projects": projects})
            m = s.meta
            return self.json(200, {
                "user": session["user"], "project": s.project, "projects": projects,
                "index": {k: m.get(k) for k in ("model", "date", "files", "hours", "windows", "events",
                                                "event_hours", "event_fraction", "files_without_events")},
                "species": s.species_summary(), "sources": SOURCES,
                "effort": self.log.mine(session["user"], s.project),
            })
        if s is None:
            return self.json(404, {"error": "no audio project in this space"})
        if url.path.startswith("/view/"):
            task = int(Path(url.path).stem) if Path(url.path).stem.isdigit() else -1
            if task not in s.files:
                return self.json(404, {"error": "no such recording in your space"})
            a, b = float(q.get("start", 0)), float(q.get("end", 0))
            b = min(s.files[task]["duration"], b if b > a else a + VIEW_MAX)
            try:
                return self.respond(200, view_png(s, task, a, min(b, a + VIEW_MAX), int(q.get("w", 900))),
                                    "image/png", {"Cache-Control": "max-age=86400"})
            except OSError as e:
                return self.json(404, {"error": f"could not read the recording: {e}"})
        if url.path == "/api/search":
            if q.get("species") not in s.species_names:
                return self.json(400, {"error": "pick a species of the vocabulary"})
            source = q.get("source", "birdnet")
            if source not in SOURCES:
                return self.json(400, {"error": f"source must be one of {SOURCES}"})
            t0 = time.time()
            r = s.search(q["species"], source, identified=q.get("identified", "no"),
                         limit=int(q.get("n", 300)))
            r["ms"] = round((time.time() - t0) * 1000)
            return self.json(200, r)
        if url.path == "/api/effort":
            return self.json(200, self.log.mine(session["user"], s.project))
        return self.json(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        data = self.body()
        session = self.session()
        if not session:
            return self.json(401, {"error": "Sign in to Label Studio first."})
        s = self.pick(session, data.get("project"))
        if s is None:
            return self.json(404, {"error": "no audio project in this space"})
        who, sess_id = session["user"], str(data.get("session") or "")[:40]
        source = data.get("source") if data.get("source") in SOURCES else None

        if url.path == "/api/beat":
            # the page says the person was active in the last interval; that is the effort
            self.log.beat(who, s.project, sess_id, source, data.get("species"),
                          float(data.get("seconds") or 0))
            return self.json(200, {"ok": True})
        if url.path == "/api/played":
            seg = s.segment(str(data.get("segment")))
            if seg:
                self.log.action(who, s.project, sess_id, "play", seg, source, data.get("species"))
            return self.json(200, {"ok": True})

        if "X-CSRFToken" not in session["auth"]:
            return self.json(400, {"error": "Label Studio did not set its CSRF cookie: "
                                            "open Label Studio once and reload this page."})
        species = data.get("species") or ""
        if species not in s.species_names:
            return self.json(400, {"error": f"not a species of the vocabulary: {species!r}"})
        segs = []
        for sid in dict.fromkeys(str(x) for x in data.get("segments", [])):
            seg = s.segment(sid)
            if seg is None:
                return self.json(403, {"error": "some segments are not in this project of your space"})
            segs.append(seg)

        if url.path == "/api/accept":
            accepted, failures = [], []
            for seg in segs:           # one at a time: each one rewrites its clip's annotation
                try:
                    outcome, rid = write(s, session["auth"], seg, species)
                except Exception as e:                           # noqa: BLE001
                    failures.append({"segment": seg["id"], "error": str(e)})
                    continue
                accepted.append({"segment": seg["id"], "result": outcome, "region": rid})
                self.log.action(who, s.project, sess_id, "confirm", seg, source, species, outcome)
                if outcome != ALREADY_LABELED:
                    with s.lock:
                        s.regions.setdefault(seg["task"], []).append(
                            {"id": rid, "start": seg["start"], "end": seg["end"], "species": species,
                             "by": who, "at": now_iso()})
            return self.json(200, {"accepted": accepted, "failures": failures})

        if url.path == "/api/accept/undo":
            regions = data.get("regions") or {}
            undone, failures = [], []
            for seg in segs:
                rid = str(regions.get(seg["id"]) or "")
                try:
                    unwrite(s, session["auth"], seg, rid)
                except Exception as e:                           # noqa: BLE001
                    failures.append({"segment": seg["id"], "error": str(e)})
                    continue
                undone.append(seg["id"])
                self.log.action(who, s.project, sess_id, "undo_confirm", seg, source, species)
                with s.lock:
                    s.regions[seg["task"]] = [g for g in s.regions.get(seg["task"], []) if g["id"] != rid]
            return self.json(200, {"undone": undone, "failures": failures})

        if url.path == "/api/reject":
            new = s.rejections.add(s.project, [x["id"] for x in segs], species, who)
            for seg in segs:
                self.log.action(who, s.project, sess_id, "reject", seg, source, species,
                                "new" if seg["id"] in new else "again")
            return self.json(200, {"rejected": len(segs), "new": new})

        if url.path == "/api/reject/undo":
            s.rejections.remove(s.project, [x["id"] for x in segs], species, who)
            for seg in segs:
                self.log.action(who, s.project, sess_id, "undo_reject", seg, source, species)
            return self.json(200, {"undone": [x["id"] for x in segs]})

        if url.path == "/api/refresh":
            return self.json(200, {"labeled": s.refresh()})
        return self.json(404, {"error": "not found"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 4300)))
    ap.add_argument("--index", default="/results")
    ap.add_argument("--data", default="/search-data")
    ap.add_argument("--projects", type=lambda v: [int(x) for x in v.split(",") if x.strip()], default=[])
    a = ap.parse_args()
    Handler.projects = hubdata.projects()
    Handler.log = effort.Log(Path(a.data) / "audio-effort.db")
    for p in a.projects:
        if p not in Handler.projects:
            print(f"project {p}: not in Label Studio, skipped", file=sys.stderr)
            continue
        if not (Path(a.index) / f"audio-p{p}" / "segments.csv").exists():
            print(f"project {p}: no index (docker compose --profile audio run --rm audio-index "
                  f"--project {p}), skipped", file=sys.stderr)
            continue
        st = Handler.states[p] = State(a, p, Handler.projects[p])
        print(f"project {p}: {len(st.rows):,} segments, {sum(len(v) for v in st.regions.values()):,} "
              f"labeled regions, {len(st.predicted):,} predictions", flush=True)
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"audio labeler at http://{a.host}:{a.port} (public: /hub/audio/ on Label Studio)", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
