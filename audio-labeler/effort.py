#!/usr/bin/env python3
"""Rejections and the labeling effort log of the audio labeler (SQLite in search-data/).

Effort is measured from the page, not guessed from timestamps: while a person is
active (a key, a click or audio playing in the last ACTIVE seconds, with the tab
visible), the page sends a beat every BEAT seconds with the source and species on
screen. Active time = the seconds those beats cover. Every confirm, reject, undo
and play is logged with its segment, source and species.

That answers "one person labeled 20 minutes of audio" (active time, and the seconds
of recording reviewed) and which candidate source gives more confirmations per
minute of work.

    docker compose exec audio python /app/audio/effort.py report --project 14
    … report --project 14 --csv /search-data/effort-p14.csv    # per person, session, source
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

BEAT = 15          # s between beats (the page sends them)
SOURCES = ("birdnet", "similar", "predictions", "events")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Rejections:
    """Which segments were rejected for which species: Label Studio has no place for it."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS rejection (
                project INTEGER NOT NULL, segment TEXT NOT NULL, scientific_name TEXT NOT NULL,
                who TEXT, at TEXT NOT NULL, PRIMARY KEY (project, segment, scientific_name))""")

    def _con(self):
        return sqlite3.connect(self.path, timeout=30)

    def for_species(self, project: int, species: str) -> set[str]:
        with self._con() as con:
            return {r[0] for r in con.execute(
                "SELECT segment FROM rejection WHERE project = ? AND scientific_name = ?",
                (project, species))}

    def add(self, project: int, segments: list[str], species: str, who: str) -> list[str]:
        """Returns the ones that were not rejected before: only those may be undone."""
        before = self.for_species(project, species)
        new = [s for s in segments if s not in before]
        with self._con() as con:
            con.executemany("INSERT OR IGNORE INTO rejection VALUES (?,?,?,?,?)",
                            [(project, s, species, who, now()) for s in new])
        return new

    def remove(self, project: int, segments: list[str], species: str, who: str):
        with self._con() as con:
            con.executemany("DELETE FROM rejection WHERE project = ? AND segment = ? "
                            "AND scientific_name = ? AND who = ?",
                            [(project, s, species, who) for s in segments])


class Log:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._con() as con:
            con.executescript("""
            CREATE TABLE IF NOT EXISTS beat (
                at TEXT NOT NULL, who TEXT NOT NULL, project INTEGER NOT NULL,
                session TEXT NOT NULL, source TEXT, species TEXT, seconds REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS action (
                at TEXT NOT NULL, who TEXT NOT NULL, project INTEGER NOT NULL,
                session TEXT NOT NULL, action TEXT NOT NULL, segment TEXT NOT NULL,
                kind TEXT, task INTEGER, start REAL, end REAL, source TEXT, species TEXT,
                outcome TEXT);
            CREATE INDEX IF NOT EXISTS beat_who ON beat (project, who, session);
            CREATE INDEX IF NOT EXISTS action_who ON action (project, who, session);""")

    def _con(self):
        return sqlite3.connect(self.path, timeout=30)

    def beat(self, who, project, session, source, species, seconds: float):
        seconds = max(0.0, min(float(seconds), 2 * BEAT))    # a sleeping laptop is not work
        with self._con() as con:
            con.execute("INSERT INTO beat VALUES (?,?,?,?,?,?,?)",
                        (now(), who, project, session, source, species, seconds))

    def action(self, who, project, session, action, seg, source, species, outcome=None):
        with self._con() as con:
            con.execute("INSERT INTO action VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (now(), who, project, session, action, seg["id"], seg["kind"], seg["task"],
                         seg["start"], seg["end"], source, species, outcome))

    def mine(self, who: str, project: int) -> dict:
        """The person's own totals in this project, for the tally in the page."""
        rows = summarize(self.path, project, who=who)
        total = {"minutes": 0.0, "reviewed": 0, "confirmed": 0, "rejected": 0, "audio_s": 0.0}
        for r in rows:
            for k in total:
                total[k] += r[k]
        total["minutes"] = round(total["minutes"], 1)
        total["audio_s"] = round(total["audio_s"], 1)
        return total


def summarize(path: Path, project: int, who: str | None = None, by_source=False) -> list[dict]:
    """One row per person and session (or per person, session and source).

    reviewed   segments decided (confirmed or rejected), after undos
    audio_s    seconds of recording in those segments
    played     plays, and seconds of audio played (segment + context)
    """
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    key = "who, session" + (", coalesce(source, '?')" if by_source else "")
    where, args = "project = ?", [project]
    if who:
        where += " AND who = ?"
        args.append(who)
    out: dict[tuple, dict] = {}

    def row(k):
        return out.setdefault(k, {"who": k[0], "session": k[1],
                                  "source": k[2] if by_source else None,
                                  "first": None, "last": None, "minutes": 0.0, "reviewed": 0,
                                  "confirmed": 0, "rejected": 0, "already": 0, "audio_s": 0.0,
                                  "plays": 0})

    for *k, first, last, secs in con.execute(
            f"SELECT {key}, min(at), max(at), sum(seconds) FROM beat WHERE {where} GROUP BY {key}", args):
        r = row(tuple(k))
        r["first"], r["last"], r["minutes"] = first, last, (secs or 0) / 60

    # the final state of each (session, segment, species): an undo cancels its action
    final: dict[tuple, tuple] = {}
    for at, w, sess, action, seg, start, end, source, species, outcome in con.execute(
            f"SELECT at, who, session, action, segment, start, end, coalesce(source, '?'), species, "
            f"outcome FROM action WHERE {where} ORDER BY rowid", args):
        k = (w, sess, source) if by_source else (w, sess)
        r = row(k)
        r["first"] = min(filter(None, [r["first"], at]))
        r["last"] = max(filter(None, [r["last"], at]))
        if action == "play":
            r["plays"] += 1
            continue
        state = {"confirm": "confirmed", "reject": "rejected"}.get(action)
        if outcome == "already_labeled":
            state = "already"
        final[(k, seg, species)] = (state, (end or 0) - (start or 0))
    for (k, _, _), (state, secs) in final.items():
        if not state:
            continue                                         # undone
        r = row(k)
        r[state] += 1
        if state in ("confirmed", "rejected"):
            r["reviewed"] += 1
            r["audio_s"] += secs
    con.close()
    rows = sorted(out.values(), key=lambda r: (r["first"] or "", r["who"]))
    for r in rows:
        r["minutes"] = round(r["minutes"], 2)
        r["audio_s"] = round(r["audio_s"], 1)
        r["confirmed_per_min"] = round(r["confirmed"] / r["minutes"], 2) if r["minutes"] else None
    return rows


def report(a):
    path = Path(a.data) / "audio-effort.db"
    if not path.exists():
        sys.exit(f"no effort log yet ({path})")
    sessions = summarize(path, a.project)
    sources = summarize(path, a.project, by_source=True)
    cols = ["who", "session", "first", "last", "minutes", "reviewed", "confirmed", "rejected",
            "already", "audio_s", "plays", "confirmed_per_min"]
    print(f"Project {a.project}: labeling effort per person and session\n")
    print("  ".join(f"{c:>17}" if c not in ("who",) else f"{c:<28}" for c in cols))
    for r in sessions:
        print("  ".join(f"{str(r[c] if r[c] is not None else '—'):>17}" if c != "who"
                        else f"{r[c]:<28}" for c in cols))
    print("\nBy candidate source (all sessions):")
    agg: dict[str, dict] = {}
    for r in sources:
        g = agg.setdefault(r["source"], {"minutes": 0.0, "reviewed": 0, "confirmed": 0, "rejected": 0,
                                         "audio_s": 0.0})
        for k in g:
            g[k] += r[k]
    print(f"{'source':<12} {'minutes':>8} {'reviewed':>9} {'confirmed':>10} {'rejected':>9} "
          f"{'audio s':>8} {'conf/min':>9} {'precision':>10}")
    for src, g in sorted(agg.items()):
        rate = g["confirmed"] / g["minutes"] if g["minutes"] else float("nan")
        prec = g["confirmed"] / g["reviewed"] if g["reviewed"] else float("nan")
        print(f"{src:<12} {g['minutes']:>8.1f} {g['reviewed']:>9} {g['confirmed']:>10} "
              f"{g['rejected']:>9} {g['audio_s']:>8.0f} {rate:>9.2f} {prec:>10.2f}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sources[0]) if sources else cols)
            w.writeheader()
            w.writerows(sources)
        print(f"\n-> {a.csv} (one row per person, session and source)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="effort per person, session and source")
    r.add_argument("--project", type=int, required=True)
    r.add_argument("--data", default="/search-data")
    r.add_argument("--csv", default=None)
    a = ap.parse_args()
    report(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
