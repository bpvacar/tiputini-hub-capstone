#!/usr/bin/env python3
"""Builds the audio labeler's index for one audio project: candidate segments,
their BirdNET embeddings and scores. CPU only.

Two kinds of segment, both from every file of the project's tasks:

  window   BirdNET's own 3 s windows, every --hop s (the thesis' windowing)
  event    what the model-free detector (events.py) finds; its embedding and scores
           are those of the 3 s window centered on it

    docker compose --profile audio run --rm audio-index --project 14

Writes to /results/audio-p<N>/ (replaced atomically when done):

  segments.csv     id, task, kind, start, end, fmin, fmax, strength, window
  embeddings.npy   float16, L2-normalized, one row per segment (1024-d)
  scores.npy       float16 BirdNET scores for the vocabulary species found in BirdNET
  species.json     the columns of scores.npy, and the vocabulary species BirdNET lacks
  top.npz          the 5 best BirdNET classes of each segment (rows of labels.txt)
  files.csv        task, file, duration, sample rate, events
  meta.json        model, detector parameters, totals (hours screened, event coverage)

Re-run it when files are added to the project or its vocabulary changes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import birdnet  # noqa: E402
import events  # noqa: E402
import hubdata  # noqa: E402
import sound  # noqa: E402

BLOCK = 60.0          # s of audio decoded at once for BirdNET
BATCH = 8             # windows per interpreter call

_model: birdnet.BirdNET | None = None


def _init(threads: int):
    global _model
    _model = birdnet.BirdNET(threads=threads)


def process(job: tuple[int, str, float]) -> dict:
    """One file: its events, and BirdNET on its windows and on each event's window."""
    task, rel, hop = job
    path = str(hubdata.FILES / rel)
    try:
        duration, sr = sound.info(path)
        found, _ = events.detect(path, duration)
    except Exception as e:                                       # noqa: BLE001
        return {"task": task, "file": rel, "error": str(e)}
    segs = [dict(kind="window", start=s, end=round(min(duration, s + birdnet.WIN), 3),
                 fmin=None, fmax=None, strength=None, window=s)
            for s in birdnet.window_starts(duration, hop)]
    segs += [dict(kind="event", start=e.start, end=min(e.end, round(duration, 3)), fmin=e.fmin,
                  fmax=e.fmax, strength=e.strength,
                  window=birdnet.centered(e.start, e.end, duration)) for e in found]
    starts = sorted({s["window"] for s in segs})
    vec: dict[float, tuple] = {}
    for b in np.arange(0, max(duration, 1e-3), BLOCK):
        mine = [s for s in starts if b <= s < b + BLOCK]
        if not mine:
            continue
        y, _ = sound.read(path, b, min(duration, b + BLOCK + birdnet.WIN), sr=birdnet.SR)
        for i in range(0, len(mine), BATCH):
            chunk = mine[i:i + BATCH]
            S, E = _model.run(np.stack([birdnet.window(y, s - b) for s in chunk]))
            for s, sc, em in zip(chunk, S, E):
                vec[s] = (sc, em)
    for s in segs:
        s["scores"], s["embedding"] = vec[s["window"]]
    return {"task": task, "file": rel, "duration": duration, "sr": sr,
            "events": len(found), "segments": segs}


def segment_id(task: int, s: dict) -> str:
    if s["kind"] == "window":
        return f"t{task}-w{round(s['start'] * 1000)}"
    return f"t{task}-e{round(s['start'] * 1000)}-{round(s['end'] * 1000)}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", type=int, required=True)
    ap.add_argument("--output", default=None, help="default /results/audio-p<project>")
    ap.add_argument("--hop", type=float, default=1.0, help="s between BirdNET windows")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1, help="interpreter threads per worker")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files (a test)")
    a = ap.parse_args()

    out = Path(a.output or f"/results/audio-p{a.project}")
    project = hubdata.projects().get(a.project)
    if not project:
        sys.exit(f"no project {a.project}")
    vocab = hubdata.vocabulary(project["config"])
    jobs = [(t, f, a.hop) for t, f in hubdata.tasks(a.project)][:a.limit]
    print(f"project {a.project} ({project['title']}): {len(jobs):,} files, "
          f"{len(vocab)} species in the vocabulary", flush=True)

    model = birdnet.BirdNET(threads=1)
    by_name = {}
    for i, s in enumerate(model.scientific):
        by_name.setdefault(s, i)
    columns = [v["scientific_name"] for v in vocab if v["scientific_name"] in by_name]
    missing = [v["scientific_name"] for v in vocab if v["scientific_name"] not in by_name]
    col_idx = np.array([by_name[c] for c in columns], dtype=np.int64)
    del model

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    rows, emb, sco, top_i, top_s, files, errors = [], [], [], [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.threads,)) as pool:
        for n, r in enumerate(pool.map(process, jobs, chunksize=4), 1):
            if "error" in r:
                errors.append(r)
                continue
            files.append({k: r[k] for k in ("task", "file", "duration", "sr", "events")})
            for s in r["segments"]:
                rows.append({"id": segment_id(r["task"], s), "task": r["task"], "kind": s["kind"],
                             "start": s["start"], "end": s["end"], "fmin": s["fmin"],
                             "fmax": s["fmax"], "strength": s["strength"], "window": s["window"]})
                e = s["embedding"]
                emb.append((e / (np.linalg.norm(e) or 1)).astype(np.float16))
                sco.append(s["scores"][col_idx].astype(np.float16))
                best = np.argsort(-s["scores"])[:5]
                top_i.append(best.astype(np.int16))
                top_s.append(s["scores"][best].astype(np.float16))
            if n % 200 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n:,}/{len(jobs):,} files · {len(rows):,} segments · "
                      f"{el / n * 1000:.0f} ms/file", flush=True)

    with open(tmp / "segments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(tmp / "files.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(files[0]))
        w.writeheader()
        w.writerows(files)
    np.save(tmp / "embeddings.npy", np.stack(emb))
    np.save(tmp / "scores.npy", np.stack(sco) if columns else np.zeros((len(rows), 0), np.float16))
    np.savez(tmp / "top.npz", index=np.stack(top_i), score=np.stack(top_s))
    (tmp / "species.json").write_text(json.dumps({"columns": columns, "not_in_birdnet": missing},
                                                 indent=1, ensure_ascii=False))
    shutil.copy(birdnet.MODEL_DIR / birdnet.LABELS, tmp / "labels.txt")   # for top.npz
    hours = sum(f["duration"] for f in files) / 3600
    evs = [r for r in rows if r["kind"] == "event"]
    covered = sum(r["end"] - r["start"] for r in evs) / 3600
    meta = {
        "project": a.project, "title": project["title"],
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": birdnet.VERSION, "window_s": birdnet.WIN, "hop_s": a.hop,
        "detector": events.params(),
        "files": len(files), "hours": round(hours, 3), "errors": errors[:20],
        "n_errors": len(errors), "windows": len(rows) - len(evs), "events": len(evs),
        "event_hours": round(covered, 3),
        "event_fraction": round(covered / hours, 4) if hours else None,
        "files_without_events": sum(1 for f in files if not f["events"]),
        "species_in_birdnet": len(columns), "species_not_in_birdnet": len(missing),
        "seconds": round(time.time() - t0, 1),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    old = out.with_name(out.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    print(json.dumps({k: meta[k] for k in ("files", "hours", "windows", "events", "event_hours",
                                           "event_fraction", "files_without_events",
                                           "species_in_birdnet", "n_errors", "seconds")}))
    print(f"-> {out}")
    return 1 if errors and not files else 0


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.exit(main())
