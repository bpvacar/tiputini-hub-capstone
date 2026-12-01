#!/usr/bin/env python3
"""Blind curation of the guide: which files to keep as training data.

The rules were fixed after three species (Platyrinchus, Willisornis, Cyanoloxia)
showed what goes wrong, and before any curve was run with them. None of them looks
at NatureCube.

    name       the species named in the file name is not the species of its number
               (e.g. "464-5 Blue-naped Chlorophonia.mp3" under Blue-black Grosbeak)
    calls      the file is marked call/alarm while the same species has files marked
               song or duet. The song is what an ARU mostly records, and the guide
               only separates the two when the species has both. Species without a
               song file (parrots, hummingbirds) keep their calls. "pb" (playback)
               marks how the recording was made, not what was sung, so a "song pb"
               stays.
    birdnet    BirdNET's majority top-1 label over the file's confident windows
               (score > 0.3, non-bird classes ignored) is another species. This
               catches pre-split taxa and misidentified files, but it uses BirdNET
               to judge the guide, so it favours BirdNET's view of the species.

Files listed in relabel.csv (filed under the wrong number) were reassigned by hand,
so the name rule skips them; the other rules still apply.

Writes curation.csv: file, number, label, keep, reason.

Usage: python src/curate_guide.py <inventory.csv> curation.csv
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALL = re.compile(r"\b(calls?|alarm)\b", re.I)
SONG = re.compile(r"\b(song|duet)\b", re.I)


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def named_species(file_name: str) -> str:
    """'416-2 Hylophylax poecilinotus, song.mp3' -> 'Hylophylax poecilinotus'."""
    stem = re.sub(r"\.(mp3|m4a)$", "", file_name, flags=re.I)
    stem = re.sub(r"^\d+(-\d+)?\s*", "", stem)
    stem = re.sub(r"\d.*$", "", stem)  # "Picumnus castelnau130731_T409"
    return stem.split(",")[0].strip()


def main() -> None:
    inv_path, out = sys.argv[1], sys.argv[2]
    inv = {int(r["number"]): r for r in csv.DictReader(open(inv_path))}
    mapping = {int(r["number"]): r["birdnet_label"] for r in csv.DictReader(open(ROOT / "mapping.csv"))}
    relabel_csv = ROOT / "relabel.csv"
    relabel = ({r["file"]: r["birdnet_label"] for r in csv.DictReader(open(relabel_csv))}
               if relabel_csv.exists() else {})
    with np.load(ROOT / "results" / "embeddings.npz") as z:
        g = {k: z[k] for k in z.files if k != "X"}
    labels = g["labels"]
    # non-bird classes have the same text on both sides ("Engine_Engine") or are human
    nonbird = {i for i, l in enumerate(labels)
               if l.split("_", 1)[0] == l.split("_", 1)[-1] or l.startswith("Human")}

    files = [str(f) for f in g["file_name"]]
    numbers = [int(n) for n in g["file_number"]]
    has_song = {n for f, n in zip(files, numbers) if SONG.search(f)}

    rows = []
    for i, (f, n) in enumerate(zip(files, numbers)):
        label = str(g["file_label"][i])
        reasons = []
        name = norm(named_species(f))
        r = inv.get(n, {})
        ok_names = {norm(r.get("common_name", "")), norm(r.get("scientific_name_in_filenames", ""))}
        if mapping.get(n):
            ok_names |= {norm(x) for x in mapping[n].split("_", 1)}
        ok_names.discard("")
        # typos in the guide ("Woopecker", "Chestnute-headed") are not another species
        if name and f not in relabel and not any(name in o or o in name or SequenceMatcher(None, name, o).ratio() >= 0.8
                            for o in ok_names):
            reasons.append("name")
        if CALL.search(f) and not SONG.search(f) and n in has_song:
            reasons.append("calls")
        s, m = int(g["file_start"][i]), int(g["file_n"][i])
        if label and m:
            conf = [int(t) for t, sc in zip(g["top_label"][s:s + m], g["top_score"][s:s + m])
                    if sc > 0.3 and int(t) not in nonbird]
            if conf:
                top, _ = Counter(conf).most_common(1)[0]
                if labels[top] != label:
                    reasons.append("birdnet")
        rows.append({"file": f, "number": n, "label": label,
                     "keep": int(not reasons), "reason": "+".join(reasons)})

    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    in_bn = [r for r in rows if r["label"]]
    print(f"{len(rows)} files, {len(in_bn)} with a BirdNET label; "
          f"dropped {sum(not r['keep'] for r in in_bn)} of those")
    print(Counter(r["reason"] for r in in_bn if not r["keep"]))


if __name__ == "__main__":
    main()
