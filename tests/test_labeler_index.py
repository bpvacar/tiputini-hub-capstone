"""The audio labeler's figures (Section IV-C) follow from its versioned index of project 14
(audio-labeler/index-p14): 4.1 h of NatureCube audio, 6,059 events covering 44% of it,
and 247 of the 251 vocabulary species in BirdNET."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

IDX = Path(__file__).resolve().parents[1] / "audio-labeler" / "index-p14"


@pytest.fixture(scope="module")
def index():
    return (json.loads((IDX / "meta.json").read_text()), pd.read_csv(IDX / "files.csv"),
            pd.read_csv(IDX / "segments.csv"), json.loads((IDX / "species.json").read_text()))


def _union_seconds(events: pd.DataFrame) -> float:
    total = 0.0
    for _, g in events.sort_values(["task", "start"]).groupby("task"):
        start = end = None
        for a, b in zip(g.start, g.end):
            if start is None:
                start, end = a, b
            elif a <= end:
                end = max(end, b)
            else:
                total += end - start
                start, end = a, b
        total += end - start
    return total


def test_hours_and_events(index):
    meta, files, segments, _ = index
    events = segments[segments.kind == "event"]
    assert len(files) == meta["files"]
    assert files.duration.sum() / 3600 == pytest.approx(meta["hours"], abs=1e-3)
    assert len(events) == files.events.sum() == meta["events"] == 6059
    assert round(meta["hours"], 1) == 4.1


def test_event_coverage(index):
    meta, files, segments, _ = index
    covered = _union_seconds(segments[segments.kind == "event"])
    assert covered / 3600 == pytest.approx(meta["event_hours"], abs=1e-3)
    assert round(covered / files.duration.sum(), 2) == 0.44


def test_vocabulary_in_birdnet(index):
    meta, _, _, species = index
    assert len(species["columns"]) == meta["species_in_birdnet"] == 247
    assert len(species["columns"]) + len(species["not_in_birdnet"]) == 251
