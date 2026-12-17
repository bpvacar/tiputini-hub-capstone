"""Invariants of the capstone's code and versioned outputs. Run with `make test` at the root.

1. The indicator identity: estimated / true vocal activity = recall / precision
   (synthetic-soundscapes/results/eval/indicator_raw.csv).
2. LIFEPLAN decoding: XOR 0x55 behind a 432 B header, on synthetic bytes
   (tiputini-hub/src/lifeplan_dat.py).
3. Splits: no recording falls on both sides of any fold, by recorder or by date
   (naturecube-benchmark/src/data.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tiputini-hub" / "src"))
sys.path.insert(0, str(ROOT / "naturecube-benchmark" / "src"))

import lifeplan_dat  # noqa: E402
from data import add_split  # noqa: E402


# 1. indicator identity -------------------------------------------------------------

@pytest.fixture(scope="module")
def indicator():
    return pd.read_csv(ROOT / "synthetic-soundscapes/results/eval/indicator_raw.csv")


def test_activity_is_counts_over_clips(indicator):
    # a_hat = predicted clips / clips; a_true = true clips / clips, an integer count
    assert np.allclose(indicator.a_hat * indicator.n_clips, indicator.n_pred)
    n_true = indicator.a_true * indicator.n_clips
    assert np.allclose(n_true, n_true.round())


def test_estimated_over_true_equals_recall_over_precision(indicator):
    d = indicator[indicator.a_true > 0].copy()
    n_true = (d.a_true * d.n_clips).round()
    tp = d.n_pred - d.false_pos
    d = d[tp > 0]
    n_true, tp = n_true[d.index], tp[d.index]
    recall = tp / n_true
    precision = tp / d.n_pred
    assert len(d) > 1000
    assert np.allclose(d.a_hat / d.a_true, recall / precision)


# 2. LIFEPLAN decoding --------------------------------------------------------------

def _fake_lifeplan(path: Path, samples: np.ndarray, key: int) -> None:
    header = bytes(range(256)) + bytes(lifeplan_dat.HEADER_LEN - 256)
    payload = np.frombuffer(samples.astype("<i2").tobytes(), dtype=np.uint8) ^ np.uint8(key)
    path.write_bytes(header + payload.tobytes())


def test_header_length_and_key():
    assert lifeplan_dat.HEADER_LEN == 432
    assert lifeplan_dat.XOR_KEY == 0x55


@pytest.mark.parametrize("key", [0x55, 0x54])
def test_xor_roundtrip_and_key_detection(tmp_path, key):
    rng = np.random.default_rng(0)
    # quiet audio around zero: the high byte concentrates on 0x00 and 0xFF
    samples = (rng.normal(0, 300, 48_000 * 2)).astype(np.int16)
    f = tmp_path / "rec.dat"
    _fake_lifeplan(f, samples, key)
    assert lifeplan_dat.check_key(f) == key
    decoded = (np.asarray(lifeplan_dat._payload(f)) ^ np.uint8(key)).view("<i2")
    assert np.array_equal(decoded, samples)


# 3. splits -------------------------------------------------------------------------

@pytest.fixture
def clips():
    """Several 3-s clips per recording, as in NatureCube: six recorders, 60 days."""
    rng = np.random.default_rng(1)
    rows = []
    for r in range(120):
        recorder = f"E{rng.integers(1, 7)}"
        date = pd.Timestamp("2023-10-31") + pd.Timedelta(days=int(rng.integers(0, 60)))
        for c in range(int(rng.integers(1, 6))):
            rows.append({"wav_name": f"rec{r}.wav", "recorder": recorder,
                         "date": date.date().isoformat(), "clip": c})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("split", ["recorder", "date"])
def test_no_recording_on_both_sides(clips, split):
    out, folds = add_split(clips, split)
    assert len(folds) > 1
    assert out.groupby("wav_name")["fold"].nunique().max() == 1
    for f in folds:
        test = set(out.loc[out.fold == f, "wav_name"])
        train = set(out.loc[out.fold != f, "wav_name"])
        assert test and train and not (test & train)
