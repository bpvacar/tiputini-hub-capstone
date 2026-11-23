"""Shared paths, data loading and audio helpers for the synthetic soundscapes.

Signals are the human-reviewed NatureCube clips (verified + rejected), read with
the loader of ../naturecube-benchmark. Background noise is the LIFEPLAN sample of
the E1 (576 one-minute clips from four AudioMoths, 5 Oct 2022) in ~/tbs-muestra,
decoded with ../tiputini-hub/src/lifeplan_dat.py.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TESIS = ROOT.parent
BENCH = TESIS / "naturecube-benchmark"
HUB = TESIS / "tiputini-hub"
PILOT_SRC = TESIS / "birdnet-amazon-pilot" / "src"
RESULTS = ROOT / "results"

sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(HUB / "src"))
from data import add_split, load_clips  # noqa: E402
from lifeplan_dat import read_audio  # noqa: E402

SR = 48000
CLIP_S = 5.0
N = int(SR * CLIP_S)

# Noise recorders are split like the signal: noise from TEST_NOISE never enters
# training or validation, so the model cannot learn the test background.
TEST_NOISE = ("LIFEPLAN-PU9JWW", "LIFEPLAN-PWGL5W")
TRAIN_NOISE = ("LIFEPLAN-PBSOW6", "LIFEPLAN-PGZHGN")


def annotated_clips() -> pd.DataFrame:
    """Verified + rejected NatureCube clips, ARU recorders only, with fold = recorder."""
    clips = load_clips()
    clips = clips[clips["status"].isin(["verified", "rejected"])].reset_index(drop=True)
    clips, _ = add_split(clips, "recorder")
    return clips


def focal_table() -> pd.DataFrame:
    tab = pd.read_csv(BENCH / "results" / "focal_species.csv")
    return tab[tab["focal"]].reset_index(drop=True)


@lru_cache(maxsize=4096)
def load_signal(path: str) -> np.ndarray:
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True, res_type="kaiser_fast")
    out = np.zeros(N, dtype=np.float32)
    out[:min(N, len(y))] = y[:N]
    return out


@lru_cache(maxsize=256)
def _lifeplan(path: str) -> np.ndarray:
    pcm, sr = read_audio(path)
    assert sr == SR, (path, sr)
    return pcm.astype(np.float32) / 32768.0


def load_noise(path: str, seg: int) -> np.ndarray:
    y = _lifeplan(path)[seg * N:(seg + 1) * N]
    assert len(y) == N, (path, seg, len(y))
    return y


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so that 20 log10(rms(signal) / rms(noise)) = snr_db."""
    return noise * (rms(signal) / rms(noise) / (10 ** (snr_db / 20)))


def unclip(x: np.ndarray) -> np.ndarray:
    """Avoid clipping by scaling down only when the mix exceeds full scale."""
    peak = float(np.max(np.abs(x)))
    return (x / peak * 0.99).astype(np.float32) if peak > 0.99 else x.astype(np.float32)


def lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, cutoff_hz, btype="low", fs=SR, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def loudest_segment(x: np.ndarray, seconds: float) -> np.ndarray:
    """The `seconds`-long stretch with most 1-8 kHz energy (the call, not BirdNET's pick)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [1000, 8000], btype="band", fs=SR, output="sos")
    e = np.square(sosfiltfilt(sos, x))
    n = int(seconds * SR)
    c = np.concatenate([[0.0], np.cumsum(e)])
    s = int(np.argmax(c[n:] - c[:-n]))
    return x[s:s + n]


def make_birdnet():
    """BirdNET V2.4 interpreter returning (scores for all labels, embedding) per clip.

    Same windowing as the benchmark: three full 3 s windows at 0, 1 and 2 s;
    clip score = max over windows of the sigmoid, embedding = mean over windows.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import importlib.util
    sys.path.append(str(PILOT_SRC))           # after BENCH/src: both have a run_birdnet.py
    from birdnet_backend import EmbeddingAnalyzer
    spec = importlib.util.spec_from_file_location("bench_run_birdnet",
                                                  BENCH / "src" / "run_birdnet.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    sigmoid, windows = rb.sigmoid, rb.windows

    an = EmbeddingAnalyzer(num_threads=8)
    interp, out_idx = an.interpreter, an.output_layer_index
    shape = [None]

    def infer(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, _ = windows(y)
        if shape[0] != w.shape:
            interp.resize_tensor_input(an.input_layer_index, list(w.shape))
            interp.allocate_tensors()
            shape[0] = w.shape
        interp.set_tensor(an.input_layer_index, w)
        interp.invoke()
        s = sigmoid(interp.get_tensor(out_idx)).max(axis=0)
        e = interp.get_tensor(out_idx - 1).mean(axis=0)
        return s, e

    return infer, list(an.labels)
