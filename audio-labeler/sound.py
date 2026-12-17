"""Reading audio and drawing spectrograms, shared by the indexer and the server.

Everything is numpy/scipy/soundfile: no model, no GPU. soundfile (libsndfile 1.2)
reads wav, flac, ogg and mp3 and can seek, so a few seconds of a 30-minute recording
are read without decoding the whole file.
"""
from __future__ import annotations

import io
import struct
from functools import lru_cache
from math import gcd

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly

# Spectrogram used everywhere in the labeler (cards, panel, detector): the same
# picture the labeler sees is the one the detector works on.
N_FFT = 1024
HOP = 256
F_MAX = 12000        # Hz shown; the bird band of Amazonian soundscapes sits well below
DB_RANGE = 70        # dB of dynamic range drawn under each image's own peak


def info(path: str) -> tuple[float, int]:
    """(duration in seconds, sample rate) without decoding."""
    i = sf.info(path)
    return i.frames / i.samplerate, i.samplerate


def read(path: str, start: float = 0.0, end: float | None = None,
         sr: int | None = None) -> tuple[np.ndarray, int]:
    """Mono float32 samples of [start, end) s, optionally resampled to `sr`."""
    with sf.SoundFile(path) as f:
        native = f.samplerate
        first = max(0, int(round(start * native)))
        last = f.frames if end is None else min(f.frames, int(round(end * native)))
        f.seek(first)
        y = f.read(max(0, last - first), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr and sr != native:
        g = gcd(sr, native)
        y = resample_poly(y, sr // g, native // g).astype(np.float32)
        native = sr
    return y, native


def spectrogram(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Power spectrogram in dB (freq × frames) up to F_MAX, the bin frequencies and
    the seconds per frame. Hann window, no padding at the edges."""
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    frames = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(frames)[:, None]
    X = np.fft.rfft(y[idx] * np.hanning(N_FFT).astype(np.float32), axis=1)
    freqs = np.fft.rfftfreq(N_FFT, 1 / sr)
    keep = freqs <= min(F_MAX, sr / 2)
    P = (np.abs(X[:, keep]) ** 2).T
    return 10 * np.log10(P + 1e-12), freqs[keep], HOP / sr


# A perceptual dark-to-light ramp (close to matplotlib's "magma"), as anchors that are
# interpolated into a 256-entry lookup table: no plotting library in the image.
_ANCHORS = np.array([
    [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
    [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]], dtype=np.float32)


@lru_cache(maxsize=1)
def _lut() -> np.ndarray:
    x = np.linspace(0, 1, len(_ANCHORS))
    t = np.linspace(0, 1, 256)
    return np.stack([np.interp(t, x, _ANCHORS[:, c]) for c in range(3)], axis=1).astype(np.uint8)


def image(S_db: np.ndarray, width: int, height: int, floor: float | None = None) -> Image.Image:
    """The spectrogram as an RGB image, low frequencies at the bottom."""
    top = float(S_db.max())
    low = top - DB_RANGE if floor is None else floor
    v = np.clip((S_db - low) / max(top - low, 1e-6), 0, 1)
    rgb = _lut()[(v[::-1] * 255).astype(np.uint8)]
    return Image.fromarray(rgb, "RGB").resize((width, height), Image.BILINEAR)


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def wav(y: np.ndarray, sr: int, fade: float = 0.01) -> bytes:
    """16-bit PCM WAV, with a short fade so a cut in the middle of a call does not click."""
    y = np.asarray(y, dtype=np.float32).copy()
    n = min(len(y) // 2, int(fade * sr))
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    peak = float(np.abs(y).max()) or 1.0
    pcm = (np.clip(y / max(peak, 0.05) * 0.9, -1, 1) * 32767).astype("<i2").tobytes()
    head = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    return head + pcm
