"""A model-free event detector: where in a recording is there something to listen to.

No classifier and no training: it looks for energy that stands out from the
recording's own background, frequency by frequency.

1. Spectrogram (sound.spectrogram) restricted to a band, 1–12 kHz by default:
   most Amazonian bird song, and above the wind and rain rumble.
2. Background per frequency bin: a low percentile of that bin over time, computed
   per block of BLOCK seconds so a long recording follows the dawn chorus and the
   insects of the night. Subtracting it whitens the spectrogram: a cicada that
   sings all minute long becomes background; a call that starts and stops does not.
   It is the idea behind *median clipping* (Lasseck 2013, BirdCLEF).
3. Frame score = mean excess (dB over background) of the loudest few bins of the
   frame: a tonal whistle occupies a handful of bins, so averaging the whole band
   would bury it. The power is first averaged over a few bins and frames (single
   pixels of a spectrogram are noisy), and the score is measured from the block's
   quiet frames (a low percentile of the score, capped).
4. Hysteresis: an event is a stretch above LOW dB that reaches HIGH dB somewhere.
   Gaps shorter than MERGE are bridged (the notes of one song), events shorter than
   MIN_LEN are dropped (clicks).
5. Lossy files (mp3) carry codec artefacts that look like events: the band above the
   encoder's cut flickers, and so do bands it switches on and off. The empty top of
   the band is dropped, bins around a cliff in the background are ignored, and thin
   strips pressed against the top of the band are discarded.
6. Each event gets its time span, its frequency span (the contiguous bins around its
   loudest bin, averaged over the event, within PEAK_DROP dB of it) and its strength
   (peak frame score, dB).

The labeler then listens to events, not to hours of recording; how much of the
recording the events cover is in the index's meta.json.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import uniform_filter

import sound

BLOCK = 60.0        # s per background estimate
BG_PERCENTILE = 30  # percentile of each bin over time taken as its background
F_LO, F_HI = 1000.0, 12000.0
TOP_BINS = 0.05     # fraction of the band's bins averaged for the frame score
SMOOTH = 0.03       # s, moving average of the frame score
SMOOTH_HZ = 3       # bins × frames of power averaged before whitening: single noisy
SMOOTH_FRAMES = 5   # pixels of a spectrogram are exponentially distributed
QUIET = 10          # percentile of the frame score taken as "nothing happening" …
QUIET_MAX = 6.0     # … but never above this (dB): a block full of song has no quiet frames
HIGH, LOW = 8.0, 4.0  # dB of frame score over that quiet level
MERGE = 0.25        # s
MIN_LEN = 0.10      # s
MAX_LEN = 8.0       # s; longer stretches are cut into pieces of this length
DEAD_DB = 20.0      # bins this far below the band's typical background are empty
CUT_MARGIN = 4      # bins dropped below the top of a lossy file's band
CLIFF_DB = 12.0     # background step between bins CLIFF_SPAN apart that marks a codec band edge
CLIFF_SPAN = 2
CLIFF_PAD = 3       # bins ignored on each side of such a step
EDGE_BINS = 2       # events reaching this close to the top of the band are dropped if the
EDGE_THIN = 12      # file was cut there (lossy) or they are thinner than this (bins)
MIN_BINS = 4        # an event must span at least this many bins (~190 Hz at 48 kHz)
PEAK_DROP = 10.0    # dB below the event's loudest bin still counted in its band


@dataclass
class Event:
    start: float
    end: float
    fmin: float
    fmax: float
    strength: float


def params() -> dict:
    return dict(block_s=BLOCK, background_percentile=BG_PERCENTILE, band_hz=[F_LO, F_HI],
                top_bins=TOP_BINS, smooth_s=SMOOTH, smooth_bins=SMOOTH_HZ,
                smooth_frames=SMOOTH_FRAMES, quiet_percentile=QUIET, quiet_max_db=QUIET_MAX, high_db=HIGH, low_db=LOW, merge_s=MERGE,
                min_len_s=MIN_LEN, dead_db=DEAD_DB, cut_margin_bins=CUT_MARGIN,
                min_bins=MIN_BINS, edge_bins=EDGE_BINS, edge_thin_bins=EDGE_THIN, cliff_db=CLIFF_DB, cliff_span_bins=CLIFF_SPAN, cliff_pad_bins=CLIFF_PAD, max_len_s=MAX_LEN, peak_drop_db=PEAK_DROP,
                n_fft=sound.N_FFT, hop=sound.HOP)


def score(y: np.ndarray, sr: int, lossy: list | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Frame score (dB over background), the whitened band (freq × frames), the band's
    frequencies and the seconds per frame, for one block of samples. `lossy`, if given,
    gets True appended when the top of the band was cut (a lossy file)."""
    S, freqs, dt = sound.spectrogram(y, sr)
    band = (freqs >= F_LO) & (freqs <= F_HI)
    S, freqs = S[band], freqs[band]
    S = 10 * np.log10(uniform_filter(10 ** (S / 10), size=(SMOOTH_HZ, SMOOTH_FRAMES)) + 1e-12)
    background = np.percentile(S, BG_PERCENTILE, axis=1, keepdims=True)
    # Lossy files (mp3) are cut above some frequency, and the bins at the cut flicker
    # on and off: drop the empty top of the band, plus a margin.
    dead = background[:, 0] < np.median(background) - DEAD_DB
    # the cut: the lowest dead bin above which nearly every bin is dead
    tail = np.cumsum(dead[::-1])[::-1] / np.arange(len(dead), 0, -1)
    cut = np.flatnonzero(dead & (tail >= 0.8))
    lossy_top = bool(len(cut))
    if lossy_top:
        keep = max(1, int(cut[0]) - CUT_MARGIN)
        S, freqs, background = S[:keep], freqs[:keep], background[:keep]
    if lossy is not None:
        lossy.append(lossy_top)
    excess = np.clip(S - background, 0, None)
    # A lossy codec also leaves steps inside the band: frequency bands it switches on
    # and off, with a cliff of tens of dB in the background between two neighbouring
    # bins. No soundscape background does that. The bins around a cliff are ignored.
    step = np.abs(background[CLIFF_SPAN:, 0] - background[:-CLIFF_SPAN, 0])
    for i in np.flatnonzero(step > CLIFF_DB):
        excess[max(0, i - CLIFF_PAD):i + CLIFF_SPAN + CLIFF_PAD + 1] = 0
    k = max(3, int(round(TOP_BINS * len(freqs))))
    top = np.partition(excess, -k, axis=0)[-k:].mean(axis=0)
    w = max(1, int(round(SMOOTH / dt)))
    smooth = np.convolve(top, np.ones(w) / w, mode="same")
    smooth = smooth - min(float(np.percentile(smooth, QUIET)), QUIET_MAX)
    return smooth, excess, freqs, dt


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) frame indices of the True stretches."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def detect_block(y: np.ndarray, sr: int, offset: float = 0.0) -> tuple[list[Event], np.ndarray, float]:
    lossy: list = []
    s, excess, freqs, dt = score(y, sr, lossy)
    runs = [(a, b) for a, b in _runs(s >= LOW) if s[a:b].max() >= HIGH]
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * dt < MERGE:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    events = []
    for a, b in merged:
        if (b - a) * dt < MIN_LEN:
            continue
        step = max(1, int(MAX_LEN / dt))
        for c in range(a, b, step):
            d = min(b, c + step)
            if (d - c) * dt < MIN_LEN:
                continue
            # the band: contiguous bins around the loudest one, within PEAK_DROP of it
            profile = excess[:, c:d].mean(axis=1)
            top_bin = int(profile.argmax())
            ok = profile >= max(LOW, profile[top_bin] - PEAK_DROP)
            lo = hi = top_bin
            while lo > 0 and ok[lo - 1]:
                lo -= 1
            while hi < len(ok) - 1 and ok[hi + 1]:
                hi += 1
            if hi - lo + 1 < MIN_BINS:
                continue          # a line one or two bins high: codec flicker, not a call
            if hi >= len(freqs) - 1 - EDGE_BINS and (lossy[0] or hi - lo + 1 < EDGE_THIN):
                continue          # a strip pressed against the top of the band: codec flicker
            inside = np.array([lo, hi])
            # half a frame of margin each side: the window spills into its neighbours
            events.append(Event(
                start=round(offset + max(0.0, c * dt), 3),
                end=round(offset + d * dt + sound.N_FFT / sr, 3),
                fmin=round(float(freqs[inside.min()]), 1),
                fmax=round(float(freqs[inside.max()]), 1),
                strength=round(float(s[c:d].max()), 2)))
    return events, s, dt


def detect(path: str, duration: float | None = None) -> tuple[list[Event], float]:
    """Events of a whole file, block by block. Returns them and the file's duration."""
    if duration is None:
        duration, _ = sound.info(path)
    events: list[Event] = []
    t = 0.0
    while t < duration - 1e-6:
        y, sr = sound.read(path, t, min(duration, t + BLOCK))
        found, _, _ = detect_block(y, sr, offset=t)
        # an event cut by the block edge continues in the next block: join them
        if events and found and found[0].start - events[-1].end < MERGE:
            first = found.pop(0)
            last = events[-1]
            events[-1] = Event(last.start, first.end, min(last.fmin, first.fmin),
                               max(last.fmax, first.fmax), max(last.strength, first.strength))
        events += found
        t += BLOCK
    return events, duration


def as_dicts(events: list[Event]) -> list[dict]:
    return [asdict(e) for e in events]
