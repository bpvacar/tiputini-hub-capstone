"""BirdNET V2.4 on CPU: class scores and the 1024-d embedding of 3 s windows.

The same model and the same tensors as the thesis (naturecube-benchmark,
src/run_birdnet.py): one pass of the TFLite interpreter, with every tensor kept,
gives the output layer (6522 logits) and the layer before it (the embedding).
Scores are sigmoid(clip(logit, ±15)), as BirdNET reports them, with no location
filter. Audio is read at 48 kHz.

The model file comes from the birdnetlib wheel (see docker/audio.Dockerfile); the
BirdNET model is licensed CC BY-NC-SA 4.0 (Cornell Lab of Ornithology / TU Chemnitz).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

SR = 48000
WIN = 3.0
MODEL_DIR = Path(os.environ.get("BIRDNET_DIR", "/opt/birdnet"))
MODEL = "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
LABELS = "BirdNET_GLOBAL_6K_V2.4_Labels.txt"
VERSION = "BirdNET V2.4 (GLOBAL 6K, FP32)"


def _interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:                                   # older stacks, e.g. the thesis venv
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter      # type: ignore
    return Interpreter


class BirdNET:
    def __init__(self, threads: int = 4):
        self.labels = (MODEL_DIR / LABELS).read_text(encoding="utf-8").splitlines()
        # "Tinamus major_Great Tinamou" → scientific, common
        self.scientific = [l.split("_", 1)[0] for l in self.labels]
        self.common = [l.split("_", 1)[1] if "_" in l else "" for l in self.labels]
        with warnings.catch_warnings():       # "preserve_all_tensors is for debugging": it is
            warnings.simplefilter("ignore")    # how the embedding layer is read, as in the thesis
            self.interp = _interpreter_class()(model_path=str(MODEL_DIR / MODEL),
                                               num_threads=threads,
                                               experimental_preserve_all_tensors=True)
        self.interp.allocate_tensors()
        self.input = self.interp.get_input_details()[0]["index"]
        self.output = self.interp.get_output_details()[0]["index"]
        self.embedding = self.output - 1
        self._shape = None

    def run(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """windows: (n, 144000) float32 at 48 kHz → (sigmoid scores n×6522, embeddings n×1024)."""
        windows = np.ascontiguousarray(windows, dtype=np.float32)
        if self._shape != windows.shape:                 # reallocating every call is slow
            self.interp.resize_tensor_input(self.input, list(windows.shape))
            self.interp.allocate_tensors()
            self._shape = windows.shape
        self.interp.set_tensor(self.input, windows)
        self.interp.invoke()
        logits = self.interp.get_tensor(self.output)
        emb = self.interp.get_tensor(self.embedding)
        assert emb.shape == (len(windows), 1024), emb.shape
        return 1 / (1 + np.exp(-np.clip(logits, -15, 15))), emb.copy()


def window(y: np.ndarray, start: float) -> np.ndarray:
    """3 s of `y` (48 kHz) from `start`, zero-padded past the end."""
    n = int(WIN * SR)
    a = int(round(start * SR))
    out = np.zeros(n, dtype=np.float32)
    chunk = y[max(0, a):a + n]
    out[:len(chunk)] = chunk
    return out


def window_starts(duration: float, hop: float = 1.0) -> list[float]:
    """Full 3 s windows every `hop` s, the last one flush with the end (as the thesis)."""
    if duration <= WIN:
        return [0.0]
    starts = list(np.arange(0.0, duration - WIN + 1e-6, hop))
    if starts[-1] + WIN < duration - 1e-3:
        starts.append(duration - WIN)
    return [round(float(s), 3) for s in starts]


def centered(event_start: float, event_end: float, duration: float) -> float:
    """Start of the 3 s window centered on an event, kept inside the file."""
    s = (event_start + event_end) / 2 - WIN / 2
    return round(float(min(max(0.0, s), max(0.0, duration - WIN))), 3)
