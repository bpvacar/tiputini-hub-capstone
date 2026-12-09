#!/usr/bin/env python3
"""BirdNET's own output layer, re-trained on local clips (transfer learning).

BirdNET V2.4 ends in GLOBAL_AVG_POOL (the 1024-d embedding) -> CLASS_DENSE_LAYER
(6522 x 1024 weights + 6522 biases) -> sigmoid. The local classifier of the
learning curve replaces that last layer with a logistic regression trained from
zero. This module keeps the layer and fine-tunes it instead: for one species, the
starting point is BirdNET's own row (w0, b0), and the k local positives plus the
local negatives move it away from there.

Objective (the same as the local model's scikit-learn default, C = 1 and balanced
class weights, but centred on BirdNET's weights instead of zero):

    1/2 ||w - w0||^2 + C * sum_i c_i * logloss(y_i, w . x_i + b)

With no local data the minimum is w = w0, i.e. factory BirdNET. The penalty is not
tuned on any test data: C = 1 is fixed beforehand. The bias is free (it does not
change a ranking, so it does not change average precision). Features are the raw
embedding, because w0 lives in that space (the local model standardises them).

    python src/warm_head.py          # extract the head, check it against the model
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
HEAD_FILE = ROOT / "results" / "birdnet" / "head.npz"
PILOT_SRC = ROOT.parent / "birdnet-amazon-pilot" / "src"


def extract_head() -> dict:
    """Read CLASS_DENSE_LAYER from the BirdNET V2.4 FP32 TFLite model and verify it.

    The check runs real audio through the interpreter and compares its logits with
    embedding @ W.T + b computed from the extracted weights.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.append(str(PILOT_SRC))
    from birdnet_backend import EmbeddingAnalyzer
    an = EmbeddingAnalyzer(num_threads=4)
    interp = an.interpreter
    by_name = {t["name"]: t["index"] for t in interp.get_tensor_details()}
    W = interp.get_tensor(by_name["model/CLASS_DENSE_LAYER/MatMul"]).astype(np.float64)
    b = interp.get_tensor(by_name["model/CLASS_DENSE_LAYER/BiasAdd/ReadVariableOp/resource"]).astype(np.float64)
    labels = list(an.labels)
    assert W.shape == (len(labels), 1024) and b.shape == (len(labels),), (W.shape, b.shape)

    # check on a real clip: three 3 s windows of a NatureCube recording
    import librosa
    clip = next((ROOT / "data" / "clips").rglob("*.mp3"))
    y, _ = librosa.load(clip, sr=48000, mono=True)
    w = np.stack([y[i * 48000:i * 48000 + 144000] for i in range(3)]).astype(np.float32)
    interp.resize_tensor_input(an.input_layer_index, list(w.shape))
    interp.allocate_tensors()
    interp.set_tensor(an.input_layer_index, w)
    interp.invoke()
    logits = interp.get_tensor(an.output_layer_index).astype(np.float64)
    emb = interp.get_tensor(an.output_layer_index - 1).astype(np.float64)
    err = float(np.abs(emb @ W.T + b - logits).max())
    print(f"extracted head {W.shape}; max |emb @ W.T + b - logits| on {clip.name}: {err:.2e}")
    assert err < 1e-3, err
    return {"W": W.astype(np.float32), "b": b.astype(np.float32), "labels": np.array(labels)}


def load_head() -> dict:
    if not HEAD_FILE.exists():
        HEAD_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(HEAD_FILE, **extract_head())
    d = np.load(HEAD_FILE)
    return {"W": d["W"], "b": d["b"], "labels": [str(s) for s in d["labels"]]}


def head_row(head: dict, birdnet_label: str) -> tuple[np.ndarray, float]:
    i = head["labels"].index(birdnet_label)
    return head["W"][i].astype(np.float64), float(head["b"][i])


def fit_warm(X: np.ndarray, y: np.ndarray, w0: np.ndarray, b0: float, C: float = 1.0,
             ) -> tuple[np.ndarray, float]:
    """Fine-tune one row of BirdNET's last layer on (X, y); returns (w, b)."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    n, n_pos = len(y), y.sum()
    cw = np.where(y == 1, n / (2 * n_pos), n / (2 * (n - n_pos)))     # class_weight="balanced"
    sgn = 2 * y - 1

    def f(theta):
        w, b = theta[:-1], theta[-1]
        z = sgn * (X @ w + b)
        loss = np.logaddexp(0, -z)                                     # -log sigmoid(z)
        d = w - w0
        g_z = -cw * sgn * (1 - 1 / (1 + np.exp(-z)))                   # d loss / d (Xw + b)
        obj = 0.5 * d @ d + C * (cw * loss).sum()
        grad = np.r_[d + C * (X.T @ g_z), C * g_z.sum()]
        return obj, grad

    res = minimize(f, np.r_[w0, b0], jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-6})
    return res.x[:-1], float(res.x[-1])


if __name__ == "__main__":
    h = load_head()
    print(f"{HEAD_FILE}: {h['W'].shape[0]} labels")
