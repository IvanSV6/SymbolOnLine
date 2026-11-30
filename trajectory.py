"""Online symbol recognition from ordered pen trajectories."""
from pathlib import Path

import numpy as np

from recognizer import (PUNCTUATION, SYMBOL_MIN_SPAN, SYMBOLS, Recognizer,
                        guide_features, normalized_strokes)

MODEL = Path(__file__).with_name("trajectory.npz")
STEP = 1 / 32


def trajectory_features(strokes, min_span=SYMBOL_MIN_SPAN, step=STEP):
    rows = []
    for path in normalized_strokes(strokes, min_span):
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        path = path[np.r_[True, lengths > 0]]
        if len(path) > 1:
            distances = np.r_[0, np.cumsum(lengths[lengths > 0])]
            positions = np.r_[np.arange(0, distances[-1], step), distances[-1]]
            path = np.column_stack([np.interp(positions, distances, axis) for axis in path.T])
        features = np.zeros((len(path), 5), dtype=np.float32)
        features[:, :2] = path
        features[1:, 2:4] = np.diff(path, axis=0)
        features[0, 4] = 1
        rows.append(features)
    return np.concatenate(rows)


class TrajectoryRecognizer:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as archive:
            self.weights = dict(archive)

    def scores(self, features):
        w = self.weights
        inputs = features @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        size = w["gru.weight_hh_l0"].shape[1]
        hidden = np.zeros(size, dtype=np.float32)
        for row in inputs:
            recurrent = w["gru.weight_hh_l0"] @ hidden + w["gru.bias_hh_l0"]
            gate_logits = row[:2*size] + recurrent[:2*size]
            gates = 1 / (1 + np.exp(-np.clip(gate_logits, -80, 80)))
            reset, update = gates[:size], gates[size:]
            new = np.tanh(row[2*size:] + reset * recurrent[2*size:])
            hidden = new + update * (hidden - new)
        return w["head.weight"] @ hidden + w["head.bias"]

    def predict_probabilities(self, strokes, alphabet=SYMBOLS, *, guides=None):
        w = self.weights
        features = trajectory_features(strokes, float(w["min_span"]), float(w["step"]))
        scores = self.scores(features)
        if len(features) == 1 and alphabet in (SYMBOLS, PUNCTUATION):
            return {label: float(label == ".") for label in alphabet}
        if guides is not None:
            geometry = guide_features(strokes, guides)
            hidden = np.maximum(0, w["guide.0.weight"] @ geometry + w["guide.0.bias"])
            scores += w["strength"] * (w["guide.2.weight"] @ hidden + w["guide.2.bias"])
        return Recognizer._probabilities(scores, w["labels"], alphabet)
