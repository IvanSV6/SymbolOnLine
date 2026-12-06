"""Online symbol recognition from ordered pen trajectories."""
import numpy as np

from model_archive import (parameter, read_alphabet, read_archive, validate_free_head,
                           validate_guide_branch)
from recognizer import (CYRILLIC, FREE_SYMBOLS, MODELS_DIR, PUNCTUATION, SYMBOLS, SYMBOL_MIN_SPAN,
                        Recognizer, free_case_scores, guide_features, normalized_strokes)

MODEL = MODELS_DIR / "trajectory.npz"
STEP = 1 / 32


def trajectory_features(strokes, min_span=SYMBOL_MIN_SPAN, step=STEP):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Шаг траектории должен быть положительным и конечным")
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
        self.path = path
        self.weights = w = read_archive(path)
        self.alphabet = read_alphabet(w, path, SYMBOLS, CYRILLIC)
        gates, size = parameter(w, path, "gru.weight_hh_l0", (None, None)).shape
        if gates != 3 * size:
            raise ValueError(f"{path}: неверная форма параметра gru.weight_hh_l0")
        parameter(w, path, "gru.weight_ih_l0", (gates, 5))
        parameter(w, path, "gru.bias_hh_l0", (gates,))
        parameter(w, path, "gru.bias_ih_l0", (gates,))
        parameter(w, path, "head.weight", (len(self.alphabet), size))
        parameter(w, path, "head.bias", (len(self.alphabet),))
        if parameter(w, path, "min_span", ()) < 0:
            raise ValueError(f"{path}: параметр min_span должен быть неотрицательным")
        if parameter(w, path, "step", ()) <= 0:
            raise ValueError(f"{path}: параметр step должен быть положительным")
        validate_free_head(w, path, size, FREE_SYMBOLS if self.alphabet == SYMBOLS else "")
        has_guides = any(key.startswith("guide.") for key in w)
        if self.alphabet == SYMBOLS or has_guides or w.keys() & {
                "strength", "guided_weight", "guide_groups", "group_strengths"}:
            validate_guide_branch(w, path, self.alphabet, "guide.0", "guide.2")
        if "guided_weight" in w and not 0 <= parameter(w, path, "guided_weight", ()) <= 1:
            raise ValueError(f"{path}: параметр guided_weight должен быть от 0 до 1")

    @property
    def has_free_head(self):
        return "free.labels" in self.weights

    def hidden_state(self, features):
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
        return hidden

    def scores(self, features):
        return self.weights["head.weight"] @ self.hidden_state(features) + self.weights["head.bias"]

    def free_probabilities(self, strokes):
        w = self.weights
        click = Recognizer._click_probabilities(strokes, FREE_SYMBOLS)
        if click is not None:
            return click
        features = trajectory_features(strokes, float(w["min_span"]), float(w["step"]))
        if len(features) == 1:
            return {label: float(label == ".") for label in FREE_SYMBOLS}
        scores = free_case_scores(self.hidden_state(features), w)
        return Recognizer._probabilities(scores, w["free.labels"], FREE_SYMBOLS)

    def predict_probabilities(self, strokes, alphabet=None, *, guides=None):
        w = self.weights
        if alphabet is None:
            alphabet = self.alphabet
        if alphabet in (self.alphabet, PUNCTUATION):
            click = Recognizer._click_probabilities(strokes, alphabet)
            if click is not None:
                return click
        features = trajectory_features(strokes, float(w["min_span"]), float(w["step"]))
        scores = self.scores(features)
        if len(features) == 1 and alphabet in (self.alphabet, PUNCTUATION):
            return {label: float(label == ".") for label in alphabet}
        if guides is not None and (self.alphabet != CYRILLIC or "guide.0.weight" in w):
            geometry = guide_features(strokes, guides)
            hidden = np.maximum(0, w["guide.0.weight"] @ geometry + w["guide.0.bias"])
            scores += w["strength"] * (w["guide.2.weight"] @ hidden + w["guide.2.bias"])
        return Recognizer._probabilities(scores, w["labels"], alphabet)
