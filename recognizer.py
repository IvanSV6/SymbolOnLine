"""Rasterize handwriting and classify it with the bundled convolutional network."""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase, digits

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QPen, QPolygonF

type Point = tuple[float, float]
type Strokes = Sequence[Sequence[Point]]

MODELS_DIR = Path(__file__).with_name("models")
MODEL = MODELS_DIR / "symbols.npz"
GUIDE_MODEL = MODELS_DIR / "guides.npz"
WRITING_GUIDES = (120.0, 203.2)
PUNCTUATION = """.,;:?!'"()%-@$<>"""
SYMBOL_MIN_SPAN = 60
SYMBOLS = digits + ascii_uppercase + ascii_lowercase + PUNCTUATION
GROUPS = {"Все символы": SYMBOLS, "Цифры": digits, "A–Z": ascii_uppercase,
          "a–z": ascii_lowercase, "Знаки": PUNCTUATION}
CASE_PAIRS = ("Zz", "Ss", "Cc", "Oo", "Vv", "Ww", "Xx")
CASE_FOLD = {lower: upper for upper, lower in CASE_PAIRS}
FREE_SYMBOLS = "".join(label for label in SYMBOLS if label not in CASE_FOLD)


def fold_case_probabilities(probabilities):
    scores = probabilities.copy()
    for lower, upper in CASE_FOLD.items():
        if lower in scores:
            scores[upper] = scores.get(upper, 0) + scores.pop(lower)
    return scores


def rank_answers(probabilities, alphabet=SYMBOLS, *, guides=None):
    """Rank classes after folding the free-writing pairs into their uppercase labels."""
    scores = probabilities
    aliases = {}
    if alphabet == SYMBOLS and guides is None:
        scores = fold_case_probabilities(probabilities)
        aliases = dict(CASE_PAIRS)
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [((label, aliases[label]) if label in aliases else (label,), value)
            for label, value in ranked]


def free_case_scores(features, weights):
    residual = np.maximum(0, weights["free.hidden.weight"] @ features + weights["free.hidden.bias"])
    return (weights["free.head.weight"] @ features + weights["free.head.bias"]
            + weights["free.output.weight"] @ residual + weights["free.output.bias"])


def answer_probabilities(model, strokes, alphabet=SYMBOLS, *, guides=None):
    if alphabet == SYMBOLS and guides is None and model.has_free_head:
        return model.free_probabilities(strokes)
    return model.predict_probabilities(strokes, alphabet, guides=guides)


def draw_stroke(painter: QPainter, stroke: Sequence[Point] | np.ndarray) -> None:
    line = QPolygonF([QPointF(x, y) for x, y in stroke])
    if len(line) == 1:
        painter.drawPoint(line[0])
    else:
        painter.drawPolyline(line)


def normalized_strokes(strokes: Strokes, min_span: float = 0) -> list[np.ndarray]:
    """Center the drawing; preserve small marks relative to the minimum span."""
    paths = [np.asarray(stroke, dtype=float) for stroke in strokes if len(stroke)]
    if not paths:
        raise ValueError("Нарисуйте символ")
    points = np.concatenate(paths)
    if not np.isfinite(points).all():
        raise ValueError("Некорректные координаты штриха")
    if not min_span and not any(np.any(path != path[0]) for path in paths):
        raise ValueError("Нарисуйте цифру")
    low = points.min(axis=0)
    span = points.max(axis=0) - low
    scale = max(span.max(), min_span)
    if not np.isfinite(scale):
        raise ValueError("Некорректный размер рисунка")
    center = 0.5 * (span / scale)
    return [(path - low) / scale - center for path in paths]


def rasterize(strokes: Strokes, *, min_span: float = 0) -> np.ndarray:
    """Fit the ink into a centered 26-pixel square on a 32-pixel canvas."""
    paths = normalized_strokes(strokes, min_span)

    # Supersample solid ink. Overlapping strokes form a union.
    image = QImage(128, 128, QImage.Format.Format_Grayscale8)
    image.fill(Qt.GlobalColor.black)
    pen = QPen(Qt.GlobalColor.white, 8, Qt.PenStyle.SolidLine,
               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    with QPainter(image) as painter:
        painter.setPen(pen)
        for path in paths:
            if min_span and np.all(path == path[0]):
                path = path[:1]
            draw_stroke(painter, path * 104 + 64)
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(32, 4, 32, 4)
    return pixels.mean(axis=(1, 3), dtype=np.float32) / 255


def _conv_pool(image, weight, bias):
    windows = sliding_window_view(image, (3, 3), axis=(1, 2))
    features = np.einsum("chwkl,ockl->ohw", windows, weight, optimize=True)
    features = np.maximum(features + bias[:, None, None], 0)
    channels, height, width = features.shape
    h, w = height // 2, width // 2
    return features[:, :2*h, :2*w].reshape(channels, h, 2, w, 2).max(axis=(2, 4))


def guide_features(strokes: Strokes, guides: tuple[float, float]) -> np.ndarray:
    upper, baseline = guides
    gap = baseline - upper
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("Некорректное положение направляющих")
    ys = [y for stroke in strokes for _, y in stroke]
    if not ys:
        raise ValueError("Нарисуйте символ")
    bottom = max(ys)
    return np.array([(bottom - min(ys)) / gap, (bottom - baseline) / gap], dtype=np.float32)


class Recognizer:
    def __init__(self, path=MODEL) -> None:
        with np.load(path, allow_pickle=False) as archive:
            self.weights = dict(archive)

    @property
    def has_free_head(self):
        return "free.labels" in self.weights

    @cached_property
    def guide_weights(self):
        with np.load(GUIDE_MODEL, allow_pickle=False) as archive:
            return dict(archive)

    @staticmethod
    def _features(image: np.ndarray, weights) -> np.ndarray:
        image = image[None]
        for layer in ("conv1", "conv2"):
            image = _conv_pool(image, weights[layer + ".weight"], weights[layer + ".bias"])
        return np.maximum(weights["embed.weight"] @ image.ravel() + weights["embed.bias"], 0)

    @staticmethod
    def _scores(image: np.ndarray, weights) -> np.ndarray:
        return weights["head.weight"] @ Recognizer._features(image, weights) + weights["head.bias"]

    @staticmethod
    def _probabilities(scores, labels, alphabet: str) -> dict[str, float]:
        selected = [i for i, label in enumerate(labels) if label in alphabet]
        if not selected:
            raise ValueError("В группе нет поддерживаемых символов")
        scores = scores[selected]
        relative = np.exp((scores - scores.max()).astype(np.float64))
        probabilities = relative / relative.sum()
        return {str(label): float(p) for label, p in zip(labels[selected], probabilities)}

    def free_probabilities(self, strokes: Strokes) -> dict[str, float]:
        image = rasterize(strokes, min_span=SYMBOL_MIN_SPAN)
        scores = free_case_scores(self._features(image, self.weights), self.weights)
        probabilities = self._probabilities(scores, self.weights["free.labels"], FREE_SYMBOLS)
        self._use_digit_scores(probabilities, self._digit_scores(strokes, image))
        return probabilities

    def predict_probabilities(self, strokes: Strokes, alphabet: str = SYMBOLS, *,
                              guides: tuple[float, float] | None = None) -> dict[str, float]:
        labels = self.weights["labels"]
        if alphabet == digits:
            return self._probabilities(self._scores(rasterize(strokes), self.weights), labels, digits)
        geometry = guide_features(strokes, guides) if guides is not None else None
        image = rasterize(strokes, min_span=SYMBOL_MIN_SPAN)
        scores = self._scores(image, self.weights)
        digit_scores = self._digit_scores(strokes, image, scores) if alphabet == SYMBOLS else None
        if geometry is not None:
            # A single tap represents a period anywhere on the canvas.
            if geometry[0] > 0 or len({x for stroke in strokes for x, _ in stroke}) > 1:
                w = self.guide_weights
                hidden = np.maximum(w["hidden.weight"] @ geometry + w["hidden.bias"], 0)
                scores = scores + w["strength"] * (w["output.weight"] @ hidden + w["output.bias"])
        probabilities = self._probabilities(scores, labels, alphabet)
        if digit_scores is not None:
            self._use_digit_scores(probabilities, digit_scores)
        return probabilities

    def _digit_scores(self, strokes, image, scores=None):
        # The digit group fits even small drawings to the full raster.
        points = np.asarray([point for stroke in strokes for point in stroke], dtype=float)
        repeated_tap = any(len(stroke) > 1 and np.all(np.asarray(stroke) == stroke[0])
                           for stroke in strokes)
        if repeated_tap or np.ptp(points, axis=0).max() < SYMBOL_MIN_SPAN:
            try:
                image = rasterize(strokes)
            except ValueError:
                pass  # The drawing consists of taps.
            else:
                scores = None
        return scores if scores is not None else self._scores(image, self.weights)

    def _use_digit_scores(self, probabilities, scores):
        digit_mass = sum(probabilities[digit] for digit in digits)
        digit_probs = self._probabilities(scores, self.weights["labels"], digits)
        probabilities.update({digit: digit_mass * p for digit, p in digit_probs.items()})

    def predict(self, strokes: Strokes, alphabet: str = SYMBOLS, *,
                guides: tuple[float, float] | None = None) -> str:
        probabilities = self.predict_probabilities(strokes, alphabet, guides=guides)
        return max(probabilities, key=probabilities.__getitem__)
