"""Rasterize handwriting and classify it with the bundled convolutional network."""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from string import digits
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QPen, QPolygonF

from alphabets import CASE_FOLD as CASE_FOLD
from alphabets import (
    CASE_PAIRS,
    CYRILLIC,
    CYRILLIC_LETTERS,
    CYRILLIC_PAIRS,
    FREE_SYMBOLS,
    LATIN_LETTERS,
    PUNCTUATION,
    SYMBOLS,
)
from alphabets import CYRILLIC_GROUPS as CYRILLIC_GROUPS
from alphabets import GROUPS as GROUPS
from alphabets import LATIN_GROUPS as LATIN_GROUPS
from alphabets import WRITING_GUIDES as WRITING_GUIDES
from model_archive import parameter, read_alphabet, read_archive, validate_free_head, validate_guide_branch

type Point = tuple[float, float]
type Strokes = Sequence[Sequence[Point]]
type Guides = tuple[float, float]
type Probabilities = dict[str, float]
type RankedAnswers = list[tuple[tuple[str, ...], float]]

if TYPE_CHECKING:
    from hybrid import HybridRecognizer
    from trajectory import TrajectoryRecognizer

type RecognitionModel = Recognizer | TrajectoryRecognizer | HybridRecognizer

MODELS_DIR = Path(__file__).with_name("models")
MODEL = MODELS_DIR / "symbols.npz"
GUIDE_MODEL = MODELS_DIR / "guides.npz"
CYRILLIC_GUIDE_MODEL = MODELS_DIR / "cyrillic_guides.npz"
SYMBOL_MIN_SPAN = 60
SMALL_DIGIT_WEIGHT = 0.75
K_STEM_OVERHANG_THRESHOLD = 0.04


def fold_case_probabilities(probabilities: Probabilities, pairs: Sequence[str] = CASE_PAIRS) -> Probabilities:
    scores = probabilities.copy()
    for upper, lower in pairs:
        if lower in scores:
            scores[upper] = scores.get(upper, 0) + scores.pop(lower)
    return scores


def rank_answers(
    probabilities: Probabilities,
    alphabet: str | None = None,
    *,
    guides: Guides | None = None,
    strokes: Strokes | None = None,
) -> RankedAnswers:
    """Rank classes after folding the free-writing pairs into their uppercase labels."""
    if alphabet is None:
        alphabet = CYRILLIC if any(c in probabilities for c in CYRILLIC_LETTERS) else SYMBOLS
    scores = probabilities
    aliases = {}
    if guides is None and alphabet in (SYMBOLS, CYRILLIC, CYRILLIC_LETTERS):
        pairs = CASE_PAIRS if alphabet == SYMBOLS else CYRILLIC_PAIRS
        scores = fold_case_probabilities(probabilities, pairs)
        aliases = dict(pairs)
    if (
        guides is None
        and alphabet in (SYMBOLS, LATIN_LETTERS)
        and strokes is not None
        and scores.get("K", 0) > 0
        and scores.get("k", 0) > 0
        and max(scores, key=scores.get) in ("K", "k")
        and _is_printed_k(strokes)
    ):
        scores = fold_case_probabilities(scores, ("Kk",))
        aliases["K"] = "k"
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [((label, aliases[label]) if label in aliases else (label,), value) for label, value in ranked]


def free_case_scores(features: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    residual = np.maximum(0, weights["free.hidden.weight"] @ features + weights["free.hidden.bias"])
    return (
        weights["free.head.weight"] @ features
        + weights["free.head.bias"]
        + weights["free.output.weight"] @ residual
        + weights["free.output.bias"]
    )


def answer_probabilities(
    model: RecognitionModel, strokes: Strokes, alphabet: str | None = None, *, guides: Guides | None = None
) -> Probabilities:
    if alphabet is None:
        alphabet = model.alphabet
    if alphabet == SYMBOLS and guides is None and model.has_free_head:
        probabilities = model.free_probabilities(strokes)
    else:
        probabilities = model.predict_probabilities(strokes, alphabet, guides=guides)
    if guides is None and alphabet in (SYMBOLS, LATIN_LETTERS):
        coefficients = getattr(model, "k_case_coefficients", None)
        if coefficients is not None:
            _adjust_k_case(probabilities, strokes, coefficients, alphabet)
    return probabilities


def recognize_answers(
    model: RecognitionModel, strokes: Strokes, alphabet: str | None = None, *, guides: Guides | None = None
) -> tuple[Probabilities, RankedAnswers]:
    """Return adjusted scores and the answers ranked as in the application window."""
    probabilities = answer_probabilities(model, strokes, alphabet, guides=guides)
    return probabilities, rank_answers(probabilities, alphabet, guides=guides, strokes=strokes)


def k_stem_geometry(strokes: Strokes) -> tuple[float, float, float] | None:
    """Return aspect ratio, relative stem height and upper stem overhang."""
    points = np.array([point for stroke in strokes for point in stroke], dtype=float)
    if not points.size:
        return None
    x, y = (points - points.min(axis=0)).T
    width, height = x.max(), y.max()
    if not width or not height:
        return None
    left = y[x <= 0.3 * width]
    right = y[x >= 0.6 * width]
    return width / height, np.ptp(left) / height, (right.min() - left.min()) / height


def _adjust_k_case(probabilities, strokes, coefficients, alphabet):
    upper, lower = probabilities.get("K", 0), probabilities.get("k", 0)
    if not upper or not lower:
        return
    mass = upper + lower
    scores = fold_case_probabilities(probabilities) if alphabet == SYMBOLS else probabilities
    # Even a tie within the pair must outrank every other displayed answer.
    if any(value >= mass / 2 for label, value in scores.items() if label not in ("K", "k")):
        return

    geometry = _smooth_k_geometry(strokes)
    if geometry is None:
        return
    correction = np.clip(np.dot(coefficients, (*geometry, 1)), -2.5, 1.5)
    if correction < 0:
        # Fade out the uppercase preference as the ascender becomes pronounced.
        correction *= np.clip((0.22 - geometry[2]) / 0.10, 0, 1)
    if not correction:
        return
    relative_lower = lower * np.exp(correction)
    probabilities["k"] = float(mass * (relative_lower / (upper + relative_lower)))
    probabilities["K"] = mass - probabilities["k"]


def _smooth_k_geometry(strokes):
    points = np.array([point for stroke in strokes for point in stroke], dtype=float)
    if not points.size:
        return None
    width, height = np.ptp(points, axis=0)
    if not width or not height:
        return None
    x, y = ((points - points.min(axis=0)) / (width, height)).T
    left = 1 / (1 + np.exp((x - 0.30) / 0.055))
    right = 1 / (1 + np.exp((0.60 - x) / 0.055))

    def soft_extreme(weights, scale):
        return np.log(np.dot(weights, np.exp(scale * y)) / weights.sum()) / scale

    top = soft_extreme(left, -10)
    return width / height, soft_extreme(left, 10) - top, soft_extreme(right, -10) - top


def _is_printed_k(strokes):
    geometry = k_stem_geometry(strokes)
    if geometry is None or geometry[2] >= 0.22:
        return False
    paths = [np.asarray(stroke, dtype=float) for stroke in strokes if len(stroke)]
    points = np.concatenate(paths)
    origin, span = points.min(axis=0), np.ptp(points, axis=0)
    regular_paths = []
    junctions = []
    tail = 0.0
    for path in paths:
        path = (path - origin) / span
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if lengths[-1] > 0:
            distances, indices = np.unique(lengths, return_index=True)
            positions = np.linspace(0, lengths[-1], min(256, max(3, int(lengths[-1] * 48))))
            path = np.column_stack([np.interp(positions, distances, axis[indices]) for axis in path.T])
        if _has_self_crossing(path):
            return False
        regular_paths.append(path)
        start, end = path[:-1], path[1:]
        crosses = (start[:, 0] < 0.38) != (end[:, 0] < 0.38)
        start, end = start[crosses], end[crosses]
        junctions.extend(
            start[:, 1] + (end[:, 1] - start[:, 1]) * (0.38 - start[:, 0]) / (end[:, 0] - start[:, 0])
        )
        leg = path[(path[:, 0] > 0.45) & (path[:, 1] > 0.51)]
        for tip_x, tip_y in path[[0, -1]]:
            if tip_x > 0.48 and tip_y > 0.58 and len(leg) > 2:
                tail = max(tail, leg[:, 1].max() - tip_y, 0.65 * (leg[:, 0].max() - tip_x))
    if tail >= 0.08:
        return False
    x, y = np.concatenate(regular_paths).T
    right, left = y[x >= 0.60], y[x <= 0.30]
    if not right.size or not left.size:
        return False
    overhang = np.quantile(right, 0.10) - np.quantile(left, 0.10)
    junction = np.median(junctions) if junctions else 0.5
    # Print-likeness log odds calibrated on the UJI training writers.
    features = (*geometry, overhang, junction, len(paths), tail)
    log_odds = (
        np.dot(
            features, (2.37697013, 3.26287058, -1.90234223, -2.43882334, -1.79687238, 0.51109179, 2.69526681)
        )
        - 4.17434376
    )
    return log_odds >= np.log(0.85 / 0.15)


def _has_self_crossing(path):
    first, second = np.triu_indices(len(path) - 1, 7)
    segments = np.diff(path, axis=0)
    a, b = segments[first], segments[second]
    delta = path[second] - path[first]

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    denominator = cross(a, b)
    denominator[np.abs(denominator) < 1e-10] = np.nan
    t, u = cross(delta, b) / denominator, cross(delta, a) / denominator
    return np.any((0 < t) & (t < 1) & (0 < u) & (u < 1))


def draw_stroke(painter: QPainter, stroke: Sequence[Point] | np.ndarray) -> None:
    line = QPolygonF([QPointF(x, y) for x, y in stroke])
    if len(line) == 1:
        painter.drawPoint(line[0])
    else:
        painter.drawPolyline(line)


def normalized_strokes(strokes: Strokes, min_span: float = 0) -> list[np.ndarray]:
    """Center the drawing; preserve small marks relative to the minimum span."""
    if not np.isfinite(min_span) or min_span < 0:
        raise ValueError("Некорректный минимальный размер рисунка")
    paths = stroke_arrays(strokes)
    if not paths:
        raise ValueError("Нарисуйте символ")
    points = np.concatenate(paths)
    if not min_span and not any(np.any(path != path[0]) for path in paths):
        raise ValueError("Нарисуйте цифру")
    low = points.min(axis=0)
    with np.errstate(over="ignore"):
        span = points.max(axis=0) - low
    scale = max(span.max(), min_span)
    if not np.isfinite(scale):
        raise ValueError("Некорректный размер рисунка")
    center = 0.5 * (span / scale)
    return [(path - low) / scale - center for path in paths]


def stroke_arrays(strokes: Strokes) -> list[np.ndarray]:
    try:
        paths = [np.asarray(stroke, dtype=float) for stroke in strokes if len(stroke)]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Некорректные координаты штриха") from error
    if any(path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all() for path in paths):
        raise ValueError("Некорректные координаты штриха")
    return paths


def rasterize(strokes: Strokes, *, min_span: float = 0) -> np.ndarray:
    """Fit the ink into a centered 26-pixel square on a 32-pixel canvas."""
    paths = normalized_strokes(strokes, min_span)

    # Supersample solid ink. Overlapping strokes form a union.
    image = QImage(128, 128, QImage.Format.Format_Grayscale8)
    image.fill(Qt.GlobalColor.black)
    pen = QPen(
        Qt.GlobalColor.white, 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    )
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
    return features[:, : 2 * h, : 2 * w].reshape(channels, h, 2, w, 2).max(axis=(2, 4))


def period_probabilities(alphabet: str) -> Probabilities:
    return {label: float(label == ".") for label in alphabet}


def click_probabilities(strokes: Strokes, alphabet: str) -> Probabilities | None:
    if not stroke_arrays(strokes):
        return None
    points = [tuple(point) for stroke in strokes for point in stroke]
    if all(point == points[0] for point in points):
        return period_probabilities(alphabet)
    return None


def softmax_probabilities(scores: np.ndarray, labels: np.ndarray, alphabet: str) -> Probabilities:
    selected = [i for i, label in enumerate(labels) if label in alphabet]
    if not selected:
        raise ValueError("В группе нет поддерживаемых символов")
    scores = scores[selected]
    if not np.isfinite(scores).all():
        raise ValueError("Некорректные оценки модели")
    relative = np.exp((scores - scores.max()).astype(np.float64))
    probabilities = relative / relative.sum()
    return {str(label): float(p) for label, p in zip(labels[selected], probabilities)}


def guide_features(strokes: Strokes, guides: Guides) -> np.ndarray:
    upper, baseline = guides
    gap = baseline - upper
    if not np.isfinite(gap) or gap <= 0:
        raise ValueError("Некорректное положение направляющих")
    if not stroke_arrays(strokes):
        raise ValueError("Нарисуйте символ")
    ys = [y for stroke in strokes for _, y in stroke]
    bottom = max(ys)
    with np.errstate(over="ignore", invalid="ignore"):
        features = np.array([(bottom - min(ys)) / gap, (bottom - baseline) / gap], dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Некорректные признаки разлиновки")
    return features


def load_guide_weights(path: str | Path, alphabet: str) -> dict[str, np.ndarray]:
    weights = read_archive(path)
    if alphabet != SYMBOLS or "labels" in weights:
        read_alphabet(weights, path, alphabet)
    validate_guide_branch(weights, path, alphabet, "hidden", "output")
    return weights


class Recognizer:
    # UJI calibration for aspect ratio, soft stem height, soft overhang and bias.
    k_case_coefficients = (0.03787968, -2.12628674, 0.51830872, 1.01684232)

    def __init__(self, path: str | Path = MODEL, *, guide_path: str | Path | None = None) -> None:
        self.path = path
        self.guide_path = guide_path
        self.weights = w = read_archive(path)
        self.alphabet = read_alphabet(w, path, SYMBOLS, CYRILLIC)
        first, *_ = parameter(w, path, "conv1.weight", (None, 1, 3, 3)).shape
        parameter(w, path, "conv1.bias", (first,))
        second, *_ = parameter(w, path, "conv2.weight", (None, first, 3, 3)).shape
        parameter(w, path, "conv2.bias", (second,))
        features, _ = parameter(w, path, "embed.weight", (None, second * 6 * 6)).shape
        parameter(w, path, "embed.bias", (features,))
        parameter(w, path, "head.weight", (len(self.alphabet), features))
        parameter(w, path, "head.bias", (len(self.alphabet),))
        validate_free_head(w, path, features, FREE_SYMBOLS if self.alphabet == SYMBOLS else "")
        if guide_path is not None:
            self.guide_weights = load_guide_weights(guide_path, self.alphabet)

    @property
    def has_free_head(self) -> bool:
        return "free.labels" in self.weights

    @cached_property
    def guide_weights(self) -> dict[str, np.ndarray]:
        path = self.guide_path
        if path is None:
            path = CYRILLIC_GUIDE_MODEL if self.alphabet == CYRILLIC else GUIDE_MODEL
        return load_guide_weights(path, self.alphabet)

    @staticmethod
    def _features(image: np.ndarray, weights) -> np.ndarray:
        image = image[None]
        for layer in ("conv1", "conv2"):
            image = _conv_pool(image, weights[layer + ".weight"], weights[layer + ".bias"])
        return np.maximum(weights["embed.weight"] @ image.ravel() + weights["embed.bias"], 0)

    @staticmethod
    def _scores(image: np.ndarray, weights) -> np.ndarray:
        return weights["head.weight"] @ Recognizer._features(image, weights) + weights["head.bias"]

    def free_probabilities(self, strokes: Strokes) -> Probabilities:
        click = click_probabilities(strokes, FREE_SYMBOLS)
        if click is not None:
            return click
        image = rasterize(strokes, min_span=SYMBOL_MIN_SPAN)
        scores = free_case_scores(self._features(image, self.weights), self.weights)
        probabilities = softmax_probabilities(scores, self.weights["free.labels"], FREE_SYMBOLS)
        self._use_digit_scores(probabilities, strokes, image)
        return probabilities

    def predict_probabilities(
        self, strokes: Strokes, alphabet: str | None = None, *, guides: Guides | None = None
    ) -> Probabilities:
        labels = self.weights["labels"]
        if alphabet is None:
            alphabet = self.alphabet
        cyrillic_guided = self.alphabet == CYRILLIC and guides is not None
        if alphabet == digits and not cyrillic_guided:
            return softmax_probabilities(self._scores(rasterize(strokes), self.weights), labels, digits)
        if alphabet in (self.alphabet, PUNCTUATION):
            click = click_probabilities(strokes, alphabet)
            if click is not None:
                return click
        geometry = guide_features(strokes, guides) if guides is not None else None
        image = rasterize(strokes, min_span=0 if alphabet == digits else SYMBOL_MIN_SPAN)
        scores = self._scores(image, self.weights)
        shape_scores = scores
        if geometry is not None:
            # A single tap represents a period anywhere on the canvas.
            if geometry[0] > 0 or len({x for stroke in strokes for x, _ in stroke}) > 1:
                w = self.guide_weights
                hidden = np.maximum(w["hidden.weight"] @ geometry + w["hidden.bias"], 0)
                scores = scores + w["strength"] * (w["output.weight"] @ hidden + w["output.bias"])
        probabilities = softmax_probabilities(scores, labels, alphabet)
        if alphabet == self.alphabet and not cyrillic_guided:
            self._use_digit_scores(probabilities, strokes, image, shape_scores)
        return probabilities

    def _use_digit_scores(self, probabilities, strokes, image, scores=None):
        # The digit group fits even small drawings to the full raster.
        points = np.asarray([point for stroke in strokes for point in stroke], dtype=float)
        width, height = np.ptp(points, axis=0)
        span = max(width, height)
        repeated_tap = any(len(stroke) > 1 and np.all(np.asarray(stroke) == stroke[0]) for stroke in strokes)
        enlarged = False
        if repeated_tap or span < SYMBOL_MIN_SPAN:
            try:
                image = rasterize(strokes)
            except ValueError:
                pass  # The drawing consists of taps.
            else:
                scores = None
                enlarged = span < SYMBOL_MIN_SPAN
        if scores is None:
            scores = self._scores(image, self.weights)
        labels = self.weights["labels"]
        digit_mass = sum(probabilities[digit] for digit in digits)
        digit_probs = softmax_probabilities(scores, labels, digits)
        if enlarged and span >= 6:
            full = softmax_probabilities(scores, labels, self.alphabet)
            full_mass = sum(full[digit] for digit in digits)
            other_mass = sum(p for label, p in probabilities.items() if label not in digits)
            winner = max(probabilities, key=probabilities.get)
            digit = max(digit_probs, key=digit_probs.get)
            if (
                other_mass
                and full_mass > digit_mass
                and self._can_boost_digits(strokes, width, height, winner, full_mass, digit)
            ):
                new_mass = digit_mass + SMALL_DIGIT_WEIGHT * (full_mass - digit_mass)
                for label in probabilities:
                    if label not in digits:
                        probabilities[label] *= (1 - new_mass) / other_mass
                digit_mass = new_mass
        probabilities.update({digit: digit_mass * p for digit, p in digit_probs.items()})

    @staticmethod
    def _can_boost_digits(strokes, width, height, winner, confidence, digit):
        if winner in ",:-":
            return False
        if winner in ".'":
            paths = [np.asarray(stroke) for stroke in strokes if len(stroke)]
            # A straight vertical 1 can look like a dot or apostrophe at the first scale.
            if digit == "1" and width <= 0.05 * height:
                return confidence >= 0.6
            if winner == "'":
                return False
            span = max(width, height)
            length = sum(np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in paths)
            closed = len(paths) == 1 and np.linalg.norm(paths[0][0] - paths[0][-1]) <= 0.15 * span
            return length >= 1.8 * span and confidence >= (0.8 if closed else 0.95)
        return confidence >= 0.95

    def predict(self, strokes: Strokes, alphabet: str | None = None, *, guides: Guides | None = None) -> str:
        probabilities = self.predict_probabilities(strokes, alphabet, guides=guides)
        return max(probabilities, key=probabilities.__getitem__)
