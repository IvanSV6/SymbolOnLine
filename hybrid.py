"""Combine image and trajectory predictions by weighted geometric averaging."""

from math import isfinite
from string import digits

import numpy as np

from recognizer import SYMBOL_MIN_SPAN, Guides, Probabilities, Recognizer, Strokes
from trajectory import TrajectoryRecognizer

FREE_TRAJECTORY_WEIGHT = 0.5
GUIDED_TRAJECTORY_WEIGHT = 0.4


def validate_weight(weight: float) -> None:
    if not np.isscalar(weight) or not isinstance(weight, (int, float, np.integer, np.floating)):
        raise ValueError("Некорректный вес гибридной модели")
    if not 0 <= weight <= 1:
        raise ValueError("Вес гибридной модели должен быть от 0 до 1")


def combine(image: Probabilities, trajectory: Probabilities, trajectory_weight: float) -> Probabilities:
    validate_weight(trajectory_weight)
    if image.keys() != trajectory.keys():
        raise ValueError("Метки вероятностей моделей не совпадают")
    if any(not isfinite(p) or p < 0 for distribution in (image, trajectory) for p in distribution.values()):
        raise ValueError("Некорректные вероятности гибридной модели")
    scores = {
        label: p ** (1 - trajectory_weight) * trajectory[label] ** trajectory_weight
        for label, p in image.items()
    }
    total = sum(scores.values())
    if not isfinite(total) or total <= 0:
        raise ValueError("Некорректная сумма вероятностей гибридной модели")
    return {label: value / total for label, value in scores.items()}


class HybridRecognizer:
    def __init__(
        self,
        image: Recognizer,
        trajectory: TrajectoryRecognizer,
        *,
        free_weight: float = FREE_TRAJECTORY_WEIGHT,
        guided_weight: float | None = None,
        protect_small_digits: bool = True,
    ) -> None:
        self.image = image
        self.alphabet = image.alphabet
        self.trajectory = trajectory
        if self.alphabet != trajectory.alphabet:
            raise ValueError(f"{image.path}, {trajectory.path}: метки моделей CNN и GRU не совпадают")
        validate_weight(free_weight)
        self.free_weight = free_weight
        if guided_weight is None:
            guided_weight = float(trajectory.weights.get("guided_weight", GUIDED_TRAJECTORY_WEIGHT))
        validate_weight(guided_weight)
        self.guided_weight = guided_weight
        self.protect_small_digits = protect_small_digits

    def small_digit_weight(self, strokes: Strokes, image: Probabilities, weight: float) -> float:
        """Adjust a candidate trajectory weight when the image model prefers a small digit."""
        if not self.protect_small_digits or max(image, key=image.get) not in digits:
            return weight
        points = [point for stroke in strokes for point in stroke]
        span = np.ptp(points, axis=0).max()
        if 0 < span < SYMBOL_MIN_SPAN:
            return weight * max(0, 2 * span / SYMBOL_MIN_SPAN - 1)
        return weight

    def predict_probabilities(
        self, strokes: Strokes, alphabet: str | None = None, *, guides: Guides | None = None
    ) -> Probabilities:
        if alphabet is None:
            alphabet = self.alphabet
        image = self.image.predict_probabilities(strokes, alphabet, guides=guides)
        weight = self.free_weight if guides is None else self.guided_weight
        if guides is None and alphabet in (self.alphabet, digits):
            weight = self.small_digit_weight(strokes, image, weight)
        if not weight:
            return image
        trajectory = self.trajectory.predict_probabilities(strokes, alphabet, guides=guides)
        return combine(image, trajectory, weight)
