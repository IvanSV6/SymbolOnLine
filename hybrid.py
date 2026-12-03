"""Combine image and trajectory predictions by weighted geometric averaging."""
from recognizer import SYMBOLS

TRAJECTORY_WEIGHT = 0.1


def combine(image, trajectory, trajectory_weight):
    scores = {label: p ** (1 - trajectory_weight) * trajectory[label] ** trajectory_weight
              for label, p in image.items()}
    total = sum(scores.values())
    return {label: value / total for label, value in scores.items()}


class HybridRecognizer:
    def __init__(self, image, trajectory):
        self.image = image
        self.trajectory = trajectory

    @property
    def has_free_head(self):
        return self.image.has_free_head and self.trajectory.has_free_head

    def free_probabilities(self, strokes):
        return combine(self.image.free_probabilities(strokes), self.trajectory.free_probabilities(strokes),
                       TRAJECTORY_WEIGHT)

    def predict_probabilities(self, strokes, alphabet=SYMBOLS, *, guides=None):
        image = self.image.predict_probabilities(strokes, alphabet, guides=guides)
        trajectory = self.trajectory.predict_probabilities(strokes, alphabet, guides=guides)
        return combine(image, trajectory, TRAJECTORY_WEIGHT)
