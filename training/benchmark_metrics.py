"""Metrics shared by the Latin and Cyrillic reports."""

from collections.abc import Sequence

import numpy as np


def accuracy_and_macro(
    hits: Sequence[int] | np.ndarray, support: Sequence[int] | np.ndarray
) -> tuple[float, float]:
    correct = np.asarray(hits)
    totals = np.asarray(support)
    total = totals.sum()
    if not total:
        return 0.0, 0.0
    present = totals > 0
    return correct.sum() / total, (correct[present] / totals[present]).mean()
