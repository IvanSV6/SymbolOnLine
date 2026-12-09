"""Prepare line-aware partitions from the existing Cyrillic stroke corpus."""

from collections import defaultdict
from dataclasses import replace
from random import Random
from statistics import median
from string import digits
from warnings import warn

import numpy as np

from alphabets import CYRILLIC_PAIRS, PUNCTUATION, UPPERCASE, WRITING_GUIDES
from recognizer import guide_features
from training.cyrillic_data import (
    SPLITS,
    base_records,
    custom_records,
    validate_partitions,
)

REAL_UJI = "UJI · реальные"
SYNTHETIC = "Синтетика · типографские"
PENDIGITS = "Pendigits · имитация"
MOUSE = "Мышь · реальные"
CASE_VARIANTS = "Синтетика · одинаковый контур двух регистров"
OTHER_CASE = {label: label.swapcase() for label in "".join(CYRILLIC_PAIRS)}

# Vertical extents as fractions of the guide gap, measured from the baseline.
CAP_HEIGHT = 1.20
X_HEIGHT = 0.77
MARK_BOUNDS = {
    ".": (0, 0),
    ",": (-0.18, 0.24),
    ";": (-0.72, 0.24),
    ":": (-0.72, -0.05),
    "?": (-1.20, 0),
    "!": (-1.20, 0),
    "'": (-1.24, -0.82),
    '"': (-1.24, -0.82),
    "(": (-1.24, 0.12),
    ")": (-1.24, 0.12),
    "%": (-1.10, 0),
    "-": (-0.52, -0.46),
    "@": (-1.12, 0.04),
    "$": (-1.30, 0.13),
    "<": (-0.89, -0.09),
    ">": (-0.89, -0.09),
}


def vertical_bounds(label, style):
    if label in PUNCTUATION:
        return MARK_BOUNDS[label]
    if label in UPPERCASE or label in digits:
        return -CAP_HEIGHT, 0.26 if label in "ДЦЩ" else 0
    top = -CAP_HEIGHT if label in "бф" or (label == "в" and style == "cursive") else -X_HEIGHT
    bottom = 0.37 if label in "друфцщ" or (label == "з" and style == "cursive") else 0
    return top, bottom


def calibrate(rows):
    """Estimate placement residuals from UJI train, removing per-class medians."""
    samples = defaultdict(list)
    drift = []
    for row in rows:
        if row.source != "uji":
            continue
        height, bottom = guide_features(row.strokes, WRITING_GUIDES)
        # A tap or a nearly horizontal mark has no meaningful logarithmic height.
        samples[row.label].append((np.log(height) if height >= 0.15 else np.nan, bottom))
        if row.label in "АМНХ":
            points = np.concatenate(row.strokes)
            x, y = points.T
            width = np.ptp(x)
            if width > 0:
                # Both sides of these letters have a stroke ending near the baseline.
                left = y[x <= x.min() + 0.25 * width].max()
                right = y[x >= x.max() - 0.25 * width].max()
                drift.append((right - left) / width)
    if not samples or not drift:
        raise ValueError("Для калибровки нужны обучающие записи UJI с исходными координатами")
    residuals = []
    for group in samples.values():
        heights, bottoms = np.array(group).T
        valid = np.isfinite(heights)
        if valid.any():
            residuals.extend(
                zip(heights[valid] - np.median(heights[valid]), bottoms[valid] - np.median(bottoms))
            )
    # Trim tails so a stray tablet mark cannot dominate the synthetic placement.
    low, high = np.quantile(residuals, [0.05, 0.95], axis=0)
    residuals = np.clip(residuals, low, high)
    centered_drift = np.asarray(drift) - median(drift)
    low, high = np.quantile(centered_drift, [0.05, 0.95])
    return residuals, np.clip(centered_drift, low, high)


def place_on_guides(row, log_height=0, shift=0, tilt=0):
    top, bottom = vertical_bounds(row.label, row.style)
    gap = WRITING_GUIDES[1] - WRITING_GUIDES[0]
    baseline = WRITING_GUIDES[1] + shift * gap
    body = row.strokes
    if row.label in "ЁёЙй":
        count = 2 if row.label in "Ёё" else 1
        body = row.strokes[:-count]
    points = np.concatenate(body)
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    center = points[:, 0].mean()
    size = np.exp(log_height) * gap
    if row.label == "-":
        scale = 0.56 * size / np.ptp(points[:, 0])
    else:
        scale = (bottom - top) * size / (y_max - y_min) if y_max > y_min else 1

    def transform(path):
        return [
            (
                float(center + (x - center) * scale),
                float(baseline + bottom * size + (y - y_max + tilt * (x - center)) * scale),
            )
            for x, y in path
        ]

    placed = [transform(path) for path in body]
    if len(body) != len(row.strokes):
        marks = [transform(path) for path in row.strokes[len(body) :]]
        offset = (
            min(y for path in placed for _, y in path)
            - 0.20 * size
            - max(y for path in marks for _, y in path)
        )
        placed.extend([[(x, y + offset) for x, y in path] for path in marks])
    return replace(row, strokes=placed, guides=WRITING_GUIDES)


def load_partitions(directory, custom):
    base = {split: base_records(split, directory) for split in SPLITS}
    if not custom.is_dir():
        warn(f"{custom}: каталог пользовательских записей недоступен или отсутствует", stacklevel=2)
    mouse = {split: custom_records(split, custom) for split in SPLITS}
    validate_partitions(row for split in SPLITS for row in base[split] + mouse[split])
    return base, mouse


def guided_records(rows, mouse, calibration, seed, *, case_variants=False):
    residuals, drift = calibration
    rng = Random(seed)
    profiles = {}
    for row in rows:
        if row.source == "synthetic":
            if row.writer_id not in profiles:
                profile = Random(f"{seed}:{row.writer_id}")
                profiles[row.writer_id] = (profile.choice(residuals), profile.choice(drift))
            placement, tilt = profiles[row.writer_id]
            log_height, shift = 0.45 * placement + 0.89 * rng.choice(residuals)
            tilt = 0.45 * tilt + 0.89 * rng.choice(drift)
            yield SYNTHETIC, place_on_guides(row, log_height, shift, tilt)
            if case_variants and row.label in OTHER_CASE:
                # The same contour can be written at either register's height.
                paired = replace(row, label=OTHER_CASE[row.label])
                yield CASE_VARIANTS, place_on_guides(paired, log_height, shift, tilt)
        elif row.source == "uji":
            yield REAL_UJI, replace(row, guides=WRITING_GUIDES)
        elif row.source == "pendigits":
            # The imported 500-unit box already uses the project's simulated guide coordinates.
            yield PENDIGITS, replace(row, guides=WRITING_GUIDES)
    for row in mouse:
        if row.guides is not None:
            yield MOUSE, row
