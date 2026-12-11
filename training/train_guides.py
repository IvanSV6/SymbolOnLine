"""Fit and calibrate the Latin and Cyrillic geometric correction branches."""

import argparse
from collections import Counter
from pathlib import Path
from string import digits

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from alphabets import (
    CYRILLIC,
    CYRILLIC_PAIRS,
    LATIN,
    MODELS_DIR,
    PUNCTUATION,
    SYMBOLS,
    WRITING_GUIDES,
)
from hybrid import HybridRecognizer
from recognizer import (
    MODEL,
    SYMBOL_MIN_SPAN,
    Recognizer,
    click_probabilities,
    guide_features,
    load_guide_weights,
    rasterize,
)
from training.corpora import split_uji
from training.cyrillic_data import CUSTOM_DIR, DATA_DIR, load_partitions
from training.cyrillic_geometry import (
    CASE_VARIANTS,
    PENDIGITS,
    REAL_UJI,
    SYNTHETIC,
    calibrate,
    guided_records,
)
from training.model_export import CANDIDATES, export_archive, export_pair
from trajectory import TrajectoryRecognizer, trajectory_features

SEED = 189
CONFLICTS = ("0Оо", "3Зз", "4Чч", "6б", PUNCTUATION)
CASE_LABELS = "".join(
    c for pair in CYRILLIC_PAIRS for c in pair if not any(c in group for group in CONFLICTS)
)
GUIDE_GROUPS = (
    "".join(c for c in CYRILLIC if not any(c in group for group in (*CONFLICTS, CASE_LABELS))),
    *CONFLICTS,
    CASE_LABELS,
)
STRENGTHS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2)


def scale_output(weights, bias, labels, strengths):
    other, round_symbols, punctuation = strengths
    scale = np.full(len(labels), other, dtype=np.float32)
    scale[np.isin(labels, list("0Oo"))] = round_symbols
    scale[np.isin(labels, [",", "'"])] = punctuation
    return weights * scale[:, None], bias * scale


def fixed_strengths(weights, labels, strengths):
    output, bias = scale_output(weights["output.weight"], weights["output.bias"], labels, strengths)
    return {**weights, "strength": np.float32(1), "output.weight": output, "output.bias": bias}


def select_latin_strengths(model, weights, validation, *, grouped=False):
    labels = model.weights["labels"]
    grid = (0.0, 0.25, 0.5, 0.75, 1.0) if grouped else (0.0, 0.25, 0.5, 1.0)
    cache = {}

    # The raster CNN is fixed throughout the strength sweep.
    shape_scores = {}
    score_image = model._scores

    def cached_scores(image, network_weights):
        key = image.tobytes()
        if key not in shape_scores:
            shape_scores[key] = score_image(image, network_weights)
        return shape_scores[key]

    def measure(strengths):
        if strengths not in cache:
            model.guide_weights = fixed_strengths(weights, labels, strengths)
            correct = Counter()
            for label, strokes in validation:
                probs = model.predict_probabilities(strokes, guides=WRITING_GUIDES)
                correct[label] += max(probs, key=probs.get) == label
            cache[strengths] = correct
            details = {label: correct[label] for label in ("0", "O", "o", "'", ",")}
            print(f"Validation {strengths}: {correct.total()}/{len(validation)} {details}", flush=True)
        return cache[strengths]

    attributes = ("_scores", "guide_weights")
    original = {name: vars(model)[name] for name in attributes if name in vars(model)}
    try:
        model._scores = cached_scores
        return _select_strengths(grid, measure, weights, labels, grouped)
    finally:
        for name in attributes:
            vars(model).pop(name, None)
        vars(model).update(original)


def _select_strengths(grid, measure, weights, labels, grouped):
    baseline = measure((0.0, 0.0, 0.0))
    global_options = [(strength,) * 3 for strength in grid]
    best_global = max(global_options, key=lambda strengths: measure(strengths).total())
    if not grouped:
        return {**weights, "strength": np.float32(best_global[0])}, best_global

    def rank(strengths):
        hits = measure(strengths)
        punctuation_hits = hits[","] + hits["'"]
        safe = hits["0"] >= baseline["0"] and punctuation_hits >= baseline[","] + baseline["'"]
        return safe, hits.total(), hits["0"], punctuation_hits, -len(set(strengths))

    selected = max(global_options, key=rank)
    # Refine the independent class groups around the best safe global solution.
    for _ in range(2):
        previous = selected
        for group in range(3):
            options = [selected[:group] + (strength,) + selected[group + 1 :] for strength in grid]
            selected = max([selected, *options], key=rank)
        if previous == selected:
            break
    print("Best unrestricted global strength:", best_global[0], flush=True)
    return fixed_strengths(weights, labels, selected), selected


def train_latin(archive: Path, output: Path, *, symbols_model=MODEL, grouped=False, full_train=False, epochs=100):
    torch.manual_seed(189)
    torch.set_num_threads(2)
    model = Recognizer(symbols_model)
    if model.alphabet != SYMBOLS:
        raise ValueError(f"{symbols_model}: для обучения разлиновки нужна латинская CNN")
    fit, held_out = split_uji(archive, full_train=full_train)
    validation = [(label, s) for _, label, s in held_out]
    train_rows = [(label, s) for _, label, s in fit]
    labels = list(model.weights["labels"])
    x = torch.from_numpy(np.stack([guide_features(s, WRITING_GUIDES) for _, s in train_rows]))
    y = torch.tensor([labels.index(label) for label, _ in train_rows])
    # Cache frozen shape logits once. Only the small correction is differentiated.
    scores = torch.from_numpy(
        np.stack(
            [model._scores(rasterize(s, min_span=SYMBOL_MIN_SPAN), model.weights) for _, s in train_rows]
        )
    )
    branch = nn.Sequential()
    branch.add_module("hidden", nn.Linear(2, 24))
    branch.add_module("relu", nn.ReLU())
    branch.add_module("output", nn.Linear(24, len(labels)))
    nn.init.zeros_(branch.output.weight)
    nn.init.zeros_(branch.output.bias)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=0.004)
    for _ in range(epochs):
        for batch in torch.randperm(len(y)).split(128):
            correction = branch(x[batch])
            loss = nn.functional.cross_entropy(scores[batch] + correction, y[batch])
            loss += 0.001 * correction.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    weights = {name: value.numpy() for name, value in branch.state_dict().items()}
    if full_train:
        strengths = (1.0, 0.0, 1.0)
        weights = fixed_strengths(weights, labels, strengths)
        print(f"Full training: {len({w for w, _, _ in fit})} UJI writers, {epochs} epochs", flush=True)
    else:
        weights, strengths = select_latin_strengths(model, weights, validation, grouped=grouped)
        print("Validation writers:", sorted({writer for writer, _, _ in held_out}))
    export_archive(output, lambda candidate: load_guide_weights(candidate, SYMBOLS), **weights, labels=labels)
    print("Selected (other, 0/O/o, apostrophe/comma):", strengths)


def frozen_scores(rows, image, trajectory):
    cnn, gru = [], []
    step = float(trajectory.weights["step"])
    span = float(trajectory.weights["min_span"])
    for _, row in rows:
        cnn.append(image._scores(rasterize(row.strokes, min_span=SYMBOL_MIN_SPAN), image.weights))
        gru.append(trajectory.scores(trajectory_features(row.strokes, span, step)))
    return np.array(cnn), np.array(gru)


def fit_branch(geometry, targets, scores, weights, epochs):
    branch = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, len(CYRILLIC)))
    nn.init.zeros_(branch[2].weight)
    nn.init.zeros_(branch[2].bias)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=0.015)
    x, y, base, w = map(torch.from_numpy, (geometry, targets, scores, weights))
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(512):
            optimizer.zero_grad()
            correction = branch(x[batch])
            loss = F.cross_entropy(base[batch] + correction, y[batch], reduction="none")
            ((loss * w[batch]).mean() + 0.003 * correction.square().mean()).backward()
            optimizer.step()
    return branch


class Validation:
    def __init__(self, examples):
        labels = np.array([row.label for _, row in examples])
        self.targets = np.array([CYRILLIC.index(label) for label in labels])
        self.sources = np.array([source for source, _ in examples])
        self.same_contours = self.sources == CASE_VARIANTS
        self.regular = ~self.same_contours
        self.counts = np.bincount(self.targets[self.regular], minlength=len(CYRILLIC))
        self.taps = np.array([click_probabilities(row.strokes, CYRILLIC) is not None for _, row in examples])
        self.digits = np.isin(labels, list(digits))
        self.conflicts = [labels == digit for digit in "0346"]
        self.conflicts.append(np.isin(labels, ["'", ","]))

    def hits(self, scores):
        winners = scores.argmax(axis=1)
        winners[self.taps] = CYRILLIC.index(".")
        return winners == self.targets

    def metrics(self, hits):
        by_class = np.bincount(self.targets[hits & self.regular], minlength=len(CYRILLIC))
        present = self.counts > 0
        macro = (by_class[present] / self.counts[present]).mean()
        by_source = [hits[self.sources == source].mean() for source in np.unique(self.sources[self.regular])]
        return macro, np.mean(by_source)

    def summary(self, hits):
        macro, balanced = self.metrics(hits)
        counts = [f"{hits[mask].sum()}/{mask.sum()}" for mask in [self.digits, *self.conflicts]]
        same = hits[self.same_contours].mean()
        return (
            f"macro={macro:.4f} sources={balanced:.4f} paired={same:.4f} "
            f"digits/0/3/4/6/quotes={','.join(counts)}"
        )

    def objective(self, scores, baseline):
        hits = self.hits(scores)
        macro, balanced = self.metrics(hits)
        # Penalize losses for digits overall and for each high-risk true class.
        digit_loss = max(0, baseline[self.digits].mean() - hits[self.digits].mean())
        conflict_loss = sum(
            max(0, baseline[mask].mean() - hits[mask].mean()) for mask in self.conflicts if mask.any()
        )
        return (
            0.5 * macro
            + 0.35 * balanced
            + 0.15 * hits[self.same_contours].mean()
            - 0.7 * digit_loss
            - 0.06 * conflict_loss
        )


def select_cyrillic_strengths(base, correction, validation):
    masks = [np.isin(list(CYRILLIC), list(group)) for group in GUIDE_GROUPS]
    baseline = validation.hits(base)

    def strength_vector(values):
        return np.select(masks, values).astype(np.float32)

    def score(values):
        return validation.objective(base + correction * strength_vector(values), baseline)

    selected = max(([value] * len(masks) for value in STRENGTHS), key=score)
    for _ in range(2):
        for i in range(len(masks)):
            selected = max((selected[:i] + [value] + selected[i + 1 :] for value in STRENGTHS), key=score)
    return np.array(selected, dtype=np.float32), strength_vector(selected)


def export(output, image, trajectory, branches, strengths, vectors, weight, validation_rows):
    cnn, gru = [
        {key: array.detach().numpy().copy() for key, array in branch.state_dict().items()}
        for branch in branches
    ]
    for branch, vector in zip((cnn, gru), vectors):
        branch["2.weight"] *= vector[:, None]
        branch["2.bias"] *= vector
    image_path = output / "cyrillic_guides.npz"
    gru_path = output / "cyrillic_trajectory.npz"
    image_weights = {
        "hidden.weight": cnn["0.weight"],
        "hidden.bias": cnn["0.bias"],
        "output.weight": cnn["2.weight"],
        "output.bias": cnn["2.bias"],
        "strength": np.float32(1),
        "group_strengths": strengths[0],
        "guide_groups": GUIDE_GROUPS,
        "labels": image.weights["labels"],
    }
    base = {
        key: value
        for key, value in trajectory.weights.items()
        if not key.startswith("guide.")
        and key not in ("strength", "group_strengths", "guided_weight", "guide_groups")
    }
    gru_weights = {
        **base,
        **{f"guide.{key}": value for key, value in gru.items()},
        "strength": np.float32(1),
        "group_strengths": strengths[1],
        "guide_groups": GUIDE_GROUPS,
        "guided_weight": np.float64(weight),
    }

    def validate_export(fitted_gru, fitted_image):
        load_guide_weights(fitted_image, image.alphabet)
        reloaded = TrajectoryRecognizer(fitted_gru)
        HybridRecognizer(image, reloaded)
        for key, value in base.items():
            np.testing.assert_array_equal(reloaded.weights[key], value)
        for _, row in validation_rows[::17]:
            features = trajectory_features(row.strokes, float(base["min_span"]), float(base["step"]))
            np.testing.assert_array_equal(reloaded.scores(features), trajectory.scores(features))

    export_pair((gru_path, gru_weights), (image_path, image_weights), validate_export)
    print("Свободные оценки GRU побитово совпали на проверенных записях val.", flush=True)


def train_cyrillic(data, custom, models, epochs, *, output=CANDIDATES):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    base, mouse = load_partitions(data, custom)
    calibration = calibrate(base["train"])
    print(
        "Шум UJI train (std log-height / shift / drift):",
        *calibration[0].std(axis=0).round(4),
        round(calibration[1].std(), 4),
        flush=True,
    )
    train_rows = list(guided_records(base["train"], mouse["train"], calibration, SEED, case_variants=True))
    valid_rows = list(guided_records(base["val"], mouse["val"], calibration, SEED, case_variants=True))
    if {row.label for _, row in train_rows} != set(CYRILLIC):
        raise ValueError("Для обучения разлиновки нужны примеры всех 92 классов")
    if not any(source == CASE_VARIANTS for source, _ in valid_rows):
        raise ValueError("Для валидации разлиновки нужны отдельные синтетические профили")
    print("Train:", dict(Counter(source for source, _ in train_rows)), flush=True)
    print("Validation:", dict(Counter(source for source, _ in valid_rows)), flush=True)
    image = Recognizer(models / "cyrillic_symbols.npz")
    trajectory = TrajectoryRecognizer(models / "cyrillic_trajectory.npz")
    HybridRecognizer(image, trajectory)
    if image.alphabet != CYRILLIC:
        raise ValueError(f"{models}: для обучения разлиновки нужны кириллические модели")
    geometry = np.array([guide_features(row.strokes, row.guides) for _, row in train_rows])
    validation_geometry = torch.from_numpy(
        np.array([guide_features(row.strokes, row.guides) for _, row in valid_rows])
    )
    targets = np.array([CYRILLIC.index(row.label) for _, row in train_rows])
    counts = Counter(source for source, _ in train_rows)
    shares = {SYNTHETIC: 0.34, CASE_VARIANTS: 0.18, REAL_UJI: 0.32, PENDIGITS: 0.16}
    weights = np.array(
        [shares.get(source, 0.15) / counts[source] for source, _ in train_rows], dtype=np.float32
    )
    weights /= weights.mean()
    print("Вычисляю оценки замороженных моделей.", flush=True)
    train_base = frozen_scores(train_rows, image, trajectory)
    valid_base = frozen_scores(valid_rows, image, trajectory)
    validation = Validation(valid_rows)
    branches, strengths, vectors, corrected = [], [], [], []
    for name, fit, val in zip(("CNN", "GRU"), train_base, valid_base):
        branch = fit_branch(geometry, targets, fit, weights, epochs)
        with torch.no_grad():
            correction = branch(validation_geometry).numpy()
        selected, vector = select_cyrillic_strengths(val, correction, validation)
        branches.append(branch)
        strengths.append(selected)
        vectors.append(vector)
        corrected.append(val + correction * vector)
        print(f"{name} силы (остальные, 0Оо, 3Зз, 4Чч, 6б, знаки, пары регистра): {selected}", flush=True)
        print(
            f"  {validation.summary(validation.hits(val))} → {validation.summary(validation.hits(corrected[-1]))}",
            flush=True,
        )
    baseline = validation.hits(0.5 * (valid_base[0] + valid_base[1]))
    grid = []
    for i in range(11):
        weight = i / 10
        scores = (1 - weight) * corrected[0] + weight * corrected[1]
        grid.append(validation.objective(scores, baseline))
        print(
            f"GRU {weight:.1f} objective={grid[-1]:.5f} {validation.summary(validation.hits(scores))}",
            flush=True,
        )
    weight = int(np.argmax(grid)) / 10
    print(f"Выбран вес GRU {weight:.1f}", flush=True)
    export(output, image, trajectory, branches, strengths, vectors, weight, valid_rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="alphabet", required=True)

    latin = modes.add_parser("latin", help="Fit the Latin CNN guide branch")
    latin.add_argument("uji", type=Path)
    latin.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES / LATIN.guides.name,
        help="Output NPZ (default: artifacts/candidates/guides.npz)",
    )
    latin.add_argument("--symbols-model", type=Path, default=MODEL)
    latin.add_argument("--group-strengths", action="store_true")
    latin.add_argument("--full-train", action="store_true")
    latin.add_argument("--epochs", type=int, default=100)

    cyrillic = modes.add_parser("cyrillic", help="Fit the Cyrillic CNN and GRU guide branches")
    cyrillic.add_argument("--data", type=Path, default=DATA_DIR)
    cyrillic.add_argument("--custom", type=Path, default=CUSTOM_DIR)
    cyrillic.add_argument("--models", type=Path, default=MODELS_DIR, help="Directory with input models")
    cyrillic.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES,
        help="Output directory for both NPZ files (default: artifacts/candidates)",
    )
    cyrillic.add_argument("--epochs", type=int, default=50)

    args = parser.parse_args(argv)
    if args.alphabet == "latin":
        if args.epochs < 1:
            latin.error("--epochs must be positive")
        train_latin(
            args.uji,
            args.output,
            symbols_model=args.symbols_model,
            grouped=args.group_strengths,
            full_train=args.full_train,
            epochs=args.epochs,
        )
    else:
        if args.epochs < 1:
            cyrillic.error("--epochs must be positive")
        train_cyrillic(args.data, args.custom, args.models, args.epochs, output=args.output)


if __name__ == "__main__":
    main()
