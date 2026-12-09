"""Fit a positional logit correction on 32 UJI writers and select its strength on eight others."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from alphabets import LATIN, SYMBOLS, WRITING_GUIDES
from recognizer import (
    MODEL,
    SYMBOL_MIN_SPAN,
    Recognizer,
    guide_features,
    load_guide_weights,
    rasterize,
)
from training.model_export import CANDIDATES, export_archive
from training.split import split_uji


def scale_output(weights, bias, labels, strengths):
    other, round_symbols, punctuation = strengths
    scale = np.full(len(labels), other, dtype=np.float32)
    scale[np.isin(labels, list("0Oo"))] = round_symbols
    scale[np.isin(labels, [",", "'"])] = punctuation
    return weights * scale[:, None], bias * scale


def fixed_strengths(weights, labels, strengths):
    output, bias = scale_output(weights["output.weight"], weights["output.bias"], labels, strengths)
    return {**weights, "strength": np.float32(1), "output.weight": output, "output.bias": bias}


def select_strengths(model, weights, validation, *, grouped=False):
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


def train(archive: Path, output: Path, *, symbols_model=MODEL, grouped=False, full_train=False, epochs=100):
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
        weights, strengths = select_strengths(model, weights, validation, grouped=grouped)
        print("Validation writers:", sorted({writer for writer, _, _ in held_out}))
    export_archive(output, lambda candidate: load_guide_weights(candidate, SYMBOLS), **weights, labels=labels)
    print("Selected (other, 0/O/o, apostrophe/comma):", strengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uji", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES / LATIN.guides.name,
        help="Output NPZ (default: artifacts/candidates/guides.npz)",
    )
    parser.add_argument("--symbols-model", type=Path, default=MODEL)
    parser.add_argument("--group-strengths", action="store_true")
    parser.add_argument("--full-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(
        args.uji,
        args.output,
        symbols_model=args.symbols_model,
        grouped=args.group_strengths,
        full_train=args.full_train,
        epochs=args.epochs,
    )
