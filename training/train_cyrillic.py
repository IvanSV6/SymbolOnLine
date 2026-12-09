"""Train either Cyrillic shape classifier and select its checkpoint on validation macro recall."""

import argparse
from dataclasses import replace
from pathlib import Path
from string import digits

import numpy as np
import torch
from torch.nn import functional as F

from recognizer import SYMBOL_MIN_SPAN, Recognizer, rasterize
from training.cyrillic_data import CLASSES, CUSTOM_DIR, DATA_DIR
from training.cyrillic_guides import load_partitions
from training.model_export import CANDIDATES, export_archive
from training.networks import CNN, GRU
from training.train_symbols import augment
from trajectory import TrajectoryRecognizer, trajectory_features

STEP = 1 / 16


def batches(order, inputs, recurrent):
    for start in range(0, len(order), 1024):
        pool = order[start : start + 1024]
        if recurrent:
            pool = sorted(pool, key=lambda i: len(inputs[i]))
        for offset in range(0, len(pool), 96):
            yield pool[offset : offset + 96]


def train(kind, epochs, threads, *, output=None, data=DATA_DIR, custom=CUSTOM_DIR):
    partitions, mouse = load_partitions(data, custom)
    if not partitions["train"] or not partitions["val"]:
        raise ValueError(f"{data}: для обучения нужны непустые train.jsonl и val.jsonl")
    if output is None:
        output = CANDIDATES / f"cyrillic_{kind}.npz"
    torch.manual_seed(189)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(189)
    base = partitions["train"]
    # Teach both scales of digit inference, keeping the variants in the training split.
    for digit in digits:
        examples = [row for row in base if row.label == digit]
        for i in rng.choice(len(examples), min(len(examples), 32), replace=False):
            row = examples[i]
            scale = rng.uniform(8, 55) / np.ptp(np.concatenate(row.strokes), axis=0).max()
            base.append(
                replace(
                    row, strokes=[np.asarray(path) * scale for path in row.strokes], source="scaled-digit"
                )
            )
    fit = base + mouse["train"]
    rows = fit + partitions["val"]
    recurrent = kind == "trajectory"
    if recurrent:
        model = GRU(classes=len(CLASSES))
        inputs = [torch.from_numpy(trajectory_features(r.strokes, step=STEP)) for r in rows]
    else:
        model = CNN(len(CLASSES), channels=24, features=160)
        inputs = torch.from_numpy(np.stack([rasterize(r.strokes, min_span=SYMBOL_MIN_SPAN) for r in rows]))[
            :, None
        ]
    labels = torch.tensor([CLASSES.index(r.label) for r in rows])
    fixed = [i for i, r in enumerate(base) if r.source != "pendigits"]
    fixed += list(range(len(base), len(fit))) * 8
    pen = [[i for i, r in enumerate(base) if r.source == "pendigits" and r.label == d] for d in digits]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003 if recurrent else 0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    valid = np.arange(len(fit), len(rows))
    counts = labels[valid].bincount(minlength=len(CLASSES))
    best = -1
    for epoch in range(1, epochs + 1):
        rotating = [rng.choice(group, min(80, len(group)), replace=False) for group in pen if group]
        order = rng.permutation(np.concatenate([fixed, *rotating]))
        model.train()
        for batch in batches(order, inputs, recurrent):
            x = [inputs[i] for i in batch] if recurrent else augment(inputs[batch])
            optimizer.zero_grad()
            F.cross_entropy(model(x), labels[batch]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        schedule.step()
        model.eval()
        hits = torch.zeros_like(counts)
        with torch.no_grad():
            for batch in batches(valid, inputs, recurrent):
                x = [inputs[i] for i in batch] if recurrent else inputs[batch]
                y = labels[batch]
                hits += y[model(x).argmax(1) == y].bincount(minlength=len(CLASSES))
        macro = (hits[counts > 0] / counts[counts > 0]).mean().item()
        print(f"{kind} epoch={epoch} val_macro_recall={macro:.5f}", flush=True)
        if macro > best:
            best = macro
            weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            if recurrent:
                weights["guided_weight"] = np.float64(0.4)
            validate = TrajectoryRecognizer if recurrent else Recognizer
            export_archive(
                output,
                validate,
                **weights,
                labels=list(CLASSES),
                epoch=epoch,
                val_macro_recall=macro,
                min_span=SYMBOL_MIN_SPAN,
                step=STEP,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("symbols", "trajectory"))
    parser.add_argument(
        "--data", type=Path, default=DATA_DIR, help="Directory with train/val/test JSONL files"
    )
    parser.add_argument(
        "--custom", type=Path, default=CUSTOM_DIR, help="Directory with collector JSONL files"
    )
    parser.add_argument(
        "--output", type=Path, help="Output NPZ (default: artifacts/candidates/cyrillic_<kind>.npz)"
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("epochs and threads must be positive")
    train(args.kind, args.epochs, args.threads, output=args.output, data=args.data, custom=args.custom)
