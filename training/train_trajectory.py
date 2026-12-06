"""Fit the trajectory GRU and its separate positional correction on CPU."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from alphabets import SYMBOLS, WRITING_GUIDES
from recognizer import SYMBOL_MIN_SPAN, guide_features
from training.model_export import CANDIDATES, export_archive
from training.split import split_pendigits, split_uji
from training.train_guides import scale_output
from trajectory import MODEL, STEP, TrajectoryRecognizer, trajectory_features


class Network(nn.Module):
    def __init__(self, classes=len(SYMBOLS)):
        super().__init__()
        self.gru = nn.GRU(5, 64, batch_first=True)
        self.head = nn.Linear(64, classes)

    def features(self, sequences):
        padded = pad_sequence(sequences, batch_first=True)
        states, _ = self.gru(padded)
        return states[range(len(sequences)), [len(s) - 1 for s in sequences]]

    def forward(self, sequences):
        return self.head(self.features(sequences))


def _prepare_corpus(uji_fit, uji_val, pen_fit, pen_val):
    rows = [row for row in uji_fit if row[1] in SYMBOLS]
    fit = list(range(len(rows)))
    rows.extend(row for row in uji_val if row[1] in SYMBOLS)
    geometry = torch.tensor(np.stack([guide_features(s, WRITING_GUIDES) for _, _, s in rows]))
    pen_start = len(rows)
    valid = list(range(len(fit), pen_start))
    rows.extend((w, str(label), s) for w, label, s in pen_fit)
    pen_end = len(rows)
    rows.extend((w, str(label), s) for w, label, s in pen_val)
    sequences = [torch.from_numpy(trajectory_features(s)) for _, _, s in rows]
    labels = torch.tensor([SYMBOLS.index(label) for _, label, _ in rows])
    return sequences, labels, geometry, fit, valid, pen_start, pen_end


def _export_weights(output, checkpoint, guide, strength, validate, *, full_train):
    weights = {k: v.numpy() for k, v in checkpoint.items()}
    weights.update({"guide." + k: v.numpy() for k, v in guide.state_dict().items()})
    if full_train:
        weights["guide.2.weight"], weights["guide.2.bias"] = scale_output(
            weights["guide.2.weight"], weights["guide.2.bias"], list(SYMBOLS), (1.0, 0.0, 1.0)
        )
    export_archive(
        output,
        validate,
        **weights,
        strength=np.float32(strength),
        labels=list(SYMBOLS),
        min_span=SYMBOL_MIN_SPAN,
        step=STEP,
    )


def train(pen_archive, uji_archive, output, *, epochs=48, full_train=False):
    torch.manual_seed(189)
    torch.set_num_threads(2)
    rng = np.random.default_rng(189)
    uji_fit, uji_val = split_uji(uji_archive, full_train=full_train)
    pen_fit, pen_val = split_pendigits(pen_archive, full_train=full_train)
    if full_train:
        print(
            f"Full training writers: UJI={len({w for w, _, _ in uji_fit})} "
            f"Pendigits={len({w for w, _, _ in pen_fit})}",
            flush=True,
        )
    sequences, labels, geometry, fit, valid, pen_start, pen_end = _prepare_corpus(
        uji_fit, uji_val, pen_fit, pen_val
    )
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.CrossEntropyLoss()

    @torch.no_grad()
    def predict(indices):
        return torch.cat(
            [model([sequences[i] for i in indices[j : j + 128]]) for j in range(0, len(indices), 128)]
        )

    best = -1
    for epoch in range(epochs):
        if epoch in (32, 42):
            optimizer.param_groups[0]["lr"] *= 0.4
        pen = rng.choice(np.arange(pen_start, pen_end), min(1200, pen_end - pen_start), replace=False)
        order = rng.permutation(np.r_[fit, pen])
        # Group similar lengths within random pools to limit padding.
        for pool in np.array_split(order, 6):
            ordered = sorted(pool, key=lambda i: len(sequences[i]))
            for start in range(0, len(ordered), 96):
                batch = ordered[start : start + 96]
                optimizer.zero_grad()
                loss_fn(model([sequences[i] for i in batch]), labels[batch]).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
        if full_train:
            if (epoch + 1) % 4 == 0:
                print(f"Epoch {epoch + 1}/{epochs}", flush=True)
            continue
        count = (predict(valid).argmax(1) == labels[valid]).sum().item()
        if count > best:
            best, best_epoch, checkpoint = count, epoch + 1, deepcopy(model.state_dict())
        if (epoch + 1) % 4 == 0:
            print(f"Epoch {epoch + 1}: {count}/{len(valid)}", flush=True)

    if full_train:
        checkpoint = model.state_dict()
    else:
        model.load_state_dict(checkpoint)
    base = predict(list(range(pen_start)))
    guide = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, len(SYMBOLS)))
    nn.init.zeros_(guide[2].weight)
    nn.init.zeros_(guide[2].bias)
    optimizer = torch.optim.AdamW(guide.parameters(), lr=0.004)
    for _ in range(100):
        for batch in np.array_split(rng.permutation(fit), 39):
            correction = guide(geometry[batch])
            loss = loss_fn(base[batch] + correction, labels[batch]) + 0.001 * correction.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    strength = 1.0
    if not full_train:
        with torch.no_grad():
            delta = guide(geometry[valid])
            strength = max(
                (0, 0.25, 0.5, 1),
                key=lambda k: ((base[valid] + k * delta).argmax(1) == labels[valid]).sum().item(),
            )

    def validate_export(candidate):
        exported = TrajectoryRecognizer(candidate)
        for i in fit[:13] if full_train else valid[::13]:
            np.testing.assert_allclose(
                exported.scores(sequences[i].numpy()), base[i].numpy(), rtol=2e-4, atol=2e-4
            )

    _export_weights(output, checkpoint, guide, strength, validate_export, full_train=full_train)
    if full_train:
        print(f"Final epoch {epochs}, 100 guide epochs, strengths (1.0, 0.0, 1.0)", flush=True)
        return
    print(f"Best epoch {best_epoch}, validation {best}/{len(valid)}, guide strength {strength}")
    print("UJI validation writers:", sorted({w for w, _, _ in uji_val}))
    pen_indices = list(range(pen_end, len(sequences)))
    pen_correct = (predict(pen_indices).argmax(1) == labels[pen_indices]).sum().item()
    print(f"Pendigits validation: {pen_correct}/{len(pen_indices)}", sorted({w for w, _, _ in pen_val}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pendigits", type=Path)
    parser.add_argument("uji", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES / MODEL.name,
        help="Output NPZ (default: artifacts/candidates/trajectory.npz)",
    )
    parser.add_argument("--full-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=48)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.pendigits, args.uji, args.output, full_train=args.full_train, epochs=args.epochs)
