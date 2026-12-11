"""Train the Latin CNN and trajectory GRU on the UJI and Pendigits training writers."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from alphabets import SYMBOLS, WRITING_GUIDES
from recognizer import MODEL as SYMBOLS_MODEL
from recognizer import SYMBOL_MIN_SPAN, Recognizer, guide_features, rasterize
from samples import DEMO
from training.corpora import split_pendigits, split_uji
from training.model_export import CANDIDATES, export_archive
from training.networks import CNN, GRU, augment
from training.train_guides import scale_output
from trajectory import MODEL as TRAJECTORY_MODEL
from trajectory import STEP, TrajectoryRecognizer, trajectory_features


def stem_overhang(strokes):
    """Relative height of the upper arm for the optional UJI training filter."""
    points = np.array([point for stroke in strokes for point in stroke], dtype=float)
    if points.size:
        x, y = (points - points.min(axis=0)).T
        width, height = x.max(), y.max()
        if width and height:
            return (y[x >= 0.6 * width].min() - y[x <= 0.3 * width].min()) / height
    return None


def slanted_image(strokes, slope):
    # Shear all strokes together before fitting the bounding box to the raster.
    drawing = [[(x + slope * y, y) for x, y in stroke] for stroke in strokes]
    return rasterize(drawing, min_span=SYMBOL_MIN_SPAN)


def uji_training_data(rows, *, filter_k_overhang=False):
    examples = []
    for _, label, strokes in rows:
        if filter_k_overhang and label == "k":
            overhang = stem_overhang(strokes)
            if overhang is not None and overhang <= 0.04:
                continue
        examples.append((label, strokes))
    return examples


def _prepare_symbols_corpus(uji_fit, pen_fit, *, filter_k_overhang):
    data = uji_training_data(uji_fit, filter_k_overhang=filter_k_overhang)
    print(
        f"UJI trn: {len(data)} samples, {sum(label == 'K' for label, _ in data)} K, "
        f"{sum(label == 'k' for label, _ in data)} k",
        flush=True,
    )
    # A mouse tap makes an exact dot. Add printed i variants with a straight stem
    # to complement the hooked, handwritten stems common in the tablet data.
    rng = np.random.default_rng(189)
    synthetic_start = len(data)
    for _ in range(120):
        height = rng.uniform(35, 95)
        lean = rng.uniform(-0.12, 0.12) * height
        dot = (rng.uniform(-0.08, 0.08) * height, -height * rng.uniform(0.18, 0.65))
        data.append(("i", [[dot], [(0, 0), (lean, height)]]))
    for label, variants in DEMO.items():
        for strokes in variants:
            # DEMO coordinates use a 10-unit em square.
            drawing = [[(10 * x, 10 * y) for x, y in path] for path in strokes]
            data.extend([(label, drawing)] * 5)
    fixed_count = len(data)
    data.extend((str(label), strokes) for _, label, strokes in pen_fit)
    images = np.stack([rasterize(s, min_span=SYMBOL_MIN_SPAN) for _, s in data])
    x = torch.from_numpy(images)[:, None]
    slanted = torch.from_numpy(
        np.stack(
            [[slanted_image(s, direction * rng.uniform(0.35, 1.0)) for _, s in data] for direction in (-1, 1)]
        )
    )[:, :, None]
    y = torch.tensor([SYMBOLS.index(label) for label, _ in data])
    return x, slanted, y, synthetic_start, fixed_count


def _export_symbols_weights(output, checkpoint):
    weights = {key: tensor.detach().cpu().numpy() for key, tensor in checkpoint.items()}
    export_archive(output, Recognizer, **weights, labels=list(SYMBOLS))


def train_symbols(
    pen_archive,
    uji_archive,
    output,
    *,
    filter_k_overhang=False,
    epochs=48,
    pen_per_epoch=1200,
    synthetic_i=120,
    single_slant=False,
    threads=4,
    full_train=False,
):
    torch.manual_seed(189)
    torch.set_num_threads(threads)
    uji_fit, uji_val = split_uji(uji_archive, full_train=full_train)
    pen_fit, pen_val = split_pendigits(pen_archive, full_train=full_train)
    if full_train and filter_k_overhang:
        raise ValueError("--full-train cannot be combined with --filter-k-overhang")
    x, slanted, y, synthetic_start, fixed_count = _prepare_symbols_corpus(
        uji_fit, pen_fit, filter_k_overhang=filter_k_overhang
    )
    model = CNN(classes=len(SYMBOLS), channels=24, features=160)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule_epochs = max(48, epochs) if full_train else epochs
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, schedule_epochs, eta_min=0.00015)
    validation = [(label, s) for _, label, s in uji_val]
    validation.extend((str(label), s) for _, label, s in pen_val)
    best = (-1, -1)
    if full_train:
        print(
            f"Full training writers: UJI={len({w for w, _, _ in uji_fit})} "
            f"Pendigits={len({w for w, _, _ in pen_fit})}",
            flush=True,
        )
    else:
        val_images = torch.from_numpy(
            np.stack([rasterize(s, min_span=SYMBOL_MIN_SPAN) for _, s in validation])
        )[:, None]
        val_labels = torch.tensor([SYMBOLS.index(label) for label, _ in validation])
        class_counts = val_labels.bincount(minlength=len(SYMBOLS))
        print(f"Validation writers UJI: {sorted({w for w, _, _ in uji_val})}", flush=True)
        print(f"Validation writers Pendigits: {sorted({w for w, _, _ in pen_val})}", flush=True)
    fixed_indices = torch.arange(fixed_count)
    fixed_indices = fixed_indices[
        (fixed_indices < synthetic_start + synthetic_i) | (fixed_indices >= synthetic_start + 120)
    ]
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        # Rotate the extra digit examples so they do not swamp the letter and mark classes.
        pen = torch.randperm(len(y) - fixed_count)[:pen_per_epoch] + fixed_count
        indices = torch.cat((fixed_indices, pen))
        # Keep every original example and add one slanted example per two originals.
        extra = indices[torch.randperm(len(indices))[: len(indices) // 2]]
        directions = torch.randint(2, (len(extra),))
        epoch_images = torch.cat((x[indices], slanted[directions, extra]))
        epoch_labels = torch.cat((y[indices], y[extra]))
        if single_slant:
            clean = torch.zeros(len(epoch_labels), dtype=torch.bool)
            # Clean rasters come from the originals, not the pre-slanted copies.
            clean[torch.randperm(len(indices))[: int(0.18 * len(epoch_labels))]] = True
        for batch in torch.randperm(len(epoch_labels)).split(128):
            optimizer.zero_grad()
            batch_images = epoch_images[batch]
            if single_slant:
                distorted = ~clean[batch]
                batch_images[distorted] = augment(batch_images[distorted], batch[distorted] >= len(indices))
            else:
                batch_images = augment(batch_images)
            loss = F.cross_entropy(model(batch_images), epoch_labels[batch])
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch)
        schedule.step()
        if full_train:
            print(f"Epoch {epoch + 1}/{epochs} train_loss={train_loss / len(epoch_labels):.4f}", flush=True)
            continue
        model.eval()
        with torch.no_grad():
            predicted = torch.cat([model(batch).argmax(1) for batch in val_images.split(128)])
            correct = predicted == val_labels
            hits = val_labels[correct].bincount(minlength=len(SYMBOLS))
            present = class_counts > 0
            macro = (hits[present] / class_counts[present]).mean().item()
            accuracy = correct.float().mean().item()
            uji_acc = correct[: len(uji_val)].float().mean().item()
            pen_acc = correct[len(uji_val) :].float().mean().item()
        if (macro, accuracy) > best:
            best = macro, accuracy
            best_epoch = epoch + 1
            checkpoint = deepcopy(model.state_dict())
        print(
            f"Epoch {epoch + 1}/{epochs} train_loss={train_loss / len(epoch_labels):.4f} "
            f"val_acc={accuracy:.4f} val_macro_recall={macro:.4f} "
            f"val_uji_acc={uji_acc:.4f} val_pendigits_acc={pen_acc:.4f}",
            flush=True,
        )
    if full_train:
        checkpoint = model.state_dict()
        print(f"Final epoch {epochs}", flush=True)
    else:
        print(f"Best epoch {best_epoch}, val_macro_recall={best[0]:.4f}", flush=True)
    _export_symbols_weights(output, checkpoint)


def _prepare_trajectory_corpus(uji_fit, uji_val, pen_fit, pen_val):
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


def _export_trajectory_weights(output, checkpoint, guide, strength, validate, *, full_train):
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
        guided_weight=np.float64(0.4),
        labels=list(SYMBOLS),
        min_span=SYMBOL_MIN_SPAN,
        step=STEP,
    )


def train_trajectory(pen_archive, uji_archive, output, *, epochs=48, full_train=False):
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
    sequences, labels, geometry, fit, valid, pen_start, pen_end = _prepare_trajectory_corpus(
        uji_fit, uji_val, pen_fit, pen_val
    )
    model = GRU(len(SYMBOLS))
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

    _export_trajectory_weights(output, checkpoint, guide, strength, validate_export, full_train=full_train)
    if full_train:
        print(f"Final epoch {epochs}, 100 guide epochs, strengths (1.0, 0.0, 1.0)", flush=True)
        return
    print(f"Best epoch {best_epoch}, validation {best}/{len(valid)}, guide strength {strength}")
    print("UJI validation writers:", sorted({w for w, _, _ in uji_val}))
    pen_indices = list(range(pen_end, len(sequences)))
    pen_correct = (predict(pen_indices).argmax(1) == labels[pen_indices]).sum().item()
    print(f"Pendigits validation: {pen_correct}/{len(pen_indices)}", sorted({w for w, _, _ in pen_val}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="kind", required=True)

    symbols = modes.add_parser("symbols", help="Train the raster CNN")
    symbols.add_argument("pendigits", type=Path)
    symbols.add_argument("uji", type=Path)
    symbols.add_argument(
        "--filter-k-overhang",
        action="store_true",
        help="Omit UJI training k drawings with at most 4%% stem overhang",
    )
    symbols.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES / SYMBOLS_MODEL.name,
        help="Output NPZ (default: artifacts/candidates/symbols.npz)",
    )
    symbols.add_argument("--epochs", type=int, default=48)
    symbols.add_argument("--pen-per-epoch", type=int, default=1200)
    symbols.add_argument("--synthetic-i", type=int, choices=range(121), metavar="0–120", default=120)
    symbols.add_argument("--single-slant", action="store_true", help="Use one shear and 18%% clean rasters")
    symbols.add_argument("--threads", type=int, default=4)
    symbols.add_argument(
        "--full-train", action="store_true", help="Fit all training writers and export the final epoch"
    )

    trajectory = modes.add_parser("trajectory", help="Train the trajectory GRU")
    trajectory.add_argument("pendigits", type=Path)
    trajectory.add_argument("uji", type=Path)
    trajectory.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES / TRAJECTORY_MODEL.name,
        help="Output NPZ (default: artifacts/candidates/trajectory.npz)",
    )
    trajectory.add_argument("--full-train", action="store_true")
    trajectory.add_argument("--epochs", type=int, default=48)

    args = parser.parse_args(argv)
    if args.kind == "symbols":
        if args.epochs < 1 or args.threads < 1 or args.pen_per_epoch < 0:
            symbols.error("Expected positive --epochs and --threads, and nonnegative --pen-per-epoch")
        train_symbols(
            args.pendigits,
            args.uji,
            args.output,
            filter_k_overhang=args.filter_k_overhang,
            epochs=args.epochs,
            pen_per_epoch=args.pen_per_epoch,
            synthetic_i=args.synthetic_i,
            single_slant=args.single_slant,
            threads=args.threads,
            full_train=args.full_train,
        )
    else:
        if args.epochs < 1:
            trajectory.error("--epochs must be positive")
        train_trajectory(args.pendigits, args.uji, args.output, full_train=args.full_train, epochs=args.epochs)


if __name__ == "__main__":
    main()
