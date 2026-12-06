"""Train the combined ASCII classifier on the training writers from UJI and Pendigits."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from alphabets import SYMBOLS
from recognizer import (
    K_STEM_OVERHANG_THRESHOLD,
    MODEL,
    SYMBOL_MIN_SPAN,
    Recognizer,
    k_stem_geometry,
    rasterize,
)
from samples import DEMO
from training.model_export import CANDIDATES, export_archive
from training.split import split_pendigits, split_uji


class Network(nn.Module):
    def __init__(self, classes, channels, features):
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3)
        self.conv2 = nn.Conv2d(channels, 2 * channels, 3)
        self.embed = nn.Linear(2 * channels * 6 * 6, features)
        self.head = nn.Linear(features, classes)

    def convolution_features(self, x):
        x = F.max_pool2d(self.conv1(x).relu(), 2)
        x = F.max_pool2d(self.conv2(x).relu(), 2)
        return x.flatten(1)

    def forward(self, x):
        return self.head(self.embed(self.convolution_features(x)).relu())


def augment(x, coordinate_slant=None):
    n = len(x)
    matrix = torch.rand(n, 2, 3) * 2 - 1
    matrix *= torch.tensor([[0.22, 0.34, 0.10], [0.17, 0.20, 0.10]])
    if coordinate_slant is not None:
        matrix[coordinate_slant, 0, 1] = 0
        matrix[coordinate_slant, 1, 0] = 0
    matrix[:, 0, 0] += 1
    matrix[:, 1, 1] += 1
    grid = F.affine_grid(matrix, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    thickness = torch.rand(n, 1, 1, 1) - 0.45
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    return x + thickness.clamp(min=0) * (thick - x) + (-thickness).clamp(min=0) * (thin - x)


def slanted_image(strokes, slope):
    # Shear all strokes together before fitting the bounding box to the raster.
    drawing = [[(x + slope * y, y) for x, y in stroke] for stroke in strokes]
    return rasterize(drawing, min_span=SYMBOL_MIN_SPAN)


def uji_training_data(rows, *, filter_k_overhang=False):
    examples = []
    for _, label, strokes in rows:
        if filter_k_overhang and label == "k":
            geometry = k_stem_geometry(strokes)
            if geometry is not None and geometry[2] <= K_STEM_OVERHANG_THRESHOLD:
                continue
        examples.append((label, strokes))
    return examples


def _prepare_corpus(uji_fit, pen_fit, *, filter_k_overhang):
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


def _export_weights(output, checkpoint):
    weights = {key: tensor.detach().cpu().numpy() for key, tensor in checkpoint.items()}
    export_archive(output, Recognizer, **weights, labels=list(SYMBOLS))


def train(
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
    x, slanted, y, synthetic_start, fixed_count = _prepare_corpus(
        uji_fit, pen_fit, filter_k_overhang=filter_k_overhang
    )
    model = Network(classes=len(SYMBOLS), channels=24, features=160)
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
    _export_weights(output, checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pendigits", type=Path)
    parser.add_argument("uji", type=Path)
    parser.add_argument(
        "--filter-k-overhang",
        action="store_true",
        help="Omit UJI training k drawings with at most 4%% stem overhang",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=CANDIDATES / MODEL.name,
        help="Output NPZ (default: artifacts/candidates/symbols.npz)",
    )
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--pen-per-epoch", type=int, default=1200)
    parser.add_argument("--synthetic-i", type=int, choices=range(121), metavar="0–120", default=120)
    parser.add_argument("--single-slant", action="store_true", help="Use one shear and 18%% clean rasters")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--full-train", action="store_true", help="Fit all training writers and export the final epoch"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.pen_per_epoch < 0:
        parser.error("Expected positive --epochs and --threads, and nonnegative --pen-per-epoch")
    train(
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
