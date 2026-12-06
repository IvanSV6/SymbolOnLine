"""Select fusion weights on held-out writers for free and guided input."""
import argparse
from collections import Counter
from pathlib import Path

from hybrid import HybridRecognizer, combine
from recognizer import MODEL as SYMBOLS_MODEL, SYMBOLS, WRITING_GUIDES, Recognizer, load_guide_weights
from training.split import split_pendigits, split_uji
from trajectory import MODEL as TRAJECTORY_MODEL, TrajectoryRecognizer


def tune(archive, *, symbols_model=SYMBOLS_MODEL, trajectory_model=TRAJECTORY_MODEL,
         guide_model=None, pendigits_archive=None):
    _, validation = split_uji(archive)
    image, trajectory = Recognizer(symbols_model), TrajectoryRecognizer(trajectory_model)
    HybridRecognizer(image, trajectory)
    if guide_model is not None:
        image.guide_weights = load_guide_weights(guide_model, image.alphabet)
    uji = [(label, strokes) for _, label, strokes in validation if label in SYMBOLS]
    pen = []
    if pendigits_archive is not None:
        _, validation = split_pendigits(pendigits_archive)
        pen = [(str(label), strokes) for _, label, strokes in validation]
    weights = [i / 10 for i in range(11)]
    selected = {}
    for mode, guides, rows in (("free", None, uji + pen), ("guided", WRITING_GUIDES, uji)):
        counts = {weight: Counter() for weight in weights}
        support = Counter(label for label, _ in rows)
        for label, strokes in rows:
            a = image.predict_probabilities(strokes, guides=guides)
            b = trajectory.predict_probabilities(strokes, guides=guides)
            for weight in weights:
                probs = combine(a, b, weight)
                counts[weight][label] += max(probs, key=probs.get) == label
        metrics = {weight: (sum(hits[label] / n for label, n in support.items()) / len(support),
                            sum(hits.values()))
                   for weight, hits in counts.items()}
        selected[mode] = max(weights, key=metrics.get)
        for weight, (macro, hits) in metrics.items():
            print(f"{mode} trajectory={weight:.1f} macro={macro:.6f} correct={hits}/{len(rows)}")
        print(f"Selected {mode}: {selected[mode]:.1f}", flush=True)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL)
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL)
    parser.add_argument("--guide-model", type=Path)
    parser.add_argument("--pendigits", type=Path)
    args = parser.parse_args()
    tune(args.archive, symbols_model=args.symbols_model, trajectory_model=args.trajectory_model,
         guide_model=args.guide_model, pendigits_archive=args.pendigits)
