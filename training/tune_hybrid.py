"""Select fusion weights on held-out writers for free and guided input."""

import argparse
from collections import Counter
from pathlib import Path

from alphabets import LATIN_GROUPS, SYMBOLS, WRITING_GUIDES
from hybrid import HybridRecognizer, combine
from recognizer import MODEL as SYMBOLS_MODEL
from recognizer import Recognizer, recognize_answers
from training.benchmark_handwriting import Results, print_results
from training.split import split_pendigits, split_uji
from trajectory import MODEL as TRAJECTORY_MODEL
from trajectory import TrajectoryRecognizer


def tune(
    archive,
    *,
    symbols_model=SYMBOLS_MODEL,
    trajectory_model=TRAJECTORY_MODEL,
    guide_model=None,
    pendigits_archive=None,
):
    _, validation = split_uji(archive)
    image = Recognizer(symbols_model, guide_path=guide_model)
    trajectory = TrajectoryRecognizer(trajectory_model)
    HybridRecognizer(image, trajectory)
    uji = [(label, strokes) for _, label, strokes in validation if label in SYMBOLS]
    pen = []
    if pendigits_archive is not None:
        _, validation = split_pendigits(pendigits_archive)
        pen = [(str(label), strokes) for _, label, strokes in validation]
    weights = [i / 10 for i in range(11)]
    selected = {}
    modes = (("free", None, uji + pen), ("guided", WRITING_GUIDES, uji))
    print("Критерий подбора — macro recall точного класса, при равенстве — число верных ответов.")
    print(
        "Перебор смешивает вероятности CNN и GRU в полном алфавите напрямую. "
        "Защита мелких цифр и обработка показанного ответа применяются в отчёте по группам окна."
    )
    for mode, guides, rows in modes:
        counts = {weight: Counter() for weight in weights}
        support = Counter(label for label, _ in rows)
        for label, strokes in rows:
            a = image.predict_probabilities(strokes, guides=guides)
            b = trajectory.predict_probabilities(strokes, guides=guides)
            for weight in weights:
                probs = combine(a, b, weight)
                counts[weight][label] += max(probs, key=probs.get) == label
        metrics = {
            weight: (sum(hits[label] / n for label, n in support.items()) / len(support), sum(hits.values()))
            for weight, hits in counts.items()
        }
        selected[mode] = max(weights, key=metrics.get)
        for weight, (macro, hits) in metrics.items():
            print(f"{mode} trajectory={weight:.1f} macro={macro:.6f} correct={hits}/{len(rows)}")
        print(f"Selected {mode}: {selected[mode]:.1f}", flush=True)

    hybrid = HybridRecognizer(
        image, trajectory, free_weight=selected["free"], guided_weight=selected["guided"]
    )
    result = Results()
    for mode, guides, rows in modes:
        source = "UJI + Pendigits" if mode == "free" and pen else "UJI"
        line_mode = "без линий" if guides is None else "с линиями"
        for truth, strokes in rows:
            for group, alphabet in LATIN_GROUPS.items():
                if truth in alphabet:
                    _, ranked = recognize_answers(hybrid, strokes, alphabet, guides=guides)
                    result.record((source, "Гибрид", line_mode, group), truth, ranked[0][0])
    print("\nГруппы окна при выбранных весах на валидации")
    print_results(result)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL)
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL)
    parser.add_argument("--guide-model", type=Path)
    parser.add_argument("--pendigits", type=Path)
    args = parser.parse_args()
    tune(
        args.archive,
        symbols_model=args.symbols_model,
        trajectory_model=args.trajectory_model,
        guide_model=args.guide_model,
        pendigits_archive=args.pendigits,
    )
