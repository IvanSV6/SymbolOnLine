"""Compare all three recognizers on 5,000 original held-out pen samples."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from string import digits
from subprocess import CalledProcessError
from zipfile import BadZipFile

import numpy as np

from alphabets import GROUPS, LATIN_GROUPS, SYMBOLS, WRITING_GUIDES
from hybrid import FREE_TRAJECTORY_WEIGHT, GUIDED_TRAJECTORY_WEIGHT, HybridRecognizer
from recognizer import MODEL as SYMBOLS_MODEL
from recognizer import Recognizer, rank_answers, recognize_answers
from training import pendigits, uji
from training.benchmark_metrics import accuracy_and_macro
from trajectory import MODEL as TRAJECTORY_MODEL
from trajectory import TrajectoryRecognizer

LABEL_INDEX = {label: index for index, label in enumerate(SYMBOLS)}
RESTRICTED = {label: (name, group) for name, group in GROUPS.items() if group != SYMBOLS for label in group}


def load_samples(uji_archive, pendigits_archive):
    uji_samples = [(label, strokes) for label, strokes in uji.records(uji_archive, "tst") if label in SYMBOLS]
    if Counter(label for label, _ in uji_samples) != dict.fromkeys(SYMBOLS, 40):
        raise ValueError("Expected 40 UJI test records for each of the 78 symbols.")

    by_digit = defaultdict(list)
    for _, label, strokes in pendigits.canvas_records(pendigits_archive, "tes"):
        by_digit[str(label)].append(strokes)
    if any(len(by_digit[digit]) < 188 for digit in digits):
        raise ValueError("Expected at least 188 Pendigits test records per digit.")
    rng = Random(189)
    digit_samples = []
    for digit in digits:
        for strokes in rng.sample(by_digit[digit], 188):
            digit_samples.append((digit, strokes))
    return {"UJI": uji_samples, "Pendigits": digit_samples}


class Results:
    def __init__(self):
        self.matrices = defaultdict(lambda: np.zeros((len(SYMBOLS), len(SYMBOLS)), dtype=int))
        self.confusions = defaultdict(Counter)

    def record(self, key, truth, answer):
        # A double answer is correct if either alias matches. For an error,
        # keep the displayed pair in the report and use its first label in the matrix.
        predicted = truth if truth in answer else answer[0]
        self.matrices[key][LABEL_INDEX[truth], LABEL_INDEX[predicted]] += 1
        if truth not in answer:
            self.confusions[key][truth, "/".join(answer)] += 1

    def aggregate(self, key, sources):
        self.matrices[key] = sum(self.matrices[source] for source in sources)
        for source in sources:
            self.confusions[key].update(self.confusions[source])


def make_models(
    *,
    symbols_model=SYMBOLS_MODEL,
    trajectory_model=TRAJECTORY_MODEL,
    guide_model=None,
    free_weight=FREE_TRAJECTORY_WEIGHT,
    guided_weight=GUIDED_TRAJECTORY_WEIGHT,
    protect_small_digits=True,
):
    image = Recognizer(symbols_model, guide_path=guide_model)
    trajectory = TrajectoryRecognizer(trajectory_model)
    hybrid = HybridRecognizer(
        image,
        trajectory,
        free_weight=free_weight,
        guided_weight=guided_weight,
        protect_small_digits=protect_small_digits,
    )
    return [("Изображение", image), ("Траектория", trajectory), ("Гибрид", hybrid)]


def benchmark(
    samples,
    *,
    symbols_model=SYMBOLS_MODEL,
    trajectory_model=TRAJECTORY_MODEL,
    compare_free_heads=False,
    models=None,
):
    if models is None:
        models = make_models(symbols_model=symbols_model, trajectory_model=trajectory_model)
    if compare_free_heads and not all(model.has_free_head for _, model in models):
        raise ValueError("Both model archives must contain trained free-writing heads.")
    result = Results()
    scopes = ["Точный", "Как в окне", *[name for name, group in GROUPS.items() if group != SYMBOLS]]
    if compare_free_heads:
        scopes.append("Суммирование")
    scopes.extend(("Все символы", "Буквы"))
    for name, model in models:
        for guides, mode in ((None, "без линий"), (WRITING_GUIDES, "с линиями")):
            for source, rows in samples.items():
                source_mode = "с имитацией линий" if guides and source == "Pendigits" else mode
                for truth, strokes in rows:
                    raw = model.predict_probabilities(strokes, guides=guides)
                    result.record((source, name, source_mode, "Точный"), truth, (max(raw, key=raw.get),))
                    _, ranked = recognize_answers(model, strokes, SYMBOLS, guides=guides)
                    answer = ranked[0][0]
                    result.record((source, name, source_mode, "Как в окне"), truth, answer)
                    group_name, group = RESTRICTED[truth]
                    _, restricted = recognize_answers(model, strokes, group, guides=guides)
                    result.record((source, name, source_mode, group_name), truth, restricted[0][0])
                    if compare_free_heads:
                        result.record(
                            (source, name, source_mode, "Суммирование"),
                            truth,
                            rank_answers(raw, guides=guides)[0][0],
                        )
                    result.record((source, name, source_mode, "Все символы"), truth, answer)
                    if truth in LATIN_GROUPS["Буквы"]:
                        _, letters = recognize_answers(model, strokes, LATIN_GROUPS["Буквы"], guides=guides)
                        result.record((source, name, source_mode, "Буквы"), truth, letters[0][0])
            if len(samples) > 1:
                for scope in scopes:
                    keys = [
                        (
                            source,
                            name,
                            "с имитацией линий" if guides and source == "Pendigits" else mode,
                            scope,
                        )
                        for source in samples
                    ]
                    result.aggregate(
                        ("Всего", name, mode, scope), [key for key in keys if key in result.matrices]
                    )
    return result


def print_results(result):
    print("| Источник | Модель | Линии | Алфавит и ответ | Accuracy | Macro recall | Топ-15 ошибок |")
    print("| --- | --- | --- | --- | ---: | ---: | --- |")
    for key, matrix in result.matrices.items():
        total = matrix.sum()
        if not total:
            continue
        support = matrix.sum(axis=1)
        correct = matrix.diagonal()
        accuracy, recall = accuracy_and_macro(correct, support)
        errors = ", ".join(
            f"{truth} -> {answer} ({count})"
            for (truth, answer), count in result.confusions[key].most_common(15)
        )
        print(
            "| "
            + " | ".join(
                (
                    *key,
                    f"{correct.sum()}/{total} ({accuracy:.2%})",
                    f"{recall:.2%} ({np.count_nonzero(support)} класс.)",
                    errors or "—",
                )
            )
            + " |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uji", type=Path, required=True, help="UCI UJI Pen Characters v2 ZIP archive")
    parser.add_argument("--pendigits", type=Path, required=True, help="UCI ZIP with Pendigits UNIPEN data")
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL, help="Image model NPZ")
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL, help="GRU model NPZ")
    parser.add_argument("--guide-model", type=Path, help="Positional correction NPZ")
    parser.add_argument("--free-weight", type=float, default=FREE_TRAJECTORY_WEIGHT)
    parser.add_argument("--guided-weight", type=float, default=GUIDED_TRAJECTORY_WEIGHT)
    parser.add_argument(
        "--compare-free-heads", action="store_true", help="Compare folding with trained free heads"
    )
    args = parser.parse_args()
    if not all(0 <= weight <= 1 for weight in (args.free_weight, args.guided_weight)):
        parser.error("Fusion weights must be in [0, 1]")
    try:
        samples = load_samples(args.uji, args.pendigits)
        models = make_models(
            symbols_model=args.symbols_model,
            trajectory_model=args.trajectory_model,
            guide_model=args.guide_model,
            free_weight=args.free_weight,
            guided_weight=args.guided_weight,
        )
        result = benchmark(samples, models=models, compare_free_heads=args.compare_free_heads)
    except (OSError, ValueError, KeyError, BadZipFile, CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print_results(result)


if __name__ == "__main__":
    main()
