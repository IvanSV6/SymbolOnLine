"""Compare all three recognizers on 5,000 original held-out pen samples."""

import argparse
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from string import digits
from types import ModuleType
from zipfile import BadZipFile

import numpy as np

from alphabets import LATIN_GROUPS, SYMBOLS, WRITING_GUIDES
from hybrid import FREE_TRAJECTORY_WEIGHT, HybridRecognizer, combine
from recognizer import MODEL as SYMBOLS_MODEL
from recognizer import Recognizer, recognize_answers
from samples import DEMO
from training import corpora
from training.benchmark_metrics import accuracy_and_macro
from trajectory import MODEL as TRAJECTORY_MODEL
from trajectory import TrajectoryRecognizer

LABEL_INDEX = {label: index for index, label in enumerate(SYMBOLS)}


def load_samples(uji_archive, pendigits_archive):
    uji_samples = [(label, strokes) for label, strokes in corpora.uji_records(uji_archive, "tst") if label in SYMBOLS]
    if Counter(label for label, _ in uji_samples) != dict.fromkeys(SYMBOLS, 40):
        raise ValueError("Expected 40 UJI test records for each of the 78 symbols.")

    by_digit = defaultdict(list)
    for _, label, strokes in corpora.pendigits_canvas_records(pendigits_archive, "tes"):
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
    guided_weight=None,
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
    models=None,
):
    if models is None:
        models = make_models(symbols_model=symbols_model, trajectory_model=trajectory_model)
    result = Results()
    scopes = ["Точный", "Как в окне", *LATIN_GROUPS]
    for name, model in models:
        for guides, mode in ((None, "без линий"), (WRITING_GUIDES, "с линиями")):
            for source, rows in samples.items():
                source_mode = "с имитацией линий" if guides and source == "Pendigits" else mode
                for truth, strokes in rows:
                    raw, ranked = recognize_answers(model, strokes, SYMBOLS, guides=guides)
                    result.record((source, name, source_mode, "Точный"), truth, (max(raw, key=raw.get),))
                    answer = ranked[0][0]
                    result.record((source, name, source_mode, "Как в окне"), truth, answer)
                    result.record((source, name, source_mode, "Все символы"), truth, answer)
                    for group, alphabet in LATIN_GROUPS.items():
                        if alphabet != SYMBOLS and truth in alphabet:
                            _, restricted = recognize_answers(model, strokes, alphabet, guides=guides)
                            result.record((source, name, source_mode, group), truth, restricted[0][0])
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


def benchmark_main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run 'evaluate --help' for individual corpus and baseline reports, or 'tune --help' "
        "to select fusion weights on validation writers.",
    )
    parser.add_argument("--uji", type=Path, required=True, help="UCI UJI Pen Characters v2 ZIP archive")
    parser.add_argument("--pendigits", type=Path, required=True, help="UCI ZIP with Pendigits UNIPEN data")
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL, help="Image model NPZ")
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL, help="GRU model NPZ")
    parser.add_argument("--guide-model", type=Path, help="Positional correction NPZ")
    parser.add_argument("--free-weight", type=float, default=FREE_TRAJECTORY_WEIGHT)
    parser.add_argument("--guided-weight", type=float)
    args = parser.parse_args(argv)
    if not 0 <= args.free_weight <= 1 or (
        args.guided_weight is not None and not 0 <= args.guided_weight <= 1
    ):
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
        result = benchmark(samples, models=models)
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print_results(result)


def baseline():
    source = subprocess.check_output(["git", "show", "9acb4ab:recognizer.py"])
    old = ModuleType("baseline")
    exec(compile(source, "9acb4ab:recognizer.py", "exec"), old.__dict__)  # noqa: S102 - pinned historical classifier from this repository
    model = old.Recognizer()
    model.templates = [
        (label, old.normalize(strokes)) for label, variants in DEMO.items() for strokes in variants
    ]
    return model


def evaluate_main(argv):
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} evaluate",
        description="Evaluate current classifiers, or compare the historical $P baseline on Pendigits.",
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--compare-models", action="store_true", help="Compare all classifiers on UJI test writers"
    )
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument(
        "--uji", action="store_true", help="Evaluate all supported ASCII characters on UJI test writers"
    )
    parser.add_argument(
        "--compare-guides", action="store_true", help="Compare free and guided writing on UJI test writers"
    )
    parser.add_argument("--pendigits", type=Path, help="Include Pendigits in the UJI report")
    args = parser.parse_args(argv)
    if args.compare_models or args.uji or args.compare_guides:
        if args.baseline:
            parser.error("The baseline only supports Pendigits")
        if args.pendigits:
            samples = load_samples(args.archive, args.pendigits)
        else:
            samples = {
                "UJI": [
                    (label, strokes)
                    for label, strokes in corpora.uji_records(args.archive, "tst")
                    if label in SYMBOLS
                ]
            }
        if not samples or any(not rows for rows in samples.values()):
            parser.error(f"{args.archive}: тестовая выборка пуста")
        models = None if args.compare_models else [("Изображение", Recognizer())]
        print_results(benchmark(samples, models=models))
        return
    if args.pendigits:
        parser.error("--pendigits requires a UJI evaluation mode")

    reader = corpora.pendigits_records if args.baseline else corpora.pendigits_canvas_records
    rows = [(str(label), strokes) for _, label, strokes in reader(args.archive, "tes")]
    if not rows:
        parser.error(f"{args.archive}: тестовая выборка пуста")
    if not args.baseline:
        samples = {"Pendigits": rows}
        print_results(benchmark(samples, models=[("Изображение", Recognizer())]))

    model = baseline() if args.baseline else Recognizer()
    matrix = np.zeros((10, 10), dtype=int)
    for label, strokes in rows:
        prediction = model.predict(strokes) if args.baseline else model.predict(strokes, digits)
        matrix[int(label), int(prediction)] += 1
    print(matrix)
    print("Accuracy:", matrix.trace() / matrix.sum())
    support = matrix.sum(axis=1)
    recall = np.divide(matrix.diagonal(), support, out=np.full(10, np.nan), where=support > 0)
    print("Recall:", recall)


def tune(
    archive,
    *,
    symbols_model=SYMBOLS_MODEL,
    trajectory_model=TRAJECTORY_MODEL,
    guide_model=None,
    pendigits_archive=None,
):
    _, validation = corpora.split_uji(archive)
    image = Recognizer(symbols_model, guide_path=guide_model)
    trajectory = TrajectoryRecognizer(trajectory_model)
    HybridRecognizer(image, trajectory)
    uji = [(label, strokes) for _, label, strokes in validation if label in SYMBOLS]
    pen = []
    if pendigits_archive is not None:
        _, validation = corpora.split_pendigits(pendigits_archive)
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


def tune_main(argv):
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} tune",
        description="Select fusion weights on held-out writers for free and guided input.",
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL)
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL)
    parser.add_argument("--guide-model", type=Path)
    parser.add_argument("--pendigits", type=Path)
    args = parser.parse_args(argv)
    tune(
        args.archive,
        symbols_model=args.symbols_model,
        trajectory_model=args.trajectory_model,
        guide_model=args.guide_model,
        pendigits_archive=args.pendigits,
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "evaluate":
        evaluate_main(args[1:])
    elif args and args[0] == "tune":
        tune_main(args[1:])
    else:
        benchmark_main(args)


if __name__ == "__main__":
    main()
