"""Compare all three recognizers on 5,000 original held-out pen samples."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from string import ascii_letters, digits
from subprocess import CalledProcessError
from zipfile import BadZipFile

from hybrid import HybridRecognizer
from recognizer import (CASE_PAIRS, GROUPS, MODEL as SYMBOLS_MODEL, SYMBOLS,
                        WRITING_GUIDES, Recognizer, answer_probabilities, rank_answers)
from training import pendigits, uji
from trajectory import MODEL as TRAJECTORY_MODEL, TrajectoryRecognizer


PAIRS = ("zZ", "sS", "O0", "o0", "Oo")


def load_samples(uji_archive, pendigits_archive):
    uji_samples = [(label, strokes) for label, strokes in uji.records(uji_archive, "tst")
                   if label in SYMBOLS]
    if Counter(label for label, _ in uji_samples) != dict.fromkeys(SYMBOLS, 40):
        raise ValueError("Expected 40 UJI test records for each of the 78 symbols.")

    by_digit = defaultdict(list)
    for _, label, strokes in pendigits.records(pendigits_archive, "tes"):
        by_digit[str(label)].append(strokes)
    if any(len(by_digit[digit]) < 188 for digit in digits):
        raise ValueError("Expected at least 188 Pendigits test records per digit.")
    rng = Random(189)
    digit_samples = []
    for digit in digits:
        for strokes in rng.sample(by_digit[digit], 188):
            digit_samples.append((digit, pendigits.canvas_coordinates(strokes)))
    return {"UJI": uji_samples, "Pendigits": digit_samples}


def benchmark(samples, *, symbols_model=SYMBOLS_MODEL,
              trajectory_model=TRAJECTORY_MODEL, compare_free_heads=False):
    image = Recognizer(symbols_model)
    trajectory = TrajectoryRecognizer(trajectory_model)
    models = [("Изображение", image), ("Траектория", trajectory),
              ("Гибрид", HybridRecognizer(image, trajectory))]
    if compare_free_heads and not all(model.has_free_head for _, model in models):
        raise ValueError("Both model archives must contain trained free-writing heads.")
    configurations = [
        (name + suffix, model, guides)
        for name, model in models
        for suffix, guides in (("", None), (" с линиями", WRITING_GUIDES))
    ]
    groups = {label: name for name, alphabet in GROUPS.items()
              if alphabet != SYMBOLS for label in alphabet}
    totals, correct, confusions, presentation = Counter(), Counter(), Counter(), Counter()
    case_labels = set("".join(CASE_PAIRS))
    for source, records in samples.items():
        for label, strokes in records:
            rows = ("Всего", source, groups[label])
            pairs = [pair for pair in PAIRS if label in pair]
            rows += tuple("/".join(pair) for pair in pairs)
            totals.update(rows)
            for name, model, guides in configurations:
                probabilities = model.predict_probabilities(strokes, SYMBOLS, guides=guides)
                answer = max(probabilities, key=probabilities.__getitem__)
                if answer == label:
                    correct.update((row, name) for row in rows)
                elif any(answer in pair for pair in pairs):
                    confusions[label, answer, name] += 1
                displayed = rank_answers(probabilities, guides=guides)[0][0]
                comparison = (("before", (answer,)), ("after", displayed))
                if compare_free_heads:
                    learned = (rank_answers(answer_probabilities(model, strokes), guides=None)[0][0]
                               if guides is None else displayed)
                    comparison = (("before", displayed), ("after", learned))
                for version, labels in comparison:
                    record_presentation(presentation, (name, version, "Все"), label, labels)
                    if label in case_labels:
                        record_presentation(presentation, (name, version, "Семь пар"), label, labels)
    return [name for name, _, _ in configurations], totals, correct, confusions, presentation


def record_presentation(counts, key, label, labels):
    letter = label in ascii_letters
    right_letter = letter and labels[0].lower() == label.lower()
    single = len(labels) == 1
    counts[*key, "total"] += 1
    counts[*key, "letters"] += letter
    counts[*key, "right_letter"] += right_letter
    counts[*key, "right_single"] += right_letter and single
    counts[*key, "right_case"] += letter and labels == (label,)
    counts[*key, "double"] += not single
    counts[*key, "right_answer"] += label in labels


def print_results(names, totals, correct, confusions, presentation, *, compare_free_heads=False):
    print("| Выборка | Образцов | " + " | ".join(names) + " |")
    print("| --- |" + " ---: |" * (len(names) + 1))
    rows = ["Всего", "UJI", "Pendigits", *(name for name, alphabet in GROUPS.items()
                                           if alphabet != SYMBOLS), *map("/".join, PAIRS)]
    for row in rows:
        count = totals[row]
        cells = [f"{correct[row, name]} ({correct[row, name] / count:.2%})" for name in names]
        print("| " + " | ".join([row, str(count), *cells]) + " |")
    print("\n| Ошибка | " + " | ".join(names) + " |")
    print("| --- |" + " ---: |" * len(names))
    for pair in PAIRS:
        for label, answer in (pair, pair[::-1]):
            cells = [str(confusions[label, answer, name]) for name in names]
            print("| " + " | ".join([f"{label} → {answer}", *cells]) + " |")
    for subset in ("Все", "Семь пар"):
        heading = "Все образцы" if subset == "Все" else subset
        versions = "суммирование → обученный выход" if compare_free_heads else "ответы до → после группировки"
        print(f"\n{heading} · {versions}")
        measures = [("right_letter", "letters", "Верная буква"),
                    ("right_case", "letters", "Точный регистр"),
                    ("right_case", "right_single", "Регистр среди верных одиночных"),
                    ("double", "total", "Двойные ответы")]
        if compare_free_heads:
            measures.insert(0, ("right_answer", "total", "Верный класс"))
        print("\n| Конфигурация | " + " | ".join(title for _, _, title in measures) + " |")
        print("| --- |" + " ---: |" * len(measures))
        for name in names:
            ratios = []
            for measure, denominator, _ in measures:
                values = []
                for version in ("before", "after"):
                    hits = presentation[name, version, subset, measure]
                    count = presentation[name, version, subset, denominator]
                    values.append(f"{hits}/{count} ({hits / count:.2%})" if count else "—")
                ratios.append(" → ".join(values))
            print("| " + " | ".join([name, *ratios]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uji", type=Path, required=True, help="UCI UJI Pen Characters v2 ZIP archive")
    parser.add_argument("--pendigits", type=Path, required=True, help="UCI ZIP with Pendigits UNIPEN data")
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL, help="Image model NPZ")
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL, help="GRU model NPZ")
    parser.add_argument("--compare-free-heads", action="store_true", help="Compare folding with trained free heads")
    args = parser.parse_args()
    try:
        samples = load_samples(args.uji, args.pendigits)
        result = benchmark(samples, symbols_model=args.symbols_model,
                           trajectory_model=args.trajectory_model, compare_free_heads=args.compare_free_heads)
    except (OSError, ValueError, KeyError, BadZipFile, CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print_results(*result, compare_free_heads=args.compare_free_heads)


if __name__ == "__main__":
    main()
