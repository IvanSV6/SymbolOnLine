"""Evaluate current classifiers, or compare the historical $P baseline on Pendigits."""

import argparse
import subprocess
from pathlib import Path
from string import digits
from types import ModuleType

import numpy as np

from alphabets import SYMBOLS
from recognizer import Recognizer
from samples import DEMO
from training import pendigits, uji
from training.benchmark_handwriting import benchmark, load_samples, print_results


def baseline():
    source = subprocess.check_output(["git", "show", "9acb4ab:recognizer.py"])
    old = ModuleType("baseline")
    exec(compile(source, "9acb4ab:recognizer.py", "exec"), old.__dict__)  # noqa: S102 - pinned historical classifier from this repository
    model = old.Recognizer()
    model.templates = [
        (label, old.normalize(strokes)) for label, variants in DEMO.items() for strokes in variants
    ]
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
    if args.compare_models or args.uji or args.compare_guides:
        if args.baseline:
            parser.error("The baseline only supports Pendigits")
        if args.pendigits:
            samples = load_samples(args.archive, args.pendigits)
        else:
            samples = {
                "UJI": [
                    (label, strokes)
                    for label, strokes in uji.records(args.archive, "tst")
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

    reader = pendigits.records if args.baseline else pendigits.canvas_records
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


if __name__ == "__main__":
    main()
