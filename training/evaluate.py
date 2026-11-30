"""Compare the shipped classifier and the historical $P implementation on UNIPEN."""
import argparse
from collections import Counter
import subprocess
from string import digits
from types import ModuleType

import numpy as np

from hybrid import HybridRecognizer
from recognizer import GROUPS, SYMBOLS, WRITING_GUIDES, Recognizer
from samples import DEMO
from training.pendigits import records
from training import uji
from trajectory import TrajectoryRecognizer


def compare_models(archive):
    image, trajectory = Recognizer(), TrajectoryRecognizer()
    models = [("image", image), ("trajectory", trajectory), ("hybrid", HybridRecognizer(image, trajectory))]
    groups = {c: name for name, alphabet in GROUPS.items() if alphabet != SYMBOLS for c in alphabet}
    totals, correct, errors = Counter(), Counter(), Counter()
    for label, strokes in uji.records(archive, "tst"):
        if label not in groups:
            continue
        group = groups[label]
        totals[group] += 1
        for name, model in models:
            for mode, guides in [("free", None), ("guided", WRITING_GUIDES)]:
                probs = model.predict_probabilities(strokes, guides=guides)
                answer = max(probs, key=probs.get)
                correct[name, mode, group] += answer == label
                if answer != label:
                    errors[name, mode, label, answer] += 1
    print("Group / count / image free / image guided / trajectory free / trajectory guided / hybrid free / hybrid guided")
    for group, n in totals.items():
        print(group, n, *(correct[name, mode, group] for name, _ in models for mode in ("free", "guided")))
    for name, _ in models:
        for mode in ("free", "guided"):
            pairs = Counter({(label, answer): n for (m, g, label, answer), n in errors.items()
                             if (m, g) == (name, mode)})
            print(name, mode, sum(correct[name, mode, g] for g in totals), "/", totals.total(),
                  pairs.most_common(5))


def baseline():
    source = subprocess.check_output(["git", "show", "9acb4ab:recognizer.py"])
    old = ModuleType("baseline")
    exec(compile(source, "9acb4ab:recognizer.py", "exec"), old.__dict__)
    model = old.Recognizer()
    model.templates = [(label, old.normalize(strokes))
                       for label, variants in DEMO.items() for strokes in variants]
    return model


def compare_guides(archive):
    model = Recognizer()
    totals = Counter()
    correct = [Counter(), Counter()]
    case_errors = [0, 0]
    for label, strokes in uji.records(archive, "tst"):
        totals[label] += 1
        for i, guides in enumerate((None, WRITING_GUIDES)):
            pred = model.predict(strokes, guides=guides)
            correct[i][label] += pred == label
            case_errors[i] += pred != label and label.isalpha() and pred.lower() == label.lower()
    print("Class / count / correct (free) / correct (guided)")
    for label in "CcZzOo0,'":
        print(label, totals[label], correct[0][label], correct[1][label])
    print("Total", totals.total(), correct[0].total(), correct[1].total())
    print("Case errors:", *case_errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--compare-models", action="store_true", help="Compare all classifiers on UJI test writers")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--uji", action="store_true", help="Evaluate all supported ASCII characters on UJI test writers")
    parser.add_argument("--compare-guides", action="store_true", help="Compare free and guided writing on UJI test writers")
    args = parser.parse_args()
    if args.compare_models:
        compare_models(args.archive)
        raise SystemExit(0)
    if args.compare_guides:
        if args.baseline:
            parser.error("The baseline only supports Pendigits")
        compare_guides(args.archive)
        raise SystemExit(0)
    if args.uji:
        if args.baseline:
            parser.error("The baseline only supports Pendigits")
        model = Recognizer()
        totals, automatic, restricted = Counter(), Counter(), Counter()
        for label, strokes in uji.records(args.archive, "tst"):
            group = next(name for name, alphabet in GROUPS.items() if alphabet != SYMBOLS and label in alphabet)
            alphabet = GROUPS[group]
            probabilities = model.predict_probabilities(strokes)
            totals[group] += 1
            automatic[group] += max(probabilities, key=probabilities.__getitem__) == label
            if alphabet == digits:
                prediction = model.predict(strokes, digits)
            else:
                prediction = max(alphabet, key=probabilities.__getitem__)
            restricted[group] += prediction == label
        print("Group / count / correct (auto) / correct (group)")
        for group, count in totals.items():
            print(group, count, automatic[group], restricted[group])
        print("Total", totals.total(), automatic.total(), restricted.total())
        raise SystemExit(0)
    model = baseline() if args.baseline else Recognizer()
    matrix = np.zeros((10, 10), dtype=int)
    for _, label, strokes in records(args.archive, "tes"):
        prediction = model.predict(strokes) if args.baseline else model.predict(strokes, digits)
        matrix[label, int(prediction)] += 1
    print(matrix)
    print("Accuracy:", matrix.trace() / matrix.sum())
    print("Recall:", matrix.diagonal() / matrix.sum(axis=1))
