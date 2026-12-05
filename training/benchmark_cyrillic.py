"""Evaluate the Cyrillic models with the same probabilities and answer ranking as the UI."""
import argparse
from collections import Counter
from itertools import permutations

import numpy as np

from hybrid import HybridRecognizer, combine
from recognizer import (CYRILLIC, MODELS_DIR, PUNCTUATION, SYMBOL_MIN_SPAN, Recognizer,
                        answer_probabilities, rank_answers)
from training.cyrillic_data import base_records, custom_records
from trajectory import TrajectoryRecognizer


def predictions(rows, hybrid, *, tune=False):
    weights = [i / 10 for i in range(11)] if tune else [hybrid.free_weight]
    results = {key: [] for key in ["CNN", "GRU", *weights]}
    for row in rows:
        image, trajectory = [answer_probabilities(m, row.strokes, CYRILLIC)
                             for m in (hybrid.image, hybrid.trajectory)]
        probabilities = {"CNN": image, "GRU": trajectory}
        for w in weights:
            effective = hybrid._small_digit_weight(row.strokes, image, w)
            probabilities[w] = combine(image, trajectory, effective) if effective else image
        for key, scores in probabilities.items():
            exact = max(scores, key=scores.get)
            shown = "/".join(rank_answers(scores, CYRILLIC)[0][0])
            results[key].append((row.label, exact, shown))
    return results


def metrics(results):
    totals = Counter(t for t, _, _ in results)
    hits = Counter(t for t, p, _ in results if t == p)
    exact = sum(hits.values()) / len(results)
    shown = sum(t in s.split("/") for t, _, s in results) / len(results)
    macro = np.mean([hits[t] / n for t, n in totals.items()])
    return exact, shown, macro


def table(results, subsets):
    print("| Набор | n | Модель | Точный, % | Показанный, % | Macro recall, % |")
    print("|---|---:|---|---:|---:|---:|")
    for subset, indices in subsets.items():
        for key, scores in results.items():
            values = metrics([scores[i] for i in indices])
            name = key if isinstance(key, str) else f"Гибрид ({key:.1f})"
            print(f"| {subset} | {len(indices)} | {name} | " +
                  " | ".join(f"{100 * v:.2f}" for v in values) + " |")


def errors(results, displayed=False):
    if displayed:
        return Counter((t, s) for t, _, s in results if t not in s.split("/"))
    return Counter((t, p) for t, p, _ in results if t != p)


def format_errors(counts):
    return ", ".join(f"{a} → {b} (×{n})" for (a, b), n in counts) or "нет"


def select_weight(rows, results):
    short = [i for i, r in enumerate(rows) if r.label in PUNCTUATION and
             np.ptp(np.concatenate(r.strokes), axis=0).max() < SYMBOL_MIN_SPAN]
    clicks = [i for i, r in enumerate(rows) if r.label == "." and
              np.ptp(np.concatenate(r.strokes), axis=0).max() == 0]
    def correct(preds, indices):
        return sum(preds[i][0] == preds[i][1] for i in indices)
    short_min = correct(results["CNN"], short)
    eligible = []
    print("| Вес GRU | Macro recall, % | Показанный, % | Короткие знаки | Клики |")
    print("|---:|---:|---:|---:|---:|")
    for w, preds in results.items():
        if isinstance(w, str):
            continue
        _, shown, macro = metrics(preds)
        marks, taps = correct(preds, short), correct(preds, clicks)
        print(f"| {w:.1f} | {100*macro:.2f} | {100*shown:.2f} | {marks}/{len(short)} | {taps}/{len(clicks)} |")
        if marks >= short_min and taps == len(clicks):
            eligible.append((macro, shown, w))
    return max(eligible)[-1]


def main(tune):
    hybrid = HybridRecognizer(Recognizer(MODELS_DIR / "cyrillic_symbols.npz"),
                              TrajectoryRecognizer(MODELS_DIR / "cyrillic_trajectory.npz"))
    if tune:
        rows = base_records("val")
        best = select_weight(rows, predictions(rows, hybrid, tune=True))
        print(f"Выбранный вес GRU — {best:.1f}.")
        return
    rows = base_records("test")
    results = predictions(rows, hybrid)
    subsets = {"Основной": range(len(rows))}
    for source in sorted({r.source for r in rows}):
        subsets[source] = [i for i, row in enumerate(rows) if row.source == source]
    table(results, subsets)
    counts = errors(results[hybrid.free_weight])
    print("\nТоп-15 направленных ошибок гибрида (точный класс)\n")
    print(format_errors(counts.most_common(15)))
    print("\nКонфликты гибрида по точному классу (перечислены все ненулевые направления)\n")
    for a, b in [("0", "Оо"), ("3", "Зз"), ("4", "Чч"), ("6", "б"),
                 ("Шш", "Щщ"), ("Ии", "Йй"), ("Ее", "Ёё")]:
        pairs = [(x, y) for x in a for y in b] + [(y, x) for x in a for y in b]
        print(f"- {a} ↔ {b} — " + format_errors([(p, counts[p]) for p in pairs if counts[p]]))
    signs = [(p, counts[p]) for p in permutations("ЬьЪъЫы", 2) if counts[p]]
    print("- Ь/Ъ/Ы — " + format_errors(signs))
    rows = custom_records("test")
    if not rows:
        print("\nПользовательская выборка пуста.")
        return
    results = predictions(rows, hybrid)
    print("\nПользовательский тест мышью\n")
    table(results, {"Мышь": range(len(rows))})
    for key, preds in results.items():
        name = key if isinstance(key, str) else "Гибрид"
        for displayed, label in [(False, "точный класс"), (True, "показанный ответ")]:
            print(f"\n**{name}, {label}** — " + format_errors(errors(preds, displayed).most_common()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="Select hybrid weight on validation only")
    main(parser.parse_args().tune)
