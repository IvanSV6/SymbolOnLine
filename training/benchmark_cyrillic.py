"""Evaluate the Cyrillic models with the same probabilities and answer ranking as the UI."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from hybrid import HybridRecognizer, combine
from recognizer import (CYRILLIC, CYRILLIC_PAIRS, MODELS_DIR, PUNCTUATION, SYMBOL_MIN_SPAN, Recognizer,
                        answer_probabilities, rank_answers)
from training.cyrillic_data import CUSTOM_DIR, DATA_DIR, base_records
from training.cyrillic_guides import calibrate, guided_records, load_partitions
from trajectory import TrajectoryRecognizer


def predictions(rows, hybrid, *, tune=False, guided=False):
    weight = hybrid.guided_weight if guided else hybrid.free_weight
    weights = [i / 10 for i in range(11)] if tune else [weight]
    results = {key: [] for key in ["CNN", "GRU", *weights]}
    for row in rows:
        guides = row.guides if guided else None
        image, trajectory = [answer_probabilities(m, row.strokes, CYRILLIC, guides=guides)
                             for m in (hybrid.image, hybrid.trajectory)]
        probabilities = {"CNN": image, "GRU": trajectory}
        for w in weights:
            effective = w if guided else hybrid._small_digit_weight(row.strokes, image, w)
            probabilities[w] = combine(image, trajectory, effective) if effective else image
        for key, scores in probabilities.items():
            exact = max(scores, key=scores.get)
            shown = "/".join(rank_answers(scores, CYRILLIC, guides=guides)[0][0])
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


def select_errors(results, left, right):
    return sum(t != p and ((t in left and p in right) or (p in left and t in right))
               for t, p, _ in results)


def guided_report(base, mouse, hybrid):
    rows = list(guided_records(base["test"], mouse["test"], calibrate(base["train"]), 189))
    drawings = [row for _, row in rows]
    free = predictions(drawings, hybrid)
    guided = predictions(drawings, hybrid, guided=True)
    models = [("CNN", "CNN", "CNN"), ("GRU", "GRU", "GRU"),
              ("Гибрид", hybrid.free_weight, hybrid.guided_weight)]
    subsets = {"Все с координатами линий": range(len(rows))}
    for source in dict.fromkeys(source for source, _ in rows):
        subsets[source] = [i for i, (name, _) in enumerate(rows) if name == source]
    print("\n### Сравнение на одних и тех же штрихах\n")
    print("| Набор | n | Модель | Без линий точный / показанный, % | С линиями точный, % | Δ точный, п.п. | Macro recall без → с, % | Δ macro, п.п. |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for subset, indices in subsets.items():
        for model, before, after in models:
            exact, shown, macro = metrics([free[before][i] for i in indices])
            line_exact, _, line_macro = metrics([guided[after][i] for i in indices])
            print(f"| {subset} | {len(indices)} | {model} | {100*exact:.2f} / {100*shown:.2f} | "
                  f"{100*line_exact:.2f} | {100*(line_exact-exact):+.2f} | "
                  f"{100*macro:.2f} → {100*line_macro:.2f} | {100*(line_macro-macro):+.2f} |")
    print("\n### Ошибки точного класса без линий → с линиями\n")
    pairs = [("0", "Оо"), ("3", "Зз"), ("4", "Чч"), ("6", "б"), ("'", ",")]
    print("| Набор | Модель | 0 ↔ О/о | 3 ↔ З/з | 4 ↔ Ч/ч | 6 ↔ б | ' ↔ , | 22 пары регистра | . | , | ' | : | - |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for subset, indices in subsets.items():
        for model, before, after in models:
            counts = []
            for samples in (free[before], guided[after]):
                preds = [samples[i] for i in indices]
                cross = [select_errors(preds, left, right) for left, right in pairs]
                case = sum(select_errors(preds, upper, lower) for upper, lower in CYRILLIC_PAIRS)
                marks = [sum(t == label and t != p for t, p, _ in preds) for label in ".,':-"]
                counts.append([*cross, case, *marks])
            changes = " | ".join(f"{a} → {b}" for a, b in zip(*counts))
            print(f"| {subset} | {model} | {changes} |")
    print("\nНаправления конфликтов гибрида по всем записям с линиями\n")
    before_errors = errors(free[hybrid.free_weight])
    after_errors = errors(guided[hybrid.guided_weight])
    for left, right in pairs:
        directions = [(a, b) for a in left for b in right] + [(b, a) for a in left for b in right]
        detail = ", ".join(f"{a} → {b} ({before_errors[a, b]} → {after_errors[a, b]})"
                           for a, b in directions if before_errors[a, b] or after_errors[a, b])
        print(f"- {left} ↔ {right} — {detail or 'нет'}")


def main(tune, data=DATA_DIR, custom=CUSTOM_DIR):
    hybrid = HybridRecognizer(Recognizer(MODELS_DIR / "cyrillic_symbols.npz"),
                              TrajectoryRecognizer(MODELS_DIR / "cyrillic_trajectory.npz"))
    if tune:
        rows = base_records("val", data)
        best = select_weight(rows, predictions(rows, hybrid, tune=True))
        print(f"Выбранный вес GRU — {best:.1f}.")
        return
    base, mouse = load_partitions(data, custom)
    rows = base["test"]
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
    rows = [row for row in mouse["test"] if row.guides is None]
    if rows:
        results = predictions(rows, hybrid)
        print("\nСвободный пользовательский тест мышью\n")
        table(results, {"Мышь": range(len(rows))})
        for key, preds in results.items():
            name = key if isinstance(key, str) else "Гибрид"
            for displayed, label in [(False, "точный класс"), (True, "показанный ответ")]:
                print(f"\n**{name}, {label}** — " + format_errors(errors(preds, displayed).most_common()))
    else:
        print("\nСвободная пользовательская выборка пуста.")
    guided_report(base, mouse, hybrid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="Select hybrid weight on validation only")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--custom", type=Path, default=CUSTOM_DIR)
    args = parser.parse_args()
    main(args.tune, args.data, args.custom)
