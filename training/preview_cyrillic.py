"""Render 32×32 CNN inputs and ordered pen strokes for visual review."""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from random import Random

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QGuiApplication,
    QImage,
    QPainter,
    QPen,
    QPolygonF,
)

from alphabets import CYRILLIC
from recognizer import SYMBOL_MIN_SPAN, draw_stroke, normalized_strokes, rasterize
from training.cyrillic_data import (
    ROOT,
    STYLES,
    add_source_arguments,
    build_dataset,
    read_records,
    synthetic_records,
)

OUTPUT = ROOT / "artifacts" / "cyrillic_preview"
CONFLICTS = ("Зз3", "Чч4", "б6", "Оо0", "ШшЩщ", "ИиЙй", "ЕеЁё", "ЬьЪъЫы", "ГгПпТт")
STROKE_COLORS = ("#1e50a2", "#ac3b76", "#ae5221", "#5842a4", "#1a717a", "#7d5050", "#465775", "#93632c")
CAPTIONS = {
    "print": "Печатный",
    "semi-print": "Полупечат.",
    "cursive": "Курсив",
    "uji": "UJI",
    "pendigits": "Pendigits",
    "tracked": "Планшет",
    "custom": "Ваш",
}
INK, MUTED, GREEN = "#162743", "#435570", "#008249"
TILE, LABEL, STEP, ROW, HEADER, PAD = 64, 34, 72, 91, 94, 24


def _text(painter, x, y, text, size, color=INK, bold=False):
    font = QFont(QGuiApplication.font())
    font.setPixelSize(size)
    font.setBold(bold)
    painter.setFont(font)
    painter.setPen(QColor(color))
    painter.drawText(x, y, text)


def _raster(painter, x, y, row, tile):
    pixels = rasterize(row.strokes, min_span=SYMBOL_MIN_SPAN)
    if not pixels.any() or any(edge.any() for edge in (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])):
        raise ValueError(f"{row.label} ({row.writer_id}): пустой или обрезанный растр")
    gray = np.uint8(np.rint(255 * (1 - pixels)))
    image = QImage(gray.data, 32, 32, 32, QImage.Format.Format_Grayscale8)
    painter.drawImage(QRect(x, y, tile, tile), image)


def _vector(painter, x, y, row, tile):
    paths = normalized_strokes(row.strokes, SYMBOL_MIN_SPAN)
    starts = []
    for i, path in enumerate(paths):
        points = path * (tile - 18) + [x + tile / 2, y + tile / 2]
        color = (
            QColor(STROKE_COLORS[i]) if i < len(STROKE_COLORS) else QColor.fromHsv((i * 137) % 360, 180, 138)
        )
        painter.setPen(
            QPen(color, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        draw_stroke(painter, points)
        starts.append(points[0])
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        distances = np.cumsum(lengths)
        if not len(distances) or distances[-1] < 2:
            continue
        target = 0.59 * distances[-1]
        j = int(np.searchsorted(distances, target))
        direction = (points[j + 1] - points[j]) / lengths[j]
        tip = points[j + 1] - direction * (distances[j] - target)
        left = np.array([-direction[1], direction[0]])
        arrow_size = min(6, distances[-1] * 0.5)
        tail = tip - arrow_size * direction
        wing = arrow_size * 0.5 * left
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([QPointF(*p) for p in (tip, tail + wing, tail - wing)]))
    for i, (sx, sy) in enumerate(starts):
        painter.setPen(QPen(QColor("white"), 1))
        painter.setBrush(QColor(GREEN))
        painter.drawEllipse(QPointF(sx, sy), 3.2, 3.2)
        number = str(i + 1)
        width = 6 * len(number)
        number_x = int(sx) + 4
        if number_x + width > x + tile - 2:
            number_x = int(sx) - width - 4
        _text(painter, number_x, max(y + 10, int(sy) - 3), number, 9, GREEN, True)


def _sheet(width, height):
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor("#eef2f8"))
    return image


def _header(painter, title, description):
    _text(painter, PAD, 39, title, 26, bold=True)
    _text(painter, PAD, 69, description, 15, MUTED)


def _tiles(painter, x, y, rows, *, vector=False, tile=TILE, step=STEP, captions=True):
    for i, row in enumerate(rows):
        left = x + i * step
        painter.fillRect(QRect(left, y, tile, tile), QColor("white"))
        (_vector if vector else _raster)(painter, left, y, row, tile)
        if captions:
            _text(painter, left + 1, y + tile + 14, CAPTIONS[row.style or row.source], 11, MUTED)


def _save(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(path)):
        raise OSError(f"Не удалось сохранить {path}")


def alphabet_grid(groups, path, title, description, *, vector=False):
    per_column = max(1, (len(groups) + 2) // 3)
    columns = (len(groups) + per_column - 1) // per_column
    column_width = LABEL + max((len(rows) for _, rows in groups), default=0) * STEP + 10
    image = _sheet(max(660, 2 * PAD + columns * column_width), HEADER + per_column * ROW + PAD)
    with QPainter(image) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _header(painter, title, description)
        for i, (label, rows) in enumerate(groups):
            column, line = divmod(i, per_column)
            x, y = PAD + column * column_width, HEADER + line * ROW
            _text(painter, x + 3, y + 38, label, 22, bold=True)
            _tiles(painter, x + LABEL, y, rows, vector=vector)
    _save(image, path)


def confusable_grid(examples, path):
    cell, step, tile, group_height = 217, STEP, TILE, 111
    image = _sheet(2 * PAD + 6 * cell, HEADER + len(CONFLICTS) * group_height + PAD)
    with QPainter(image) as painter:
        _header(painter, "Похожие символы", "Три варианта каждого символа. Вход CNN, 32 × 32.")
        for i, group in enumerate(CONFLICTS):
            y = HEADER + i * group_height
            for j, label in enumerate(group):
                x = PAD + j * cell
                _text(painter, x + 2, y + 16, label, 17, bold=True)
                _tiles(painter, x, y + 22, examples[label], tile=tile, step=step)
    _save(image, path)


def _examples(rows, seed):
    rng = Random(seed)
    by_label = defaultdict(list)
    for row in rows:
        if row.split == "val":
            by_label[row.label].append(row)
    examples = {}
    for label, candidates in by_label.items():
        picks = [rng.choice([r for r in candidates if r.style == style]) for style in STYLES]
        used = {r.writer_id for r in picks}
        remaining = [r for r in candidates if r.writer_id not in used]
        rng.shuffle(remaining)
        remaining.sort(key=lambda r: r.source == "synthetic")
        for row in remaining:
            if row.writer_id not in used:
                used.add(row.writer_id)
                picks.append(row)
            if len(picks) == 5:
                break
        examples[label] = picks
    return examples


def custom_preview(source, destination):
    custom = defaultdict(list)
    for row in read_records(source):
        custom[row.label].append(row)
    if not custom:
        raise ValueError("Сначала запишите образец")
    synth = _examples(synthetic_records(repeats=1), seed=42)
    groups = [
        (label, synth[label][::2][:2] + custom[label][i : i + 3])
        for label in CYRILLIC
        for i in range(0, len(custom[label]), 3)
    ]
    alphabet_grid(
        groups,
        destination,
        "Ваш почерк и синтетика",
        "Два синтетических образца слева, ваши записи справа. Вход CNN, 32 × 32.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--custom", type=Path, help="Один JSONL, записанный сборщиком")
    args = parser.parse_args()
    app = QGuiApplication([])
    fonts = QFontDatabase.families(QFontDatabase.WritingSystem.Cyrillic)
    family = "Segoe UI"
    if not fonts and sys.platform == "win32":
        font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for filename in ("segoeui.ttf", "segoeuib.ttf"):
            QFontDatabase.addApplicationFont(str(font_dir / filename))
        fonts = QFontDatabase.families(QFontDatabase.WritingSystem.Cyrillic)
    if not fonts:
        raise RuntimeError("Для подписей на PNG требуется шрифт с кириллицей")
    app.setFont(QFont(family if family in fonts else fonts[0]))
    if args.custom:
        custom_preview(args.custom, args.output / f"{args.custom.stem}_preview.png")
        return
    examples = _examples(
        build_dataset(seed=args.seed, uji=args.uji, pendigits=args.pendigits, tracked=args.tracked), args.seed
    )
    groups = [(label, examples.get(label, [])) for label in CYRILLIC]
    if any(len(rows) != 5 for _, rows in groups):
        raise ValueError("На листе ожидаются 92 символа по пять вариантов")
    alphabet_grid(
        groups,
        args.output / "alphabet_grid.png",
        "Кириллица · вход CNN",
        "92 символа × 5 вариантов. Растр 32 × 32, увеличенный вдвое. Чёрный цвет соответствует штриху.",
    )
    alphabet_grid(
        groups,
        args.output / "trajectories_grid.png",
        "Кириллица · траектории пера",
        "Цвет различает штрихи. Зелёная точка с номером отмечает начало, стрелка показывает направление.",
        vector=True,
    )
    confusable_grid(
        {label: rows[:2] + [rows[-1]] for label, rows in examples.items()},
        args.output / "confusable_pairs.png",
    )
    print(f"{args.output}: три PNG, 92 символа по пять вариантов на каждом листе алфавита")


if __name__ == "__main__":
    main()
