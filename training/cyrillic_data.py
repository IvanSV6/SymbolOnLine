"""Build writer-disjoint stroke datasets for the 92 Cyrillic model classes."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from math import hypot, isfinite
from pathlib import Path
from random import Random
from statistics import median
from string import digits
from tempfile import NamedTemporaryFile
from unicodedata import normalize
from warnings import warn
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from alphabets import CYRILLIC as CLASSES
from alphabets import PUNCTUATION
from training import corpora
from training.cyrillic_geometry import GLYPHS, LETTERS, synthetic_strokes

UJI_LETTERS = dict(zip("АВЕКМНОРСТХаекорсух", "ABEKMHOPCTXaekopcyx", strict=True))
UNIQUE_LETTERS = "".join(label for label in LETTERS if label not in UJI_LETTERS)
SPLITS = ("train", "val", "test")
STYLES = ("print", "semi-print", "cursive")
CUSTOM_DIR = ROOT / "data" / "cyrillic_custom"
DATA_DIR = ROOT / "data" / "cyrillic"


@dataclass(frozen=True)
class Record:
    label: str
    strokes: list[list[tuple[float, float]]]
    writer_id: str
    source: str
    split: str
    style: str | None = None
    guides: tuple[float, float] | None = None

    def __post_init__(self):
        if self.guides is not None:
            upper, baseline = self.guides
            if not all(map(isfinite, self.guides)) or not isfinite(baseline - upper) or upper >= baseline:
                raise ValueError("Некорректное положение направляющих")
            object.__setattr__(self, "guides", (upper, baseline))


def custom_writer_id(name: str) -> str:
    return "custom:" + normalize("NFC", " ".join(name.split()).casefold())


def read_records(path: Path) -> Iterable[Record]:
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            try:
                data = json.loads(line.decode("utf-8"))
                if not isinstance(data, dict):
                    raise TypeError("ожидается объект JSON")
                row = Record(**data)
                if not isinstance(row.label, str) or len(row.label) != 1 or row.label not in CLASSES:
                    raise ValueError(f"неизвестная метка {row.label!r}")
                if row.split not in SPLITS:
                    raise ValueError(f"неизвестная выборка {row.split!r}")
                if not isinstance(row.writer_id, str) or not row.writer_id.strip():
                    raise ValueError("пустой или некорректный идентификатор автора")
                if not isinstance(row.source, str) or not row.source.strip():
                    raise ValueError("пустой или некорректный источник")
                strokes = row.strokes
                if (
                    not isinstance(strokes, list)
                    or not strokes
                    or any(not isinstance(stroke, list) or not stroke for stroke in strokes)
                    or any(
                        not isinstance(point, list)
                        or len(point) != 2
                        or any(type(value) not in (int, float) or not isfinite(value) for value in point)
                        for stroke in strokes
                        for point in stroke
                    )
                ):
                    raise ValueError("некорректные координаты штрихов")
                row = replace(row, strokes=[[tuple(point) for point in stroke] for stroke in strokes])
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield row


def base_records(split, directory=DATA_DIR):
    path = directory / f"{split}.jsonl"
    rows = list(read_records(path))
    for line, row in enumerate(rows, 1):
        if row.split != split:
            raise ValueError(f"{path}:{line}: ожидается выборка {split}, получена {row.split}")
    # The builder may already have copied custom records into these files.
    return [row for row in rows if row.source != "custom"]


def custom_records(split, directory=CUSTOM_DIR):
    return [
        row for path in sorted(directory.glob("*.jsonl")) for row in read_records(path) if row.split == split
    ]


def write_records(path: Path, rows: Iterable[Record]) -> None:
    """Replace a complete JSONL atomically, including after an undo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", newline="\n", suffix=".tmp", delete=False
    ) as target:
        temporary = Path(target.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as target:
            for row in rows:
                data = asdict(row)
                if row.style is None:
                    del data["style"]
                if row.guides is None:
                    del data["guides"]
                target.write(
                    json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def synthetic_records(seed=42, repeats=2) -> Iterable[Record]:
    # Each style occurs in every split through distinct, stable writer profiles.
    for style_index, style in enumerate(STYLES):
        for writer in range(11):
            habits = Random(8173 + 100 * style_index + writer)
            profile = (
                habits.uniform(0.82, 1.13),
                habits.uniform(0.87, 1.15),
                habits.uniform(-0.15, 0.16) + (0, 0.08, 0.17)[style_index],
                habits.uniform(1.25, 3.2),
                habits.uniform(0.04, 0.17),
                habits.random() < 0.26,
                habits.random() < 0.32,
            )
            split = "train" if writer < 7 else "val" if writer < 9 else "test"
            writer_id = f"synthetic:{style}:{writer:02}"
            rng = Random(f"{seed}:{writer_id}")
            for label in CLASSES:
                for _ in range(repeats):
                    yield Record(
                        label,
                        synthetic_strokes(label, style, profile, rng),
                        writer_id,
                        "synthetic",
                        split,
                        style,
                    )


def _usable(label, strokes):
    points = [point for stroke in strokes for point in stroke]
    return (
        bool(points)
        and all(len(point) == 2 and all(map(isfinite, point)) for point in points)
        and (label in PUNCTUATION or any(point != points[0] for point in points))
    )


def _archive_records(uji_archive, pendigits_archive):
    if uji_archive:
        aliases = {latin: cyrillic for cyrillic, latin in UJI_LETTERS.items()}
        train, val = corpora.split_uji(uji_archive)
        for split, rows in zip(SPLITS, (train, val, corpora.uji_writer_records(uji_archive, "tst"))):
            for writer, label, strokes in rows:
                label = aliases.get(label, label)
                if label in CLASSES and _usable(label, strokes):
                    yield Record(label, strokes, f"uji:{writer.partition('_')[2]}", "uji", split)
    if pendigits_archive:
        train, val = corpora.split_pendigits(pendigits_archive)
        for split, rows in zip(SPLITS, (train, val, corpora.pendigits_canvas_records(pendigits_archive, "tes"))):
            # The archive numbers writers independently in the two official pools.
            pool = "official-test" if split == "test" else "official-train"
            for writer, label, strokes in rows:
                if _usable(str(label), strokes):
                    yield Record(str(label), strokes, f"pendigits:{pool}:{writer}", "pendigits", split)


def _tracked_values(archive, name):
    lines = archive.read(name).decode("utf-8-sig").splitlines()
    return [int(value) for row in csv.reader(lines, strict=True) for value in row]


def _tracked_strokes(coordinates, times):
    # The scanner logs drag events and pauses, without pen-up events.
    points = list(zip(coordinates[::2], coordinates[1::2]))
    pause = max(45, 3 * median(times[1:]))
    speed = [
        hypot(x1 - x0, y1 - y0) / max(1, elapsed)
        for (x0, y0), (x1, y1), elapsed in zip(points, points[1:], times[1:])
    ]
    fast = max(1, 6 * median(speed))
    strokes = []
    for j, (x, y) in enumerate(points):
        if j == 0 or times[j] > pause or (times[j] > 28 and speed[j - 1] > fast):
            strokes.append([])
        strokes[-1].append((2 * x, -2 * y))
    return strokes


def _has_tracked_diaeresis(body, marks):
    left, top = body.min(axis=0)
    width, height = np.ptp(body, axis=0)
    centers = sorted(
        (float(x), float(y))
        for x, y in (mark.mean(axis=0) for mark in marks)
        if left - 0.2 * width <= x <= left + 1.2 * width and 0.035 * height <= top - y <= 0.7 * height
    )
    return any(
        0.12 * width <= x2 - x1 <= width
        and abs(y2 - y1) <= 0.23 * height
        and left + 0.14 * width <= (x1 + x2) / 2 <= left + 0.86 * width
        for i, (x1, y1) in enumerate(centers)
        for x2, y2 in centers[i + 1 :]
    )


def _tracked_defect(label, strokes):
    """Conservative, scale-relative checks on inferred tablet strokes."""
    if not _usable(label, strokes):
        return "вырожденная траектория"
    paths = [np.asarray(stroke, dtype=float) for stroke in strokes]
    width, height = np.ptp(np.concatenate(paths), axis=0)
    size = max(width, height)
    # Allow narrow characters, but catch compressed rows and flattened П/п.
    if width > (2 if label in "Пп" else 4) * height:
        return "сплющенный силуэт"

    spans = [np.ptp(path, axis=0).max() for path in paths]
    lengths = [np.linalg.norm(np.diff(path, axis=0), axis=1).sum() for path in paths]
    micro_count = sum(length <= 0.09 * size for length in lengths)
    if micro_count >= 5 and (2 * micro_count >= len(paths) or micro_count >= 8):
        return "избыток микроштрихов"

    if label in "Ёё":
        body = [path for path, span in zip(paths, spans) if span > 0.22 * size]
        marks = [path for path, span in zip(paths, spans) if span <= 0.22 * size]
        if not body or not _has_tracked_diaeresis(np.concatenate(body), marks):
            return "две точки Ё/ё отсутствуют или смещены"
    elif label not in "Йй":
        # A detached speck is evaluated against substantial ink, independent
        # of its contribution to the drawing's overall bounding box.
        body = [path for path, span in zip(paths, spans) if span >= 0.12 * size]
        if body:
            ink = np.concatenate(body)
            body_size = np.ptp(ink, axis=0).max()
            for path, length in zip(paths, lengths):
                if length <= 0.08 * body_size:
                    distance = np.linalg.norm(path[:, None, :] - ink[None, :, :], axis=2).min()
                    if distance > 0.24 * body_size:
                        return "оторванная точка"
    return None


def tracked_records(path: Path, *, rejected=None) -> Iterable[Record]:
    """Read the author's Git ZIP. ZIP preserves letter case even on Windows."""
    with ZipFile(path) as archive:
        sessions = {}
        for name in archive.namelist():
            directory, _, label = name.rpartition("/")
            match = re.fullmatch(r"w_(\d+)_\d+", directory.rsplit("/", 1)[-1])
            if match and len(label) == 1 and label in LETTERS + digits:
                sessions.setdefault(match[1], []).append((name, label))
        if len(sessions) < 3:
            raise ValueError(f"{path}: нужны траектории как минимум трёх авторов")
        writers = sorted(sessions, key=int)
        Random(189).shuffle(writers)
        holdout = max(1, len(writers) // 5)
        for i, writer in enumerate(writers):
            split = "test" if i < holdout else "val" if i < 2 * holdout else "train"
            for name, label in sorted(sessions[writer]):
                try:
                    coordinates = _tracked_values(archive, name)
                    times = _tracked_values(archive, name + "_times")
                    if len(coordinates) != 2 * len(times) or len(times) < 2 or min(times) < 0:
                        raise ValueError("Invalid coordinates or times")
                except (KeyError, ValueError, csv.Error):
                    if rejected is not None:
                        rejected["повреждённые или неполные данные"] += 1
                    continue
                strokes = _tracked_strokes(coordinates, times)
                defect = _tracked_defect(label, strokes)
                if defect is None:
                    yield Record(label, strokes, f"tracked:{writer}", "tracked", split)
                elif rejected is not None:
                    rejected[defect] += 1


def validate_partitions(rows):
    writers = {}
    for row in rows:
        if (
            len(row.label) != 1
            or row.label not in CLASSES
            or row.split not in SPLITS
            or not isinstance(row.writer_id, str)
            or not row.writer_id.strip()
            or not _usable(row.label, row.strokes)
        ):
            raise ValueError(f"Некорректная запись: {row.writer_id}, {row.label!r}")
        if writers.setdefault(row.writer_id, row.split) != row.split:
            raise ValueError(f"Автор {row.writer_id} встречается в нескольких выборках")


def load_partitions(directory, custom):
    base = {split: base_records(split, directory) for split in SPLITS}
    if not custom.is_dir():
        warn(f"{custom}: каталог пользовательских записей недоступен или отсутствует", stacklevel=2)
    mouse = {split: custom_records(split, custom) for split in SPLITS}
    validate_partitions(row for split in SPLITS for row in base[split] + mouse[split])
    return base, mouse


def build_dataset(
    *, seed=42, repeats=2, uji=None, pendigits=None, tracked=None, custom=None, tracked_rejected=None
):
    if set(GLYPHS) != set(CLASSES):
        raise ValueError("Шаблоны должны покрывать все классы проекта")
    if repeats < 1:
        raise ValueError("Число повторов должно быть положительным")
    rows = list(synthetic_records(seed, repeats))
    rows.extend(_archive_records(uji, pendigits))
    if tracked:
        rows.extend(tracked_records(tracked, rejected=tracked_rejected))
    if custom:
        rows.extend(row for path in sorted(custom.glob("*.jsonl")) for row in read_records(path))
    validate_partitions(rows)
    return rows


def add_source_arguments(parser):
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--uji", type=Path, help="ZIP-архив UJI Pen Characters v2")
    parser.add_argument("--pendigits", type=Path, help="ZIP-архив Pendigits с UNIPEN")
    parser.add_argument("--tracked", type=Path, help="ZIP репозитория Russian Handwritings Tracked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--custom", type=Path, default=CUSTOM_DIR)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    args = vars(parser.parse_args())
    output = args.pop("output")
    rejected = Counter()
    rows = build_dataset(**args, tracked_rejected=rejected)
    if args["tracked"]:
        kept = sum(row.source == "tracked" for row in rows)
        print(f"Russian Handwritings Tracked: сохранено {kept}, отсеяно {rejected.total()}")
        for reason, count in rejected.most_common():
            print(f"  {reason}: {count}")
    for split in SPLITS:
        partition = [row for row in rows if row.split == split]
        path = output / f"{split}.jsonl"
        write_records(path, partition)
        print(f"{path}: {len(partition)} ({dict(Counter(row.source for row in partition))})")


if __name__ == "__main__":
    main()
