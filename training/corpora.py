"""Read UJI and Pendigits strokes and split their official training pools by writer."""

import subprocess
from collections.abc import Iterator
from pathlib import Path
from random import Random
from string import digits
from zipfile import ZipFile

from recognizer import Strokes

UNIPEN_LABELS = {f'"{digit}"': int(digit) for digit in digits}


def pendigits_canvas_coordinates(strokes: Strokes):
    """Map the 500-unit box to the UJI canvas scale after flipping the Y axis."""
    scale = 326.4 / 500
    return [[(x * scale, (y + 500) * scale) for x, y in stroke] for stroke in strokes]


def pendigits_canvas_records(archive: Path, split: str) -> Iterator[tuple[int, int, Strokes]]:
    for writer, label, strokes in pendigits_records(archive, split):
        yield writer, label, pendigits_canvas_coordinates(strokes)


def pendigits_records(archive: Path, split: str) -> Iterator[tuple[int, int, Strokes]]:
    member = f"pendigits-orig.{split}.Z"
    with ZipFile(archive) as source:
        packed = source.read(member)
    try:
        lines = subprocess.check_output(["gzip", "-dc"], input=packed, stderr=subprocess.PIPE).splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{archive}/{member}: не удалось распаковать UNIPEN ({error})") from error
    label = writer = None
    pen_down = False
    strokes = []
    for line_number, line in enumerate(lines, 1):
        try:
            fields = line.decode("ascii").split()
            if not fields:
                continue
            kind = fields[0]
            if kind == ".SEGMENT":
                if label is not None:
                    if pen_down or not strokes or writer is None:
                        raise ValueError("незавершённый сегмент UNIPEN")
                    yield writer, label, strokes
                label = UNIPEN_LABELS.get(fields[-1])
                if len(fields) < 3 or fields[1] != "DIGIT" or label is None:
                    raise ValueError("ожидается сегмент DIGIT с меткой от 0 до 9")
                strokes = []
                writer = None
            elif kind == ".COMMENT" and label is not None:
                if len(fields) < 3 or writer is not None:
                    raise ValueError("ожидается номер автора в .COMMENT")
                writer = int(fields[2])
            elif kind == ".PEN_DOWN":
                if label is None or writer is None or pen_down:
                    raise ValueError("неожиданный .PEN_DOWN")
                strokes.append([])
                pen_down = True
            elif kind == ".PEN_UP":
                if not pen_down or not strokes[-1]:
                    raise ValueError("неожиданный .PEN_UP или пустой штрих")
                pen_down = False
            elif not kind.startswith("."):
                if not pen_down:
                    raise ValueError("координаты вне штриха")
                x, y = map(int, fields)
                strokes[-1].append((x, -y))  # Tablet Y increases upwards.
        except ValueError as error:
            raise ValueError(f"{archive}/{member}:{line_number}: {error}") from error
    if label is not None:
        if pen_down or not strokes or writer is None:
            raise ValueError(f"{archive}/{member}:{len(lines) + 1}: незавершённый сегмент UNIPEN")
        yield writer, label, strokes


def uji_writer_records(archive: Path, split: str):
    member = "ujipenchars2.txt"
    with ZipFile(archive) as source:
        raw = source.read(member).splitlines()
    line_number = 0

    def parse_lines():
        nonlocal line_number
        for line_number, line in enumerate(raw, 1):
            yield line

    lines = parse_lines()
    for raw_line in lines:
        try:
            line = raw_line.decode("utf-8").strip()
            if not line or line.startswith("//"):
                continue
            kind, label, session = line.split()
            if kind != "WORD" or len(label) != 1:
                raise ValueError("ожидается WORD с меткой и сеансом")
            kind, count = next(lines).decode("utf-8").split()
            count = int(count)
            if kind != "NUMSTROKES" or count <= 0:
                raise ValueError("ожидается положительное число штрихов NUMSTROKES")
            # Convert tablet ink units to canvas pixels at 16 px/mm.
            units_per_mm = 152 if "_UPV_" in session else 100
            strokes = []
            for _ in range(count):
                header, separator, data = next(lines).decode("utf-8").partition("#")
                kind, size = header.split()
                values = data.split()
                if kind != "POINTS" or not separator:
                    raise ValueError("ожидается POINTS с разделителем #")
                if len(values) % 2:
                    raise ValueError("нечётное число координат")
                if int(size) <= 0 or len(values) != 2 * int(size):
                    raise ValueError("число координат не соответствует POINTS")
                coords = [int(value) * 16 / units_per_mm for value in values]
                strokes.append(list(zip(coords[::2], coords[1::2])))
        except StopIteration as error:
            raise ValueError(f"{archive}/{member}:{line_number + 1}: неожиданное окончание записи") from error
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{archive}/{member}:{line_number}: {error}") from error
        if label.isascii() and session.startswith(split + "_"):
            yield session.rsplit("-", 1)[0], label, strokes


def uji_records(archive: Path, split: str):
    for _, label, strokes in uji_writer_records(archive, split):
        yield label, strokes


def split_by_writer(rows, *, last_writers=0):
    rows = list(rows)
    if any(writer is None or (isinstance(writer, str) and not writer.strip()) for writer, _, _ in rows):
        raise ValueError("Пустой идентификатор автора")
    writers = sorted({writer for writer, _, _ in rows})
    if len(writers) < 2:
        raise ValueError("Для обучения и валидации нужны записи как минимум двух авторов")
    if not 0 <= last_writers < len(writers):
        raise ValueError("Число авторов валидации должно быть меньше общего числа авторов")
    held_out = set(
        writers[-last_writers:] if last_writers else Random(189).sample(writers, max(1, len(writers) // 5))
    )
    fit, validation = [], []
    for row in rows:
        (validation if row[0] in held_out else fit).append(row)
    return fit, validation


def split_uji(archive, *, full_train=False):
    rows = uji_writer_records(archive, "trn")
    return training_partitions(rows, archive, full_train=full_train)


def split_pendigits(archive, *, full_train=False):
    # Keep the original CNN training pool (writers 1–25 in the official archive).
    rows = pendigits_canvas_records(archive, "tra")
    return training_partitions(rows, archive, full_train=full_train, last_writers=5)


def training_partitions(rows, archive, *, full_train, last_writers=0):
    rows = list(rows)
    if not rows:
        raise ValueError(f"{archive}: обучающая выборка пуста")
    return (rows, []) if full_train else split_by_writer(rows, last_writers=last_writers)
