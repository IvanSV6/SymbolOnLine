"""Read the original UNIPEN trajectories (gzip -dc also reads Unix compress)."""

import subprocess
import zipfile
from collections.abc import Iterator
from pathlib import Path
from string import digits

from recognizer import Strokes

UNIPEN_LABELS = {f'"{digit}"': int(digit) for digit in digits}


def canvas_coordinates(strokes: Strokes):
    """Map the 500-unit box to the UJI canvas scale after flipping the Y axis."""
    scale = 326.4 / 500
    return [[(x * scale, (y + 500) * scale) for x, y in stroke] for stroke in strokes]


def canvas_records(archive: Path, split: str) -> Iterator[tuple[int, int, Strokes]]:
    for writer, label, strokes in records(archive, split):
        yield writer, label, canvas_coordinates(strokes)


def records(archive: Path, split: str) -> Iterator[tuple[int, int, Strokes]]:
    member = f"pendigits-orig.{split}.Z"
    with zipfile.ZipFile(archive) as source:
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
