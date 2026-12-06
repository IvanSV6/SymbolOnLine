"""Read ASCII characters from the UJIpenchars2 writer-independent split."""

from pathlib import Path
from zipfile import ZipFile


def writer_records(archive: Path, split: str):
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


def records(archive: Path, split: str):
    for _, label, strokes in writer_records(archive, split):
        yield label, strokes
