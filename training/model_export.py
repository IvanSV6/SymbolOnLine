"""Stage model archives next to their destination before replacing any outputs."""

import os
from contextlib import contextmanager
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np

CANDIDATES = Path(__file__).resolve().parents[1] / "artifacts" / "candidates"


@contextmanager
def temporary_archive(output, arrays):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        candidate = Path(directory) / output.name
        with candidate.open("wb") as file:
            np.savez_compressed(file, **arrays)
        yield candidate


def export_archive(output, validate, **arrays):
    with temporary_archive(output, arrays) as candidate:
        validate(candidate)
        os.replace(candidate, output)


def export_pair(first, second, validate):
    first_path, first_arrays = first
    second_path, second_arrays = second
    with (
        temporary_archive(first_path, first_arrays) as first_candidate,
        temporary_archive(second_path, second_arrays) as second_candidate,
    ):
        validate(first_candidate, second_candidate)
        backup = first_candidate.with_suffix(".backup")
        if first_path.exists():
            copy2(first_path, backup)
        os.replace(first_candidate, first_path)
        try:
            os.replace(second_candidate, second_path)
        except OSError:
            if backup.exists():
                os.replace(backup, first_path)
            else:
                first_path.unlink()
            raise
