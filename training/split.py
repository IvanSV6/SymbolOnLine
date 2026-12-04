"""Shared writer holdout within each corpus's official training partition."""
from random import Random

from training import pendigits, uji


def split_by_writer(rows, *, last_writers=0):
    rows = list(rows)
    writers = sorted({writer for writer, _, _ in rows})
    held_out = set(writers[-last_writers:] if last_writers else
                   Random(189).sample(writers, max(1, len(writers) // 5)))
    fit, validation = [], []
    for row in rows:
        (validation if row[0] in held_out else fit).append(row)
    return fit, validation


def split_uji(archive):
    return split_by_writer(uji.writer_records(archive, "trn"))


def split_pendigits(archive):
    # Keep the original CNN training pool (writers 1–25 in the official archive).
    return split_by_writer(pendigits.records(archive, "tra"), last_writers=5)
