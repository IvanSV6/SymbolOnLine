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


def split_uji(archive, *, full_train=False):
    rows = uji.writer_records(archive, "trn")
    return (list(rows), []) if full_train else split_by_writer(rows)


def split_pendigits(archive, *, full_train=False):
    # Keep the original CNN training pool (writers 1–25 in the official archive).
    rows = pendigits.canvas_records(archive, "tra")
    return (list(rows), []) if full_train else split_by_writer(rows, last_writers=5)
