"""Shared writer holdout within each corpus's official training partition."""
from random import Random

from training import pendigits, uji


def split_by_writer(rows, *, last_writers=0):
    rows = list(rows)
    if any(writer is None or (isinstance(writer, str) and not writer.strip()) for writer, _, _ in rows):
        raise ValueError("Пустой идентификатор автора")
    writers = sorted({writer for writer, _, _ in rows})
    if len(writers) < 2:
        raise ValueError("Для обучения и валидации нужны записи как минимум двух авторов")
    if not 0 <= last_writers < len(writers):
        raise ValueError("Число авторов валидации должно быть меньше общего числа авторов")
    held_out = set(writers[-last_writers:] if last_writers else
                   Random(189).sample(writers, max(1, len(writers) // 5)))
    fit, validation = [], []
    for row in rows:
        (validation if row[0] in held_out else fit).append(row)
    return fit, validation


def split_uji(archive, *, full_train=False):
    rows = uji.writer_records(archive, "trn")
    return training_partitions(rows, archive, full_train=full_train)


def split_pendigits(archive, *, full_train=False):
    # Keep the original CNN training pool (writers 1–25 in the official archive).
    rows = pendigits.canvas_records(archive, "tra")
    return training_partitions(rows, archive, full_train=full_train, last_writers=5)


def training_partitions(rows, archive, *, full_train, last_writers=0):
    rows = list(rows)
    if not rows:
        raise ValueError(f"{archive}: обучающая выборка пуста")
    return (rows, []) if full_train else split_by_writer(rows, last_writers=last_writers)
