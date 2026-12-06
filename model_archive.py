"""Read numeric model parameters and check their inference contracts."""

from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np


def read_archive(path):
    try:
        with open(path, "rb") as source, np.load(source, allow_pickle=False) as archive:
            return dict(archive)
    except (OSError, EOFError, ValueError, TypeError, BadZipFile, NotImplementedError, ZlibError) as error:
        raise ValueError(f"{path}: не удалось прочитать архив модели ({error})") from error


def parameter(weights, path, key, shape):
    array = weights.get(key)
    if array is None:
        raise ValueError(f"{path}: отсутствует параметр {key}")
    if array.ndim != len(shape) or any(
        size == 0 or (expected is not None and size != expected) for size, expected in zip(array.shape, shape)
    ):
        raise ValueError(f"{path}: неверная форма параметра {key}: {array.shape}, ожидается {shape}")
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{path}: параметр {key} должен содержать конечные действительные числа")
    return array


def read_alphabet(weights, path, *allowed, key="labels"):
    labels = weights.get(key)
    if labels is not None and labels.ndim == 1 and labels.dtype.kind == "U":
        for alphabet in allowed:
            if np.array_equal(labels, list(alphabet)):
                return alphabet
    raise ValueError(f"{path}: неверный состав или порядок меток {key}")


def validate_free_head(weights, path, input_size, alphabet):
    if any(key.startswith("free.") for key in weights):
        read_alphabet(weights, path, alphabet, key="free.labels")
        classes = len(alphabet)
        parameter(weights, path, "free.head.weight", (classes, input_size))
        parameter(weights, path, "free.head.bias", (classes,))
        hidden, _ = parameter(weights, path, "free.hidden.weight", (None, input_size)).shape
        parameter(weights, path, "free.hidden.bias", (hidden,))
        parameter(weights, path, "free.output.weight", (classes, hidden))
        parameter(weights, path, "free.output.bias", (classes,))


def validate_guide_branch(weights, path, alphabet, hidden_layer, output_layer):
    hidden, _ = parameter(weights, path, f"{hidden_layer}.weight", (None, 2)).shape
    parameter(weights, path, f"{hidden_layer}.bias", (hidden,))
    parameter(weights, path, f"{output_layer}.weight", (len(alphabet), hidden))
    parameter(weights, path, f"{output_layer}.bias", (len(alphabet),))
    parameter(weights, path, "strength", ())
    if "guide_groups" in weights or "group_strengths" in weights:
        groups = weights.get("guide_groups")
        if (
            groups is None
            or groups.ndim != 1
            or groups.dtype.kind != "U"
            or not all(groups)
            or sorted("".join(groups)) != sorted(alphabet)
        ):
            raise ValueError(f"{path}: параметр guide_groups должен разделять метки модели на группы")
        parameter(weights, path, "group_strengths", groups.shape)
