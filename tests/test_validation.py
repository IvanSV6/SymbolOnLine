import contextlib
import gzip
import io
import json
import sys
import unittest
from os import replace as replace_file
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from hybrid import HybridRecognizer, combine
from recognizer import (
    CYRILLIC,
    CYRILLIC_GUIDE_MODEL,
    FREE_SYMBOLS,
    GUIDE_MODEL,
    MODEL,
    SYMBOLS,
    Recognizer,
    guide_features,
    load_guide_weights,
)
from training import evaluate, pendigits, uji
from training.cyrillic_data import Record, read_records, write_records
from training.cyrillic_guides import load_partitions
from training.model_export import export_archive, export_pair
from training.split import split_by_writer
from trajectory import MODEL as GRU_MODEL
from trajectory import TrajectoryRecognizer, trajectory_features


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def test_bad_model_archives_report_the_path(self):
        cases = (
            (MODEL, Recognizer, "conv1.weight", None),
            (MODEL, Recognizer, "embed.weight", np.zeros((160, 1))),
            (MODEL, Recognizer, "labels", list(SYMBOLS[::-1])),
            (MODEL, Recognizer, "labels", list(SYMBOLS[:-1] + SYMBOLS[0])),
            (MODEL, Recognizer, "head.bias", np.full(len(SYMBOLS), np.nan)),
            (MODEL, Recognizer, "free.head.bias", np.zeros(71)),
            (GRU_MODEL, TrajectoryRecognizer, "gru.bias_hh_l0", np.zeros((3, 64))),
            (GRU_MODEL, TrajectoryRecognizer, "guide.2.bias", None),
            (GRU_MODEL, TrajectoryRecognizer, "step", np.array(0.0)),
            (GRU_MODEL, TrajectoryRecognizer, "guided_weight", np.array(np.inf)),
            (GUIDE_MODEL, lambda path: load_guide_weights(path, SYMBOLS), "strength", None),
            (
                GUIDE_MODEL,
                lambda path: load_guide_weights(path, SYMBOLS),
                "output.weight",
                np.zeros((24, 78)),
            ),
            (CYRILLIC_GUIDE_MODEL, lambda path: load_guide_weights(path, CYRILLIC), "labels", None),
            (CYRILLIC_GUIDE_MODEL, lambda path: load_guide_weights(path, CYRILLIC), "group_strengths", None),
        )
        path = self.directory / "bad.npz"
        for source, load, key, value in cases:
            with self.subTest(source=source.name, key=key, remove=value is None):
                with np.load(source, allow_pickle=False) as archive:
                    weights = dict(archive)
                if value is None:
                    del weights[key]
                else:
                    weights[key] = value
                np.savez_compressed(path, **weights)
                with self.assertRaisesRegex(ValueError, "bad[.]npz"):
                    load(path)
        path.write_bytes(b"PK\x03\x04truncated")
        with self.assertRaisesRegex(ValueError, "bad[.]npz"):
            Recognizer(path)

    def test_single_archive_is_validated_before_atomic_replacement(self):
        path = self.directory / "model.npz"
        before = b"previous archive"
        path.write_bytes(before)

        def fail(candidate):
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(candidate.parent.parent, path.parent)
            with np.load(candidate, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["data"], [1, 2])
            raise ValueError("invalid candidate")

        with self.assertRaisesRegex(ValueError, "invalid candidate"):
            export_archive(path, fail, data=[1, 2])
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.directory.iterdir()), [path])
        with np.load(MODEL, allow_pickle=False) as archive:
            export_archive(path, Recognizer, **dict(archive))
        self.assertEqual(Recognizer(path).alphabet, SYMBOLS)

    def test_complete_legacy_free_heads_can_still_be_loaded(self):
        drawing = [[(10, 10), (15, 20)]]
        for load, source in ((Recognizer, MODEL), (TrajectoryRecognizer, GRU_MODEL)):
            with self.subTest(model=load.__name__), np.load(source, allow_pickle=False) as archive:
                weights = dict(archive)
                classes = len(FREE_SYMBOLS)
                inputs = weights["head.weight"].shape[1]
                weights.update(
                    {
                        "free.labels": list(FREE_SYMBOLS),
                        "free.head.weight": np.zeros((classes, inputs), dtype=np.float32),
                        "free.head.bias": np.zeros(classes, dtype=np.float32),
                        "free.hidden.weight": np.zeros((1, inputs), dtype=np.float32),
                        "free.hidden.bias": np.zeros(1, dtype=np.float32),
                        "free.output.weight": np.zeros((classes, 1), dtype=np.float32),
                        "free.output.bias": np.zeros(classes, dtype=np.float32),
                    }
                )
                path = self.directory / source.name
                np.savez_compressed(path, **weights)
                model = load(path)
                self.assertTrue(model.has_free_head)
                self.assertEqual(set(model.free_probabilities(drawing)), set(FREE_SYMBOLS))

    def test_paired_export_validates_both_archives_and_rolls_back_on_replacement_failure(self):
        image, trajectory = self.directory / "image.npz", self.directory / "trajectory.npz"
        image.write_bytes(b"old guide weights")
        trajectory.write_bytes(b"old trajectory weights")
        before = {path: path.read_bytes() for path in (image, trajectory)}

        def verify_staging(gru_candidate, guide_candidate):
            self.assertEqual({path: path.read_bytes() for path in before}, before)
            load_guide_weights(guide_candidate, CYRILLIC)
            TrajectoryRecognizer(gru_candidate)

        with (
            np.load(CYRILLIC_GUIDE_MODEL, allow_pickle=False) as guide_weights,
            np.load(GRU_MODEL.with_name("cyrillic_trajectory.npz"), allow_pickle=False) as gru_weights,
        ):
            guides, gru = dict(guide_weights), dict(gru_weights)
        with self.assertRaisesRegex(ValueError, "guided_weight"):
            export_pair((trajectory, {**gru, "guided_weight": -1}), (image, guides), verify_staging)
        self.assertEqual({path: path.read_bytes() for path in before}, before)

        def fail_second_replace(source, destination):
            if destination == image:
                raise PermissionError("locked guide archive")
            return replace_file(source, destination)

        with (
            patch("training.model_export.os.replace", side_effect=fail_second_replace),
            self.assertRaisesRegex(PermissionError, "locked guide archive"),
        ):
            export_pair((trajectory, gru), (image, guides), verify_staging)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertCountEqual(self.directory.iterdir(), before.keys())
        export_pair((trajectory, gru), (image, guides), verify_staging)
        self.assertEqual(TrajectoryRecognizer(trajectory).alphabet, CYRILLIC)
        self.assertIsNotNone(load_guide_weights(image, CYRILLIC))

    def test_nonfinite_coordinates_and_guide_feature_overflow(self):
        image, trajectory = Recognizer(), TrajectoryRecognizer()
        for model in (image, trajectory, HybridRecognizer(image, trajectory)):
            for point in ((np.inf, 25), (30, np.nan)):
                with self.subTest(model=type(model).__name__, point=point):
                    with self.assertRaisesRegex(ValueError, "координаты"):
                        model.predict_probabilities([[point]])
            with self.assertRaisesRegex(ValueError, "признаки разлиновки"):
                model.predict_probabilities([[(0, 0), (1, 1)]], guides=(0, 1e-50))
        with self.assertRaisesRegex(ValueError, "координаты"):
            guide_features([[(np.nan, 10)]], (0, 20))

    def test_invalid_steps_weights_and_fusion_total(self):
        for step in (0, -1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "Шаг траектории"):
                trajectory_features([[(0, 0), (1, 1)]], step=step)
        for weight in (-0.1, 1.1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "Вес"):
                combine({"A": 1.0}, {"A": 1.0}, weight)
        with self.assertRaisesRegex(ValueError, "сумма"):
            combine({"A": 1.0, "B": 0.0}, {"A": 0.0, "B": 1.0}, 0.5)
        with self.assertRaisesRegex(ValueError, "Метки"):
            combine({"A": 1.0}, {"B": 1.0}, 0.5)

    def test_jsonl_errors_include_path_line_and_cause(self):
        path = self.directory / "rows.jsonl"
        row = dict(
            label=":", strokes=[[[10, 10]], [[10, 30]]], writer_id="writer", split="train", source="custom"
        )
        first = json.dumps(row).encode("utf-8")
        malformed = (
            (b"{", "Expecting"),
            (b"\xff", "utf-8"),
            (json.dumps({**row, "split": "invalid"}).encode(), "выборка"),
            (json.dumps({**row, "strokes": [[[10, float("nan")]]]}).encode(), "координаты"),
        )
        for data, reason in malformed:
            with self.subTest(reason=reason):
                path.write_bytes(first + b"\n" + data)
                with self.assertRaisesRegex(ValueError, f"rows[.]jsonl:2: .*{reason}"):
                    list(read_records(path))

    def test_training_partitions_warn_on_missing_custom_and_reject_writer_overlap(self):
        strokes = [[(10, 10), (15, 20)]]
        for split in ("train", "val", "test"):
            write_records(
                self.directory / f"{split}.jsonl",
                [Record("И", strokes, f"writer:{split}", "synthetic", split)],
            )
        custom = self.directory / "custom"
        with self.assertWarnsRegex(UserWarning, "custom.*отсутствует"):
            load_partitions(self.directory, custom)
        write_records(custom / "samples.jsonl", [Record("И", strokes, "writer:val", "custom", "train")])
        with self.assertRaisesRegex(ValueError, "встречается в нескольких выборках"):
            load_partitions(self.directory, custom)

    def test_uji_reports_odd_coordinates_and_truncated_stroke(self):
        path = self.directory / "uji.zip"
        for body, reason in (
            ("  POINTS 2 # 10 20 30\n", ":3: нечётное"),
            ("  POINTS 2 # 10 20\n", ":3: число координат"),
            ("", ":3: неожиданное окончание"),
        ):
            with self.subTest(body=body):
                with ZipFile(path, "w") as archive:
                    archive.writestr("ujipenchars2.txt", "WORD A trn_UJI_W01-01\n  NUMSTROKES 1\n" + body)
                with self.assertRaisesRegex(ValueError, f"uji[.]zip/ujipenchars2[.]txt{reason}"):
                    list(uji.writer_records(path, "trn"))

    def test_pendigits_reports_unfinished_segment_and_coordinates_outside_stroke(self):
        path = self.directory / "pen.zip"
        prefix = b'.SEGMENT DIGIT 0 ? "7"\n.COMMENT 7 12 224\n'
        for body, reason in (
            (b".PEN_DOWN\n10 20\n", ":5: незавершённый"),
            (b"10 20\n", ":3: координаты вне штриха"),
        ):
            with self.subTest(body=body):
                with ZipFile(path, "w") as archive:
                    archive.writestr("pendigits-orig.tra.Z", gzip.compress(prefix + body))
                with patch("training.pendigits.subprocess.check_output", return_value=prefix + body):
                    with self.assertRaisesRegex(ValueError, f"pen[.]zip/pendigits-orig[.]tra[.]Z{reason}"):
                        list(pendigits.records(path, "tra"))

    def test_writer_split_rejects_empty_data_and_empty_writer(self):
        with self.assertRaisesRegex(ValueError, "как минимум двух авторов"):
            split_by_writer([])
        with self.assertRaisesRegex(ValueError, "Пустой идентификатор"):
            split_by_writer([(" ", "А", [[(1, 2)]])])

    def test_evaluate_rejects_empty_corpora_before_computing_metrics(self):
        for flags in ([], ["--baseline"], ["--uji"]):
            with self.subTest(flags=flags), patch.object(sys, "argv", ["evaluate", "empty.zip", *flags]):
                with (
                    patch("training.evaluate.uji.records", return_value=[]),
                    patch("training.evaluate.pendigits.records", return_value=[]),
                    patch("training.evaluate.pendigits.canvas_records", return_value=[]),
                    contextlib.redirect_stderr(io.StringIO()) as stderr,
                    self.assertRaises(SystemExit) as error,
                ):
                    evaluate.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("empty.zip: тестовая выборка пуста", stderr.getvalue())
