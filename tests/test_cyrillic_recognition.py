import tempfile
import unittest
from collections import Counter
from pathlib import Path
from random import Random
from string import digits
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from alphabets import CYRILLIC, CYRILLIC_GROUPS, MODELS_DIR, WRITING_GUIDES
from hybrid import HybridRecognizer
from main import MainWindow
from recognizer import (
    Recognizer,
    rank_answers,
    rasterize,
)
from samples import DEMO
from training.benchmark_cyrillic import predictions
from training.cyrillic_data import (
    Record,
    base_records,
    custom_records,
    write_records,
)
from training.cyrillic_geometry import synthetic_strokes
from trajectory import TrajectoryRecognizer, trajectory_features


class CyrillicRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.image = Recognizer(MODELS_DIR / "cyrillic_symbols.npz")
        cls.gru = TrajectoryRecognizer(MODELS_DIR / "cyrillic_trajectory.npz")
        cls.hybrid = HybridRecognizer(cls.image, cls.gru)

    def test_cyrillic_benchmark_uses_the_hybrid_for_guided_signs(self):
        tap = Record(".", [[(41, 90)]], "custom:A", "custom", "test", guides=WRITING_GUIDES)
        signs = CYRILLIC_GROUPS["Знаки"]
        with patch.object(
            self.hybrid, "predict_probabilities", wraps=self.hybrid.predict_probabilities
        ) as predict:
            results = predictions([tap], self.hybrid, alphabet=signs, guided=True)
        predict.assert_called_once_with(tap.strokes, signs, guides=WRITING_GUIDES)
        self.assertEqual(results[self.hybrid.guided_weight], [(".", ".", ".")])

    def test_splits_with_custom_train_already_in_base_file(self):
        drawing = [[(10, 10), (40, 50)]]
        base = Record("И", drawing, "synthetic:A", "synthetic", "train")
        train = Record("И", drawing, "custom:B", "custom", "train")
        test = Record("Й", drawing, "custom:C", "custom", "test")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            custom_dir = directory / "mouse"
            write_records(custom_dir / "mixed.jsonl", [test, train])
            write_records(directory / "train.jsonl", [base, train])
            self.assertEqual(
                base_records("train", directory) + custom_records("train", custom_dir), [base, train]
            )
            self.assertEqual(custom_records("test", custom_dir), [test])
            write_records(directory / "val.jsonl", [test])
            with self.assertRaises(ValueError):
                base_records("val", directory)

    def test_dense_stem_and_two_mouse_dots(self):
        stem = [(20, y) for y in np.linspace(40, 100, 1001) for _ in range(2)]
        drawing = [stem, [(10, 20)], [(30, 20)]]
        image = rasterize(drawing)
        self.assertTrue(image[:7, :15].any())
        self.assertTrue(image[:7, 17:].any())
        features = trajectory_features(drawing)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(sum(features[:, 4]), 3)
        np.testing.assert_array_equal(features[-2:, 4], 1)
        self.assertGreater(features[-1, 0], features[-2, 0])
        self.assertTrue(np.isfinite(rasterize([[(2, 3)]], min_span=60)).all())
        self.assertEqual(trajectory_features([[(2, 3)]]).shape, (1, 5))

    def test_class_inventory_groups_and_guides(self):
        self.assertEqual(len(set(CYRILLIC)), 92)
        drawing = [[(10, 10), (20, 50), (30, 10)]]
        for model in (self.image, self.gru, self.hybrid):
            self.assertEqual(model.alphabet, CYRILLIC)
            for alphabet in CYRILLIC_GROUPS.values():
                with self.subTest(model=type(model).__name__, alphabet=alphabet):
                    scores = model.predict_probabilities(drawing, alphabet)
                    self.assertEqual(set(scores), set(alphabet))
                    self.assertAlmostEqual(sum(scores.values()), 1)
                    guided = model.predict_probabilities(drawing, alphabet, guides=WRITING_GUIDES)
                    self.assertEqual(set(guided), set(alphabet))
                    self.assertAlmostEqual(sum(guided.values()), 1)
                    self.assertEqual(scores == guided, alphabet == digits and model is not self.hybrid)
            for group in ("Все символы", "Знаки"):
                for guides in (None, WRITING_GUIDES):
                    click = model.predict_probabilities([[(41, 90)]], CYRILLIC_GROUPS[group], guides=guides)
                    self.assertEqual(click["."], 1)
        self.assertEqual("".join(self.image.guide_weights["labels"]), CYRILLIC)
        self.assertEqual(self.image.guide_weights["output.weight"].shape[0], 92)
        self.assertEqual(self.gru.weights["guide.2.weight"].shape[0], 92)
        self.assertEqual(self.hybrid.guided_weight, self.gru.weights["guided_weight"])

    def test_exactly_twenty_two_double_answers(self):
        pairs = {tuple(c + c.lower()) for c in "ОСКПШЩМНЖХИЛЦЭЮЯЪЫЬЙФЧ"}
        scores = dict.fromkeys(CYRILLIC, 1 / 92)
        ranked = rank_answers(scores, CYRILLIC)
        self.assertEqual(ranked, rank_answers(scores))
        self.assertEqual(len(ranked), 70)
        self.assertEqual({pair for pair, _ in ranked if len(pair) == 2}, pairs)
        self.assertAlmostEqual(sum(value for _, value in ranked), 1)
        guided = rank_answers(scores, CYRILLIC, guides=WRITING_GUIDES)
        self.assertEqual(len(guided), 92)
        self.assertTrue(all(len(labels) == 1 for labels, _ in guided))
        for upper, lower in pairs:
            scores = {upper: 0.26, lower: 0.26, "0": 0.48}
            self.assertEqual(rank_answers(scores, CYRILLIC)[0], ((upper, lower), 0.52))
        for upper in "ЁВЗТ":
            scores = {upper: 0.26, upper.lower(): 0.25, "0": 0.49}
            self.assertEqual(
                rank_answers(scores, CYRILLIC), [(("0",), 0.49), ((upper,), 0.26), ((upper.lower(),), 0.25)]
            )

    def test_small_digits(self):
        for label, variants in DEMO.items():
            for drawing in variants:
                with self.subTest(label=label):
                    scores = self.hybrid.predict_probabilities(drawing, digits)
                    self.assertEqual(max(scores, key=scores.get), label)
                    self.assertEqual(rank_answers(self.hybrid.predict_probabilities(drawing))[0][0], (label,))

    def test_same_contour_can_give_either_case(self):
        top, baseline = WRITING_GUIDES
        for upper in "ОСКПЪЫЬ":
            strokes = synthetic_strokes(upper, "print", (1, 1, 0, 2, 0, False, False), Random(2))
            points = np.concatenate(strokes)
            for label, height in ((upper, 1.20), (upper.lower(), 0.50)):
                scale = height * (baseline - top) / np.ptp(points[:, 1])
                drawing = [
                    [
                        (100 + scale * (x - points[:, 0].min()), baseline + scale * (y - points[:, 1].max()))
                        for x, y in path
                    ]
                    for path in strokes
                ]
                with self.subTest(label=label):
                    scores = self.hybrid.predict_probabilities(drawing, guides=WRITING_GUIDES)
                    self.assertEqual(rank_answers(scores, guides=WRITING_GUIDES)[0][0], (label,))

    def test_apostrophe_and_comma_at_different_heights(self):
        for label, y in (("'", 100), (",", 196)):
            drawing = [[(100, y), (96, y + 7), (93, y + 15), (91, y + 20), (87, y + 26)]]
            for model in (self.image, self.gru, self.hybrid):
                with self.subTest(label=label, model=type(model).__name__):
                    scores = model.predict_probabilities(drawing, guides=WRITING_GUIDES)
                    self.assertEqual(max(scores, key=scores.get), label)

    def test_window_language_switch_and_clear(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        window.model.setCurrentText("Гибридная")
        window.guide_toggle.click()
        window.language.setCurrentText("Кириллица")
        self.assertTrue(window.guide_toggle.isEnabled())
        self.assertFalse(window.guide_toggle.isChecked())
        self.assertIsNone(window.canvas.guides)
        left = Qt.MouseButton.LeftButton
        QTest.mouseClick(window.canvas, left, pos=QPoint(35, 40))
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), left)
        for i in range(3):
            window.model.setCurrentIndex(i)
            window.group.setCurrentText("Все символы")
            self.assertEqual(window.result.text(), ".")
            window.group.setCurrentText("Знаки")
            self.assertEqual(window.result.text(), ".")
        window.group.setCurrentText("Цифры")
        for path in DEMO["7"][0]:
            points = [QPoint(30 + x, 30 + y) for x, y in path]
            QTest.mousePress(window.canvas, left, pos=points[0])
            for point in points[1:-1]:
                QTest.mouseMove(window.canvas, point)
            QTest.mouseRelease(window.canvas, left, pos=points[-1])
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), left)
        self.assertEqual(window.result.text(), "7")
        window.group.setCurrentText("Знаки")
        QTest.mouseClick(window.canvas, left, pos=QPoint(35, 40))
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), left)
        window.language.setCurrentText("Латиница")
        self.assertEqual(window.group.currentText(), "Все символы")
        self.assertTrue(window.guide_toggle.isEnabled())
        self.assertEqual(window.canvas.guides, WRITING_GUIDES)
        self.assertEqual(window.result.text(), ".")
        clear = next(button for button in window.findChildren(QPushButton) if button.text() == "Очистить")
        QTest.mouseClick(clear, left)
        self.app.processEvents()
        self.assertEqual(window.canvas.strokes, [])
        self.assertEqual(window.result.text(), "—")

    def test_window_groups_and_first_language_switch(self):
        for latin, cyrillic in (("A–Z", "А–Я"), ("a–z", "а–я")):
            with self.subTest(group=latin):
                window = MainWindow()
                self.addCleanup(window.close)
                names = ["Все символы", "Буквы", "A–Z", "a–z", "Цифры", "Знаки"]
                self.assertEqual([window.group.itemText(i) for i in range(window.group.count())], names)
                window.group.setCurrentText(latin)
                window.language.setCurrentIndex(1)
                names[2:4] = ["А–Я", "а–я"]
                self.assertEqual([window.group.itemText(i) for i in range(window.group.count())], names)
                self.assertEqual(window.group.currentText(), cyrillic)
                self.assertIn("Ё" if latin == "A–Z" else "ё", window.group.currentData())

    def test_window_caches_models_and_restores_groups_per_language(self):
        with patch("model_archive.np.load", wraps=np.load) as load:
            window = MainWindow()
            self.addCleanup(window.close)
            window.model.setCurrentIndex(2)
            window.group.setCurrentText("a–z")
            window.guide_toggle.setChecked(True)
            window.canvas.strokes = [[(80, 120), (120, 170), (90, 200)]]
            window.recognize()
            window.language.setCurrentIndex(1)
            self.assertEqual(window.group.currentText(), "а–я")
            window.guide_toggle.setChecked(True)
            window.group.setCurrentText("Цифры")
            for _ in range(2):
                window.language.setCurrentIndex(0)
                self.assertEqual(window.group.currentText(), "a–z")
                window.language.setCurrentIndex(1)
                self.assertEqual(window.group.currentText(), "Цифры")
        self.assertEqual(
            Counter(Path(call.args[0].name).name for call in load.call_args_list),
            dict.fromkeys((path.name for path in MODELS_DIR.glob("*.npz")), 1),
        )

    def test_window_falls_back_to_cnn_without_a_nested_model_change(self):
        window = MainWindow(trajectory_model=MODELS_DIR / "cyrillic_trajectory.npz")
        self.addCleanup(window.close)
        window.canvas.strokes = [[(41, 90)]]
        window.recognize()
        changes = []
        window.model.currentIndexChanged.connect(changes.append)
        window.model.setCurrentIndex(2)
        self.assertEqual(changes, [2])
        self.assertEqual(window.model.currentIndex(), 0)
        self.assertIsNone(window.trajectory_recognizer)
        self.assertIsNone(window.hybrid_recognizer)
        self.assertEqual(window.result.text(), ".")
        self.assertIn("cyrillic_trajectory.npz", window.status.text())

    def test_window_recalculates_cyrillic_without_loading_latin_guides(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.recognizer.guide_path = Path("missing-latin-guides.npz")
        window.language.setCurrentText("Кириллица")
        window.model.setCurrentText("Гибридная")
        window.canvas.strokes = [
            [
                (200 + 23.2 * np.cos(t), 181.15 + 22.05 * np.sin(t))
                for t in np.linspace(-np.pi / 2, 3 * np.pi / 2, 61)
            ]
        ]
        window.recognize()
        self.assertEqual(window.result.text(), "О/о")
        window.guide_toggle.setChecked(True)
        self.assertEqual(window.canvas.guides, WRITING_GUIDES)
        self.assertEqual(window.result.text(), "о")
        window.language.setCurrentText("Латиница")
        self.assertFalse(window.guide_toggle.isChecked())
        window.language.setCurrentText("Кириллица")
        self.assertTrue(window.guide_toggle.isChecked())
        self.assertEqual(window.result.text(), "о")
        window.guide_toggle.setChecked(False)
        self.assertEqual(window.result.text(), "О/о")
