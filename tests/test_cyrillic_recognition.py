import tempfile
import unittest
from pathlib import Path
from string import digits

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from hybrid import HybridRecognizer
from main import MainWindow
from recognizer import (CYRILLIC, CYRILLIC_GROUPS, MODELS_DIR, WRITING_GUIDES, Recognizer,
                        answer_probabilities, rank_answers, rasterize)
from samples import DEMO
from training.cyrillic_data import Record, base_records, custom_records, write_records
from trajectory import TrajectoryRecognizer, trajectory_features


class CyrillicRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = Recognizer(MODELS_DIR / "cyrillic_symbols.npz")
        cls.gru = TrajectoryRecognizer(MODELS_DIR / "cyrillic_trajectory.npz")
        cls.hybrid = HybridRecognizer(cls.image, cls.gru)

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
            self.assertEqual(base_records("train", directory) + custom_records("train", custom_dir), [base, train])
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
                    scores = answer_probabilities(model, drawing, alphabet)
                    self.assertEqual(set(scores), set(alphabet))
                    self.assertAlmostEqual(sum(scores.values()), 1)
                    self.assertEqual(scores, answer_probabilities(model, drawing, alphabet, guides=WRITING_GUIDES))
            for group in ("Все символы", "Знаки"):
                self.assertEqual(model.predict_probabilities([[(41, 90)]], CYRILLIC_GROUPS[group])["."], 1)
        self.assertNotIn("guide_weights", self.image.__dict__)

    def test_exactly_twenty_two_double_answers(self):
        pairs = {tuple(c + c.lower()) for c in "ОСКПШЩМНЖХИЛЦЭЮЯЪЫЬЙФЧ"}
        scores = dict.fromkeys(CYRILLIC, 1 / 92)
        ranked = rank_answers(scores, CYRILLIC)
        self.assertEqual(ranked, rank_answers(scores))
        self.assertEqual(len(ranked), 70)
        self.assertEqual({pair for pair, _ in ranked if len(pair) == 2}, pairs)
        self.assertAlmostEqual(sum(value for _, value in ranked), 1)
        for upper, lower in pairs:
            scores = {upper: .26, lower: .26, "0": .48}
            self.assertEqual(rank_answers(scores, CYRILLIC)[0], ((upper, lower), .52))
        for upper in "ЁВЗТ":
            scores = {upper: .26, upper.lower(): .25, "0": .49}
            self.assertEqual(rank_answers(scores, CYRILLIC),
                             [(("0",), .49), ((upper,), .26), ((upper.lower(),), .25)])

    def test_small_digits(self):
        for label, variants in DEMO.items():
            for drawing in variants:
                with self.subTest(label=label):
                    scores = self.hybrid.predict_probabilities(drawing, digits)
                    self.assertEqual(max(scores, key=scores.get), label)
                    self.assertEqual(rank_answers(answer_probabilities(self.hybrid, drawing))[0][0], (label,))

    def test_window_language_switch_and_clear(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        window.model.setCurrentText("Гибридная")
        window.guide_toggle.click()
        window.language.setCurrentText("Кириллица")
        self.assertFalse(window.guide_toggle.isEnabled())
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
        self.assertEqual(window.group.currentText(), "Знаки")
        self.assertTrue(window.guide_toggle.isEnabled())
        self.assertEqual(window.canvas.guides, WRITING_GUIDES)
        self.assertEqual(window.result.text(), ".")
        clear = next(button for button in window.findChildren(QPushButton) if button.text() == "Очистить")
        QTest.mouseClick(clear, left)
        app.processEvents()
        self.assertEqual(window.canvas.strokes, [])
        self.assertEqual(window.result.text(), "—")
