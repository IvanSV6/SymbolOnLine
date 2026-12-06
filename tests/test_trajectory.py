import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from hybrid import HybridRecognizer
from main import MainWindow
from recognizer import (
    FREE_SYMBOLS,
    GROUPS,
    PUNCTUATION,
    SYMBOLS,
    WRITING_GUIDES,
    Recognizer,
    answer_probabilities,
)
from trajectory import TrajectoryRecognizer, trajectory_features


class TrajectoryTests(unittest.TestCase):
    def test_learned_free_head_routes_only_free_auto_mode(self):
        image, trajectory = Recognizer(), TrajectoryRecognizer()
        for model in (image, trajectory):
            width = model.weights["head.weight"].shape[1]
            head = np.zeros(len(FREE_SYMBOLS))
            head[FREE_SYMBOLS.index("Z")] = 10
            model.weights.update(
                {
                    "free.labels": np.array(list(FREE_SYMBOLS)),
                    "free.head.weight": np.zeros((len(FREE_SYMBOLS), width)),
                    "free.head.bias": head,
                    "free.hidden.weight": np.zeros((1, width)),
                    "free.hidden.bias": np.zeros(1),
                    "free.output.weight": np.zeros((len(FREE_SYMBOLS), 1)),
                    "free.output.bias": np.zeros(len(FREE_SYMBOLS)),
                }
            )
        strokes = [[(20, 33), (75, 40), (36, 110)]]
        for model in (image, trajectory, HybridRecognizer(image, trajectory)):
            with self.subTest(model=type(model).__name__):
                free = answer_probabilities(model, strokes)
                self.assertEqual(set(free), set(FREE_SYMBOLS))
                self.assertEqual(max(free, key=free.get), "Z")
                self.assertAlmostEqual(sum(free.values()), 1)
                for alphabet, guides in ((SYMBOLS, WRITING_GUIDES), (GROUPS["a–z"], None)):
                    expected = model.predict_probabilities(strokes, alphabet, guides=guides)
                    self.assertEqual(answer_probabilities(model, strokes, alphabet, guides=guides), expected)

    def test_hybrid_probabilities(self):
        image, trajectory = Recognizer(), TrajectoryRecognizer()
        hybrid = HybridRecognizer(image, trajectory)
        strokes = [[(64, 80), (46, 160), (60, 170)], [(60, 120)]]
        for alphabet in GROUPS.values():
            for guides, weight in ((None, 0.5), (WRITING_GUIDES, 0.4)):
                result = hybrid.predict_probabilities(strokes, alphabet, guides=guides)
                self.assertEqual(set(result), set(alphabet))
                distributions = [
                    m.predict_probabilities(strokes, alphabet, guides=guides) for m in (image, trajectory)
                ]
                a, b = [np.array([p[c] for c in alphabet]) for p in distributions]
                expected = np.exp((1 - weight) * np.log(a) + weight * np.log(b))
                np.testing.assert_allclose([result[c] for c in alphabet], expected / expected.sum())
        for alphabet in (PUNCTUATION, SYMBOLS):
            self.assertEqual(hybrid.predict_probabilities([[(20, 33)]], alphabet)["."], 1)

    def test_features(self):
        drawing = [[(10, 0), (10, 0), (10, 60)], [(30, 0)]]
        rows = trajectory_features(drawing)
        self.assertEqual(rows.shape, (34, 5))
        np.testing.assert_array_equal(np.flatnonzero(rows[:, 4]), [0, 33])
        np.testing.assert_allclose(rows[[0, -1], 2:4], 0)
        np.testing.assert_allclose(rows[1:33, 3], 1 / 32)
        np.testing.assert_allclose(rows[32, :2], [-1 / 6, 0.5])
        reversed_rows = trajectory_features([drawing[0][::-1], drawing[1]])
        self.assertLess(reversed_rows[1, 3], 0)
        for invalid in ([], [[]], [[(0, np.nan)]]):
            with self.assertRaises(ValueError):
                trajectory_features(invalid)

    def test_groups_and_guides(self):
        model = TrajectoryRecognizer()
        for guides in (None, WRITING_GUIDES):
            for alphabet in (SYMBOLS, PUNCTUATION):
                probs = model.predict_probabilities([[(20, 33)]], alphabet, guides=guides)
                self.assertEqual(probs["."], 1)
        drawing = [[(50, 20), (53, 65)], [(60, 25)]]
        for alphabet in GROUPS.values():
            free = model.predict_probabilities(drawing, alphabet)
            guided = model.predict_probabilities(drawing, alphabet, guides=WRITING_GUIDES)
            self.assertEqual(set(guided), set(alphabet))
            self.assertAlmostEqual(sum(guided.values()), 1)
            self.assertNotEqual(free, guided)

    def test_model_switch_in_window(self):
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        canvas = window.canvas
        left = Qt.MouseButton.LeftButton
        self.assertEqual(
            [window.model.itemText(i) for i in range(window.model.count())],
            ["По изображению", "По траектории", "Гибридная"],
        )
        self.assertEqual(window.model.currentText(), "По изображению")
        self.assertIsNone(window.trajectory_recognizer)
        QTest.mousePress(canvas, left, pos=QPoint(40, 100))
        QTest.mouseRelease(canvas, left, pos=QPoint(45, 170))
        ink = [stroke.copy() for stroke in canvas.strokes]
        window.model.setCurrentText("По траектории")
        self.assertEqual(window.result.text(), "—")
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), left)
        model = window.trajectory_recognizer
        self.assertIs(window.hybrid_recognizer.trajectory, model)
        self.assertEqual(window.hybrid_recognizer.free_weight, 0.5)
        self.assertEqual(window.hybrid_recognizer.guided_weight, 0.4)
        self.assertTrue(window.hybrid_recognizer.protect_small_digits)
        window.guide_toggle.click()
        with patch.object(model, "predict_probabilities", wraps=model.predict_probabilities) as predict:
            window.group.setCurrentText("Цифры")
            window.guide_toggle.click()
            predict.assert_called_with(ink, GROUPS["Цифры"], guides=None)
            window.model.setCurrentIndex(0)
            window.model.setCurrentIndex(1)
            self.assertEqual(predict.call_count, 3)
            window.model.setCurrentText("Гибридная")
            self.assertEqual(predict.call_count, 4)
            predict.assert_called_with(ink, GROUPS["Цифры"], guides=None)
        self.assertEqual(canvas.strokes, ink)
        self.assertIn(window.result.text(), GROUPS["Цифры"])
        clear = next(b for b in window.findChildren(QPushButton) if b.text() == "Очистить")
        QTest.mouseClick(clear, left)
        app.processEvents()
        self.assertEqual(canvas.strokes, [])
        self.assertTrue(window.probability_panel.isHidden())
