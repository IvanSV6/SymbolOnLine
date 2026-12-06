import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from hybrid import HybridRecognizer
from main import MainWindow
from recognizer import (
    CYRILLIC,
    CYRILLIC_GROUPS,
    GROUPS,
    LATIN_GROUPS,
    SYMBOLS,
    WRITING_GUIDES,
    Recognizer,
    answer_probabilities,
    guide_features,
    rank_answers,
    rasterize,
    recognize_answers,
)
from samples import DEMO
from training.benchmark_handwriting import benchmark
from trajectory import TrajectoryRecognizer


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.model = Recognizer()

    def test_builtin_digit_shapes(self):
        for label, variants in DEMO.items():
            for strokes in variants:
                with self.subTest(label=label, strokes=strokes):
                    self.assertEqual(self.model.predict(strokes, GROUPS["Цифры"]), label)
                    transformed = [
                        [(2 * x + 11, 2 * y - 25) for x, y in reversed(path)] for path in reversed(strokes)
                    ]
                    self.assertEqual(self.model.predict(transformed, GROUPS["Цифры"]), label)
                    np.testing.assert_array_equal(rasterize(strokes), rasterize(transformed))

    def test_invalid_input(self):
        for drawing in ([], [[]], [[(0, 0), (np.nan, 2)]]):
            with self.assertRaises(ValueError):
                self.model.predict(drawing)

    def test_geometry_and_position_independent_modes(self):
        upper, baseline = WRITING_GUIDES
        strokes = [[(15, upper), (50, baseline)], [(20, 160), (40, 160)]]
        np.testing.assert_allclose(guide_features(strokes, WRITING_GUIDES), [1, 0])
        digits = GROUPS["Цифры"]
        self.assertEqual(
            self.model.predict_probabilities(strokes, digits),
            self.model.predict_probabilities(strokes, digits, guides=WRITING_GUIDES),
        )
        for alphabet in (SYMBOLS, GROUPS["Знаки"]):
            for y in (10, baseline, 330):
                self.assertEqual(self.model.predict([[(80, y)]], alphabet, guides=WRITING_GUIDES), ".")

    def test_guides_toggle_and_resize_on_existing_ink(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        canvas = window.canvas
        self.assertFalse(window.guide_toggle.isChecked())
        self.assertIsNone(canvas.guides)
        window.guide_toggle.click()
        points = [QPoint(x, y + 70) for x, y in [(72, 0), (74, 4), (73, 10), (68, 19), (61, 24)]]
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=points[0])
        for point in points[1:-1]:
            QTest.mouseMove(canvas, point)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=points[-1])
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), Qt.MouseButton.LeftButton)
        self.assertEqual(window.result.text(), "'")
        window.resize(960, 640)
        self.app.processEvents()
        guided_pixel = canvas.grab().toImage().pixelColor(100, 203)
        window.guide_toggle.click()
        self.assertNotEqual(canvas.grab().toImage().pixelColor(100, 203), guided_pixel)
        self.assertEqual(window.result.text(), ",")
        window.guide_toggle.click()
        self.assertEqual(window.result.text(), "'")
        self.assertEqual(canvas.guides, WRITING_GUIDES)
        self.assertEqual(canvas.strokes, [[(p.x(), p.y()) for p in points]])
        self.assertTrue(canvas.clear_on_next_stroke)

    def test_auto_symbols_and_group_probabilities(self):
        drawings = {
            ".": [[(90, 40)]],
            "A": [[(10, 100), (45, 10), (80, 100)], [(24, 65), (66, 65)]],
            "i": [[(35, 48), (35, 100)], [(35, 23)]],
            ":": [[(45, 30)], [(45, 80)]],
            ",": [[(10, 10), (13, 12), (14, 17), (11, 23), (4, 31)]],
        }
        for label, strokes in drawings.items():
            with self.subTest(label=label):
                probabilities = self.model.predict_probabilities(strokes)
                self.assertEqual(set(probabilities), set(SYMBOLS))
                self.assertAlmostEqual(sum(probabilities.values()), 1)
                self.assertEqual(max(probabilities, key=probabilities.get), label)
        for alphabet in GROUPS.values():
            with self.subTest(alphabet=alphabet):
                probabilities = self.model.predict_probabilities(drawings["A"], alphabet)
                self.assertEqual(set(probabilities), set(alphabet))
                self.assertAlmostEqual(sum(probabilities.values()), 1)

    def test_automatic_digit_scores_match_digit_mode(self):
        digits = GROUPS["Цифры"]
        for scale in (3, 10):
            strokes = [[(scale * x, scale * y) for x, y in stroke] for stroke in DEMO["7"][1]]
            restricted = self.model.predict_probabilities(strokes, digits)
            for guides in (None, WRITING_GUIDES):
                with self.subTest(scale=scale, guides=guides):
                    automatic = self.model.predict_probabilities(strokes, guides=guides)
                    digit_mass = sum(automatic[digit] for digit in digits)
                    for digit in digits:
                        self.assertAlmostEqual(automatic[digit] / digit_mass, restricted[digit])

    def test_small_digits_in_all_symbols(self):
        for scale in (1, 3, 7):
            for label, variants in DEMO.items():
                for variant, strokes in enumerate(variants):
                    drawing = [[(scale * x, scale * y) for x, y in path] for path in strokes]
                    with self.subTest(scale=scale, label=label, variant=variant):
                        probabilities = answer_probabilities(self.model, drawing)
                        self.assertEqual(rank_answers(probabilities)[0][0], (label,))
                        self.assertAlmostEqual(sum(probabilities.values()), 1)

    def test_short_punctuation_in_all_symbols(self):
        drawings = {
            ".": [[(80, 90), (80, 90)], [(80, 90)]],
            ",": [[(10, 10), (13, 12), (14, 17), (11, 23), (4, 31)]],
            "'": [[(72, 70), (65, 90)]],
            ":": [[(45, 70)], [(45, 90)]],
            "-": [[(30, 90), (45, 90), (55, 90)]],
        }
        for label, strokes in drawings.items():
            with self.subTest(label=label):
                probabilities = answer_probabilities(self.model, strokes)
                self.assertEqual(rank_answers(probabilities)[0][0], (label,))
                self.assertAlmostEqual(sum(probabilities.values()), 1)

    def test_hybrid_small_digits_in_all_symbols(self):
        hybrid = HybridRecognizer(self.model, TrajectoryRecognizer(), free_weight=0.5, guided_weight=0.4)
        for scale in (1, 3, 7):
            for label, variants in DEMO.items():
                for variant, strokes in enumerate(variants):
                    drawing = [[(scale * x, scale * y) for x, y in path] for path in strokes]
                    with self.subTest(scale=scale, label=label, variant=variant):
                        probabilities = answer_probabilities(hybrid, drawing)
                        self.assertEqual(probabilities, hybrid.predict_probabilities(drawing))
                        self.assertEqual(rank_answers(probabilities, strokes=drawing)[0][0], (label,))
                        self.assertAlmostEqual(sum(probabilities.values()), 1)

    def test_hybrid_short_punctuation_in_all_symbols(self):
        hybrid = HybridRecognizer(self.model, TrajectoryRecognizer(), free_weight=0.5, guided_weight=0.4)
        drawings = {
            ".": ([[(80, 90)]], 203.2),
            ",": ([[(10, 10), (13, 12), (14, 17), (11, 23), (4, 31)]], 212.2),
            "'": ([[(72, 70), (65, 90)]], 151.2),
            ":": ([[(45, 70)], [(45, 90)]], 190.2),
            "-": ([[(30, 90), (45, 90), (55, 90)]], 162.2),
        }
        for guides in (None, WRITING_GUIDES):
            for label, (strokes, bottom) in drawings.items():
                with self.subTest(label=label, guides=guides):
                    shift = bottom - max(y for path in strokes for _, y in path) if guides else 0
                    drawing = [[(x, y + shift) for x, y in path] for path in strokes]
                    probabilities = answer_probabilities(hybrid, drawing, guides=guides)
                    self.assertEqual(rank_answers(probabilities, guides=guides)[0][0], (label,))
                    self.assertAlmostEqual(sum(probabilities.values()), 1)

    def test_window_recognize_and_clear(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        window.group.setCurrentText("Цифры")
        canvas = window.canvas
        for stroke in DEMO["7"][1]:
            points = [QPoint(20 * x, 20 * y) for x, y in stroke]
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=points[0])
            for point in points[1:-1]:
                QTest.mouseMove(canvas, point)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=points[-1])
        recognize = window.findChild(QPushButton, "recognize")
        QTest.mouseClick(recognize, Qt.MouseButton.LeftButton)
        self.assertEqual(window.result.text(), "7")
        probabilities = self.model.predict_probabilities(canvas.strokes, GROUPS["Цифры"])
        self.assertEqual(set(probabilities), set("0123456789"))
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        for label, probability in probabilities.items():
            if probability <= 0.01:
                self.assertNotIn(label, window.probability_rows)
                continue
            digit_label, value = window.probability_rows[label]
            self.assertTrue(digit_label.isVisible())
            self.assertTrue(value.isVisible())
            shown = value.text().removesuffix(" %").replace(",", ".")
            self.assertAlmostEqual(float(shown), 100 * probability, delta=0.005)
        clear = next(button for button in window.findChildren(QPushButton) if button.text() == "Очистить")
        QTest.mouseClick(clear, Qt.MouseButton.LeftButton)
        self.assertEqual(canvas.strokes, [])
        self.assertEqual(window.result.text(), "—")
        self.assertTrue(window.probability_panel.isHidden())
        QTest.mouseClick(recognize, Qt.MouseButton.LeftButton)
        self.assertEqual(window.status.text(), "Нарисуйте символ")

    def test_click_is_a_period_in_window(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(80, 80))
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), Qt.MouseButton.LeftButton)
        self.assertEqual(window.result.text(), ".")
        self.assertTrue(window.probability_rows["."][0].isVisible())
        window.group.setCurrentText("Знаки")
        self.assertEqual(window.result.text(), ".")

    def test_recognition_waits_for_mouse_release(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        canvas, left = window.canvas, Qt.MouseButton.LeftButton
        start, end = QPoint(80, 80), QPoint(80, 160)
        QTest.mousePress(canvas, left, pos=start)
        QTest.mouseMove(canvas, end)
        self.assertFalse(window.recognize_button.isEnabled())
        with patch("main.recognize_answers", wraps=recognize_answers) as predict:
            window.recognize_button.click()
            window.recognize()
            predict.assert_not_called()
        self.assertEqual(window.result.text(), "—")
        self.assertFalse(canvas.clear_on_next_stroke)
        QTest.mouseRelease(canvas, left, pos=end)
        self.assertTrue(window.recognize_button.isEnabled())
        self.assertEqual(canvas.strokes, [[(80, 80), (80, 160)]])
        window.recognize_button.click()
        self.assertNotEqual(window.result.text(), "—")

    def test_clear_cancels_stroke_before_mouse_release(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        canvas, left = window.canvas, Qt.MouseButton.LeftButton
        clear = next(button for button in window.findChildren(QPushButton) if button.text() == "Очистить")
        QTest.mousePress(canvas, left, pos=QPoint(80, 80))
        clear.click()
        self.assertFalse(window.recognize_button.isEnabled())
        with patch("main.recognize_answers", wraps=recognize_answers) as predict:
            window.recognize()
            predict.assert_not_called()
        QTest.mouseMove(canvas, QPoint(80, 130))
        QTest.mouseRelease(canvas, left, pos=QPoint(80, 160))
        self.assertFalse(canvas.active)
        self.assertEqual(canvas.strokes, [])
        self.assertEqual(window.result.text(), "—")
        self.assertTrue(window.recognize_button.isEnabled())
        QTest.mouseClick(canvas, left, pos=QPoint(120, 140))
        window.recognize_button.click()
        self.assertEqual(window.result.text(), ".")

    def test_rank_answers_merges_existing_classes_in_free_auto_mode(self):
        for upper in "ZSCOVWX":
            with self.subTest(upper=upper):
                lower = upper.lower()
                probabilities = {upper: 0.3, lower: 0.3, "0": 0.4}
                ranked = rank_answers(probabilities)
                self.assertEqual(ranked, [((upper, lower), 0.6), (("0",), 0.4)])
                self.assertEqual(sum(probabilities.values()), 1)
                self.assertEqual(rank_answers(probabilities, guides=WRITING_GUIDES)[0][0], ("0",))
                self.assertEqual(rank_answers({upper: 1}, GROUPS["A–Z"]), [((upper,), 1)])
        self.assertEqual(rank_answers({"Z": 0.99, "z": 0.01}), [(("Z", "z"), 1.0)])
        self.assertEqual(rank_answers({"Z": 0.0, "z": 1.0}), [(("Z", "z"), 1.0)])
        self.assertEqual(rank_answers({"A": 0.5, "a": 0.5})[0][0], ("A",))
        probabilities = dict.fromkeys(SYMBOLS, 1 / len(SYMBOLS))
        ranked = rank_answers(probabilities)
        self.assertEqual(len(ranked), 71)
        self.assertEqual(len(rank_answers(probabilities, guides=WRITING_GUIDES)), 78)
        self.assertAlmostEqual(sum(value for _, value in ranked), 1)

    def test_k_case_uses_the_height_of_the_upper_arm(self):
        hybrid = HybridRecognizer(self.model, TrajectoryRecognizer())
        scores = {"K": 0.45, "k": 0.54, "h": 0.01}
        for model in (self.model, hybrid):
            for expected, arm_top in (("K", 2), ("k", 45)):
                with self.subTest(model=type(model).__name__, expected=expected):
                    strokes = [[(0, 0), (0, 100)], [(0, 54), (40, arm_top)], [(0, 54), (45, 93)]]
                    with patch.object(model, "predict_probabilities", return_value=scores.copy()):
                        probabilities = answer_probabilities(model, strokes)
                    self.assertEqual(rank_answers(probabilities, strokes=strokes)[0][0], (expected,))
                    self.assertEqual(probabilities["h"], scores["h"])
                    self.assertAlmostEqual(probabilities["K"] + probabilities["k"], scores["K"] + scores["k"])

    def test_k_case_has_no_jump_at_the_old_overhang_threshold(self):
        hybrid = HybridRecognizer(self.model, TrajectoryRecognizer())
        scores = {"K": 0.45, "k": 0.54, "h": 0.01}
        for model in (self.model, hybrid):
            with self.subTest(model=type(model).__name__):
                corrected = []
                for shift in range(4):
                    strokes = [[(0, 0), (0, 100)], [(0, 54), (40, 4 + shift)], [(0, 54), (45, 93)]]
                    with patch.object(model, "predict_probabilities", return_value=scores.copy()):
                        corrected.append(answer_probabilities(model, strokes)["k"])
                self.assertLess(max(abs(p - corrected[0]) for p in corrected), 0.015)

    def test_hybrid_displays_k_pair_only_for_a_winning_printed_shape(self):
        hybrid = HybridRecognizer(self.model, TrajectoryRecognizer())
        stem = [(80, 100), (80, 200)]
        printed = [stem, [(80, 154), (175, 100)], [(80, 154), (175, 200)]]
        for alphabet in (SYMBOLS, LATIN_GROUPS["Буквы"]):
            for guides, expected in ((None, ("K", "k")), (WRITING_GUIDES, ("K",))):
                scores = answer_probabilities(hybrid, printed, alphabet, guides=guides)
                shown, probability = rank_answers(scores, alphabet, guides=guides, strokes=printed)[0]
                self.assertEqual(shown, expected)
                self.assertAlmostEqual(probability, sum(scores[label] for label in shown))
        scores = {"K": 0.32, "k": 0.28, "h": 0.40}
        self.assertEqual(rank_answers(scores, strokes=printed)[0][0], ("h",))
        ascender = [(80, 85), (80, 200)]
        for strokes in (
            [ascender, [(80, 154), (125, 145)], [(80, 154), (130, 193)]],
            [ascender, [(80, 154), (125, 130), (143, 137), (141, 150), (119, 157), (80, 154), (145, 197)]],
            [ascender, [(146, 133), (80, 154), (135, 191), (146, 200), (157, 186), (163, 180)]],
        ):
            with self.subTest(strokes=strokes):
                scores = answer_probabilities(hybrid, strokes)
                self.assertEqual(rank_answers(scores, strokes=strokes)[0][0], ("k",))
        hooked = [stem, [(146, 100), (80, 154), (135, 191), (146, 200), (157, 186), (163, 180)]]
        self.assertEqual(rank_answers({"K": 0.25, "k": 0.75}, strokes=hooked)[0][0], ("k",))

        window = MainWindow()
        self.addCleanup(window.close)
        window.model.setCurrentText("Гибридная")
        window.canvas.strokes = printed
        window.recognize()
        self.assertEqual(window.result.text(), "K/k")
        window.guide_toggle.click()
        self.assertEqual(window.result.text(), "K")

    def test_k_with_brief_right_excursion_after_resampling(self):
        drawing = [[(100 if y == 3 else 29 * (y % 2), y) for y in range(1000)]]
        for alphabet in (SYMBOLS, LATIN_GROUPS["Буквы"]):
            for winner, other in ("Kk", "kK"):
                with self.subTest(alphabet=alphabet, winner=winner):
                    scores = {winner: 0.6, other: 0.4}
                    self.assertEqual(rank_answers(scores, alphabet, strokes=drawing)[0], ((winner,), 0.6))

    def test_latin_benchmark_counts_both_aliases_in_the_letters_group(self):
        drawing = [[(80, 100), (80, 200)], [(80, 154), (175, 100)], [(80, 154), (175, 200)]]
        hybrid = HybridRecognizer(self.model, TrajectoryRecognizer())
        results = benchmark({"Тест": [("K", drawing), ("k", drawing)]}, models=[("Гибрид", hybrid)])
        key = ("Тест", "Гибрид", "без линий")
        self.assertEqual(results.matrices[(*key, "Точный")].trace(), 1)
        self.assertEqual(results.matrices[(*key, "Буквы")].trace(), 2)
        np.testing.assert_array_equal(
            results.matrices[(*key, "Как в окне")], results.matrices[(*key, "Все символы")]
        )

    def test_cyrillic_k_and_o_pairs_keep_their_free_writing_scores(self):
        strokes = [[(0, 0), (0, 100)], [(0, 54), (40, 45)], [(0, 54), (45, 93)]]
        for alphabet in (CYRILLIC, CYRILLIC_GROUPS["Буквы"]):
            for upper, lower in ("Кк", "Оо"):
                with self.subTest(alphabet=alphabet, pair=upper + lower):
                    other = "0" if alphabet == CYRILLIC else "А"
                    scores = {upper: 0.26, lower: 0.26, other: 0.48}
                    self.assertEqual(
                        rank_answers(scores, alphabet, strokes=strokes)[0], ((upper, lower), 0.52)
                    )
                    self.assertEqual(
                        rank_answers(scores, alphabet, guides=WRITING_GUIDES, strokes=strokes)[0][0], (other,)
                    )

    def test_window_recalculates_double_answer_when_guides_or_group_change(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        QTest.mousePress(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(40, 80))
        QTest.mouseRelease(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(70, 90))
        probabilities = {"Z": 0.33, "z": 0.27, "0": 0.40}

        def predict(_strokes, alphabet, *, guides):
            return probabilities if alphabet == SYMBOLS else {"Z": 1.0}

        with patch.object(window.recognizer, "predict_probabilities", side_effect=predict):
            window.guide_toggle.click()
            QTest.mouseClick(window.findChild(QPushButton, "recognize"), Qt.MouseButton.LeftButton)
            self.assertEqual(window.result.text(), "0")
            window.guide_toggle.click()
            self.assertEqual(window.result.text(), "Z/z")
            self.assertEqual(window.probability_rows["Z/z"][1].text(), "60,00 %")
            window.group.setCurrentText("A–Z")
            self.assertEqual(window.result.text(), "Z")
            self.assertFalse(window.probability_rows["Z/z"][0].isVisible())
            window.group.setCurrentText("Все символы")
            self.assertEqual(window.result.text(), "Z/z")
            window.guide_toggle.click()
            self.assertEqual(window.result.text(), "0")

    def test_first_stroke_after_recognition_replaces_drawing(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        canvas = window.canvas
        left = Qt.MouseButton.LeftButton
        QTest.mousePress(canvas, left, pos=QPoint(10, 10))
        QTest.mouseRelease(canvas, left, pos=QPoint(10, 90))
        QTest.mouseClick(window.findChild(QPushButton, "recognize"), left)
        self.assertEqual(canvas.strokes, [[(10, 10), (10, 90)]])
        self.assertTrue(window.probability_panel.isVisible())

        QTest.mousePress(canvas, left, pos=QPoint(20, 30))
        self.assertEqual(canvas.strokes, [[(20, 30)]])
        self.assertEqual(window.result.text(), "—")
        self.assertTrue(window.probability_panel.isHidden())
        QTest.mouseRelease(canvas, left, pos=QPoint(60, 30))
        QTest.mousePress(canvas, left, pos=QPoint(60, 30))
        QTest.mouseRelease(canvas, left, pos=QPoint(40, 90))
        self.assertEqual(canvas.strokes, [[(20, 30), (60, 30)], [(60, 30), (40, 90)]])

    def test_probability_cutoff_before_rounding(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        probabilities = dict.fromkeys("0123456789", 0.0)
        probabilities.update({"0": 0.01, "1": 0.01001, "2": 0.00999, "3": 0.97})
        with patch.object(window.recognizer, "predict_probabilities", return_value=probabilities):
            window.recognize()
        self.app.processEvents()
        visible = [digit for digit, _ in window.probability_rows.values() if digit.isVisible()]
        self.assertEqual([digit.text() for digit in sorted(visible, key=lambda w: w.y())], ["3", "1"])
        result_panel = window.result.parentWidget()
        self.assertEqual(result_panel.y(), window.canvas.y())
        self.assertGreater(window.probability_panel.y(), result_panel.geometry().bottom())
        self.assertEqual(window.result.text(), "3")
