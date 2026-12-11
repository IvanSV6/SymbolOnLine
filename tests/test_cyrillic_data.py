import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, QProcess, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from alphabets import WRITING_GUIDES
from recognizer import guide_features
from training.collect_cyrillic import Collector
from training.cyrillic_data import (
    Record,
    _tracked_defect,
    read_records,
    synthetic_records,
    validate_partitions,
    write_records,
)
from training.cyrillic_geometry import place_on_guides
from training.preview_cyrillic import alphabet_grid, custom_preview


class CyrillicDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        labels = "ГгУцьыо"
        cls.samples = [row for row in synthetic_records(repeats=1) if row.label in labels]

    def test_tse_has_a_right_descender(self):
        for row in self.samples:
            if row.label != "ц":
                continue
            with self.subTest(writer=row.writer_id):
                points = np.concatenate(row.strokes)
                left = points[:, 0].min()
                width, height = np.ptp(points, axis=0)
                bottom_left = points[points[:, 0] < left + 0.35 * width, 1].max()
                bottom_right = points[points[:, 0] > left + 0.65 * width, 1].max()
                self.assertGreater(bottom_right - bottom_left, 0.12 * height)
                if row.style == "print":
                    base = np.asarray(row.strokes[0])
                    low, high = base.min(axis=0), base.max(axis=0)
                    baseline = base[base[:, 1] > high[1] - 0.07 * height]
                    self.assertGreater(np.ptp(baseline[:, 0]), 0.8 * (high[0] - low[0]))

    def test_soft_sign_and_yery_have_lower_bowls(self):
        for row in self.samples:
            if row.label not in "ьы" or row.style == "cursive":
                continue
            with self.subTest(label=row.label, writer=row.writer_id):
                stem, bowl = map(np.asarray, row.strokes[:2])
                self.assertGreater(bowl[:, 1].min() - stem[:, 1].min(), 0.4 * np.ptp(stem[:, 1]))

    def test_ge_starts_at_top_and_u_descends_left(self):
        for row in self.samples:
            if row.label not in "ГгУ":
                continue
            with self.subTest(label=row.label, writer=row.writer_id):
                points = np.concatenate(row.strokes)
                width, height = np.ptp(points, axis=0)
                if row.label == "У":
                    branch, tail = map(np.asarray, row.strokes)
                    self.assertGreater(tail[-1, 1] - branch[-1, 1], 0.23 * height)
                    self.assertGreater(branch[-1, 0] - tail[-1, 0], 0.22 * width)
                else:
                    self.assertLess(row.strokes[0][0][1] - points[:, 1].min(), 0.1 * height)

    def test_printed_o_is_a_smooth_closed_oval(self):
        for row in self.samples:
            if row.label != "о" or row.style == "cursive":
                continue
            with self.subTest(writer=row.writer_id):
                (oval,) = row.strokes
                self.assertEqual(oval[0], oval[-1])
                self.assertGreaterEqual(len(oval), 33)

    def test_tablet_filter_keeps_expected_marks_and_rejects_bad_samples(self):
        body = [(0, 30), (30, 30), (40, 45), (15, 60), (0, 55), (5, 80), (25, 90)]
        dots = [[(10, 15)], [(30, 16)]]
        self.assertIsNone(_tracked_defect("ё", [body, *dots]))
        for marks in (dots[:1], [[(10, 15)], [(70, 16)]]):
            self.assertIsNotNone(_tracked_defect("ё", [body, *marks]))
        self.assertEqual(_tracked_defect("Ъ", [body, [(90, 75)]]), "оторванная точка")
        self.assertIsNone(_tracked_defect("Ъ", [body, [(5, 44)]]))
        flat_pi = [[(0, 20), (0, 0), (50, 0), (50, 20)]]
        self.assertEqual(_tracked_defect("П", flat_pi), "сплющенный силуэт")
        fragments = [[(x, 45)] for x in range(6)]
        self.assertEqual(_tracked_defect("Е", [body, *fragments]), "избыток микроштрихов")

    def test_typographic_placement_and_partition_ownership(self):
        rows = {
            row.label: row for row in synthetic_records(repeats=1) if row.writer_id == "synthetic:cursive:00"
        }
        placed = {label: place_on_guides(rows[label]) for label in "ОоЁЙДЦЩбвёдруфцщз',-"}
        features = {label: guide_features(row.strokes, row.guides) for label, row in placed.items()}
        self.assertGreater(features["О"][0], features["о"][0])
        for label in "ЁЙбвё":
            self.assertGreater(features[label][0], features["о"][0])
        for label in "ДЦЩдруфцщз,":
            self.assertGreater(features[label][1], 0)
        self.assertLess(features["'"][1], features["-"][1])
        self.assertEqual(placed["о"].guides, WRITING_GUIDES)
        self.assertIsNone(rows["о"].guides)
        with self.assertRaisesRegex(ValueError, "встречается в нескольких выборках"):
            validate_partitions([rows["о"], replace(rows["О"], split="test")])


class CollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.window = Collector(self.directory)
        self.addCleanup(self.window.close)
        self.window.show()
        self.window.author.setText("Тест")
        self.window.repeats.setValue(1)
        self.window.role.setCurrentText("test")

    def draw_and_save(self):
        canvas, left = self.window.canvas, Qt.MouseButton.LeftButton
        QTest.mousePress(canvas, left, pos=QPoint(100, 125))
        QTest.mouseMove(canvas, QPoint(130, 170))
        QTest.mouseRelease(canvas, left, pos=QPoint(150, 203))
        self.assertTrue(self.window.save.isEnabled())
        self.window.save_sample()
        self.assertFalse(canvas.strokes)

    def test_collector_saves_guide_coordinates_and_resumes_per_mode(self):
        window = self.window
        self.assertGreaterEqual(window.mode.findText("Только уникальные кириллические (47)"), 0)
        window.toggle_session()
        first = window.target
        self.draw_and_save()
        window.toggle_session()
        window.guide_toggle.setChecked(True)
        self.assertEqual(window.canvas.guides, WRITING_GUIDES)
        window.toggle_session()
        self.assertFalse(window.guide_toggle.isEnabled())
        self.assertFalse(window.undo.isEnabled())
        self.assertEqual(window.target, first)
        self.draw_and_save()
        free, guided = list(read_records(window.path))
        self.assertEqual((free.label, guided.label), (first, first))
        self.assertIsNone(free.guides)
        self.assertEqual(guided.guides, WRITING_GUIDES)
        self.assertEqual(guided.split, "test")
        data = json.loads(window.path.read_text(encoding="utf-8").splitlines()[1])
        self.assertEqual(data["guides"], list(WRITING_GUIDES))

        window.toggle_session()
        window.guide_toggle.setChecked(False)
        window.toggle_session()
        self.draw_and_save()
        last_free = list(read_records(window.path))[-1]
        window.toggle_session()
        window.guide_toggle.setChecked(True)
        window.toggle_session()
        self.assertTrue(window.undo.isEnabled())
        window.undo_sample()
        self.assertEqual(list(read_records(window.path)), [free, last_free])
        self.assertEqual(window.target, first)
        self.assertFalse(window.undo.isEnabled())

    def test_colon_accepts_two_distinct_taps_on_release(self):
        window = self.window
        window.mode.addItem("Двоеточие", ":")
        window.mode.setCurrentIndex(window.mode.count() - 1)
        window.toggle_session()
        canvas, left = window.canvas, Qt.MouseButton.LeftButton
        top, bottom = QPoint(100, 150), QPoint(100, 180)
        QTest.mouseClick(canvas, left, pos=top)
        self.assertFalse(window.save.isEnabled())
        QTest.mouseClick(canvas, left, pos=top)
        self.assertFalse(window.save.isEnabled())
        canvas.clear()
        QTest.mouseClick(canvas, left, pos=top)
        QTest.mousePress(canvas, left, pos=bottom)
        self.assertFalse(window.save.isEnabled())
        QTest.mouseRelease(canvas, left, pos=bottom)
        self.assertTrue(window.save.isEnabled())
        window.save_sample()
        (row,) = read_records(window.path)
        self.assertEqual(row.label, ":")
        self.assertEqual(row.strokes, [[(100, 150)], [(100, 180)]])

    def test_preview_requires_normal_exit_with_zero_code(self):
        window = self.window
        window.path = self.directory / "record.jsonl"
        with patch("training.collect_cyrillic.QPixmap") as pixmap:
            window.preview_finished(0, QProcess.ExitStatus.CrashExit)
            self.assertIn("Не удалось сформировать", window.status.text())
            window.preview_finished(1, QProcess.ExitStatus.NormalExit)
            self.assertIn("Не удалось сформировать", window.status.text())
            pixmap.assert_not_called()

    def test_window_closes_after_running_preview_exits(self):
        window = self.window
        window.toggle_session()
        started = QSignalSpy(window.process.started)
        finished = QSignalSpy(window.process.finished)
        window.process.start(sys.executable, ["-c", "import time; time.sleep(20)"])
        self.assertTrue(started.count() or started.wait(5000))
        with patch.object(window.process, "waitForFinished") as wait:
            window.close()
            wait.assert_not_called()
        self.assertTrue(finished.count() or finished.wait(5000))
        self.app.processEvents()
        self.assertFalse(window.isVisible())
        self.assertIsNone(window.lock)

    def test_preview_renders_digits_signs_and_empty_grid(self):
        source = self.directory / "records.jsonl"
        records = [
            Record("7", [[(10, 10), (30, 10), (15, 40)]], "custom:A", "custom", "test"),
            Record(":", [[(20, 20)], [(20, 40)]], "custom:A", "custom", "test"),
        ]
        write_records(source, records)
        preview = self.directory / "preview.png"
        with patch("training.preview_cyrillic.alphabet_grid", wraps=alphabet_grid) as render:
            custom_preview(source, preview)
            self.assertEqual([label for label, _ in render.call_args.args[0]], ["7", ":"])
        self.assertFalse(QImage(str(preview)).isNull())
        empty = self.directory / "empty-grid.png"
        alphabet_grid([], empty, "Пустая сетка", "")
        self.assertFalse(QImage(str(empty)).isNull())


if __name__ == "__main__":
    unittest.main()
