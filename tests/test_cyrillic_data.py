import os
import subprocess
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from recognizer import WRITING_GUIDES, guide_features
from training.cyrillic_data import ROOT, _tracked_defect, synthetic_records, validate_partitions
from training.cyrillic_guides import place_on_guides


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
                bottom_left = points[points[:, 0] < left + .35 * width, 1].max()
                bottom_right = points[points[:, 0] > left + .65 * width, 1].max()
                self.assertGreater(bottom_right - bottom_left, .12 * height)
                if row.style == "print":
                    base = np.asarray(row.strokes[0])
                    low, high = base.min(axis=0), base.max(axis=0)
                    baseline = base[base[:, 1] > high[1] - .07 * height]
                    self.assertGreater(np.ptp(baseline[:, 0]), .8 * (high[0] - low[0]))

    def test_soft_sign_and_yery_have_lower_bowls(self):
        for row in self.samples:
            if row.label not in "ьы" or row.style == "cursive":
                continue
            with self.subTest(label=row.label, writer=row.writer_id):
                stem, bowl = map(np.asarray, row.strokes[:2])
                self.assertGreater(bowl[:, 1].min() - stem[:, 1].min(), .4 * np.ptp(stem[:, 1]))

    def test_ge_starts_at_top_and_u_descends_left(self):
        for row in self.samples:
            if row.label not in "ГгУ":
                continue
            with self.subTest(label=row.label, writer=row.writer_id):
                points = np.concatenate(row.strokes)
                width, height = np.ptp(points, axis=0)
                if row.label == "У":
                    branch, tail = map(np.asarray, row.strokes)
                    self.assertGreater(tail[-1, 1] - branch[-1, 1], .23 * height)
                    self.assertGreater(branch[-1, 0] - tail[-1, 0], .22 * width)
                else:
                    self.assertLess(row.strokes[0][0][1] - points[:, 1].min(), .1 * height)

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
        rows = {row.label: row for row in synthetic_records(repeats=1)
                if row.writer_id == "synthetic:cursive:00"}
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

    @unittest.skipUnless(find_spec("PyQt6"), "Сборщику требуется PyQt6")
    def test_collector_saves_guide_coordinates_and_resumes_per_mode(self):
        # Give PyQt6 its own process because the other tests create a PySide6 application.
        script = """
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from alphabets import WRITING_GUIDES
from training.collect_cyrillic import Collector
from training.cyrillic_data import read_records

app = QApplication([])
with TemporaryDirectory() as directory:
    window = Collector(Path(directory))
    window.show()
    window.author.setText('Тест')
    window.repeats.setValue(1)
    window.role.setCurrentText('test')
    window.toggle_session()
    first = window.target
    left = Qt.MouseButton.LeftButton
    def draw_and_save():
        QTest.mousePress(window.canvas, left, pos=QPoint(100, 125))
        QTest.mouseMove(window.canvas, QPoint(130, 170))
        QTest.mouseRelease(window.canvas, left, pos=QPoint(150, 203))
        assert window.save.isEnabled()
        window.save_sample()
        assert not window.canvas.strokes
    draw_and_save()
    window.toggle_session()
    window.guide_toggle.setChecked(True)
    assert window.canvas.guides == WRITING_GUIDES
    window.toggle_session()
    assert not window.guide_toggle.isEnabled()
    assert window.target == first
    draw_and_save()
    free, guided = list(read_records(window.path))
    assert free.label == guided.label == first
    assert free.guides is None
    assert guided.guides == WRITING_GUIDES
    assert guided.split == 'test'
    assert json.loads(window.path.read_text(encoding='utf-8').splitlines()[1])['guides'] == list(WRITING_GUIDES)
    window.close()
"""
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", script], cwd=ROOT, timeout=30,
                                env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, capture_output=True,
                                encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
