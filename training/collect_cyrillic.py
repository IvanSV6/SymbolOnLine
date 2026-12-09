"""Collect Cyrillic letters, digits, and signs drawn with a mouse."""

import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QLockFile, QPointF, QProcess, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from alphabets import CYRILLIC, WRITING_GUIDES
from recognizer import draw_stroke
from training.cyrillic_data import (
    CUSTOM_DIR,
    LETTERS,
    ROOT,
    UNIQUE_LETTERS,
    Record,
    custom_writer_id,
    read_records,
    write_records,
)

PREVIEW_DIR = ROOT / "artifacts" / "cyrillic_preview"


class DrawingCanvas(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.strokes = []
        self.active = False
        self.guides = None
        self.setMinimumSize(360, 300)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Холст для рисования буквы")

    def clear(self):
        self.strokes.clear()
        self.active = False
        self.update()
        self.changed.emit()

    def set_guides(self, enabled):
        self.guides = WRITING_GUIDES if enabled else None
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            p = event.position()
            self.strokes.append([(p.x(), p.y())])
            self.active = True
            self.changed.emit()
            self.update()

    def mouseMoveEvent(self, event):
        if self.active and event.buttons() & Qt.MouseButton.LeftButton:
            self._append(event.position())

    def mouseReleaseEvent(self, event):
        if self.active and event.button() == Qt.MouseButton.LeftButton:
            self._append(event.position())
            self.active = False
            self.changed.emit()

    def _append(self, p):
        point = (p.x(), p.y())
        if point != self.strokes[-1][-1]:
            self.strokes[-1].append(point)
            self.update()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            frame = QPainterPath()
            frame.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)
            painter.fillPath(frame, QColor("white"))
            painter.setClipPath(frame)
            painter.setPen(QColor("#d6dfea"))
            for y in range(8, self.height(), 16):
                for x in range(8, self.width(), 16):
                    painter.drawPoint(x, y)
            if self.guides is not None:
                upper, baseline = self.guides
                painter.setPen(QPen(QColor("#b3c5db"), 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(0, upper), QPointF(self.width(), upper))
                painter.setPen(QPen(QColor("#91a9c5"), 1))
                painter.drawLine(QPointF(0, baseline), QPointF(self.width(), baseline))
            pen = QPen(
                QColor("#17233c"),
                4,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(pen)
            for stroke in self.strokes:
                draw_stroke(painter, stroke)
            painter.setClipping(False)
            painter.strokePath(frame, QPen(QColor("#d6dee9")))


class Collector(QWidget):
    def __init__(self, directory=CUSTOM_DIR):
        super().__init__()
        self.directory = directory
        self.lock = None
        self.rows = []
        self.target = None
        self.closing = False
        self.process = QProcess(self)
        self.process.finished.connect(self.preview_finished)
        self.process.errorOccurred.connect(self.preview_error)
        self.setWindowTitle("Запись почерка · кириллица")
        self.resize(550, 525)

        self.author = QLineEdit()
        self.author.setPlaceholderText("Ваше имя или постоянный псевдоним")
        self.mode = QComboBox()
        self.mode.addItem(f"Только уникальные кириллические ({len(set(UNIQUE_LETTERS))})", UNIQUE_LETTERS)
        self.mode.addItem("Все 66 букв", LETTERS)
        self.mode.addItem("Все 92 символа", CYRILLIC)
        self.guide_toggle = QCheckBox("С разлиновкой")
        self.role = QComboBox()
        self.role.addItems(["train", "test"])
        self.repeats = QSpinBox()
        self.repeats.setRange(1, 50)
        self.repeats.setValue(5)
        self.start = QPushButton("Начать / продолжить")
        self.start.clicked.connect(self.toggle_session)

        form = QFormLayout()
        form.addRow("Автор", self.author)
        form.addRow("Символы", self.mode)
        form.addRow("Выборка", self.role)
        form.addRow("Образцов на букву", self.repeats)
        form.addRow(self.guide_toggle)
        form.addRow(self.start)

        self.prompt = QLabel("Укажите автора и начните запись")
        self.prompt.setStyleSheet("font-size: 24px; font-weight: 600; color: #17233c")
        self.canvas = DrawingCanvas()
        self.canvas.changed.connect(self.update_buttons)
        self.guide_toggle.toggled.connect(self.canvas.set_guides)
        self.save = QPushButton("Сохранить")
        self.clear = QPushButton("Очистить")
        self.undo = QPushButton("Отменить запись")
        self.preview = QPushButton("Превью")
        self.save.clicked.connect(self.save_sample)
        self.clear.clicked.connect(self.canvas.clear)
        self.undo.clicked.connect(self.undo_sample)
        self.preview.clicked.connect(self.render_preview)
        self.status = QLabel()
        self.status.setWordWrap(True)

        actions = QHBoxLayout()
        for button in (self.save, self.clear, self.undo, self.preview):
            actions.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.prompt)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(actions)
        layout.addWidget(QLabel("Space / Enter — сохранить · Esc / Backspace — очистить"))
        layout.addWidget(self.status)
        for key in ("Space", "Return", "Enter", "Esc", "Backspace"):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(
                self.save_sample if key in ("Space", "Return", "Enter") else self.canvas.clear
            )
            shortcut.setEnabled(False)
        self.update_buttons()

    def toggle_session(self):
        if self.lock:
            if self.canvas.strokes:
                self.status.setText("Сохраните или очистите текущий рисунок перед выходом из записи.")
                return
            if self.process.state() != QProcess.ProcessState.NotRunning:
                return
            self.lock.unlock()
            self.lock = None
            self.rows = []
            self.target = None
            self.prompt.setText("Укажите автора и начните запись")
            self.status.clear()
            self.update_buttons()
            return
        name = self.author.text().strip()
        if not name:
            self.status.setText("Введите имя автора.")
            self.author.setFocus()
            return
        self.writer_id = custom_writer_id(name)
        filename = sha256(self.writer_id.encode()).hexdigest()[:24]
        self.path = self.directory / f"{filename}.jsonl"
        self.split = self.role.currentText()
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            lock = QLockFile(str(self.path.with_suffix(".lock")))
            if not lock.tryLock(0):
                self.status.setText("Запись этого автора уже открыта или папка недоступна.")
                return
            rows = list(read_records(self.path)) if self.path.is_file() else []
            if any(row.writer_id != self.writer_id or row.split != self.split for row in rows):
                self.status.setText(f"Для этого автора уже сохранена выборка {rows[0].split}. Выберите её.")
                lock.unlock()
                return
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.status.setText(f"Не удалось открыть записи. {error}")
            return
        self.lock, self.rows = lock, rows
        self.status.setText(f"Файл записи\n{self.path}")
        self.advance()
        self.canvas.setFocus()

    def update_buttons(self):
        recording = self.lock is not None
        for widget in (self.author, self.mode, self.role, self.repeats, self.guide_toggle):
            widget.setEnabled(not recording)
        self.start.setText("Завершить сеанс" if recording else "Начать / продолжить")
        self.canvas.setEnabled(recording and self.target is not None)
        ready = recording and self.target is not None and not self.canvas.active
        strokes = self.canvas.strokes
        colon_taps = (
            self.target == ":"
            and len(strokes) == 2
            and all(len(stroke) == 1 for stroke in strokes)
            and strokes[0] != strokes[1]
        )
        self.save.setEnabled(
            ready and bool(strokes) and (self.target == "." or colon_taps or any(len(s) > 1 for s in strokes))
        )
        self.clear.setEnabled(recording and bool(strokes))
        self.undo.setEnabled(recording and not strokes and self.last_record_index() is not None)
        self.preview.setEnabled(
            recording and bool(self.rows) and self.process.state() == QProcess.ProcessState.NotRunning
        )
        for shortcut in self.findChildren(QShortcut):
            shortcut.setEnabled(recording)

    def in_current_mode(self, row):
        return (row.guides is not None) == self.guide_toggle.isChecked()

    def last_record_index(self):
        return next((i for i in reversed(range(len(self.rows))) if self.in_current_mode(self.rows[i])), None)

    def advance(self):
        counts = Counter(row.label for row in self.rows if self.in_current_mode(row))
        labels, goal = self.mode.currentData(), self.repeats.value()
        self.target = next((label for label in labels if counts[label] < goal), None)
        done = sum(min(counts[label], goal) for label in labels)
        total = len(labels) * goal
        if self.target:
            self.prompt.setText(f"{self.target} — {counts[self.target] + 1} из {goal}   ·   {done}/{total}")
        else:
            self.prompt.setText(f"Запись завершена · {done}/{total}")
        self.update_buttons()

    def save_sample(self):
        if not self.save.isEnabled():
            return
        strokes = [[(round(x, 2), round(y, 2)) for x, y in stroke] for stroke in self.canvas.strokes]
        row = Record(self.target, strokes, self.writer_id, "custom", self.split, guides=self.canvas.guides)
        if self.commit(self.rows + [row]):
            self.canvas.clear()
            self.advance()
            self.canvas.setFocus()

    def undo_sample(self):
        index = self.last_record_index()
        if (
            self.undo.isEnabled()
            and index is not None
            and self.commit(self.rows[:index] + self.rows[index + 1 :])
        ):
            self.advance()
            self.canvas.setFocus()

    def commit(self, rows):
        try:
            write_records(self.path, rows)
        except OSError as error:
            self.status.setText(f"Запись не сохранилась. {error}")
            return False
        self.rows = rows
        self.status.setText(f"В файле {len(rows)} образцов\n{self.path}")
        return True

    def render_preview(self):
        if not self.preview.isEnabled():
            return
        self.status.setText("Формируется превью…")
        self.process.start(
            sys.executable,
            [
                "-X",
                "utf8",
                str(ROOT / "training" / "preview_cyrillic.py"),
                "--custom",
                str(self.path),
                "--output",
                str(PREVIEW_DIR),
            ],
        )
        self.update_buttons()

    def preview_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            if self.closing:
                self.close()
                return
            self.status.setText(f"Не удалось запустить превью. {self.process.errorString()}")
            self.update_buttons()

    def preview_finished(self, exit_code, status):
        if self.closing:
            self.close()
            return
        self.update_buttons()
        path = PREVIEW_DIR / f"{self.path.stem}_preview.png"
        if status != QProcess.ExitStatus.NormalExit or exit_code != 0:
            error = bytes(self.process.readAllStandardError()).decode("utf-8", "replace").splitlines()
            self.status.setText(error[-1] if error else "Не удалось сформировать превью.")
            return
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.status.setText(f"Не удалось открыть {path}")
            return
        self.status.setText(f"Превью сохранено\n{path}")
        dialog = QDialog(self)
        dialog.setWindowTitle("Ваш почерк и синтетика")
        view = QLabel()
        view.setPixmap(pixmap)
        scroll = QScrollArea()
        scroll.setWidget(view)
        layout = QVBoxLayout(dialog)
        layout.addWidget(scroll)
        dialog.resize(970, 690)
        dialog.exec()

    def closeEvent(self, event):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            event.ignore()
            if not self.closing:
                self.closing = True
                self.setEnabled(False)
                self.process.kill()
            return
        if self.lock:
            self.lock.unlock()
            self.lock = None
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = Collector()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
