import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from alphabets import CYRILLIC, CYRILLIC_GROUPS, LATIN_GROUPS, SYMBOLS, WRITING_GUIDES
from hybrid import HybridRecognizer
from recognizer import MODEL as SYMBOLS_MODEL
from recognizer import MODELS_DIR, Point, RankedAnswers, Recognizer, draw_stroke, recognize_answers
from trajectory import MODEL as TRAJECTORY_MODEL
from trajectory import TrajectoryRecognizer

WORKSPACE_STYLE = """
QWidget#workspace { background: #f5f7fa; }
QLabel { color: #1b2536; }
QLabel#heading { font-size: 23px; font-weight: 600; }
QLabel#instruction, QLabel#status { color: #526078; }
QWidget#result-panel {
    background: #edf2ff; border: 1px solid #d6dee9; border-radius: 12px;
}
QWidget#probability-panel { background: white; border: 1px solid #d6dee9; border-radius: 12px; }
QLabel#result-label, QLabel#probability-label { color: #3d4e70; font-weight: 600; }
QLabel#probability-label { font-size: 15px; padding-bottom: 4px; }
QLabel#probability-symbol {
    background: #edf2ff; color: #264fc9; border-radius: 6px;
    min-width: 26px; padding: 2px 0; font-size: 16px; font-weight: 600;
}
QLabel#probability-value { color: #263b61; font-size: 16px; font-weight: 600; }
QLabel#result { color: #264fc9; font-size: 48px; font-weight: 600; }
QPushButton {
    color: #1b2536; background: white; border: 1px solid #c4cfdf;
    border-radius: 7px; padding: 8px 16px; font-weight: 600;
}
QPushButton:hover { background: #e8eef9; }
QPushButton:pressed { background: #d6e2f8; }
QPushButton#recognize { color: white; background: #264fc9; border-color: #264fc9; }
QPushButton#recognize:hover { background: #1f43ad; }
QPushButton#recognize:pressed { background: #1b378c; }
QPushButton#recognize:disabled { color: #526078; background: #e8eef9; border-color: #c4cfdf; }
QPushButton:focus, QPushButton#recognize:focus { border-color: #121e39; }
"""


class DrawingCanvas(QWidget):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.strokes: list[list[Point]] = []
        self.active = False
        self.clear_on_next_stroke = False
        self.guides = None
        self.setMinimumSize(360, 340)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Холст для рисования символа")

    def clear(self) -> None:
        self.strokes.clear()
        self.clear_on_next_stroke = False
        self.changed.emit()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self.clear_on_next_stroke:
                self.strokes.clear()
                self.clear_on_next_stroke = False
            position = event.position()
            self.strokes.append([(position.x(), position.y())])
            self.active = True
            self.changed.emit()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.active and event.buttons() & Qt.MouseButton.LeftButton:
            self._append_point(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.active and event.button() == Qt.MouseButton.LeftButton:
            self._append_point(event.position())
            self.active = False
            self.changed.emit()

    def _append_point(self, position: QPointF) -> None:
        point = (position.x(), position.y())
        if self.strokes and point != self.strokes[-1][-1]:
            self.strokes[-1].append(point)
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            outline = QPainterPath()
            outline.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)
            painter.fillPath(outline, QColor("#ffffff"))
            painter.setClipPath(outline)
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

            pen = QPen(QColor("#17233c"), 4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            for stroke in self.strokes:
                draw_stroke(painter, stroke)
            painter.setClipping(False)
            painter.strokePath(outline, QPen(QColor("#d6dee9")))


class MainWindow(QWidget):
    def __init__(self, symbols_model=SYMBOLS_MODEL, trajectory_model=TRAJECTORY_MODEL) -> None:
        super().__init__()
        self.setObjectName("workspace")
        self.setWindowTitle("Распознавание символов")
        self.setStyleSheet(WORKSPACE_STYLE)
        self.recognizer = Recognizer(symbols_model)
        if self.recognizer.alphabet != SYMBOLS:
            raise ValueError(f"{symbols_model}: для режима «Латиница» нужна модель латиницы")
        self.image_models = {0: self.recognizer}
        self.trajectory_paths = (trajectory_model, MODELS_DIR / "cyrillic_trajectory.npz")
        self.trajectory_models = {}
        self.language_index = 0
        self.guide_preferences = [False, False]
        self.group_preferences = [None, None]
        self.trajectory_recognizer = None
        self.hybrid_recognizer = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 22)
        layout.setSpacing(10)
        heading = QLabel("Распознавание символов")
        heading.setObjectName("heading")
        layout.addWidget(heading)
        options = QHBoxLayout()
        instruction = QLabel("Нарисуйте букву, цифру или знак")
        instruction.setObjectName("instruction")
        instruction.setWordWrap(True)
        options.addWidget(instruction, 1)
        self.language = QComboBox()
        self.language.setAccessibleName("Алфавит")
        self.language.addItems(["Латиница", "Кириллица"])
        options.addWidget(self.language)
        self.guide_toggle = QCheckBox("Разлиновка")
        options.addWidget(self.guide_toggle)
        model_label = QLabel("Модель")
        self.model = QComboBox()
        self.model.setAccessibleName("Модель распознавания")
        self.model.addItems(["По изображению", "По траектории", "Гибридная"])
        model_label.setBuddy(self.model)
        options.addWidget(model_label)
        options.addWidget(self.model)
        self.group = QComboBox()
        self.group.setAccessibleName("Группа символов")
        for name, alphabet in LATIN_GROUPS.items():
            self.group.addItem(name, alphabet)
        options.addWidget(self.group)
        layout.addLayout(options)

        body = QHBoxLayout()
        body.setSpacing(20)
        layout.addLayout(body, 1)
        drawing = QVBoxLayout()
        drawing.setSpacing(10)
        body.addLayout(drawing, 1)
        self.canvas = DrawingCanvas()
        drawing.addWidget(self.canvas, 1)

        actions = QHBoxLayout()
        self.recognize_button = QPushButton("Распознать")
        self.recognize_button.setObjectName("recognize")
        clear = QPushButton("Очистить")
        actions.addWidget(self.recognize_button)
        actions.addWidget(clear)
        actions.addStretch()
        drawing.addLayout(actions)

        body.addLayout(self._result_sidebar())

        self.recognize_button.clicked.connect(self.recognize)
        clear.clicked.connect(self.canvas.clear)
        self.canvas.changed.connect(self.reset_result)
        self.group.currentIndexChanged.connect(self.recognition_options_changed)
        self.model.currentIndexChanged.connect(self.change_model)
        self.guide_toggle.toggled.connect(self.toggle_guides)
        self.language.currentIndexChanged.connect(self.change_language)

        self.reset_result()
        self.resize(800, 535)

    def _result_sidebar(self) -> QVBoxLayout:
        sidebar = QVBoxLayout()
        sidebar.setSpacing(10)
        panel = QWidget()
        panel.setObjectName("result-panel")
        panel.setMinimumWidth(168)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 14, 16, 14)
        panel_layout.setSpacing(2)
        result_label = QLabel("Результат")
        result_label.setObjectName("result-label")
        panel_layout.addWidget(result_label)
        self.result = QLabel("—")
        self.result.setObjectName("result")
        self.result.setAccessibleName("Распознанный символ")
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setAlignment(Qt.AlignmentFlag.AlignCenter)
        panel_layout.addWidget(self.result)
        sidebar.addWidget(panel)

        self.probability_panel = QWidget()
        self.probability_panel.setObjectName("probability-panel")
        probability_layout = QVBoxLayout(self.probability_panel)
        probability_layout.setContentsMargins(16, 14, 16, 14)
        heading = QLabel("Вероятности")
        heading.setObjectName("probability-label")
        probability_layout.addWidget(heading)
        rows = QWidget()
        self.probability_grid = QGridLayout(rows)
        self.probability_grid.setContentsMargins(0, 0, 0, 0)
        self.probability_grid.setVerticalSpacing(6)
        self.probability_grid.setColumnStretch(1, 1)
        self.probability_scroll = QScrollArea()
        self.probability_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.probability_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.probability_scroll.setWidgetResizable(True)
        self.probability_scroll.setWidget(rows)
        probability_layout.addWidget(self.probability_scroll)
        self.probability_rows = {}
        sidebar.addWidget(self.probability_panel)

        self.status = QLabel()
        self.status.setObjectName("status")
        self.status.setFixedWidth(168)
        self.status.setWordWrap(True)
        sidebar.addWidget(self.status)
        sidebar.addStretch()
        return sidebar

    def reset_result(self) -> None:
        self.recognize_button.setEnabled(not self.canvas.active)
        self.result.setText("—")
        self.probability_panel.hide()
        self.status.clear()

    def change_language(self, index: int) -> None:
        if index not in self.image_models:
            path = MODELS_DIR / "cyrillic_symbols.npz"
            try:
                image = Recognizer(path)
                if image.alphabet != CYRILLIC:
                    raise ValueError(f"{path}: для режима «Кириллица» нужна модель кириллицы")
            except (OSError, ValueError) as error:
                with QSignalBlocker(self.language):
                    self.language.setCurrentIndex(self.language_index)
                self.status.setText(f"Не удалось загрузить модель кириллицы. {error}")
                return
            self.image_models[index] = image
        previous = self.group.currentText()
        self.group_preferences[self.language_index] = previous
        self.language_index = index
        self.recognizer = self.image_models[index]
        self.trajectory_recognizer, self.hybrid_recognizer = self.trajectory_models.get(index, (None, None))
        with QSignalBlocker(self.guide_toggle):
            self.guide_toggle.setChecked(self.guide_preferences[index])
        self.canvas.guides = WRITING_GUIDES if self.guide_toggle.isChecked() else None
        self.canvas.update()
        if previous in ("A–Z", "a–z"):
            previous = "Буквы"
        groups = CYRILLIC_GROUPS if index == 1 else LATIN_GROUPS
        with QSignalBlocker(self.group):
            self.group.clear()
            for name, alphabet in groups.items():
                self.group.addItem(name, alphabet)
            self.group.setCurrentText(self.group_preferences[index] or previous)
        self.change_model(self.model.currentIndex())

    def toggle_guides(self, enabled: bool) -> None:
        self.guide_preferences[self.language.currentIndex()] = enabled
        self.canvas.guides = WRITING_GUIDES if enabled else None
        self.canvas.update()
        self.recognition_options_changed()

    def recognition_options_changed(self) -> None:
        if self.canvas.clear_on_next_stroke:
            self.recognize()
        else:
            self.reset_result()

    def change_model(self, index: int) -> None:
        if index in (1, 2) and self.trajectory_recognizer is None:
            try:
                trajectory = TrajectoryRecognizer(self.trajectory_paths[self.language_index])
                hybrid = HybridRecognizer(self.recognizer, trajectory)
            except (ValueError, OSError) as error:
                with QSignalBlocker(self.model):
                    self.model.setCurrentIndex(0)
                self.recognition_options_changed()
                self.status.setText(f"Не удалось загрузить модель траектории. {error}")
                return
            self.trajectory_recognizer = trajectory
            self.hybrid_recognizer = hybrid
            self.trajectory_models[self.language_index] = trajectory, hybrid
        self.recognition_options_changed()

    def recognize(self) -> None:
        if self.canvas.active:
            return
        try:
            models = (self.recognizer, self.trajectory_recognizer, self.hybrid_recognizer)
            recognizer = models[self.model.currentIndex()]
            alphabet = self.group.currentData()
            guides = self.canvas.guides
            _, ranked = recognize_answers(recognizer, self.canvas.strokes, alphabet, guides=guides)
        except (ValueError, OSError) as error:
            self.reset_result()
            self.status.setText(str(error))
            return
        self.status.clear()
        self.result.setText("/".join(ranked[0][0]))
        self._show_probabilities(ranked)
        self.canvas.clear_on_next_stroke = True

    def _show_probabilities(self, ranked: RankedAnswers) -> None:
        for symbol, value in self.probability_rows.values():
            symbol.hide()
            value.hide()
        for row, (labels, probability) in enumerate(ranked):
            if probability <= 0.01:
                break
            label = "/".join(labels)
            if label not in self.probability_rows:
                symbol = QLabel(label)
                symbol.setTextFormat(Qt.TextFormat.PlainText)
                symbol.setObjectName("probability-symbol")
                symbol.setAlignment(Qt.AlignmentFlag.AlignCenter)
                value = QLabel()
                value.setObjectName("probability-value")
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                value.setAccessibleName(f"Вероятность символа {label}")
                self.probability_rows[label] = symbol, value
            symbol, value = self.probability_rows[label]
            self.probability_grid.addWidget(symbol, row, 0)
            self.probability_grid.addWidget(value, row, 1)
            percent = f"{probability * 100:.2f}".replace(".", ",")
            value.setText(f"{percent} %")
            symbol.show()
            value.show()
        self.probability_scroll.setFixedHeight(min(self.probability_grid.sizeHint().height(), 220))
        self.probability_scroll.verticalScrollBar().setValue(0)
        self.probability_panel.show()


def main() -> int:
    parser = argparse.ArgumentParser(description="SymbolOnLine")
    parser.add_argument("--symbols-model", type=Path, default=SYMBOLS_MODEL)
    parser.add_argument("--trajectory-model", type=Path, default=TRAJECTORY_MODEL)
    args, qt_options = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_options])
    app.setApplicationName("SymbolOnLine")
    window = MainWindow(args.symbols_model, args.trajectory_model)
    window.model.setCurrentText("Гибридная")
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
