import argparse
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStyleOptionComboBox,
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
QLabel#heading { font-size: 25px; font-weight: 600; }
QLabel#field-label, QLabel#status { color: #526078; font-size: 12px; }
QLabel#field-label { font-weight: 600; }
QFrame#toolbar, QWidget#answer-sidebar {
    background: #ffffff; border: 1px solid #d6dee9; border-radius: 12px;
}
QFrame#result-background { background: #edf2ff; border-radius: 9px; }
QLabel#result-label, QLabel#probability-label { color: #3d4e70; font-size: 15px; font-weight: 600; }
QLabel#probability-symbol {
    background: #edf2ff; color: #264fc9; border-radius: 6px; padding: 0 3px;
    font-size: 16px; font-weight: 600;
}
QLabel#probability-value { color: #263b61; font-size: 13px; font-weight: 600; }
QLabel#result { color: #264fc9; font-size: 91px; font-weight: 600; }
QScrollArea#probability-scroll, QWidget#probability-rows { background: transparent; border: 0; }
QProgressBar { background: #edf2ff; border: 0; border-radius: 3px; }
QProgressBar::chunk { background: #264fc9; border-radius: 3px; }
QPushButton, QComboBox {
    color: #1b2536; background: #ffffff; border: 1px solid #c4cfdf; border-radius: 7px;
    font-size: 13px; font-weight: 600;
}
QPushButton { padding: 2px 12px; }
QPushButton:hover { background: #e8eef9; }
QPushButton:pressed { background: #d6e2f8; }
QPushButton#language-option { padding: 1px 5px; }
QPushButton#language-option:checked { color: #264fc9; background: #edf2ff; }
QPushButton#language-option:checked:hover { background: #e8eef9; }
QPushButton#recognize { color: #ffffff; background: #264fc9; border-color: #264fc9; }
QPushButton#recognize:hover { background: #1f43ad; }
QPushButton#recognize:pressed { background: #1b378c; }
QPushButton#recognize:disabled { color: #526078; background: #e8eef9; border-color: #c4cfdf; }
QPushButton:focus, QPushButton#recognize:focus, QComboBox:focus { border-color: #121e39; }
QComboBox { padding: 1px 2px 1px 9px; }
QComboBox:hover { background: #e8eef9; }
QComboBox::drop-down { subcontrol-origin: border; subcontrol-position: center right; width: 25px; border: 0; }
QComboBox::down-arrow { width: 0; height: 0; }
QComboBox QAbstractItemView {
    color: #1b2536; background: #ffffff; border: 1px solid #c4cfdf;
    selection-color: #264fc9; selection-background-color: #edf2ff;
}
QCheckBox { color: #1b2536; font-size: 13px; font-weight: 600; spacing: 8px; }
QCheckBox::indicator {
    width: 15px; height: 15px; border: 1px solid #c4cfdf; border-radius: 4px; background: #ffffff;
}
QCheckBox::indicator:checked { background: #264fc9; border-color: #264fc9; }
QCheckBox::indicator:checked:hover { background: #1f43ad; border-color: #1f43ad; }
QCheckBox::indicator:focus { border-color: #121e39; }
QScrollBar:vertical { width: 7px; background: #edf2ff; border: 0; }
QScrollBar::handle:vertical { background: #b3c5db; border-radius: 3px; min-height: 18px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: #edf2ff; }
"""


class ToolbarComboBox(QComboBox):
    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        area = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxArrow, self
        )
        x, y = QRectF(area).center().toTuple()
        arrow = QPainterPath(QPointF(x - 3.5, y - 1.5))
        arrow.lineTo(x, y + 2)
        arrow.lineTo(x + 3.5, y - 1.5)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#526078"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(arrow)


class GuideCheckBox(QCheckBox):
    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        area = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        x, y = QRectF(area).center().toTuple()
        check = QPainterPath(QPointF(x - 3.5, y))
        check.lineTo(x - 1, y + 2.5)
        check.lineTo(x + 3.5, y - 2)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#ffffff"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(check)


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
        layout.setContentsMargins(24, 20, 24, 21)
        layout.setSpacing(0)
        heading = QLabel("Распознавание символов")
        heading.setObjectName("heading")
        heading.setFixedHeight(34)
        layout.addWidget(heading)
        layout.addSpacing(10)
        layout.addWidget(self._settings_toolbar())
        layout.addSpacing(18)

        body = QHBoxLayout()
        body.setSpacing(18)
        layout.addLayout(body, 1)
        drawing_area = QWidget()
        drawing = QVBoxLayout(drawing_area)
        drawing.setContentsMargins(0, 0, 0, 3)
        drawing.setSpacing(13)
        body.addWidget(drawing_area, 1)
        self.canvas = DrawingCanvas()
        self.canvas.setAccessibleDescription("Нарисуйте букву, цифру или знак")
        drawing.addWidget(self.canvas, 1)

        actions = QHBoxLayout()
        actions.setSpacing(9)
        self.recognize_button = QPushButton("Распознать")
        self.recognize_button.setObjectName("recognize")
        self.recognize_button.setMinimumWidth(155)
        clear = QPushButton("Очистить")
        clear.setMinimumWidth(110)
        self.recognize_button.setFixedHeight(40)
        clear.setFixedHeight(40)
        actions.addWidget(self.recognize_button)
        actions.addWidget(clear)
        actions.addStretch()
        drawing.addLayout(actions)

        body.addWidget(self._result_sidebar())

        self.recognize_button.clicked.connect(self.recognize)
        clear.clicked.connect(self.canvas.clear)
        self.canvas.changed.connect(self.reset_result)
        self.group.currentIndexChanged.connect(self.recognition_options_changed)
        self.model.currentIndexChanged.connect(self.change_model)
        self.guide_toggle.toggled.connect(self.toggle_guides)

        self.setStyleSheet(WORKSPACE_STYLE)
        self.reset_result()
        self.resize(920, 608)

    def _settings_toolbar(self) -> QFrame:
        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar.setFixedHeight(75)
        options = QHBoxLayout(toolbar)
        options.setContentsMargins(14, 8, 14, 10)
        options.setSpacing(17)

        self.language = QComboBox(toolbar)
        self.language.addItems(["Латиница", "Кириллица"])
        self.language.hide()
        alphabet_selector = QWidget()
        alphabet_selector.setAccessibleName("Алфавит")
        segments = QHBoxLayout(alphabet_selector)
        segments.setContentsMargins(0, 0, 0, 0)
        segments.setSpacing(4)
        language_buttons = QButtonGroup(alphabet_selector)
        for index in range(self.language.count()):
            button = QPushButton(self.language.itemText(index))
            button.setObjectName("language-option")
            button.setMinimumWidth(91)
            button.setFixedHeight(34)
            button.setCheckable(True)
            language_buttons.addButton(button, index)
            segments.addWidget(button)
        language_buttons.button(self.language.currentIndex()).setChecked(True)
        language_buttons.idClicked.connect(self.language.setCurrentIndex)
        self.language.currentIndexChanged.connect(self.change_language)
        # A failed load can restore the previous index while signals are blocked.
        self.language.currentIndexChanged.connect(
            lambda: language_buttons.button(self.language.currentIndex()).setChecked(True)
        )

        self.group = ToolbarComboBox()
        self.group.setAccessibleName("Группа символов")
        self.group.setMinimumWidth(143)
        self.group.setFixedHeight(34)
        for name, alphabet in LATIN_GROUPS.items():
            self.group.addItem(name, alphabet)
        self.model = ToolbarComboBox()
        self.model.setAccessibleName("Модель распознавания")
        self.model.setMinimumWidth(171)
        self.model.setFixedHeight(34)
        self.model.addItems(["По изображению", "По траектории", "Гибридная"])

        for name, control in (("Алфавит", alphabet_selector), ("Группа", self.group), ("Модель", self.model)):
            field = QVBoxLayout()
            field.setSpacing(3)
            caption = QLabel(name)
            caption.setObjectName("field-label")
            caption.setFixedHeight(16)
            caption.setBuddy(control)
            field.addWidget(caption)
            field.addWidget(control)
            options.addLayout(field)

        options.addStretch()
        self.guide_toggle = GuideCheckBox("Разлиновка")
        self.guide_toggle.setMinimumWidth(111)
        self.guide_toggle.setFixedHeight(34)
        guide_field = QVBoxLayout()
        guide_field.setSpacing(0)
        guide_field.addSpacing(19)
        guide_field.addWidget(self.guide_toggle)
        options.addLayout(guide_field)
        return toolbar

    def _result_sidebar(self) -> QWidget:
        sidebar = QWidget()
        sidebar.setObjectName("answer-sidebar")
        sidebar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        sidebar.setFixedWidth(290)
        stack = QVBoxLayout(sidebar)
        stack.setContentsMargins(0, 0, 0, 12)
        stack.setSpacing(12)

        panel = QWidget()
        panel.setFixedHeight(192)
        panel_layout = QGridLayout(panel)
        panel_layout.setContentsMargins(15, 13, 15, 0)
        background = QFrame()
        background.setObjectName("result-background")
        background.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        panel_layout.addWidget(background, 0, 0)
        result_layout = QVBoxLayout()
        result_layout.setSpacing(0)
        result_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_label = QLabel("Результат")
        result_label.setObjectName("result-label")
        result_label.setFixedHeight(24)
        result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(result_label)
        self.result = QLabel("—")
        self.result.setObjectName("result")
        self.result.setAccessibleName("Распознанный символ")
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result.setFixedHeight(124)
        result_layout.addWidget(self.result)
        panel_layout.addLayout(result_layout, 0, 0)
        stack.addWidget(panel)

        self.probability_panel = QWidget()
        probability_layout = QVBoxLayout(self.probability_panel)
        probability_layout.setContentsMargins(15, 0, 15, 0)
        probability_layout.setSpacing(6)
        heading = QLabel("Вероятности")
        heading.setObjectName("probability-label")
        heading.setFixedHeight(22)
        probability_layout.addWidget(heading)
        rows = QWidget()
        rows.setObjectName("probability-rows")
        self.probability_grid = QGridLayout(rows)
        self.probability_grid.setContentsMargins(0, 0, 0, 0)
        self.probability_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.probability_grid.setVerticalSpacing(6)
        self.probability_grid.setHorizontalSpacing(10)
        self.probability_grid.setColumnStretch(1, 1)
        self.probability_scroll = QScrollArea()
        self.probability_scroll.setObjectName("probability-scroll")
        self.probability_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.probability_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.probability_scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.probability_scroll.setWidgetResizable(True)
        self.probability_scroll.setWidget(rows)
        probability_layout.addWidget(self.probability_scroll, 1)
        probability_layout.addStretch()
        self.probability_rows = {}
        self.probability_bars = []
        stack.addWidget(self.probability_panel, 1)

        self.status = QLabel()
        self.status.setObjectName("status")
        self.status.setContentsMargins(15, 0, 15, 0)
        self.status.setWordWrap(True)
        stack.addWidget(self.status)
        stack.addStretch()
        return sidebar

    def _set_status(self, text: str = "") -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def reset_result(self) -> None:
        self.recognize_button.setEnabled(not self.canvas.active)
        self.result.setText("—")
        self.probability_panel.hide()
        self._set_status()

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
                self._set_status(f"Не удалось загрузить модель кириллицы. {error}")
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
                self._set_status(f"Не удалось загрузить модель траектории. {error}")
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
            self._set_status(str(error))
            return
        self._set_status()
        self.result.setText("/".join(ranked[0][0]))
        self._show_probabilities(ranked)
        self.canvas.clear_on_next_stroke = True

    def _show_probabilities(self, ranked: RankedAnswers) -> None:
        for symbol, value in self.probability_rows.values():
            symbol.hide()
            value.hide()
        for bar in self.probability_bars:
            bar.hide()
        for row, (labels, probability) in enumerate(ranked):
            if probability <= 0.01:
                break
            label = "/".join(labels)
            if label not in self.probability_rows:
                symbol = QLabel(label)
                symbol.setTextFormat(Qt.TextFormat.PlainText)
                symbol.setObjectName("probability-symbol")
                symbol.setAlignment(Qt.AlignmentFlag.AlignCenter)
                symbol.setMinimumWidth(29)
                symbol.setFixedHeight(29)
                value = QLabel()
                value.setObjectName("probability-value")
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                value.setAccessibleName(f"Вероятность символа {label}")
                value.setMinimumWidth(58)
                value.setFixedHeight(31)
                self.probability_rows[label] = symbol, value
            if row == len(self.probability_bars):
                bar = QProgressBar()
                bar.setRange(0, 10000)
                bar.setTextVisible(False)
                bar.setFixedHeight(7)
                self.probability_grid.addWidget(bar, row, 1, Qt.AlignmentFlag.AlignVCenter)
                self.probability_bars.append(bar)
            symbol, value = self.probability_rows[label]
            bar = self.probability_bars[row]
            self.probability_grid.addWidget(symbol, row, 0)
            self.probability_grid.addWidget(value, row, 2)
            percent = f"{probability * 100:.2f}".replace(".", ",")
            value.setText(f"{percent} %")
            bar.setValue(round(probability * bar.maximum()))
            symbol.show()
            value.show()
            bar.show()
        self.probability_scroll.setMaximumHeight(min(self.probability_grid.sizeHint().height(), 220))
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
