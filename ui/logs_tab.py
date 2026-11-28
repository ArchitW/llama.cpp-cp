"""Live read-only console for llama-server output."""

from __future__ import annotations

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

MAX_LINES = 20_000


class LogsTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(MAX_LINES)
        self.console.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))

        self.auto_scroll = QCheckBox("Auto-scroll")
        self.auto_scroll.setChecked(True)

        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.clear)
        copy_button = QPushButton("Copy All")
        copy_button.clicked.connect(self.copy_all)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("llama-server output"))
        controls.addStretch(1)
        controls.addWidget(self.auto_scroll)
        controls.addWidget(clear_button)
        controls.addWidget(copy_button)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.console, 1)

    def append_line(self, text: str) -> None:
        self.console.appendPlainText(text)
        if self.auto_scroll.isChecked():
            scrollbar = self.console.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def clear(self) -> None:
        self.console.clear()

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.console.toPlainText())
