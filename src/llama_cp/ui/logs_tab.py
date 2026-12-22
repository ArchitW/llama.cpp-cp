"""Live read-only console for llama-server output."""

from __future__ import annotations

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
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
        self.console.setObjectName("console")
        self.console.setReadOnly(True)
        self.console.setPlaceholderText("llama-server output will appear here")
        self.console.setMaximumBlockCount(MAX_LINES)
        self.console.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))

        self.auto_scroll = QCheckBox("Auto-scroll")
        self.auto_scroll.setChecked(True)

        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.clear)
        copy_button = QPushButton("Copy All")
        copy_button.clicked.connect(self.copy_all)

        clear_button.setObjectName("tableAction")
        copy_button.setObjectName("tableAction")
        title = QLabel("llama-server output")
        title.setObjectName("sectionTitle")

        toolbar = QFrame()
        toolbar.setObjectName("card")
        controls = QHBoxLayout(toolbar)
        controls.setContentsMargins(14, 8, 14, 8)
        controls.setSpacing(8)
        controls.addWidget(title)
        controls.addStretch(1)
        controls.addWidget(self.auto_scroll)
        controls.addWidget(clear_button)
        controls.addWidget(copy_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(toolbar)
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
