"""Application entry point: dark styling, window creation, signal-safe exit."""

from __future__ import annotations

import logging
import signal
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from llama_cp.config import Config
from llama_cp.ui.main_window import MainWindow

STYLESHEET = """
* { font-size: 13px; }
QMainWindow, QDialog { background: #14161b; }
QWidget { color: #e4e8f0; }
QLabel { background: transparent; }
QLabel#sectionTitle { color: #9aa6b8; font-size: 12px; font-weight: 600; }
QLabel#mutedLabel { color: #9aa6b8; }
QLabel#fieldLabel { color: #b8c1d1; }

QTabWidget::pane {
    border: 1px solid #272c37;
    border-radius: 10px;
    background: #181b22;
    top: -1px;
}
QTabWidget::tab-bar { left: 6px; }
QTabBar::tab {
    background: transparent;
    color: #8f9bb0;
    padding: 9px 16px;
    margin-right: 2px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}
QTabBar::tab:hover { color: #dfe5f0; }
QTabBar::tab:selected {
    color: #f1f4fa;
    border-bottom: 2px solid #5b8def;
    font-weight: 600;
}

QFrame#card {
    background: #20242d;
    border: 1px solid #2a3040;
    border-radius: 10px;
}
QGroupBox {
    background: #20242d;
    border: 1px solid #2a3040;
    border-radius: 10px;
    margin-top: 14px;
    padding: 14px 12px 12px 12px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    top: 3px;
    padding: 0 6px;
    background: #20242d;
    color: #c9d2e2;
    font-size: 12px;
    font-weight: 600;
}

QLineEdit, QComboBox, QPlainTextEdit, QTextEdit {
    background: #12151b;
    border: 1px solid #303747;
    border-radius: 6px;
    padding: 5px 8px;
    color: #e4e8f0;
    selection-background-color: #2e5f9e;
    selection-color: #ffffff;
}
QLineEdit:hover, QComboBox:hover,
QPlainTextEdit:hover, QTextEdit:hover { border-color: #3d465a; }
QLineEdit:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus { border: 1px solid #5b8def; background: #141822; }
QLineEdit:disabled, QComboBox:disabled {
    color: #667085;
    background: #181b21;
    border-color: #262b35;
}
QComboBox QAbstractItemView {
    background: #20242d;
    border: 1px solid #303747;
    border-radius: 6px;
    padding: 4px;
    selection-background-color: #2b4a78;
    selection-color: #ffffff;
    outline: 0;
}

QPushButton {
    background: #262b36;
    border: 1px solid #343b4b;
    border-radius: 6px;
    padding: 6px 14px;
    min-height: 20px;
    color: #dfe5f0;
    font-weight: 500;
}
QPushButton:hover { background: #303746; border-color: #414a5e; }
QPushButton:pressed { background: #1e232c; }
QPushButton:focus { border: 1px solid #5b8def; }
QPushButton:disabled {
    background: #1b1f27;
    border-color: #262b35;
    color: #5d6677;
}
QPushButton#primaryButton {
    background: #3f7ae0;
    border: 1px solid #4f88eb;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryButton:hover { background: #4d87ea; border-color: #6b9df2; }
QPushButton#primaryButton:pressed { background: #3568c2; }
QPushButton#primaryButton:disabled {
    background: #222b3b;
    border-color: #2a3344;
    color: #5f6b80;
}
QPushButton#dangerButton { color: #ff8a8a; border-color: #4a2c33; }
QPushButton#dangerButton:hover { background: #3a242a; border-color: #6a3a44; }
QPushButton#tableAction {
    padding: 2px 12px;
    min-height: 16px;
    border-radius: 5px;
    background: #293242;
    border-color: #354359;
}
QPushButton#tableAction:hover { background: #33445c; border-color: #48607f; }
QPushButton#tableDanger {
    padding: 2px 10px;
    min-height: 16px;
    border-radius: 5px;
    color: #ff8a8a;
    background: #2a2026;
    border-color: #4a2c33;
}
QPushButton#tableDanger:hover { background: #38262d; border-color: #6a3a44; }

QTableWidget {
    background: #161920;
    alternate-background-color: #191d25;
    border: 1px solid #2a3040;
    border-radius: 8px;
    gridline-color: transparent;
    outline: 0;
    selection-background-color: #27456e;
    selection-color: #f2f5fa;
}
QTableWidget::item { padding: 6px 8px; border-bottom: 1px solid #202531; }
QTableWidget::item:hover { background: #1e2430; }
QTableWidget::item:selected { background: #27456e; color: #f2f5fa; }
QHeaderView::section {
    background: #1d212a;
    color: #98a4b7;
    border: none;
    border-bottom: 1px solid #2b3240;
    padding: 8px 10px;
    font-size: 12px;
    font-weight: 600;
}
QTableCornerButton::section { background: #1d212a; border: none; }
QTableWidget QPushButton { margin: 2px 4px; }

QHeaderView { background: transparent; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px 1px 2px 1px;
}
QScrollBar::handle:vertical {
    background: #333b4b;
    min-height: 28px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover { background: #46516a; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 1px 2px 1px 2px;
}
QScrollBar::handle:horizontal {
    background: #333b4b;
    min-width: 28px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover { background: #46516a; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }

QSplitter::handle { background: #232833; }
QSplitter::handle:hover { background: #303a4c; }
QSplitter::handle:horizontal { width: 4px; }

QProgressBar {
    background: #12151b;
    border: 1px solid #2a3040;
    border-radius: 6px;
    text-align: center;
    color: #dfe5f0;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar::chunk { background: #4f88eb; border-radius: 5px; }

QCheckBox { color: #cfd6e3; spacing: 8px; background: transparent; }
QCheckBox:disabled { color: #667085; }
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #4a5468;
    border-radius: 4px;
    background: #12151b;
}
QCheckBox::indicator:hover { border-color: #6b7a94; }
QCheckBox::indicator:checked {
    background: #3f7ae0;
    border-color: #5b8def;
}
QCheckBox::indicator:disabled {
    background: #181b21;
    border-color: #2a303d;
}
QCheckBox::indicator:checked:disabled {
    background: #2b3d5c;
    border-color: #334a6f;
}

QLineEdit#commandPreview {
    color: #aab4c6;
    font-family: monospace;
}
QPlainTextEdit#console {
    background: #0f1116;
    border: 1px solid #2a3040;
    border-radius: 8px;
    padding: 8px 10px;
    color: #c7d0de;
}

QToolTip {
    background: #20242d;
    color: #e4e8f0;
    border: 1px solid #3b4354;
    padding: 5px 7px;
}

QStatusBar {
    background: #111318;
    border-top: 1px solid #252a34;
    color: #9aa6b8;
    padding: 2px 6px;
}
QStatusBar QLabel { padding: 0 8px; color: #a8b2c4; }
QStatusBar::item { border: none; }

QLabel#badgeStopped {
    color: #9aa6b8; background: #1e222b; border: 1px solid #2d3340;
    border-radius: 10px; padding: 2px 10px; font-weight: 600;
}
QLabel#badgeStarting {
    color: #e3b341; background: #2e2715; border: 1px solid #4a3d18;
    border-radius: 10px; padding: 2px 10px; font-weight: 600;
}
QLabel#badgeRunning {
    color: #56d364; background: #17301f; border: 1px solid #24512f;
    border-radius: 10px; padding: 2px 10px; font-weight: 600;
}
QLabel#badgeError {
    color: #ff7b72; background: #331d1f; border: 1px solid #5a2b2e;
    border-radius: 10px; padding: 2px 10px; font-weight: 600;
}
"""


def dark_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#14161b"))
    palette.setColor(QPalette.WindowText, QColor("#e4e8f0"))
    palette.setColor(QPalette.Base, QColor("#12151b"))
    palette.setColor(QPalette.AlternateBase, QColor("#191d25"))
    palette.setColor(QPalette.Text, QColor("#e4e8f0"))
    palette.setColor(QPalette.Button, QColor("#262b36"))
    palette.setColor(QPalette.ButtonText, QColor("#dfe5f0"))
    palette.setColor(QPalette.Highlight, QColor("#3f7ae0"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipBase, QColor("#20242d"))
    palette.setColor(QPalette.ToolTipText, QColor("#e4e8f0"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor("#6f737a"))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#6f737a"))
    return palette


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = QApplication(sys.argv)
    app.setApplicationName("llama control panel")
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLESHEET)

    window = MainWindow(Config())
    window.showMaximized()

    # Qt does not run Python signal handlers on its own; a periodic no-op
    # timer gives the interpreter a chance so Ctrl+C closes the app cleanly.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(500)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
