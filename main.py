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
QWidget { font-size: 13px; }
QTabWidget::pane { border: 1px solid #3a3d42; border-radius: 4px; }
QTabBar::tab { padding: 7px 16px; border: 1px solid #3a3d42; border-bottom: none;
               border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }
QTabBar::tab:selected { background: #2f3237; }
QGroupBox { border: 1px solid #3a3d42; border-radius: 4px; margin-top: 10px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
QLineEdit, QSpinBox, QComboBox { border: 1px solid #3a3d42; border-radius: 3px; padding: 4px 6px; }
QLineEdit:focus, QSpinBox:focus, QComboBox:focus { border-color: #3574f0; }
QPushButton { border: 1px solid #3a3d42; border-radius: 3px; padding: 5px 12px; background: #35373b; }
QPushButton:hover { background: #3d4045; }
QPushButton:pressed { background: #2a2c30; }
QPushButton:disabled { color: #6f737a; background: #2b2d30; }
QTableWidget { border: 1px solid #3a3d42; gridline-color: #34373c; }
QHeaderView::section { background: #2f3237; border: none; border-right: 1px solid #3a3d42;
                       padding: 5px; }
QProgressBar { border: 1px solid #3a3d42; border-radius: 3px; text-align: center; height: 18px; }
QProgressBar::chunk { background: #3574f0; border-radius: 2px; }
QPlainTextEdit { border: 1px solid #3a3d42; }
QStatusBar { border-top: 1px solid #3a3d42; }
"""


def dark_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#2b2d30"))
    palette.setColor(QPalette.WindowText, QColor("#dfe1e5"))
    palette.setColor(QPalette.Base, QColor("#1e1f22"))
    palette.setColor(QPalette.AlternateBase, QColor("#26282b"))
    palette.setColor(QPalette.Text, QColor("#dfe1e5"))
    palette.setColor(QPalette.Button, QColor("#35373b"))
    palette.setColor(QPalette.ButtonText, QColor("#dfe1e5"))
    palette.setColor(QPalette.Highlight, QColor("#3574f0"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ToolTipBase, QColor("#2b2d30"))
    palette.setColor(QPalette.ToolTipText, QColor("#dfe1e5"))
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
