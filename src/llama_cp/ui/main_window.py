"""Main window: tab host, live resource readouts, and clean shutdown."""

from __future__ import annotations

import logging

import psutil
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from llama_cp.config import Config
from llama_cp.server_manager import ERROR, RUNNING, STARTING, STOPPED, ServerManager
from llama_cp.ui.hf_tab import HfTab
from llama_cp.ui.local_tab import LocalTab
from llama_cp.ui.logs_tab import LogsTab
from llama_cp.ui.runtime_tab import RuntimeTab

log = logging.getLogger(__name__)

BADGE_STYLES = {
    STOPPED: "color: #9aa6b8; background: #1e222b; border: 1px solid #2d3340; border-radius: 10px; padding: 2px 10px; font-weight: 600;",
    STARTING: "color: #e3b341; background: #2e2715; border: 1px solid #4a3d18; border-radius: 10px; padding: 2px 10px; font-weight: 600;",
    RUNNING: "color: #56d364; background: #17301f; border: 1px solid #24512f; border-radius: 10px; padding: 2px 10px; font-weight: 600;",
    ERROR: "color: #ff7b72; background: #331d1f; border: 1px solid #5a2b2e; border-radius: 10px; padding: 2px 10px; font-weight: 600;",
}


class MainWindow(QMainWindow):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.server = ServerManager(self)
        self._nvml_handle = None
        self._nvml = None
        self._vram_total_gib = 0.0

        self.setWindowTitle("llama control panel — server controller & GGUF models")
        self.setMinimumSize(900, 600)
        self.resize(1200, 780)

        self.local_tab = LocalTab(config, self.server)
        self.hf_tab = HfTab(config)
        self.runtime_tab = RuntimeTab(config)
        self.logs_tab = LogsTab()

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.local_tab, "Local Models")
        self.tabs.addTab(self.local_tab.advanced_tab, "Advanced Options")
        self.tabs.addTab(self.hf_tab, "Hugging Face")
        self.tabs.addTab(self.runtime_tab, "llama.cpp")
        self.tabs.addTab(self.logs_tab, "Logs")

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(14, 10, 14, 8)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.tabs)
        self.setCentralWidget(central)

        self._build_status_bar()
        self._connect_signals()
        self._init_gpu()

        self._push_budget()
        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._update_stats)
        self._stats_timer.start(1000)
        self._update_stats()

    # -- status bar ------------------------------------------------------

    def _build_status_bar(self) -> None:
        self.ram_label = QLabel("RAM —")
        self.gpu_label = QLabel("VRAM —")
        self.badge_label = QLabel(STOPPED)
        self.badge_label.setStyleSheet(BADGE_STYLES[STOPPED])

        bar = self.statusBar()
        bar.addPermanentWidget(self.ram_label)
        bar.addPermanentWidget(self.gpu_label)
        bar.addPermanentWidget(QLabel("Server:"))
        bar.addPermanentWidget(self.badge_label)

    def _connect_signals(self) -> None:
        self.server.log_line.connect(self.logs_tab.append_line)
        self.server.status_changed.connect(self._on_status_changed)
        self.server.error.connect(self._on_server_error)
        self.hf_tab.download_completed.connect(self.local_tab.refresh_models)
        self.runtime_tab.server_path_changed.connect(lambda _path: self.local_tab.refresh_binary())

    def _on_status_changed(self, state: str) -> None:
        self.badge_label.setText(state)
        self.badge_label.setStyleSheet(BADGE_STYLES.get(state, ""))
        self.local_tab.on_status_changed(state)

    def _on_server_error(self, message: str) -> None:
        log.warning("server error: %s", message)
        QMessageBox.warning(self, "llama-server", message)

    # -- resources -------------------------------------------------------

    def _init_gpu(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._vram_total_gib = (
                pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle).total / 1024 ** 3
            )
        except Exception as exc:  # noqa: BLE001 - GPU is optional
            log.info("No NVIDIA GPU telemetry available: %s", exc)
            self._nvml = None
            self._nvml_handle = None
            self.gpu_label.hide()

    def _push_budget(self) -> None:
        self.local_tab.set_budget(self._vram_total_gib, psutil.virtual_memory().available / 1024 ** 3)
        self.hf_tab.set_vram_total_gib(self._vram_total_gib)

    def _update_stats(self) -> None:
        memory = psutil.virtual_memory()
        self.local_tab.set_budget(self._vram_total_gib, memory.available / 1024 ** 3)
        self.ram_label.setText(
            f"RAM {memory.used / 1024 ** 3:.1f} / {memory.total / 1024 ** 3:.1f} GB ({memory.percent:.0f}%)"
        )

        if self._nvml is None or self._nvml_handle is None:
            return
        try:
            info = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
        except Exception as exc:  # noqa: BLE001 - driver may reset
            log.warning("GPU telemetry stopped: %s", exc)
            self._nvml = None
            self.gpu_label.hide()
            return
        used_gb = info.used / 1024 ** 3
        total_gb = info.total / 1024 ** 3
        percent = (info.used / info.total * 100) if info.total else 0
        self.gpu_label.setText(f"VRAM {used_gb:.1f} / {total_gb:.1f} GB ({percent:.0f}%)")

    # -- shutdown --------------------------------------------------------

    def closeEvent(self, event) -> None:
        if self.server.is_active:
            log.info("Stopping llama-server before exit")
            self.local_tab.shutdown()
        self.hf_tab.cancel_all()
        self.runtime_tab.cancel_all()
        self._stats_timer.stop()
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception as exc:  # noqa: BLE001
                log.info("nvmlShutdown failed: %s", exc)
        event.accept()
