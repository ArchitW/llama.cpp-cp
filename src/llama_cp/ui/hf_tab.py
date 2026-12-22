"""Hugging Face GGUF search, file listing, and download UI."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from llama_cp.config import Config
from llama_cp.hf_worker import DownloadWorker, FilesWorker, SearchWorker

log = logging.getLogger(__name__)


def human_size(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "?"
    return f"{size_bytes / 1024 ** 3:.2f} GB"


def human_speed(bytes_per_second: float) -> str:
    if bytes_per_second <= 0:
        return "—"
    return f"{bytes_per_second / 1024 ** 2:.1f} MB/s"


def fits_in_vram(size_bytes: int, vram_total_gib: float) -> bool | None:
    """True/False when VRAM is known, None when it cannot be determined.

    A model fits when its file size plus ~30% headroom stays under total VRAM.
    """
    if vram_total_gib <= 0:
        return None
    return size_bytes * 1.3 < vram_total_gib * 1024 ** 3


class HfTab(QWidget):
    download_completed = Signal()

    def __init__(self, config: Config, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._workers: set = set()
        self._search_worker: SearchWorker | None = None
        self._files_worker: FilesWorker | None = None
        self._download_worker: DownloadWorker | None = None
        self._repo_id: str | None = None
        self._last_progress_time = 0.0
        self._last_progress_bytes = 0
        self._speed = 0.0
        self._vram_total_gib = 0.0
        self._file_rows: list = []

        self._build_ui()

    # -- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        self.query_edit = QLineEdit()
        self.query_edit.setPlaceholderText("Search GGUF repos on Hugging Face…")
        self.query_edit.returnPressed.connect(self.start_search)
        self.search_button = QPushButton("Search")
        self.search_button.clicked.connect(self.start_search)

        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.Password)
        self.token_edit.setPlaceholderText("HF token (optional)")
        self.token_edit.setText(self.config.hf_token)
        self.token_edit.setToolTip("Stored in ~/.config/llama-control-panel/config.json")
        self.token_edit.editingFinished.connect(self._save_token)

        search_card = QFrame()
        search_card.setObjectName("card")
        search_row = QHBoxLayout(search_card)
        search_row.setContentsMargins(14, 10, 14, 10)
        search_row.setSpacing(8)
        self.search_button.setObjectName("primaryButton")
        token_label = QLabel("Token")
        token_label.setObjectName("fieldLabel")
        self.token_edit.setMaximumWidth(240)
        self.query_edit.setMinimumHeight(30)
        self.token_edit.setMinimumHeight(30)
        search_row.addWidget(self.query_edit, 3)
        search_row.addWidget(self.search_button)
        search_row.addSpacing(8)
        search_row.addWidget(token_label)
        search_row.addWidget(self.token_edit, 1)

        self.repo_table = QTableWidget(0, 4)
        self.repo_table.setHorizontalHeaderLabels(["Repository", "Downloads", "Likes", "Last modified"])
        self.repo_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.repo_table.setSelectionMode(QTableWidget.SingleSelection)
        self.repo_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.repo_table.verticalHeader().setVisible(False)
        self.repo_table.verticalHeader().setDefaultSectionSize(38)
        self.repo_table.setAlternatingRowColors(True)
        self.repo_table.setShowGrid(False)
        repo_header = self.repo_table.horizontalHeader()
        repo_header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        repo_header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in (1, 2, 3):
            repo_header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.repo_table.itemSelectionChanged.connect(self._on_repo_selected)

        self.files_table = QTableWidget(0, 4)
        self.files_table.setHorizontalHeaderLabels(["File", "Size", "Runs here", ""])
        self.files_table.horizontalHeaderItem(2).setToolTip(
            "Whether this model fits in GPU VRAM.\n"
            "Formula: file size × 1.3 < total VRAM\n"
            "(the 1.3× adds ~30% headroom for KV cache and compute buffers)"
        )
        self.files_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.files_table.verticalHeader().setVisible(False)
        self.files_table.verticalHeader().setDefaultSectionSize(40)
        self.files_table.setAlternatingRowColors(True)
        self.files_table.setShowGrid(False)
        files_header = self.files_table.horizontalHeader()
        files_header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        files_header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in (1, 2):
            files_header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        files_header.setSectionResizeMode(3, QHeaderView.Fixed)
        self.files_table.setColumnWidth(3, 112)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(18)
        self.status_label = QLabel("Idle")
        self.status_label.setObjectName("mutedLabel")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel_download)

        download_card = QFrame()
        download_card.setObjectName("card")
        download_row = QHBoxLayout(download_card)
        download_row.setContentsMargins(14, 10, 14, 10)
        download_row.setSpacing(10)
        download_row.addWidget(self.progress_bar, 3)
        download_row.addWidget(self.status_label, 2)
        download_row.addWidget(self.cancel_button)

        repo_label = QLabel("Repositories")
        repo_label.setObjectName("sectionTitle")
        files_label = QLabel("GGUF files in selected repository")
        files_label.setObjectName("sectionTitle")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(search_card)
        layout.addWidget(repo_label)
        layout.addWidget(self.repo_table, 3)
        layout.addWidget(files_label)
        layout.addWidget(self.files_table, 2)
        layout.addWidget(download_card)

    def _save_token(self) -> None:
        self.config.hf_token = self.token_edit.text()

    # -- search ----------------------------------------------------------

    def start_search(self) -> None:
        if self._search_worker is not None:
            return
        self.search_button.setEnabled(False)
        self.status_label.setText("Searching…")
        worker = SearchWorker(self.query_edit.text(), self.config.hf_token, self)
        worker.results.connect(self._on_search_results)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(lambda: self._finish_search(worker))
        self._search_worker = worker
        self._track(worker)
        worker.start()

    def _finish_search(self, worker: SearchWorker) -> None:
        if self._search_worker is worker:
            self._search_worker = None
        self.search_button.setEnabled(True)
        self._untrack(worker)

    def _on_search_results(self, rows: list) -> None:
        self.repo_table.setRowCount(0)
        self.files_table.setRowCount(0)
        self._repo_id = None
        for row_index, row in enumerate(rows):
            self.repo_table.insertRow(row_index)
            repo_item = QTableWidgetItem(row["repo_id"])
            repo_item.setData(Qt.UserRole, row["repo_id"])
            self.repo_table.setItem(row_index, 0, repo_item)
            self.repo_table.setItem(row_index, 1, QTableWidgetItem(f"{row['downloads']:,}"))
            self.repo_table.setItem(row_index, 2, QTableWidgetItem(f"{row['likes']:,}"))
            modified = row["last_modified"]
            self.repo_table.setItem(
                row_index, 3,
                QTableWidgetItem(modified.strftime("%Y-%m-%d") if modified else "?"),
            )
        self.status_label.setText(f"{len(rows)} repositories" if rows else "No GGUF repositories found")

    # -- file listing ----------------------------------------------------

    def _on_repo_selected(self) -> None:
        items = self.repo_table.selectedItems()
        if not items:
            return
        repo_id = self.repo_table.item(items[0].row(), 0).data(Qt.UserRole)
        if not repo_id or repo_id == self._repo_id:
            return
        self._repo_id = repo_id
        self.files_table.setRowCount(0)
        if self._files_worker is not None:
            self._files_worker.cancel()

        worker = FilesWorker(repo_id, self.config.hf_token, self)
        worker.results.connect(self._on_files_results)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(lambda: self._finish_files(worker))
        self._files_worker = worker
        self._track(worker)
        self.status_label.setText(f"Listing files in {repo_id}…")
        worker.start()

    def _finish_files(self, worker: FilesWorker) -> None:
        if self._files_worker is worker:
            self._files_worker = None
        self._untrack(worker)

    def _on_files_results(self, rows: list) -> None:
        self._file_rows = rows
        self._render_files()
        self.status_label.setText(f"{len(rows)} .gguf files" if rows else "No .gguf files in this repo")

    def _render_files(self) -> None:
        self.files_table.setRowCount(0)
        for row_index, row in enumerate(self._file_rows):
            self.files_table.insertRow(row_index)
            self.files_table.setItem(row_index, 0, QTableWidgetItem(row["filename"]))
            self.files_table.setItem(row_index, 1, QTableWidgetItem(human_size(row["size"])))

            fit = fits_in_vram(row["size"], self._vram_total_gib)
            formula = "Formula: file size × 1.3 < total VRAM"
            if fit is None:
                text, color, tip = "—", "#9aa6b8", f"Total VRAM unknown (no NVIDIA GPU detected).\n{formula}"
            else:
                needed = human_size(int(row["size"] * 1.3))
                vram = f"{self._vram_total_gib:.1f} GB"
                if fit:
                    text, color = "Yes", "#56d364"
                    tip = f"Fits: needs about {needed} of VRAM.\n{formula}\n({needed} < {vram})"
                else:
                    text, color = "No", "#ff7b72"
                    tip = f"Too big: needs about {needed} of VRAM.\n{formula}\n({needed} ≥ {vram})"
            fit_item = QTableWidgetItem(text)
            fit_item.setForeground(QColor(color))
            fit_item.setToolTip(tip)
            self.files_table.setItem(row_index, 2, fit_item)

            download_button = QPushButton("Download")
            download_button.setObjectName("tableAction")
            download_button.clicked.connect(
                lambda _=False, name=row["filename"]: self._start_download(name)
            )
            self.files_table.setCellWidget(row_index, 3, download_button)

    def set_vram_total_gib(self, total_gib: float) -> None:
        """Update the fit column when the GPU total becomes known/changes."""
        if total_gib == self._vram_total_gib:
            return
        self._vram_total_gib = total_gib
        if self._file_rows:
            self._render_files()

    # -- download --------------------------------------------------------

    def _start_download(self, filename: str) -> None:
        if self._download_worker is not None:
            QMessageBox.information(self, "Download in progress", "Wait for the current download or cancel it.")
            return
        if not self._repo_id:
            return
        models_dir = self.config.models_dir
        if not models_dir:
            QMessageBox.warning(
                self, "No models directory",
                "Set a models directory in the Local Models tab before downloading.",
            )
            return

        self._save_token()
        self._last_progress_time = time.monotonic()
        self._last_progress_bytes = 0
        self._speed = 0.0
        self.progress_bar.setValue(0)
        self.cancel_button.setEnabled(True)
        self.status_label.setText(f"Downloading {Path(filename).name}…")

        worker = DownloadWorker(self._repo_id, filename, models_dir, self.config.hf_token, self)
        worker.progress.connect(self._on_download_progress)
        worker.downloaded.connect(self._on_downloaded)
        worker.cancelled.connect(self._on_download_cancelled)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(lambda: self._finish_download(worker))
        self._download_worker = worker
        self._track(worker)
        worker.start()

    def _on_download_progress(self, done: int, total: int) -> None:
        if total > 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(int(done * 100 / total))
            fraction = f"{human_size(done)} / {human_size(total)}"
        else:
            self.progress_bar.setRange(0, 0)
            fraction = human_size(done)

        now = time.monotonic()
        elapsed = now - self._last_progress_time
        if elapsed >= 0.5:
            delta = done - self._last_progress_bytes
            instant = delta / elapsed if delta > 0 else 0.0
            self._speed = instant if self._speed == 0 else 0.7 * self._speed + 0.3 * instant
            self._last_progress_time = now
            self._last_progress_bytes = done
        self.status_label.setText(f"{fraction} · {human_speed(self._speed)}")

    def _on_downloaded(self, path: str) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_label.setText(f"Saved {Path(path).name}")
        self.download_completed.emit()

    def _on_download_cancelled(self) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText("Download cancelled (partial file kept for resume)")

    def _finish_download(self, worker: DownloadWorker) -> None:
        if self._download_worker is worker:
            self._download_worker = None
        self.cancel_button.setEnabled(False)
        self._untrack(worker)

    def _cancel_download(self) -> None:
        if self._download_worker is not None:
            self.cancel_button.setEnabled(False)
            self.status_label.setText("Cancelling…")
            self._download_worker.cancel()

    # -- shared ----------------------------------------------------------

    def _on_worker_failed(self, message: str) -> None:
        self.status_label.setText(message)
        QMessageBox.warning(self, "Request failed", message)

    def _track(self, worker) -> None:
        self._workers.add(worker)

    def _untrack(self, worker) -> None:
        self._workers.discard(worker)
        worker.deleteLater()

    def cancel_all(self) -> None:
        """Cancel in-flight work and wait briefly, for application shutdown."""
        workers = list(self._workers)
        for worker in workers:
            worker.cancel()
        for worker in workers:
            if worker.wait(5000):
                continue
            # Last resort: a QThread destroyed while running crashes the process.
            log.warning("Worker %s did not stop in 5 s; terminating", type(worker).__name__)
            worker.terminate()
            worker.wait(1000)
