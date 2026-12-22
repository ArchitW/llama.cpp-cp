"""Install a precompiled llama.cpp release or build one from source.

Linux only: the release assets this tab picks are the `ubuntu-*` nightlies.
Nothing here runs sudo, downloads are confirmed first, and every long step
streams to the console at the bottom of the tab.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from llama_cp.config import Config
from llama_cp.runtime_manager import (
    BACKEND_LABELS,
    BUILD_DISK_GIB,
    Asset,
    build_plan,
    check_tools,
    clone_step,
    detect_backend,
    find_server_binary,
    free_space_gib,
    release_install_dir,
    source_dir,
)
from llama_cp.runtime_workers import (
    CommandSequenceWorker,
    DownloadWorker,
    InstallWorker,
    ReleaseLookupWorker,
    UpdateWorker,
    VersionWorker,
)

log = logging.getLogger(__name__)


def human_mb(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "unknown size"
    return f"{size_bytes / 1024 ** 2:.1f} MB"


class RuntimeTab(QWidget):
    """Download, build, and adopt a llama-server binary."""

    server_path_changed = Signal(str)

    def __init__(self, config: Config, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._workers: set = set()
        self._lookup_worker: ReleaseLookupWorker | None = None
        self._download_worker: DownloadWorker | None = None
        self._install_worker: InstallWorker | None = None
        self._command_worker: CommandSequenceWorker | None = None
        self._update_worker: UpdateWorker | None = None
        self._asset: Asset | None = None
        self._busy = False
        self._has_checkout = False
        self._has_git = False

        self._build_ui()
        self._autodetect()
        self._refresh_installed()

    # -- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        self.root_edit = QLineEdit(self.config.runtime_root)
        self.root_edit.setToolTip("Downloads, installs, and source checkouts all live here")
        self.root_edit.editingFinished.connect(self._on_root_changed)
        root_button = QPushButton("Browse…")
        root_button.clicked.connect(self._pick_root)

        root_card = QFrame()
        root_card.setObjectName("card")
        root_row = QHBoxLayout(root_card)
        root_row.setContentsMargins(14, 10, 14, 10)
        root_row.setSpacing(8)
        root_label = QLabel("Install folder")
        root_label.setObjectName("fieldLabel")
        root_button.setObjectName("tableAction")
        root_row.addWidget(root_label)
        root_row.addWidget(self.root_edit, 1)
        root_row.addWidget(root_button)

        self.backend_combo = QComboBox()
        for value, label in BACKEND_LABELS.items():
            self.backend_combo.addItem(label, value)
        self.backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        self.detect_label = QLabel("")
        self.detect_label.setWordWrap(True)

        backend_card = QFrame()
        backend_card.setObjectName("card")
        backend_row = QHBoxLayout(backend_card)
        backend_row.setContentsMargins(14, 10, 14, 10)
        backend_row.setSpacing(8)
        backend_label = QLabel("Backend")
        backend_label.setObjectName("fieldLabel")
        self.detect_label.setObjectName("mutedLabel")
        backend_row.addWidget(backend_label)
        backend_row.addWidget(self.backend_combo)
        backend_row.addWidget(self.detect_label, 1)

        # -- installed -----------------------------------------------
        self.installed_label = QLabel("—")
        self.installed_label.setWordWrap(True)
        self.installed_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.version_label = QLabel("")
        self.version_label.setWordWrap(True)

        use_button = QPushButton("Use existing binary…")
        use_button.clicked.connect(self._pick_binary)
        forget_button = QPushButton("Forget")
        forget_button.clicked.connect(self._forget_binary)

        installed_buttons = QHBoxLayout()
        installed_buttons.addWidget(use_button)
        installed_buttons.addWidget(forget_button)
        installed_buttons.addStretch(1)

        installed_box = QGroupBox("Installed llama-server")
        installed_layout = QVBoxLayout(installed_box)
        installed_layout.addWidget(self.installed_label)
        installed_layout.addWidget(self.version_label)
        installed_layout.addLayout(installed_buttons)

        # -- precompiled ---------------------------------------------
        self.asset_label = QLabel("Check GitHub for the newest Linux build.")
        self.asset_label.setWordWrap(True)
        self.check_button = QPushButton("Check for builds")
        self.check_button.clicked.connect(self._on_check)
        self.download_button = QPushButton("Download && install")
        self.download_button.setObjectName("primaryButton")
        self.download_button.setEnabled(False)
        self.download_button.clicked.connect(self._on_download)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)

        download_buttons = QHBoxLayout()
        download_buttons.addWidget(self.check_button)
        download_buttons.addWidget(self.download_button)
        download_buttons.addStretch(1)

        precompiled_box = QGroupBox("Precompiled binary")
        precompiled_layout = QVBoxLayout(precompiled_box)
        precompiled_layout.addWidget(self.asset_label)
        precompiled_layout.addLayout(download_buttons)
        precompiled_layout.addWidget(self.progress_bar)

        # -- source build --------------------------------------------
        self.build_hint = QLabel("")
        self.build_hint.setWordWrap(True)
        self.build_button = QPushButton("Clone & build")
        self.build_button.clicked.connect(self._on_build)
        self.update_button = QPushButton("Update")
        self.update_button.setEnabled(False)
        self.update_button.clicked.connect(self._on_update)

        build_row = QHBoxLayout()
        build_row.addWidget(self.build_button)
        build_row.addWidget(self.update_button)
        build_row.addStretch(1)

        source_box = QGroupBox("Build from source")
        source_layout = QVBoxLayout(source_box)
        source_layout.addWidget(self.build_hint)
        source_layout.addLayout(build_row)

        # -- console -------------------------------------------------
        self.console = QPlainTextEdit()
        self.console.setObjectName("console")
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(5000)
        self.console.setPlaceholderText("Build and download output appears here")
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("dangerButton")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._on_cancel)

        console_title = QLabel("Console")
        console_title.setObjectName("sectionTitle")
        console_header = QHBoxLayout()
        console_header.addWidget(console_title)
        console_header.addStretch(1)
        console_header.addWidget(self.cancel_button)

        console_box = QFrame()
        console_box.setObjectName("card")
        console_layout = QVBoxLayout(console_box)
        console_layout.setContentsMargins(12, 10, 12, 12)
        console_layout.setSpacing(8)
        console_layout.addLayout(console_header)
        console_layout.addWidget(self.console, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(root_card)
        layout.addWidget(backend_card)
        layout.addWidget(installed_box)
        layout.addWidget(precompiled_box)
        layout.addWidget(source_box)
        layout.addWidget(console_box, 1)

    def _autodetect(self) -> None:
        try:
            backend, reason = detect_backend()
        except Exception as exc:  # noqa: BLE001 - detection is best effort
            log.info("backend detection failed: %s", exc)
            backend, reason = "cpu", "Could not detect a GPU backend — selected CPU"
        index = self.backend_combo.findData(backend)
        if index >= 0:
            self.backend_combo.setCurrentIndex(index)
        self.detect_label.setText(reason)
        self._update_build_hint()

    # -- paths -----------------------------------------------------------

    def _root_path(self) -> Path | None:
        text = self.root_edit.text().strip()
        return Path(text).expanduser() if text else None

    def _root(self) -> Path | None:
        root = self._root_path()
        if root is None:
            QMessageBox.warning(self, "No install folder", "Choose an install folder first.")
        return root

    def _on_root_changed(self) -> None:
        self.config.runtime_root = self.root_edit.text()
        self._update_build_hint()

    def _pick_root(self) -> None:
        start = self.root_edit.text().strip() or str(Path.home())
        path = QFileDialog.getExistingDirectory(self, "Select install folder", start)
        if path:
            self.root_edit.setText(path)
            self._on_root_changed()

    def _update_build_hint(self) -> None:
        root = self.root_edit.text().strip()
        if not root:
            self.build_hint.setText("Choose an install folder to see the source location.")
            self.build_button.setText("Clone & build")
            self._has_checkout = False
            self._has_git = False
            self.update_button.setEnabled(False)
            return
        source = source_dir(Path(root).expanduser())
        self._has_checkout = (source / "CMakeLists.txt").is_file()
        self._has_git = (source / ".git").exists()
        if self._has_checkout:
            self.build_button.setText("Rebuild")
            if self._has_git:
                self.build_hint.setText(
                    f"Checkout: {source}\n"
                    "Git repo detected — Update pulls origin/master and rebuilds "
                    "only when there are new commits."
                )
            else:
                self.build_hint.setText(
                    f"Checkout: {source}\n"
                    "Already built here, but not a git repo — Rebuild only."
                )
        else:
            self.build_button.setText("Clone & build")
            self.build_hint.setText(
                f"Checkout: {source}\n"
                "Cloned from ggml-org/llama.cpp (master), then built with CMake."
            )
        self.update_button.setEnabled(self._has_checkout and self._has_git)

    # -- installed binary ------------------------------------------------

    def _refresh_installed(self) -> None:
        path = self.config.llama_server_path
        if not path:
            self.installed_label.setText("Not set — pick a binary or install one below.")
            self.version_label.setText("")
            return
        exists = Path(path).is_file()
        self.installed_label.setText(path if exists else f"{path}  (missing)")
        self.version_label.setText("Checking version…" if exists else "")
        if not exists:
            return

        worker = VersionWorker(path, self)
        worker.probed.connect(self._on_version_probed)
        worker.finished.connect(lambda: self._finish(worker))
        self._track(worker)
        worker.start()

    def _on_version_probed(self, binary: str, line: str) -> None:
        if binary != self.config.llama_server_path:
            return  # the user picked something else while we were probing
        self.version_label.setText(line)

    def _pick_binary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select llama-server binary")
        if not path:
            return
        if not Path(path).is_file():
            QMessageBox.warning(self, "Not a file", f"{path} does not exist.")
            return
        self._use_binary(path)

    def _use_binary(self, path: str) -> None:
        self.config.llama_server_path = path
        self.server_path_changed.emit(path)
        self._refresh_installed()

    def _forget_binary(self) -> None:
        if not self.config.llama_server_path:
            return
        self.config.llama_server_path = ""
        self.server_path_changed.emit("")
        self._refresh_installed()

    # -- precompiled download --------------------------------------------

    def _on_backend_changed(self) -> None:
        self._asset = None
        self.download_button.setEnabled(False)
        self.asset_label.setText("Check GitHub for the newest Linux build.")
        self._update_build_hint()

    def _on_check(self) -> None:
        backend = self.backend_combo.currentData()
        self._set_busy(True)
        self.asset_label.setText(f"Looking for {BACKEND_LABELS[backend]} builds…")

        worker = ReleaseLookupWorker(backend, self)
        worker.found.connect(self._on_asset_found)
        worker.failed.connect(self._on_lookup_failed)
        worker.finished.connect(lambda: self._finish_lookup(worker))
        self._lookup_worker = worker
        self._track(worker)
        worker.start()

    def _finish_lookup(self, worker: ReleaseLookupWorker) -> None:
        if self._lookup_worker is worker:
            self._lookup_worker = None
        self._finish(worker)
        self._set_busy(False)

    def _on_lookup_failed(self, message: str) -> None:
        self.asset_label.setText(message)
        self.download_button.setEnabled(False)

    def _on_asset_found(self, asset: Asset) -> None:
        self._asset = asset
        self.asset_label.setText(
            f"{asset.tag} · {BACKEND_LABELS[asset.backend]} · {human_mb(asset.size)} · {asset.name}"
        )
        self.download_button.setEnabled(not self._busy)

    def _on_download(self) -> None:
        if self._asset is None:
            self._on_check()
            return
        root = self._root()
        if root is None:
            return

        asset = self._asset
        destination = root / "downloads" / asset.name
        target = release_install_dir(root, asset)
        answer = QMessageBox.question(
            self,
            "Download llama.cpp",
            f"Download {asset.tag} ({BACKEND_LABELS[asset.backend]}, {human_mb(asset.size)})\n\n"
            f"Archive: {destination}\nInstall to: {target}",
        )
        if answer != QMessageBox.Yes:
            return

        self._set_busy(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._log(f"Downloading {asset.name}")

        worker = DownloadWorker(asset, destination, self)
        worker.progress.connect(self._on_download_progress)
        worker.downloaded.connect(self._on_downloaded)
        worker.cancelled.connect(self._on_download_cancelled)
        worker.failed.connect(self._on_download_failed)
        worker.finished.connect(lambda: self._finish_download(worker))
        self._download_worker = worker
        self._track(worker)
        worker.start()

    def _on_download_progress(self, done: int, total: int) -> None:
        if total > 0:
            self.progress_bar.setValue(int(done * 100 / total))
            self.asset_label.setText(f"Downloading {human_mb(done)} / {human_mb(total)}")
        else:
            self.progress_bar.setRange(0, 0)
            self.asset_label.setText(f"Downloading {human_mb(done)}")

    def _finish_download(self, worker: DownloadWorker) -> None:
        if self._download_worker is worker:
            self._download_worker = None
        self._finish(worker)

    def _on_download_cancelled(self) -> None:
        self.progress_bar.setVisible(False)
        self.asset_label.setText("Download cancelled — no partial file left behind.")
        self._log("Download cancelled.")
        self._set_busy(False)

    def _on_download_failed(self, message: str) -> None:
        self.progress_bar.setVisible(False)
        self.asset_label.setText(message)
        self._log(message)
        self._set_busy(False)
        QMessageBox.warning(self, "Download failed", message)

    def _on_downloaded(self, path: str) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._log(f"Saved {path}")

        root = self._root()
        if root is None or self._asset is None:
            self._set_busy(False)
            return
        target = release_install_dir(root, self._asset)
        self.asset_label.setText(f"Extracting into {target}…")

        worker = InstallWorker(Path(path), target, self)
        worker.installed.connect(self._on_installed)
        worker.failed.connect(self._on_install_failed)
        worker.finished.connect(lambda: self._finish_install(worker))
        self._install_worker = worker
        self._track(worker)
        worker.start()

    def _finish_install(self, worker: InstallWorker) -> None:
        if self._install_worker is worker:
            self._install_worker = None
        self._finish(worker)

    def _on_install_failed(self, message: str) -> None:
        self.progress_bar.setVisible(False)
        self.asset_label.setText(message)
        self._log(message)
        self._set_busy(False)
        QMessageBox.warning(self, "Install failed", message)

    def _on_installed(self, binary: str) -> None:
        self.progress_bar.setVisible(False)
        self._set_busy(False)
        self._log(f"Installed {binary}")
        root = self._root_path()
        if self._asset is not None and root is not None:
            archive = root / "downloads" / self._asset.name
            try:
                archive.unlink(missing_ok=True)
                self._log(f"Removed the downloaded archive {archive.name}")
            except OSError as exc:
                self._log(f"Could not remove {archive.name}: {exc}")
        self.asset_label.setText(f"Installed to {binary}")

        answer = QMessageBox.question(
            self,
            "Use this llama-server?",
            f"llama-server is installed at:\n{binary}\n\nUse it for this app?",
        )
        if answer == QMessageBox.Yes:
            self._use_binary(binary)

    # -- source build ----------------------------------------------------

    def _on_build(self) -> None:
        root = self._root()
        if root is None:
            return
        backend = self.backend_combo.currentData()
        source = source_dir(root)

        tools = check_tools(backend)
        missing = [tool for tool in tools if not tool.path]
        if missing:
            lines = "\n".join(f"• {tool.name} — {tool.hint}" for tool in missing)
            QMessageBox.warning(
                self,
                "Missing build tools",
                f"Install these first (this app never runs sudo):\n\n{lines}",
            )
            self._log("Missing build tools: " + ", ".join(tool.name for tool in missing))
            return

        free = free_space_gib(root)
        if free < BUILD_DISK_GIB:
            answer = QMessageBox.question(
                self,
                "Low disk space",
                f"Only {free:.1f} GiB free at {root}.\nA source build needs about "
                f"{BUILD_DISK_GIB:.0f} GiB. Continue anyway?",
            )
            if answer != QMessageBox.Yes:
                return

        rebuilding = (source / "CMakeLists.txt").is_file()
        steps = build_plan(source, backend) if rebuilding else [clone_step(source)] + build_plan(source, backend)

        answer = QMessageBox.question(
            self,
            "Rebuild" if rebuilding else "Clone and build",
            f"{'Rebuild' if rebuilding else 'Clone'} llama.cpp into:\n{source}\n\n"
            f"Backend: {BACKEND_LABELS[backend]}\n"
            f"{len(steps)} commands run below. This can take several minutes.",
        )
        if answer != QMessageBox.Yes:
            return

        self._set_busy(True)
        self.console.clear()
        self._log(f"Build plan for {BACKEND_LABELS[backend]} in {source}")
        self._start_build(steps)

    def _start_build(self, steps: list) -> None:
        worker = CommandSequenceWorker(steps, self)
        worker.log_line.connect(self._log)
        worker.step_started.connect(lambda label: self._log(f"── {label}"))
        worker.completed.connect(self._on_build_finished)
        worker.cancelled.connect(self._on_build_cancelled)
        worker.finished.connect(lambda: self._finish_build(worker))
        self._command_worker = worker
        self._track(worker)
        worker.start()

    def _on_update(self) -> None:
        root = self._root()
        if root is None:
            return
        source = source_dir(root)
        if not (source / "CMakeLists.txt").is_file():
            QMessageBox.warning(self, "Nothing to update", "Clone llama.cpp first.")
            return
        if not (source / ".git").is_dir():
            QMessageBox.warning(
                self, "Not a git checkout",
                f"{source} is not a git repository, so there is nothing to pull.",
            )
            return

        answer = QMessageBox.question(
            self, "Update llama.cpp",
            f"Pull origin/master into:\n{source}\n\n"
            "Rebuild only if there are new commits.\n"
            "Any local changes in this checkout will be discarded.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        )
        if answer != QMessageBox.Yes:
            return

        self._set_busy(True)
        self.console.clear()
        self._log(f"Checking for updates in {source}")

        worker = UpdateWorker(source, self)
        worker.log_line.connect(self._log)
        worker.updated.connect(self._on_update_available)
        worker.up_to_date.connect(self._on_up_to_date)
        worker.failed.connect(self._on_update_failed)
        worker.finished.connect(lambda: self._finish_update(worker))
        self._update_worker = worker
        self._track(worker)
        worker.start()

    def _finish_update(self, worker: UpdateWorker) -> None:
        if self._update_worker is worker:
            self._update_worker = None
        self._finish(worker)

    def _on_up_to_date(self) -> None:
        self._log("Already up to date — nothing to build.")
        self._set_busy(False)

    def _on_update_available(self, count: int) -> None:
        self._log(f"Pulled {count} new commit(s); rebuilding.")
        root = self._root()
        if root is None:
            self._set_busy(False)
            return
        backend = self.backend_combo.currentData()
        self._start_build(build_plan(source_dir(root), backend))

    def _on_update_failed(self, message: str) -> None:
        self._log(message)
        self._set_busy(False)
        QMessageBox.warning(self, "Update failed", message)

    def _finish_build(self, worker: CommandSequenceWorker) -> None:
        if self._command_worker is worker:
            self._command_worker = None
        self._finish(worker)
        self._set_busy(False)

    def _on_build_cancelled(self) -> None:
        self._log("Build cancelled.")
        self._set_busy(False)

    def _on_build_finished(self, code: int) -> None:
        if code != 0:
            self._log(f"Build failed with exit code {code}. See the output above.")
            QMessageBox.warning(self, "Build failed", f"cmake exited with code {code}. See the console.")
            return

        root = self._root()
        if root is None:
            return
        source = source_dir(root)
        binary = find_server_binary(source / "build" / "bin") or find_server_binary(source)
        if binary is None:
            self._log("Build finished but no llama-server binary was found.")
            QMessageBox.warning(
                self, "Binary not found", f"Build succeeded, but no llama-server was found under {source}."
            )
            return

        self._log(f"Built {binary}")
        answer = QMessageBox.question(
            self,
            "Use this llama-server?",
            f"Build finished:\n{binary}\n\nUse it for this app?",
        )
        if answer == QMessageBox.Yes:
            self._use_binary(str(binary))

    # -- console and busy state ------------------------------------------

    def _log(self, line: str) -> None:
        self.console.appendPlainText(line)

    def _on_cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        if self._download_worker is not None:
            self._download_worker.cancel()
            self._log("Cancelling download…")
        if self._command_worker is not None:
            self._command_worker.cancel()
            self._log("Cancelling build…")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.check_button.setEnabled(not busy)
        self.download_button.setEnabled(not busy and self._asset is not None)
        self.build_button.setEnabled(not busy)
        self.update_button.setEnabled(not busy and self._has_checkout and self._has_git)
        self.cancel_button.setEnabled(busy)

    # -- shared ----------------------------------------------------------

    def _track(self, worker) -> None:
        self._workers.add(worker)

    def _finish(self, worker) -> None:
        self._workers.discard(worker)
        worker.deleteLater()

    def cancel_all(self) -> None:
        """Cancel in-flight work and wait briefly, for application shutdown."""
        workers = list(self._workers)
        for worker in workers:
            cancel = getattr(worker, "cancel", None)
            if callable(cancel):
                cancel()
        for worker in workers:
            if worker.wait(5000):
                continue
            log.warning("Worker %s did not stop in 5 s; terminating", type(worker).__name__)
            worker.terminate()
            worker.wait(1000)
