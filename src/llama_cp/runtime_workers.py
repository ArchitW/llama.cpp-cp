"""Background workers for installing or building llama.cpp.

`CommandSequenceWorker` runs argv steps sequentially (git, cmake) and kills the
whole process group on cancel, because cmake spawns compilers as children.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from llama_cp.runtime_manager import (
    Asset,
    DownloadCancelled,
    Step,
    download,
    fetch_releases,
    pick_release,
)


class ReleaseLookupWorker(QThread):
    found = Signal(object)  # Asset
    failed = Signal(str)

    def __init__(self, backend: str, parent=None) -> None:
        super().__init__(parent)
        self._backend = backend

    def run(self) -> None:
        try:
            asset = pick_release(fetch_releases(), self._backend)
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            self.failed.emit(str(exc))
            return
        if asset is None:
            self.failed.emit(f"No Linux build published for {self._backend} yet.")
            return
        self.found.emit(asset)


class DownloadWorker(QThread):
    progress = Signal(int, int)
    downloaded = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, asset: Asset, destination: Path, parent=None) -> None:
        super().__init__(parent)
        self._asset = asset
        self._destination = Path(destination)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            download(
                self._asset.url,
                self._destination,
                progress=lambda done, total: self.progress.emit(done, total),
                cancelled=self._cancel.is_set,
            )
        except DownloadCancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"Download failed: {exc}")
            return
        self.downloaded.emit(str(self._destination))


class CommandSequenceWorker(QThread):
    log_line = Signal(str)
    step_started = Signal(str)
    completed = Signal(int)  # exit code of the first failing step, 0 when all passed
    cancelled = Signal()

    def __init__(self, steps: list[Step], parent=None) -> None:
        super().__init__(parent)
        self._steps = list(steps)
        self._cancel = threading.Event()
        self._process: subprocess.Popen | None = None

    def cancel(self) -> None:
        self._cancel.set()
        process = self._process
        if process is not None and process.poll() is None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except OSError:
                pass

    def run(self) -> None:
        for step in self._steps:
            if self._cancel.is_set():
                self.cancelled.emit()
                return
            self.step_started.emit(step.label)
            self.log_line.emit(f"$ {' '.join(step.argv)}")
            try:
                process = subprocess.Popen(
                    list(step.argv),
                    cwd=str(step.cwd) if step.cwd else None,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as exc:
                self.log_line.emit(f"cannot start {step.argv[0]}: {exc}")
                self.completed.emit(127)
                return

            self._process = process
            if process.stdout is not None:
                for line in process.stdout:
                    self.log_line.emit(line.rstrip())
            code = self._wait(process)
            self._process = None

            if self._cancel.is_set():
                self.cancelled.emit()
                return
            if code != 0:
                self.log_line.emit(f"{step.label} failed with exit code {code}.")
                self.completed.emit(code)
                return
        self.completed.emit(0)

    def _wait(self, process: subprocess.Popen) -> int:
        """Wait for the step, escalating to SIGKILL if it ignores SIGTERM."""
        try:
            return process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except OSError:
            process.kill()
        return process.wait()


class UpdateWorker(QThread):
    """Fetch origin/master and reset only when the checkout is behind.

    Emits `updated(count)` when new commits were pulled, `up_to_date` when there
    was nothing to pull, and `failed(message)` on a git error.
    """

    log_line = Signal(str)
    updated = Signal(int)
    up_to_date = Signal()
    failed = Signal(str)

    def __init__(self, source_dir, parent=None) -> None:
        super().__init__(parent)
        self._source = Path(source_dir)

    def run(self) -> None:
        from llama_cp.runtime_manager import commits_behind

        src = str(self._source)
        code = self._stream(["git", "-C", src, "fetch", "origin", "master"])
        if code != 0:
            self.failed.emit(f"git fetch failed with exit code {code}.")
            return
        try:
            behind = commits_behind(self._source)
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            self.failed.emit(str(exc))
            return
        if behind <= 0:
            self.up_to_date.emit()
            return
        self.log_line.emit(f"{behind} new commit(s) on origin/master; updating…")
        code = self._stream(["git", "-C", src, "reset", "--hard", "origin/master"])
        if code != 0:
            self.failed.emit(f"git reset failed with exit code {code}.")
            return
        self.updated.emit(behind)

    def _stream(self, argv: list[str]) -> int:
        self.log_line.emit(f"$ {' '.join(argv)}")
        try:
            process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            self.log_line.emit(f"cannot start {argv[0]}: {exc}")
            return 127
        if process.stdout is not None:
            for line in process.stdout:
                self.log_line.emit(line.rstrip())
        return process.wait()


class VersionWorker(QThread):
    """Run `<binary> --version` without blocking the GUI thread."""

    probed = Signal(str, str)  # binary path, first meaningful line

    def __init__(self, binary: str, parent=None) -> None:
        super().__init__(parent)
        self._binary = binary

    def run(self) -> None:
        from llama_cp.runtime_manager import probe_version

        self.probed.emit(self._binary, probe_version(self._binary))


class InstallWorker(QThread):
    """Extract a downloaded archive and locate the server binary."""

    installed = Signal(str)  # absolute path to llama-server
    failed = Signal(str)

    def __init__(self, archive: Path, destination: Path, parent=None) -> None:
        super().__init__(parent)
        self._archive = Path(archive)
        self._destination = Path(destination)

    def run(self) -> None:
        from llama_cp.runtime_manager import ExtractionError, find_server_binary, safe_extract

        try:
            extracted = safe_extract(self._archive, self._destination)
            binary = find_server_binary(extracted) or find_server_binary(self._destination)
        except ExtractionError as exc:
            self.failed.emit(str(exc))
            return
        except OSError as exc:
            self.failed.emit(f"Install failed: {exc}")
            return
        if binary is None:
            self.failed.emit("Archive extracted but no llama-server binary was found.")
            return
        try:
            binary.chmod(binary.stat().st_mode | 0o111)
        except OSError as exc:
            self.failed.emit(f"Cannot make llama-server executable: {exc}")
            return
        self.installed.emit(str(binary))
