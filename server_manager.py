"""QProcess wrapper around llama-server.

Streams merged stdout/stderr as whole lines, tracks lifecycle state, and never
blocks the GUI thread. `stop()` is asynchronous; `shutdown()` is the blocking
variant used by the window close handler.
"""

from __future__ import annotations

import logging
import os
import socket

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

log = logging.getLogger(__name__)

STOPPED = "Stopped"
STARTING = "Starting"
RUNNING = "Running"
ERROR = "Error"

READY_MARKERS = ("listening on", "http server listening")
PORT_BUSY_MARKERS = ("couldn't bind", "failed to bind", "address already in use")


def port_is_free(host: str, port: int) -> bool:
    """True when a TCP listener can bind host:port right now.

    SO_REUSEADDR matches what llama-server itself sets, so a port left in
    TIME_WAIT by a previous run is not reported as busy.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


class ServerManager(QObject):
    log_line = Signal(str)
    status_changed = Signal(str)
    error = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = STOPPED
        self._pending = b""
        self._stop_requested = False
        self._kill_timer: QTimer | None = None

        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._drain_output)
        self._proc.started.connect(self._on_started)
        self._proc.finished.connect(self._on_finished)
        self._proc.errorOccurred.connect(self._on_process_error)

    # -- state -----------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_active(self) -> bool:
        return self._proc.state() != QProcess.NotRunning

    def _set_state(self, state: str) -> None:
        if state != self._state:
            self._state = state
            self.status_changed.emit(state)

    # -- lifecycle -------------------------------------------------------

    def start(self, binary: str, args: list[str], host: str, port: int) -> bool:
        """Launch llama-server. Returns False (and emits error) if it cannot start."""
        if self.is_active:
            self.error.emit("A server process is already running.")
            return False
        if not binary or not os.path.isfile(binary):
            self.error.emit(f"llama-server not found at: {binary or '(unset)'}")
            return False
        if not os.access(binary, os.X_OK):
            self.error.emit(f"llama-server is not executable: {binary}")
            return False
        if not port_is_free(host, port):
            self.error.emit(f"Port {port} on {host} is already in use.")
            return False

        self._pending = b""
        self._stop_requested = False
        self._set_state(STARTING)
        self.log_line.emit(f"$ {binary} {' '.join(args)}")
        self._proc.start(binary, args)
        return True

    def stop(self) -> None:
        """Graceful stop: terminate now, kill after 3 s. Returns immediately."""
        if not self.is_active:
            return
        self._stop_requested = True
        self._proc.terminate()
        if self._kill_timer is not None:
            self._kill_timer.stop()
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._force_kill)
        self._kill_timer.start(3000)

    def shutdown(self, wait_ms: int = 3000) -> None:
        """Blocking stop for application exit. Guarantees no orphan process."""
        if not self.is_active:
            return
        self._stop_requested = True
        self._proc.terminate()
        if not self._proc.waitForFinished(wait_ms):
            log.warning("llama-server did not exit in %d ms; killing", wait_ms)
            self._proc.kill()
            self._proc.waitForFinished(1000)

    def _force_kill(self) -> None:
        if self.is_active:
            log.warning("llama-server ignored terminate(); killing")
            self._proc.kill()

    # -- QProcess signals ------------------------------------------------

    def _on_started(self) -> None:
        self.log_line.emit("llama-server process started; waiting for listener...")

    def _on_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        if self._kill_timer is not None:
            self._kill_timer.stop()
        self._drain_output()
        if self._stop_requested:
            self.log_line.emit("llama-server stopped.")
            self._set_state(STOPPED)
        else:
            detail = "crashed" if exit_status == QProcess.CrashExit else f"exited with code {exit_code}"
            self.log_line.emit(f"llama-server {detail} unexpectedly.")
            self._set_state(ERROR)
            self.error.emit(f"llama-server {detail}. See the Logs tab for details.")
        self._stop_requested = False

    def _on_process_error(self, err: QProcess.ProcessError) -> None:
        if err == QProcess.FailedToStart:
            self._set_state(ERROR)
            self.error.emit("llama-server failed to start (check the binary path).")
        else:
            self.log_line.emit(f"llama-server process error: {err}")

    # -- output ----------------------------------------------------------

    def _drain_output(self) -> None:
        chunk = bytes(self._proc.readAllStandardOutput())
        if not chunk:
            return
        self._pending += chunk
        *lines, self._pending = self._pending.split(b"\n")
        for raw in lines:
            self._handle_line(raw.decode("utf-8", errors="replace").rstrip("\r"))

    def _handle_line(self, line: str) -> None:
        self.log_line.emit(line)
        lowered = line.lower()
        if self._state == STARTING and any(marker in lowered for marker in READY_MARKERS):
            self._set_state(RUNNING)
        elif self._state == STARTING and any(marker in lowered for marker in PORT_BUSY_MARKERS):
            self._set_state(ERROR)
            self.error.emit("llama-server could not bind its port (already in use).")
