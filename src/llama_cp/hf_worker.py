"""Background QThread workers for Hugging Face search, listing, and downloads.

Nothing here touches widgets. Each worker reports through signals and can be
cancelled; cancellation of a download aborts the transfer but leaves the
partial file in place so the next attempt resumes.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from tqdm.std import tqdm as base_tqdm

log = logging.getLogger(__name__)

GGUF_SUFFIX = ".gguf"
PROGRESS_INTERVAL_S = 0.1


class DownloadCancelled(Exception):
    """Raised inside the tqdm hook to abort a transfer cleanly."""


def friendly_error(exc: Exception) -> str:
    """Turn library exceptions into something a user can act on."""
    if isinstance(exc, HfHubHTTPError):
        status = getattr(exc.response, "status_code", None)
        if status in (401, 403):
            return "Hugging Face refused access (401/403). Check your HF token, or the repo may be gated."
        if status == 429:
            return "Hugging Face rate limit reached (429). Wait a few minutes, or add an HF token."
        if status == 404:
            return "Not found on Hugging Face (404). The repo or file may have been removed or renamed."
        return f"Hugging Face request failed (HTTP {status})."
    if isinstance(exc, LocalEntryNotFoundError):
        return "No network connection and the file is not cached locally."
    return f"{type(exc).__name__}: {exc}"


def _progress_bar_class(cancel_event: threading.Event, on_update) -> type[base_tqdm]:
    """tqdm subclass that reports progress and aborts when cancel is requested.

    huggingface_hub may create several progress bars for one download (Xet uses
    one for network transfer and one for disk reconstruction). Reporting each
    bar's counter independently makes the UI jump backwards when the lagging bar
    updates. Aggregate all live bars into one monotonic byte counter instead.
    """

    lock = threading.Lock()
    live: dict[int, base_tqdm] = {}
    known_total = 0
    last = (-1, -1)

    class _ProgressBar(base_tqdm):
        def __init__(self, *args, **kwargs) -> None:
            kwargs.setdefault("file", io.StringIO())  # never write to the real terminal
            kwargs.setdefault("leave", False)
            kwargs.setdefault("mininterval", PROGRESS_INTERVAL_S)
            super().__init__(*args, **kwargs)
            nonlocal known_total
            with lock:
                live[id(self)] = self
                if int(self.total or 0) > known_total:
                    known_total = int(self.total or 0)

        def update(self, n=1):  # type: ignore[override]
            if cancel_event.is_set():
                raise DownloadCancelled()
            super().update(n)
            nonlocal last
            with lock:
                done = max((max(0, int(bar.n or 0)) for bar in live.values()), default=0)
                total = known_total or max((int(bar.total or 0) for bar in live.values()), default=0)
                if total > 0:
                    done = min(done, total)
                current = (done, total)
                if current == last:
                    return True
                last = current
                on_update(done, total)
            return True

    return _ProgressBar


class _Worker(QThread):
    failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def was_cancelled(self) -> bool:
        return self._cancel.is_set()


class SearchWorker(_Worker):
    """Search GGUF repos, most downloaded first."""

    results = Signal(list)  # list[dict] with repo_id/downloads/likes/last_modified

    def __init__(self, query: str, token: str = "", parent=None) -> None:
        super().__init__(parent)
        self._query = query.strip()
        self._token = token.strip()

    def run(self) -> None:
        try:
            api = HfApi(token=self._token or None)
            # huggingface_hub 2.x dropped the `direction` kwarg; sort is already descending.
            models = api.list_models(
                search=self._query or None,
                filter="gguf",
                sort="downloads",
                limit=30,
            )
            rows = [
                {
                    "repo_id": model.id,
                    "downloads": model.downloads or 0,
                    "likes": model.likes or 0,
                    "last_modified": model.lastModified,
                }
                for model in models
            ]
        except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
            if not self.was_cancelled:
                log.warning("HF search failed: %s", exc)
                self.failed.emit(friendly_error(exc))
            return
        if not self.was_cancelled:
            self.results.emit(rows)


class FilesWorker(_Worker):
    """List the .gguf files inside one repo."""

    results = Signal(list)  # list[dict] with filename/size

    def __init__(self, repo_id: str, token: str = "", parent=None) -> None:
        super().__init__(parent)
        self._repo_id = repo_id
        self._token = token.strip()

    def run(self) -> None:
        try:
            api = HfApi(token=self._token or None)
            info = api.model_info(self._repo_id, files_metadata=True)
            rows = [
                {"filename": sibling.rfilename, "size": sibling.size or 0}
                for sibling in info.siblings or []
                if sibling.rfilename.lower().endswith(GGUF_SUFFIX)
            ]
        except Exception as exc:  # noqa: BLE001
            if not self.was_cancelled:
                log.warning("HF file listing failed for %s: %s", self._repo_id, exc)
                self.failed.emit(friendly_error(exc))
            return
        if not self.was_cancelled:
            self.results.emit(sorted(rows, key=lambda row: row["filename"]))


class DownloadWorker(_Worker):
    """Download one .gguf file into models_dir, with progress and cancellation."""

    progress = Signal(int, int)  # bytes done, bytes total (0 when unknown)
    downloaded = Signal(str)  # final path on disk
    cancelled = Signal()

    def __init__(self, repo_id: str, filename: str, models_dir: str, token: str = "", parent=None) -> None:
        super().__init__(parent)
        self._repo_id = repo_id
        self._filename = filename
        self._models_dir = models_dir
        self._token = token.strip()
        self._last_emit = 0.0

    def _emit_progress(self, done: int, total: int) -> None:
        now = time.monotonic()
        if now - self._last_emit < PROGRESS_INTERVAL_S and done != total:
            return
        self._last_emit = now
        self.progress.emit(done, total)

    def run(self) -> None:
        if not self._models_dir:
            self.failed.emit("No models directory configured. Pick one in the Local Models tab.")
            return
        try:
            Path(self._models_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.failed.emit(f"Cannot create models directory: {exc}")
            return

        bar_class = _progress_bar_class(self._cancel, self._emit_progress)
        try:
            path = hf_hub_download(
                repo_id=self._repo_id,
                filename=self._filename,
                local_dir=self._models_dir,
                token=self._token or None,
                tqdm_class=bar_class,
            )
        except DownloadCancelled:
            log.info("Download cancelled: %s/%s", self._repo_id, self._filename)
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            if self.was_cancelled:
                self.cancelled.emit()
            else:
                log.warning("Download failed for %s/%s: %s", self._repo_id, self._filename, exc)
                self.failed.emit(friendly_error(exc))
            return
        self.downloaded.emit(str(path))
