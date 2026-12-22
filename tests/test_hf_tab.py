"""HF tab: the 'Runs here' fit column (file size x 1.3 < total VRAM)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from PySide6.QtWidgets import QApplication  # noqa: E402

from llama_cp.config import Config  # noqa: E402
from harness import check, finish  # noqa: E402
from llama_cp.ui.hf_tab import HfTab, fits_in_vram  # noqa: E402

GIB = 1024 ** 3
app = QApplication.instance() or QApplication([])

# -- formula ------------------------------------------------------------

check("fit: 10G in 24G -> True", fits_in_vram(10 * GIB, 24.0) is True)
check("fit: 30G in 24G -> False", fits_in_vram(30 * GIB, 24.0) is False)
check("fit: unknown VRAM -> None", fits_in_vram(10 * GIB, 0.0) is None)
check("fit: 18.5G in 24G -> False (24.05 needed)", fits_in_vram(int(18.5 * GIB), 24.0) is False)

# -- column rendering ---------------------------------------------------

tab = HfTab(Config(Path(tempfile.mkdtemp(prefix="hf-")) / "config.json"))
check("col: four columns", tab.files_table.columnCount() == 4)
check("col: header", tab.files_table.horizontalHeaderItem(2).text() == "Runs here")
check(
    "col: header tooltip explains formula",
    "file size × 1.3 < total VRAM" in tab.files_table.horizontalHeaderItem(2).toolTip(),
)

tab.set_vram_total_gib(24.0)
tab._on_files_results(
    [
        {"filename": "small.gguf", "size": int(10 * GIB)},
        {"filename": "big.gguf", "size": int(30 * GIB)},
    ]
)
check("col: small shows Yes", tab.files_table.item(0, 2).text() == "Yes")
check("col: big shows No", tab.files_table.item(1, 2).text() == "No")
check("col: tooltip has requirement", "VRAM" in tab.files_table.item(0, 2).toolTip())
check("col: tooltip states formula", "file size × 1.3 < total VRAM" in tab.files_table.item(0, 2).toolTip())

# Unknown VRAM renders the neutral marker, not a false "No".
tab.set_vram_total_gib(0.0)
check("col: unknown VRAM -> dash", tab.files_table.item(0, 2).text() == "—")

# -- download progress aggregation (Xet creates two bars) ---------------

import threading  # noqa: E402

from llama_cp.hf_worker import DownloadCancelled, _progress_bar_class  # noqa: E402

progress_events: list[tuple[int, int]] = []
cancel_event = threading.Event()
Bar = _progress_bar_class(cancel_event, lambda done, total: progress_events.append((done, total)))

# Xet order: reconstruction bar first, transfer bar second.
recon = Bar(total=1000, desc="model.gguf: reconstructing file")
transfer = Bar(total=1000, desc="model.gguf: downloading bytes")
transfer.update(600)      # network ahead
recon.update(200)         # disk write lags -> must not drag progress back
transfer.update(100)
recon.update(450)         # still behind
recon.update(350)         # reaches total
transfer.update(300)      # over-count must be clamped

check("progress: reports bytes", len(progress_events) > 0)
check(
    "progress: monotonic across both bars",
    all(b[0] >= a[0] for a, b in zip(progress_events, progress_events[1:])),
    progress_events,
)
check("progress: total stays fixed", all(total == 1000 for _, total in progress_events), progress_events)
check("progress: final reaches 100%", progress_events[-1] == (1000, 1000), progress_events)

# cancellation aborts from inside the bar hook
cancel_event.set()
cancelled = False
try:
    transfer.update(1)
except DownloadCancelled:
    cancelled = True
check("progress: cancel raises DownloadCancelled", cancelled)

finish()
