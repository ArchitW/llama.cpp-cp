"""Memory panel wiring inside the Local Models tab (offscreen Qt)."""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication  # noqa: E402

from llama_cp.config import Config  # noqa: E402
from gguf_fixture import write_gguf  # noqa: E402
from harness import check, finish  # noqa: E402
from llama_cp.ui.main_window import MainWindow  # noqa: E402

app = QApplication([])

tmp = Path(tempfile.mkdtemp(prefix="memp-"))
models = tmp / "models"
models.mkdir()

model_path = write_gguf(
    models / "Synthetic-48L-Q4_K_M.gguf",
    block_count=48,
    kv_heads=8,
    key_length=128,
)
with model_path.open("r+b") as handle:  # sparse pad to 1.5 GiB so the weights line is readable
    handle.truncate(1536 * 1024 * 1024)

bad_path = models / "broken-Q8_0.gguf"
bad_path.write_bytes(b"NOPE" + b"\0" * 64)

config = Config(tmp / "config.json")
config.models_dir = str(models)

window = MainWindow(config)
local = window.local_tab
panel = local.memory_panel


def number(text: str) -> float:
    match = re.search(r"-?\d+\.\d+", text)
    return float(match.group(0)) if match else -1.0


check("panel: empty before selection", panel.weights_value.text() == "—", panel.weights_value.text())

# ---------- select a valid model ----------
rows = {local.table.item(r, 0).text(): r for r in range(local.table.rowCount())}
local.table.selectRow(rows["Synthetic-48L-Q4_K_M.gguf"])
check("panel: weights from file size", abs(number(panel.weights_value.text()) - 1.5) < 0.01,
      panel.weights_value.text())
check("panel: kv shows context and type", "4,096" in panel.kv_value.text() and "f16" in panel.kv_value.text(),
      panel.kv_value.text())
check("panel: overhead shown", number(panel.overhead_value.text()) == 1.8, panel.overhead_value.text())
check("panel: total shown", number(panel.total_value.text()) > 0, panel.total_value.text())
check("panel: verdict present", bool(panel.verdict_label.text()), panel.verdict_label.text())

# ---------- context length drives KV ----------
local.ctx_combo.setCurrentText("32768")
bigger = number(panel.kv_value.text())
local.ctx_combo.setCurrentText("8192")
smaller = number(panel.kv_value.text())
check("panel: kv grows with context", bigger > smaller * 3.9, (bigger, smaller))

# ---------- KV type halves the cache ----------
f16_kv = number(panel.kv_value.text())
panel.kv_combo.setCurrentIndex(1)  # q8_0
q8_kv = number(panel.kv_value.text())
check("panel: q8_0 roughly halves kv", abs(q8_kv / f16_kv - 34 / 64) < 0.02, (q8_kv, f16_kv))
panel.kv_combo.setCurrentIndex(0)

# ---------- verdicts follow the budget ----------
local.set_budget(1000.0, 1000.0)
check("panel: fits with a huge budget", panel.verdict_label.text() == "Fits in VRAM",
      panel.verdict_label.text())
local.set_budget(0.01, 0.01)
check("panel: oom with a tiny budget", "OOM" in panel.verdict_label.text(),
      panel.verdict_label.text())

# ---------- layer offload ----------
local.set_budget(1000.0, 1000.0)
local.ngl_spin.setValue(12)
check("panel: offload note", "25% of layers" in panel.note_label.text(), panel.note_label.text())
local.ngl_spin.setValue(0)
check("panel: zero layers is cpu-only", panel.verdict_label.text() == "CPU only — all layers in RAM",
      panel.verdict_label.text())
local.ngl_spin.setValue(99)
check("panel: full offload note", panel.note_label.text() == "Assumes all layers on GPU.",
      panel.note_label.text())

# ---------- invalid context ----------
local.ctx_combo.setCurrentText("not-a-number")
check("panel: invalid context explained", "Cannot estimate" in panel.verdict_label.text()
      and "whole number" in panel.note_label.text(), panel.note_label.text())
local.ctx_combo.setCurrentText("8192")

# ---------- corrupt GGUF ----------
local.table.selectRow(rows["broken-Q8_0.gguf"])
check("panel: corrupt file reported", "Cannot estimate" in panel.verdict_label.text(),
      panel.verdict_label.text())
check("panel: corrupt file message", "GGUF" in panel.note_label.text(), panel.note_label.text())

# ---------- deselect clears ----------
local.table.clearSelection()
check("panel: cleared without selection", panel.total_value.text() == "—", panel.total_value.text())

window.close()
finish()
