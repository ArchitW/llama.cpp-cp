"""Live memory estimate panel shown next to the launch parameters."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QGridLayout, QGroupBox, QLabel, QWidget

from llama_cp.memory_estimator import MemoryEstimate

KV_CHOICES = (
    ("f16 (default)", "f16"),
    ("q8_0 (half)", "q8_0"),
    ("q4_0 (quarter)", "q4_0"),
)

VERDICT_TEXT = {
    "fits": "Fits in VRAM",
    "tight": "Tight — little headroom",
    "partial": "Partial — offload layers to RAM",
    "oom": "OOM — exceeds VRAM + RAM",
    "cpu": "CPU only — all layers in RAM",
}

VERDICT_STYLE = {
    "fits": "color: #34a853; font-weight: 600;",
    "tight": "color: #f0b429; font-weight: 600;",
    "partial": "color: #e8710a; font-weight: 600;",
    "oom": "color: #ea4335; font-weight: 600;",
    "cpu": "color: #9aa0a6;",
}


def _gib(value: float) -> str:
    return f"{value:.1f} GiB"


class MemoryPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Memory estimate", parent)

        self.kv_combo = QComboBox()
        for label, value in KV_CHOICES:
            self.kv_combo.addItem(label, value)
        self.kv_combo.setToolTip(
            "Assumed KV cache precision. Match it in Extra flags:\n"
            "--cache-type-k q8_0 --cache-type-v q8_0"
        )

        self.weights_value = QLabel("—")
        self.kv_value = QLabel("—")
        self.overhead_value = QLabel("—")
        self.total_value = QLabel("—")
        self.total_value.setStyleSheet("font-weight: 600;")
        self.budget_label = QLabel("—")
        self.budget_label.setWordWrap(True)
        self.verdict_label = QLabel("")
        self.note_label = QLabel("")
        self.note_label.setWordWrap(True)

        grid = QGridLayout(self)
        grid.setColumnStretch(1, 1)
        grid.addWidget(QLabel("KV cache type"), 0, 0)
        grid.addWidget(self.kv_combo, 0, 1)
        grid.addWidget(QLabel("Weights (file size)"), 1, 0)
        grid.addWidget(self.weights_value, 1, 1)
        grid.addWidget(QLabel("KV cache"), 2, 0)
        grid.addWidget(self.kv_value, 2, 1)
        grid.addWidget(QLabel("Runtime overhead"), 3, 0)
        grid.addWidget(self.overhead_value, 3, 1)
        grid.addWidget(QLabel("Total on GPU"), 4, 0)
        grid.addWidget(self.total_value, 4, 1)
        grid.addWidget(self.budget_label, 5, 0, 1, 2)
        grid.addWidget(self.verdict_label, 6, 0, 1, 2)
        grid.addWidget(self.note_label, 7, 0, 1, 2)

    @property
    def kv_type(self) -> str:
        return self.kv_combo.currentData()

    def clear(self) -> None:
        for label in (self.weights_value, self.kv_value, self.overhead_value, self.total_value):
            label.setText("—")
        self.budget_label.setText("—")
        self.verdict_label.setText("")
        self.note_label.setText("")

    def show_error(self, message: str) -> None:
        self.clear()
        self.verdict_label.setText("Cannot estimate")
        self.verdict_label.setStyleSheet(VERDICT_STYLE["oom"])
        self.note_label.setText(message)

    def update_estimate(
        self,
        estimate: MemoryEstimate,
        verdict: str,
        vram_gib: float,
        ram_available_gib: float,
    ) -> None:
        self.weights_value.setText(_gib(estimate.weights_gib))
        self.kv_value.setText(
            f"{_gib(estimate.kv_gib)}  ({estimate.context_len:,} ctx, {estimate.kv_type})"
        )
        self.overhead_value.setText(_gib(estimate.overhead_gib))
        self.total_value.setText(_gib(estimate.total_gib))

        if vram_gib > 0:
            self.budget_label.setText(
                f"Budget: VRAM {vram_gib:.1f} GiB + RAM available {ram_available_gib:.1f} GiB"
            )
        else:
            self.budget_label.setText(f"RAM available {ram_available_gib:.1f} GiB")

        self.verdict_label.setText(VERDICT_TEXT[verdict])
        self.verdict_label.setStyleSheet(VERDICT_STYLE[verdict])

        if estimate.gpu_fraction < 1.0:
            self.note_label.setText(
                f"≈{estimate.gpu_fraction * 100:.0f}% of layers on GPU; "
                f"CPU holds {_gib(estimate.cpu_gib)}."
            )
        else:
            self.note_label.setText("Assumes all layers on GPU.")
