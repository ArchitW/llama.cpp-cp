"""Advanced llama-server options (sampling, cache, reasoning, server tuning)."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class AdvancedTab(QWidget):
    """Holds the less-common launch parameters, kept out of the main panel."""

    def __init__(self, on_change=None, on_text_change=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_change = on_change
        self._on_text_change = on_text_change
        self._loading = False
        self._build_ui()

    def _build_ui(self) -> None:
        def spin(minimum, maximum, value, step=1):
            w = QSpinBox()
            w.setRange(minimum, maximum)
            w.setValue(value)
            w.setSingleStep(step)
            return w

        def dspin(decimals, minimum, maximum, value, step):
            w = QDoubleSpinBox()
            w.setDecimals(decimals)
            w.setRange(minimum, maximum)
            w.setSingleStep(step)
            w.setValue(value)
            return w

        def combo(items):
            w = QComboBox()
            w.addItems(items)
            return w

        def group(title, rows):
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setContentsMargins(6, 10, 6, 2)
            form.setHorizontalSpacing(14)
            form.setVerticalSpacing(8)
            form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
            for label, widget in rows:
                if not isinstance(widget, QCheckBox):
                    widget.setMinimumWidth(220)
                    widget.setMaximumWidth(320)
                form.addRow(label, widget)
            return box

        # -- batching / cache --
        self.ubatch_spin = spin(1, 8192, 512)
        self.ubatch_spin.setToolTip("Physical micro-batch size (must be <= batch). Lower saves VRAM.")
        self.threads_batch_spin = spin(0, max(2, (os.cpu_count() or 2) * 2), 0)
        self.threads_batch_spin.setToolTip("CPU threads for prompt processing; 0 = same as generation threads.")
        self.parallel_spin = spin(1, 64, 1)
        self.parallel_spin.setToolTip("Number of parallel request slots; each slot gets its own context.")
        self.kv_offload_check = QCheckBox("Offload KV cache to GPU (-kvo)")
        self.kv_offload_check.setToolTip("Keep the KV cache on the GPU. Uncheck to save VRAM (slower).")
        self.context_shift_check = QCheckBox("Context shift (--context-shift)")
        self.context_shift_check.setToolTip("When the context fills, drop older tokens instead of stopping (infinite text).")

        cache_types = ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]
        self.cache_k_combo = combo(cache_types)
        self.cache_k_combo.setToolTip("Data type for the K half of the KV cache. Lower precision (q4_0/q8_0) saves VRAM with slight quality loss.")
        self.cache_v_combo = combo(cache_types)
        self.cache_v_combo.setToolTip("Data type for the V half of the KV cache.")
        self.load_mode_combo = combo(["auto", "mmap", "mlock", "mmap+mlock", "dio", "none"])
        self.load_mode_combo.setToolTip("How the model is loaded: auto, mmap (memory-map), mlock (pin in RAM), mmap+mlock, dio, none.")

        # -- sampling --
        self.temp_spin = dspin(2, 0.0, 2.0, 0.80, 0.05)
        self.temp_spin.setToolTip("Randomness of generation. 0 = deterministic, higher = more creative.")
        self.top_k_spin = spin(0, 1000, 40)
        self.top_k_spin.setToolTip("Consider only the K most likely tokens each step. 0 = disabled.")
        self.top_p_spin = dspin(2, 0.0, 1.0, 0.95, 0.01)
        self.top_p_spin.setToolTip("Nucleus sampling: smallest token set whose probability sums to this. 1.0 = disabled.")
        self.min_p_spin = dspin(2, 0.0, 1.0, 0.05, 0.01)
        self.min_p_spin.setToolTip("Drop tokens below this fraction of the top token's probability. 0 = disabled.")
        self.repeat_penalty_spin = dspin(2, 0.0, 4.0, 1.00, 0.05)
        self.repeat_penalty_spin.setToolTip("Penalize repeated tokens. >1 discourages repetition; 1.0 = disabled.")
        self.repeat_last_n_spin = spin(0, 100000, 64)
        self.repeat_last_n_spin.setToolTip("How many recent tokens the repeat penalty considers. 0 = disabled.")
        self.presence_penalty_spin = dspin(2, -2.0, 2.0, 0.00, 0.05)
        self.presence_penalty_spin.setToolTip("Penalize tokens that have already appeared at least once.")
        self.frequency_penalty_spin = dspin(2, -2.0, 2.0, 0.00, 0.05)
        self.frequency_penalty_spin.setToolTip("Penalize tokens in proportion to how often they have appeared.")
        self.seed_spin = spin(-1, 2147483647, -1)
        self.seed_spin.setToolTip("Random seed. -1 = random each run.")
        self.n_predict_spin = spin(-1, 1000000000, -1)
        self.n_predict_spin.setToolTip("Maximum tokens to generate per request. -1 = unlimited.")

        # -- reasoning --
        self.jinja_check = QCheckBox("Use Jinja chat template (--jinja)")
        self.jinja_check.setToolTip("Use the model's Jinja chat template. Required for chat formatting and reasoning/thinking.")
        self.reasoning_combo = combo(["on", "off", "auto"])
        self.reasoning_combo.setToolTip("Enable model thinking/reasoning. auto detects from the chat template.")
        self.reasoning_effort_combo = combo(["default", "minimal", "low", "medium", "high", "xhigh", "max"])
        self.reasoning_effort_combo.setToolTip("How much the model should think (minimal to max). Template-dependent.")
        self.reasoning_budget_spin = spin(-1, 1000000000, -1)
        self.reasoning_budget_spin.setToolTip("Maximum thinking tokens. -1 = unlimited, 0 = no thinking, N = token budget.")

        # -- server --
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setPlaceholderText("optional")
        self.api_key_edit.setToolTip("Require this API key for requests. Blank = no authentication.")
        self.timeout_spin = spin(1, 1000000, 3600)
        self.timeout_spin.setToolTip("HTTP read/write timeout in seconds.")
        self.webui_check = QCheckBox("Serve web UI (--ui)")
        self.webui_check.setToolTip("Serve the built-in Llama Chat web UI at http://host:port/.")
        self.props_check = QCheckBox("Allow changing properties (--props)")
        self.props_check.setToolTip("Allow changing global server properties via the API.")
        self.cont_batching_check = QCheckBox("Continuous batching (-cb)")
        self.cont_batching_check.setToolTip("Serve multiple requests at the same time (dynamic batching).")
        self.warmup_check = QCheckBox("Warm up at startup (--warmup)")
        self.warmup_check.setToolTip("Run a dummy request at startup to load the model.")

        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText("--mlock --no-op-offload")
        self.extra_edit.setToolTip("Any extra raw llama-server flags, space separated.")

        groups = [
            group("Batching && cache", [
                ("Micro-batch (-ub)", self.ubatch_spin),
                ("Threads batch (-tb)", self.threads_batch_spin),
                ("Parallel slots (-np)", self.parallel_spin),
                ("", self.kv_offload_check),
                ("", self.context_shift_check),
                ("Cache type K (-ctk)", self.cache_k_combo),
                ("Cache type V (-ctv)", self.cache_v_combo),
                ("Load mode (-lm)", self.load_mode_combo),
            ]),
            group("Sampling", [
                ("Temperature (--temp)", self.temp_spin),
                ("Top-K (--top-k)", self.top_k_spin),
                ("Top-P (--top-p)", self.top_p_spin),
                ("Min-P (--min-p)", self.min_p_spin),
                ("Repeat penalty", self.repeat_penalty_spin),
                ("Repeat last N", self.repeat_last_n_spin),
                ("Presence penalty", self.presence_penalty_spin),
                ("Frequency penalty", self.frequency_penalty_spin),
                ("Seed (-s)", self.seed_spin),
                ("Predict tokens (-n)", self.n_predict_spin),
            ]),
            group("Thinking / reasoning", [
                ("", self.jinja_check),
                ("Reasoning", self.reasoning_combo),
                ("Reasoning effort", self.reasoning_effort_combo),
                ("Reasoning budget", self.reasoning_budget_spin),
            ]),
            group("Server", [
                ("API key", self.api_key_edit),
                ("Timeout (-to)", self.timeout_spin),
                ("", self.webui_check),
                ("", self.props_check),
                ("", self.cont_batching_check),
                ("", self.warmup_check),
            ]),
            group("Extra", [
                ("Extra flags", self.extra_edit),
            ]),
        ]

        root = QWidget()
        columns = QHBoxLayout(root)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(16)

        left_col = QVBoxLayout()
        left_col.setSpacing(12)
        right_col = QVBoxLayout()
        right_col.setSpacing(12)
        left_col.addWidget(groups[0])   # Batching & cache
        left_col.addWidget(groups[2])   # Thinking / reasoning
        left_col.addStretch(1)
        right_col.addWidget(groups[1])  # Sampling
        right_col.addWidget(groups[3])  # Server
        right_col.addWidget(groups[4])  # Extra
        right_col.addStretch(1)
        columns.addLayout(left_col, 1)
        columns.addLayout(right_col, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(root)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 16)
        outer.setSpacing(12)
        outer.addWidget(scroll)

        for widget in (
            self.ubatch_spin, self.threads_batch_spin, self.parallel_spin,
            self.temp_spin, self.top_k_spin, self.top_p_spin, self.min_p_spin,
            self.repeat_penalty_spin, self.repeat_last_n_spin,
            self.presence_penalty_spin, self.frequency_penalty_spin,
            self.seed_spin, self.n_predict_spin, self.reasoning_budget_spin,
            self.timeout_spin,
        ):
            widget.valueChanged.connect(self._changed)
        for widget in (
            self.cache_k_combo, self.cache_v_combo, self.load_mode_combo,
            self.reasoning_combo, self.reasoning_effort_combo,
        ):
            widget.currentTextChanged.connect(self._changed)
        for widget in (
            self.kv_offload_check, self.context_shift_check, self.jinja_check,
            self.webui_check, self.props_check, self.cont_batching_check,
            self.warmup_check,
        ):
            widget.toggled.connect(self._changed)
        for widget in (self.api_key_edit, self.extra_edit):
            widget.textChanged.connect(self._text_changed)
            widget.editingFinished.connect(self._changed)

    def _changed(self, *_args) -> None:
        if not self._loading and self._on_change:
            self._on_change()

    def _text_changed(self, *_args) -> None:
        if not self._loading and self._on_text_change:
            self._on_text_change()

    def to_dict(self) -> dict:
        return {
            "ubatch": self.ubatch_spin.value(),
            "threads_batch": self.threads_batch_spin.value(),
            "parallel": self.parallel_spin.value(),
            "kv_offload": self.kv_offload_check.isChecked(),
            "context_shift": self.context_shift_check.isChecked(),
            "cache_k": self.cache_k_combo.currentText(),
            "cache_v": self.cache_v_combo.currentText(),
            "load_mode": self.load_mode_combo.currentText(),
            "temp": self.temp_spin.value(),
            "top_k": self.top_k_spin.value(),
            "top_p": self.top_p_spin.value(),
            "min_p": self.min_p_spin.value(),
            "repeat_penalty": self.repeat_penalty_spin.value(),
            "repeat_last_n": self.repeat_last_n_spin.value(),
            "presence_penalty": self.presence_penalty_spin.value(),
            "frequency_penalty": self.frequency_penalty_spin.value(),
            "seed": self.seed_spin.value(),
            "n_predict": self.n_predict_spin.value(),
            "jinja": self.jinja_check.isChecked(),
            "reasoning": self.reasoning_combo.currentText(),
            "reasoning_effort": self.reasoning_effort_combo.currentText(),
            "reasoning_budget": self.reasoning_budget_spin.value(),
            "api_key": self.api_key_edit.text().strip(),
            "timeout": self.timeout_spin.value(),
            "webui": self.webui_check.isChecked(),
            "props": self.props_check.isChecked(),
            "cont_batching": self.cont_batching_check.isChecked(),
            "warmup": self.warmup_check.isChecked(),
            "extra_flags": self.extra_edit.text().strip(),
        }

    def from_dict(self, preset: dict) -> None:
        self._loading = True
        try:
            self.ubatch_spin.setValue(int(preset["ubatch"]))
            self.threads_batch_spin.setValue(int(preset["threads_batch"]))
            self.parallel_spin.setValue(int(preset["parallel"]))
            self.kv_offload_check.setChecked(bool(preset["kv_offload"]))
            self.context_shift_check.setChecked(bool(preset["context_shift"]))
            self.cache_k_combo.setCurrentText(str(preset["cache_k"]))
            self.cache_v_combo.setCurrentText(str(preset["cache_v"]))
            self.load_mode_combo.setCurrentText(str(preset["load_mode"]))
            self.temp_spin.setValue(float(preset["temp"]))
            self.top_k_spin.setValue(int(preset["top_k"]))
            self.top_p_spin.setValue(float(preset["top_p"]))
            self.min_p_spin.setValue(float(preset["min_p"]))
            self.repeat_penalty_spin.setValue(float(preset["repeat_penalty"]))
            self.repeat_last_n_spin.setValue(int(preset["repeat_last_n"]))
            self.presence_penalty_spin.setValue(float(preset["presence_penalty"]))
            self.frequency_penalty_spin.setValue(float(preset["frequency_penalty"]))
            self.seed_spin.setValue(int(preset["seed"]))
            self.n_predict_spin.setValue(int(preset["n_predict"]))
            self.jinja_check.setChecked(bool(preset["jinja"]))
            self.reasoning_combo.setCurrentText(str(preset["reasoning"]))
            self.reasoning_effort_combo.setCurrentText(str(preset["reasoning_effort"]))
            self.reasoning_budget_spin.setValue(int(preset["reasoning_budget"]))
            self.api_key_edit.setText(str(preset["api_key"]))
            self.timeout_spin.setValue(int(preset["timeout"]))
            self.webui_check.setChecked(bool(preset["webui"]))
            self.props_check.setChecked(bool(preset["props"]))
            self.cont_batching_check.setChecked(bool(preset["cont_batching"]))
            self.warmup_check.setChecked(bool(preset["warmup"]))
            self.extra_edit.setText(str(preset["extra_flags"]))
        finally:
            self._loading = False