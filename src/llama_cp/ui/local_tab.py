"""Local model browser, launch parameters, and server controls."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from llama_cp.config import Config, DEFAULT_PRESET
from llama_cp.gguf_meta import GgufError, GgufInfo, read_gguf_info
from llama_cp.memory_estimator import classify, estimate_memory
from llama_cp.runtime_manager import find_server_binary
from llama_cp.server_manager import RUNNING, STARTING, STOPPED, ServerManager
from llama_cp.ui.memory_panel import MemoryPanel

QUANT_RE = re.compile(
    r"(IQ\d+_[A-Z0-9]+|Q\d+_K_[A-Z0-9]+|Q\d+_K|Q\d+_\d+|Q\d+|BF16|F16|F32)",
    re.IGNORECASE,
)
CTX_PRESETS = ["2048", "4096", "8192", "16384", "32768", "65536", "98304", "131072"]
SIDECAR_SUFFIXES = {".json", ".txt", ".model", ".vocab"}


def detect_quant(filename: str) -> str:
    match = QUANT_RE.search(filename)
    return match.group(1).upper() if match else "?"


def human_gb(size_bytes: int) -> str:
    return f"{size_bytes / 1024 ** 3:.2f}"


class LocalTab(QWidget):
    def __init__(self, config: Config, server: ServerManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.server = server
        self._rows: list[Path] = []
        self._loading = False
        self._active_model: str | None = None
        self._active_url: str | None = None
        self._info_cache: dict[str, tuple[int, int, GgufInfo | None, str]] = {}
        self._vram_gib = 0.0
        self._ram_available_gib = 0.0

        self._build_ui()
        self._load_preset(dict(DEFAULT_PRESET))
        self._restore_paths()
        self.refresh_models()
        self._update_controls()
        self._refresh_profiles()

    # -- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        self.binary_edit = QLineEdit()
        self.binary_edit.setPlaceholderText("/path/to/llama-server or its parent folder")
        self.binary_edit.setToolTip(
            "Path to the llama-server binary, or a folder that contains it "
            "(searched recursively)."
        )
        self.binary_edit.editingFinished.connect(self._on_binary_changed)
        binary_button = QPushButton("Folder…")
        binary_button.clicked.connect(self._pick_binary_folder)
        binary_file_button = QPushButton("Binary…")
        binary_file_button.clicked.connect(self._pick_binary_file)

        self.models_edit = QLineEdit()
        self.models_edit.setPlaceholderText("/path/to/models")
        self.models_edit.editingFinished.connect(self._on_models_dir_changed)
        models_button = QPushButton("Browse…")
        models_button.clicked.connect(self._pick_models_dir)

        refresh_button = QPushButton("Refresh")
        refresh_button.clicked.connect(self.refresh_models)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("llama-server"))
        top_bar.addWidget(self.binary_edit, 2)
        top_bar.addWidget(binary_button)
        top_bar.addWidget(binary_file_button)
        top_bar.addSpacing(12)
        top_bar.addWidget(QLabel("Models"))
        top_bar.addWidget(self.models_edit, 2)
        top_bar.addWidget(models_button)
        top_bar.addWidget(refresh_button)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_model_table())
        splitter.addWidget(self._build_param_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.addLayout(top_bar)
        layout.addWidget(splitter, 1)

    def _build_model_table(self) -> QWidget:
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Model", "Size (GB)", "Quant", ""])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_model_selected)

        container = QWidget()
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(QLabel("Local .gguf models"))
        box.addWidget(self.table)
        return container

    def _build_param_panel(self) -> QWidget:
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

        def combo(items, data=None):
            w = QComboBox()
            for item in items:
                w.addItem(item, data.get(item) if data else item)
            return w

        def group(title, rows):
            box = QGroupBox(title)
            form = QFormLayout(box)
            for label, widget in rows:
                form.addRow(label, widget)
            return box

        # -- model source --
        self.source_combo = combo(["Local file", "Hugging Face repo"], {"Local file": "local", "Hugging Face repo": "hf"})
        self.source_combo.setToolTip(
            "Use a local .gguf file already on disk, or a Hugging Face repo that "
            "llama-server downloads on demand."
        )
        self.hf_repo_edit = QLineEdit()
        self.hf_repo_edit.setPlaceholderText("unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL")
        self.hf_repo_edit.setToolTip(
            "Hugging Face repo and optional quant, e.g. user/model:UD-Q4_K_XL. "
            "Downloaded automatically when the server starts."
        )
        self.hf_file_edit = QLineEdit()
        self.hf_file_edit.setPlaceholderText("optional exact file")
        self.hf_file_edit.setToolTip("Exact file inside the repo; overrides the quant shorthand when set.")

        # -- context / batching --
        self.ngl_spin = spin(0, 999, 99)
        self.ngl_spin.setToolTip("Model layers to offload to the GPU (VRAM). 0 = CPU only, 99 = all layers.")
        self.ctx_combo = QComboBox()
        self.ctx_combo.setEditable(True)
        self.ctx_combo.addItems(CTX_PRESETS)
        self.ctx_combo.setToolTip("Maximum tokens the model can see (prompt + generated). Larger needs more VRAM.")
        self.batch_spin = spin(1, 8192, 512)
        self.batch_spin.setToolTip("Logical batch size: prompt tokens processed together per batch.")
        self.ubatch_spin = spin(1, 8192, 512)
        self.ubatch_spin.setToolTip("Physical micro-batch size (must be <= batch). Lower saves VRAM.")
        self.threads_spin = spin(1, max(2, (os.cpu_count() or 2) * 2), max(1, (os.cpu_count() or 2) // 2))
        self.threads_spin.setToolTip("CPU threads used for token generation.")
        self.threads_batch_spin = spin(0, max(2, (os.cpu_count() or 2) * 2), 0)
        self.threads_batch_spin.setToolTip("CPU threads for prompt processing; 0 = same as generation threads.")
        self.parallel_spin = spin(1, 64, 1)
        self.parallel_spin.setToolTip("Number of parallel request slots; each slot gets its own context.")
        self.flash_attn_combo = combo(["on", "off", "auto"])
        self.flash_attn_combo.setToolTip("Flash Attention: on = faster and lower VRAM, off = disabled, auto = let llama.cpp decide.")
        self.kv_offload_check = QCheckBox("Offload KV cache to GPU (-kvo)")
        self.kv_offload_check.setToolTip("Keep the KV cache on the GPU. Uncheck to save VRAM (slower).")
        self.context_shift_check = QCheckBox("Context shift (--context-shift)")
        self.context_shift_check.setToolTip("When the context fills, drop older tokens instead of stopping (infinite text).")

        # -- cache --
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

        # -- reasoning / thinking --
        self.jinja_check = QCheckBox("Use Jinja chat template (--jinja)")
        self.jinja_check.setToolTip("Use the model's Jinja chat template. Required for chat formatting and reasoning/thinking.")
        self.reasoning_combo = combo(["on", "off", "auto"])
        self.reasoning_combo.setToolTip("Enable model thinking/reasoning. auto detects from the chat template.")
        self.reasoning_effort_combo = combo(["default", "minimal", "low", "medium", "high", "xhigh", "max"])
        self.reasoning_effort_combo.setToolTip("How much the model should think (minimal to max). Template-dependent.")
        self.reasoning_budget_spin = spin(-1, 1000000000, -1)
        self.reasoning_budget_spin.setToolTip("Maximum thinking tokens. -1 = unlimited, 0 = no thinking, N = token budget.")

        # -- server --
        self.host_edit = QLineEdit("127.0.0.1")
        self.host_edit.setToolTip("IP address to listen on. 127.0.0.1 = local only.")
        self.port_spin = spin(1, 65535, 8080)
        self.port_spin.setToolTip("TCP port the server listens on.")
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

        self.preview_edit = QLineEdit()
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setPlaceholderText("Select a model to preview the command")

        self.start_button = QPushButton("Start Server")
        self.start_button.clicked.connect(self._toggle_server)
        self.web_button = QPushButton("Open Web UI")
        self.web_button.clicked.connect(self._open_web_ui)
        self.web_button.setEnabled(False)

        groups = [
            group("Model", [
                ("Source", self.source_combo),
                ("HF repo", self.hf_repo_edit),
                ("HF file", self.hf_file_edit),
            ]),
            group("Context & batching", [
                ("GPU layers (-ngl)", self.ngl_spin),
                ("Context size (-c)", self.ctx_combo),
                ("Batch size (-b)", self.batch_spin),
                ("Micro-batch (-ub)", self.ubatch_spin),
                ("CPU threads (-t)", self.threads_spin),
                ("Threads batch (-tb)", self.threads_batch_spin),
                ("Parallel slots (-np)", self.parallel_spin),
                ("Flash attention (-fa)", self.flash_attn_combo),
                ("", self.kv_offload_check),
                ("", self.context_shift_check),
            ]),
            group("KV cache", [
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
                ("Host (--host)", self.host_edit),
                ("Port (--port)", self.port_spin),
                ("API key", self.api_key_edit),
                ("Timeout (-to)", self.timeout_spin),
                ("", self.webui_check),
                ("", self.props_check),
                ("", self.cont_batching_check),
                ("", self.warmup_check),
            ]),
            group("Advanced", [
                ("Extra flags", self.extra_edit),
            ]),
        ]

        self.memory_panel = MemoryPanel()
        self.memory_panel.kv_combo.currentIndexChanged.connect(self._update_estimate)

        inner = QWidget()
        inner_box = QVBoxLayout(inner)
        inner_box.setContentsMargins(0, 0, 0, 0)
        for box in groups:
            inner_box.addWidget(box)
        inner_box.addWidget(self.memory_panel)
        inner_box.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)

        profiles_group = self._build_profiles_group()

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.web_button)
        buttons.addStretch(1)

        container = QWidget()
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(scroll, 1)
        box.addWidget(QLabel("Command preview"))
        box.addWidget(self.preview_edit)
        box.addWidget(profiles_group)
        box.addLayout(buttons)

        # Persist on change; text fields also update the preview live.
        for widget in (
            self.ngl_spin, self.batch_spin, self.ubatch_spin, self.threads_spin,
            self.threads_batch_spin, self.parallel_spin, self.port_spin,
            self.temp_spin, self.top_k_spin, self.top_p_spin, self.min_p_spin,
            self.repeat_penalty_spin, self.repeat_last_n_spin,
            self.presence_penalty_spin, self.frequency_penalty_spin,
            self.seed_spin, self.n_predict_spin, self.reasoning_budget_spin,
            self.timeout_spin,
        ):
            widget.valueChanged.connect(self._on_param_committed)
        for widget in (
            self.ctx_combo, self.flash_attn_combo, self.cache_k_combo,
            self.cache_v_combo, self.load_mode_combo, self.reasoning_combo,
            self.reasoning_effort_combo,
        ):
            widget.currentTextChanged.connect(self._on_param_committed)
        for widget in (
            self.kv_offload_check, self.context_shift_check, self.jinja_check,
            self.webui_check, self.props_check, self.cont_batching_check,
            self.warmup_check,
        ):
            widget.toggled.connect(self._on_param_committed)
        for widget in (self.host_edit, self.api_key_edit, self.extra_edit,
                       self.hf_repo_edit, self.hf_file_edit):
            widget.textChanged.connect(self._update_controls)
            widget.editingFinished.connect(self._on_param_committed)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        return container

    def _on_source_changed(self) -> None:
        is_hf = self.source_combo.currentData() == "hf"
        self.hf_repo_edit.setEnabled(is_hf)
        self.hf_file_edit.setEnabled(is_hf)
        self._update_controls()

    def _build_profiles_group(self) -> QGroupBox:
        self.profiles_count_label = QLabel("0 profiles")

        self.profiles_table = QTableWidget(0, 3)
        self.profiles_table.setHorizontalHeaderLabels(["Profile", "Model", "Parameters"])
        self.profiles_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.profiles_table.setSelectionMode(QTableWidget.SingleSelection)
        self.profiles_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.profiles_table.verticalHeader().setVisible(False)
        profile_header = self.profiles_table.horizontalHeader()
        profile_header.setSectionResizeMode(0, QHeaderView.Stretch)
        profile_header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        profile_header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.profiles_table.itemSelectionChanged.connect(self._on_profile_selection_changed)

        save_button = QPushButton("Save…")
        save_button.clicked.connect(self._save_profile)
        self.apply_profile_button = QPushButton("Apply")
        self.apply_profile_button.clicked.connect(self._apply_profile)
        self.apply_profile_button.setEnabled(False)
        self.delete_profile_button = QPushButton("Delete")
        self.delete_profile_button.clicked.connect(self._delete_profile)
        self.delete_profile_button.setEnabled(False)

        buttons = QHBoxLayout()
        buttons.addWidget(save_button)
        buttons.addWidget(self.apply_profile_button)
        buttons.addWidget(self.delete_profile_button)
        buttons.addStretch(1)

        header = QHBoxLayout()
        header.addWidget(QLabel("Profiles"))
        header.addStretch(1)
        header.addWidget(self.profiles_count_label)

        box = QGroupBox()
        layout = QVBoxLayout(box)
        layout.addLayout(header)
        layout.addWidget(self.profiles_table)
        layout.addLayout(buttons)
        return box

    # -- profiles --------------------------------------------------------

    def _refresh_profiles(self) -> None:
        selected = self._selected_profile_name()
        self.profiles_table.setRowCount(0)
        profiles = self.config.list_profiles()
        for row, profile in enumerate(profiles):
            self.profiles_table.insertRow(row)
            name_item = QTableWidgetItem(str(profile.get("name", "")))
            name_item.setData(Qt.UserRole, profile.get("name"))
            self.profiles_table.setItem(row, 0, name_item)
            model = profile.get("model") or ""
            self.profiles_table.setItem(row, 1, QTableWidgetItem(Path(model).name if model else "—"))
            params = self.config.profile_params(profile)
            summary = (
                f"ngl {params['ngl']} · ctx {params['ctx']} · "
                f"{params['host']}:{params['port']}"
            )
            self.profiles_table.setItem(row, 2, QTableWidgetItem(summary))
        self.profiles_count_label.setText(
            f"{len(profiles)} profile{'s' if len(profiles) != 1 else ''}"
        )
        if selected:
            self._select_profile(selected)
        self._on_profile_selection_changed()

    def _selected_profile_name(self) -> str | None:
        items = self.profiles_table.selectedItems()
        if not items:
            return None
        data = self.profiles_table.item(items[0].row(), 0).data(Qt.UserRole)
        return str(data) if data else None

    def _select_profile(self, name: str) -> None:
        for row in range(self.profiles_table.rowCount()):
            item = self.profiles_table.item(row, 0)
            if item and item.data(Qt.UserRole) == name:
                self.profiles_table.selectRow(row)
                return

    def _on_profile_selection_changed(self) -> None:
        has = self._selected_profile_name() is not None
        self.apply_profile_button.setEnabled(has)
        self.delete_profile_button.setEnabled(has)

    def _save_profile(self) -> None:
        model = self._selected_path()
        params = self._current_preset()
        default_name = Path(model).stem if model else "profile"
        name, ok = QInputDialog.getText(
            self, "Save profile", "Profile name:", text=default_name
        )
        name = name.strip()
        if not ok or not name:
            return
        if self.config.get_profile(name) is not None:
            answer = QMessageBox.question(
                self, "Replace profile?",
                f"A profile named '{name}' already exists. Replace it?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.config.save_profile(name, str(model) if model else "", params)
        self._refresh_profiles()
        self._select_profile(name)

    def _apply_profile(self) -> None:
        name = self._selected_profile_name()
        if name is None:
            return
        profile = self.config.get_profile(name)
        if profile is None:
            self._refresh_profiles()
            return

        model = profile.get("model") or ""
        if model and Path(model).is_file():
            self._select_path(Path(model))

        self._load_preset(self.config.profile_params(profile))
        self._update_controls()

    def _delete_profile(self) -> None:
        name = self._selected_profile_name()
        if name is None:
            return
        answer = QMessageBox.question(
            self, "Delete profile",
            f"Delete the profile '{name}'? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.config.delete_profile(name)
        self._refresh_profiles()

    # -- paths -----------------------------------------------------------

    def _restore_paths(self) -> None:
        self.binary_edit.setText(self.config.llama_server_path)
        self.models_edit.setText(self.config.models_dir)

    def _pick_binary_folder(self) -> None:
        start = self.binary_edit.text().strip() or str(Path.home())
        folder = QFileDialog.getExistingDirectory(
            self, "Select the llama-server parent folder", start
        )
        if not folder:
            return
        resolved = self._resolve_binary(folder)
        if resolved is None:
            QMessageBox.warning(
                self, "llama-server not found",
                f"No llama-server binary found under:\n{folder}\n\n"
                "It is searched recursively; look for a file named 'llama-server'.",
            )
            return
        self.binary_edit.setText(resolved)
        self._on_binary_changed()

    def _pick_binary_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select llama-server binary")
        if not path:
            return
        self.binary_edit.setText(path)
        self._on_binary_changed()

    @staticmethod
    def _resolve_binary(raw: str) -> str | None:
        """Return the binary path from a file path or a parent folder."""
        raw = raw.strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        if path.is_file():
            return str(path)
        if path.is_dir():
            found = find_server_binary(path)
            return str(found) if found else None
        return None

    def _pick_models_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select models directory")
        if path:
            self.models_edit.setText(path)
            self._on_models_dir_changed()

    def refresh_binary(self) -> None:
        """Re-read the llama-server path after another tab changes it."""
        self.binary_edit.setText(self.config.llama_server_path)
        self._update_controls()

    def _on_binary_changed(self) -> None:
        raw = self.binary_edit.text().strip()
        resolved = self._resolve_binary(raw)
        self.config.llama_server_path = resolved or ""
        # Normalise the field to the resolved binary so the preview is exact.
        if resolved and resolved != raw:
            self.binary_edit.setText(resolved)
        self._update_controls()

    def _on_models_dir_changed(self) -> None:
        self.config.models_dir = self.models_edit.text().strip()
        self.refresh_models()

    # -- model list ------------------------------------------------------

    def refresh_models(self) -> None:
        selected = self._selected_path()
        self.table.setRowCount(0)
        self._rows.clear()

        models_dir = Path(self.config.models_dir).expanduser() if self.config.models_dir else None
        if models_dir is None or not models_dir.is_dir():
            self._update_controls()
            return

        try:
            found = sorted(
                (
                    path
                    for path in models_dir.rglob("*.gguf")
                    if path.is_file() and "mmproj" not in path.name.lower()
                ),
                key=lambda path: path.name.lower(),
            )
        except OSError as exc:
            QMessageBox.warning(self, "Cannot scan models", f"Failed to scan {models_dir}:\n{exc}")
            return

        for row, path in enumerate(found):
            try:
                size = path.stat().st_size
            except OSError:
                continue
            self.table.insertRow(row)
            name_item = QTableWidgetItem(path.name)
            name_item.setData(Qt.UserRole, str(path))
            name_item.setToolTip(str(path))
            self.table.setItem(row, 0, name_item)
            self.table.setItem(row, 1, QTableWidgetItem(human_gb(size)))
            self.table.setItem(row, 2, QTableWidgetItem(detect_quant(path.name)))
            delete_button = QPushButton("Delete")
            delete_button.clicked.connect(lambda _=False, p=path: self._delete_model(p))
            self.table.setCellWidget(row, 3, delete_button)
            self._rows.append(path)

        if selected:
            self._select_path(selected)
        self._update_controls()

    def _selected_path(self) -> Path | None:
        items = self.table.selectedItems()
        if not items:
            return None
        data = self.table.item(items[0].row(), 0).data(Qt.UserRole)
        return Path(data) if data else None

    def _select_path(self, path: Path) -> None:
        for row, candidate in enumerate(self._rows):
            if candidate == path:
                self.table.selectRow(row)
                return

    def _delete_model(self, path: Path) -> None:
        if self._active_model == str(path) and self.server.state in (STARTING, RUNNING):
            QMessageBox.warning(
                self, "Server is using this model",
                "Stop the server before deleting the model it is running.",
            )
            return

        try:
            sidecars = self._sidecar_files(path)
        except OSError as exc:
            QMessageBox.warning(self, "Cannot read folder", f"Failed to list {path.parent}:\n{exc}")
            return

        targets = [path, *sidecars]
        try:
            size = human_gb(path.stat().st_size)
        except OSError:
            size = "?"
        listing = "\n".join(f"  {target.name}" for target in targets)
        extra = ""
        if sidecars:
            extra = (
                f"\n\n{len(sidecars)} other file(s) in the same folder will also be deleted "
                "(shown above)."
            )
        answer = QMessageBox.question(
            self, "Delete model",
            f"Delete {path.name} ({size} GB)?\n\nFiles to remove:\n{listing}{extra}"
            "\n\nOther .gguf models in this folder are kept. This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        failures = []
        for target in targets:
            try:
                target.unlink()
            except OSError as exc:
                failures.append(f"{target.name}: {exc}")
        if failures:
            QMessageBox.warning(self, "Some files were not deleted", "\n".join(failures))
        else:
            self.config.delete_preset(str(path))
        self.refresh_models()

    @staticmethod
    def _sidecar_files(path: Path) -> list[Path]:
        """Files that belong to this model: mmproj projectors and small metadata files."""
        sidecars = []
        for sibling in path.parent.iterdir():
            if sibling == path or not sibling.is_file():
                continue
            name = sibling.name.lower()
            if name.endswith(".gguf"):
                if "mmproj" in name:
                    sidecars.append(sibling)
                continue
            if sibling.suffix.lower() in SIDECAR_SUFFIXES:
                sidecars.append(sibling)
        return sorted(sidecars)

    # -- presets ---------------------------------------------------------

    def _on_model_selected(self) -> None:
        path = self._selected_path()
        if path is None:
            self._update_controls()
            return
        self._load_preset(self.config.get_preset(str(path)))
        self._update_controls()

    def _load_preset(self, preset: dict) -> None:
        self._loading = True
        try:
            source = preset.get("model_source", "local")
            index = self.source_combo.findData(source)
            if index >= 0:
                self.source_combo.setCurrentIndex(index)
            self.hf_repo_edit.setText(str(preset.get("hf_repo", "")))
            self.hf_file_edit.setText(str(preset.get("hf_file", "")))
            self.ngl_spin.setValue(int(preset["ngl"]))
            self.ctx_combo.setCurrentText(str(preset["ctx"]))
            self.batch_spin.setValue(int(preset["batch"]))
            self.ubatch_spin.setValue(int(preset["ubatch"]))
            self.threads_spin.setValue(int(preset["threads"]))
            self.threads_batch_spin.setValue(int(preset["threads_batch"]))
            self.parallel_spin.setValue(int(preset["parallel"]))
            self.flash_attn_combo.setCurrentText(str(preset["flash_attn"]))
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
            self.host_edit.setText(str(preset["host"]))
            self.port_spin.setValue(int(preset["port"]))
            self.api_key_edit.setText(str(preset["api_key"]))
            self.timeout_spin.setValue(int(preset["timeout"]))
            self.webui_check.setChecked(bool(preset["webui"]))
            self.props_check.setChecked(bool(preset["props"]))
            self.cont_batching_check.setChecked(bool(preset["cont_batching"]))
            self.warmup_check.setChecked(bool(preset["warmup"]))
            self.extra_edit.setText(str(preset["extra_flags"]))
        finally:
            self._loading = False
        self._on_source_changed()

    def _on_param_committed(self, *_args) -> None:
        self._update_controls()
        path = self._selected_path()
        if self._loading or path is None:
            return
        self.config.set_preset(str(path), self._current_preset())

    def _current_preset(self) -> dict:
        try:
            ctx = int(self.ctx_combo.currentText())
        except ValueError:
            ctx = 4096
        return {
            "model_source": self.source_combo.currentData() or "local",
            "hf_repo": self.hf_repo_edit.text().strip(),
            "hf_file": self.hf_file_edit.text().strip(),
            "ngl": self.ngl_spin.value(),
            "ctx": ctx,
            "batch": self.batch_spin.value(),
            "ubatch": self.ubatch_spin.value(),
            "threads": self.threads_spin.value(),
            "threads_batch": self.threads_batch_spin.value(),
            "parallel": self.parallel_spin.value(),
            "flash_attn": self.flash_attn_combo.currentText(),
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
            "host": self.host_edit.text().strip(),
            "port": self.port_spin.value(),
            "api_key": self.api_key_edit.text().strip(),
            "timeout": self.timeout_spin.value(),
            "webui": self.webui_check.isChecked(),
            "props": self.props_check.isChecked(),
            "cont_batching": self.cont_batching_check.isChecked(),
            "warmup": self.warmup_check.isChecked(),
            "extra_flags": self.extra_edit.text().strip(),
        }

    # -- command building ------------------------------------------------

    def _build_args(self, model_path: Path | None) -> list[str] | None:
        p = self._current_preset()
        if not p["host"]:
            return None
        try:
            extra = shlex.split(p["extra_flags"])
        except ValueError:
            return None

        args: list[str] = []
        if p["model_source"] == "hf":
            if not p["hf_repo"]:
                return None
            args += ["-hf", p["hf_repo"]]
            if p["hf_file"]:
                args += ["--hf-file", p["hf_file"]]
        else:
            if model_path is None:
                return None
            args += ["-m", str(model_path)]

        args += [
            "-ngl", str(p["ngl"]),
            "-c", str(p["ctx"]),
            "-b", str(p["batch"]),
            "-ub", str(p["ubatch"]),
            "-t", str(p["threads"]),
            "--host", p["host"],
            "--port", str(p["port"]),
        ]
        if p["threads_batch"]:
            args += ["-tb", str(p["threads_batch"])]
        if p["parallel"] and p["parallel"] != 1:
            args += ["-np", str(p["parallel"])]
        args += ["-fa", p["flash_attn"]]
        if not p["kv_offload"]:
            args += ["-nkvo"]
        if p["context_shift"]:
            args += ["--context-shift"]
        args += ["-ctk", p["cache_k"], "-ctv", p["cache_v"]]
        if p["load_mode"] != "auto":
            args += ["-lm", p["load_mode"]]

        args += [
            "--temp", str(p["temp"]),
            "--top-k", str(p["top_k"]),
            "--top-p", str(p["top_p"]),
            "--min-p", str(p["min_p"]),
            "--repeat-penalty", str(p["repeat_penalty"]),
            "--repeat-last-n", str(p["repeat_last_n"]),
            "--presence-penalty", str(p["presence_penalty"]),
            "--frequency-penalty", str(p["frequency_penalty"]),
            "-s", str(p["seed"]),
            "-n", str(p["n_predict"]),
        ]

        args += ["--jinja"] if p["jinja"] else ["--no-jinja"]
        args += ["--reasoning", p["reasoning"]]
        if p["reasoning_effort"] != "default":
            args += ["--reasoning-effort", p["reasoning_effort"]]
        if p["reasoning_budget"] != -1:
            args += ["--reasoning-budget", str(p["reasoning_budget"])]

        if p["api_key"]:
            args += ["--api-key", p["api_key"]]
        args += ["-to", str(p["timeout"])]
        if not p["webui"]:
            args += ["--no-ui"]
        if p["props"]:
            args += ["--props"]
        if not p["cont_batching"]:
            args += ["--no-cont-batching"]
        if not p["warmup"]:
            args += ["--no-warmup"]

        return args + extra

    def _update_controls(self, *_args) -> None:
        path = self._selected_path()
        binary = self.config.llama_server_path
        binary_ok = bool(binary) and os.path.isfile(binary) and os.access(binary, os.X_OK)

        source = self.source_combo.currentData()
        model_ok = (
            bool(self.hf_repo_edit.text().strip())
            if source == "hf"
            else path is not None
        )

        args = self._build_args(path)
        if args:
            self.preview_edit.setText(shlex.join([binary or "llama-server", *args]))
        elif model_ok:
            self.preview_edit.setText("<invalid parameters: check host and extra flags>")
        else:
            self.preview_edit.setText("")

        self._update_estimate()

        running = self.server.state in (STARTING, RUNNING)
        if running:
            self.start_button.setText("Stop Server")
            self.start_button.setEnabled(True)
        else:
            self.start_button.setText("Start Server")
            self.start_button.setEnabled(model_ok and args is not None and binary_ok)

        self.web_button.setEnabled(self.server.state == RUNNING)

    # -- memory estimate -------------------------------------------------

    def set_budget(self, vram_gib: float, ram_available_gib: float) -> None:
        """Called by the main window with live GPU/RAM figures."""
        if (vram_gib, ram_available_gib) == (self._vram_gib, self._ram_available_gib):
            return
        self._vram_gib = vram_gib
        self._ram_available_gib = ram_available_gib
        self._update_estimate()

    def _gguf_info(self, path: Path) -> tuple[GgufInfo | None, str]:
        try:
            stat = path.stat()
        except OSError as exc:
            return None, f"Cannot read {path.name}: {exc}"
        cached = self._info_cache.get(str(path))
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2], cached[3]
        try:
            info = read_gguf_info(path)
        except GgufError as exc:
            self._info_cache[str(path)] = (stat.st_mtime_ns, stat.st_size, None, str(exc))
            return None, str(exc)
        self._info_cache[str(path)] = (stat.st_mtime_ns, stat.st_size, info, "")
        return info, ""

    def _update_estimate(self) -> None:
        path = self._selected_path()
        if self.source_combo.currentData() == "hf" or path is None:
            self.memory_panel.clear()
            return

        info, error = self._gguf_info(path)
        if info is None:
            self.memory_panel.show_error(error)
            return

        try:
            context = int(self.ctx_combo.currentText())
        except ValueError:
            self.memory_panel.show_error("Context size must be a whole number.")
            return
        if context <= 0:
            self.memory_panel.show_error("Context size must be greater than zero.")
            return

        try:
            estimate = estimate_memory(info, context, self.memory_panel.kv_type, self.ngl_spin.value())
        except (ValueError, GgufError) as exc:
            self.memory_panel.show_error(str(exc))
            return

        verdict = classify(estimate, self._vram_gib, self._ram_available_gib)
        self.memory_panel.update_estimate(estimate, verdict, self._vram_gib, self._ram_available_gib)

    # -- server control --------------------------------------------------

    def _toggle_server(self) -> None:
        if self.server.state in (STARTING, RUNNING):
            self.server.stop()
            return
        self._start_server()

    def _start_server(self) -> None:
        source = self.source_combo.currentData()
        path = self._selected_path()
        if source != "hf" and path is None:
            QMessageBox.warning(self, "No model selected", "Select a .gguf model first.")
            return
        args = self._build_args(path)
        if args is None:
            QMessageBox.warning(
                self, "Invalid parameters",
                "Check the host, Hugging Face repo, and extra flags.",
            )
            return
        host = self.host_edit.text().strip()
        port = self.port_spin.value()
        if self.server.start(self.config.llama_server_path, args, host, port):
            self._active_model = str(path) if path else f"hf:{self.hf_repo_edit.text().strip()}"
            self._active_url = f"http://{host}:{port}"

    def _open_web_ui(self) -> None:
        if self._active_url:
            QDesktopServices.openUrl(QUrl(self._active_url))

    def on_status_changed(self, state: str) -> None:
        if state == STOPPED:
            self._active_model = None
            self._active_url = None
        self._update_controls()

    def shutdown(self) -> None:
        """Blocking stop used by the window close handler."""
        self.server.shutdown(3000)
