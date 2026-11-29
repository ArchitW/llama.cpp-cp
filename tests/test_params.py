"""Launch parameters: defaults, tooltips, and command construction."""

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

from llama_cp.config import DEFAULT_PRESET, Config, _normalize_preset  # noqa: E402
from llama_cp.server_manager import ServerManager  # noqa: E402
from llama_cp.ui.local_tab import LocalTab  # noqa: E402
from harness import check, finish  # noqa: E402

app = QApplication.instance() or QApplication([])
TMP = Path(tempfile.mkdtemp(prefix="params-"))

models = TMP / "models"
models.mkdir()
model_file = models / "tiny.gguf"
model_file.write_bytes(b"GGUF\x00")

cfg = Config(TMP / "config.json")
cfg.models_dir = str(models)
tab = LocalTab(cfg, ServerManager())
adv = tab.advanced_tab
tab.table.selectRow(0)

# -- defaults present --------------------------------------------------
preset = tab._current_preset()
for key in ("model_source", "hf_repo", "ubatch", "parallel", "cache_k", "cache_v",
            "temp", "top_k", "top_p", "min_p", "repeat_penalty", "presence_penalty",
            "jinja", "reasoning", "reasoning_effort", "reasoning_budget",
            "api_key", "timeout", "webui", "cont_batching", "warmup"):
    check(f"preset has {key}", key in preset)
check("default source local", preset["model_source"] == "local")
check("default reasoning auto", preset["reasoning"] == "auto")

# -- every control has a tooltip --------------------------------------
controls = [
    tab.source_combo, tab.hf_repo_edit, tab.hf_file_edit,
    tab.ngl_spin, tab.ctx_combo, tab.batch_spin, adv.ubatch_spin,
    tab.threads_spin, adv.threads_batch_spin, adv.parallel_spin,
    tab.flash_attn_combo, adv.kv_offload_check, adv.context_shift_check,
    adv.cache_k_combo, adv.cache_v_combo, adv.load_mode_combo,
    adv.temp_spin, adv.top_k_spin, adv.top_p_spin, adv.min_p_spin,
    adv.repeat_penalty_spin, adv.repeat_last_n_spin,
    adv.presence_penalty_spin, adv.frequency_penalty_spin,
    adv.seed_spin, adv.n_predict_spin,
    adv.jinja_check, adv.reasoning_combo, adv.reasoning_effort_combo,
    adv.reasoning_budget_spin,
    tab.host_edit, tab.port_spin, adv.api_key_edit, adv.timeout_spin,
    adv.webui_check, adv.props_check, adv.cont_batching_check, adv.warmup_check,
    adv.extra_edit,
]
missing = [c for c in controls if not c.toolTip().strip()]
check("all controls have tooltips", not missing, [type(c).__name__ for c in missing])

# -- local model command ----------------------------------------------
args = tab._build_args(tab._selected_path()) or []
check("local: -m present", "-m" in args)
check("local: no -hf", "-hf" not in args)
check("local: -fa on", args[args.index("-fa") + 1] == "on")
check("local: -ctk f16", args[args.index("-ctk") + 1] == "f16")
check("local: -ub present", "-ub" in args)
check("local: --temp present", "--temp" in args)
check("local: --top-k present", "--top-k" in args)
check("local: --top-p present", "--top-p" in args)
check("local: --min-p present", "--min-p" in args)
check("local: --repeat-penalty present", "--repeat-penalty" in args)
check("local: --presence-penalty present", "--presence-penalty" in args)
check("local: --jinja present", "--jinja" in args)
check("local: --reasoning auto", args[args.index("--reasoning") + 1] == "auto")
check("local: -to present", "-to" in args)

# -- toggles map to the right flags -----------------------------------
adv.kv_offload_check.setChecked(False)
adv.context_shift_check.setChecked(True)
adv.webui_check.setChecked(False)
adv.jinja_check.setChecked(False)
adv.props_check.setChecked(True)
adv.cont_batching_check.setChecked(False)
adv.warmup_check.setChecked(False)
adv.load_mode_combo.setCurrentText("mlock")
adv.parallel_spin.setValue(4)
adv.threads_batch_spin.setValue(3)
adv.reasoning_effort_combo.setCurrentText("high")
adv.reasoning_budget_spin.setValue(100)
adv.api_key_edit.setText("secret")
adv.timeout_spin.setValue(60)
args = tab._build_args(tab._selected_path()) or []
check("toggle: -nkvo", "-nkvo" in args)
check("toggle: --context-shift", "--context-shift" in args)
check("toggle: --no-ui", "--no-ui" in args)
check("toggle: --no-jinja", "--no-jinja" in args)
check("toggle: --props", "--props" in args)
check("toggle: --no-cont-batching", "--no-cont-batching" in args)
check("toggle: --no-warmup", "--no-warmup" in args)
check("toggle: -lm mlock", args[args.index("-lm") + 1] == "mlock")
check("toggle: -np 4", args[args.index("-np") + 1] == "4")
check("toggle: -tb 3", args[args.index("-tb") + 1] == "3")
check("toggle: effort high", args[args.index("--reasoning-effort") + 1] == "high")
check("toggle: budget 100", args[args.index("--reasoning-budget") + 1] == "100")
check("toggle: api key", args[args.index("--api-key") + 1] == "secret")
check("toggle: timeout 60", args[args.index("-to") + 1] == "60")

# -- Hugging Face source ----------------------------------------------
tab.source_combo.setCurrentIndex(tab.source_combo.findData("hf"))
tab.hf_repo_edit.setText("unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL")
tab.hf_file_edit.setText("")
args = tab._build_args(None) or []
check("hf: -hf present", "-hf" in args)
check("hf: repo value", args[args.index("-hf") + 1] == "unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL")
check("hf: no -m", "-m" not in args)

tab.hf_file_edit.setText("model.gguf")
args = tab._build_args(None) or []
check("hf: --hf-file", args[args.index("--hf-file") + 1] == "model.gguf")

# Missing repo -> no command.
tab.hf_repo_edit.setText("")
check("hf: empty repo -> None", tab._build_args(None) is None)

# Legacy boolean flash_attn is normalised.
check("legacy bool flash_attn -> on", _normalize_preset({"flash_attn": True})["flash_attn"] == "on")
check("legacy bool flash_attn -> off", _normalize_preset({"flash_attn": False})["flash_attn"] == "off")
check("defaults count sane", len(DEFAULT_PRESET) >= 30)

finish()