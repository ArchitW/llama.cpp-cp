"""Configuration profiles: storage, apply, delete, count, overwrite."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox  # noqa: E402

from llama_cp.config import Config  # noqa: E402
from harness import check, finish  # noqa: E402
from llama_cp.server_manager import ServerManager  # noqa: E402
from llama_cp.ui.local_tab import LocalTab  # noqa: E402

app = QApplication.instance() or QApplication([])
TMP = Path(tempfile.mkdtemp(prefix="profiles-"))
GIB = 1024 ** 3

PARAMS = {
    "ngl": 40, "ctx": 8192, "batch": 256, "threads": 4,
    "host": "0.0.0.0", "port": 9000, "flash_attn": "off", "extra_flags": "--mlock",
}

# -- config storage -----------------------------------------------------

cfg = Config(TMP / "config.json")
check("config: starts empty", cfg.profile_count() == 0)

cfg.save_profile("fast", "/models/a.gguf", PARAMS)
check("config: saved count", cfg.profile_count() == 1)
check("config: get by name", cfg.get_profile("fast")["model"] == "/models/a.gguf")
round = cfg.profile_params(cfg.get_profile("fast"))
check("config: params round-trip", all(round[k] == v for k, v in PARAMS.items()))
check("config: persisted to disk", Config(TMP / "config.json").profile_count() == 1)

# Partial params merge over defaults; unknown keys dropped.
cfg.save_profile("partial", "", {"ngl": 12, "bogus": 1})
merged = cfg.profile_params(cfg.get_profile("partial"))
check("config: partial keeps default ctx", merged["ctx"] == 4096)
check("config: partial uses given ngl", merged["ngl"] == 12)
check("config: unknown key dropped", "bogus" not in merged)

# Replacing a name keeps the count and updates params.
cfg.save_profile("fast", "/models/a.gguf", {**PARAMS, "ngl": 1})
check("config: overwrite keeps count", cfg.profile_count() == 2)
check("config: overwrite updates params", cfg.profile_params(cfg.get_profile("fast"))["ngl"] == 1)

check("config: delete existing", cfg.delete_profile("partial") is True)
check("config: delete missing", cfg.delete_profile("partial") is False)
check("config: count after delete", cfg.profile_count() == 1)

# Malformed entries are ignored, not fatal.
cfg._data["profiles"].append("not-a-dict")
cfg._data["profiles"].append({"model": "x"})
check("config: malformed skipped", cfg.profile_count() == 1)

# -- UI apply / delete / overwrite -------------------------------------

models = TMP / "models"
models.mkdir()
model_file = models / "tiny.gguf"
model_file.write_bytes(b"GGUF\x00")

cfg2 = Config(TMP / "ui-config.json")
cfg2.models_dir = str(models)
tab = LocalTab(cfg2, ServerManager())

cfg2.save_profile("p1", str(model_file), PARAMS)
tab._refresh_profiles()
check("ui: count label", tab.profiles_count_label.text() == "1 profile")
check("ui: one row", tab.profiles_table.rowCount() == 1)
check("ui: apply disabled with no selection", not tab.apply_profile_button.isEnabled())

tab.profiles_table.selectRow(0)
check("ui: apply enabled on select", tab.apply_profile_button.isEnabled())

tab._apply_profile()
check("ui: apply sets ngl", tab.ngl_spin.value() == 40)
check("ui: apply sets ctx", tab.ctx_combo.currentText() == "8192")
check("ui: apply selects model", tab._selected_path() == model_file)

# Overwrite flow: name exists -> prompt -> Yes replaces, count unchanged.
QInputDialog.getText = staticmethod(lambda *a, **k: ("p1", True))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
tab.ngl_spin.setValue(7)
tab._save_profile()
check("ui: overwrite keeps count", cfg2.profile_count() == 1)
check("ui: overwrite updated params", cfg2.profile_params(cfg2.get_profile("p1"))["ngl"] == 7)
check("ui: table still one row", tab.profiles_table.rowCount() == 1)

# Delete flow.
tab._delete_profile()
check("ui: delete removes profile", cfg2.profile_count() == 0)
check("ui: table empty after delete", tab.profiles_table.rowCount() == 0)
check("ui: count label zero", tab.profiles_count_label.text() == "0 profiles")

finish()