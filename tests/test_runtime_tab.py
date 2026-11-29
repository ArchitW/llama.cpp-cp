"""Runtime tab: download -> install -> adopt, plus build guard rails.

Uses a local file:// tarball so the real DownloadWorker/InstallWorker run
without touching the network.
"""

from __future__ import annotations

import os
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from llama_cp.config import Config  # noqa: E402
from harness import check, finish, wait_until  # noqa: E402
from llama_cp.runtime_manager import Asset, Tool  # noqa: E402
from llama_cp.ui.runtime_tab import RuntimeTab  # noqa: E402

app = QApplication.instance() or QApplication([])
TMP = Path(tempfile.mkdtemp(prefix="rt-tab-"))

warnings: list[str] = []
questions: list[str] = []
QMessageBox.warning = staticmethod(lambda *a, **k: warnings.append(str(a[1]) if len(a) > 1 else "") or QMessageBox.Ok)
QMessageBox.question = staticmethod(lambda *a, **k: questions.append(str(a[1]) if len(a) > 1 else "") or QMessageBox.Yes)

# -- fake release tarball ----------------------------------------------

payload = TMP / "payload" / "llama-b1"
payload.mkdir(parents=True)
binary = payload / "llama-server"
binary.write_text("#!/bin/sh\necho 'version: tab-test (commit cafebabe)'\n")
binary.chmod(0o755)

tarball = TMP / "llama-b1-bin-ubuntu-x64.tar.gz"
with tarfile.open(tarball, "w:gz") as bundle:
    bundle.add(payload, arcname="llama-b1")

root = TMP / "install-root"
root.mkdir()

cfg = Config(TMP / "config.json")
tab = RuntimeTab(cfg)
tab.root_edit.setText(str(root))
tab._on_root_changed()

asset = Asset(tag="b1", name=tarball.name, url=tarball.as_uri(), size=tarball.stat().st_size, backend="cpu")

# -- asset found enables download --------------------------------------

tab._on_asset_found(asset)
check("tab: asset label set", "b1" in tab.asset_label.text())
check("tab: download enabled", tab.download_button.isEnabled())

# -- download + install end to end -------------------------------------

tab._on_download()
installed = wait_until(lambda: bool(cfg.llama_server_path), timeout=30.0, process_events=app.processEvents)
check("tab: binary adopted", installed)
check("tab: binary exists", bool(cfg.llama_server_path) and Path(cfg.llama_server_path).is_file())
check("tab: archive cleaned up", not (root / "downloads" / tarball.name).exists())
check("tab: install dir used", (root / "releases").is_dir())
check("tab: question asked to adopt", any("Use this llama-server" in q for q in questions))
check("tab: not busy after install", tab._busy is False)
check("tab: progress hidden", not tab.progress_bar.isVisible())

# -- build hint flips when a checkout exists ---------------------------

source = root / "llama.cpp"
source.mkdir(parents=True)
(source / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n")
(source / ".git").mkdir()
tab._update_build_hint()
check("tab: hint shows rebuild", tab.build_button.text() == "Rebuild")
check("tab: update enabled with checkout", tab.update_button.isEnabled())

# A folder that is itself a llama.cpp git repo is detected and updatable.
repo_root = TMP / "existing-repo"
(repo_root / ".git").mkdir(parents=True)
(repo_root / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n")
tab.root_edit.setText(str(repo_root))
tab._on_root_changed()
check("tab: existing repo used directly", tab.build_button.text() == "Rebuild")
check("tab: existing repo updatable", tab.update_button.isEnabled())
check("tab: hint names the repo", str(repo_root) in tab.build_hint.text())

# Update with nothing new leaves the tab idle and does not build.
tab._on_up_to_date()
check("tab: up to date clears busy", tab._busy is False)
check("tab: up to date logged", "up to date" in tab.console.toPlainText())

# No checkout -> update disabled.
tab2 = RuntimeTab(Config(TMP / "config2.json"))
check("tab: update disabled without checkout", not tab2.update_button.isEnabled())

# -- missing build tools are reported, nothing starts ------------------

import llama_cp.ui.runtime_tab as rt  # noqa: E402

rt.check_tools = lambda backend: [Tool("git", None, "install git")]
warnings.clear()
tab._on_build()
check("tab: missing tools warned", bool(warnings))
check("tab: no build worker started", tab._command_worker is None)

# -- forget clears the adopted binary ----------------------------------

emitted: list[str] = []
tab.server_path_changed.connect(emitted.append)
cfg.llama_server_path = "/some/llama-server"
tab._forget_binary()
check("tab: forget clears config", cfg.llama_server_path == "")
check("tab: forget emits change", bool(emitted) and emitted[-1] == "")

finish()