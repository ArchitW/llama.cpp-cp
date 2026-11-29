"""Local tab: llama-server path accepts a parent folder and locates the binary."""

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
from llama_cp.server_manager import ServerManager  # noqa: E402
from llama_cp.ui.local_tab import LocalTab  # noqa: E402

app = QApplication.instance() or QApplication([])
TMP = Path(tempfile.mkdtemp(prefix="local-"))

# A realistic layout: <root>/build/bin/llama-server
binary = TMP / "build" / "bin" / "llama-server"
binary.parent.mkdir(parents=True)
binary.write_text("#!/bin/sh\necho 'version: local-test'\n")
binary.chmod(0o755)

empty = TMP / "empty"
empty.mkdir()

cfg = Config(TMP / "config.json")
tab = LocalTab(cfg, ServerManager())

# -- resolution ---------------------------------------------------------

check("resolve: parent folder", tab._resolve_binary(str(TMP)) == str(binary))
check("resolve: nested folder", tab._resolve_binary(str(TMP / "build")) == str(binary))
check("resolve: direct file", tab._resolve_binary(str(binary)) == str(binary))
check("resolve: empty -> None", tab._resolve_binary("") is None)
check("resolve: folder without binary -> None", tab._resolve_binary(str(empty)) is None)
check("resolve: missing path -> None", tab._resolve_binary(str(TMP / "nope")) is None)

# -- committing a folder normalises to the binary ----------------------

tab.binary_edit.setText(str(TMP))
tab._on_binary_changed()
check("commit: config holds binary", cfg.llama_server_path == str(binary))
check("commit: field normalised", tab.binary_edit.text() == str(binary))

# -- a folder with no binary leaves config empty -----------------------

tab.binary_edit.setText(str(empty))
tab._on_binary_changed()
check("commit: no binary -> config empty", cfg.llama_server_path == "")

finish()