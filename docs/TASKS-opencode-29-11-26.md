Created: 29-11-26
agent: opencode/deepseek-v4.1-flash-free

# Tasks — llama-server Controller & GGUF Model Manager

Source spec: `base.md` (Build a native Linux desktop GUI in PySide6 — server controller + GGUF manager, **no chat interface**).

## Environment (verified 29-11-26)

| Item | Value |
| --- | --- |
| Project dir | `/home/archit/Code/llama.cpp-cp` (git repo, no commits yet) |
| Interpreter | `./venv/bin/python` — Python 3.12.3 |
| PySide6 | 6.12.0 |
| huggingface_hub | 2.5.0 |
| psutil | 7.2.2 |
| nvidia-ml-py | 13.615.71 (present in requirements, unused by spec) |
| llama-server | `/home/archit/Code/llama.cpp/build/bin/llama-server` |
| Config path | `~/.config/llama-manager/config.json` (does not exist yet) |

## Constraints

- No chat UI, no model inference proxying, no text generation features.
- Nothing blocking the Qt main thread: HF calls, downloads, and `llama-server` all run off-thread.
- Only files inside the approved scope get created/modified.

## Known spec deviation (must be handled, not silently ignored)

`WARNING: DEVIATION: installed huggingface_hub 2.5.0 removed the `direction` kwarg from `HfApi.list_models`.`
Call becomes `HfApi().list_models(search=q, filter="gguf", sort="downloads", limit=30)`. Sort order is already descending in v2.x.

## Tasks

Ordered by dependency. Each task is independently verifiable.

### T01 — Scaffold + config persistence — ✅ done 29-11-26
- `config.py`: JSON config at `~/.config/llama-manager/config.json`.
- Keys: `llama_server_path`, `models_dir`, `hf_token` (optional), `model_presets` (dict keyed by model path).
- Atomic write (temp file + `os.replace`), missing/corrupt file → defaults, no silent swallow (log + surface).
- **Done when:** fresh start creates defaults; corrupt JSON does not crash; preset round-trips.

### T02 — Server manager (QProcess wrapper) — ✅ done 29-11-26
- `server_manager.py`: start/stop `llama-server`, merged stdout/stderr streaming, status enum `Stopped | Starting | Running | Error`.
- Detect readiness from output lines (`server is listening on` / `HTTP server listening`) → `Running`.
- Terminate: `terminate()` → 3 s wait → `kill()`.
- Emit `log_line(str)`, `status_changed(str)`, `error(str)` signals.
- **Done when:** status transitions correct for good binary, missing binary, non-executable binary, and occupied port.

### T03 — HF workers (QThread) — ✅ done 29-11-26
- `hf_worker.py`: `SearchWorker` (repo search), `FilesWorker` (`model_info(files_metadata=True)` → `.gguf` only), `DownloadWorker` (`hf_hub_download` with `local_dir=models_dir`, progress + cancel).
- Progress via `tqdm`-free approach: poll/`dry_run` size or `hf_hub_download` callback if available; report bytes + speed.
- **Done when:** cancel stops work and leaves no partial UI lockup; failures emit a typed error signal, not a traceback to the GUI thread.

### T04 — Main window shell + status bar — ✅ done 29-11-26
- `ui/main_window.py`: `QMainWindow`, 3-tab `QTabWidget`, persistent bottom bar with live RAM (psutil) + server status badge.
- `closeEvent` → stop server, wait ≤3 s.
- `main.py`: app entry, dark stylesheet, signal wiring, `QApplication` cleanup.
- **Done when:** app launches with no server/model configured; RAM label ticks; closing with running server leaves no `llama-server` process.

### T05 — Local models tab — ✅ done 29-11-26
- `ui/local_tab.py`: binary + models-dir pickers, Refresh, recursive `.gguf` scan, `QTableWidget` (filename, size GB 2dp, quant via regex, delete w/ confirm).
- Right pane: all launch params from spec, per-model preset load/auto-save, live command preview, Start/Stop toggle, Open Web UI (enabled only when `Running`).
- Guards: Start disabled unless model selected and `os.access(path, os.X_OK)`.
- **Done when:** parameter edits persist per model; preview string matches actual argv; delete removes file and row.

### T06 — HF browser tab — ✅ done 29-11-26
- `ui/hf_tab.py`: search bar + repo table (ID, downloads, likes, last modified), repo click → file table (name, size GB, Download button), download bar with progress/speed/status.
- On completion: refresh local tab.
- **Done when:** search is non-blocking; download lands in `models_dir` and appears in local table after refresh.

### T07 — Logs tab — ✅ done 29-11-26
- `ui/logs_tab.py`: read-only dark monospace `QPlainTextEdit`, auto-scroll toggle, Clear, Copy.
- Consumes `ServerManager.log_line`; readiness transitions update badge.
- **Done when:** output appears live; auto-scroll off does not jump; Copy puts full buffer on clipboard.

### T08 — Edge-case pass + smoke test — ✅ done 29-11-26
- Error dialogs: non-executable binary, port in use, HF failure/rate limit.
- `docs/` verification notes: launch, start server against a real local `.gguf`, stop, close, confirm no orphan process.
- **Done when:** every listed failure path shows a clear message and leaves the app usable.

## Decisions (29-11-26)

1. GPU VRAM shown in status bar — `nvidia-ml-py` stays in use.
2. Preset key: absolute path (confirmed).
3. Delete: model file + sidecars in the same folder (`mmproj-*.gguf`, `.json/.txt/.model/.vocab`); the confirmation dialog lists every path. Other `.gguf` models are kept.
4. `hf_token`: settings field, wired into `HfApi` and `hf_hub_download`.

## Notes / deviations

`WARNING: DEVIATION: source filenames follow base.md exactly (`config.py`, `server_manager.py`, ...) and therefore carry no DD-MM-YY suffix. The date/agent convention is applied to docs and generated notes instead.`
`llama-server` readiness has no timeout: if it never prints a listener marker, status stays `Starting` while logs keep streaming. Left out deliberately (a slow load on spinning disks is not an error).
Context-size default is `4096`; the spec lists combo presets but no default.

## Defects found and fixed during T08 (real `llama-server`)

1. **Readiness marker missed on current llama.cpp.** Real output is `srv server_on_li: listening on http://…`, not `server is listening on`. The app sat at `Starting` while the server was serving requests. Markers widened to `listening on` / `http server listening`.
2. **False "port in use" after a previous run.** `port_is_free()` bound without `SO_REUSEADDR`, so a `TIME_WAIT` socket refused a perfectly usable port. Now sets `SO_REUSEADDR`, matching llama-server; a real listener still reports busy.
3. **Busy-port detection from output** now also matches llama.cpp's `couldn't bind HTTP server socket`.
4. **`mmproj-*.gguf` projectors** no longer appear as selectable models, but are still deleted with their model.

## Open questions (all resolved)

1. **VRAM display:** `nvidia-ml-py` is in `requirements.txt` but the spec only asks for system RAM. Show GPU VRAM in the status bar too, or leave it out?
2. **Preset key:** presets keyed by absolute model path (survives renames poorly) or by filename? Default proposal: absolute path.
3. **Delete scope:** delete only the `.gguf` file, or also any sibling files (e.g. `mmproj-*.gguf`)? Default proposal: file only.
4. **`hf_token`:** wire it into `HfApi`/`hf_hub_download` and a settings field, or config-only for now? Default proposal: settings field in Local tab top bar (hidden as a password field).

## Not in scope

- Packaging (AppImage/`.desktop`), i18n, auto-update, multi-server instances, model metadata inspection, benchmark harness.

## Feature added after the initial build: memory estimate (29-11-26)

Not in `base.md`. Requested as a follow-up. Decisions: panel in the Local Models right
pane (no 4th tab), `-ngl` scales the estimate, KV type has its own combo.

| Task | Files | State |
| --- | --- | --- |
| M01 — GGUF metadata reader, stdlib only, typed errors | `gguf_meta.py` | done |
| M02 — weights + KV + overhead estimate, verdict classifier | `memory_estimator.py` | done |
| M03 — live panel wired to model, context, `-ngl`, budget | `ui/memory_panel.py`, `ui/local_tab.py`, `ui/main_window.py` | done |
| M04 — committed tests | `tests/` | done |

`WARNING: DEVIATION: adds modules and a tests/ directory not named in base.md.`

## Feature added after the initial build: llama.cpp runtime manager (29-11-26)

Not in `base.md`. Requested as a follow-up: install or build `llama-server` from the
app instead of pointing at an existing binary. New 4th tab "llama.cpp".

| Task | Files | State |
| --- | --- | --- |
| R01 — release asset selection, safe extraction, build plans, download | `runtime_manager.py` | done |
| R02 — install/build/download QThread workers (cancel kills process group) | `runtime_workers.py` | done |
| R03 — runtime tab: backend autodetect, precompiled install, source build, adopt | `ui/runtime_tab.py`, `ui/main_window.py`, `ui/local_tab.py`, `config.py` | done |
| R04 — tests (pure logic + end-to-end file:// install) | `tests/test_runtime_manager.py`, `tests/test_runtime_tab.py` | done |

Notes:
- Backends: CPU, Vulkan, CUDA 12.8, CUDA 13.5, ROCm. Auto-detected from `nvidia-smi`
  (CUDA 13.2 → CUDA 12.8 build, since 13.5 is the minimum for the 13.5 asset).
- `runtime_root` config key defaults to `~/.local/share/llama-manager`.
- Archives are validated against path traversal and extracted with `filter="data"`
  (Python 3.12+) so symlinks cannot escape the install directory.
- `WARNING: DEVIATION: adds a 4th tab and two modules not named in base.md.`

## Feature planned: configuration profiles (29-11-26)

Not in `base.md`. Save named snapshots of the launch parameters, list them with a
live count, apply them to the selected model, and delete them.

Decisions:
1. A profile stores **params + model path**; applying it selects that model too (if it
   still exists) and loads its params.
2. The profiles table lives in the **right pane of the Local Models tab** (no new tab).
3. Saving an existing name **prompts to overwrite**.

| Task | Files | State |
| --- | --- | --- |
| P01 — `profiles` storage (list/save/get/delete/count, atomic, corrupt-safe) | `config.py` | done |
| P02 — profiles group: table (Profile / Model / params), count label, Save…/Apply/Delete | `ui/local_tab.py` | done |
| P03 — save dialog (name + overwrite prompt), apply, delete confirm, refresh count | `ui/local_tab.py` | done |
| P04 — tests: save/round-trip/apply/delete/count/duplicate-overwrite | `tests/test_profiles.py` | done |
| P05 — docs + README | `docs/`, `README.md` | done |

Notes:
- Profiles are independent of the auto-saved per-model presets; applying one overwrites
  the selected model's live params (and its preset on the next edit).
- Deleting a profile is irreversible → confirmation dialog.
- `WARNING: DEVIATION: adds a `profiles` config key and UI not named in base.md.`

## Change: source build folder (29-11-26)

`source_dir()` now returns `<install folder>/llama.cpp` instead of
`<install folder>/source/llama.cpp` — the extra `source` level is gone. Tests and the
runtime tab build hint were updated to match.

## Change: explicit Update for source builds (29-11-26)

The source box now has **Update** (enabled once a checkout exists) beside
**Rebuild**. Update runs `git fetch`, checks `HEAD..origin/master` with
`commits_behind()`, and only resets + rebuilds when there are new commits; otherwise it
logs "Already up to date". New `UpdateWorker` in `runtime_workers.py`; `commits_behind()`
in `runtime_manager.py`; covered by real-git tests.
