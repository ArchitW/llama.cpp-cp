Created: 29-11-26
agent: opencode/deepseek-v4.1-flash-free

# Verification — llama-manager (29-11-26)

All runs used `./venv/bin/python` (PySide6 6.12.0, huggingface_hub 2.5.0, psutil 7.2.2)
and `QT_QPA_PLATFORM=offscreen`. Scripts live outside the repo in `/tmp/opencode/`.

| Suite | Scope | Result |
| --- | --- | --- |
| `test_t01_t02.py` | config persistence, server lifecycle | 29/29 pass |
| `test_t03.py` | HF search, file listing, download, cancel hook, error mapping | 17/17 pass (live network) |
| `test_ui.py` | shell, model scan, presets, preview, start/stop, delete, close | 43/43 pass |
| `test_hf_tab.py` | HF tab wiring, download → local refresh, token, failures | 20/20 pass (live network) |
| `test_e2e.py` | real `llama-server` + real 19 MB GGUF from `ggml-org/tiny-llamas` | 13/13 pass, twice back-to-back |
| `tests/test_gguf_meta.py` | GGUF reader: scalar/array KV heads, MHA fallback, malformed files | 19/19 pass (committed) |
| `tests/test_memory_estimator.py` | KV arithmetic, offload scaling, verdict thresholds | 23/23 pass (committed) |
| `tests/test_memory_panel.py` | panel wiring: context, KV type, budget, corrupt file | 17/17 pass (committed) |

## End-to-end evidence

```
preview: /home/archit/Code/llama.cpp/build/bin/llama-server -m <tmp>/stories15M-q4_0.gguf
         -ngl 0 -c 2048 -b 256 -t 12 --host 127.0.0.1 --port 18211 -fa on
server reaches Running   (0.4 s)
/health responds         {"status":"ok"}
stops cleanly            Stopped
no orphan llama-server   (checked via psutil cmdline scan)
```

## Failure paths exercised

- Missing binary, non-executable binary, occupied port, `TIME_WAIT` port, crash exit code 3 → `Error`.
- HF 404 → "Not found on Hugging Face (404)…"; 429 → rate-limit message; no network → `LocalEntryNotFoundError` message.
- Download with empty models directory → refused before any transfer.
- Invalid extra flags (`--foo "unclosed`) → Start disabled, preview explains why.
- Delete while that model is running → refused.
- Close window with a running server → `terminate()` → ≤3 s → process gone.

## Estimator cross-check against llama.cpp (29-11-26)

`stories15M-q4_0.gguf` — 6 blocks, no `attention.head_count_kv` (MHA), head_dim 48:

```
our estimate  @128 ctx, f16 : 0.84 MiB per K/V  -> 1.69 MiB total
llama-server  @128 ctx, f16 : K (f16): 0.84 MiB, V (f16): 0.84 MiB  (1.69 MiB)
```

This also confirmed the MHA fallback: the file has `attention.head_count = 6` and no
`head_count_kv`, and llama.cpp allocates 6 KV heads, matching our fallback.

## Known limitations (accepted, not fixed)

- No readiness timeout: a server that never prints a listener line stays `Starting` while logs stream.
- Cancel aborts at the next chunk boundary; the `.incomplete` file stays for resume.
- `pynvml` telemetry assumes GPU 0 and hides the VRAM label when NVML is unavailable.
