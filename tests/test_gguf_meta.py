"""GGUF metadata reader: happy path, fallbacks, and malformed files."""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llama_cp.gguf_meta import GgufError, read_gguf_info  # noqa: E402
from gguf_fixture import TYPE_ARRAY, _entry, gguf_bytes, write_gguf  # noqa: E402
from harness import check, finish  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="gguf-"))

# ---------- scalar KV heads ----------
info = read_gguf_info(write_gguf(tmp / "scalar.gguf"))
check("gguf: architecture", info.architecture == "llama", info.architecture)
check("gguf: block_count", info.block_count == 48, info.block_count)
check("gguf: kv heads repeated per layer", info.kv_heads_per_layer == (8,) * 48)
check("gguf: head_dim from key_length", info.head_dim == 128, info.head_dim)
check("gguf: context length", info.context_length == 131072, info.context_length)
check("gguf: file size recorded", info.file_size == (tmp / "scalar.gguf").stat().st_size)

# ---------- per-layer array ----------
per_layer = [8] * 24 + [4] * 24
info = read_gguf_info(write_gguf(tmp / "array.gguf", kv_heads=per_layer))
check("gguf: array kv heads preserved", info.kv_heads_per_layer == tuple(per_layer))
check("gguf: array kv heads total", info.kv_heads_total == sum(per_layer), info.kv_heads_total)

info = read_gguf_info(write_gguf(tmp / "short-array.gguf", block_count=6, kv_heads=[8, 8, 4]))
check("gguf: short array padded", info.kv_heads_per_layer == (8, 8, 4, 4, 4, 4), info.kv_heads_per_layer)

# ---------- pre-GQA models: no head_count_kv ----------
info = read_gguf_info(write_gguf(tmp / "mha.gguf", kv_heads=None, head_count=6,
                                 key_length=None, embedding_length=288))
check("gguf: kv heads fall back to head_count", info.kv_heads_per_layer == (6,) * 48,
      info.kv_heads_per_layer[:3])
check("gguf: mha head_dim", info.head_dim == 48, info.head_dim)

# ---------- head_dim fallback ----------
info = read_gguf_info(write_gguf(tmp / "fallback.gguf", key_length=None, head_count=32, embedding_length=4096))
check("gguf: head_dim from embedding/head_count", info.head_dim == 128, info.head_dim)


def expect_error(name: str, data: bytes) -> None:
    path = tmp / f"{name}.gguf"
    path.write_bytes(data)
    try:
        read_gguf_info(path)
    except GgufError:
        check(f"gguf: {name} raises", True)
    else:
        check(f"gguf: {name} raises", False, "no error")


expect_error("not-gguf", b"NOPE" + b"\x00" * 32)
expect_error("bad-version", b"GGUF" + (1).to_bytes(4, "little") + b"\x00" * 16)
expect_error("truncated", gguf_bytes()[:20])
expect_error("no-kv-heads-or-head-count", gguf_bytes(kv_heads=None, head_count=None))
expect_error("no-block-count", gguf_bytes(block_count=None))
expect_error("no-head-dim", gguf_bytes(key_length=None, head_count=None, embedding_length=None))

try:
    read_gguf_info(tmp / "does-not-exist.gguf")
except GgufError:
    check("gguf: missing file raises", True)
else:
    check("gguf: missing file raises", False, "no error")

# ---------- early exit: unrelated trailing metadata is never walked ----------
# The extra entry declares a billion-element array. If the reader walked it,
# it would raise "file is truncated"; stopping early must avoid that.
extra = _entry("tokenizer.ggml.tokens", TYPE_ARRAY, struct.pack("<IQ", 8, 10 ** 9))
base = gguf_bytes()
header_len = 4 + 4 + 8 + 8
count = struct.unpack("<Q", base[header_len - 8:header_len])[0]
path = tmp / "early-exit.gguf"
path.write_bytes(base[: header_len - 8] + struct.pack("<Q", count + 1) + base[header_len:] + extra)
info = read_gguf_info(path)
check("gguf: stops before unrelated metadata", info.block_count == 48, info.block_count)

finish()
