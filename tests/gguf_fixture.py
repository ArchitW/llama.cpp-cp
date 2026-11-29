"""Synthetic GGUF files for tests: metadata only, no tensors."""

from __future__ import annotations

import struct
from pathlib import Path

MAGIC = b"GGUF"

TYPE_UINT32 = 4
TYPE_STRING = 8
TYPE_ARRAY = 9


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _uint32(value: int) -> bytes:
    return struct.pack("<I", value)


def _array_u32(values: list[int]) -> bytes:
    return struct.pack("<IQ", TYPE_UINT32, len(values)) + b"".join(struct.pack("<I", v) for v in values)


def _entry(key: str, value_type: int, payload: bytes) -> bytes:
    return _string(key) + struct.pack("<I", value_type) + payload


def gguf_bytes(
    *,
    architecture: str = "llama",
    block_count: int | None = 48,
    head_count: int | None = 32,
    kv_heads: int | list[int] | None = 8,
    key_length: int | None = 128,
    embedding_length: int | None = 4096,
    context_length: int | None = 131072,
    version: int = 3,
    trailing: bytes = b"",
) -> bytes:
    entries: list[bytes] = [_entry("general.architecture", TYPE_STRING, _string(architecture))]
    if block_count is not None:
        entries.append(_entry(f"{architecture}.block_count", TYPE_UINT32, _uint32(block_count)))
    if head_count is not None:
        entries.append(_entry(f"{architecture}.attention.head_count", TYPE_UINT32, _uint32(head_count)))
    if kv_heads is not None:
        if isinstance(kv_heads, list):
            entries.append(
                _entry(f"{architecture}.attention.head_count_kv", TYPE_ARRAY, _array_u32(kv_heads))
            )
        else:
            entries.append(
                _entry(f"{architecture}.attention.head_count_kv", TYPE_UINT32, _uint32(kv_heads))
            )
    if key_length is not None:
        entries.append(_entry(f"{architecture}.attention.key_length", TYPE_UINT32, _uint32(key_length)))
    if embedding_length is not None:
        entries.append(_entry(f"{architecture}.embedding_length", TYPE_UINT32, _uint32(embedding_length)))
    if context_length is not None:
        entries.append(_entry(f"{architecture}.context_length", TYPE_UINT32, _uint32(context_length)))

    header = MAGIC + struct.pack("<IQQ", version, 0, len(entries))
    return header + b"".join(entries) + trailing


def write_gguf(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.write_bytes(gguf_bytes(**kwargs))
    return path
