"""Minimal GGUF header reader: just enough metadata to size a model in memory.

Reads the metadata block (never the tensors), stops as soon as the keys needed
for a memory estimate are found, and raises GgufError instead of guessing when
the file is truncated, not GGUF, or missing the required keys.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = 0x46554747  # "GGUF" little-endian
SUPPORTED_VERSIONS = (2, 3)
MAX_METADATA_ENTRIES = 100_000
# Context length is nice to have but optional in older files; after this many
# entries we stop waiting for it and finish with whatever we have.
CONTEXT_GRACE_ENTRIES = 64

# GGUF metadata value types -> (struct format, byte size). STRING and ARRAY are
# handled separately.
_SCALARS = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<B", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}
STRING_TYPE = 8
ARRAY_TYPE = 9

INTERESTING_SUFFIXES = (
    ".block_count",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".embedding_length",
    ".context_length",
)


class GgufError(Exception):
    """The file cannot be read as GGUF metadata."""


class _Reader:
    def __init__(self, handle) -> None:
        self._handle = handle

    def read(self, count: int) -> bytes:
        data = self._handle.read(count)
        if len(data) != count:
            raise GgufError("file is truncated")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        length = self.u64()
        if length > 64 * 1024 * 1024:
            raise GgufError(f"implausible string length: {length}")
        return self.read(length).decode("utf-8", errors="replace")

    def skip(self, count: int) -> None:
        self._handle.seek(count, 1)


def _read_value(reader: _Reader, value_type: int, keep: bool):
    if value_type == STRING_TYPE:
        text = reader.string()
        return text if keep else None
    if value_type == ARRAY_TYPE:
        element_type = reader.u32()
        count = reader.u64()
        if not keep:
            _skip_array(reader, element_type, count)
            return None
        if element_type == STRING_TYPE:
            return [reader.string() for _ in range(count)]
        if element_type == ARRAY_TYPE:
            raise GgufError("nested arrays are not valid GGUF")
        fmt, size = _SCALARS.get(element_type, (None, 0))
        if fmt is None:
            raise GgufError(f"unknown array element type: {element_type}")
        return [struct.unpack(fmt, reader.read(size))[0] for _ in range(count)]

    fmt, size = _SCALARS.get(value_type, (None, 0))
    if fmt is None:
        raise GgufError(f"unknown metadata value type: {value_type}")
    return struct.unpack(fmt, reader.read(size))[0]


def _skip_array(reader: _Reader, element_type: int, count: int) -> None:
    if element_type == STRING_TYPE:
        for _ in range(count):
            reader.skip(reader.u64())
        return
    if element_type == ARRAY_TYPE:
        raise GgufError("nested arrays are not valid GGUF")
    _, size = _SCALARS.get(element_type, (None, 0))
    if not size:
        raise GgufError(f"unknown array element type: {element_type}")
    reader.skip(size * count)


@dataclass(frozen=True)
class GgufInfo:
    path: Path
    file_size: int
    architecture: str
    block_count: int
    head_count: int | None
    kv_heads_per_layer: tuple[int, ...]
    key_length: int | None
    value_length: int | None
    embedding_length: int | None
    context_length: int | None

    @property
    def head_dim(self) -> int:
        if self.key_length:
            return self.key_length
        if self.head_count and self.embedding_length:
            return self.embedding_length // self.head_count
        raise GgufError(
            "cannot determine head dimension: neither "
            "<arch>.attention.key_length nor embedding_length/head_count is present"
        )

    @property
    def kv_heads_total(self) -> int:
        return sum(self.kv_heads_per_layer)


def read_gguf_info(path: str | Path) -> GgufInfo:
    """Parse the metadata block of a GGUF file. Raises GgufError on any problem."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise GgufError(f"cannot stat {path.name}: {exc}") from exc

    try:
        with path.open("rb") as handle:
            reader = _Reader(handle)
            magic = reader.u32()
            if magic != MAGIC:
                raise GgufError(f"{path.name} is not a GGUF file (bad magic)")
            version = reader.u32()
            if version not in SUPPORTED_VERSIONS:
                raise GgufError(f"unsupported GGUF version {version} in {path.name}")
            reader.u64()  # tensor count
            entry_count = reader.u64()

            values: dict[str, object] = {}
            for read_count in range(min(entry_count, MAX_METADATA_ENTRIES)):
                key = reader.string()
                value_type = reader.u32()
                keep = key == "general.architecture" or key.endswith(INTERESTING_SUFFIXES)
                value = _read_value(reader, value_type, keep)
                if keep:
                    values[key] = value
                if _has_everything_needed(values) and (
                    any(key.endswith(".context_length") for key in values)
                    or read_count >= CONTEXT_GRACE_ENTRIES
                ):
                    break
    except OSError as exc:
        raise GgufError(f"cannot read {path.name}: {exc}") from exc

    return _build_info(path, size, values)


def _has_everything_needed(values: dict[str, object]) -> bool:
    suffix_keys = {suffix for key in values for suffix in INTERESTING_SUFFIXES if key.endswith(suffix)}
    has_block = ".block_count" in suffix_keys
    # MHA models predate head_count_kv; llama.cpp falls back to head_count.
    has_kv = ".attention.head_count_kv" in suffix_keys or ".attention.head_count" in suffix_keys
    has_dim = ".attention.key_length" in suffix_keys or (
        ".attention.head_count" in suffix_keys and ".embedding_length" in suffix_keys
    )
    return has_block and has_kv and has_dim


def _build_info(path: Path, file_size: int, values: dict[str, object]) -> GgufInfo:
    architecture = str(values.get("general.architecture") or "")

    def pick(suffix: str):
        if architecture:
            value = values.get(f"{architecture}{suffix}")
            if value is not None:
                return value
        for key, value in values.items():
            if key.endswith(suffix):
                return value
        return None

    block_count = pick(".block_count")
    if not isinstance(block_count, int) or block_count <= 0:
        raise GgufError(f"{path.name}: missing or invalid block_count")

    head_count = pick(".attention.head_count")
    raw_kv = pick(".attention.head_count_kv")
    if raw_kv is None:
        # Pre-GQA files omit head_count_kv; llama.cpp defaults n_head_kv = n_head.
        raw_kv = head_count

    if isinstance(raw_kv, list):
        kv_per_layer = tuple(int(v) for v in raw_kv)
        if len(kv_per_layer) < block_count:
            # Some writers emit one entry per attention layer only; repeat the last.
            kv_per_layer = kv_per_layer + (kv_per_layer[-1],) * (block_count - len(kv_per_layer))
        else:
            kv_per_layer = kv_per_layer[:block_count]
    elif isinstance(raw_kv, int):
        kv_per_layer = (raw_kv,) * block_count
    else:
        raise GgufError(f"{path.name}: missing attention.head_count_kv")

    embedding_length = pick(".embedding_length")
    info = GgufInfo(
        path=path,
        file_size=file_size,
        architecture=architecture,
        block_count=block_count,
        head_count=head_count if isinstance(head_count, int) else None,
        kv_heads_per_layer=kv_per_layer,
        key_length=pick(".attention.key_length") if isinstance(pick(".attention.key_length"), int) else None,
        value_length=pick(".attention.value_length") if isinstance(pick(".attention.value_length"), int) else None,
        embedding_length=embedding_length if isinstance(embedding_length, int) else None,
        context_length=pick(".context_length") if isinstance(pick(".context_length"), int) else None,
    )
    # Fail here, not later in the UI, if the head dimension is unknowable.
    info.head_dim
    return info
