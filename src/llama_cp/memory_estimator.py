"""Memory estimate for a GGUF model at a given context length.

Weights come from the real file size (not params x bits-per-weight), the KV
cache from GGUF metadata (per-layer KV head counts), and overhead from two
fixed constants. Everything is GiB.
"""

from __future__ import annotations

from dataclasses import dataclass

from llama_cp.gguf_meta import GgufInfo

GIB = 1024 ** 3

# Bytes per cached element. f16 is exact; the quantized block formats carry
# their scale/min inline (q8_0: 34 bytes per 32 values, q4_0: 18 per 32).
KV_BYTES_PER_ELEMENT = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

CUDA_CONTEXT_GIB = 0.75
COMPUTE_BUFFERS_GIB = 1.0

FITS_FRACTION = 0.97
RAM_FRACTION = 0.9

VERDICTS = ("fits", "tight", "partial", "oom", "cpu")


@dataclass(frozen=True)
class MemoryEstimate:
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    gpu_fraction: float
    total_gib: float
    cpu_gib: float
    context_len: int
    kv_type: str


def kv_cache_bytes(info: GgufInfo, context_len: int, kv_type: str = "f16") -> int:
    """Bytes for K and V across all layers: 2 * sum(kv_heads) * head_dim * ctx."""
    if context_len <= 0:
        raise ValueError("context_len must be positive")
    try:
        bytes_per_element = KV_BYTES_PER_ELEMENT[kv_type]
    except KeyError:
        raise ValueError(f"unknown KV cache type: {kv_type}") from None
    elements = 2 * info.kv_heads_total * info.head_dim * context_len
    return int(elements * bytes_per_element)


def estimate_memory(
    info: GgufInfo,
    context_len: int,
    kv_type: str = "f16",
    gpu_layers: int | None = None,
) -> MemoryEstimate:
    """Estimate VRAM use. `gpu_layers=None` means all layers on the GPU."""
    if info.block_count <= 0:
        raise ValueError("model reports no layers")

    weights_gib = info.file_size / GIB
    kv_gib = kv_cache_bytes(info, context_len, kv_type) / GIB
    overhead_gib = CUDA_CONTEXT_GIB + COMPUTE_BUFFERS_GIB

    if gpu_layers is None or gpu_layers >= info.block_count:
        fraction = 1.0
    else:
        fraction = max(0, gpu_layers) / info.block_count

    return MemoryEstimate(
        weights_gib=weights_gib,
        kv_gib=kv_gib,
        overhead_gib=overhead_gib,
        gpu_fraction=fraction,
        total_gib=(weights_gib + kv_gib) * fraction + overhead_gib,
        cpu_gib=(weights_gib + kv_gib) * (1.0 - fraction),
        context_len=context_len,
        kv_type=kv_type,
    )


def classify(estimate: MemoryEstimate, vram_gib: float, ram_available_gib: float) -> str:
    """One of: fits, tight, partial, oom, cpu."""
    if vram_gib <= 0 or estimate.gpu_fraction == 0:
        return "cpu"
    if estimate.total_gib <= FITS_FRACTION * vram_gib:
        return "fits"
    if estimate.total_gib <= vram_gib:
        return "tight"
    if estimate.total_gib <= vram_gib + RAM_FRACTION * ram_available_gib:
        return "partial"
    return "oom"
