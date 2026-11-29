"""Estimator arithmetic against hand-computed values."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llama_cp.gguf_meta import GgufInfo  # noqa: E402
from harness import check, finish  # noqa: E402
from llama_cp.memory_estimator import (  # noqa: E402
    COMPUTE_BUFFERS_GIB,
    CUDA_CONTEXT_GIB,
    FITS_FRACTION,
    RAM_FRACTION,
    classify,
    estimate_memory,
    kv_cache_bytes,
)

GIB = 1024 ** 3


def info(block_count=48, kv_heads=8, head_dim=128, file_gib=16.61, context_length=131072):
    kv = (kv_heads,) * block_count if isinstance(kv_heads, int) else tuple(kv_heads)
    return GgufInfo(
        path=Path("/tmp/synthetic.gguf"),
        file_size=int(file_gib * GIB),
        architecture="llama",
        block_count=block_count,
        head_count=32,
        kv_heads_per_layer=kv,
        key_length=head_dim,
        value_length=head_dim,
        embedding_length=4096,
        context_length=context_length,
    )


# ---------- KV cache ----------
model = info()
expected = 2 * 48 * 8 * 128 * 1_000_000 * 2  # K+V, layers, kv heads, head_dim, ctx, f16
check("kv: f16 bytes match formula", kv_cache_bytes(model, 1_000_000, "f16") == expected,
      kv_cache_bytes(model, 1_000_000, "f16"))
check("kv: 1M ctx f16 ~183 GiB", abs(kv_cache_bytes(model, 1_000_000, "f16") / GIB - 183.1) < 0.1,
      kv_cache_bytes(model, 1_000_000, "f16") / GIB)

q8 = kv_cache_bytes(model, 1_000_000, "q8_0")
q4 = kv_cache_bytes(model, 1_000_000, "q4_0")
check("kv: q8_0 is 34/64 of f16", abs(q8 / expected - 34 / 64) < 1e-9, q8 / expected)
check("kv: q4_0 is 18/64 of f16", abs(q4 / expected - 18 / 64) < 1e-9, q4 / expected)

# per-layer KV head counts are summed, not multiplied
split = info(kv_heads=[8] * 24 + [4] * 24)
check("kv: per-layer sum used",
      kv_cache_bytes(split, 1000, "f16") == 2 * (8 * 24 + 4 * 24) * 128 * 1000 * 2,
      kv_cache_bytes(split, 1000, "f16"))

# ---------- total ----------
estimate = estimate_memory(model, 1_000_000, "f16")
check("estimate: weights = file size", abs(estimate.weights_gib - 16.61) < 1e-9, estimate.weights_gib)
check("estimate: overhead constant", abs(estimate.overhead_gib - (CUDA_CONTEXT_GIB + COMPUTE_BUFFERS_GIB)) < 1e-9)
check("estimate: total ~201 GiB", abs(estimate.total_gib - (16.61 + 183.1 + 1.75)) < 0.2, estimate.total_gib)
check("estimate: full offload fraction", estimate.gpu_fraction == 1.0 and estimate.cpu_gib == 0.0)

half = estimate_memory(model, 1_000_000, "f16", gpu_layers=24)
check("estimate: half offload fraction", abs(half.gpu_fraction - 0.5) < 1e-9, half.gpu_fraction)
check("estimate: half offload total", abs(half.total_gib - ((16.61 + 183.1) / 2 + 1.75)) < 0.2, half.total_gib)
check("estimate: half offload cpu share", abs(half.cpu_gib - (16.61 + 183.1) / 2) < 0.2, half.cpu_gib)

zero = estimate_memory(model, 4096, "f16", gpu_layers=0)
check("estimate: zero layers -> overhead only", abs(zero.total_gib - 1.75) < 1e-9, zero.total_gib)

# ---------- classification ----------
small = estimate_memory(model, 2048, "f16")  # tiny KV, weights dominate
check("class: fits within 97%", classify(small, 24.0, 32.0) == "fits",
      (small.total_gib, 24.0))
# Land between the 97% and 100% thresholds: total = 98% of a 24 GiB card.
reference = estimate_memory(info(file_gib=20.0), 2048)
target_total = 0.98 * 24.0
file_needed = 20.0 + (target_total - reference.total_gib)
between = estimate_memory(info(file_gib=file_needed), 2048)
check("class: tight between 97% and 100%",
      classify(between, 24.0, 32.0) == "tight",
      (between.total_gib, 24.0 * FITS_FRACTION, 24.0))
over = estimate_memory(info(file_gib=30.0), 2048)
check("class: partial when RAM can absorb",
      classify(over, 24.0, 32.0) == "partial", over.total_gib)
check("class: oom beyond VRAM + 90% RAM",
      classify(over, 24.0, 2.0) == "oom", over.total_gib)
check("class: cpu with no GPU", classify(small, 0.0, 32.0) == "cpu")
check("class: cpu with zero layers", classify(zero, 24.0, 32.0) == "cpu")
check("class: ram fraction constant", RAM_FRACTION == 0.9)

# ---------- validation ----------
for name, call in (
    ("bad kv type", lambda: kv_cache_bytes(model, 1024, "bf16")),
    ("zero context", lambda: kv_cache_bytes(model, 0, "f16")),
    ("negative context", lambda: estimate_memory(model, -1, "f16")),
):
    try:
        call()
    except ValueError:
        check(f"estimate: {name} raises", True)
    else:
        check(f"estimate: {name} raises", False, "no error")

finish()
