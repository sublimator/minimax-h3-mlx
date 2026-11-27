"""Sol-Attn as one fused Metal kernel (`mx.fast.metal_kernel`), built on MLX's own attention tiles.

The kernel is MLX's `steel_attention` (mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h, MIT; its
headers are inlined from the installed wheel, so the tiles are exactly the ones `mx.fast.scaled_dot_product_attention`
runs) with its key loop replaced by Sol-Attn's two kinds of key blocks, as in NVIDIA's `triton_ref` `_forward_ptr`:

1. **Approximated blocks**, in groups of 16 summary tokens: score `q_row . kc_j * scale`, the same online softmax,
   the probability times the block's value SUM `vc_j` into the output and times its length into the normaliser.
   Blocks the routing marks exact (and groups past the last block) are masked out.
2. **Exact blocks**: MLX's tile loop (16 keys at a time) over only the 64-row key blocks routed exact for this
   threadgroup's query rows. A threadgroup holds 32 query rows, inside one 64-row routing block, so the branch is
   uniform across it.

Head dimension 128 (H3's), bf16 in and out, float32 scores and accumulators (`WN = 1`, as MLX runs head dim 128).
Unlike the Triton kernel, probabilities are not rounded to bf16 before the value products (MLX's tiles keep them in
float32). Inputs keep H3's (batch, seq, heads, head_dim) layout: the loaders read rows at a stride of heads * 128.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

from . import sparse

BQ, BK, BD, WM = 32, 16, 128, 4
_PRELUDE = {  # already in every mx.fast.metal_kernel's source
    "mlx/backend/metal/kernels/utils.h", "mlx/backend/metal/kernels/bf16.h", "mlx/backend/metal/kernels/bf16_math.h",
    "mlx/backend/metal/kernels/complex.h", "mlx/backend/metal/kernels/defines.h", "mlx/backend/metal/kernels/logging.h",
}


@lru_cache(maxsize=1)
def steel_header() -> str:
    """MLX's steel attention headers, `#include`s inlined from the installed wheel (each file once, the custom-kernel
    prelude's files skipped). Ends in a newline: the generated kernel follows it directly."""
    root = Path(os.path.dirname(os.path.dirname(mx.__file__))) / "mlx" / "include"
    seen: set[str] = set()

    def inline(rel: str) -> str:
        if rel in seen or rel in _PRELUDE:
            return ""
        seen.add(rel)
        out = []
        for line in (root / rel).read_text().splitlines():
            m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
            out.append(inline(m.group(1)) if m else ("" if line.strip() == "#pragma once" else line))
        return "\n".join(out)

    return inline("mlx/backend/metal/kernels/steel/attn/attn.h") + "\n"


KERNEL_SOURCE = Path(__file__).with_name("kernels") / "sol_attn.metal"  # the kernel body, in Metal

_OPS = r"""
struct MaxOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return metal::max(x, y); } };
struct SumOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return x + y; } };
struct MulOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return x * y; } };
struct ExpSubOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return fast::exp2(x - y); } };
struct DivOp { template <typename U> METAL_FUNC static constexpr U apply(U x, U y) { return x / y; } };
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="h3mlx_sol_attn",
        input_names=["Q", "K", "V", "KC", "VC", "EX", "dims", "scale_in"],
        output_names=["O"],
        source=KERNEL_SOURCE.read_text(),
        header=steel_header() + "using namespace mlx::steel;\n" + _OPS,
    )


def sol_attn_fused(q: mx.array, k: mx.array, v: mx.array, *, scale: float | None = None, tau: float = 1.0,
                   thresh_type: str = "diag", sink_tokens: int = 0, sink_start: int | None = None,
                   exact: mx.array | None = None, first_query_row: int = 0, stats: dict | None = None) -> mx.array:
    """Sol-Attn on (B, T, H, 128) bf16 in one kernel launch (plus the routing, in MLX ops). `exact` overrides the
    routing; rows before `first_query_row`, rounded down to a 32-row tile, are not computed (zero), for a caller that
    overwrites them (the dense prefix). `stats`, if given, receives the exact-pair density over the computed query
    blocks (a host sync)."""
    b, t, h, d = q.shape
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must share the shape (batch, tokens, heads, 128)")
    if d != BD:
        raise ValueError(f"the fused kernel takes head dimension {BD}, not {d}")
    if first_query_row < 0:
        raise ValueError("first_query_row must be >= 0")
    if q.dtype != mx.bfloat16 or k.dtype != mx.bfloat16 or v.dtype != mx.bfloat16:
        raise TypeError("the fused kernel takes bf16 q, k and v")
    scale = d ** -0.5 if scale is None else float(scale)
    fn = sparse.threshold_fn(thresh_type)
    kc, vc = sparse.summarize_kv(k, v)
    if exact is None:
        threshold = fn(q, kc, scale=scale, tau=tau)
        exact = sparse.route(sparse.route_scores(q, kc, scale=scale), threshold,
                             sparse.sink_block_range(t, sink_start, sink_tokens))
    else:
        sparse.check_exact(exact, b, t, h)  # the kernel indexes it as (B, NQ, NK, H)
    nt = sparse.block_count(t)
    first = (int(first_query_row) // BQ) * BQ
    if stats is not None:  # None when every row is skipped (nothing computed, nothing to report)
        computed = exact[:, first // sparse.BLOCK:]
        stats["density"] = float(computed.astype(mx.float32).mean()) if first < t and computed.size else None
    dims = mx.array([t, h, nt, nt, first], dtype=mx.int32)
    tiles = (t + BQ - 1) // BQ
    (out,) = _kernel()(
        inputs=[q, k, v, kc, vc, exact.astype(mx.uint8), dims, mx.array([scale], dtype=mx.float32)],
        grid=(tiles * WM * 32, h, b),
        threadgroup=(WM * 32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
        init_value=0,
    )
    return out


__all__ = ["sol_attn_fused", "steel_header"]
