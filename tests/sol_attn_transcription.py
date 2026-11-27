"""A line-by-line PyTorch transcription of NVIDIA's Triton Sol-Attn (NVlabs/Sana `9bfca5c4`,
`techniques/sparse_backends/sol_attn/triton_ref/`), for tests on machines without an NVIDIA GPU.

It keeps the kernel's structure on purpose, so it is a second, independent formulation next to `h3mlx.sparse`'s dense
masks: `_forward_ptr`'s loop over groups of 32 key blocks (approximate blocks first, folded into the online softmax as
one weighted token each, then the exact blocks one by one), base-2 exponentials, float32 accumulators, and the bf16
rounding of probabilities before each value product. The summaries and thresholds follow `preprocess.py`'s kernels.
The fixtures made on a GPU with the real kernel (`scripts/sol_attn_fixtures.py`) remain the ground truth; this file
is only as right as its reading of the source.
"""

from __future__ import annotations

import math

import torch

BLOCK = 64
GROUP = 32
LOG2E = 1.4426950408889634


def reduce_kv(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`_reduce_kv_kernel`: kc = block sum / block length, vc = block sum; both stored bf16. (B, NT, H, D) each."""
    b, t, h, d = k.shape
    blocks = math.ceil(t / BLOCK)
    kc = torch.zeros((b, blocks, h, d), dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    for n in range(blocks):
        rows = slice(n * BLOCK, min((n + 1) * BLOCK, t))
        length = float(min(BLOCK, t - n * BLOCK))
        kc[:, n] = (k[:, rows].float().sum(1) / length).to(torch.bfloat16)
        vc[:, n] = v[:, rows].float().sum(1).to(torch.bfloat16)
    return kc, vc


def q_centroids(q: torch.Tensor) -> torch.Tensor:
    """`_diag_threshold_kernel` / `_pool_query_kernel`'s centroid: block sum in float32 / block length."""
    b, t, h, d = q.shape
    blocks = math.ceil(t / BLOCK)
    out = torch.zeros((b, blocks, h, d), dtype=torch.float32)
    for n in range(blocks):
        rows = slice(n * BLOCK, min((n + 1) * BLOCK, t))
        out[:, n] = q[:, rows].float().sum(1) / float(min(BLOCK, t - n * BLOCK))
    return out


def diag_threshold(q, kc, *, scale, tau) -> torch.Tensor:
    """`_reduce_kc_stats_kernel` then `_diag_threshold_kernel`. (B, NT, H) float32."""
    values = kc.float()
    count = float(kc.shape[1])
    mean_kc = values.sum(1) / count  # (B, H, D)
    var_kc = torch.clamp(values.square().sum(1) / count - mean_kc * mean_kc, min=0.0)
    qc = q_centroids(q)
    log2_scale = scale * LOG2E
    mean = (qc * mean_kc[:, None]).sum(-1) * log2_scale
    variance = (qc * qc * var_kc[:, None]).sum(-1) * (log2_scale * log2_scale)
    return mean + tau * torch.sqrt(torch.clamp(variance, min=0.0) + 1.0e-6)


def exact_threshold(q, kc, *, scale, tau) -> torch.Tensor:
    """`_compute_exact_threshold`: kc_mean in float32, the second moment via a bf16 matmul and an in-place bf16
    divide, the pooled query stored bf16, then `_exact_fused_threshold_kernel`. (B, NT, H) float32."""
    blocks = kc.shape[1]
    kc_bh = kc.permute(0, 2, 1, 3)  # (B, H, NT, D) bf16
    mean_kc = kc_bh.mean(dim=2, dtype=torch.float32)
    second = torch.matmul(kc_bh.transpose(-1, -2), kc_bh)  # bf16 out
    second.div_(blocks)
    qbar = q_centroids(q).to(torch.bfloat16).float()  # (B, NT, H, D)
    raw_mean = (qbar * mean_kc[:, None]).sum(-1)
    projected = torch.einsum("bnhd,bhde->bnhe", qbar, second.float())
    raw_second = (projected * qbar).sum(-1)
    log2_scale = scale * LOG2E
    variance = torch.clamp(raw_second - raw_mean * raw_mean, min=0.0) * (log2_scale * log2_scale)
    return raw_mean * log2_scale + tau * torch.sqrt(variance + 1.0e-6)


def sink_block_range(tokens, sink_start, sink_tokens):
    """`interface._sink_block_range`, verbatim."""
    blocks = (tokens + BLOCK - 1) // BLOCK
    if not sink_tokens:
        return blocks, blocks
    start = tokens - sink_tokens if sink_start is None else sink_start
    return start // BLOCK, (start + sink_tokens + BLOCK - 1) // BLOCK


def forward(q, k, v, *, scale=None, tau=1.0, thresh_type="diag", sink_tokens=0, sink_start=None):
    """`sol_attn` through `_forward_ptr`, one (batch, head, query block) program at a time. Returns (out bf16 BTHD,
    exact (B, NQ, NK, H) bool as the kernel decided it)."""
    b_, t, h_, d = q.shape
    scale = d ** -0.5 if scale is None else float(scale)
    nt = math.ceil(t / BLOCK)
    kc, vc = reduce_kv(k, v)
    threshold = (exact_threshold if thresh_type == "exact" else diag_threshold)(q, kc, scale=scale, tau=tau)
    sink0, sink1 = sink_block_range(t, sink_start, sink_tokens)
    has_sink = sink_tokens > 0
    scale_log2 = scale * LOG2E
    out = torch.zeros_like(q)
    decided = torch.zeros((b_, nt, nt, h_), dtype=torch.bool)
    group_offsets = torch.arange(GROUP)
    token_offsets = torch.arange(BLOCK)

    def rows(x, b, h, start):
        """A 64-row block of x[b, :, h], rows past T zero (the masked load's other=0.0)."""
        block = torch.zeros((BLOCK, d), dtype=x.dtype)
        n = min(BLOCK, t - start)
        block[:n] = x[b, start:start + n, h]
        return block

    for b in range(b_):
        for h in range(h_):
            for qb in range(nt):
                qblk = rows(q, b, h, qb * BLOCK).float()
                q_len = float(min(BLOCK, t - qb * BLOCK))
                output = torch.zeros((BLOCK, d), dtype=torch.float32)
                row_sum = torch.zeros(BLOCK, dtype=torch.float32)
                row_max = torch.full((BLOCK,), -float("inf"))
                route_threshold = threshold[b, qb, h]
                for group_start in range(0, nt, GROUP):
                    idx = group_start + group_offsets
                    valid = idx < nt
                    kc_g = torch.zeros((GROUP, d), dtype=torch.bfloat16)
                    vc_g = torch.zeros((GROUP, d), dtype=torch.bfloat16)
                    n_valid = int(valid.sum())
                    kc_g[:n_valid] = kc[b, group_start:group_start + n_valid, h]
                    vc_g[:n_valid] = vc[b, group_start:group_start + n_valid, h]
                    scores = (qblk @ kc_g.float().T) * scale_log2  # (64, 32)
                    exact = (scores.sum(0) / q_len > route_threshold) | ((qb - idx).abs() <= 1)
                    if has_sink:
                        exact = exact | ((idx >= sink0) & (idx < sink1))
                    exact = exact & valid
                    decided[b, qb, idx[valid], h] = exact[valid]

                    approximate = valid & ~exact
                    has_approximate = bool(approximate.any())
                    approximate_scores = torch.where(approximate[None, :], scores, torch.tensor(-float("inf")))
                    safe = approximate_scores if has_approximate else torch.zeros_like(scores)
                    new_max = torch.maximum(row_max, safe.max(1).values) if has_approximate else row_max
                    alpha = torch.exp2(row_max - new_max) if has_approximate else torch.ones(BLOCK)
                    probability = torch.exp2(safe - (new_max if has_approximate else torch.zeros(BLOCK))[:, None])
                    probability = torch.where(approximate[None, :] & has_approximate, probability,
                                              torch.zeros_like(probability))
                    output = output * alpha[:, None] + probability.to(torch.bfloat16).float() @ vc_g.float()
                    lengths = torch.clamp(t - idx * BLOCK, min=0, max=BLOCK).float()
                    row_sum = row_sum * alpha + (probability * lengths[None, :]).sum(1)
                    row_max = new_max

                    for offset in torch.nonzero(exact).flatten().tolist():  # ascending, as tl.min picks them
                        kv_start = (group_start + offset) * BLOCK
                        kv_valid = (kv_start + token_offsets) < t
                        kblk = rows(k, b, h, kv_start).float()
                        vblk = rows(v, b, h, kv_start)
                        es = (qblk @ kblk.T) * scale_log2
                        es = es + torch.where(kv_valid[None, :], 0.0, -float("inf"))
                        new_max = torch.maximum(row_max, es.max(1).values)
                        alpha = torch.exp2(row_max - new_max)
                        ep = torch.exp2(es - new_max[:, None])
                        row_sum = row_sum * alpha + ep.sum(1)
                        output = output * alpha[:, None] + ep.to(torch.bfloat16).float() @ vblk.float()
                        row_max = new_max
                n = min(BLOCK, t - qb * BLOCK)
                out[b, qb * BLOCK:qb * BLOCK + n, h] = (output / row_sum[:, None]).to(torch.bfloat16)[:n]
    return out, decided
