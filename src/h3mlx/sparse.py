"""Sol-Attn sparse attention in MLX: the reference ops, one function per step of NVIDIA's kernel.

Sol-Attn (Li et al., 2026, arXiv 2607.24027) is the training-free block-sparse attention NVIDIA released in NVlabs/Sana
`techniques/sparse_backends` (Apache-2.0) and the one HyperFlow pairs with H3. Every function here names the upstream
code it mirrors, at the pin HyperFlow installs (`9bfca5c4`): `sol_attn/triton_ref/preprocess.py` (the summaries and
thresholds), `sol_attn/triton_ref/fwd.py` (`_forward_ptr`, the attention) and `sol_attn/interface.py` (the sink).

The method, per (batch, head), on 64-row blocks (the last one ragged):

- **Summaries.** Each key block's mean `kc` and each value block's sum `vc`, both stored in bf16.
- **Threshold** per query block: `mean + tau * std` of the routing score over key blocks, in closed form from the key
  summaries' mean and (diagonal or full) covariance: `diag` is the release default and the H3 recipe.
- **Routing.** A key block is attended exactly when the query block's mean score against its summary,
  `mean_rows(q_row . kc) * scale * log2(e)`, is above the threshold, when it is a neighbour (|i - j| <= 1), or when it
  overlaps the sink (a contiguous key range every query attends exactly, rounded outward to whole blocks).
- **Attention.** One softmax per query row over the exact blocks' keys plus, for every other block, one token: key
  `kc`, value `vc / length`, weighted by the block's length.

`sol_attn_reference` computes that exactly in float32 with dense masks: O(T^2) memory, a test oracle and the
numerical reference for a fused kernel, not the fast path. Inputs and outputs use H3's (batch, seq, heads, head_dim)
layout, which is the kernel's BTHD.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

BLOCK = 64
LOG2E = 1.4426950408889634  # the kernel's constant for log2(e)


def block_count(tokens: int) -> int:
    return (tokens + BLOCK - 1) // BLOCK


def block_lengths(tokens: int) -> mx.array:
    """(NT,) float32: 64 for every block but the last, which holds what is left."""
    if tokens <= 0:
        raise ValueError("Sol-Attn needs at least one token")
    blocks = block_count(tokens)
    tail = tokens - (blocks - 1) * BLOCK
    return mx.concatenate([mx.full((blocks - 1,), float(BLOCK)), mx.array([float(tail)])])


def _blocked(x: mx.array) -> mx.array:
    """(B, T, H, D) -> (B, NT, 64, H, D) float32, the missing rows of the last block zero (the kernel's masked load
    with other=0.0)."""
    b, t, h, d = x.shape
    blocks = block_count(t)
    x = x.astype(mx.float32)
    if blocks * BLOCK != t:
        x = mx.pad(x, ((0, 0), (0, blocks * BLOCK - t), (0, 0), (0, 0)))
    return x.reshape(b, blocks, BLOCK, h, d)


def block_means(x: mx.array) -> mx.array:
    """(B, T, H, D) -> (B, NT, H, D) float32: each block's sum over its real rows, divided by their count."""
    lengths = block_lengths(x.shape[1])
    return _blocked(x).sum(axis=2) / lengths[None, :, None, None]


def summarize_kv(k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
    """`_reduce_kv_kernel`: `kc` = each key block's mean, `vc` = each value block's SUM, both rounded to bf16.

    (B, T, H, D) -> two (B, NT, H, D) bf16. The value sum (not mean) is what the forward weights by a softmax term
    whose normaliser counts the block's length."""
    kc = block_means(k).astype(mx.bfloat16)
    vc = _blocked(v).sum(axis=2).astype(mx.bfloat16)
    return kc, vc


def kc_moments(kc: mx.array) -> tuple[mx.array, mx.array]:
    """`_reduce_kc_stats_kernel`: per (batch, head), the mean of the key summaries over blocks and their per-channel
    variance, `E[x^2] - E[x]^2` clamped at 0, in float32. (B, NT, H, D) -> two (B, H, D)."""
    x = kc.astype(mx.float32)
    count = float(x.shape[1])
    mean = x.sum(axis=1) / count
    variance = mx.maximum((x * x).sum(axis=1) / count - mean * mean, 0.0)
    return mean, variance


def diag_threshold(q: mx.array, kc: mx.array, *, scale: float, tau: float) -> mx.array:
    """`_compute_diag_threshold` (`_reduce_kc_stats_kernel` + `_diag_threshold_kernel`): per query block, the mean of
    its routing score over key blocks plus tau times its standard deviation, with the key summaries' covariance taken
    as diagonal. (B, T, H, D) q, (B, NT, H, D) kc -> (B, NT, H) float32, in log2 units."""
    q_centroid = block_means(q)  # (B, NT, H, D)
    mean_kc, var_kc = kc_moments(kc)  # (B, H, D)
    log2_scale = scale * LOG2E
    mean = (q_centroid * mean_kc[:, None]).sum(axis=-1) * log2_scale
    variance = (q_centroid * q_centroid * var_kc[:, None]).sum(axis=-1) * (log2_scale * log2_scale)
    return mean + tau * mx.sqrt(mx.maximum(variance, 0.0) + 1.0e-6)


def exact_threshold(q: mx.array, kc: mx.array, *, scale: float, tau: float) -> mx.array:
    """`_compute_exact_threshold` (`_pool_query_kernel` + `_exact_fused_threshold_kernel`): as `diag_threshold` but
    with the key summaries' full second moment. Upstream rounds the pooled query and the second-moment matrix to bf16
    (torch's bf16 matmul and in-place divide), so this does too. (B, T, H, D), (B, NT, H, D) -> (B, NT, H) float32."""
    blocks = kc.shape[1]
    q_bar = block_means(q).astype(mx.bfloat16).astype(mx.float32)  # (B, NT, H, D), stored bf16 upstream
    kc_f = kc.astype(mx.float32)
    mean_kc = kc_f.sum(axis=1) / float(blocks)  # torch's mean(dtype=float32)
    kc_bh = kc.transpose(0, 2, 1, 3)  # (B, H, NT, D) bf16
    second = mx.matmul(kc_bh.swapaxes(-1, -2), kc_bh).astype(mx.bfloat16)  # (B, H, D, D), bf16 like torch's
    second = (second.astype(mx.float32) / float(blocks)).astype(mx.bfloat16).astype(mx.float32)  # div_ in bf16
    raw_mean = (q_bar * mean_kc[:, None]).sum(axis=-1)  # (B, NT, H)
    projected = mx.einsum("bnhd,bhde->bnhe", q_bar, second)
    raw_second = (projected * q_bar).sum(axis=-1)
    log2_scale = scale * LOG2E
    variance = mx.maximum(raw_second - raw_mean * raw_mean, 0.0) * (log2_scale * log2_scale)
    return raw_mean * log2_scale + tau * mx.sqrt(variance + 1.0e-6)


def route_scores(q: mx.array, kc: mx.array, *, scale: float) -> mx.array:
    """`_forward_ptr`'s routing score: for each (query block, key block), the mean over the query block's real rows of
    `q_row . kc * scale * log2(e)`. (B, T, H, D), (B, NT, H, D) -> (B, NQ, NK, H) float32."""
    return mx.einsum("bqhd,bkhd->bqkh", block_means(q), kc.astype(mx.float32)) * (scale * LOG2E)


def sink_block_range(tokens: int, sink_start: int | None, sink_tokens: int) -> tuple[int, int]:
    """`interface._sink_block_range`: the key blocks [start, end) overlapping the sink, rounded outward. No sink is
    the empty range at the end; `sink_start=None` puts the sink at the suffix. Out-of-range sinks are refused, as
    `interface._validate_inputs` refuses them."""
    if not isinstance(sink_tokens, int) or isinstance(sink_tokens, bool):
        raise TypeError("sink_tokens must be an integer")
    if sink_start is not None and (not isinstance(sink_start, int) or isinstance(sink_start, bool)):
        raise TypeError("sink_start must be an integer or None")
    if not 0 <= sink_tokens <= tokens:
        raise ValueError("sink_tokens must be in [0, T]")
    if sink_start is not None and not (0 <= sink_start <= tokens and sink_start + sink_tokens <= tokens):
        raise ValueError("sink_start must be in [0, T] and sink_start + sink_tokens <= T")
    blocks = block_count(tokens)
    if not sink_tokens:
        return blocks, blocks
    start = tokens - sink_tokens if sink_start is None else sink_start
    return start // BLOCK, (start + sink_tokens + BLOCK - 1) // BLOCK


def check_exact(exact: mx.array, batch: int, tokens: int, heads: int) -> None:
    """A routing mask passed in must be a bool array of shape (B, NQ, NK, H) for these inputs, NQ = NK = the block
    count. (An int or float mask means different things to each path: nonzero to the reference, a count to the
    gathered path, truncation to the fused kernel's uint8.)"""
    if exact.dtype != mx.bool_:
        raise TypeError(f"exact must be a bool mask, not {exact.dtype}")
    nt = block_count(tokens)
    if tuple(exact.shape) != (batch, nt, nt, heads):
        raise ValueError(f"exact must have shape {(batch, nt, nt, heads)}, not {tuple(exact.shape)}")


def route(scores: mx.array, threshold: mx.array, sink_blocks: tuple[int, int] = (0, 0)) -> mx.array:
    """`_forward_ptr`'s `exact` mask: (B, NQ, NK, H) bool, True where the key block is attended exactly: score above
    the query block's threshold, a neighbour, or inside the sink's block range."""
    blocks = scores.shape[2]
    ids = mx.arange(blocks)
    band = mx.abs(ids[:, None] - ids[None, :]) <= 1
    sink = (ids >= sink_blocks[0]) & (ids < sink_blocks[1])
    return (scores > threshold[:, :, None, :]) | band[None, :, :, None] | sink[None, None, :, None]


def threshold_fn(thresh_type: str):
    """`diag_threshold` or `exact_threshold`; anything else is refused, as `interface._validate_inputs` does."""
    if thresh_type == "diag":
        return diag_threshold
    if thresh_type == "exact":
        return exact_threshold
    raise ValueError("thresh_type must be 'diag' or 'exact'")


def prepare(q: mx.array, k: mx.array, v: mx.array, *, scale: float, tau: float, thresh_type: str = "diag"):
    """`preprocess.prepare`: the summaries and the thresholds. Returns (kc, vc, threshold)."""
    fn = threshold_fn(thresh_type)
    kc, vc = summarize_kv(k, v)
    return kc, vc, fn(q, kc, scale=scale, tau=tau)


def routing(q: mx.array, k: mx.array, *, scale: float | None = None, tau: float = 1.0, thresh_type: str = "diag",
            sink_tokens: int = 0, sink_start: int | None = None) -> mx.array:
    """The exact-block mask `sol_attn` would use for these inputs: (B, NQ, NK, H) bool."""
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    fn = threshold_fn(thresh_type)
    kc, _ = summarize_kv(k, k)
    threshold = fn(q, kc, scale=scale, tau=tau)
    return route(route_scores(q, kc, scale=scale), threshold, sink_block_range(q.shape[1], sink_start, sink_tokens))


def sol_attn_reference(q: mx.array, k: mx.array, v: mx.array, *, scale: float | None = None, tau: float = 1.0,
                       thresh_type: str = "diag", sink_tokens: int = 0, sink_start: int | None = None,
                       exact: mx.array | None = None) -> mx.array:
    """Sol-Attn on (B, T, H, D), in float32 with dense masks; returns q's dtype.

    `exact` (B, NQ, NK, H) bool overrides the routing (for tests that pin it); by default it is `routing(...)`. Each
    query row's softmax runs over the keys of its exact blocks (`scale`-scaled scores) and, for each other block j, one
    token with score `q_row . kc_j * scale`, log-weight `log(length_j)` and value `vc_j / length_j`: the same terms
    `_forward_ptr` accumulates online (it rounds probabilities to bf16 before the value products; this does not)."""
    b, t, h, d = q.shape
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must share the shape (batch, tokens, heads, head_dim)")
    scale = d ** -0.5 if scale is None else float(scale)
    fn = threshold_fn(thresh_type)
    kc, vc = summarize_kv(k, v)
    if exact is None:
        threshold = fn(q, kc, scale=scale, tau=tau)
        exact = route(route_scores(q, kc, scale=scale), threshold, sink_block_range(t, sink_start, sink_tokens))
    else:
        check_exact(exact, b, t, h)
    blocks = block_count(t)
    lengths = block_lengths(t)

    qf, kf, vf = (x.astype(mx.float32).transpose(0, 2, 1, 3) for x in (q, k, v))  # (B, H, T, D)
    kcf = kc.astype(mx.float32).transpose(0, 2, 1, 3)  # (B, H, NT, D)
    vcm = (vc.astype(mx.float32) / lengths[None, :, None, None]).transpose(0, 2, 1, 3)
    ex = exact.transpose(0, 3, 1, 2)  # (B, H, NQ, NK)
    row_mask = mx.repeat(mx.repeat(ex, BLOCK, axis=2), BLOCK, axis=3)[:, :, :t, :t]  # (B, H, T, T)
    block_of_row = mx.repeat(ex, BLOCK, axis=2)[:, :, :t, :]  # (B, H, T, NK)

    neg = mx.array(-float("inf"), dtype=mx.float32)
    s_exact = mx.where(row_mask, (qf @ kf.swapaxes(-1, -2)) * scale, neg)
    s_approx = mx.where(block_of_row, neg, (qf @ kcf.swapaxes(-1, -2)) * scale + mx.log(lengths)[None, None, None])
    logits = mx.concatenate([s_exact, s_approx], axis=-1)
    p = mx.softmax(logits, axis=-1, precise=True)
    out = p[..., :t] @ vf + p[..., t:] @ vcm
    del blocks
    return out.transpose(0, 2, 1, 3).astype(q.dtype)


def sol_attn_gathered(q: mx.array, k: mx.array, v: mx.array, *, scale: float | None = None, tau: float = 1.0,
                      thresh_type: str = "diag", sink_tokens: int = 0, sink_start: int | None = None,
                      exact: mx.array | None = None, budget_bytes: int = 2 << 30, first_query_block: int = 0,
                      stats: dict | None = None) -> mx.array:
    """Sol-Attn on (B, T, H, D) from MLX ops: each query block's exact key blocks are gathered next to every block's
    summary token and handed to `mx.fast.scaled_dot_product_attention` with an additive mask. No custom kernel, so it
    runs at native size today (for checking what sparse attention does to a take); its speed is not the method's.

    Work items are (batch, head, query block) triples, sorted by how many blocks they attend exactly and cut into
    chunks of about `budget_bytes` of gathered keys and values, each padded only to its own largest count. The mask
    is bf16, as the attention requires, so each summary token's log-length weight is rounded to bf16: log 64 = 4.1589
    becomes 4.1562 (0.26% less weight), and a ragged last block can be off by up to half a bf16 step of its log
    length, 1.6% for lengths 55-63 (log 59 = 4.0775 becomes 4.0625: 1.5% less). The fused kernel weighs exactly. A
    chunk holds at least one item whatever `budget_bytes` says (one item's gathered keys and values: its exact-block
    count x 64 + NT rows of K and V), and the budget covers the gathered K and V only: the concatenated copies, the
    blocked q/k/v rows and the attention's own scratch come on top (measured ~2.8x the budget at T 9,018, 48 heads).
    Query blocks before
    `first_query_block` are not computed (their rows come back zero: for a caller that overwrites them). `stats`, if
    given, receives the exact-pair density over the computed query blocks, and the item and chunk counts."""
    b, t, h, d = q.shape
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must share the shape (batch, tokens, heads, head_dim)")
    scale = d ** -0.5 if scale is None else float(scale)
    fn = threshold_fn(thresh_type)
    kc, vc = summarize_kv(k, v)
    if exact is None:
        threshold = fn(q, kc, scale=scale, tau=tau)
        exact = route(route_scores(q, kc, scale=scale), threshold, sink_block_range(t, sink_start, sink_tokens))
    else:
        check_exact(exact, b, t, h)
    if first_query_block < 0:
        raise ValueError("first_query_block must be >= 0")
    nt = block_count(t)
    lengths = block_lengths(t)
    dtype = q.dtype

    def blocked_rows(x):  # (B, T, H, D) -> (B * H * NT, 64, D), rows past T zero
        x = mx.pad(x, ((0, 0), (0, nt * BLOCK - t), (0, 0), (0, 0))) if nt * BLOCK != t else x
        return x.reshape(b, nt, BLOCK, h, d).transpose(0, 3, 1, 2, 4).reshape(b * h * nt, BLOCK, d)

    q_rows, k_rows, v_rows = blocked_rows(q), blocked_rows(k), blocked_rows(v)
    kc_bh = kc.astype(dtype).transpose(0, 2, 1, 3).reshape(b * h, nt, d)
    # value means: the bf16 sum divided by the length and rounded again (a second rounding on a ragged last block)
    vc_bh = (vc.astype(mx.float32) / lengths[None, :, None, None]).astype(dtype).transpose(0, 2, 1, 3).reshape(
        b * h, nt, d)
    log_len = mx.log(lengths).astype(dtype)
    neg = mx.array(-float("inf"), dtype=dtype)
    ex = exact.transpose(0, 3, 1, 2).reshape(b * h * nt, nt)  # item (b, h, qb) -> exact key blocks
    counts = ex.astype(mx.int32).sum(axis=-1)
    perm = mx.argsort(counts)
    counts_host = counts.tolist()  # one host sync
    perm_host = [i for i in perm.tolist() if i % nt >= first_query_block]
    sorted_counts = [int(counts_host[i]) for i in perm_host]
    block_ids = mx.arange(nt)
    row_offsets = mx.arange(BLOCK)

    outs = []
    start = 0
    total = len(perm_host)
    chunks = 0
    while start < total:
        end = start
        while end < total:  # grow the chunk while its padded gathered K and V stay within the budget
            kmax = sorted_counts[end]
            if end > start and (end + 1 - start) * (kmax * BLOCK + nt) * d * 4 > budget_bytes:
                break
            end += 1
        kmax = sorted_counts[end - 1]
        items = mx.array(perm_host[start:end])
        exc = ex[items]  # (N, NK)
        order = mx.argsort(mx.where(exc, block_ids, nt + block_ids), axis=-1)[:, :kmax]  # exact blocks first
        valid = mx.arange(kmax)[None, :] < counts[items][:, None]
        bh = items // nt
        gather = (bh[:, None] * nt + order).reshape(-1)
        n = end - start
        keys = mx.concatenate([k_rows[gather].reshape(n, kmax * BLOCK, d), kc_bh[bh]], axis=1)
        values = mx.concatenate([v_rows[gather].reshape(n, kmax * BLOCK, d), vc_bh[bh]], axis=1)
        key_ok = valid[:, :, None] & ((order[:, :, None] * BLOCK + row_offsets) < t)
        mask = mx.concatenate([mx.where(key_ok.reshape(n, kmax * BLOCK), mx.array(0, dtype=dtype), neg),
                               mx.where(exc, neg, log_len[None, :])], axis=1)
        o = mx.fast.scaled_dot_product_attention(q_rows[items][None], keys[None], values[None], scale=scale,
                                                 mask=mask[None, :, None, :])
        outs.append(o[0])
        mx.eval(outs[-1])  # keep one chunk's gathered keys alive at a time
        start = end
        chunks += 1
    out = mx.zeros((b * h * nt, BLOCK, d), dtype=dtype)
    if outs:
        out[mx.array(perm_host)] = mx.concatenate(outs, axis=0)  # back from sorted item order
    if stats is not None:
        stats.update(density=sum(sorted_counts) / (total * nt) if total else None, items=total, chunks=chunks)
    out = out.reshape(b, h, nt, BLOCK, d).transpose(0, 2, 3, 1, 4).reshape(b, nt * BLOCK, h, d)
    return out[:, :t]


def generated_video_start(layout) -> int:
    """The first row of the generated video in a packed `Layout`: `video_indices` lists the conditioning (reference or
    keyframe) rows first, `num_condition_video_rows` of them, then the generated rows. The sequence length if there
    are none. (`target_video_start`, NVIDIA's inference from contiguity, is wrong when no audio is generated: the
    generated video then directly follows the conditioning rows.)"""
    vi = np.asarray(layout.video_indices).reshape(-1)
    ncv = int(layout.num_condition_video_rows)
    return int(vi[ncv]) if ncv < vi.size else int(np.asarray(layout.token_tags).shape[0])


def target_video_start(video_indices, sequence_length: int) -> int:
    """`sol_attn_h3._target_video_start`: the first row of the packed sequence's last contiguous run of video rows
    (the generated video; everything before it is text, references and audio). The whole sequence if no video.
    Kept as NVIDIA's rule; the policy uses `generated_video_start`, which reads the layout instead."""
    idx = np.asarray(video_indices).reshape(-1)
    if idx.size == 0:
        return int(sequence_length)
    breaks = np.nonzero(np.diff(idx) != 1)[0]
    return int(idx[breaks[-1] + 1] if breaks.size else idx[0])


class H3SparseAttention:
    """NVIDIA's H3 integration of Sol-Attn (NVlabs/Sana `models/minimax_h3/gb200/optimized/sol_attn_h3.py`,
    `H3SparseAttention`) for this port's transformer blocks.

    Per model call (`begin_call`, from `denoise`): the first `dense_steps` calls and, in every call, the first
    `dense_layers` blocks keep dense attention. Elsewhere the attention is Sol-Attn with everything before the
    generated video as an exact key sink (`sink_mode="prefix"`: text, references and both audio tracks, which the model
    also generates; `"text"` sinks the text rows only, the reference policy), and those prefix rows' own outputs are
    recomputed densely, as the release requires of an MMDiT integration. `sink_mode="none"` is HyperFlow's published
    recipe instead (`ref-hyperflow/README.md`, "Sol-Attn": no sink tokens, every row sparse past the dense steps and
    blocks). The dense steps and blocks default to HyperFlow's for its 8 steps (2 calls, blocks 0-1; tau 1.0, diag);
    NVIDIA's 50-step H3 runs used 10 dense steps. So the default is NVIDIA's prefix policy with HyperFlow's schedule.
    The token refiner is never sparse (`dit_forward` keeps `attention` there).

    `kernel="fused"` (default) is `sparse_metal.sol_attn_fused`, one Metal kernel (head dim 128, bf16);
    `"gathered"` is `sol_attn_gathered` (MLX ops: right, not fast). `stats()` reports, per model call, the blocks
    handed dense attention (`dense_calls`, counted when `attend_for` picks it) and the sparse ones run
    (`sparse_calls`), and each sparse block's exact-pair density over the query blocks it computed (in prefix mode
    the prefix blocks are dense, so they are left out)."""

    def __init__(self, tau: float = 1.0, thresh_type: str = "diag", dense_steps: int = 2, dense_layers: int = 2,
                 sink_mode: str = "prefix", budget_bytes: int = 2 << 30, kernel: str = "fused"):
        threshold_fn(thresh_type)
        if sink_mode not in ("prefix", "text", "none"):
            raise ValueError("sink_mode must be 'prefix', 'text' or 'none'")
        if kernel not in ("fused", "gathered"):
            raise ValueError("kernel must be 'fused' or 'gathered'")
        self.kernel = kernel
        self.tau, self.thresh_type = float(tau), thresh_type
        self.dense_steps, self.dense_layers = int(dense_steps), int(dense_layers)
        self.sink_mode, self.budget_bytes = sink_mode, int(budget_bytes)
        self.step = -1
        self.sink = (0, 0)
        self.prefix = 0
        self.sparse_calls = 0
        self.dense_calls = 0
        self.calls: list[dict] = []

    def begin_call(self, step: int, total_steps: int, layout) -> "callable":
        """Called by `denoise` before each model call; returns `dit_forward`'s `attend_for`."""
        seq = int(np.asarray(layout.token_tags).shape[0])
        self.step = int(step)
        self.prefix = generated_video_start(layout)
        if self.sink_mode == "prefix":
            self.sink = (0, self.prefix)
        elif self.sink_mode == "none":
            self.sink = (0, 0)
        else:
            text = np.asarray(layout.text_indices).reshape(-1)
            if text.size and (text.max() - text.min() + 1 != text.size or np.unique(text).size != text.size):
                raise ValueError("text rows are not contiguous; cannot form a key sink")
            self.sink = (int(text.min()), int(text.size)) if text.size else (0, 0)
        self.calls.append({"step": self.step, "of": int(total_steps), "rows": seq, "prefix_rows": self.prefix,
                           "sparse_blocks": 0, "density": []})
        return self.attend_for

    def attend_for(self, layer: int):
        from .ops import attention

        if self.step < self.dense_steps or layer < self.dense_layers:
            self.dense_calls += 1
            return attention
        return self._sparse

    def _sparse(self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None = None) -> mx.array:
        from .ops import attention

        if not self.calls:
            raise RuntimeError("H3SparseAttention: begin_call(step, total, layout) first (denoise does)")

        if mask is not None:  # the model passes none; a masked call has no sparse form here
            self.dense_calls += 1
            return attention(q, k, v, mask)
        if self.sink_mode != "none" and not 0 < self.prefix < q.shape[1]:
            # NVIDIA's `_declined`: dense unless the generated video starts inside the sequence (whatever the sink).
            # HyperFlow's processor ("none") has no such check: sparse on step and block alone.
            self.dense_calls += 1
            return attention(q, k, v)
        stats: dict = {}
        sink_start, sink_tokens = self.sink
        first_row = self.prefix if self.sink_mode == "prefix" else 0
        if self.kernel == "fused":
            from .sparse_metal import sol_attn_fused

            out = sol_attn_fused(q, k, v, tau=self.tau, thresh_type=self.thresh_type, sink_start=sink_start,
                                 sink_tokens=sink_tokens, first_query_row=first_row, stats=stats)
        else:
            out = sol_attn_gathered(q, k, v, tau=self.tau, thresh_type=self.thresh_type, sink_start=sink_start,
                                    sink_tokens=sink_tokens, budget_bytes=self.budget_bytes,
                                    first_query_block=first_row // BLOCK, stats=stats)
        lo, hi = (0, self.prefix) if self.sink_mode == "prefix" else (sink_start, sink_start + sink_tokens)  # none: 0, 0
        if hi > lo:  # the sink is exact as keys only: its own query rows are recomputed densely
            out = mx.concatenate([out[:, :lo], attention(q[:, lo:hi], k, v), out[:, hi:]], axis=1)
        self.sparse_calls += 1
        self.calls[-1]["sparse_blocks"] += 1
        if stats.get("density") is not None:
            self.calls[-1]["density"].append(round(stats["density"], 4))
        return out

    def stats(self) -> dict:
        return {"kernel": self.kernel, "tau": self.tau, "thresh_type": self.thresh_type,
                "dense_steps": self.dense_steps, "dense_layers": self.dense_layers, "sink_mode": self.sink_mode,
                "sparse_calls": self.sparse_calls, "dense_calls": self.dense_calls, "calls": self.calls}


__all__ = [
    "BLOCK",
    "H3SparseAttention",
    "sol_attn_gathered",
    "generated_video_start",
    "target_video_start",
    "threshold_fn",
    "block_count",
    "block_lengths",
    "check_exact",
    "block_means",
    "diag_threshold",
    "exact_threshold",
    "kc_moments",
    "prepare",
    "route",
    "route_scores",
    "routing",
    "sink_block_range",
    "sol_attn_reference",
    "summarize_kv",
]
