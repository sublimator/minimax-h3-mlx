<!--
rendered_from: porting-sol-attn.md.j2
rendered_at: 2026-11-27T09:53:06Z
branch: main
commit: 4fbf980
commit_message: feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync
-->

---

<sub>Last updated: 2026-11-27 | branch: main | commit: 4fbf980 (feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync)</sub>

---

# Porting Sol-Attn to MLX: NVIDIA's sparse attention → `h3mlx.sparse` and a fused Metal kernel

MiniMax trains and serves H3 with sparse attention, but the open release has full attention only. Its sparse
implementation "will be released in a future update". NVIDIA's **Sol-Attn** (Li et al., 2026, arXiv 2607.24027;
NVlabs/Sana `techniques/sparse_backends`, Apache-2.0) fills that gap. It needs no training, and HyperFlow pairs it with
its 8-step LoRA. NVIDIA also published its own H3 integration. This guide maps both onto the port, side by side. In
each section the original comes first, then the port, then what changed and which test ties them together. It assumes
the main guide (`docs/porting.md`) for the transformer and the denoise loop, and `docs/porting-hyperflow.md` for the
8-step schedule.

**Why it pays on Apple silicon.** At H3's native canvas (1344×768, 158 frames: 50,266 rows), attention is about two
thirds of a transformer step's counted FLOPs (66% at 52,560 rows, from the model operations; a count, not a
timing). Routing H3's own activations the way Sol-Attn does leaves **27% of the
(query block, key block) pairs exact** at τ = 1.0 (24-32% per block, the same across steps). In a microbenchmark on an
M2 Max (random bf16 tensors, a pinned ~27% mask, the attention call alone; `scripts/bench_sol_attn.py`), the fused
kernel here takes **0.34-0.35× the time of `mx.fast.scaled_dot_product_attention`**. What that does to a whole take
on an M3 Ultra is §10.

**Sources, pinned.**

| what | where | pin |
| --- | --- | --- |
| the kernels and their interface (Apache-2.0) | `github.com/NVlabs/Sana`, `techniques/sparse_backends/sol_attn/` | `9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0` |
| NVIDIA's H3 integration | same repo, `models/minimax_h3/gb200/optimized/sol_attn_h3.py` | same |
| HyperFlow's recipe (Apache-2.0) | `github.com/Video-Rebirth/hyperflow`, `src/hyperflow_h3/sol_attn.py` | `1dd2f342aba5ab51da02b62885939655e8e268da` |
| the attention tiles the fused kernel is built on (MIT) | `github.com/ml-explore/mlx`, `mlx/backend/metal/kernels/steel/attn/` | tag `v0.32.4`, `36969c094354086e15d2a327a9c50feb20b9cf11` |

**Read, not run, until fixtures land.** NVIDIA's kernels need an NVIDIA GPU (CuTe DSL on SM90+, Triton on SM80/SM89).
So until GPU fixtures exist, the tests' oracle is `tests/sol_attn_transcription.py`: a line-by-line PyTorch reading of
the Triton reference (§5). It shares no code with the port. `scripts/sol_attn_fixtures.py` (§9) runs the real kernel
on a Colab GPU and saves its inputs, outputs, summaries, thresholds and routing scores. Tests then compare against
those (`H3MLX_SOL_ATTN_FIXTURES=...`). **The fixtures have not been made yet.** One known open point waits on them
(§2).

## 1. The method

Everything works per (batch, head), on blocks of 64 rows; the last block is ragged.

1. **Summaries.** Each key block gets its mean `kc`, and each value block its sum `vc`.
2. **Threshold.** Each query block gets a threshold: `mean + τ·std` of its routing score over the key blocks, in log₂
   units. The closed form comes from the key summaries' mean and covariance: diagonal (`diag`, the default and H3's)
   or full (`exact`).
3. **Routing.** A key block is attended *exactly* when any of these holds:
   - the query block's mean score against it, `mean_rows(q_row · kc_j)·scale·log₂e`, beats the threshold;
   - it is a neighbour (|i − j| ≤ 1);
   - it overlaps the *sink*, a contiguous key range every query keeps exact.
4. **Attention.** One softmax per query row runs over the exact blocks' keys. Every other block contributes **one
   token**: key `kc_j`, value `vc_j / len_j`, weighted by its length `len_j`.

Step 4 is the whole approximation. A block the routing skips is not dropped. Each query row still sees it, compressed
to its mean.

## 2. Block summaries

📍 [`Sana:techniques/sparse_backends/sol_attn/triton_ref/preprocess.py:16-53`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/triton_ref/preprocess.py#L16-L53)
```python
  16 @triton.autotune(
  17     configs=[
  18         triton.Config({}, num_warps=warps, num_stages=stages)
  19         for warps in (4, 8)
  20         for stages in (1, 2)
  21     ],
  22     key=["T"],
  23 )
  24 @triton.jit
  25 def _reduce_kv_kernel(
  26     k,
  27     v,
  28     kc,
  29     vc,
  30     T,
  31     TP,
  32     NPAD,
  33     H: tl.constexpr,
  34     D: tl.constexpr,
  35     BLOCK: tl.constexpr,
  36 ):
  37     block, batch_head = tl.program_id(0), tl.program_id(1)
  38     batch, head = batch_head // H, batch_head % H
  39     tokens = block * BLOCK + tl.arange(0, BLOCK)
  40     dims = tl.arange(0, D)
  41     valid = tokens < T
  42     offsets = (
  43         ((batch * TP + tokens[:, None]).to(tl.int64) * H + head) * D
  44         + dims[None, :]
  45     )
  46     k_values = tl.load(k + offsets, mask=valid[:, None], other=0.0)
  47     v_values = tl.load(v + offsets, mask=valid[:, None], other=0.0)
  48     block_len = tl.minimum(BLOCK, T - block * BLOCK).to(tl.float32)
  49     summary_offsets = (
  50         ((batch * NPAD + block) * H + head) * D + dims
  51     )
  52     tl.store(kc + summary_offsets, tl.sum(k_values, axis=0) / block_len)
  53     tl.store(vc + summary_offsets, tl.sum(v_values, axis=0))
```

📍 [`src/h3mlx/sparse.py:65-72`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L65-L72)
```python
  65 def summarize_kv(k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
  66     """`_reduce_kv_kernel`: `kc` = each key block's mean, `vc` = each value block's SUM, both rounded to bf16.
  67
  68     (B, T, H, D) -> two (B, NT, H, D) bf16. The value sum (not mean) is what the forward weights by a softmax term
  69     whose normaliser counts the block's length."""
  70     kc = block_means(k).astype(mx.bfloat16)
  71     vc = _blocked(v).sum(axis=2).astype(mx.bfloat16)
  72     return kc, vc
```
📍 [`src/h3mlx/sparse.py:59-62`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L59-L62)
```python
  59 def block_means(x: mx.array) -> mx.array:
  60     """(B, T, H, D) -> (B, NT, H, D) float32: each block's sum over its real rows, divided by their count."""
  61     lengths = block_lengths(x.shape[1])
  62     return _blocked(x).sum(axis=2) / lengths[None, :, None, None]
```

On SM90 and newer, both the CuTe kernels and the Triton forward consume the descriptor (TMA) preprocessing instead.
It computes the same two summaries in two kernels, again with `tl.sum` on the bf16 values:

📍 [`Sana:techniques/sparse_backends/sol_attn/preprocess.py:16-51`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/preprocess.py#L16-L51)
```python
  16 @triton.autotune(
  17     configs=[
  18         triton.Config({}, num_warps=warps, num_stages=stages)
  19         for warps in (4, 8)
  20         for stages in (1, 2, 3, 4)
  21     ],
  22     key=["T"],
  23 )
  24 @triton.jit
  25 def _reduce_kc_kernel(
  26     k_desc,
  27     kc,
  28     T,
  29     H: tl.constexpr,
  30     N: tl.constexpr,
  31     D: tl.constexpr,
  32     BLOCK: tl.constexpr,
  33     TILE_D: tl.constexpr,
  34 ):
  35     d_tile, block, batch_head = (
  36         tl.program_id(0),
  37         tl.program_id(1),
  38         tl.program_id(2),
  39     )
  40     batch, head = batch_head // H, batch_head % H
  41     block_len = tl.minimum(BLOCK, T - block * BLOCK)
  42     values = k_desc.load(
  43         [batch, block * BLOCK, head, d_tile * TILE_D]
  44     ).reshape([BLOCK, TILE_D])
  45     summary = tl.sum(values, axis=0) / block_len
  46     offsets = d_tile * TILE_D + tl.arange(0, TILE_D)
  47     tl.store(
  48         kc + ((batch * N + block) * H + head) * D + offsets,
  49         summary,
  50         mask=offsets < D,
  51     )
```
📍 [`Sana:techniques/sparse_backends/sol_attn/preprocess.py:54-88`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/preprocess.py#L54-L88)
```python
  54 @triton.autotune(
  55     configs=[
  56         triton.Config({}, num_warps=warps, num_stages=stages)
  57         for warps in (4, 8)
  58         for stages in (1, 2, 3, 4)
  59     ],
  60     key=["T"],
  61 )
  62 @triton.jit
  63 def _reduce_vc_kernel(
  64     v_desc,
  65     vc,
  66     T,
  67     H: tl.constexpr,
  68     N: tl.constexpr,
  69     D: tl.constexpr,
  70     BLOCK: tl.constexpr,
  71     TILE_D: tl.constexpr,
  72 ):
  73     d_tile, block, batch_head = (
  74         tl.program_id(0),
  75         tl.program_id(1),
  76         tl.program_id(2),
  77     )
  78     batch, head = batch_head // H, batch_head % H
  79     values = v_desc.load(
  80         [batch, block * BLOCK, head, d_tile * TILE_D]
  81     ).reshape([BLOCK, TILE_D])
  82     summary = tl.sum(values, axis=0)
  83     offsets = d_tile * TILE_D + tl.arange(0, TILE_D)
  84     tl.store(
  85         vc + ((batch * N + block) * H + head) * D + offsets,
  86         summary,
  87         mask=offsets < D,
  88     )
```

The same quantities: `kc` is the block mean and `vc` the block **sum**, both stored in bf16. The forward weighs each
summary token by a softmax term whose normaliser counts the block's length (§5), so the value it needs is the sum.

**Open point: the summation precision.** Upstream calls `tl.sum` on the bf16 values. Triton appears to be
reducing bf16 in bf16 (it widens only sub-32-bit integers); not yet confirmed here. The port, and the transcription,
sum in float32, then round once. So the two may sit a few bf16 steps apart, more under cancellation. The fixture test
bounds this rather than asserting equality. Its result decides whether to match Triton's rounding.

## 3. Thresholds

📍 [`Sana:techniques/sparse_backends/sol_attn/triton_ref/preprocess.py:56-92`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/triton_ref/preprocess.py#L56-L92)
```python
  56 @triton.jit
  57 def _reduce_kc_stats_kernel(
  58     kc,
  59     kc_mean,
  60     kc_var_diag,
  61     NPAD,
  62     H: tl.constexpr,
  63     N: tl.constexpr,
  64     D: tl.constexpr,
  65     GROUP: tl.constexpr,
  66 ):
  67     batch_head = tl.program_id(0)
  68     batch, head = batch_head // H, batch_head % H
  69     blocks = tl.max_contiguous(tl.arange(0, GROUP), GROUP)
  70     dims = tl.arange(0, D)
  71     total = tl.zeros((D,), dtype=tl.float32)
  72     total_sq = tl.zeros((D,), dtype=tl.float32)
  73     count = tl.full((), 0.0, dtype=tl.float32)
  74     for start in range(0, N, GROUP):
  75         block_indices = start + blocks
  76         valid = block_indices < N
  77         offsets = (
  78             ((batch * NPAD + block_indices[:, None]) * H + head) * D
  79             + dims[None, :]
  80         )
  81         values = tl.load(
  82             kc + offsets,
  83             mask=valid[:, None],
  84             other=0.0,
  85         ).to(tl.float32)
  86         total += tl.sum(values, axis=0)
  87         total_sq += tl.sum(values * values, axis=0)
  88         count += tl.sum(valid.to(tl.float32), axis=0)
  89     mean = total / count
  90     variance = tl.maximum(total_sq / count - mean * mean, 0.0)
  91     tl.store(kc_mean + batch_head * D + dims, mean)
  92     tl.store(kc_var_diag + batch_head * D + dims, variance)
```
📍 [`Sana:techniques/sparse_backends/sol_attn/triton_ref/preprocess.py:95-134`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/triton_ref/preprocess.py#L95-L134)
```python
  95 @triton.jit
  96 def _diag_threshold_kernel(
  97     q,
  98     kc_mean,
  99     kc_var_diag,
 100     threshold,
 101     scale,
 102     T,
 103     TP,
 104     H: tl.constexpr,
 105     N: tl.constexpr,
 106     D: tl.constexpr,
 107     BLOCK: tl.constexpr,
 108     TAU: tl.constexpr,
 109 ):
 110     q_block, batch_head = tl.program_id(0), tl.program_id(1)
 111     batch, head = batch_head // H, batch_head % H
 112     tokens = q_block * BLOCK + tl.arange(0, BLOCK)
 113     dims = tl.arange(0, D)
 114     valid = tokens < T
 115     offsets = (
 116         ((batch * TP + tokens[:, None]).to(tl.int64) * H + head) * D
 117         + dims[None, :]
 118     )
 119     q_values = tl.load(q + offsets, mask=valid[:, None], other=0.0)
 120     q_len = tl.minimum(BLOCK, T - q_block * BLOCK).to(tl.float32)
 121     q_centroid = tl.sum(q_values.to(tl.float32), axis=0) / q_len
 122     mean_kc = tl.load(kc_mean + batch_head * D + dims)
 123     var_kc = tl.load(kc_var_diag + batch_head * D + dims)
 124     log2_scale = scale * 1.4426950408889634
 125     mean = tl.sum(q_centroid * mean_kc, axis=0) * log2_scale
 126     variance = tl.sum(
 127         q_centroid * q_centroid * var_kc,
 128         axis=0,
 129     ) * (log2_scale * log2_scale)
 130     std = tl.sqrt(tl.maximum(variance, 0.0) + 1.0e-6)
 131     tl.store(
 132         threshold + (batch * N + q_block) * H + head,
 133         mean + TAU * std,
 134     )
```

📍 [`src/h3mlx/sparse.py:75-82`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L75-L82)
```python
  75 def kc_moments(kc: mx.array) -> tuple[mx.array, mx.array]:
  76     """`_reduce_kc_stats_kernel`: per (batch, head), the mean of the key summaries over blocks and their per-channel
  77     variance, `E[x^2] - E[x]^2` clamped at 0, in float32. (B, NT, H, D) -> two (B, H, D)."""
  78     x = kc.astype(mx.float32)
  79     count = float(x.shape[1])
  80     mean = x.sum(axis=1) / count
  81     variance = mx.maximum((x * x).sum(axis=1) / count - mean * mean, 0.0)
  82     return mean, variance
```
📍 [`src/h3mlx/sparse.py:85-94`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L85-L94)
```python
  85 def diag_threshold(q: mx.array, kc: mx.array, *, scale: float, tau: float) -> mx.array:
  86     """`_compute_diag_threshold` (`_reduce_kc_stats_kernel` + `_diag_threshold_kernel`): per query block, the mean of
  87     its routing score over key blocks plus tau times its standard deviation, with the key summaries' covariance taken
  88     as diagonal. (B, T, H, D) q, (B, NT, H, D) kc -> (B, NT, H) float32, in log2 units."""
  89     q_centroid = block_means(q)  # (B, NT, H, D)
  90     mean_kc, var_kc = kc_moments(kc)  # (B, H, D)
  91     log2_scale = scale * LOG2E
  92     mean = (q_centroid * mean_kc[:, None]).sum(axis=-1) * log2_scale
  93     variance = (q_centroid * q_centroid * var_kc[:, None]).sum(axis=-1) * (log2_scale * log2_scale)
  94     return mean + tau * mx.sqrt(mx.maximum(variance, 0.0) + 1.0e-6)
```

The pieces correspond directly:
- The key summaries' per-channel mean and variance over blocks, `E[x²] − E[x]²` clamped at 0, in float32.
- The query block's float32 centroid.
- `mean + τ·sqrt(max(var, 0) + 1e-6)`, with the scale folded into log₂ units.

The only difference is vectorisation: one MLX expression per step instead of a program per (block, batch-head).

The full-covariance threshold, for completeness. H3 uses `diag`.

📍 [`Sana:techniques/sparse_backends/sol_attn/triton_ref/preprocess.py:298-356`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/triton_ref/preprocess.py#L298-L356)
```python
 298 def _compute_exact_threshold(
 299     q: torch.Tensor,
 300     kc: torch.Tensor,
 301     *,
 302     tau: float,
 303     scale: float,
 304     tokens: int | None = None,
 305 ) -> torch.Tensor:
 306     batch, padded_tokens, heads, head_dim = q.shape
 307     tokens = padded_tokens if tokens is None else int(tokens)
 308     blocks = triton.cdiv(tokens, BLOCK_SIZE)
 309     batch_heads = batch * heads
 310     kc_bh = kc[:, :blocks].permute(0, 2, 1, 3)
 311     kc_mean = kc_bh.mean(dim=2, dtype=torch.float32)
 312     kc_second_moment = torch.matmul(
 313         kc_bh.transpose(-1, -2),
 314         kc_bh,
 315     )
 316     kc_second_moment.div_(blocks)
 317     q_bar = torch.empty(
 318         (batch_heads, blocks, head_dim),
 319         device=q.device,
 320         dtype=torch.bfloat16,
 321     )
 322     threshold = torch.empty(
 323         (batch, blocks, heads),
 324         device=q.device,
 325         dtype=torch.float32,
 326     )
 327     _pool_query_kernel[(blocks, batch_heads)](
 328         q,
 329         q_bar,
 330         tokens,
 331         padded_tokens,
 332         heads,
 333         blocks,
 334         head_dim,
 335         BLOCK_SIZE,
 336         num_warps=4,
 337         num_stages=1,
 338     )
 339     block_m = 64
 340     _exact_fused_threshold_kernel[
 341         (triton.cdiv(blocks, block_m), batch_heads)
 342     ](
 343         q_bar,
 344         kc_mean,
 345         kc_second_moment,
 346         threshold,
 347         scale,
 348         heads,
 349         blocks,
 350         head_dim,
 351         block_m,
 352         tau,
 353         num_warps=4,
 354         num_stages=1,
 355     )
 356     return threshold
```
📍 [`Sana:techniques/sparse_backends/sol_attn/triton_ref/preprocess.py:163-210`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/triton_ref/preprocess.py#L163-L210)
```python
 163 @triton.jit
 164 def _exact_fused_threshold_kernel(
 165     q_bar,
 166     kc_mean,
 167     kc_second_moment,
 168     threshold,
 169     scale,
 170     H: tl.constexpr,
 171     N: tl.constexpr,
 172     D: tl.constexpr,
 173     BLOCK_M: tl.constexpr,
 174     TAU: tl.constexpr,
 175 ):
 176     row_tile, batch_head = tl.program_id(0), tl.program_id(1)
 177     rows = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
 178     dims = tl.arange(0, D)
 179     valid_rows = rows < N
 180     q_centroid = tl.load(
 181         q_bar + (batch_head * N + rows[:, None]) * D + dims[None, :],
 182         mask=valid_rows[:, None],
 183         other=0.0,
 184     )
 185     mean_kc = tl.load(kc_mean + batch_head * D + dims)
 186     second_moment = tl.load(
 187         kc_second_moment
 188         + batch_head * D * D
 189         + dims[:, None] * D
 190         + dims[None, :]
 191     )
 192     raw_mean = tl.sum(q_centroid.to(tl.float32) * mean_kc[None, :], axis=1)
 193     projected = tl.dot(q_centroid, second_moment, out_dtype=tl.float32)
 194     raw_second_moment = tl.sum(
 195         projected * q_centroid.to(tl.float32),
 196         axis=1,
 197     )
 198     log2_scale = scale * 1.4426950408889634
 199     mean = raw_mean * log2_scale
 200     variance = tl.maximum(
 201         raw_second_moment - raw_mean * raw_mean,
 202         0.0,
 203     ) * (log2_scale * log2_scale)
 204     result = mean + TAU * tl.sqrt(variance + 1.0e-6)
 205     batch, head = batch_head // H, batch_head % H
 206     tl.store(
 207         threshold + (batch * N + rows) * H + head,
 208         result,
 209         mask=valid_rows,
 210     )
```

📍 [`src/h3mlx/sparse.py:97-113`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L97-L113)
```python
  97 def exact_threshold(q: mx.array, kc: mx.array, *, scale: float, tau: float) -> mx.array:
  98     """`_compute_exact_threshold` (`_pool_query_kernel` + `_exact_fused_threshold_kernel`): as `diag_threshold` but
  99     with the key summaries' full second moment. Upstream rounds the pooled query and the second-moment matrix to bf16
 100     (torch's bf16 matmul and in-place divide), so this does too. (B, T, H, D), (B, NT, H, D) -> (B, NT, H) float32."""
 101     blocks = kc.shape[1]
 102     q_bar = block_means(q).astype(mx.bfloat16).astype(mx.float32)  # (B, NT, H, D), stored bf16 upstream
 103     kc_f = kc.astype(mx.float32)
 104     mean_kc = kc_f.sum(axis=1) / float(blocks)  # torch's mean(dtype=float32)
 105     kc_bh = kc.transpose(0, 2, 1, 3)  # (B, H, NT, D) bf16
 106     second = mx.matmul(kc_bh.swapaxes(-1, -2), kc_bh).astype(mx.bfloat16)  # (B, H, D, D), bf16 like torch's
 107     second = (second.astype(mx.float32) / float(blocks)).astype(mx.bfloat16).astype(mx.float32)  # div_ in bf16
 108     raw_mean = (q_bar * mean_kc[:, None]).sum(axis=-1)  # (B, NT, H)
 109     projected = mx.einsum("bnhd,bhde->bnhe", q_bar, second)
 110     raw_second = (projected * q_bar).sum(axis=-1)
 111     log2_scale = scale * LOG2E
 112     variance = mx.maximum(raw_second - raw_mean * raw_mean, 0.0) * (log2_scale * log2_scale)
 113     return raw_mean * log2_scale + tau * mx.sqrt(variance + 1.0e-6)
```

Upstream rounds twice in bf16: the pooled query is stored in bf16, and the second-moment matrix comes from a bf16
matmul followed by an in-place bf16 divide. The port rounds at the same two places. An unknown threshold type is
refused everywhere, as `_validate_inputs` refuses it:

📍 [`src/h3mlx/sparse.py:162-168`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L162-L168)
```python
 162 def threshold_fn(thresh_type: str):
 163     """`diag_threshold` or `exact_threshold`; anything else is refused, as `interface._validate_inputs` does."""
 164     if thresh_type == "diag":
 165         return diag_threshold
 166     if thresh_type == "exact":
 167         return exact_threshold
 168     raise ValueError("thresh_type must be 'diag' or 'exact'")
```

## 4. Routing and the sink

📍 [`Sana:techniques/sparse_backends/sol_attn/interface.py:109-117`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/interface.py#L109-L117)
```python
 109 def _sink_block_range(tokens, sink_start, sink_tokens):
 110     blocks = (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
 111     if not sink_tokens:
 112         return blocks, blocks
 113     start = tokens - sink_tokens if sink_start is None else sink_start
 114     return (
 115         start // BLOCK_SIZE,
 116         (start + sink_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,
 117     )
```

📍 [`src/h3mlx/sparse.py:122-138`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L122-L138)
```python
 122 def sink_block_range(tokens: int, sink_start: int | None, sink_tokens: int) -> tuple[int, int]:
 123     """`interface._sink_block_range`: the key blocks [start, end) overlapping the sink, rounded outward. No sink is
 124     the empty range at the end; `sink_start=None` puts the sink at the suffix. Out-of-range sinks are refused, as
 125     `interface._validate_inputs` refuses them."""
 126     if not isinstance(sink_tokens, int) or isinstance(sink_tokens, bool):
 127         raise TypeError("sink_tokens must be an integer")
 128     if sink_start is not None and (not isinstance(sink_start, int) or isinstance(sink_start, bool)):
 129         raise TypeError("sink_start must be an integer or None")
 130     if not 0 <= sink_tokens <= tokens:
 131         raise ValueError("sink_tokens must be in [0, T]")
 132     if sink_start is not None and not (0 <= sink_start <= tokens and sink_start + sink_tokens <= tokens):
 133         raise ValueError("sink_start must be in [0, T] and sink_start + sink_tokens <= T")
 134     blocks = block_count(tokens)
 135     if not sink_tokens:
 136         return blocks, blocks
 137     start = tokens - sink_tokens if sink_start is None else sink_start
 138     return start // BLOCK, (start + sink_tokens + BLOCK - 1) // BLOCK
```
📍 [`src/h3mlx/sparse.py:116-119`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L116-L119)
```python
 116 def route_scores(q: mx.array, kc: mx.array, *, scale: float) -> mx.array:
 117     """`_forward_ptr`'s routing score: for each (query block, key block), the mean over the query block's real rows of
 118     `q_row . kc * scale * log2(e)`. (B, T, H, D), (B, NT, H, D) -> (B, NQ, NK, H) float32."""
 119     return mx.einsum("bqhd,bkhd->bqkh", block_means(q), kc.astype(mx.float32)) * (scale * LOG2E)
```
📍 [`src/h3mlx/sparse.py:152-159`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L152-L159)
```python
 152 def route(scores: mx.array, threshold: mx.array, sink_blocks: tuple[int, int] = (0, 0)) -> mx.array:
 153     """`_forward_ptr`'s `exact` mask: (B, NQ, NK, H) bool, True where the key block is attended exactly: score above
 154     the query block's threshold, a neighbour, or inside the sink's block range."""
 155     blocks = scores.shape[2]
 156     ids = mx.arange(blocks)
 157     band = mx.abs(ids[:, None] - ids[None, :]) <= 1
 158     sink = (ids >= sink_blocks[0]) & (ids < sink_blocks[1])
 159     return (scores > threshold[:, :, None, :]) | band[None, :, :, None] | sink[None, None, :, None]
```

`sink_block_range` is the same arithmetic. The sink rounds outward to whole blocks, so two tokens straddling a block
edge cover both blocks. It also validates the sink as `_validate_inputs` does: integers only, inside [0, T]. The routing score and the `exact` mask
are the first lines of the forward's loop over key groups (§5): `tl.sum(scores, axis=0) / q_len > route_threshold`,
or a neighbour, or the sink. The port forms the score as the float32 query-block centroid dotted with `kc`. That is
equal in exact arithmetic to the kernel's mean of per-row dot products, and differs only in the order of the float32
sums. So the fixture test compares routing away from a 10⁻³ margin, where either order may round a near-tie the other
way (§9).

## 5. The attention: an online softmax upstream, dense masks in the reference

📍 [`Sana:techniques/sparse_backends/sol_attn/triton_ref/fwd.py:177-363`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/techniques/sparse_backends/sol_attn/triton_ref/fwd.py#L177-L363)
```python
 177 @triton.autotune(
 178     configs=[
 179         triton.Config({"BV": 128}, num_warps=4, num_stages=1),
 180         triton.Config({"BV": 128}, num_warps=8, num_stages=1),
 181         triton.Config({"BV": 128}, num_warps=4, num_stages=2),
 182         triton.Config({"BV": 64}, num_warps=4, num_stages=1),
 183     ],
 184     key=["T"],
 185 )
 186 @triton.jit
 187 def _forward_ptr(
 188     q_ptr,
 189     k_ptr,
 190     v_ptr,
 191     kc_ptr,
 192     vc_ptr,
 193     threshold_ptr,
 194     o_ptr,
 195     scale,
 196     T,
 197     NPAD,
 198     sink_start_block,
 199     sink_end_block,
 200     HAS_SINK: tl.constexpr,
 201     H: tl.constexpr,
 202     D: tl.constexpr,
 203     NT: tl.constexpr,
 204     BV: tl.constexpr,
 205     BLOCK_SIZE: tl.constexpr,
 206     GROUP_SIZE: tl.constexpr,
 207 ):
 208     v_tile, q_block, batch_head = (
 209         tl.program_id(0),
 210         tl.program_id(1),
 211         tl.program_id(2),
 212     )
 213     batch, head = batch_head // H, batch_head % H
 214     group_offsets = tl.max_contiguous(
 215         tl.arange(0, GROUP_SIZE),
 216         GROUP_SIZE,
 217     )
 218     token_offsets = tl.max_contiguous(
 219         tl.arange(0, BLOCK_SIZE),
 220         BLOCK_SIZE,
 221     )
 222     dims = tl.arange(0, D)
 223     value_dims = v_tile * BV + tl.arange(0, BV)
 224     q_tokens = q_block * BLOCK_SIZE + token_offsets
 225     q_valid = q_tokens < T
 226     q_offsets = (
 227         ((batch * T + q_tokens[:, None]).to(tl.int64) * H + head) * D
 228         + dims[None, :]
 229     )
 230     q = tl.load(q_ptr + q_offsets, mask=q_valid[:, None], other=0.0)
 231     q_len = tl.minimum(BLOCK_SIZE, T - q_block * BLOCK_SIZE).to(tl.float32)
 232
 233     output = tl.zeros([BLOCK_SIZE, BV], dtype=tl.float32)
 234     row_sum = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
 235     row_max = tl.full((BLOCK_SIZE,), -float("inf"), tl.float32)
 236     scale_log2 = scale * 1.4426950408889634
 237     route_threshold = tl.load(
 238         threshold_ptr + (batch * NT + q_block) * H + head
 239     )
 240
 241     for group_start in range(0, NT, GROUP_SIZE):
 242         block_indices = group_start + group_offsets
 243         valid = block_indices < NT
 244         kc_offsets = (
 245             ((batch * NPAD + block_indices[:, None]) * H + head) * D
 246             + dims[None, :]
 247         )
 248         vc_offsets = (
 249             ((batch * NPAD + block_indices[:, None]) * H + head) * D
 250             + value_dims[None, :]
 251         )
 252         kc = tl.load(kc_ptr + kc_offsets)
 253         vc = tl.load(vc_ptr + vc_offsets)
 254         scores = tl.dot(q, kc.T).to(tl.float32) * scale_log2
 255         exact = (
 256             (tl.sum(scores, axis=0) / q_len > route_threshold)
 257             | (tl.abs(q_block - block_indices) <= 1)
 258         )
 259         if HAS_SINK:
 260             exact = exact | (
 261                 (block_indices >= sink_start_block)
 262                 & (block_indices < sink_end_block)
 263             )
 264         exact = exact & valid
 265
 266         approximate = valid & ~exact
 267         has_approximate = tl.sum(approximate.to(tl.int32), axis=0) > 0
 268         approximate_scores = tl.where(
 269             approximate[None, :],
 270             scores,
 271             -float("inf"),
 272         )
 273         safe_scores = tl.where(has_approximate, approximate_scores, 0.0)
 274         candidate_max = tl.maximum(row_max, tl.max(safe_scores, axis=1))
 275         new_max = tl.where(has_approximate, candidate_max, row_max)
 276         alpha = tl.math.exp2(
 277             tl.where(has_approximate, row_max - new_max, 0.0)
 278         )
 279         probability = tl.math.exp2(
 280             safe_scores
 281             - tl.where(has_approximate, new_max, 0.0)[:, None]
 282         )
 283         probability = tl.where(
 284             has_approximate & approximate[None, :],
 285             probability,
 286             0.0,
 287         )
 288         output = output * alpha[:, None] + tl.dot(
 289             probability.to(vc.dtype),
 290             vc,
 291         )
 292         lengths = tl.minimum(
 293             BLOCK_SIZE,
 294             tl.maximum(0, T - block_indices * BLOCK_SIZE),
 295         ).to(tl.float32)
 296         row_sum = row_sum * alpha + tl.sum(
 297             probability * lengths[None, :],
 298             axis=1,
 299         )
 300         row_max = new_max
 301
 302         exact_offsets = tl.where(exact, group_offsets, GROUP_SIZE)
 303         num_exact = tl.sum(exact.to(tl.int32), axis=0)
 304         for _ in range(num_exact):
 305             offset = tl.min(exact_offsets)
 306             block = group_start + offset
 307             exact_offsets = tl.where(
 308                 group_offsets == offset,
 309                 GROUP_SIZE,
 310                 exact_offsets,
 311             )
 312             kv_tokens = block * BLOCK_SIZE + token_offsets
 313             kv_valid = kv_tokens < T
 314             k_offsets = (
 315                 ((batch * T + kv_tokens[:, None]).to(tl.int64) * H + head)
 316                 * D
 317                 + dims[None, :]
 318             )
 319             k = tl.load(
 320                 k_ptr + k_offsets,
 321                 mask=kv_valid[:, None],
 322                 other=0.0,
 323             )
 324             exact_scores = tl.dot(q, k.T).to(tl.float32) * scale_log2
 325             exact_scores += tl.where(
 326                 kv_valid[None, :],
 327                 0.0,
 328                 -float("inf"),
 329             )
 330             new_max = tl.maximum(row_max, tl.max(exact_scores, axis=1))
 331             alpha = tl.math.exp2(row_max - new_max)
 332             exact_probability = tl.math.exp2(
 333                 exact_scores - new_max[:, None]
 334             )
 335             row_sum = row_sum * alpha + tl.sum(
 336                 exact_probability,
 337                 axis=1,
 338             )
 339             v_offsets = (
 340                 ((batch * T + kv_tokens[:, None]).to(tl.int64) * H + head)
 341                 * D
 342                 + value_dims[None, :]
 343             )
 344             v = tl.load(
 345                 v_ptr + v_offsets,
 346                 mask=kv_valid[:, None],
 347                 other=0.0,
 348             )
 349             output = output * alpha[:, None] + tl.dot(
 350                 exact_probability.to(v.dtype),
 351                 v,
 352             )
 353             row_max = new_max
 354
 355     output_offsets = (
 356         ((batch * T + q_tokens[:, None]).to(tl.int64) * H + head) * D
 357         + value_dims[None, :]
 358     )
 359     tl.store(
 360         o_ptr + output_offsets,
 361         (output / row_sum[:, None]).to(tl.bfloat16),
 362         mask=q_valid[:, None],
 363     )
```

One Triton program per (value tile, query block, batch-head). It walks the key blocks in groups of 32. For each group,
it first folds the *approximated* blocks into the online softmax as one token each: the probability goes times `vc`
(the sum) into the output, and times the block's length into the normaliser. Then it walks the group's *exact* blocks
one at a time, as flash attention does. Probabilities are rounded to bf16 before each value product.

📍 [`src/h3mlx/sparse.py:188-225`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L188-L225)
```python
 188 def sol_attn_reference(q: mx.array, k: mx.array, v: mx.array, *, scale: float | None = None, tau: float = 1.0,
 189                        thresh_type: str = "diag", sink_tokens: int = 0, sink_start: int | None = None,
 190                        exact: mx.array | None = None) -> mx.array:
 191     """Sol-Attn on (B, T, H, D), in float32 with dense masks; returns q's dtype.
 192
 193     `exact` (B, NQ, NK, H) bool overrides the routing (for tests that pin it); by default it is `routing(...)`. Each
 194     query row's softmax runs over the keys of its exact blocks (`scale`-scaled scores) and, for each other block j, one
 195     token with score `q_row . kc_j * scale`, log-weight `log(length_j)` and value `vc_j / length_j`: the same terms
 196     `_forward_ptr` accumulates online (it rounds probabilities to bf16 before the value products; this does not)."""
 197     b, t, h, d = q.shape
 198     if k.shape != q.shape or v.shape != q.shape:
 199         raise ValueError("q, k and v must share the shape (batch, tokens, heads, head_dim)")
 200     scale = d ** -0.5 if scale is None else float(scale)
 201     fn = threshold_fn(thresh_type)
 202     kc, vc = summarize_kv(k, v)
 203     if exact is None:
 204         threshold = fn(q, kc, scale=scale, tau=tau)
 205         exact = route(route_scores(q, kc, scale=scale), threshold, sink_block_range(t, sink_start, sink_tokens))
 206     else:
 207         check_exact(exact, b, t, h)
 208     blocks = block_count(t)
 209     lengths = block_lengths(t)
 210
 211     qf, kf, vf = (x.astype(mx.float32).transpose(0, 2, 1, 3) for x in (q, k, v))  # (B, H, T, D)
 212     kcf = kc.astype(mx.float32).transpose(0, 2, 1, 3)  # (B, H, NT, D)
 213     vcm = (vc.astype(mx.float32) / lengths[None, :, None, None]).transpose(0, 2, 1, 3)
 214     ex = exact.transpose(0, 3, 1, 2)  # (B, H, NQ, NK)
 215     row_mask = mx.repeat(mx.repeat(ex, BLOCK, axis=2), BLOCK, axis=3)[:, :, :t, :t]  # (B, H, T, T)
 216     block_of_row = mx.repeat(ex, BLOCK, axis=2)[:, :, :t, :]  # (B, H, T, NK)
 217
 218     neg = mx.array(-float("inf"), dtype=mx.float32)
 219     s_exact = mx.where(row_mask, (qf @ kf.swapaxes(-1, -2)) * scale, neg)
 220     s_approx = mx.where(block_of_row, neg, (qf @ kcf.swapaxes(-1, -2)) * scale + mx.log(lengths)[None, None, None])
 221     logits = mx.concatenate([s_exact, s_approx], axis=-1)
 222     p = mx.softmax(logits, axis=-1, precise=True)
 223     out = p[..., :t] @ vf + p[..., t:] @ vcm
 224     del blocks
 225     return out.transpose(0, 2, 1, 3).astype(q.dtype)
```

The port's reference computes the same softmax in one piece, in float32, with dense masks. For each query row:
- logits over all T keys, masked to the row's exact blocks;
- logits over the NT summary tokens, masked to the others, plus `log(len_j)`;
- one softmax over both, then the value products (`v` for keys, `vc_j / len_j` for summary tokens).

`len · exp(s) = exp(s + log len)` makes it the same sum as the kernel's. It is O(T²) in memory: a test oracle, not
a path for native sizes.

**The tie.** `tests/sol_attn_transcription.py` keeps the Triton kernel's structure on purpose: the 32-block groups,
the approximate-then-exact order, `exp2`, float32 accumulators, the bf16 rounding of probabilities. That makes it a
second formulation that shares no code with the reference:

📍 [`tests/sol_attn_transcription.py:87-163`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/tests/sol_attn_transcription.py#L87-L163)
```python
  87 def forward(q, k, v, *, scale=None, tau=1.0, thresh_type="diag", sink_tokens=0, sink_start=None):
  88     """`sol_attn` through `_forward_ptr`, one (batch, head, query block) program at a time. Returns (out bf16 BTHD,
  89     exact (B, NQ, NK, H) bool as the kernel decided it)."""
  90     b_, t, h_, d = q.shape
  91     scale = d ** -0.5 if scale is None else float(scale)
  92     nt = math.ceil(t / BLOCK)
  93     kc, vc = reduce_kv(k, v)
  94     threshold = (exact_threshold if thresh_type == "exact" else diag_threshold)(q, kc, scale=scale, tau=tau)
  95     sink0, sink1 = sink_block_range(t, sink_start, sink_tokens)
  96     has_sink = sink_tokens > 0
  97     scale_log2 = scale * LOG2E
  98     out = torch.zeros_like(q)
  99     decided = torch.zeros((b_, nt, nt, h_), dtype=torch.bool)
 100     group_offsets = torch.arange(GROUP)
 101     token_offsets = torch.arange(BLOCK)
 102
 103     def rows(x, b, h, start):
 104         """A 64-row block of x[b, :, h], rows past T zero (the masked load's other=0.0)."""
 105         block = torch.zeros((BLOCK, d), dtype=x.dtype)
 106         n = min(BLOCK, t - start)
 107         block[:n] = x[b, start:start + n, h]
 108         return block
 109
 110     for b in range(b_):
 111         for h in range(h_):
 112             for qb in range(nt):
 113                 qblk = rows(q, b, h, qb * BLOCK).float()
 114                 q_len = float(min(BLOCK, t - qb * BLOCK))
 115                 output = torch.zeros((BLOCK, d), dtype=torch.float32)
 116                 row_sum = torch.zeros(BLOCK, dtype=torch.float32)
 117                 row_max = torch.full((BLOCK,), -float("inf"))
 118                 route_threshold = threshold[b, qb, h]
 119                 for group_start in range(0, nt, GROUP):
 120                     idx = group_start + group_offsets
 121                     valid = idx < nt
 122                     kc_g = torch.zeros((GROUP, d), dtype=torch.bfloat16)
 123                     vc_g = torch.zeros((GROUP, d), dtype=torch.bfloat16)
 124                     n_valid = int(valid.sum())
 125                     kc_g[:n_valid] = kc[b, group_start:group_start + n_valid, h]
 126                     vc_g[:n_valid] = vc[b, group_start:group_start + n_valid, h]
 127                     scores = (qblk @ kc_g.float().T) * scale_log2  # (64, 32)
 128                     exact = (scores.sum(0) / q_len > route_threshold) | ((qb - idx).abs() <= 1)
 129                     if has_sink:
 130                         exact = exact | ((idx >= sink0) & (idx < sink1))
 131                     exact = exact & valid
 132                     decided[b, qb, idx[valid], h] = exact[valid]
 133
 134                     approximate = valid & ~exact
 135                     has_approximate = bool(approximate.any())
 136                     approximate_scores = torch.where(approximate[None, :], scores, torch.tensor(-float("inf")))
 137                     safe = approximate_scores if has_approximate else torch.zeros_like(scores)
 138                     new_max = torch.maximum(row_max, safe.max(1).values) if has_approximate else row_max
 139                     alpha = torch.exp2(row_max - new_max) if has_approximate else torch.ones(BLOCK)
 140                     probability = torch.exp2(safe - (new_max if has_approximate else torch.zeros(BLOCK))[:, None])
 141                     probability = torch.where(approximate[None, :] & has_approximate, probability,
 142                                               torch.zeros_like(probability))
 143                     output = output * alpha[:, None] + probability.to(torch.bfloat16).float() @ vc_g.float()
 144                     lengths = torch.clamp(t - idx * BLOCK, min=0, max=BLOCK).float()
 145                     row_sum = row_sum * alpha + (probability * lengths[None, :]).sum(1)
 146                     row_max = new_max
 147
 148                     for offset in torch.nonzero(exact).flatten().tolist():  # ascending, as tl.min picks them
 149                         kv_start = (group_start + offset) * BLOCK
 150                         kv_valid = (kv_start + token_offsets) < t
 151                         kblk = rows(k, b, h, kv_start).float()
 152                         vblk = rows(v, b, h, kv_start)
 153                         es = (qblk @ kblk.T) * scale_log2
 154                         es = es + torch.where(kv_valid[None, :], 0.0, -float("inf"))
 155                         new_max = torch.maximum(row_max, es.max(1).values)
 156                         alpha = torch.exp2(row_max - new_max)
 157                         ep = torch.exp2(es - new_max[:, None])
 158                         row_sum = row_sum * alpha + ep.sum(1)
 159                         output = output * alpha[:, None] + ep.to(torch.bfloat16).float() @ vblk.float()
 160                         row_max = new_max
 161                 n = min(BLOCK, t - qb * BLOCK)
 162                 out[b, qb * BLOCK:qb * BLOCK + n, h] = (output / row_sum[:, None]).to(torch.bfloat16)[:n]
 163     return out, decided
```

`test_reference_matches_the_kernel_transcription` requires the two to make the **same routing decisions, block for
block**, and outputs within 4·10⁻³ relative L2 (the bf16 probabilities upstream). It covers τ 0, 1 and 3, prefix,
suffix and straddling sinks, a non-default scale, two batches, the exact threshold, and ragged tails of 1, 9, 40 and
63 rows.

## 6. The fused kernel: Sol-Attn on MLX's own attention tiles

The speed comes from one Metal kernel. It is MLX's `steel_attention`
([steel_attention.h at v0.32.4](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h#L295-L537),
the kernel behind `mx.fast.scaled_dot_product_attention` for head dimension 128) with its key loop replaced by the
two kinds of key block. Its headers are inlined from the installed wheel, so the tiles, loaders and MMA fragments are
byte for byte the ones MLX's dense attention runs:

📍 [`src/h3mlx/sparse_metal.py:37-54`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse_metal.py#L37-L54)
```python
  37 @lru_cache(maxsize=1)
  38 def steel_header() -> str:
  39     """MLX's steel attention headers, `#include`s inlined from the installed wheel (each file once, the custom-kernel
  40     prelude's files skipped). Ends in a newline: the generated kernel follows it directly."""
  41     root = Path(os.path.dirname(os.path.dirname(mx.__file__))) / "mlx" / "include"
  42     seen: set[str] = set()
  43
  44     def inline(rel: str) -> str:
  45         if rel in seen or rel in _PRELUDE:
  46             return ""
  47         seen.add(rel)
  48         out = []
  49         for line in (root / rel).read_text().splitlines():
  50             m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
  51             out.append(inline(m.group(1)) if m else ("" if line.strip() == "#pragma once" else line))
  52         return "\n".join(out)
  53
  54     return inline("mlx/backend/metal/kernels/steel/attn/attn.h") + "\n"
```
📍 [`src/h3mlx/sparse_metal.py:79-119`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse_metal.py#L79-L119)
```python
  79 def sol_attn_fused(q: mx.array, k: mx.array, v: mx.array, *, scale: float | None = None, tau: float = 1.0,
  80                    thresh_type: str = "diag", sink_tokens: int = 0, sink_start: int | None = None,
  81                    exact: mx.array | None = None, first_query_row: int = 0, stats: dict | None = None) -> mx.array:
  82     """Sol-Attn on (B, T, H, 128) bf16 in one kernel launch (plus the routing, in MLX ops). `exact` overrides the
  83     routing; rows before `first_query_row`, rounded down to a 32-row tile, are not computed (zero), for a caller that
  84     overwrites them (the dense prefix). `stats`, if given, receives the exact-pair density over the computed query
  85     blocks (a host sync)."""
  86     b, t, h, d = q.shape
  87     if k.shape != q.shape or v.shape != q.shape:
  88         raise ValueError("q, k and v must share the shape (batch, tokens, heads, 128)")
  89     if d != BD:
  90         raise ValueError(f"the fused kernel takes head dimension {BD}, not {d}")
  91     if first_query_row < 0:
  92         raise ValueError("first_query_row must be >= 0")
  93     if q.dtype != mx.bfloat16 or k.dtype != mx.bfloat16 or v.dtype != mx.bfloat16:
  94         raise TypeError("the fused kernel takes bf16 q, k and v")
  95     scale = d ** -0.5 if scale is None else float(scale)
  96     fn = sparse.threshold_fn(thresh_type)
  97     kc, vc = sparse.summarize_kv(k, v)
  98     if exact is None:
  99         threshold = fn(q, kc, scale=scale, tau=tau)
 100         exact = sparse.route(sparse.route_scores(q, kc, scale=scale), threshold,
 101                              sparse.sink_block_range(t, sink_start, sink_tokens))
 102     else:
 103         sparse.check_exact(exact, b, t, h)  # the kernel indexes it as (B, NQ, NK, H)
 104     nt = sparse.block_count(t)
 105     first = (int(first_query_row) // BQ) * BQ
 106     if stats is not None:  # None when every row is skipped (nothing computed, nothing to report)
 107         computed = exact[:, first // sparse.BLOCK:]
 108         stats["density"] = float(computed.astype(mx.float32).mean()) if first < t and computed.size else None
 109     dims = mx.array([t, h, nt, nt, first], dtype=mx.int32)
 110     tiles = (t + BQ - 1) // BQ
 111     (out,) = _kernel()(
 112         inputs=[q, k, v, kc, vc, exact.astype(mx.uint8), dims, mx.array([scale], dtype=mx.float32)],
 113         grid=(tiles * WM * 32, h, b),
 114         threadgroup=(WM * 32, 1, 1),
 115         output_shapes=[q.shape],
 116         output_dtypes=[mx.bfloat16],
 117         init_value=0,
 118     )
 119     return out
```

The kernel body is `src/h3mlx/kernels/sol_attn.metal`. Each threadgroup holds 32 query rows of one head, inside one
64-row routing block. So every routing decision is the same for all its threads, and the barriers inside the
data-dependent branches are uniform:

📍 [`src/h3mlx/kernels/sol_attn.metal:16-29`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L16-L29)
```text
  16   const int q_start = int(tid.x) * BQ;
  17   if (q_start + BQ <= FIRST) return;  // rows the caller recomputes (the dense prefix)
  18   const int qb = q_start / RB;  // the routing block of all 32 rows
  19   const int q_rem = min(BQ, L - q_start);
  20
  21   const long row = long(H) * BD;  // stride between rows (BTHD)
  22   const device T* Qp = Q + long(tid.z) * L * row + long(tid.y) * BD + long(q_start) * row;
  23   const device T* Kp = K + long(tid.z) * L * row + long(tid.y) * BD;
  24   const device T* Vp = V + long(tid.z) * L * row + long(tid.y) * BD;
  25   const device T* KCp = KC + long(tid.z) * NT * row + long(tid.y) * BD;
  26   const device T* VCp = VC + long(tid.z) * NT * row + long(tid.y) * BD;
  27   auto EXp = EX + ((long(tid.z) * NQB + qb) * NT) * H + tid.y;  // exact flag of key block j: EXp[j * H]; auto: MLX
  28   // passes a tiny input (a few blocks) in constant space; at H3's size it is device memory (~35 MB)
  29   device T* Op = O + long(tid.z) * L * row + long(tid.y) * BD + long(q_start) * row;
```

The 32 query rows load once, with steel's bounds-checked load on the last, short tile:

📍 [`src/h3mlx/kernels/sol_attn.metal:72-78`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L72-L78)
```text
  72   QBlockLoader loader_q(Qp, int(row), Qs, simd_group_id, simd_lane_id);
  73   threadgroup_barrier(mem_flags::mem_threadgroup);
  74   if (q_rem < BQ) {
  75     loader_q.load_safe(short2(BD, q_rem));
  76   } else {
  77     loader_q.load_unsafe();
  78   }
```

Scores for the 16 keys (or summary tokens) in threadgroup memory, as steel computes them:

📍 [`src/h3mlx/kernels/sol_attn.metal:86-100`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L86-L100)
```text
  86   // S = Q K^T for the 16 keys now in Ks, scaled to log2 units
  87   auto scores = [&]() {
  88     Stile.clear();
  89     threadgroup_barrier(mem_flags::mem_threadgroup);
  90     STEEL_PRAGMA_UNROLL
  91     for (short dd = 0; dd < TD; dd++) {
  92       simdgroup_barrier(mem_flags::mem_none);
  93       Qtile.template load<T, 1, 1, LDQ_tgp, 1>(&Qs[Qs_offset + dd * Qs_tile_stride]);
  94       Ktile.template load<T, 1, 1, LDK_tgp, 1>(&Ks[Ks_offset + dd * Ks_tile_stride]);
  95       simdgroup_barrier(mem_flags::mem_none);
  96       tile_matmad(Stile, Qtile, Ktile, Stile);
  97     }
  98     STEEL_PRAGMA_UNROLL
  99     for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) Stile.elems()[ii] *= scale;
 100   };
```

The online softmax step. It is steel's, with two additions. A masked column contributes nothing, even when a whole
group is masked: steel never meets that case, because its mask always leaves a column. And for summary tokens the
normaliser counts each column `len_j` times while the value product uses the unweighted probability, exactly as
`_forward_ptr` does:

📍 [`src/h3mlx/kernels/sol_attn.metal:104-158`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L104-L158)
```text
 104   // online softmax over Stile (masked columns already at neg_inf), then O += P V for the 16 rows now in Vs.
 105   // weighted: the normaliser counts each column `len` times (a summary token stands for its block's rows)
 106   auto accumulate = [&](thread const AccumType* col_len, bool weighted, thread const bool* col_ok) {
 107     AccumType new_max[kRowsPT], factor[kRowsPT];
 108     for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
 109     Stile.template row_reduce<MaxOp>(new_max);
 110     Stile.template row_bin_op<ExpSubOp>(new_max);
 111     STEEL_PRAGMA_UNROLL
 112     for (short j = 0; j < stile_t::kTileCols; j++) {  // a masked column contributes nothing, even when all are masked
 113       STEEL_PRAGMA_UNROLL
 114       for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
 115         const short c = sn + j * stile_t::kFragCols + jj;
 116         if (!col_ok[c]) {
 117           STEEL_PRAGMA_UNROLL
 118           for (short i = 0; i < stile_t::kTileRows; i++) Stile.frag_at(i, j)[jj] = 0;
 119         }
 120       }
 121     }
 122     for (short i = 0; i < kRowsPT; ++i) {
 123       factor[i] = fast::exp2(max_score[i] - new_max[i]);
 124       max_score[i] = new_max[i];
 125     }
 126     AccumType sum_tmp[kRowsPT] = {0};
 127     if (weighted) {
 128       Wtile = Stile;
 129       STEEL_PRAGMA_UNROLL
 130       for (short j = 0; j < stile_t::kTileCols; j++) {
 131         STEEL_PRAGMA_UNROLL
 132         for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
 133           const short c = sn + j * stile_t::kFragCols + jj;
 134           STEEL_PRAGMA_UNROLL
 135           for (short i = 0; i < stile_t::kTileRows; i++) Wtile.frag_at(i, j)[jj] *= col_len[c];
 136         }
 137       }
 138       Wtile.template row_reduce<SumOp>(sum_tmp);
 139     } else {
 140       Stile.template row_reduce<SumOp>(sum_tmp);
 141     }
 142     for (short i = 0; i < kRowsPT; ++i) sum_score[i] = sum_score[i] * factor[i] + sum_tmp[i];
 143     Otile.template row_bin_op<MulOp>(factor);
 144     threadgroup_barrier(mem_flags::mem_threadgroup);
 145     STEEL_PRAGMA_UNROLL
 146     for (short iq = 0; iq < TQ; iq++) {
 147       STEEL_PRAGMA_UNROLL
 148       for (short id = 0; id < TVh; id++) {
 149         STEEL_PRAGMA_UNROLL
 150         for (short ik = 0; ik < TK; ik++) {
 151           simdgroup_barrier(mem_flags::mem_none);
 152           Vtile.template load<T, 1, 1, LDV_tgp, 1>(&Vs[Vs_offset + ik * kFragSize * LDV_tgp + id * kFragSize]);
 153           simdgroup_barrier(mem_flags::mem_none);
 154           MMAFrag_acc_t::mma(Otile.frag_at(iq, id), Stile.frag_at(iq, ik), Vtile.frag_at(0, 0), Otile.frag_at(iq, id));
 155         }
 156       }
 157     }
 158   };
```

Columns are masked to `finite_min` before the softmax: summary tokens of exact blocks and past the last block, and
keys past T in the last block:

📍 [`src/h3mlx/kernels/sol_attn.metal:162-174`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L162-L174)
```text
 162   auto mask_columns = [&](thread const bool* col_ok) {
 163     STEEL_PRAGMA_UNROLL
 164     for (short i = 0; i < stile_t::kTileRows; i++) {
 165       STEEL_PRAGMA_UNROLL
 166       for (short j = 0; j < stile_t::kTileCols; j++) {
 167         STEEL_PRAGMA_UNROLL
 168         for (short jj = 0; jj < stile_t::MMAFrag_t::kElemCols; jj++) {
 169           const short c = sn + j * stile_t::kFragCols + jj;
 170           if (!col_ok[c]) Stile.frag_at(i, j)[jj] = neg_inf;
 171         }
 172       }
 173     }
 174   };
```

Pass one, the approximated blocks, 16 summary tokens at a time (upstream groups 32):

📍 [`src/h3mlx/kernels/sol_attn.metal:178-200`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L178-L200)
```text
 178   // 1. the approximated blocks: one summary token each, 16 at a time
 179   for (int g = 0; g < NT; g += BK) {
 180     const int g_rem = min(BK, NT - g);
 181     bool any = false;
 182     bool col_ok[BK];
 183     AccumType col_len[BK];
 184     for (short c = 0; c < BK; c++) {
 185       const int j = g + c;
 186       col_ok[c] = (j < NT) && (EXp[long(j) * H] == 0);
 187       col_len[c] = (j < NT) ? AccumType(min(RB, L - j * RB)) : AccumType(0);
 188       any = any || col_ok[c];
 189     }
 190     if (!any) continue;  // uniform: every thread reads the same flags
 191     threadgroup_barrier(mem_flags::mem_threadgroup);
 192     KBlockLoader loader_kc(KCp + long(g) * row, int(row), Ks, simd_group_id, simd_lane_id);
 193     if (g_rem < BK) loader_kc.load_safe(short2(BD, g_rem)); else loader_kc.load_unsafe();
 194     scores();
 195     mask_columns(col_ok);
 196     threadgroup_barrier(mem_flags::mem_threadgroup);
 197     VBlockLoader loader_vc(VCp + long(g) * row, int(row), Vs, simd_group_id, simd_lane_id);
 198     if (g_rem < BK) loader_vc.load_safe(short2(BV, g_rem)); else loader_vc.load_unsafe();
 199     accumulate(col_len, true, col_ok);
 200   }
```

Pass two, the exact blocks: steel's tile loop over each routed block's 64 keys, 16 at a time. The ragged last block
is masked by `load_safe` and the column mask:

📍 [`src/h3mlx/kernels/sol_attn.metal:204-222`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L204-L222)
```text
 204   // 2. the exact blocks: MLX's tile loop over their 64 keys, 16 at a time
 205   for (int j = 0; j < NT; j++) {
 206     if (EXp[long(j) * H] == 0) continue;  // uniform across the threadgroup
 207     for (int k0 = j * RB; k0 < min(L, (j + 1) * RB); k0 += BK) {
 208       const int k_rem = min(BK, L - k0);
 209       bool col_ok[BK];
 210       AccumType col_len[BK];
 211       for (short c = 0; c < BK; c++) { col_ok[c] = c < k_rem; col_len[c] = 1; }
 212       threadgroup_barrier(mem_flags::mem_threadgroup);
 213       KBlockLoader loader_k(Kp + long(k0) * row, int(row), Ks, simd_group_id, simd_lane_id);
 214       if (k_rem < BK) loader_k.load_safe(short2(BD, k_rem)); else loader_k.load_unsafe();
 215       scores();
 216       if (k_rem < BK) mask_columns(col_ok);
 217       threadgroup_barrier(mem_flags::mem_threadgroup);
 218       VBlockLoader loader_v(Vp + long(k0) * row, int(row), Vs, simd_group_id, simd_lane_id);
 219       if (k_rem < BK) loader_v.load_safe(short2(BV, k_rem)); else loader_v.load_unsafe();
 220       accumulate(col_len, false, col_ok);
 221     }
 222   }
```

Normalise and store, with steel's bounds-checked store on the last tile:

📍 [`src/h3mlx/kernels/sol_attn.metal:226-235`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/kernels/sol_attn.metal#L226-L235)
```text
 226   Otile.template row_bin_op<DivOp>(sum_score);
 227   threadgroup_barrier(mem_flags::mem_none);
 228   Op += (tm + sm) * row + sn;
 229   if (q_rem < BQ) {
 230     auto dst_tile_dims = short2(BV - sn, q_rem - (tm + sm));
 231     if (dst_tile_dims.x <= 0 || dst_tile_dims.y <= 0) return;
 232     Otile.template store_safe<T, 1, 1>(Op, int(row), dst_tile_dims);
 233   } else {
 234     Otile.template store<T, 1, 1>(Op, int(row));
 235   }
```

**What differs from upstream.**
- *Probabilities stay float32 in the value products.* The kernel uses steel's tiles with `WN = 1`, which compute in
  float32 (bf16 loads widened); Triton rounds probabilities to bf16. So the kernel sits closer to the float32
  reference than Triton does.
- *Pass order.* All summary tokens first, then all exact blocks, rather than interleaved per group of 32. The online
  softmax does not depend on order in exact arithmetic; in float32 the rescaling order differs slightly.
- *Tile sizes.* 32 query rows per threadgroup instead of 64, and 16 keys per tile, as steel runs head dim 128.
- *Masked scores.* Masked scores are `finite_min`, not −∞, as in steel.

**Rows the caller overwrites are skipped.** `first_query_row` skips whole 32-row tiles before it; the H3 policy uses
this for its dense prefix (§8).

**Tests** (`tests/test_sparse_metal.py`). Against the float32 reference: within 5·10⁻⁴ relative L2, and elementwise
within `rtol=2⁻⁷, atol=2·10⁻³`, on eleven cases like §5's: τ 0, 1 and 3; prefix, suffix and straddling sinks; two
batches; a non-default scale; the exact threshold; tails of 1, 9, 40 and 63 rows; and 31 rows, fewer than one tile.
Also a pinned mask with an all-exact summary group and a fully dense query block, the skip, and a refusal of what it
can't run. Fully routed, it matches dense attention. The input contract is tested in `tests/test_sparse.py`: the
wrapper refuses q, k, v of different shapes before anything reaches Metal, as `_validate_inputs` does, and a routing
mask that isn't a bool (B, NQ, NK, H) array (upstream has no public mask override; ours exists for tests).

## 7. A slower path from MLX ops, kept for checking

📍 [`src/h3mlx/sparse.py:228-320`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L228-L320)
```python
 228 def sol_attn_gathered(q: mx.array, k: mx.array, v: mx.array, *, scale: float | None = None, tau: float = 1.0,
 229                       thresh_type: str = "diag", sink_tokens: int = 0, sink_start: int | None = None,
 230                       exact: mx.array | None = None, budget_bytes: int = 2 << 30, first_query_block: int = 0,
 231                       stats: dict | None = None) -> mx.array:
 232     """Sol-Attn on (B, T, H, D) from MLX ops: each query block's exact key blocks are gathered next to every block's
 233     summary token and handed to `mx.fast.scaled_dot_product_attention` with an additive mask. No custom kernel, so it
 234     runs at native size today (for checking what sparse attention does to a take); its speed is not the method's.
 235
 236     Work items are (batch, head, query block) triples, sorted by how many blocks they attend exactly and cut into
 237     chunks of about `budget_bytes` of gathered keys and values, each padded only to its own largest count. The mask
 238     is bf16, as the attention requires, so each summary token's log-length weight is rounded to bf16: log 64 = 4.1589
 239     becomes 4.1562 (0.26% less weight), and a ragged last block can be off by up to half a bf16 step of its log
 240     length, 1.6% for lengths 55-63 (log 59 = 4.0775 becomes 4.0625: 1.5% less). The fused kernel weighs exactly. A
 241     chunk holds at least one item whatever `budget_bytes` says (one item's gathered keys and values: its exact-block
 242     count x 64 + NT rows of K and V), and the budget covers the gathered K and V only: the concatenated copies, the
 243     blocked q/k/v rows and the attention's own scratch come on top (measured ~2.8x the budget at T 9,018, 48 heads).
 244     Query blocks before
 245     `first_query_block` are not computed (their rows come back zero: for a caller that overwrites them). `stats`, if
 246     given, receives the exact-pair density over the computed query blocks, and the item and chunk counts."""
 247     b, t, h, d = q.shape
 248     if k.shape != q.shape or v.shape != q.shape:
 249         raise ValueError("q, k and v must share the shape (batch, tokens, heads, head_dim)")
 250     scale = d ** -0.5 if scale is None else float(scale)
 251     fn = threshold_fn(thresh_type)
 252     kc, vc = summarize_kv(k, v)
 253     if exact is None:
 254         threshold = fn(q, kc, scale=scale, tau=tau)
 255         exact = route(route_scores(q, kc, scale=scale), threshold, sink_block_range(t, sink_start, sink_tokens))
 256     else:
 257         check_exact(exact, b, t, h)
 258     if first_query_block < 0:
 259         raise ValueError("first_query_block must be >= 0")
 260     nt = block_count(t)
 261     lengths = block_lengths(t)
 262     dtype = q.dtype
 263
 264     def blocked_rows(x):  # (B, T, H, D) -> (B * H * NT, 64, D), rows past T zero
 265         x = mx.pad(x, ((0, 0), (0, nt * BLOCK - t), (0, 0), (0, 0))) if nt * BLOCK != t else x
 266         return x.reshape(b, nt, BLOCK, h, d).transpose(0, 3, 1, 2, 4).reshape(b * h * nt, BLOCK, d)
 267
 268     q_rows, k_rows, v_rows = blocked_rows(q), blocked_rows(k), blocked_rows(v)
 269     kc_bh = kc.astype(dtype).transpose(0, 2, 1, 3).reshape(b * h, nt, d)
 270     # value means: the bf16 sum divided by the length and rounded again (a second rounding on a ragged last block)
 271     vc_bh = (vc.astype(mx.float32) / lengths[None, :, None, None]).astype(dtype).transpose(0, 2, 1, 3).reshape(
 272         b * h, nt, d)
 273     log_len = mx.log(lengths).astype(dtype)
 274     neg = mx.array(-float("inf"), dtype=dtype)
 275     ex = exact.transpose(0, 3, 1, 2).reshape(b * h * nt, nt)  # item (b, h, qb) -> exact key blocks
 276     counts = ex.astype(mx.int32).sum(axis=-1)
 277     perm = mx.argsort(counts)
 278     counts_host = counts.tolist()  # one host sync
 279     perm_host = [i for i in perm.tolist() if i % nt >= first_query_block]
 280     sorted_counts = [int(counts_host[i]) for i in perm_host]
 281     block_ids = mx.arange(nt)
 282     row_offsets = mx.arange(BLOCK)
 283
 284     outs = []
 285     start = 0
 286     total = len(perm_host)
 287     chunks = 0
 288     while start < total:
 289         end = start
 290         while end < total:  # grow the chunk while its padded gathered K and V stay within the budget
 291             kmax = sorted_counts[end]
 292             if end > start and (end + 1 - start) * (kmax * BLOCK + nt) * d * 4 > budget_bytes:
 293                 break
 294             end += 1
 295         kmax = sorted_counts[end - 1]
 296         items = mx.array(perm_host[start:end])
 297         exc = ex[items]  # (N, NK)
 298         order = mx.argsort(mx.where(exc, block_ids, nt + block_ids), axis=-1)[:, :kmax]  # exact blocks first
 299         valid = mx.arange(kmax)[None, :] < counts[items][:, None]
 300         bh = items // nt
 301         gather = (bh[:, None] * nt + order).reshape(-1)
 302         n = end - start
 303         keys = mx.concatenate([k_rows[gather].reshape(n, kmax * BLOCK, d), kc_bh[bh]], axis=1)
 304         values = mx.concatenate([v_rows[gather].reshape(n, kmax * BLOCK, d), vc_bh[bh]], axis=1)
 305         key_ok = valid[:, :, None] & ((order[:, :, None] * BLOCK + row_offsets) < t)
 306         mask = mx.concatenate([mx.where(key_ok.reshape(n, kmax * BLOCK), mx.array(0, dtype=dtype), neg),
 307                                mx.where(exc, neg, log_len[None, :])], axis=1)
 308         o = mx.fast.scaled_dot_product_attention(q_rows[items][None], keys[None], values[None], scale=scale,
 309                                                  mask=mask[None, :, None, :])
 310         outs.append(o[0])
 311         mx.eval(outs[-1])  # keep one chunk's gathered keys alive at a time
 312         start = end
 313         chunks += 1
 314     out = mx.zeros((b * h * nt, BLOCK, d), dtype=dtype)
 315     if outs:
 316         out[mx.array(perm_host)] = mx.concatenate(outs, axis=0)  # back from sorted item order
 317     if stats is not None:
 318         stats.update(density=sum(sorted_counts) / (total * nt) if total else None, items=total, chunks=chunks)
 319     out = out.reshape(b, h, nt, BLOCK, d).transpose(0, 2, 3, 1, 4).reshape(b, nt * BLOCK, h, d)
 320     return out[:, :t]
```

Before the kernel existed, this path ran Sol-Attn at native size from MLX ops alone. For each (batch, head, query
block), it gathers the exact blocks' keys next to every summary token, then hands them to MLX's dense attention with
an additive mask. It is correct, but slower than dense: the gathers cost more than the skipped work. The additive mask
must be bf16, so the log-length weights are rounded, by up to 1.6% on a ragged last block (documented, and a test
bounds it). It stays as an independent second implementation, compared against the kernel's own outputs when
fixtures exist, and selectable with `--sparse-kernel gathered`.

## 8. The H3 policy: which calls, blocks and rows go sparse

NVIDIA's integration decides per call:

📍 [`Sana:models/minimax_h3/gb200/optimized/sol_attn_h3.py:199-214`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/models/minimax_h3/gb200/optimized/sol_attn_h3.py#L199-L214)
```python
 199     def _sink_range(self, text_indices, audio_indices) -> tuple[int, int]:
 200         """The contiguous KV range every query keeps exact.
 201
 202         `prefix` is everything before the target-video tail — text, any conditioning video, and
 203         audio. `text` is the reference's policy. The kernel takes any contiguous range inside
 204         `[0, T]` and applies exactness at 64-token block granularity, rounding outward: a
 205         951-token sink covers blocks [0, 15), so nine target-video keys become exact too.
 206         """
 207         if self.sink_mode == "text":
 208             if text_indices is None or text_indices.numel() == 0:
 209                 return 0, 0
 210             lo, hi = int(text_indices.min().item()), int(text_indices.max().item())
 211             if hi - lo + 1 != text_indices.numel():
 212                 raise ValueError("MiniMax-H3 text rows are not contiguous; cannot form a KV sink")
 213             return lo, hi - lo + 1
 214         return 0, int(self.video_start or 0)
```
📍 [`Sana:models/minimax_h3/gb200/optimized/sol_attn_h3.py:218-243`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/models/minimax_h3/gb200/optimized/sol_attn_h3.py#L218-L243)
```python
 218     def _declined(self, q, layer: int) -> str | None:
 219         """Why this call cannot take the sparse path, or None if it can.
 220
 221         A reason rather than a boolean, deliberately. Silent conditions once produced a row
 222         labelled `sparse` that ran entirely dense and still read like a plausible measurement.
 223         """
 224         rows_full = q.shape[0]
 225         if self.video_start is None:
 226             return "no video_start: the transformer pre-hook never saw video_indices"
 227         if self.sequence_length != rows_full:
 228             return f"sequence length {self.sequence_length} != attention rows {rows_full}"
 229         if not 0 < self.video_start < rows_full:
 230             return f"video_start {self.video_start} outside (0, {rows_full})"
 231         # The kernel's own contract, checked here so the reason names the cause.
 232         if q.dtype != torch.bfloat16:
 233             return f"kernel requires bfloat16, got {q.dtype}"
 234         if q.shape[-1] != 128:
 235             return f"kernel requires head_dim 128, got {q.shape[-1]}"
 236         # These two are the configuration asking for dense, not failures.
 237         if self.step < self.dense_steps:
 238             return "warmup_step"
 239         # `layer` is the caller's captured pre-increment index, not `self.layer`. Reading the
 240         # member here counted from 1, so `dense_layers=2` left only block 0 dense.
 241         if layer < self.dense_layers:
 242             return "dense_layer"
 243         return None
```
📍 [`Sana:models/minimax_h3/gb200/optimized/sol_attn_h3.py:245-292`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/models/minimax_h3/gb200/optimized/sol_attn_h3.py#L245-L292)
```python
 245     def __call__(self, q, k, v):
 246         """`(rows_full, heads_local, head_dim)` in, same shape out."""
 247         layer = self.layer
 248         self.layer += 1
 249
 250         reason = self._declined(q, layer)
 251         if reason is not None:
 252             if reason not in ("warmup_step", "dense_layer"):
 253                 if self.strict:
 254                     raise RuntimeError(f"sparse attention declined: {reason}")
 255                 if reason not in self.declined:
 256                     print(f"[sol_attn_h3] running dense: {reason}", flush=True)
 257             self.declined[reason] = self.declined.get(reason, 0) + 1
 258             self.dense_calls += 1
 259             return _dense(q, k, v)
 260
 261         sol_attn = _import_kernel()
 262         # The kernel wants contiguous BTHD. `ulysses_custom` hands over strided views into the
 263         # packed QKV buffer (SDPA needs only stride(-1) == 1), so this copies: three times
 264         # rows x heads_local x 128 bf16, ~68 MB each at CP=8, which is under 0.1 ms against a
 265         # 6.7 ms attention.
 266         qb, kb, vb = (x.unsqueeze(0).contiguous() for x in (q, k, v))
 267
 268         if self.gate_enabled:
 269             self._run_gate(sol_attn, qb, kb, vb)
 270         if self._density is None:
 271             self._density = _estimate_density(qb, kb, vb, tau=self.tau,
 272                                               thresh_type=self.thresh_type,
 273                                               sink_start=self.sink_start,
 274                                               sink_tokens=self.sink_tokens)
 275             print(f"[sol_attn_h3] route density {self._density}", flush=True)
 276
 277         out = sol_attn(
 278             qb, kb, vb,
 279             tau=self.tau,
 280             thresh_type=self.thresh_type,
 281             kv_splits=1,                     # B200/SM100 supports 1 only
 282             sink_start=self.sink_start,
 283             sink_tokens=self.sink_tokens,
 284         )
 285         # The sink makes the prefix exact as *keys*. Its own *queries* still route sparsely, and
 286         # the release is explicit that an MMDiT integration must recompute them densely.
 287         if self.sink_tokens:
 288             lo, hi = self.sink_start, self.sink_start + self.sink_tokens
 289             out[:, lo:hi] = _dense(qb[0, lo:hi], kb[0], vb[0]).unsqueeze(0)
 290
 291         self.sparse_calls += 1
 292         return out.squeeze(0)
```
📍 [`Sana:models/minimax_h3/gb200/optimized/sol_attn_h3.py:433-444`](https://github.com/NVlabs/Sana/blob/9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0/models/minimax_h3/gb200/optimized/sol_attn_h3.py#L433-L444)
```python
 433 def _target_video_start(video_indices, sequence_length: int) -> int:
 434     """First row of the contiguous target-video tail.
 435
 436     `video_indices` is ascending and lists the conditioning rows before the target rows, with the
 437     audio block in between, so the tail is the last contiguous run.
 438     """
 439     if video_indices is None or video_indices.numel() == 0:
 440         return sequence_length
 441     steps = video_indices[1:] - video_indices[:-1]
 442     breaks = (steps != 1).nonzero()
 443     start = int(breaks[-1].item()) + 1 if breaks.numel() else 0
 444     return int(video_indices[start].item())
```

HyperFlow's recipe, the one its README validates (video PSNR ≈ 23 dB and audio cosine 0.88 against dense):

📍 [`hyperflow:src/hyperflow_h3/sol_attn.py:54-84`](https://github.com/Video-Rebirth/hyperflow/blob/1dd2f342aba5ab51da02b62885939655e8e268da/src/hyperflow_h3/sol_attn.py#L54-L84)
```python
  54 @dataclass(frozen=True)
  55 class SolAttnRecipe:
  56     """The kernel parameters (their native names) plus our two scheduling knobs."""
  57
  58     dense_steps: int = 2
  59     dense_layers: tuple[int, ...] = (0, 1)
  60     tau: float = 1.0
  61     thresh_type: str = "diag"
  62     sink_tokens: int = 0
  63     sink_start: int | None = None  # the kernel's default: `None` places the sink tokens at the end of the sequence
  64     kv_splits: int | str = "auto"
  65
  66     def __post_init__(self) -> None:
  67         if self.dense_steps < 0:
  68             raise ValueError("`dense_steps` must be >= 0.")
  69         if self.tau < 0:
  70             raise ValueError("`tau` must be >= 0.")
  71         if self.thresh_type not in ("diag", "exact"):
  72             raise ValueError("`thresh_type` must be 'diag' or 'exact'.")
  73         if self.kv_splits != "auto" and int(self.kv_splits) not in (1, 2, 4):
  74             raise ValueError("`kv_splits` must be 'auto', 1, 2 or 4.")
  75
  76     def kernel_kwargs(self, query: torch.Tensor, accepted: frozenset[str]) -> dict[str, Any]:
  77         kwargs: dict[str, Any] = {
  78             "tau": self.tau,
  79             "thresh_type": self.thresh_type,
  80             "sink_tokens": self.sink_tokens,
  81             "sink_start": self.sink_start,
  82             "kv_splits": resolve_kv_splits(query, self.kv_splits),
  83         }
  84         return {key: value for key, value in kwargs.items() if key in accepted}
```
📍 [`hyperflow:src/hyperflow_h3/sol_attn.py:144-148`](https://github.com/Video-Rebirth/hyperflow/blob/1dd2f342aba5ab51da02b62885939655e8e268da/src/hyperflow_h3/sol_attn.py#L144-L148)
```python
 144     def use_sparse(self, step: int | None) -> bool:
 145         if step is None:
 146             # Outside a HyperFlow loop (e.g. the official blocks with HyperFlow disabled) attention stays dense.
 147             return False
 148         return step >= self.recipe.dense_steps and self.layer_index not in self.recipe.dense_layers
```

The port's policy covers both:

📍 [`src/h3mlx/sparse.py:323-330`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L323-L330)
```python
 323 def generated_video_start(layout) -> int:
 324     """The first row of the generated video in a packed `Layout`: `video_indices` lists the conditioning (reference or
 325     keyframe) rows first, `num_condition_video_rows` of them, then the generated rows. The sequence length if there
 326     are none. (`target_video_start`, NVIDIA's inference from contiguity, is wrong when no audio is generated: the
 327     generated video then directly follows the conditioning rows.)"""
 328     vi = np.asarray(layout.video_indices).reshape(-1)
 329     ncv = int(layout.num_condition_video_rows)
 330     return int(vi[ncv]) if ncv < vi.size else int(np.asarray(layout.token_tags).shape[0])
```
📍 [`src/h3mlx/sparse.py:364-380`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L364-L380)
```python
 364     def __init__(self, tau: float = 1.0, thresh_type: str = "diag", dense_steps: int = 2, dense_layers: int = 2,
 365                  sink_mode: str = "prefix", budget_bytes: int = 2 << 30, kernel: str = "fused"):
 366         threshold_fn(thresh_type)
 367         if sink_mode not in ("prefix", "text", "none"):
 368             raise ValueError("sink_mode must be 'prefix', 'text' or 'none'")
 369         if kernel not in ("fused", "gathered"):
 370             raise ValueError("kernel must be 'fused' or 'gathered'")
 371         self.kernel = kernel
 372         self.tau, self.thresh_type = float(tau), thresh_type
 373         self.dense_steps, self.dense_layers = int(dense_steps), int(dense_layers)
 374         self.sink_mode, self.budget_bytes = sink_mode, int(budget_bytes)
 375         self.step = -1
 376         self.sink = (0, 0)
 377         self.prefix = 0
 378         self.sparse_calls = 0
 379         self.dense_calls = 0
 380         self.calls: list[dict] = []
```
📍 [`src/h3mlx/sparse.py:382-398`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L382-L398)
```python
 382     def begin_call(self, step: int, total_steps: int, layout) -> "callable":
 383         """Called by `denoise` before each model call; returns `dit_forward`'s `attend_for`."""
 384         seq = int(np.asarray(layout.token_tags).shape[0])
 385         self.step = int(step)
 386         self.prefix = generated_video_start(layout)
 387         if self.sink_mode == "prefix":
 388             self.sink = (0, self.prefix)
 389         elif self.sink_mode == "none":
 390             self.sink = (0, 0)
 391         else:
 392             text = np.asarray(layout.text_indices).reshape(-1)
 393             if text.size and (text.max() - text.min() + 1 != text.size or np.unique(text).size != text.size):
 394                 raise ValueError("text rows are not contiguous; cannot form a key sink")
 395             self.sink = (int(text.min()), int(text.size)) if text.size else (0, 0)
 396         self.calls.append({"step": self.step, "of": int(total_steps), "rows": seq, "prefix_rows": self.prefix,
 397                            "sparse_blocks": 0, "density": []})
 398         return self.attend_for
```
📍 [`src/h3mlx/sparse.py:400-406`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L400-L406)
```python
 400     def attend_for(self, layer: int):
 401         from .ops import attention
 402
 403         if self.step < self.dense_steps or layer < self.dense_layers:
 404             self.dense_calls += 1
 405             return attention
 406         return self._sparse
```
📍 [`src/h3mlx/sparse.py:408-441`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/sparse.py#L408-L441)
```python
 408     def _sparse(self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None = None) -> mx.array:
 409         from .ops import attention
 410
 411         if not self.calls:
 412             raise RuntimeError("H3SparseAttention: begin_call(step, total, layout) first (denoise does)")
 413
 414         if mask is not None:  # the model passes none; a masked call has no sparse form here
 415             self.dense_calls += 1
 416             return attention(q, k, v, mask)
 417         if self.sink_mode != "none" and not 0 < self.prefix < q.shape[1]:
 418             # NVIDIA's `_declined`: dense unless the generated video starts inside the sequence (whatever the sink).
 419             # HyperFlow's processor ("none") has no such check: sparse on step and block alone.
 420             self.dense_calls += 1
 421             return attention(q, k, v)
 422         stats: dict = {}
 423         sink_start, sink_tokens = self.sink
 424         first_row = self.prefix if self.sink_mode == "prefix" else 0
 425         if self.kernel == "fused":
 426             from .sparse_metal import sol_attn_fused
 427
 428             out = sol_attn_fused(q, k, v, tau=self.tau, thresh_type=self.thresh_type, sink_start=sink_start,
 429                                  sink_tokens=sink_tokens, first_query_row=first_row, stats=stats)
 430         else:
 431             out = sol_attn_gathered(q, k, v, tau=self.tau, thresh_type=self.thresh_type, sink_start=sink_start,
 432                                     sink_tokens=sink_tokens, budget_bytes=self.budget_bytes,
 433                                     first_query_block=first_row // BLOCK, stats=stats)
 434         lo, hi = (0, self.prefix) if self.sink_mode == "prefix" else (sink_start, sink_start + sink_tokens)  # none: 0, 0
 435         if hi > lo:  # the sink is exact as keys only: its own query rows are recomputed densely
 436             out = mx.concatenate([out[:, :lo], attention(q[:, lo:hi], k, v), out[:, hi:]], axis=1)
 437         self.sparse_calls += 1
 438         self.calls[-1]["sparse_blocks"] += 1
 439         if stats.get("density") is not None:
 440             self.calls[-1]["density"].append(round(stats["density"], 4))
 441         return out
```

| | NVIDIA's H3 integration | HyperFlow's recipe | the port |
| --- | --- | --- | --- |
| dense calls | first 10 of 50 | first 2 of 8 | `dense_steps`: 2 with HyperFlow, 10 otherwise |
| dense blocks | first 2 | blocks 0 and 1 | `dense_layers=2` |
| τ, threshold | 1.0, diag | 1.0, diag | 1.0, diag |
| exact key sink | every row before the generated video (`prefix`), or the text rows (`text`) | none | `sink_mode`: `prefix` (default), `text`, `none` |
| sink rows' own queries | recomputed densely | sparse like the rest | as NVIDIA (`prefix`, `text`); sparse (`none`) |

The default is therefore **NVIDIA's prefix policy with HyperFlow's schedule**. `--sparse-sink none` with `--hyperflow`
runs HyperFlow's routing policy and schedule (without `--hyperflow` the dense calls default to NVIDIA's 10). It is the
same policy, not the same numbers: the kernel keeps its probabilities in float32 where Triton rounds them to bf16
(§6), the port accumulates the summaries in float32 before storing them in bf16 (upstream's accumulator is the open
question in §2), and `dense_layers` counts the first N blocks where HyperFlow takes any index tuple ((0, 1) is the
same). Unless the generated
video starts inside the sequence, NVIDIA's policies (`prefix`, `text`) run dense, as `_declined` does whatever the
sink. HyperFlow's processor has no such check, so `none` stays sparse on step and block alone. Under the prefix policy, the generated audio rows sit in the prefix, so their attention stays dense.
NVIDIA chose this after "one prompt whose picture scored best of its set while its dialogue fell apart".

**Departures from NVIDIA.**
- *The step.* The step comes from `denoise` (`begin_call(i, n, layout)` before each call), not inferred from the
  timestep's direction, which NVIDIA's comments show was its own source of bugs.
- *The prefix.* The prefix comes from the layout (`video_indices[num_condition_video_rows]`). NVIDIA's contiguity rule
  lands on the references' first row when no audio is generated, because the generated video then directly follows
  them (`test_the_prefix_comes_from_the_layout_even_without_generated_audio`).
- *No gate.* There is no per-shape correctness gate against dense on the real tensors. The equivalent here is
  offline: a fully routed policy run must reproduce dense within 10⁻³ relative L2 on the saved latent rows
  (`test_run_script_with_sparse_attention`; one run measured 3.4·10⁻⁵ on video and 0 on audio).

**Wiring.** `dit_forward` takes `attend_for(i)` for transformer block i; the token refiner keeps dense attention:

📍 [`src/h3mlx/ops.py:538-553`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/ops.py#L538-L553)
```python
 538     mx.eval(x)  # projections + refiner + scatter as their own graph, before the first block
 539     if cache is None:
 540         temb = two_time_embedding(timestep, endpoint, p, cfg)
 541         t_rows = timestep_indices
 542     else:
 543         if endpoint is not None or "endpoint_time_embedder.linear_1.weight" in p:
 544             raise NotImplementedError("ModulationCache is keyed by t alone; HyperFlow's tables depend on (t, r)")
 545         temb = None
 546         call_blocks, call_out = cache.call(timestep)  # this call's own tables: the same rows as computing them here
 547         t_rows = timestep_indices
 548     adaln_indices = t_rows * MODALITY_NUM + token_tags
 549     for i in range(cfg["num_layers"]):
 550         x = dit_block(x, temb, adaln_indices, rotary, _sub(p, f"transformer_blocks.{i}."), heads, hidden, eps, qk_eps,
 551                       modulation=None if cache is None else call_blocks[i],
 552                       attend=attention if attend_for is None else attend_for(i))
 553         mx.eval(x)  # one block's graph at a time: bounds activation memory at 20-50k rows
```

`denoise(..., attention=)` calls `begin_call` before each model call:

📍 [`src/h3mlx/denoise.py:148-152`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/denoise.py#L148-L152)
```python
 148         attend_for = None if attention is None else attention.begin_call(i, len(vts), layout)
 149         v_pred, a_pred = ops.dit_forward(
 150             params, cfg, video_rows[None], audio_rows[None], prompt_embeds, mx.array(uniq), mx.array(inv), **lay,
 151             cache=cache, endpoint=endpoint, attend_for=attend_for,
 152         )
```

`ref2va(..., attention=)` passes the policy
through, and `scripts/run_ref2va.py --sparse` builds it: `--sparse-tau`, `--sparse-thresh`, `--sparse-dense-steps`,
`--sparse-dense-layers`, `--sparse-sink`, `--sparse-kernel`. Each sparse step logs its blocks and mean density in
`run.json`. That step's TFLOP/s is dense-equivalent: the dense FLOP count over its time.

With an all-dense policy, `denoise` is bit-identical to `denoise` without one
(`test_denoise_with_an_all_dense_policy_is_the_dense_denoise_bit_for_bit`). The same holds for `dit_forward` with
`attend_for` returning `attention` (`test_dit_forward_attend_for_reaches_every_block_and_only_the_blocks`).

## 9. Tests and fixtures

| oracle | tests | what it pins |
| --- | --- | --- |
| the Triton transcription (§5) | `test_sparse.py`: summaries, thresholds, `reference_matches_the_kernel_transcription`, fully routed = dense, ragged tail | the maths, block-for-block routing |
| the float32 reference | `test_sparse_metal.py`, `test_gathered_*`, the policy tests | the kernel and the gathered path |
| dense attention | fully routed controls at every level, up to `run_ref2va` | nothing lost when everything routes exact |
| NVIDIA's kernel on a GPU | `test_fixtures_are_complete`, `test_summaries_thresholds_and_scores_match_the_kernel`, `test_routing_and_outputs_match_the_kernel` | the real thing; **pending the Colab run** |

The fixture script runs NVIDIA's Triton forward on every setting (required), and the CuTe dispatch where the GPU has
it (optional, after the required work). It records the preprocessing each forward consumed, thresholds at τ 0 and 1
(the mean and the spread), and every pair's routing score. Unless every required result is present and finite it
still writes the file, as a diagnostic marked incomplete, and exits 1; the notebook then declines the download. The cases cover ragged tails of 0, 1, 4, 9, 28 and 40 rows, two batches with different distributions, a
non-default scale, sinks at the start, at the end and straddling block edges, both threshold types, and high-τ
settings that must leave far blocks approximated:

📍 [`scripts/sol_attn_fixtures.py:57-61`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/scripts/sol_attn_fixtures.py#L57-L61)
```python
  57 def standard_settings(tokens: int) -> list[dict]:
  58     """tau -1000 routes every block exactly (the dense check NVIDIA's own H3 integration gates on); the sinks are not
  59     multiples of 64, so their outward rounding to blocks is exercised; tau 3 must leave blocks approximated."""
  60     prefix, suffix = max(1, (tokens * 2) // 9), max(1, tokens // 7)
  61     return [S(-1000), S(0), S(1), S(1.6), S(3, high=True), S(1, 0, prefix), S(1, None, suffix), S(1, thresh_type="exact")]
```
📍 [`scripts/sol_attn_fixtures.py:66-74`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/scripts/sol_attn_fixtures.py#L66-L74)
```python
  66 CASES = [
  67     ("g256", 256, 2, ["gaussian"], 1, None, standard_settings(256)),
  68     ("g1000", 1000, 2, ["gaussian"], 2, None, standard_settings(1000)),
  69     ("c4100", 4100, 2, ["clustered"], 3, None, standard_settings(4100)),
  70     ("c2049", 2049, 1, ["clustered"], 4, None, standard_settings(2049)),
  71     ("b777", 777, 2, ["gaussian", "clustered"], 6, 0.06,
  72      [S(-1000), S(1), S(3, high=True), S(1, 63, 2), S(1, 63, 2, thresh_type="exact"), S(1, 130, 300)]),
  73     ("c12060", 12060, 1, ["clustered"], 5, None, [S(-1000), S(1, 0, 2680), S(3, high=True)]),
  74 ]
```

`scripts/sol_attn_fixtures.ipynb` (built by `scripts/build_sol_attn_notebook.py`) runs the script unchanged on Colab.
It checks the embedded script's sha256, preflights the kernel in a fresh interpreter, and downloads only a complete
file.

The two tests that compare against the archive:

📍 [`tests/test_sparse.py:247-273`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/tests/test_sparse.py#L247-L273)
```python
 247 @needs_fixtures
 248 def test_summaries_thresholds_and_scores_match_the_kernel():
 249     z, meta = load_fixtures()
 250     prep_path = meta["triton_forward_preprocessing"]
 251     for case in meta["cases"]:
 252         name, blocks, scale = case["name"], case["blocks"], case["scale"]
 253         q, k, v = (bf16(z[f"{name}/{x}"]) for x in "qkv")
 254         kc, vc = sparse.summarize_kv(k, v)
 255         for p in case["prepare"]:
 256             if p.get("path") != prep_path or "error" in p:
 257                 continue
 258             tag = p["tag"]
 259             # `_reduce_kv_kernel` calls tl.sum on bf16 values, which reduces in bf16; this
 260             # port sums in float32. So the summaries may sit a few bf16 steps apart: bounded here, reported if not equal
 261             for field, ours in (("kc", kc), ("vc", vc)):
 262                 theirs = to_np(bf16(z[f"{tag}/{field}"])[:, :blocks])
 263                 mine = to_np(ours)
 264                 np.testing.assert_allclose(mine, theirs, rtol=2 ** -5, atol=2 ** -5 * np.abs(theirs).max(),
 265                                            err_msg=f"{tag}/{field}")
 266             # the threshold formula on the kernel's own summaries, so the summation question above can't leak in
 267             their_kc = bf16(z[f"{tag}/kc"])[:, :blocks]
 268             fn = sparse.threshold_fn(p["thresh_type"])
 269             got = to_np(fn(q, their_kc, scale=scale, tau=p["tau"]))
 270             np.testing.assert_allclose(got, z[f"{tag}/threshold"][:, :blocks], rtol=1e-4, atol=1e-4, err_msg=tag)
 271         their_kc = bf16(z[f"{name}/prepare/{prep_path}/diag/tau0/kc"])[:, :blocks]  # what the scores were made from
 272         np.testing.assert_allclose(to_np(sparse.route_scores(q, their_kc, scale=scale)), z[f"{name}/score"],
 273                                    rtol=1e-4, atol=1e-4, err_msg=name)
```
📍 [`tests/test_sparse.py:276-332`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/tests/test_sparse.py#L276-L332)
```python
 276 @needs_fixtures
 277 def test_routing_and_outputs_match_the_kernel():
 278     """Per run, the kernel's routing rebuilt from the fixture's own scores and thresholds (mean + tau * std, from its
 279     tau 0 and tau 1 thresholds): ours must agree on every pair decided by more than MARGIN, and the reference, run
 280     on that same mask, must match the kernel's output on every query block with no pair inside the margin (where the
 281     two float32 sums may round either way, and one flipped block moves the output by tens of percent)."""
 282     from h3mlx import sparse_metal
 283
 284     MARGIN = 1e-3
 285     z, meta = load_fixtures()
 286     prep = meta["triton_forward_preprocessing"]
 287     compared = 0
 288     for case in meta["cases"]:
 289         name, scale, t, nt = case["name"], case["scale"], case["tokens"], case["blocks"]
 290         q, k, v = (bf16(z[f"{name}/{x}"]) for x in "qkv")
 291         score = z[f"{name}/score"]  # (B, NQ, NK, H)
 292         ids = np.arange(nt)
 293         band = (np.abs(ids[:, None] - ids[None, :]) <= 1)[None, :, :, None]
 294         for run in case["runs"]:
 295             if "error" in run or run["backend"] != "triton":
 296                 continue
 297             tag = f"{name}/prepare/{prep}/{run['thresh_type']}"
 298             mean = z[f"{tag}/tau0/threshold"][:, :nt]
 299             thr = mean + run["tau"] * (z[f"{tag}/tau1/threshold"][:, :nt] - mean)  # (B, NQ, H)
 300             s0, s1 = run["sink_block_range"]  # as `interface._sink_block_range` gave it on the GPU
 301             assert sparse.sink_block_range(t, run["sink_start"], run["sink_tokens"]) == (s0, s1), run["tag"]
 302             sink = ((ids >= s0) & (ids < s1))[None, None, :, None]
 303             forced = band | sink
 304             kernel_route = (score > thr[:, :, None, :]) | forced
 305             near = (np.abs(score - thr[:, :, None, :]) <= MARGIN) & ~forced
 306             ours = np.array(sparse.routing(q, k, scale=scale, tau=run["tau"], thresh_type=run["thresh_type"],
 307                                            sink_tokens=run["sink_tokens"], sink_start=run["sink_start"]))
 308             disagree = (ours != kernel_route) & ~near
 309             assert not disagree.any(), (run["tag"], int(disagree.sum()))
 310             want = to_np(bf16(z[run["tag"] + "/out"]))
 311             clean_blocks = ~near.any(axis=2)  # (B, NQ, H): query blocks with no pair inside the margin
 312             assert clean_blocks.mean() > 0.5, (run["tag"], clean_blocks.mean())
 313             shared = mx.array(kernel_route)
 314             for label, fn, bound in (
 315                 ("reference", sparse.sol_attn_reference, 4e-3),
 316                 ("fused", sparse_metal.sol_attn_fused, 4e-3),
 317                 ("gathered", sparse.sol_attn_gathered, 2e-2),  # bf16 log-length weights, documented
 318             ):
 319                 got = to_np(fn(q, k, v, scale=scale, exact=shared))
 320                 for b in range(want.shape[0]):  # per query block, so one bad block (the ragged tail) can't hide
 321                     for qb in range(nt):
 322                         rows = slice(qb * 64, min(t, qb * 64 + 64))
 323                         for h in range(want.shape[2]):
 324                             if not clean_blocks[b, qb, h]:
 325                                 continue
 326                             err = rel_l2(got[b, rows, h], want[b, rows, h])
 327                             assert err < 4 * bound, (run["tag"], label, b, qb, h, err)
 328                 clean_rows = np.repeat(clean_blocks, 64, axis=1)[:, :t]
 329                 err = rel_l2(got[clean_rows], want[clean_rows])
 330                 assert err < bound, (run["tag"], label, err)
 331             compared += 1
 332     assert compared > 0
```

**A dry run before Colab.** `tests/test_sol_attn_fixtures_dry.py` runs the fixture script on CPU against a stand-in
`sol_attn` (the transcription behind NVIDIA's function signatures), then runs the three fixture tests on that archive.
It says nothing about NVIDIA's kernel, and it covers only the CPU pointer path (the stand-in supplies neither the TMA
preprocessing nor CuTe). It proves that path through the script and the tests runs and that they agree on the
archive's layout, including the keys required by each test. A dry-run archive is marked as one, and every fixture test refuses it (`load_fixtures`).

## 10. Measurements

- **Routing density on H3's own activations** (M3 Ultra, native 1344×768, 158 frames, 50,266 rows, three calls, 150
  block records; a probe that wraps the dense run without changing it). Exact pairs, mean over all blocks and calls, at τ 0.7 / 1.0 / 1.3 / 1.6 / 2.0: 33.6% / 27.4% / 22.4% / 18.5% /
  14.8%. Per block 24-32% at τ 1.0, highest in blocks 0-1; the three calls agree to 0.002. The probe's sink was the
  text and reference rows (37 blocks); the prefix policy also sinks the generated audio rows (about 8 more blocks,
  roughly +1% density).
- **The kernel alone** (`scripts/bench_sol_attn.py`; M2 Max, MLX 0.32.4, 8 heads, random bf16, a pinned mask of
  ~27% plus the neighbour band, warm, wall time per call). The pinned mask leaves out the thresholds and routing (MLX
  ops before the launch) and the policy's dense prefix rows; the block summaries are included (the wrapper computes
  them on every call, for the summary tokens). The takes below include everything. Against `mx.fast.scaled_dot_product_attention`: 0.354× at
  12,060 rows (33 vs 94 ms), 0.352× at 24,048 (126 vs 357 ms), 0.341× at 50,266 (516 vs 1,516 ms).
- **Takes on an M3 Ultra** (a take reusing a reference audio track, seed 1, HyperFlow; only `--sparse` added; dense
  baselines at the
  commit before the port):

| take | sparse path | luma PSNR vs dense | audio cosine | time per call after the dense calls |
| --- | --- | --- | --- | --- |
| 512×288 | gathered (110 GB cap; the baseline had 120) | 24.0 dB (min 20.4) | 0.9998 | 58.5 s vs 30.0 s (0.51×) |
| 512×288 | fused | 24.2 dB (min 21.9) | 0.9998 | 28.4 s vs 30.0 s (1.06×; attention is a small share at this size, 43% exact) |
| 1344×768 | fused | 27.6 dB (min 25.0) | 0.9997 | 217.2 s vs 352.4 s (1.62×): the whole take 50.3 → 36.7 min (denoise 2,823 → 2,010 s); peak process memory the same (71.3 GB), as is the peak MLX allocation (86.3 GB, in the denoise) |

PSNR here runs from 24 dB (288p) to 27.6 dB (native); HyperFlow reports about 23 dB for its recipe. It says the pixels differ, not which take is
better: that call is made by eye, and on a clip with more motion than a front-on portrait.