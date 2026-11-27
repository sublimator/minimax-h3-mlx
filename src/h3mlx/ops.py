"""MiniMax H3 transformer ops in MLX, one function per op.

Each op names the diffusers 0.42.1 code it mirrors (`transformer_minimax_h3.py` unless said otherwise). Weights are
passed in as arrays so the tests can copy them from a small randomly initialised torch module.
"""

import math

import mlx.core as mx
import numpy as np

MODALITY_NUM = 3  # 0 video, 1 text, 2 audio (MINIMAX_H3_MODALITY_NUM)


# --- rotary embedding (MiniMaxH3RotaryPosEmbed, _apply_rotary_emb) --------------------------------------------------


def rope_inv_freq(rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> mx.array:
    """Built in numpy float32: bit-identical to torch's `theta ** (arange / 2f)`; MLX's pow is 1 ulp off at f=16."""
    exps = np.arange(0, 2 * rope_freq_dim, 2, dtype=np.float32) / np.float32(2 * rope_freq_dim)
    return mx.array((np.float32(1) / np.power(np.float32(rope_theta), exps)).astype(np.float32))


def rope_cos_sin(position_ids: mx.array, inv_freq: mx.array) -> tuple[mx.array, mx.array]:
    """(seq, 3) positions -> cos, sin of shape (seq, 2 * 3 * rope_freq_dim), float32."""
    pos = position_ids.astype(mx.float32)
    freqs = pos[:, :, None] * inv_freq[None, None, :]  # (seq, 3, f)
    freqs = freqs.reshape(pos.shape[0], -1)  # t block, h block, w block
    freqs = mx.concatenate([freqs, freqs], axis=-1)
    return mx.cos(freqs), mx.sin(freqs)


def apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x: (batch, seq, heads, head_dim); rotates the leading cos.shape[-1] channels (rotate_half), passes the rest."""
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    c = cos.astype(x.dtype)[None, :, None, :]
    s = sin.astype(x.dtype)[None, :, None, :]
    x1, x2 = xr[..., : rot // 2], xr[..., rot // 2 :]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    return mx.concatenate([xr * c + rotated * s, xp], axis=-1)


# --- norms and AdaLN ---------------------------------------------------------------------------------------------


def rms_norm(x: mx.array, weight: mx.array | None, eps: float) -> mx.array:
    """torch.nn.RMSNorm over the last axis. Output keeps x's dtype, as torch does with a wider affine weight."""
    if weight is None:
        weight = mx.ones((x.shape[-1],), dtype=x.dtype)
    return mx.fast.rms_norm(x, weight, eps).astype(x.dtype)


def silu(x: mx.array) -> mx.array:
    """torch's silu rounds once: compute in float32, cast back (a bf16 x * sigmoid(x) is off by one ulp at ~30% of
    inputs)."""
    xf = x.astype(mx.float32)
    return (xf * mx.sigmoid(xf)).astype(x.dtype)


class QuantizedWeight:
    """A Linear weight kept by `mx.quantize` (affine: per-group scales and biases over `group_size` inputs), applied
    with `mx.quantized_matmul`. `shape` and `dtype` are the original (out, in) weight's, so code that reads them keeps
    working. Ours, not the reference's: the release and diffusers run the transformer in bf16."""

    def __init__(self, w: mx.array, bits: int, group_size: int = 64):
        self.shape, self.dtype, self.bits, self.group_size = tuple(w.shape), w.dtype, bits, group_size
        self.wq, self.scales, self.biases = mx.quantize(w, group_size=group_size, bits=bits)

    @property
    def nbytes(self) -> int:
        return self.wq.nbytes + self.scales.nbytes + self.biases.nbytes

    def apply(self, x: mx.array) -> mx.array:
        """`x @ w.T` with the dequantized matrix, computed in the dtype the dense product would promote to: the input,
        scales and biases are cast together (nothing at all when they already match, as in the release's bf16 path),
        so a wider input is never narrowed first and the result's dtype is the dense one's."""
        ct = _promoted(x.dtype, self.dtype)
        s, b = (self.scales, self.biases) if ct == self.dtype else (self.scales.astype(ct), self.biases.astype(ct))
        return mx.quantized_matmul(x.astype(ct), self.wq, s, b, transpose=True, group_size=self.group_size,
                                   bits=self.bits)


_PROMOTED: dict = {}


def _promoted(a, b):
    """The dtype MLX gives `a op b` (MLX has no public promote_types); memoised, so it costs one tiny op per pair."""
    if (a, b) not in _PROMOTED:
        _PROMOTED[(a, b)] = (mx.zeros((1,), dtype=a) + mx.zeros((1,), dtype=b)).dtype
    return _PROMOTED[(a, b)]


def linear(x: mx.array, w, b: mx.array | None = None) -> mx.array:
    """torch.nn.Linear: w is (out, in), or a `QuantizedWeight`."""
    y = w.apply(x) if isinstance(w, QuantizedWeight) else x @ w.T
    return y + b if b is not None else y


def times_scalar(x: mx.array, s) -> mx.array:
    """torch's `tensor * python_float`. A half-precision tensor is multiplied in float32 by the float32 scalar and
    rounded once; MLX alone would first round the scalar to the tensor's dtype (0.7 becomes 0.69921875 in bf16)."""
    if x.dtype in (mx.float16, mx.bfloat16):
        return (x.astype(mx.float32) * s).astype(x.dtype)
    return x * s


def plinear(x: mx.array, p: dict, name: str, bias: bool = False) -> mx.array:
    """The Linear `name` of state dict `p`, plus its LoRA when `name.lora_A.weight` / `name.lora_B.weight` are present.

    PEFT's lora.Linear: the input is cast to the adapter's dtype, the two products round in that dtype, the delta is
    multiplied by the scaling (alpha / rank), and the sum is cast back to the base result's dtype. The scaling is the
    0-d float32 array `name.lora_scaling`, which `lora.attach` adds when it is not 1; without it the `* scaling` is
    exact and left out (HyperFlow's path: `hyperflow.attach` refuses any other scaling).

    Named adapters: `name.lora_adapters`, when present, is the tuple of the adapters active on this Linear, in order,
    and each one's matrices are under PEFT's runtime names, `name.lora_A.<adapter>.weight` and
    `name.lora_B.<adapter>.weight`, with an optional `name.lora_scaling.<adapter>`. PEFT's loop is followed to the
    letter: the input is cast to each adapter's dtype in turn and that cast carries over to the next adapter, each
    scaled delta is added to the running result, and the result is cast back once at the end. An adapter that is
    listed without its matrices (the frozen half of `lora.split` on its own) is refused."""
    y = linear(x, p[name + ".weight"], p[name + ".bias"] if bias else None)
    adapters = p.get(name + ".lora_adapters")
    if adapters is not None:
        out = y
        for adapter in adapters:
            a, b = p.get(f"{name}.lora_A.{adapter}.weight"), p.get(f"{name}.lora_B.{adapter}.weight")
            if a is None or b is None:
                raise ValueError(f"{name}: the adapter {adapter!r} is listed as active but its matrices are not in "
                                 "these weights. The frozen half of `lora.split` is not a model on its own: put the "
                                 "halves back together with `lora.join`")
            x = x.astype(a.dtype)
            delta = linear(linear(x, a), b)
            scaling = p.get(f"{name}.lora_scaling.{adapter}")
            if scaling is not None:
                delta = times_scalar(delta, scaling)
            out = out + delta
        return out.astype(y.dtype)
    a = p.get(name + ".lora_A.weight")
    if a is None:
        return y
    delta = linear(linear(x.astype(a.dtype), a), p[name + ".lora_B.weight"])
    scaling = p.get(name + ".lora_scaling")
    if scaling is not None:
        delta = times_scalar(delta, scaling)
    return (y + delta).astype(y.dtype)


def adaln_modulation(temb: mx.array, w: mx.array, b: mx.array, hidden_size: int) -> list[mx.array]:
    """MiniMaxH3AdaLayerNormModulation: (num_t, temb_dim) -> 6 x (num_t * 3, hidden), rows [t0m0, t0m1, t0m2, t1m0..].

    Order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp. silu at temb's precision, then cast to
    the projection's dtype.
    """
    return adaln_tables(temb, {"linear.weight": w, "linear.bias": b}, hidden_size, "linear")


def adaln_tables(temb: mx.array, p: dict, hidden_size: int, name: str = "adaln_proj.linear") -> list[mx.array]:
    """`adaln_modulation` from the weights dict `p`: the projection `name` goes through `plinear`, so a LoRA on it
    counts (diffusers loads one onto this Linear like any other)."""
    out = plinear(silu(temb).astype(p[name + ".weight"].dtype), p, name, bias=True)
    out = out.reshape(-1, 6 * hidden_size)
    return mx.split(out, 6, axis=-1)


def take_rows(table: mx.array, rows: mx.array) -> mx.array:
    """table[rows] along the first axis: each sequence row's entry of a (t, modality) table."""
    return mx.take(table, rows, axis=0)


def take_rows_for_training(table: mx.array, rows: mx.array) -> mx.array:
    """`take_rows` for a forward that is differentiated: the same values bit for bit, with a half-precision table
    gathered through float32.

    The gather's backward adds every sequence row's cotangent into the table row it came from. `mx.take` does that
    sum in the table's dtype, and a bf16 running sum stops taking in what is added once it is a few hundred times
    the addends: the error grows with the rows per table row, from 1% at a hundred to tens of percent at thousands.
    torch's `index_select`, which the reference module gathers with, returns the sum rounded to bf16 once. Gathered
    through float32 the sum is taken in float32 and rounded once, as torch's. The cost is a float32 copy of the
    gathered rows, so sampling, which has no backward, keeps `take_rows`."""
    if table.dtype in (mx.float16, mx.bfloat16):
        return mx.take(table.astype(mx.float32), rows, axis=0).astype(table.dtype)
    return mx.take(table, rows, axis=0)


def modulate(x: mx.array, shift: mx.array, scale: mx.array, rows: mx.array, take=take_rows) -> mx.array:
    """x * (1 + scale[rows]) + shift[rows]; x is (batch, seq, hidden), rows (seq,) index the AdaLN table."""
    return x * (1.0 + take(scale, rows)) + take(shift, rows)


def norm_out(
    x: mx.array, temb: mx.array, norm_w: mx.array, w: mx.array, b: mx.array, timestep_indices: mx.array, eps: float,
    take=take_rows,
) -> mx.array:
    """MiniMaxH3AdaLayerNormOut: RMSNorm, then shift/scale (in that order) picked per row by timestep index. The
    module on its own, for its test against the original; the forward does the same in `dit_outputs`, with the same
    `take`."""
    shift, scale = norm_out_tables(temb, {"linear.weight": w, "linear.bias": b}, "linear")
    h = rms_norm(x, norm_w, eps)
    return h * (1.0 + take(scale, timestep_indices)) + take(shift, timestep_indices)


def norm_out_tables(temb: mx.array, p: dict, name: str = "norm_out.linear") -> list[mx.array]:
    """MiniMaxH3AdaLayerNormOut's [shift, scale] per distinct timestep, from the weights dict `p`: the projection
    `name` goes through `plinear`, so a LoRA on it counts."""
    return mx.split(plinear(silu(temb).astype(p[name + ".weight"].dtype), p, name, bias=True), 2, axis=-1)


# --- attention ---------------------------------------------------------------------------------------------------


def attention(q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None = None) -> mx.array:
    """Full self-attention. q, k, v: (batch, seq, heads, head_dim) as diffusers lays them out; returns the same layout.

    `mask` is an additive or boolean mask broadcastable to (batch, heads, seq_q, seq_k); the model itself passes none.
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    qt, kt, vt = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    o = mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=scale, mask=mask)
    return o.transpose(0, 2, 1, 3)


def attention_for_training(q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None = None) -> mx.array:
    """`attention` for a forward that is differentiated: half-precision q, k and v go through the same call in
    float32, and the result is cast back to their dtype.

    MLX 0.32.4 gave `mx.fast.scaled_dot_product_attention` a fused backward pass on the GPU. It recomputes the
    unscaled scores `q . k` into a buffer of the inputs' dtype and rebuilds the probabilities from them as
    `exp(score * scale - logsumexp)`. In bf16 a score keeps eight significant bits, so the logit under the
    exponential is off by up to half a bf16 step of the score times the scale: 0.7 at a score of 2,800, 5.7 at
    25,000, 22.6 at 100,000, at 128 a head. The probabilities stop summing to 1 and the gradients for q, k and v
    come out wrong by that factor, while the forward stays right. A pretrained model has heads with scores that
    large. In float16 the unscaled score overflows at 65,504. On float32 inputs the same backward is torch's to
    float32 rounding, on that MLX and on earlier ones, whose bf16 backward was bounded and still several times off
    for q and k at such scores.

    The forward's values do not change where the fused kernels run (MLX 0.32.4, the default device, head widths
    such as the release's 128): the bf16 call already returns the float32 result rounded to bf16, bit for bit.
    Elsewhere MLX computes the bf16 call in bf16 and this one is the more exact. The cost is float32 copies of q, k
    and v and of the result while the call runs, so sampling, which has no backward, keeps `attention`."""
    dtype = _promoted(_promoted(q.dtype, k.dtype), v.dtype)
    if dtype not in (mx.float16, mx.bfloat16):
        return attention(q, k, v, mask)
    return attention(q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32), mask).astype(dtype)


def key_padding_mask(used: int, total: int) -> mx.array:
    """Boolean (1, 1, total, total) mask letting every query see only the first `used` keys (the reference pads the
    packed sequence to a multiple of 64 and splits the tail off with cu_seqlens = [0, used, S])."""
    keep = mx.arange(total) < used
    return mx.broadcast_to(keep[None, None, None, :], (1, 1, total, total))


def attn_block(
    x: mx.array,
    p: dict,
    heads: int,
    qk_eps: float,
    rotary: tuple[mx.array, mx.array] | None,
    mask: mx.array | None = None,
    attend=attention,
) -> mx.array:
    """MiniMaxH3AttnProcessor with separate to_q/to_k/to_v (no bias), per-head RMSNorm on q/k, rope, to_out.
    `attend`: the attention itself, `attention_for_training` in a forward that is differentiated."""
    b, s, _ = x.shape
    q = plinear(x, p, "to_q").reshape(b, s, heads, -1)
    k = plinear(x, p, "to_k").reshape(b, s, heads, -1)
    v = plinear(x, p, "to_v").reshape(b, s, heads, -1)
    q = rms_norm(q, p["norm_q.weight"], qk_eps)
    k = rms_norm(k, p["norm_k.weight"], qk_eps)
    if rotary is not None:
        q = apply_rotary(q, *rotary)
        k = apply_rotary(k, *rotary)
    o = attend(q, k, v, mask).reshape(b, s, -1)
    return plinear(o, p, "to_out.0")


def swiglu_ff(x: mx.array, p: dict) -> mx.array:
    """diffusers FeedForward(activation_fn="swiglu", bias=False): proj -> (h, gate) -> h * silu(gate) -> out."""
    h = plinear(x, p, "net.0.proj")
    h, gate = mx.split(h, 2, axis=-1)
    return plinear(h * silu(gate), p, "net.2")


# --- timestep embedding (embeddings.Timesteps + TimestepEmbedding) -------------------------------------------------


def timestep_sinusoid(t: mx.array, dim: int = 256, max_period: float = 10000.0) -> mx.array:
    """get_timestep_embedding with flip_sin_to_cos=True, downscale_freq_shift=0, scale=1: [cos, sin]."""
    half = dim // 2
    exponent = -math.log(max_period) * mx.arange(half, dtype=mx.float32) / half
    args = t.astype(mx.float32)[:, None] * mx.exp(exponent)[None, :]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        emb = mx.pad(emb, [(0, 0), (0, 1)])
    return emb


def timestep_embedding(t: mx.array, p: dict, freq_dim: int = 256) -> mx.array:
    """time_proj then time_embedder (linear_1, silu, linear_2)."""
    e = timestep_sinusoid(t, freq_dim)
    e = plinear(e, p, "linear_1", bias=True)
    return plinear(silu(e), p, "linear_2", bias=True)


def two_time_embedding(t: mx.array, r: mx.array | None, p: dict, cfg: dict) -> mx.array:
    """The DiT's timestep embedding; with HyperFlow loaded, HyperFlow's TwoTimeEmbedder: the step's start t and its
    endpoint r are embedded by `time_embedder` and `endpoint_time_embedder` (same base weights, separate LoRAs) and
    blended, emb(t) + gate * (emb_r(r) - emb(t)). Refuses to run a two-time model without endpoints, and the reverse."""
    two_time = "endpoint_time_embedder.linear_1.weight" in p
    if two_time != (r is not None):
        raise ValueError("HyperFlow weights need the step endpoints, and endpoints need HyperFlow weights"
                         f" (endpoint embedder loaded: {two_time}, endpoints given: {r is not None})")
    if r is not None and r.shape != t.shape:
        raise ValueError(f"{t.shape[0]} distinct timesteps but {r.shape[0]} endpoints: one endpoint per timestep")
    temb = timestep_embedding(t, _sub(p, "time_embedder."), cfg["freq_dim"])
    if r is None:
        return temb
    r_emb = timestep_embedding(r, _sub(p, "endpoint_time_embedder."), cfg["freq_dim"])
    return temb + cfg["hyperflow_gate"] * (r_emb - temb)


# --- patchify (modular_pipelines/minimax_h3/before_denoise.py, decoders.py) ---------------------------------------


def patchify(latents: mx.array, patch: tuple[int, int, int] = (1, 2, 2)) -> mx.array:
    """(B, C, F, H, W) -> (B * patches, C * pt * ph * pw); rows frame-major then row-major."""
    pt, ph, pw = patch
    b, c, f, h, w = latents.shape
    if f % pt or h % ph or w % pw:
        raise ValueError(f"latents {latents.shape} not divisible by patch {patch}")
    x = latents.reshape(b, c, f // pt, pt, h // ph, ph, w // pw, pw)
    x = x.transpose(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, c * pt * ph * pw)


def unpatchify(rows: mx.array, channels: int, frames: int, height: int, width: int, patch=(1, 2, 2)) -> mx.array:
    pt, ph, pw = patch
    x = rows.reshape(-1, frames // pt, height // ph, width // pw, channels, pt, ph, pw)
    x = x.transpose(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(-1, channels, frames, height, width)


# --- rotary position grids (before_denoise.py), float64 numpy like the reference ----------------------------------

ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
ROPE_SPATIAL_SCALE = 32


def spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> np.ndarray:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE


def temporal_position_grid(num_latent_frames: int, origin: float) -> np.ndarray:
    spans = np.array(
        [ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[i % len(ROPE_FRAMES_PER_LATENT)] for i in range(num_latent_frames)],
        dtype=np.float64,
    )
    return origin + np.concatenate([np.zeros(1), np.cumsum(spans[:-1])])


def frame_position_grid(latent_h: int, latent_w: int, patch_h: int, patch_w: int) -> tuple[np.ndarray, np.ndarray]:
    sqrt_area = np.sqrt(latent_h * latent_w)
    hg = spatial_position_grid(latent_h, patch_h, sqrt_area)
    wg = spatial_position_grid(latent_w, patch_w, sqrt_area)
    gh, gw = np.meshgrid(hg, wg, indexing="ij")
    return np.stack([gh.reshape(-1), gw.reshape(-1)], axis=-1), wg


# --- scheduler (schedulers/scheduling_minimax_h3.py) ----------------------------------------------------------------


def torch_linspace_f32(start: float, end: float, steps: int) -> np.ndarray:
    """torch.linspace(start, end, steps, dtype=float32) bit for bit (CPU, arm64): float32 step, the first half filled
    from `start` and the second from `end`, each as one fused multiply-add (exact product, single rounding).
    np.linspace differs by 1 ulp at e.g. steps=50."""
    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}")
    start32, end32 = np.float32(start), np.float32(end)
    step = np.float32((end32 - start32) / np.float32(steps - 1))
    i = np.arange(steps, dtype=np.float64)
    out = np.where(
        i < steps // 2,
        np.float64(start32) + np.float64(step) * i,
        np.float64(end32) - np.float64(step) * (steps - 1 - i),
    )
    return out.astype(np.float32)


def usable_shift(shift) -> bool:
    """Whether a sigma shift is a positive, finite number, as a float32 too (1e39 overflows it, 1e-50 becomes 0).
    The scheduler tests `shift <= 0` alone, which a NaN passes, and then returns a grid of NaNs; so did this port."""
    with np.errstate(over="ignore"):
        shift32 = np.float32(shift)
    return bool(np.isfinite(shift32) and shift32 > 0)


def flow_sigmas(num_inference_steps: int, shift: float) -> np.ndarray:
    """linspace(1, 0, n) in float32, exponential shift, consecutive duplicates collapsed. Terminal 0 included."""
    if num_inference_steps is None or num_inference_steps < 2:
        raise ValueError(f"num_inference_steps must be >= 2, got {num_inference_steps}")
    if not usable_shift(shift):
        raise ValueError(f"shift must be positive and finite, got {shift}")
    base = torch_linspace_f32(1.0, 0.0, num_inference_steps)
    shift32 = np.float32(shift)
    sig = (shift32 * base / (np.float32(1) + (shift32 - np.float32(1)) * base)).astype(np.float32)
    keep = np.concatenate([[True], sig[1:] != sig[:-1]])
    return sig[keep]


def flow_step(v: mx.array, t: float, x: mx.array, sigma: float, sigma_next: float) -> mx.array:
    """x0 = x + (1 - t) * v (sigma from the timestep, in x's dtype); x_next = r*x + (1 - r)*x0, r = s_next / s, f32."""
    st = (mx.array(1.0, dtype=x.dtype) - mx.array(t, dtype=x.dtype)).astype(x.dtype)
    x0 = x + st * v
    cdt = mx.float32 if x.dtype in (mx.float16, mx.bfloat16) else x.dtype
    s = mx.array(sigma, dtype=cdt)
    sn = mx.array(sigma_next, dtype=cdt)
    r = sn / s
    return (r * x.astype(cdt) + (1.0 - r) * x0.astype(cdt)).astype(x.dtype)


# --- one transformer block (MiniMaxH3TransformerBlock) --------------------------------------------------------------


def dit_block(
    x: mx.array,
    temb: mx.array,
    adaln_indices: mx.array,
    rotary: tuple[mx.array, mx.array],
    p: dict,
    heads: int,
    hidden_size: int,
    norm_eps: float = 1e-5,
    qk_eps: float = 1e-5,
    modulation: list[mx.array] | None = None,
    take=take_rows,
    attend=attention,
) -> mx.array:
    """Pre-norm attention and SwiGLU FF, each shift/scale-modulated and gated per row from the (t, modality) table.
    `modulation`: the six precomputed tables (from `ModulationCache`) instead of projecting `temb` here. `take`: the
    gather of a table's rows, `take_rows_for_training` in a forward that is differentiated. `attend`: the attention,
    `attention_for_training` there."""
    if modulation is None:
        modulation = adaln_tables(temb, p, hidden_size)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation
    sub = lambda prefix: {k[len(prefix) :]: v for k, v in p.items() if k.startswith(prefix)}  # noqa: E731
    h = modulate(rms_norm(x, p["norm1.weight"], norm_eps), shift_msa, scale_msa, adaln_indices, take)
    x = x + take(gate_msa, adaln_indices) * attn_block(h, sub("attn."), heads, qk_eps, rotary, attend=attend)
    h = modulate(rms_norm(x, p["norm2.weight"], norm_eps), shift_mlp, scale_mlp, adaln_indices, take)
    return x + take(gate_mlp, adaln_indices) * swiglu_ff(h, sub("ff."))


# --- token refiner and the whole forward (MiniMaxH3TokenRefiner, MiniMaxH3Transformer3DModel.forward) ---------------


def _sub(p: dict, prefix: str) -> dict:
    return {k[len(prefix) :]: v for k, v in p.items() if k.startswith(prefix)}


def token_refiner(x: mx.array, p: dict, num_layers: int, heads: int, norm_eps: float, qk_eps: float, final_eps: float,
                  attend=attention):
    """Plain pre-norm blocks (no AdaLN, no rope), then a final RMSNorm. `attend` as in `attn_block`."""
    for i in range(num_layers):
        b = _sub(p, f"refiner_blocks.{i}.")
        x = x + attn_block(rms_norm(x, b["norm1.weight"], norm_eps), _sub(b, "attn."), heads, qk_eps, None,
                           attend=attend)
        x = x + swiglu_ff(rms_norm(x, b["norm2.weight"], norm_eps), _sub(b, "ff."))
    return rms_norm(x, p["final_norm.weight"], final_eps)


def dit_inputs(p: dict, cfg: dict, video: mx.array, audio: mx.array, text: mx.array, seq: int,
               video_indices: mx.array, audio_indices: mx.array, text_indices: mx.array, attend=attention) -> mx.array:
    """The start of the forward: each modality projected at its own weights' dtype, the text through the token
    refiner, and the rows scattered into the packed (batch, seq, hidden) buffer the blocks work on. `attend`: the
    refiner's attention, as in `attn_block`."""
    heads = cfg["num_attention_heads"]
    eps, qk_eps, final_eps = cfg["norm_eps"], cfg["qk_norm_eps"], cfg["final_norm_eps"]
    #@@start project-and-scatter
    v = plinear(video.astype(p["proj_in.weight"].dtype), p, "proj_in", bias=True)
    a = plinear(audio.astype(p["audio_proj_in.weight"].dtype), p, "audio_proj_in", bias=True)
    t = plinear(text.astype(p["context_embedder.weight"].dtype), p, "context_embedder", bias=True)
    t = token_refiner(t, _sub(p, "token_refiner."), cfg["num_refiner_layers"], heads, eps, qk_eps, final_eps, attend)

    x = mx.zeros((t.shape[0], seq, t.shape[-1]), dtype=t.dtype)
    x[:, text_indices] = t
    x[:, video_indices] = v.astype(t.dtype)
    x[:, audio_indices] = a.astype(t.dtype)
    #@@end project-and-scatter
    return x


def dit_outputs(x: mx.array, p: dict, cfg: dict, shift: mx.array, scale: mx.array, t_rows: mx.array,
                video_indices: mx.array, audio_indices: mx.array, take=take_rows) -> tuple[mx.array, mx.array]:
    """The end of the forward: the final norm with its per-row shift and scale (`norm_out_tables`, or a cache's), the
    cast to the heads' dtype, and the video and audio rows gathered from the two heads. `take` as in `dit_block`."""
    #@@start norm-out-and-heads
    h = rms_norm(x, p["norm_out.norm.weight"], cfg["final_norm_eps"])
    x = h * (1.0 + take(scale, t_rows)) + take(shift, t_rows)
    x = x.astype(p["proj_out.weight"].dtype)
    vid = plinear(x, p, "proj_out", bias=True)[:, video_indices]
    aud = plinear(x, p, "audio_proj_out", bias=True)[:, audio_indices]
    #@@end norm-out-and-heads
    return vid, aud


def dit_forward(
    p: dict,
    cfg: dict,
    video: mx.array,
    audio: mx.array,
    text: mx.array,
    timestep: mx.array,
    timestep_indices: mx.array,
    token_tags: mx.array,
    position_ids: mx.array,
    video_indices: mx.array,
    audio_indices: mx.array,
    text_indices: mx.array,
    cache: "ModulationCache | None" = None,
    endpoint: mx.array | None = None,
    attend_for=None,
) -> tuple[mx.array, mx.array]:
    """MiniMaxH3Transformer3DModel.forward over one packed sequence. `p` is the state dict (diffusers names), `cfg`
    its config. Returns (video velocity rows, audio velocity rows) in the order of video_indices / audio_indices.
    With `cache`, the AdaLN tables come from it (the `adaln_proj` / `norm_out.linear` weights may then be absent).
    With HyperFlow attached (`hyperflow.attach`), `endpoint` holds each distinct timestep's endpoint r, aligned with
    `timestep` (the distinct (t, r) pairs). `attend_for(i)`, if given, returns block i's attention (e.g.
    `sparse.H3SparseAttention`); the token refiner always keeps `attention`."""
    hidden, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    eps, qk_eps = cfg["norm_eps"], cfg["qk_norm_eps"]
    rotary = rope_cos_sin(position_ids, rope_inv_freq(cfg["rope_freq_dim"], cfg["rope_theta"]))
    x = dit_inputs(p, cfg, video, audio, text, position_ids.shape[0], video_indices, audio_indices, text_indices)

    #@@start adaln-rows-and-blocks
    mx.eval(x)  # projections + refiner + scatter as their own graph, before the first block
    if cache is None:
        temb = two_time_embedding(timestep, endpoint, p, cfg)
        t_rows = timestep_indices
    else:
        if endpoint is not None or "endpoint_time_embedder.linear_1.weight" in p:
            raise NotImplementedError("ModulationCache is keyed by t alone; HyperFlow's tables depend on (t, r)")
        temb = None
        call_blocks, call_out = cache.call(timestep)  # this call's own tables: the same rows as computing them here
        t_rows = timestep_indices
    adaln_indices = t_rows * MODALITY_NUM + token_tags
    for i in range(cfg["num_layers"]):
        x = dit_block(x, temb, adaln_indices, rotary, _sub(p, f"transformer_blocks.{i}."), heads, hidden, eps, qk_eps,
                      modulation=None if cache is None else call_blocks[i],
                      attend=attention if attend_for is None else attend_for(i))
        mx.eval(x)  # one block's graph at a time: bounds activation memory at 20-50k rows
    #@@end adaln-rows-and-blocks

    shift, scale = norm_out_tables(temb, p) if cache is None else call_out
    return dit_outputs(x, p, cfg, shift, scale, t_rows, video_indices, audio_indices)


# --- AdaLN modulation cache ---------------------------------------------------------------------------------------


class ModulationCache:
    """Every block's six AdaLN tables (and norm_out's shift/scale) for each model call of a run, computed up front.

    The modulation depends only on a call's timesteps and the weights, never on the latents, so a sampling run can
    precompute it and drop the `adaln_proj` weights (~26 GB of transformer_ref's ~66 GB in bf16). `calls` lists each
    call's distinct timesteps as `denoise` passes them (`schedule_calls`). Each call's tables are computed from exactly
    that array, so they are bit-identical to what `dit_block` and `norm_out` compute inside the call. (One product over
    the union of all timesteps is the same maths but rounds differently in bf16, and over 8 steps that drew a different
    picture from the same seed.) A call's table rows are [t0m0, t0m1, t0m2, t1m0, ...], as `adaln_modulation` returns.

    `drop=True` pops each projection from `p` as soon as its tables are evaluated (what `drop_weights` returns, done in
    place). With lazily loaded weights and no other reference to them, only one block's projection is then resident
    at a time, even when the rest of the transformer already is (a quantized one: 11-21 GB, plus all 26 GB of
    projections otherwise). Popping can't free arrays someone else still holds.
    """

    def __init__(self, p: dict, cfg: dict, calls, drop: bool = False):
        if "endpoint_time_embedder.linear_1.weight" in p:
            raise NotImplementedError("ModulationCache is keyed by t alone; HyperFlow's tables depend on (t, r)")
        arrays = {}
        for u in calls:  # distinct calls, in first-seen order; float32, as `denoise` passes them
            a = self.row(u)
            arrays.setdefault(tuple(a.tolist()), a)
        self._index = {k: c for c, k in enumerate(arrays)}
        self.t = np.unique(np.concatenate(list(arrays.values()))) if arrays else np.zeros(0, np.float32)
        tembs = [timestep_embedding(mx.array(a), _sub(p, "time_embedder."), cfg["freq_dim"]) for a in arrays.values()]
        mx.eval(tembs)
        hidden = cfg["hidden_size"]
        self.blocks = [[] for _ in arrays]  # [call][block] -> the six tables
        for i in range(cfg["num_layers"]):
            name = f"transformer_blocks.{i}.adaln_proj.linear"
            tables = [adaln_tables(temb, p, hidden, name) for temb in tembs]
            mx.eval(tables)
            for c, tab in enumerate(tables):
                self.blocks[c].append(tab)
            if drop:
                for k in self._projection_keys(p, name):
                    del p[k]
        self.out = [norm_out_tables(temb, p) for temb in tembs]
        mx.eval(self.out)
        if drop:
            for k in self._projection_keys(p, "norm_out.linear"):
                del p[k]

    @staticmethod
    def _projection_keys(p: dict, name: str) -> list[str]:
        """The keys of one projection the cache replaces: its weight, its bias, and any LoRA on it (which the tables
        already include)."""
        return [k for k in p if k in (name + ".weight", name + ".bias") or k.startswith(name + ".lora_")]

    @staticmethod
    def row(timestep) -> np.ndarray:
        """A call's distinct timesteps as one row of float32 (what `row_timesteps` returns and `dit_forward` embeds),
        from a list, a numpy array or an mx.array of any float dtype."""
        if isinstance(timestep, mx.array):
            timestep = np.array(timestep.astype(mx.float32))
        a = np.asarray(timestep, dtype=np.float32)
        if a.ndim != 1:
            raise ValueError(f"a call's timesteps are one row of distinct values, got shape {a.shape}")
        return a

    def call(self, timestep: mx.array) -> tuple[list, list]:
        """(each block's six tables, norm_out's [shift, scale]) for the call with these distinct timesteps."""
        k = tuple(self.row(timestep).tolist())
        if k not in self._index:
            raise KeyError(f"timesteps {k} are not one of the {len(self._index)} calls the cache was built for")
        c = self._index[k]
        return self.blocks[c], self.out[c]

    @staticmethod
    def drop_weights(p: dict, cfg: dict) -> dict:
        """A new dict without the projections the cache replaces. The memory is freed only when nothing else (e.g. the
        caller's original dict) still references those arrays."""
        names = [f"transformer_blocks.{i}.adaln_proj.linear" for i in range(cfg["num_layers"])] + ["norm_out.linear"]
        gone = {k for name in names for k in ModulationCache._projection_keys(p, name)}
        return {k: v for k, v in p.items() if k not in gone}
