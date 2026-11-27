<!--
rendered_from: porting-pdd.md.j2
rendered_at: 2026-11-27T09:53:02Z
branch: main
commit: 4fbf980
commit_message: feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync
-->

---

<sub>Last updated: 2026-11-27 | branch: main | commit: 4fbf980 (feat: sol-attn, pdd, turbo, prompt tool, audio refs and latentsync)</sub>

---

# Porting PDD to MLX: Alibaba PAI's 8-step acceleration → `h3mlx.pdd`

Alibaba PAI released **MiniMax-H3-Acc-LoRAs**: H3 in 8 transformer calls instead of 49, trained with **Parallel
Decoding Distillation** (PDD, arXiv 2607.26004). It is the second 8-step acceleration in this port, after Video
Rebirth's HyperFlow (`docs/porting-hyperflow.md`), and it works differently. HyperFlow conditions each step on a second
time and uses its own sigma grid. PDD keeps H3's standard grid, but its output layers predict a whole block of the
trajectory at once. This guide maps PDD's inference code onto the port, side by side: the original first, then the
port, then what changed and which test ties them together. It assumes the main guide (`docs/porting.md`).

**Sources, pinned.**

| what | where | pin |
| --- | --- | --- |
| the same maths, refactored, with the training code (Apache-2.0): **quoted here** | github.com/aigc-apps/VideoX-Fun, [`videox_fun/utils/lora_utils_pdd.py`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py) and [`videox_fun/models/minimax_h3_pdd.py`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/models/minimax_h3_pdd.py) | `98fffa929bb373edcbfa3620e9aa05cd65a53103` |
| the inference module, beside the weights: **the tests' oracle, linked, not quoted** | [`minimax_h3_pdd.py`](https://huggingface.co/alibaba-pai/MiniMax-H3-Acc-LoRAs/blob/335001fb9e5455d68a0caa18ec2e319072150328/minimax_h3_pdd.py) in Hugging Face `alibaba-pai/MiniMax-H3-Acc-LoRAs` (MiniMax H3 Community License) | `335001fb9e5455d68a0caa18ec2e319072150328` |
| the weights | `MiniMax-H3-Ref2VA-Acc-8Step.safetensors`, 1,372,450,680 bytes, the Hugging Face repo | sha256 `111c82e6…b18c` (`pdd.KNOWN_SHA256`) |

**Run, as the oracle.** PAI's module is plain PyTorch with no dependency beyond torch. It was read in full, then
used as the tests' oracle: `scripts/fetch_test_fixtures.py` fetches it at the pinned revision, and `tests/test_pdd.py`
injects it into a tiny diffusers transformer and drives it with its own forward hook. Ours has run on the real
weights (§7). Not done: a run of PAI's own pipeline on them (it needs CUDA).

**Quoted, from VideoX-Fun.** PAI's module comes under the MiniMax H3 Community License, so this Apache-2.0 repo links
it and does not quote it. The extracts below are VideoX-Fun's, which holds the same grid, plans, heads and LoRA under
the Apache License 2.0. The tests import PAI's module, not VideoX-Fun's. Where a quoted body differs from PAI's in a
way that matters to the port, the section says so: the class names, a teacher path for training, a step callback in
place of PAI's forward hook, and the loader.

## 1. What PDD is

A flow model's sampler integrates a velocity along a time grid. PDD splits the grid into `N = 32` intervals in blocks
of `L = 4`, and trains the model so one call predicts **every interval's mean velocity in the next block** at once.
The backbone gets a LoRA; the two output layers (video and audio) become `N` heads, one per interval. A sampling step
then fuses its block's 4 heads, weighted by the intervals' lengths, into one Euler velocity across the block. So
`N / L = 8` calls cover the trajectory, on the grid H3's scheduler builds with `N / L + 1 = 9` points.

## 2. The grid and the plans

📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:26-28`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L26-L28)
```python
  26 def shifted_sigma(shift: float, sigma: torch.Tensor) -> torch.Tensor:
  27     r"""The exponential sigma shift of a rectified-flow schedule, `sigma' = s*sigma / (1 + (s-1)*sigma)`."""
  28     return shift * sigma / (1 + (shift - 1) * sigma)
```
📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:31-50`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L31-L50)
```python
  31 def pdd_time_grid(shift: float, num_steps: int) -> torch.Tensor:
  32     r"""
  33     The PDD time discretization `0 = t_0 < ... < t_N = 1` of a rectified-flow schedule with an exponential sigma shift.
  34
  35     The paper's shift reparameterization (eq. 16), `t_n = shift_s(n/N)` with `shift_s(t) = (t/s) / (1 + (1/s - 1) t)`,
  36     is algebraically the same grid as `t = 1 - sigma'` over a uniform sigma grid — the convention of MiniMax-H3's
  37     scheduler, where `t = 1` is clean. A consequence worth relying on when the model's scheduler is a plain Euler
  38     rectified-flow one: the block boundaries of this grid, taken every `L` indices, are exactly the grid
  39     `set_timesteps(N / L + 1)` builds, so PDD generation reuses such a released scheduler unchanged.
  40
  41     Args:
  42         shift (`float`): The exponential shift of the schedule (`12.0` video / `3.0` audio for MiniMax-H3; `1.0` is
  43             a uniform grid).
  44         num_steps (`int`): The grid size `N`.
  45
  46     Returns:
  47         `torch.Tensor` of shape `(num_steps + 1,)`, float64: the grid, ascending from `0` to `1`.
  48     """
  49     sigma = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float64)
  50     return 1.0 - shifted_sigma(shift, sigma)
```
📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:75-94`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L75-L94)
```python
  75 def pdd_sampling_plan(step_sizes: torch.Tensor, start: int, block_size: int) -> torch.Tensor:
  76     r"""
  77     The single direction a PDD generation step needs: the *mean* velocity of the whole block.
  78
  79     Normalizing the fused displacement by the block span turns it into the block's average velocity, which is what an
  80     ordinary Euler step over the block boundaries consumes — so a plain rectified-flow scheduler drives PDD
  81     generation unchanged.
  82
  83     Args:
  84         step_sizes (`torch.Tensor` of shape `(N,)`): The grid step sizes `h_l = t_{l+1} - t_l`.
  85         start (`int`): The block start `n`.
  86         block_size (`int`): The block size `L`.
  87
  88     Returns:
  89         `torch.Tensor` of shape `(1, N)`: the plan.
  90     """
  91     plan = torch.zeros(1, step_sizes.shape[0], dtype=step_sizes.dtype, device=step_sizes.device)
  92     span = step_sizes[start : start + block_size].sum()
  93     plan[0, start : start + block_size] = step_sizes[start : start + block_size] / span
  94     return plan
```

📍 [`src/h3mlx/pdd.py:85-92`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L85-L92)
```python
  85 def torch_linspace_f64(start: float, end: float, steps: int) -> np.ndarray:
  86     """torch.linspace(start, end, steps, dtype=float64), from torch itself (CPU torch is already a dependency): its
  87     float64 fill rounds differently from np.linspace's in the last bit."""
  88     import torch
  89
  90     if steps < 2:
  91         raise ValueError(f"steps must be >= 2, got {steps}")
  92     return torch.linspace(start, end, steps, dtype=torch.float64).numpy()
```
📍 [`src/h3mlx/pdd.py:100-102`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L100-L102)
```python
 100 def time_grid(shift: float, num_steps: int) -> np.ndarray:
 101     """`pdd_time_grid`: the ascending grid 0 = t_0 < ... < t_N = 1 of one schedule, float64."""
 102     return 1.0 - shifted_sigma(shift, torch_linspace_f64(1.0, 0.0, num_steps + 1))
```
📍 [`src/h3mlx/pdd.py:105-111`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L105-L111)
```python
 105 def sampling_plan(step_sizes: np.ndarray, start: int, block_size: int) -> np.ndarray:
 106     """`pdd_sampling_plan`: a (1, N) row with block [start, start + L) weighted by its intervals' share of the
 107     block's span, the rest zero: the block's mean velocity. float64, as upstream before its `.float()`."""
 108     plan = np.zeros((1, step_sizes.shape[0]), dtype=step_sizes.dtype)
 109     span = step_sizes[start:start + block_size].sum()
 110     plan[0, start:start + block_size] = step_sizes[start:start + block_size] / span
 111     return plan
```

Their bodies are PAI's line for line; only the docstrings differ. The grid is float64 upstream. NumPy's `linspace`
differs from torch's in the last bit, so the port takes the float64 `linspace` from torch itself (CPU torch is
already a dependency, for the seeded noise); it runs on every Python the package supports.
`test_time_grid_is_upstreams_bit_for_bit` and `test_sampling_plan_is_upstreams_bit_for_bit`
compare both bit for bit, at the released shifts (12 and 3) and others.

A plan is a row of `N` weights: the block's intervals, each over the block's span, zeros elsewhere. Every 4th point of
the 32-interval grid is a point of the 9-point grid H3's scheduler builds (the shift is applied pointwise to an evenly
spaced sigma), so a call's block runs between two of the scheduler's sigmas: the same boundaries mathematically,
though the plan's float64 grid and the scheduler's float32 sigmas differ by up to 2.5·10⁻⁸ in this release.

## 3. The parallel heads

📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:116-133`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L116-L133)
```python
 116     def __init__(self, source: nn.Linear, num_steps: int):
 117         super().__init__()
 118         self.num_steps = num_steps
 119         self.in_features = source.in_features
 120         self.out_features = source.out_features
 121         self.weight = nn.Parameter(source.weight.detach()[None].repeat(num_steps, 1, 1).clone())
 122         self.bias = (
 123             None if source.bias is None else nn.Parameter(source.bias.detach()[None].repeat(num_steps, 1).clone())
 124         )
 125         self.register_buffer("teacher_weight", source.weight.detach().clone(), persistent=False)
 126         self.register_buffer(
 127             "teacher_bias", None if source.bias is None else source.bias.detach().clone(), persistent=False
 128         )
 129         self.teacher = False
 130         # `plan` is a plain attribute rather than a buffer: it is per-step control flow, not model state to
 131         # serialize or shard. The default reproduces the source layer, so an unplanned head is the teacher's head.
 132         self.plan = torch.zeros(1, num_steps)
 133         self.plan[0, 0] = 1.0
```
📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:135-146`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L135-L146)
```python
 135     def set_plan(self, plan: torch.Tensor) -> None:
 136         r"""
 137         Set the `(num_directions, num_steps)` coefficient matrix the next forward fuses the heads with.
 138
 139         Args:
 140             plan (`torch.Tensor`): The plan. Row `p` weights the `N` heads into the `p`-th output direction.
 141         """
 142         if plan.ndim != 2 or plan.shape[1] != self.num_steps:
 143             raise ValueError(
 144                 f"A PDD plan must be a `(num_directions, {self.num_steps})` matrix, got {list(plan.shape)}."
 145             )
 146         self.plan = plan
```
📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:152-166`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L152-L166)
```python
 152     def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
 153         r"""
 154         Args:
 155             hidden_states (`torch.Tensor` of shape `(..., in_features)`): The backbone's final hidden state.
 156
 157         Returns:
 158             `torch.Tensor` of shape `(..., num_directions * out_features)`: the planned directions, stacked on the
 159             channel axis in plan-row order. Under [`pdd_teacher_mode`] this is the single pre-trained direction.
 160         """
 161         if self.teacher:
 162             return F.linear(hidden_states, self.teacher_weight, self.teacher_bias)
 163         plan = self.plan.to(device=self.weight.device, dtype=self.weight.dtype)
 164         weight = torch.einsum("pn,noi->poi", plan, self.weight).flatten(0, 1)
 165         bias = None if self.bias is None else torch.einsum("pn,no->po", plan, self.bias).flatten()
 166         return F.linear(hidden_states, weight, bias)
```
📍 [`VideoX-Fun:videox_fun/models/minimax_h3_pdd.py:38-52`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/models/minimax_h3_pdd.py#L38-L52)
```python
  38 def attach_parallel_decoder(transformer, num_steps: int) -> None:
  39     r"""
  40     Turn a `MiniMaxH3Transformer3DModel` into a PDD parallel decoder, in place.
  41
  42     Both final heads are replaced by [`PDDParallelHead`]s of `num_steps` heads each, initialized from the weights they
  43     replace. Nothing else about the model changes: the two heads keep the names `proj_out` and `audio_proj_out`, so
  44     the float32 pinning of the mixed-precision checkpoint (`_keep_in_fp32_modules`) and the forward that reads
  45     `self.proj_out.weight.dtype` both still apply.
  46
  47     Args:
  48         transformer (`MiniMaxH3Transformer3DModel`): The model to convert.
  49         num_steps (`int`): The PDD grid size `N`.
  50     """
  51     transformer.proj_out = PDDParallelHead(transformer.proj_out, num_steps)
  52     transformer.audio_proj_out = PDDParallelHead(transformer.audio_proj_out, num_steps)
```

📍 [`src/h3mlx/pdd.py:114-120`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L114-L120)
```python
 114 def fuse_head(plan: np.ndarray, weight: mx.array, bias: mx.array | None) -> tuple[mx.array, mx.array | None]:
 115     """`MiniMaxH3ParallelHead.forward`'s fused Linear: the plan, cast to the heads' dtype, contracted with the N heads
 116     (`einsum("pn,noi->poi")`), then flattened over the plan's one direction."""
 117     p = mx.array(plan.astype(np.float32)).astype(weight.dtype)  # upstream: `.float()`, then `.to(weight.dtype)`
 118     w = mx.einsum("pn,noi->poi", p, weight).reshape(-1, weight.shape[-1])
 119     b = None if bias is None else mx.einsum("pn,no->po", p, bias).reshape(-1)
 120     return w, b
```
📍 [`src/h3mlx/pdd.py:137-145`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L137-L145)
```python
 137     def begin_call(self, call: int, params: dict) -> None:
 138         if not 0 <= call < self.meta.nfe:
 139             raise ValueError(f"PDD has {self.meta.nfe} calls; call {call} is outside them")
 140         for head in HEADS:
 141             w, b = fuse_head(self.plan(head, call), params[head + ".pdd_weight"], params.get(head + ".pdd_bias"))
 142             params[head + ".weight"] = w
 143             if b is not None:
 144                 params[head + ".bias"] = b
 145         self.calls += 1
```

Upstream fuses the heads inside the layer's forward: the plan cast to the heads' dtype, contracted with the `N` stacked
weights and biases. VideoX-Fun's head also keeps the layer it replaced, as a frozen teacher for training
(`pdd_teacher_mode`); PAI's head has no teacher path, and neither has the port. PAI names the class
`MiniMaxH3ParallelHead`, as the port's docstrings do; VideoX-Fun keeps that name as an alias of `PDDParallelHead`. The
port fuses the heads before each call and writes the result as the ordinary `proj_out` and `audio_proj_out` weights,
so `dit_outputs` runs unchanged. The `N` heads live in the state dict as `<head>.pdd_weight`
and `.pdd_bias`. Diffusers keeps both output layers in float32 (`_keep_in_fp32_modules`), and so does this port's
loader. The heads therefore load as float32, and the plan is cast to float32 before the contraction, as upstream.
`test_fused_head_is_upstreams` compares the fused layer's output.

## 4. The LoRA

📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:217-225`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L217-L225)
```python
 217     def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
 218         out = self.base(hidden_states)
 219         if not self.enabled:
 220             return out
 221         update = F.linear(
 222             F.linear(hidden_states, self.lora_down.to(hidden_states.dtype)),
 223             self.lora_up.to(hidden_states.dtype),
 224         )
 225         return out + self.scaling * update.to(out.dtype)
```
📍 [`VideoX-Fun:videox_fun/utils/lora_utils_pdd.py:228-250`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/utils/lora_utils_pdd.py#L228-L250)
```python
 228 def add_pdd_lora(module: nn.Module, target_names: Sequence[str], rank: int, alpha: float) -> int:
 229     r"""
 230     Wrap every `nn.Linear` whose qualified name ends in one of `target_names` with a [`PDDLoRALinear`], in place.
 231
 232     Args:
 233         module (`nn.Module`): The root to walk.
 234         target_names (`Sequence[str]`): Qualified-name suffixes to match, e.g. `("to_q", "ff.net.2")`.
 235         rank (`int`): The rank of every adapter.
 236         alpha (`float`): The scaling numerator of every adapter.
 237
 238     Returns:
 239         `int`: The number of layers wrapped.
 240     """
 241     targets = [
 242         (name, child)
 243         for name, child in module.named_modules()
 244         if isinstance(child, nn.Linear) and any(name.endswith(suffix) for suffix in target_names)
 245     ]
 246     for name, child in targets:
 247         parent_name, _, attribute = name.rpartition(".")
 248         parent = module.get_submodule(parent_name) if parent_name else module
 249         setattr(parent, attribute, PDDLoRALinear(child, rank, alpha))
 250     return len(targets)
```

📍 [`src/h3mlx/pdd.py:157-179`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L157-L179)
```python
 157 def plan_from_keys(keys, meta: PDDMeta) -> tuple[dict, list[str]]:
 158     """({module: {"down": key, "up": key}}, [heads present]) from the file's keys. Anything else is refused, as
 159     `apply_pdd_lora` refuses unexpected keys; a LoRA module must match a target suffix, as `add_lora` selects them."""
 160     modules, heads, bad = {}, set(), []
 161     for key in keys:
 162         if any(key == f"{h}.{p}" for h in HEADS for p in ("weight", "bias")):
 163             heads.add(key.rsplit(".", 1)[0])
 164             continue
 165         mod, _, part = key.rpartition(".")
 166         if part not in ("lora_down", "lora_up") or not any(mod.endswith(t) for t in meta.targets):
 167             bad.append(key)
 168             continue
 169         modules.setdefault(mod, {})["down" if part == "lora_down" else "up"] = key
 170     if bad:
 171         raise ValueError(f"keys a PDD model does not have: {bad[:5]}")
 172     keys = set(keys)
 173     headless = [h for h in sorted(heads) if h + ".weight" not in keys]
 174     if headless:
 175         raise ValueError(f"a parallel head's bias without its weight: {headless}")
 176     half = [m for m, d in modules.items() if len(d) != 2]
 177     if half:
 178         raise ValueError(f"modules with only one of lora_down / lora_up: {half[:5]}")
 179     return modules, sorted(heads)
```
📍 [`src/h3mlx/pdd.py:182-200`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L182-L200)
```python
 182 def check(modules: dict, heads: list[str], shapes: dict, meta: PDDMeta, cfg: dict) -> None:
 183     """Every LoRA lands on a Linear the forward runs through `plinear`, with the file's rank and that Linear's
 184     shape; both heads are present as (N, out, in) and (N, out)."""
 185     wired = lora.wired_shapes(cfg)
 186     for mod, keys in sorted(modules.items()):
 187         if mod not in wired:
 188             raise ValueError(f"{mod}: no such Linear in this transformer, or one the port doesn't route through plinear")
 189         out_f, in_f = wired[mod]
 190         down, up = shapes[keys["down"]], shapes[keys["up"]]
 191         if down != (meta.rank, in_f) or up != (out_f, meta.rank):
 192             raise ValueError(f"{mod}: lora_down {down} / lora_up {up} do not fit ({out_f}, {in_f}) at rank {meta.rank}")
 193     for head in HEADS:
 194         if head not in heads:
 195             raise ValueError(f"the file has no parallel {head}")
 196         out_f, in_f = wired[head]
 197         if shapes[head + ".weight"] != (meta.num_steps, out_f, in_f):
 198             raise ValueError(f"{head}.weight {shapes[head + '.weight']} is not ({meta.num_steps}, {out_f}, {in_f})")
 199         if head + ".bias" in shapes and shapes[head + ".bias"] != (meta.num_steps, out_f):
 200             raise ValueError(f"{head}.bias {shapes[head + '.bias']} is not ({meta.num_steps}, {out_f})")
```
📍 [`src/h3mlx/pdd.py:203-226`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L203-L226)
```python
 203 def attach(params: dict, cfg: dict, tensors: dict, meta: PDDMeta) -> dict:
 204     """A new state dict: each LoRA as `<module>.lora_A.weight` / `.lora_B.weight` (in the module's dtype: upstream
 205     casts its adapter to the activations, which `plinear` casts to the adapter's dtype), its scaling if it isn't 1,
 206     and the N heads as `<head>.pdd_weight` / `.pdd_bias` in the heads' dtype (float32 here, as diffusers keeps them)."""
 207     carried = lora.carried_lora_keys(params) + sorted(k for k in params if k.endswith(".pdd_weight"))
 208     if carried:
 209         raise ValueError(f"these weights already carry an adapter ({len(carried)} keys, e.g. {carried[:3]}): PDD "
 210                          "attaches to the base weights")
 211     modules, heads = plan_from_keys(tensors, meta)
 212     check(modules, heads, {k: tuple(v.shape) for k, v in tensors.items()}, meta, cfg)
 213     out = dict(params)
 214     scaling = meta.alpha / meta.rank
 215     for mod, keys in modules.items():
 216         dtype = params[mod + ".weight"].dtype
 217         out[mod + ".lora_A.weight"] = tensors[keys["down"]].astype(dtype)
 218         out[mod + ".lora_B.weight"] = tensors[keys["up"]].astype(dtype)
 219         if scaling != 1.0:
 220             out[mod + ".lora_scaling"] = mx.array(scaling, dtype=mx.float32)
 221     for head in heads:
 222         dtype = params[head + ".weight"].dtype
 223         out[head + ".pdd_weight"] = tensors[head + ".weight"].astype(dtype)
 224         if head + ".bias" in tensors:
 225             out[head + ".pdd_bias"] = tensors[head + ".bias"].astype(dtype)
 226     return out
```

`PDDLoRALinear` is `y = base(x) + (alpha / rank) · up(down(x))`, with the adapter cast to the activations' dtype. That is
`ops.plinear`'s adapter path (main guide, §2) with `lora_A = lora_down` and `lora_B = lora_up`. `plinear` casts the
activations to the adapter's dtype instead, so `attach` stores each adapter in its Linear's dtype, which in this
pipeline is the activations' dtype. The released scaling is 64 / 64 = 1, so no `lora_scaling` is stored.
VideoX-Fun's `enabled` switch turns the adapter off for its training teacher; PAI's `LoRALinear` has no switch and
always applies the adapter, as the port does.

`add_pdd_lora` selects targets by *suffix* (`name.endswith`), as PAI's `add_lora` does with the same body, so the
released file also adapts the token refiner's Linears (its 2 blocks) and every block's AdaLN projection: 362 adapted
Linears, so 724 LoRA tensors, plus the 4 head tensors, 728 in the file. `check` requires every adapter to land on a
Linear the forward routes through `plinear` (`lora.wired_shapes`), with the file's rank and that Linear's shape, and
both heads as `(N, out, in)` and `(N, out)`. A key the parallel decoder would not have is refused, as upstream's
loaders refuse unexpected keys (§6). `test_every_upstream_target_is_a_wired_linear_here` attaches everything PAI's
injection creates on a tiny model.

## 5. Arming the heads on every call

📍 [`VideoX-Fun:videox_fun/models/minimax_h3_pdd.py:55-58`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/models/minimax_h3_pdd.py#L55-L58)
```python
  55 def set_parallel_plan(transformer, video_plan: torch.Tensor, audio_plan: torch.Tensor) -> None:
  56     r"""Set the plans of both parallel heads for the next forward pass."""
  57     transformer.proj_out.set_plan(video_plan)
  58     transformer.audio_proj_out.set_plan(audio_plan)
```
📍 [`VideoX-Fun:videox_fun/models/minimax_h3_pdd.py:127-148`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/models/minimax_h3_pdd.py#L127-L148)
```python
 127 def pdd_step_callback(transformer, scheduler, audio_scheduler, config, num_inference_steps):
 128     r"""Arm the fused block-mean plan before each pipeline step. Call this, then pass the return value as `callback_on_step_end`."""
 129     video_steps = pdd_time_grid(scheduler.shift, int(config["pdd_num_steps"])).diff()
 130     audio_steps = pdd_time_grid(audio_scheduler.shift, int(config["pdd_num_steps"])).diff()
 131     block_size = int(config["pdd_num_steps"]) // int(num_inference_steps)
 132
 133     def arm(step_index):
 134         start = step_index * block_size
 135         set_parallel_plan(
 136             transformer,
 137             pdd_sampling_plan(video_steps, start, block_size).float(),
 138             pdd_sampling_plan(audio_steps, start, block_size).float(),
 139         )
 140
 141     arm(0)
 142
 143     def callback(pipe, step_index, timestep, callback_kwargs):
 144         if step_index + 1 < int(num_inference_steps):
 145             arm(step_index + 1)
 146         return {}
 147
 148     return callback
```

📍 [`src/h3mlx/pdd.py:77-79`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L77-L79)
```python
  77     def schedules(self, video_shift: float = 12.0, audio_shift: float = 3.0) -> Schedules:
  78         """`nfe + 1` grid points of H3's standard schedule (PAI's script: `num_inference_steps=nfe + 1`)."""
  79         return Schedules.make(self.nfe + 1, video_shift, audio_shift)
```

VideoX-Fun arms call 0's plan when the callback is built, and the pipeline's step-end callback arms the next block
after each step, up to the last. PAI's module arms from a forward hook instead, which its loader (`apply_pdd_lora`)
registers on the transformer: block 0 at injection, the next block after every forward, and block 0 again after the
last, so the next video starts armed. The port has no module hooks, so `denoise` calls `heads.begin_call(i, params)`
before each call. That is the same place the sparse-attention policy is told the call index
(`docs/porting-sol-attn.md` §8). PAI's script calls the pipeline with `num_inference_steps = nfe + 1`; VideoX-Fun's
pipeline takes `nfe` and adds the terminal point itself. `PDDMeta.schedules()` is `Schedules.make(nfe + 1)` at the
release's shifts, the same 9-point grid (`test_meta_from_the_released_metadata`). VideoX-Fun's callback takes its
block as `N` over the call count, so it also runs other counts that divide `N` (`pdd_num_inference_steps`); PAI's
module and the port run the trained `N / L`.

`test_one_forward_with_pais_lora_and_heads` injects PAI's LoRA and heads into a tiny diffusers transformer, randomises
them, arms a plan and compares one forward with ours at two different calls (2·10⁻⁴). It also checks that the adapters
change the output. `test_a_whole_denoise_loop_driven_by_pais_hook` registers PAI's own `_PDDStepArm` on that model and
runs test_denoise's torch loop with diffusers' scheduler at `nfe + 1` points, against our `denoise` with `heads`
(5·10⁻⁴ on the final rows). These tests run in float32. The real run's mix (a bf16 backbone and adapters, float32
heads) is not tested against PAI here.

`denoise` holds the two halves together. Weights carrying PDD heads without `heads` would run the base model's
output layers, and `heads` without PDD weights has nothing to fuse; both are refused, as is a schedule whose length
is not `nfe`. The fused heads are written into a copy of the weights, so the caller's dict is left as it was
(`test_denoise_holds_the_heads_and_the_weights_together`).

## 6. The file and the run script

📍 [`VideoX-Fun:videox_fun/models/minimax_h3_pdd.py:100-124`](https://github.com/aigc-apps/VideoX-Fun/blob/98fffa929bb373edcbfa3620e9aa05cd65a53103/videox_fun/models/minimax_h3_pdd.py#L100-L124)
```python
 100 def load_pdd_lora(transformer, pdd_lora_path):
 101     r"""
 102     Attach the parallel heads and LoRA, then load the resolved PDD weights into `transformer`.
 103
 104     A checkpoint directory loads `pdd_ema.safetensors` when present (EMA inference export) and otherwise
 105     `pdd.safetensors`. Returns the config the predict scripts need to arm the heads and pick NFE.
 106     """
 107     path = resolve_pdd_lora_path(pdd_lora_path)
 108     config = load_pdd_config(path)
 109     add_pdd_lora(
 110         transformer,
 111         config["lora_targets"].split(","),
 112         int(config["lora_rank"]),
 113         float(config["lora_alpha"]),
 114     )
 115     attach_parallel_decoder(transformer, int(config["pdd_num_steps"]))
 116     if path.endswith("safetensors"):
 117         from safetensors.torch import load_file
 118         state_dict = load_file(path)
 119     else:
 120         state_dict = torch.load(path, map_location="cpu")
 121     _, unexpected = transformer.load_state_dict(state_dict, strict=False)
 122     print(f"From PDD checkpoint: {path} ({len(state_dict)} tensors, unexpected keys: {len(unexpected)})", flush=True)
 123     assert not unexpected, f"{path} holds keys the parallel decoder does not have, e.g. {unexpected[:3]}."
 124     return config
```

📍 [`src/h3mlx/pdd.py:58-75`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L58-L75)
```python
  58     @classmethod
  59     def from_metadata(cls, meta: dict) -> "PDDMeta":
  60         """The safetensors metadata PAI writes (`apply_pdd_lora` reads the same values from `pdd_config.json`)."""
  61         missing = [k for k in META_KEYS if k not in meta]
  62         if missing:
  63             raise ValueError(f"not a PDD file: its metadata lacks {missing}")
  64         num_steps, block = int(meta["pdd_num_steps"]), int(meta["pdd_block_size"])
  65         if block < 1 or num_steps < 1 or num_steps % block:
  66             raise ValueError(f"pdd_num_steps={num_steps} must be divisible by pdd_block_size={block}")
  67         rank, alpha = int(meta["lora_rank"]), float(meta["lora_alpha"])
  68         if rank < 1:
  69             raise ValueError(f"lora_rank must be positive, got {rank}")
  70         lora.check_alpha("the file's lora_alpha", alpha)
  71         targets = meta["lora_targets"]
  72         targets = tuple(t.strip() for t in (targets.split(",") if isinstance(targets, str) else targets) if t.strip())
  73         if not targets:
  74             raise ValueError("lora_targets names no module")
  75         return cls(num_steps, block, rank, alpha, targets)
```
📍 [`src/h3mlx/pdd.py:229-237`](https://github.com/sublimator/minimax-h3-mlx/blob/4fbf9803dfe01fdda9f3d8b55521198db374a948/src/h3mlx/pdd.py#L229-L237)
```python
 229 def load(path, params: dict, cfg: dict, video_shift: float = 12.0,
 230          audio_shift: float = 3.0) -> tuple[dict, PDDMeta, Heads]:
 231     """The file's LoRA and heads attached to `params` (lazily: data is read on first use), its meta, and the head
 232     controller `denoise` calls before each model call. The shifts are the schedulers' (12 / 3 as released; PAI's
 233     `apply_pdd_lora` takes them from the pipeline's schedulers), and must be the ones the schedule is built with."""
 234     path = Path(path)
 235     tensors, metadata = mx.load(str(path), return_metadata=True)
 236     meta = PDDMeta.from_metadata(metadata)
 237     return attach(params, cfg, tensors, meta), meta, Heads(meta, video_shift, audio_shift)
```

VideoX-Fun's loader reads its configuration from a `pdd_config.json` beside the weights, or falls back to the
released defaults (`load_pdd_config`); PAI's loader does the same. Both load with `strict=False` and refuse a key the
parallel decoder lacks: VideoX-Fun with an `assert`, PAI's module with a `RuntimeError`. The released `.safetensors`
carries the same five values in its metadata, which the port reads instead.
`scripts/run_ref2va.py --pdd FILE` checks the header against the transformer before any weights are read (the plan,
including `--plan-only`, stops there); a generating run then hashes the file. A file under a released name must have the released sha256; any other name is hashed and logged. It attaches
the LoRA and heads and runs `nfe` calls. It refuses the FL2VA file by its released name (same shapes, trained on
the keyframe transformer), `--steps`, and `--hyperflow` or `--turbo` beside it, and `--decode-from` (a
re-decode reads only the saved rows). With `--sparse` it requires `--sparse-dense-steps`: the default dense-call
counts are for 50 calls (NVIDIA) and HyperFlow's 8, and none is validated for PDD (`test_run_script_with_pdd`).

## 7. What is not established

- **On the real weights: one shot so far.** The tests use tiny random models. On an M3 Ultra, the released Ref2VA file
  runs at 1024×576, 124 frames, in 16.3 min (8 calls at 110 s; HyperFlow's take 16.6 min at 113 s). A blind
  comparison on one fast-orbiting shot at three seeds ranked PDD ahead of HyperFlow and LightX2V's Turbo 4-step: a
  centred orbit and the closest return to its first frame in all three seeds, where one HyperFlow seed orbited the
  wrong way. The references differed: PDD and HyperFlow used a 768 px short edge (a 1376×768 reference), Turbo its
  trained `match` sizing (1024×576). One shot, and a moving one, says little about picture quality; a still-camera
  comparison is next.
- **The FL2VA file** (`MiniMax-H3-FL2VA-Acc-8Step.safetensors`) is the same format for the keyframe pipeline. Only the
  ref2va path is wired here.
- **Speed.** The LoRA is unmerged, like HyperFlow's, so each call pays for the adapters: rank 64 here against
  HyperFlow's 256. Fusing the heads before each call (one small contraction per head) has not been timed. Merging
  is not done.