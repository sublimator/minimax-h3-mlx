"""Parallel Decoding Distillation (PDD): Alibaba PAI's 8-step acceleration for H3 (`alibaba-pai/MiniMax-H3-Acc-LoRAs`).

PDD (arXiv 2607.26004) is not a plain LoRA. Its file holds two things:

- **A LoRA** (rank 64, alpha 64) on every attention and feed-forward Linear of the transformer blocks and the token
  refiner, and on each block's AdaLN projection. Each update is `y += (alpha / rank) * up(down(x))`, which is
  `ops.plinear`'s adapter path with `lora_A = down`, `lora_B = up`.
- **Parallel output heads**: `proj_out` and `audio_proj_out` repeated once per interval of an `N`-interval time grid
  (`N = 32`). A generation step covers a block of `L = 4` intervals with one transformer call, its output head being
  the block's heads averaged with weights proportional to the intervals' lengths (the block's mean velocity), so
  `N / L = 8` calls cover the trajectory. The calls follow H3's standard flow schedule with `N / L + 1` grid points.

Mirrors the inference module PAI ships beside the weights (`minimax_h3_pdd.py` in the Hugging Face repo at
`335001fb`: `pdd_time_grid`, `pdd_sampling_plan`, `MiniMaxH3ParallelHead`, `LoRALinear`, `_PDDStepArm`,
`apply_pdd_lora`); the same maths is in their Apache-2.0 GitHub repo (aigc-apps/VideoX-Fun,
`videox_fun/utils/lora_utils_pdd.py`). `Heads.begin_call` does what their forward hook does: before call `i`, the
two heads are fused for block `i`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import lora
from .denoise import Schedules

HEADS = ("proj_out", "audio_proj_out")
META_KEYS = ("pdd_num_steps", "pdd_block_size", "lora_rank", "lora_alpha", "lora_targets")
REVISION = "335001fb9e5455d68a0caa18ec2e319072150328"  # alibaba-pai/MiniMax-H3-Acc-LoRAs, the release read here
KNOWN_SHA256 = {  # the LFS sha256 of each released file at REVISION (Hugging Face API)
    "MiniMax-H3-Ref2VA-Acc-8Step.safetensors": "111c82e669f6e20e628228172edf39395f1a9fc3ad049793895e542c0f55b18c",
    "MiniMax-H3-FL2VA-Acc-8Step.safetensors": "0b29be7042d883970eb0c20774a9ba03d95669ed80a721bb4d21be8ea0d0a196",
}
PARTITION = {  # the transformer each released file was trained on: same shapes, different weights
    "MiniMax-H3-Ref2VA-Acc-8Step.safetensors": "transformer_ref",
    "MiniMax-H3-FL2VA-Acc-8Step.safetensors": "transformer",
}


@dataclass(frozen=True)
class PDDMeta:
    num_steps: int
    block_size: int
    rank: int
    alpha: float
    targets: tuple[str, ...]

    @property
    def nfe(self) -> int:
        """Transformer calls per video: one per block."""
        return self.num_steps // self.block_size

    @classmethod
    def from_metadata(cls, meta: dict) -> "PDDMeta":
        """The safetensors metadata PAI writes (`apply_pdd_lora` reads the same values from `pdd_config.json`)."""
        missing = [k for k in META_KEYS if k not in meta]
        if missing:
            raise ValueError(f"not a PDD file: its metadata lacks {missing}")
        num_steps, block = int(meta["pdd_num_steps"]), int(meta["pdd_block_size"])
        if block < 1 or num_steps < 1 or num_steps % block:
            raise ValueError(f"pdd_num_steps={num_steps} must be divisible by pdd_block_size={block}")
        rank, alpha = int(meta["lora_rank"]), float(meta["lora_alpha"])
        if rank < 1:
            raise ValueError(f"lora_rank must be positive, got {rank}")
        lora.check_alpha("the file's lora_alpha", alpha)
        targets = meta["lora_targets"]
        targets = tuple(t.strip() for t in (targets.split(",") if isinstance(targets, str) else targets) if t.strip())
        if not targets:
            raise ValueError("lora_targets names no module")
        return cls(num_steps, block, rank, alpha, targets)

    def schedules(self, video_shift: float = 12.0, audio_shift: float = 3.0) -> Schedules:
        """`nfe + 1` grid points of H3's standard schedule (PAI's script: `num_inference_steps=nfe + 1`)."""
        return Schedules.make(self.nfe + 1, video_shift, audio_shift)


# --- the time grid and the plans ----------------------------------------------------------------------------------


def torch_linspace_f64(start: float, end: float, steps: int) -> np.ndarray:
    """torch.linspace(start, end, steps, dtype=float64), from torch itself (CPU torch is already a dependency): its
    float64 fill rounds differently from np.linspace's in the last bit."""
    import torch

    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}")
    return torch.linspace(start, end, steps, dtype=torch.float64).numpy()


def shifted_sigma(shift: float, sigma: np.ndarray) -> np.ndarray:
    """`shifted_sigma`: the flow-shift map, float64."""
    return shift * sigma / (1 + (shift - 1) * sigma)


def time_grid(shift: float, num_steps: int) -> np.ndarray:
    """`pdd_time_grid`: the ascending grid 0 = t_0 < ... < t_N = 1 of one schedule, float64."""
    return 1.0 - shifted_sigma(shift, torch_linspace_f64(1.0, 0.0, num_steps + 1))


def sampling_plan(step_sizes: np.ndarray, start: int, block_size: int) -> np.ndarray:
    """`pdd_sampling_plan`: a (1, N) row with block [start, start + L) weighted by its intervals' share of the
    block's span, the rest zero: the block's mean velocity. float64, as upstream before its `.float()`."""
    plan = np.zeros((1, step_sizes.shape[0]), dtype=step_sizes.dtype)
    span = step_sizes[start:start + block_size].sum()
    plan[0, start:start + block_size] = step_sizes[start:start + block_size] / span
    return plan


def fuse_head(plan: np.ndarray, weight: mx.array, bias: mx.array | None) -> tuple[mx.array, mx.array | None]:
    """`MiniMaxH3ParallelHead.forward`'s fused Linear: the plan, cast to the heads' dtype, contracted with the N heads
    (`einsum("pn,noi->poi")`), then flattened over the plan's one direction."""
    p = mx.array(plan.astype(np.float32)).astype(weight.dtype)  # upstream: `.float()`, then `.to(weight.dtype)`
    w = mx.einsum("pn,noi->poi", p, weight).reshape(-1, weight.shape[-1])
    b = None if bias is None else mx.einsum("pn,no->po", p, bias).reshape(-1)
    return w, b


class Heads:
    """The per-call head fusion `apply_pdd_lora` installs as a forward hook (`_PDDStepArm`). `denoise` calls
    `begin_call(i, params)` before each model call; it writes block `i`'s fused heads as `proj_out.weight` /
    `.bias` and `audio_proj_out.weight` / `.bias`. The N heads stay under `<head>.pdd_weight` / `.pdd_bias`."""

    def __init__(self, meta: PDDMeta, video_shift: float = 12.0, audio_shift: float = 3.0):
        self.meta = meta
        self.steps = {"proj_out": np.diff(time_grid(video_shift, meta.num_steps)),
                      "audio_proj_out": np.diff(time_grid(audio_shift, meta.num_steps))}
        self.calls = 0

    def plan(self, head: str, call: int) -> np.ndarray:
        return sampling_plan(self.steps[head], call * self.meta.block_size, self.meta.block_size)

    def begin_call(self, call: int, params: dict) -> None:
        if not 0 <= call < self.meta.nfe:
            raise ValueError(f"PDD has {self.meta.nfe} calls; call {call} is outside them")
        for head in HEADS:
            w, b = fuse_head(self.plan(head, call), params[head + ".pdd_weight"], params.get(head + ".pdd_bias"))
            params[head + ".weight"] = w
            if b is not None:
                params[head + ".bias"] = b
        self.calls += 1


# --- the file ----------------------------------------------------------------------------------------------------


def read_header(path) -> tuple[PDDMeta, dict]:
    """(meta, {key: shape}) from the file's header, without reading tensor data."""
    tensors, metadata = mx.load(str(path), return_metadata=True)
    return PDDMeta.from_metadata(metadata), {k: tuple(v.shape) for k, v in tensors.items()}


def plan_from_keys(keys, meta: PDDMeta) -> tuple[dict, list[str]]:
    """({module: {"down": key, "up": key}}, [heads present]) from the file's keys. Anything else is refused, as
    `apply_pdd_lora` refuses unexpected keys; a LoRA module must match a target suffix, as `add_lora` selects them."""
    modules, heads, bad = {}, set(), []
    for key in keys:
        if any(key == f"{h}.{p}" for h in HEADS for p in ("weight", "bias")):
            heads.add(key.rsplit(".", 1)[0])
            continue
        mod, _, part = key.rpartition(".")
        if part not in ("lora_down", "lora_up") or not any(mod.endswith(t) for t in meta.targets):
            bad.append(key)
            continue
        modules.setdefault(mod, {})["down" if part == "lora_down" else "up"] = key
    if bad:
        raise ValueError(f"keys a PDD model does not have: {bad[:5]}")
    keys = set(keys)
    headless = [h for h in sorted(heads) if h + ".weight" not in keys]
    if headless:
        raise ValueError(f"a parallel head's bias without its weight: {headless}")
    half = [m for m, d in modules.items() if len(d) != 2]
    if half:
        raise ValueError(f"modules with only one of lora_down / lora_up: {half[:5]}")
    return modules, sorted(heads)


def check(modules: dict, heads: list[str], shapes: dict, meta: PDDMeta, cfg: dict) -> None:
    """Every LoRA lands on a Linear the forward runs through `plinear`, with the file's rank and that Linear's
    shape; both heads are present as (N, out, in) and (N, out)."""
    wired = lora.wired_shapes(cfg)
    for mod, keys in sorted(modules.items()):
        if mod not in wired:
            raise ValueError(f"{mod}: no such Linear in this transformer, or one the port doesn't route through plinear")
        out_f, in_f = wired[mod]
        down, up = shapes[keys["down"]], shapes[keys["up"]]
        if down != (meta.rank, in_f) or up != (out_f, meta.rank):
            raise ValueError(f"{mod}: lora_down {down} / lora_up {up} do not fit ({out_f}, {in_f}) at rank {meta.rank}")
    for head in HEADS:
        if head not in heads:
            raise ValueError(f"the file has no parallel {head}")
        out_f, in_f = wired[head]
        if shapes[head + ".weight"] != (meta.num_steps, out_f, in_f):
            raise ValueError(f"{head}.weight {shapes[head + '.weight']} is not ({meta.num_steps}, {out_f}, {in_f})")
        if head + ".bias" in shapes and shapes[head + ".bias"] != (meta.num_steps, out_f):
            raise ValueError(f"{head}.bias {shapes[head + '.bias']} is not ({meta.num_steps}, {out_f})")


def attach(params: dict, cfg: dict, tensors: dict, meta: PDDMeta) -> dict:
    """A new state dict: each LoRA as `<module>.lora_A.weight` / `.lora_B.weight` (in the module's dtype: upstream
    casts its adapter to the activations, which `plinear` casts to the adapter's dtype), its scaling if it isn't 1,
    and the N heads as `<head>.pdd_weight` / `.pdd_bias` in the heads' dtype (float32 here, as diffusers keeps them)."""
    carried = lora.carried_lora_keys(params) + sorted(k for k in params if k.endswith(".pdd_weight"))
    if carried:
        raise ValueError(f"these weights already carry an adapter ({len(carried)} keys, e.g. {carried[:3]}): PDD "
                         "attaches to the base weights")
    modules, heads = plan_from_keys(tensors, meta)
    check(modules, heads, {k: tuple(v.shape) for k, v in tensors.items()}, meta, cfg)
    out = dict(params)
    scaling = meta.alpha / meta.rank
    for mod, keys in modules.items():
        dtype = params[mod + ".weight"].dtype
        out[mod + ".lora_A.weight"] = tensors[keys["down"]].astype(dtype)
        out[mod + ".lora_B.weight"] = tensors[keys["up"]].astype(dtype)
        if scaling != 1.0:
            out[mod + ".lora_scaling"] = mx.array(scaling, dtype=mx.float32)
    for head in heads:
        dtype = params[head + ".weight"].dtype
        out[head + ".pdd_weight"] = tensors[head + ".weight"].astype(dtype)
        if head + ".bias" in tensors:
            out[head + ".pdd_bias"] = tensors[head + ".bias"].astype(dtype)
    return out


def load(path, params: dict, cfg: dict, video_shift: float = 12.0,
         audio_shift: float = 3.0) -> tuple[dict, PDDMeta, Heads]:
    """The file's LoRA and heads attached to `params` (lazily: data is read on first use), its meta, and the head
    controller `denoise` calls before each model call. The shifts are the schedulers' (12 / 3 as released; PAI's
    `apply_pdd_lora` takes them from the pipeline's schedulers), and must be the ones the schedule is built with."""
    path = Path(path)
    tensors, metadata = mx.load(str(path), return_metadata=True)
    meta = PDDMeta.from_metadata(metadata)
    return attach(params, cfg, tensors, meta), meta, Heads(meta, video_shift, audio_shift)


__all__ = ["HEADS", "PARTITION", "Heads", "PDDMeta", "attach", "check", "fuse_head", "load", "plan_from_keys", "read_header",
           "sampling_plan", "shifted_sigma", "time_grid", "torch_linspace_f64"]
