"""LightX2V's MiniMax-H3 Turbo LoRAs (ModelTC; Hugging Face `lightx2v/Minimax-h3-Turbo`): plain PEFT LoRAs on the
attention and feed-forward Linears of every block and refiner block, distilled for a few Euler calls on H3's own
schedule.

Nothing new runs at sampling. The file is an ordinary `h3mlx.lora` adapter (PEFT's `.default.` key infix, the network
alpha in the header's `alpha`), attached by `lora.for_sampling` at scale 1, and the schedule is H3's at `nfe + 1`
grid points: ModelTC's `inference_minimax_h3.py` calls diffusers' pipeline with `num_inference_steps = steps + 1`.
What this module adds is what a file does not say: how many calls and which shifts each release was distilled for
(ModelTC's model specs), and the reference sizing its Ref2VA workflow trains and samples with (`match`, in
`references.image_reference_size_match`)."""

from dataclasses import dataclass
from pathlib import Path

from . import lora
from .denoise import Schedules

REVISION = "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e"  # lightx2v/Minimax-h3-Turbo on Hugging Face, the files read here
SPECS_REVISION = "02e26d591f7a04d5d1a074c9566d5dd4f22f6225"  # github.com/ModelTC/Minimax-H3-Turbo: model specs, scripts


@dataclass(frozen=True)
class Release:
    """One released file: its LFS sha256, the transformer it was trained on, and the sampling it was distilled for."""

    sha256: str
    partition: str
    nfe: int
    video_shift: float
    audio_shift: float
    alpha: float
    reference_resize: str


KNOWN = {
    # Model specs: "Ref2VA Turbo 4-step v0.1 | Ref2VA | 544p mixed aspect ratio | 12 / 3 | 4 | 4"; the DIFFUSERS guide
    # runs it at `--inference-steps 4` with the script's default `--lora-alpha 8`, which the header's alpha matches.
    "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors": Release(
        "9e642fc8749c74f8da5e2382877ab5c7aa37b9a73b7fd0d6d457bd1b3cb1ae99", "transformer_ref", 4, 12.0, 3.0, 8.0, "match"),
    # LightX2V at e574493 (configs/minimax_h3_roll/minimax_h3_ref2av_bf16_8step.json, scripts/minimax_h3_roll/README.md):
    # "video/audio shifts 12/3, alpha=8, and reference_image_resize_mode='match'", 8 Euler steps, strength 1.
    "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors": Release(
        "9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2", "transformer_ref", 8, 12.0, 3.0, 8.0, "match"),
    # Left out: Ref2VA 4-step v1.0 768p and 8-step v1.1 768p (nothing published gives their shifts; the 768p FL2VA
    # 4-step file needed a video shift of 6 and an alpha of 128).
}
KEYFRAME_PREFIX = "minimax_h3_fl2v_"  # every released FL2VA file: the keyframe transformer's, same shapes as ref2va's


def partition(path) -> str | None:
    """The transformer a released file was trained on, by its name: a known release's, `transformer` for any FL2VA
    file, else None (unknown)."""
    name = Path(path).name
    if name in KNOWN:
        return KNOWN[name].partition
    return "transformer" if name.startswith(KEYFRAME_PREFIX) else None


def release(path) -> Release | None:
    """The release a file is, by its name; None for any other name."""
    return KNOWN.get(Path(path).name)


def _header_alpha(header: dict):
    """The alpha a header actually gives (diffusers' `lora_adapter_metadata` with a `lora_alpha`, or a plain `alpha`
    that is a positive, finite number), else None. `lora.read` would fall back to the rank for anything less (an
    unparsable or empty entry), which for a Turbo file means the wrong scale."""
    import json
    import math

    raw = header.get(lora.METADATA_KEY)
    if raw:
        try:
            config = json.loads(raw)
        except ValueError:
            return None
        if config is not None:  # a JSON null is no metadata, as `lora.read` treats it: fall through to `alpha`
            return config.get("lora_alpha") if isinstance(config, dict) else None
    try:
        a = float(header.get("alpha", "nan"))
    except ValueError:
        return None
    return a if math.isfinite(a) and a > 0 else None


def load(path, cfg: dict, alpha: float | None = None) -> lora.Adapter:
    """The adapter, checked: it covers exactly the attention and feed-forward Linears of every block and refiner
    block (PEFT injects one into each module the six targets match, and ModelTC's loader refuses a file that misses
    any of them), at one rank (ModelTC refuses mixed ranks), and with a known alpha.

    The alpha: ModelTC's loader takes it from its `--lora-alpha` (default 8), not from the file; the released files
    write that value in the header, which `lora.read` takes as the network alpha. A file with no alpha in its header
    needs `alpha` given (here a missing one would mean alpha = rank, scale 1: sixteen times ModelTC's 8 / 128 at rank
    128). Given beside a header alpha, the two must agree; a released file must carry its released alpha."""
    import mlx.core as mx

    tensors, header = mx.load(str(path), return_metadata=True)
    want = {f"{m}.lora_{x}.default.weight" for m in lora.block_modules(cfg) for x in "AB"}
    missing, other = sorted(want - set(tensors)), sorted(set(tensors) - want)
    if missing or other:  # ModelTC compares the raw keys with the ones PEFT injects, before reading anything
        raise ValueError(f"{Path(path).name} is not this transformer's Turbo LoRA (a pure PEFT state dict on every "
                         f"block's and refiner block's six Linears): missing {missing[:3]}, other keys {other[:3]}")
    in_file = _header_alpha(header) is not None
    if alpha is not None:
        lora.check_alpha("the given alpha", alpha)
    elif not in_file:
        raise ValueError(f"{Path(path).name}: the header carries no alpha; ModelTC's loader takes it from --lora-alpha "
                         "(default 8): pass it (--turbo-alpha)")
    adapter = lora.read(tensors, header)
    if alpha is not None:
        if in_file and set(adapter.alpha.values()) != {float(alpha)}:
            raise ValueError(f"{Path(path).name}: the given alpha {alpha} is not the header's "
                             f"{sorted(set(adapter.alpha.values()))}")
        adapter = lora.Adapter(adapter.tensors, {m: float(alpha) for m in adapter.alpha})
    lora.check(adapter, cfg)
    want = set(lora.block_modules(cfg))
    missing, extra = sorted(want - set(adapter.modules)), sorted(set(adapter.modules) - want)
    if missing or extra:
        raise ValueError(f"not a Turbo adapter for this transformer: missing {missing[:3]}, other modules {extra[:3]}")
    ranks = sorted({adapter.rank(m) for m in adapter.modules})
    if len(ranks) != 1:
        raise ValueError(f"mixed LoRA ranks {ranks}: ModelTC's loader takes one rank")
    known = release(path)
    if known is not None:
        alphas = set(adapter.alpha.values())
        if alphas != {known.alpha}:
            raise ValueError(f"{Path(path).name}: alpha {sorted(alphas)} is not the released {known.alpha}")
    return adapter


def schedules(nfe: int, video_shift: float = 12.0, audio_shift: float = 3.0) -> Schedules:
    """H3's schedule at `nfe + 1` grid points: `nfe` calls."""
    if nfe < 1:
        raise ValueError(f"a Turbo run makes at least one call, got {nfe}")
    return Schedules.make(nfe + 1, video_shift, audio_shift)


__all__ = ["KEYFRAME_PREFIX", "KNOWN", "REVISION", "SPECS_REVISION", "Release", "load", "partition", "release", "schedules"]
