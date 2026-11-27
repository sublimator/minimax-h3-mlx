"""Conversion of the pinned LatentSync UNet checkpoint to MLX."""

import hashlib
import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import mlx.core as mx


def normalize_model_config(config: Mapping) -> dict:
    """Match OmegaConf's numeric epsilon when PyYAML parsed '1e-5' as text."""
    result = dict(config)
    if "norm_eps" in result:
        eps = float(result["norm_eps"])
        if not isfinite(eps) or eps <= 0:
            raise ValueError(f"norm_eps must be positive and finite, got {eps}")
        result["norm_eps"] = eps
    return result


def checkpoint_state(path):
    """Read the released checkpoint's tensor mapping with PyTorch's restricted loader."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not state or any(not isinstance(k, str) for k in state):
        raise ValueError("expected a LatentSync checkpoint with a nonempty state_dict")
    return state


def convert_state(state, expected_shapes: Mapping[str, tuple[int, ...]], *, dtype=mx.float32):
    """Match every upstream weight/buffer, keeping names and converting OIHW convolutions to OHWI."""
    import torch

    if dtype not in (mx.float32, mx.float16, mx.bfloat16):
        raise ValueError(f"unsupported target weight dtype {dtype}")
    missing, extra = sorted(expected_shapes.keys() - state.keys()), sorted(state.keys() - expected_shapes.keys())
    if missing or extra:
        raise ValueError(f"UNet state keys differ: missing {missing[:8]}, unexpected {extra[:8]}")
    for name, shape in expected_shapes.items():
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise ValueError(f"{name}: expected a strided tensor")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name}: shape {tuple(tensor.shape)} does not match {shape}")
        if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"{name}: expected float32, float16 or bfloat16, got {tensor.dtype}")

    out = {}
    for name, tensor in state.items():
        value = tensor.detach().cpu()
        if value.ndim == 4:  # all four-dimensional UNet state entries are Conv2d weights
            value = value.permute(0, 2, 3, 1)
        if value.dtype == torch.bfloat16:
            value = value.float()  # NumPy has no bfloat16, and the widening is exact
        out[name] = mx.array(value.contiguous().numpy()).astype(dtype)
    return out


def load_converted(path) -> tuple[dict, dict]:
    """Open the weights lazily, with the model config saved alongside the OHWI tensors."""
    weights, metadata = mx.load(str(path), return_metadata=True)
    if metadata.get("latentsync_unet") != "1.6" or metadata.get("conv_layout") != "OHWI":
        raise ValueError(f"{path} is not a converted LatentSync 1.6 UNet")
    config = json.loads(metadata["model_config"])
    if not isinstance(config, dict):
        raise ValueError("converted LatentSync weights need a model config mapping")
    return weights, normalize_model_config(config)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
