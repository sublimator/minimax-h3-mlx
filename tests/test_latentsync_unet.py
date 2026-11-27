import os
import sys
from pathlib import Path
from types import ModuleType

import mlx.core as mx
import numpy as np
import pytest
import torch

from conftest import FIXTURES, assert_close, state_mx, to_mx
from h3mlx.latentsync import unet_forward
from h3mlx.latentsync.layers import group_norm


@pytest.mark.parametrize("sample,timestep,audio,message", [
    ((2, 13, 4, 4), (), (2, 3, 8), "sample must be"),
    ((2, 12, 3, 4, 4), (), (2, 3, 8), "expected 13"),
    ((2, 13, 3, 4, 4), (3,), (2, 3, 8), "timestep must be"),
    ((2, 13, 3, 4, 4), (), (2, 3, 8), "one sequence per sample frame"),
    ((2, 13, 3, 4, 4), (), (6, 2, 7), "width 8"),
])
def test_unet_rejects_incompatible_inputs(sample, timestep, audio, message):
    config = {"in_channels": 13, "cross_attention_dim": 8}
    with pytest.raises(ValueError, match=message):
        unet_forward({}, config, mx.zeros(sample), mx.zeros(timestep), mx.zeros(audio))


@pytest.fixture
def upstream_unet(monkeypatch):
    root = Path(os.environ.get("H3MLX_LATENTSYNC_REFERENCE", FIXTURES / "latentsync"))
    if not (root / "latentsync/models/unet.py").is_file():
        pytest.skip("fetch the pinned LatentSync reference fixtures")
    pytest.importorskip("einops")
    monkeypatch.syspath_prepend(str(root))
    # The upstream module imports a logger from a training/IO module. Only that
    # logger is replaced, and the direct UNet forward never calls it.
    util = ModuleType("latentsync.utils.util")
    util.zero_rank_log = lambda logger, message: logger.info(message)
    monkeypatch.setitem(sys.modules, util.__name__, util)
    from latentsync.models.unet import UNet3DConditionModel

    return UNet3DConditionModel


def test_released_yaml_gives_numeric_group_norm_epsilon(upstream_unet, monkeypatch):
    root = Path(sys.modules[upstream_unet.__module__].__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from convert_latentsync import reference_unet

    model, config = reference_unet(root)
    assert type(config["norm_eps"]) is float and config["norm_eps"] == 1e-5
    assert type(model.conv_norm_out.eps) is float and model.conv_norm_out.eps == 1e-5
    assert type(model.down_blocks[0].resnets[0].norm1.eps) is float


@pytest.mark.parametrize("per_frame", [True, False])
def test_group_normalization_matches_torch(per_frame):
    x = torch.randn(2, 12, 3, 4, 5)
    norm = torch.nn.GroupNorm(3, 12, eps=1e-5)
    norm.weight.data.normal_()
    norm.bias.data.normal_()
    if per_frame:
        want = norm(x.transpose(1, 2).flatten(0, 1)).reshape(2, 3, 12, 4, 5).transpose(1, 2)
    else:
        want = norm(x)
    params = {"norm." + k: v for k, v in state_mx(norm).items()}
    got = group_norm(to_mx(x).transpose(0, 2, 3, 4, 1), params, "norm", 3, 1e-5, per_frame=per_frame)
    assert_close(got.transpose(0, 4, 1, 2, 3), want, atol=2e-6, rtol=2e-6)


def tiny_config(**changes):
    return dict({
        "in_channels": 13,
        "out_channels": 4,
        "down_block_types": ("CrossAttnDownBlock3D", "DownBlock3D"),
        "up_block_types": ("UpBlock3D", "CrossAttnUpBlock3D"),
        "block_out_channels": (32, 64),
        "layers_per_block": 1,
        "norm_num_groups": 4,
        "attention_head_dim": (4, 8),
        "cross_attention_dim": 8,
        "add_audio_layer": True,
        "use_motion_module": True,
        "motion_module_type": "Vanilla",
        "motion_module_kwargs": {"num_transformer_block": 1, "temporal_position_encoding": True},
    }, **changes)


@pytest.mark.parametrize("per_frame,motion_mid,shape,dtype,atol", [
    (False, False, (2, 13, 3, 8, 10), torch.float32, 2e-4),
    (True, True, (2, 13, 3, 7, 9), torch.float32, 2e-4),
    (False, False, (2, 13, 3, 16, 16), torch.float16, 5e-3),
])
def test_unet_matches_upstream(upstream_unet, per_frame, motion_mid, shape, dtype, atol):
    config = tiny_config(use_inflated_groupnorm=per_frame, motion_module_mid_block=motion_mid)
    if dtype == torch.float16:
        config.update(block_out_channels=(32, 32, 64, 64), attention_head_dim=4,
                      down_block_types=("CrossAttnDownBlock3D",) * 3 + ("DownBlock3D",),
                      up_block_types=("UpBlock3D",) + ("CrossAttnUpBlock3D",) * 3)
    model = upstream_unet(**config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1 if "norm" in name and name.endswith(".weight") else 0, 0.04)
    model.to(dtype=dtype)
    params = {name: (p.transpose(0, 2, 3, 1) if p.ndim == 4 else p) for name, p in state_mx(model).items()}
    sample = torch.randn(shape).to(dtype)
    audio = torch.randn(shape[0], shape[2], 3, 8).to(dtype)
    audio[0].zero_()  # null first, then conditioned, as the inference pipeline stacks them
    timestep = torch.tensor([981, 231])
    with torch.no_grad():
        want = model(sample, timestep, encoder_hidden_states=audio.flatten(0, 1)).sample
    got = unet_forward(params, config, to_mx(sample), to_mx(timestep), to_mx(audio))
    assert got.dtype == to_mx(sample).dtype
    assert_close(got, want, atol=atol, rtol=atol)
    flat = unet_forward(params, config, to_mx(sample), to_mx(timestep), to_mx(audio.flatten(0, 1)))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(flat))
