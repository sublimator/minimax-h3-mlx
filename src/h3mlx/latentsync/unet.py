"""The inference interface of LatentSync 1.6's UNet3DConditionModel."""

from collections.abc import Mapping
from math import log

import mlx.core as mx

from ..ops import silu
from .layers import conv, group_norm, project, resnet, spatial_transformer, temporal_transformer


_DOWN_TYPES = ("CrossAttnDownBlock3D",) * 3 + ("DownBlock3D",)
_UP_TYPES = ("UpBlock3D",) + ("CrossAttnUpBlock3D",) * 3


def _timestep_embedding(params, config, timestep, batch):
    width = params["time_embedding.linear_1.weight"].shape[1]
    half = width // 2
    time = mx.broadcast_to(mx.array(timestep).reshape(-1), (batch,)).astype(mx.float32)
    exponent = -log(10000.0) * mx.arange(half, dtype=mx.float32) / (half - config.get("freq_shift", 0))
    angles = time[:, None] * mx.exp(exponent)
    sine, cosine = mx.sin(angles), mx.cos(angles)
    emb = mx.concatenate((cosine, sine) if config.get("flip_sin_to_cos", True) else (sine, cosine), axis=-1)
    if width % 2:
        emb = mx.pad(emb, ((0, 0), (0, 1)))
    emb = emb.astype(params["time_embedding.linear_1.weight"].dtype)
    return project(silu(project(emb, params, "time_embedding.linear_1")), params, "time_embedding.linear_2")


def _resize_nearest(x, height, width):
    """Torch's legacy nearest indices floor the input coordinate."""
    if (height, width) == (2 * x.shape[2], 2 * x.shape[3]):
        return mx.repeat(mx.repeat(x, 2, axis=2), 2, axis=3)
    return mx.take(mx.take(x, mx.arange(height) * x.shape[2] // height, axis=2),
                   mx.arange(width) * x.shape[3] // width, axis=3)


def _condition(x, audio, params, name, layer, heads, groups, *, cross, motion):
    if cross:
        x = spatial_transformer(x, audio, params, f"{name}.attentions.{layer}", heads, groups)
    if motion is not None:
        x = temporal_transformer(x, params, f"{name}.motion_modules.{layer}.temporal_transformer", motion)
    mx.eval(x)
    return x


def unet_forward(
    params: Mapping[str, mx.array],
    config: Mapping[str, object],
    sample: mx.array,
    timestep: int | float | mx.array,
    encoder_hidden_states: mx.array | None = None,
) -> mx.array:
    """Predict noise as a (B, out_channels, F, H, W) array in the sample dtype.

    ``config`` is the ``model`` section of the upstream YAML. ``params`` uses
    upstream state-dict names, with convolution weights in MLX (O, KH, KW, I)
    order. The caller owns both mappings.

    ``sample`` has order (B, C, F, H, W). The 1.6 pipeline concatenates four
    noisy latent channels, one mask channel, four masked-image channels, and
    four reference-image channels. The timestep can be scalar or per batch.

    Audio conditioning is (B*F, tokens, cross_attention_dim), with frames
    contiguous within each batch item. A (B, F, tokens, cross_attention_dim)
    array is equivalent. With classifier-free guidance the caller stacks
    unconditional then conditioned samples and audio and combines the two
    predictions after this call. The released chunk size is 16 frames, with
    shorter final chunks accepted. No scheduler step is taken here.
    """
    if sample.ndim != 5 or not all(sample.shape):
        raise ValueError(f"sample must be nonempty (B, C, F, H, W), got {sample.shape}")
    batch, channels, frames, _, _ = sample.shape
    in_channels = config.get("in_channels", 4)
    if channels != in_channels:
        raise ValueError(f"sample has {channels} channels, expected {in_channels}")
    if isinstance(timestep, mx.array) and timestep.shape not in ((), (1,), (batch,)):
        raise ValueError(f"timestep must be scalar or have one value per batch item, got {timestep.shape}")
    if encoder_hidden_states is not None:
        shape = encoder_hidden_states.shape
        if not (len(shape) == 3 and shape[0] == batch * frames
                or len(shape) == 4 and shape[:2] == (batch, frames)):
            raise ValueError(f"audio must have one sequence per sample frame, got {shape} for B={batch}, F={frames}")
        width = config.get("cross_attention_dim", 1280)
        if shape[-2] == 0 or shape[-1] != width:
            raise ValueError(f"audio needs nonempty sequences of width {width}, got {shape}")
        encoder_hidden_states = encoder_hidden_states.reshape(batch * frames, *shape[-2:])

    down = tuple(config.get("down_block_types", _DOWN_TYPES))
    up = tuple(config.get("up_block_types", _UP_TYPES))
    stages = len(config.get("block_out_channels", (320, 640, 1280, 1280)))
    if not stages or len(down) != stages or len(up) != stages:
        raise ValueError("block_out_channels, down_block_types and up_block_types must have the same nonzero length")
    if any(t not in _DOWN_TYPES for t in down) or any(t not in _UP_TYPES for t in up):
        raise ValueError("unsupported LatentSync UNet block type")
    if config.get("mid_block_type", "UNetMidBlock3DCrossAttn") != "UNetMidBlock3DCrossAttn":
        raise ValueError("LatentSync requires UNetMidBlock3DCrossAttn")
    only_cross = config.get("only_cross_attention", False)
    if (any(only_cross) if isinstance(only_cross, (tuple, list)) else only_cross) or config.get("dual_cross_attention"):
        raise ValueError("LatentSync 1.6 uses spatial self-attention followed by audio cross-attention")
    if config.get("class_embed_type") is not None or config.get("num_class_embeds") is not None:
        raise ValueError("LatentSync 1.6 does not use class embeddings")
    if config.get("act_fn", "silu") not in ("silu", "swish"):
        raise ValueError("LatentSync 1.6 uses SiLU")

    groups = config.get("norm_num_groups", 32)
    eps = float(config.get("norm_eps", 1e-5))
    per_frame = config.get("use_inflated_groupnorm", False)
    time_norm = config.get("resnet_time_scale_shift", "default")
    if time_norm not in ("default", "scale_shift"):
        raise ValueError(f"unsupported ResNet time normalization {time_norm!r}")
    layers = config.get("layers_per_block", 2)
    head_count = config.get("attention_head_dim", 8)  # upstream's argument names the number of heads
    heads = (head_count,) * stages if isinstance(head_count, int) else tuple(head_count)
    if len(heads) != stages or any(n <= 0 for n in heads):
        raise ValueError("attention_head_dim must give a positive head count for every stage")

    motion = config.get("motion_module_kwargs", {}) if config.get("use_motion_module", False) else None
    if motion is not None and config.get("motion_module_type") != "Vanilla":
        raise ValueError("LatentSync supports the Vanilla motion module")
    motion_scales = config.get("motion_module_resolutions", (1, 2, 4, 8))
    down_motion = None if config.get("motion_module_decoder_only", False) else motion
    mid_motion = motion if config.get("motion_module_mid_block", False) else None

    emb = _timestep_embedding(params, config, timestep, batch)

    def residual(x, name, scale=1.0):
        return resnet(x, emb, params, name, groups, eps, per_frame=per_frame,
                      scale_shift=time_norm == "scale_shift", scale=scale)

    x = sample.transpose(0, 2, 3, 4, 1)
    if config.get("center_input_sample", False):
        x = 2 * x - 1
    x = conv(x, params, "conv_in", padding=1)
    skips = [x]
    for i, block_type in enumerate(down):
        name = f"down_blocks.{i}"
        cross = block_type == "CrossAttnDownBlock3D"
        stage_motion = down_motion if 2 ** i in motion_scales else None
        for j in range(layers):
            x = residual(x, f"{name}.resnets.{j}")
            x = _condition(x, encoder_hidden_states, params, name, j, heads[i], groups, cross=cross, motion=stage_motion)
            skips.append(x)
        if i + 1 < stages:
            x = conv(x, params, f"{name}.downsamplers.0.conv", stride=2, padding=config.get("downsample_padding", 1))
            skips.append(x)

    mid_scale = config.get("mid_block_scale_factor", 1.0)
    x = residual(x, "mid_block.resnets.0", mid_scale)
    x = _condition(x, encoder_hidden_states, params, "mid_block", 0, heads[-1], groups, cross=True, motion=mid_motion)
    x = residual(x, "mid_block.resnets.1", mid_scale)

    for i, block_type in enumerate(up):
        name = f"up_blocks.{i}"
        cross = block_type == "CrossAttnUpBlock3D"
        # The pinned constructor indexes decoder motion from scale 8 even on a reduced test model.
        stage_motion = motion if 2 ** (3 - i) in motion_scales else None
        for j in range(layers + 1):
            x = residual(mx.concatenate((x, skips.pop()), axis=-1), f"{name}.resnets.{j}")
            x = _condition(x, encoder_hidden_states, params, name, j, heads[-i - 1], groups,
                           cross=cross, motion=stage_motion)
        if i + 1 < stages:
            h, w = skips[-1].shape[2:4]
            x = conv(_resize_nearest(x, h, w), params, f"{name}.upsamplers.0.conv", padding=1)

    x = group_norm(x, params, "conv_norm_out", groups, eps, per_frame=per_frame)
    return conv(silu(x), params, "conv_out", padding=1).transpose(0, 4, 1, 2, 3)
