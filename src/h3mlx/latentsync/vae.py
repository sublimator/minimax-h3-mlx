"""The Stable Diffusion VAE LatentSync encodes and decodes faces with.

The pipeline (`lipsync_pipeline.py`) calls diffusers `AutoencoderKL`: `encode`, then
`(sample - shift_factor) * scaling_factor`, and the reverse of that before `decode`. The mid block's
self-attention is included: one head per `attention_head_dim`, group norm, softmax in float32, residual.

`SD_VAE_FT_MSE_REVISION` is the Hub revision to fetch when a real-weight check is run. The weights
are not in this repo.
"""

from __future__ import annotations

import mlx.core as mx

# huggingface.co/stabilityai/sd-vae-ft-mse, the revision resolved when this module was added.
SD_VAE_FT_MSE_REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _group_norm(x: mx.array, weight: mx.array, bias: mx.array, groups: int, eps: float = 1e-6) -> mx.array:
    """GroupNorm on NCHW, the biased variance PyTorch uses."""
    n, c, h, w = x.shape
    y = x.reshape(n, groups, c // groups, h, w)
    mean = mx.mean(y, axis=(2, 3, 4), keepdims=True)
    var = mx.var(y, axis=(2, 3, 4), keepdims=True)
    y = (y - mean) * mx.rsqrt(var + eps)
    y = y.reshape(n, c, h, w)
    return y * weight.reshape(1, -1, 1, 1) + bias.reshape(1, -1, 1, 1)


def _conv2d(x: mx.array, weight: mx.array, bias: mx.array | None, stride: int = 1, padding: int = 0) -> mx.array:
    """NCHW conv. `weight` is MLX OHWI."""
    y = mx.conv2d(mx.transpose(x, (0, 2, 3, 1)), weight, stride=stride, padding=padding)
    if bias is not None:
        y = y + bias
    return mx.transpose(y, (0, 3, 1, 2))


def _resnet(x: mx.array, params: dict, prefix: str, groups: int) -> mx.array:
    h = _silu(_group_norm(x, params[prefix + ".norm1.weight"], params[prefix + ".norm1.bias"], groups))
    h = _conv2d(h, params[prefix + ".conv1.weight"], params[prefix + ".conv1.bias"], padding=1)
    h = _silu(_group_norm(h, params[prefix + ".norm2.weight"], params[prefix + ".norm2.bias"], groups))
    h = _conv2d(h, params[prefix + ".conv2.weight"], params[prefix + ".conv2.bias"], padding=1)
    shortcut = prefix + ".conv_shortcut.weight"
    if shortcut in params:
        x = _conv2d(x, params[shortcut], params[prefix + ".conv_shortcut.bias"])
    return x + h


def _downsample(x: mx.array, params: dict, prefix: str) -> mx.array:
    """Diffusers `Downsample2D` with `padding=0`: one zero on the right and the bottom, then stride 2."""
    x = mx.pad(x, [(0, 0), (0, 0), (0, 1), (0, 1)])
    return _conv2d(x, params[prefix + ".conv.weight"], params[prefix + ".conv.bias"], stride=2)


def _upsample(x: mx.array, params: dict, prefix: str) -> mx.array:
    """Nearest ×2, then the 3×3 conv. Repeating along H and W is nearest for an integer factor of 2."""
    x = mx.repeat(mx.repeat(x, 2, axis=2), 2, axis=3)
    return _conv2d(x, params[prefix + ".conv.weight"], params[prefix + ".conv.bias"], padding=1)


def _down_blocks(x: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> mx.array:
    for i, _out in enumerate(channels):
        for j in range(layers):
            x = _resnet(x, params, f"encoder.down_blocks.{i}.resnets.{j}", groups)
        if i != len(channels) - 1:
            x = _downsample(x, params, f"encoder.down_blocks.{i}.downsamplers.0")
    return x


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None) -> mx.array:
    """x is (..., in). weight is (out, in)."""
    y = x @ mx.transpose(weight)
    return y if bias is None else y + bias


def _attention(x: mx.array, params: dict, prefix: str, groups: int) -> mx.array:
    """Mid-block self-attention. The VAE sets the head dim to the channel count, so this is one head.

    Group norm over the spatial axis, float32 softmax, residual, `rescale_output_factor` 1.
    """
    n, c, h, w = x.shape
    seq = mx.transpose(x.reshape(n, c, h * w), (0, 2, 1))  # (n, hw, c)
    normed = _group_norm(mx.transpose(seq, (0, 2, 1)).reshape(n, c, h * w, 1),
                         params[prefix + ".group_norm.weight"], params[prefix + ".group_norm.bias"], groups)
    hidden = mx.transpose(normed.reshape(n, c, h * w), (0, 2, 1))
    q = _linear(hidden, params[prefix + ".to_q.weight"], params[prefix + ".to_q.bias"])
    k = _linear(hidden, params[prefix + ".to_k.weight"], params.get(prefix + ".to_k.bias"))
    v = _linear(hidden, params[prefix + ".to_v.weight"], params[prefix + ".to_v.bias"])
    scale = c ** -0.5
    probs = mx.softmax((q @ mx.transpose(k, (0, 2, 1)) * scale).astype(mx.float32), axis=-1).astype(q.dtype)
    out = _linear(probs @ v, params[prefix + ".to_out.0.weight"], params[prefix + ".to_out.0.bias"])
    out = mx.transpose(out, (0, 2, 1)).reshape(n, c, h, w)
    return out + x


def _mid(x: mx.array, params: dict, prefix: str, groups: int) -> mx.array:
    x = _resnet(x, params, f"{prefix}.resnets.0", groups)
    attn = f"{prefix}.attentions.0.to_q.weight"
    if attn in params:
        x = _attention(x, params, f"{prefix}.attentions.0", groups)
    x = _resnet(x, params, f"{prefix}.resnets.1", groups)
    return x


def _up_blocks(x: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> mx.array:
    for i in range(len(channels)):
        for j in range(layers + 1):
            x = _resnet(x, params, f"decoder.up_blocks.{i}.resnets.{j}", groups)
        if i != len(channels) - 1:
            x = _upsample(x, params, f"decoder.up_blocks.{i}.upsamplers.0")
    return x


def _encoder(x: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> mx.array:
    x = _conv2d(x, params["encoder.conv_in.weight"], params["encoder.conv_in.bias"], padding=1)
    x = _down_blocks(x, params, channels, layers, groups)
    x = _mid(x, params, "encoder.mid_block", groups)
    x = _silu(_group_norm(x, params["encoder.conv_norm_out.weight"], params["encoder.conv_norm_out.bias"], groups))
    return _conv2d(x, params["encoder.conv_out.weight"], params["encoder.conv_out.bias"], padding=1)


def _decoder(z: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> mx.array:
    z = _conv2d(z, params["decoder.conv_in.weight"], params["decoder.conv_in.bias"], padding=1)
    z = _mid(z, params, "decoder.mid_block", groups)
    z = _up_blocks(z, params, channels, layers, groups)
    z = _silu(_group_norm(z, params["decoder.conv_norm_out.weight"], params["decoder.conv_norm_out.bias"], groups))
    return _conv2d(z, params["decoder.conv_out.weight"], params["decoder.conv_out.bias"], padding=1)


def posterior_sample(mean: mx.array, logvar: mx.array, generator=None, *, noise: mx.array | None = None) -> mx.array:
    """Use the provided chunk draw, or draw a single posterior from the caller's generator."""
    if noise is None:
        import torch

        dtype = {mx.float32: torch.float32, mx.float16: torch.float16, mx.bfloat16: torch.bfloat16}[mean.dtype]
        draw = torch.randn(tuple(mean.shape), dtype=dtype, device="cpu", generator=generator)
        noise = mx.array(draw.float().numpy(), dtype=mean.dtype)
    return mean + mx.exp(logvar * 0.5) * noise.astype(mean.dtype)


def encode(x: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> tuple[mx.array, mx.array]:
    """`(mean, logvar)` of `AutoencoderKL.encode`, logvar clamped to [-30, 20]. `x` is NCHW."""
    moments = _encoder(x, params, channels, layers, groups)
    if "quant_conv.weight" in params:
        moments = _conv2d(moments, params["quant_conv.weight"], params["quant_conv.bias"])
    mean, logvar = mx.split(moments, 2, axis=1)
    return mean, mx.clip(logvar, -30.0, 20.0)


def decode(z: mx.array, params: dict, channels: tuple[int, ...], layers: int, groups: int) -> mx.array:
    """`AutoencoderKL.decode(...).sample`. `z` is the unscaled latent, NCHW."""
    if "post_quant_conv.weight" in params:
        z = _conv2d(z, params["post_quant_conv.weight"], params["post_quant_conv.bias"])
    return _decoder(z, params, channels, layers, groups)


def scale_latents(z: mx.array, scaling_factor: float, shift_factor: float) -> mx.array:
    """The pipeline's encode-side scaling: `(z - shift_factor) * scaling_factor`."""
    return (z - shift_factor) * scaling_factor


def unscale_latents(z: mx.array, scaling_factor: float, shift_factor: float) -> mx.array:
    """The pipeline's decode-side scaling: `z / scaling_factor + shift_factor`."""
    return z / scaling_factor + shift_factor
