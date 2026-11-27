"""LatentSync's spatial and temporal blocks on (B, F, H, W, C) arrays."""

import mlx.core as mx

from ..ops import attention, linear, silu


def conv(x, params, name, *, stride=1, padding=0):
    """InflatedConv3d applies a 2-D convolution independently to each frame."""
    b, f, h, w, c = x.shape
    weight, bias = params[name + ".weight"], params[name + ".bias"]
    y = mx.conv2d(x.reshape(b * f, h, w, c), weight, stride=stride, padding=padding) + bias
    return y.reshape(b, f, *y.shape[1:])


def group_norm(x, params, name, groups, eps, *, per_frame):
    """GroupNorm uses the population variance; the inflated variant excludes F."""
    b, f, h, w, c = x.shape
    y = x.astype(mx.float32).reshape(b, f, h * w, groups, c // groups)
    axes = (2, 4) if per_frame else (1, 2, 4)
    y = y - y.mean(axis=axes, keepdims=True)
    y = (y * mx.rsqrt(mx.square(y).mean(axis=axes, keepdims=True) + eps)).reshape(x.shape)
    return (y * params[name + ".weight"] + params[name + ".bias"]).astype(x.dtype)


def project(x, params, name):
    return linear(x, params[name + ".weight"], params.get(name + ".bias"))


def layer_norm(x, params, name):
    return mx.fast.layer_norm(x, params[name + ".weight"], params[name + ".bias"], eps=1e-5)


def resnet(x, emb, params, name, groups, eps, *, per_frame, scale_shift=False, scale=1.0):
    """ResnetBlock3D with the scalar/per-batch timestep embedding used at inference."""
    y = group_norm(x, params, name + ".norm1", groups, eps, per_frame=per_frame)
    y = conv(silu(y), params, name + ".conv1", padding=1)
    temb = project(silu(emb), params, name + ".time_emb_proj")[:, None, None, None, :]
    if not scale_shift:
        y = y + temb
    y = group_norm(y, params, name + ".norm2", groups, eps, per_frame=per_frame)
    if scale_shift:
        gain, shift = mx.split(temb, 2, axis=-1)
        y = y * (1 + gain) + shift
    y = conv(silu(y), params, name + ".conv2", padding=1)
    if name + ".conv_shortcut.weight" in params:
        x = conv(x, params, name + ".conv_shortcut")
    return (x + y) / scale


def attend(x, context, params, name, heads):
    """Frame-local spatial attention or location-local temporal attention."""
    q = project(x, params, name + ".to_q")
    k = project(context, params, name + ".to_k")
    v = project(context, params, name + ".to_v")
    b, length, width = q.shape
    head_dim = width // heads
    shape = (b, -1, heads, head_dim)
    y = attention(q.reshape(shape), k.reshape(shape), v.reshape(shape))
    return project(y.reshape(b, length, width), params, name + ".to_out.0")


def feed_forward(x, params, name):
    value, gate = mx.split(project(x, params, name + ".net.0.proj"), 2, axis=-1)
    f = gate.astype(mx.float32)
    gelu = (0.5 * f * (1.0 + mx.erf(f * (2.0 ** -0.5)))).astype(gate.dtype)
    return project(value * gelu, params, name + ".net.2")


def spatial_transformer(x, audio, params, name, heads, groups):
    """Transformer3DModel keeps one sequence of H*W tokens per frame."""
    b, f, h, w, _ = x.shape
    y = group_norm(x, params, name + ".norm", groups, 1e-6, per_frame=True)
    use_linear = params[name + ".proj_in.weight"].ndim == 2
    projection = project if use_linear else conv
    y = projection(y, params, name + ".proj_in").reshape(b * f, h * w, -1)
    block = name + ".transformer_blocks.0"
    q = layer_norm(y, params, block + ".norm1")
    y = y + attend(q, q, params, block + ".attn1", heads)
    if audio is not None and block + ".attn2.to_q.weight" in params:
        q = layer_norm(y, params, block + ".norm2")
        y = y + attend(q, audio, params, block + ".attn2", heads)
    y = y + feed_forward(layer_norm(y, params, block + ".norm3"), params, block + ".ff")
    return x + projection(y.reshape(b, f, h, w, -1), params, name + ".proj_out")


def temporal_transformer(x, params, name, options):
    """VanillaTemporalModule's released Temporal_Self mode, one sequence of F tokens per location."""
    b, f, h, w, _ = x.shape
    heads = options.get("num_attention_heads", 8)
    block_types = options.get("attention_block_types", ("Temporal_Self", "Temporal_Self"))
    if any(block_type != "Temporal_Self" for block_type in block_types):
        raise ValueError("LatentSync 1.6 uses Temporal_Self motion attention")
    y = group_norm(x, params, name + ".norm", 32, 1e-6, per_frame=True)
    y = project(y, params, name + ".proj_in").transpose(0, 2, 3, 1, 4).reshape(b * h * w, f, -1)
    for i in range(options.get("num_transformer_block", 2)):
        block = f"{name}.transformer_blocks.{i}"
        for j in range(len(block_types)):
            layer = f"{block}.attention_blocks.{j}"
            q = layer_norm(y, params, f"{block}.norms.{j}")
            if options.get("temporal_position_encoding", False):
                position = params[layer + ".pos_encoder.pe"]
                if f > position.shape[1]:
                    raise ValueError(f"motion positional encoding supports {position.shape[1]} frames, got {f}")
                q = q + position[:, :f]
            y = y + attend(q, q, params, layer, heads)
        y = y + feed_forward(layer_norm(y, params, block + ".ff_norm"), params, block + ".ff")
    y = project(y, params, name + ".proj_out").reshape(b, h, w, f, -1)
    return x + y.transpose(0, 3, 1, 2, 4)
