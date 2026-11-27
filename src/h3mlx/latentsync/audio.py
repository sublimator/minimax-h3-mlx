"""Whisper-tiny's audio encoder, and the windows LatentSync cuts out of it.

The encoder is `AudioEncoder` in the vendored Whisper (`whisper/model.py`): two convs, the sinusoid
positions, residual attention blocks, a final layer norm. The windows are `Audio2Feature`:
`get_sliced_feature`, `feature2chunks`, and `crop_overlap_audio_window`. Those three are indexing.
No decoder and no tokenizer.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# The Whisper tiny checkpoint LatentSync ships (`ByteDance/LatentSync-1.6` `whisper/tiny.pt`).
WHISPER_TINY_REVISION = "c42c7e6c8e9c213626389fa7d9a3c444b8536353"


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None) -> mx.array:
    """`nn.Linear`: weight is (out, in)."""
    y = x @ mx.transpose(weight)
    return y if bias is None else y + bias


def _conv1d(x: mx.array, weight: mx.array, bias: mx.array | None, stride: int, padding: int) -> mx.array:
    """NCL conv. `weight` is MLX (out, kernel, in)."""
    y = mx.conv1d(mx.transpose(x, (0, 2, 1)), weight, stride=stride, padding=padding)
    if bias is not None:
        y = y + bias
    return mx.transpose(y, (0, 2, 1))


def _layer_norm(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Whisper's LayerNorm: the reduction is float32, then cast back."""
    y = mx.fast.layer_norm(x.astype(mx.float32), weight.astype(mx.float32), bias.astype(mx.float32), 1e-5)
    return y.astype(x.dtype)


def _attention(x: mx.array, params: dict, prefix: str, n_head: int) -> mx.array:
    """Self-attention. The scale is `head_dim ** -0.25` on q and on k, and the softmax is float32."""
    q = _linear(x, params[prefix + ".query.weight"], params[prefix + ".query.bias"])
    k = _linear(x, params[prefix + ".key.weight"], None)
    v = _linear(x, params[prefix + ".value.weight"], params[prefix + ".value.bias"])
    n_batch, n_ctx, n_state = q.shape
    head = n_state // n_head
    scale = head ** -0.25
    q = mx.transpose(q.reshape(n_batch, n_ctx, n_head, head), (0, 2, 1, 3)) * scale
    k = mx.transpose(k.reshape(n_batch, n_ctx, n_head, head), (0, 2, 3, 1)) * scale
    v = mx.transpose(v.reshape(n_batch, n_ctx, n_head, head), (0, 2, 1, 3))
    weights = mx.softmax((q @ k).astype(mx.float32), axis=-1).astype(q.dtype)
    return _linear(
        mx.transpose(weights @ v, (0, 2, 1, 3)).reshape(n_batch, n_ctx, n_state),
        params[prefix + ".out.weight"],
        params[prefix + ".out.bias"],
    )


def _block(x: mx.array, params: dict, prefix: str, n_head: int) -> mx.array:
    x = x + _attention(_layer_norm(x, params[prefix + ".attn_ln.weight"], params[prefix + ".attn_ln.bias"]),
                       params, prefix + ".attn", n_head)
    h = _layer_norm(x, params[prefix + ".mlp_ln.weight"], params[prefix + ".mlp_ln.bias"])
    h = nn.gelu(_linear(h, params[prefix + ".mlp.0.weight"], params[prefix + ".mlp.0.bias"]))
    h = _linear(h, params[prefix + ".mlp.2.weight"], params[prefix + ".mlp.2.bias"])
    return x + h


def _encode(mel: mx.array, params: dict, n_head: int, n_layer: int, include_embeddings: bool):
    """`AudioEncoder.forward`. `mel` is (batch, n_mels, time), the length the two convs turn into `n_ctx`."""
    x = nn.gelu(_conv1d(mel, params["conv1.weight"], params["conv1.bias"], stride=1, padding=1))
    x = nn.gelu(_conv1d(x, params["conv2.weight"], params["conv2.bias"], stride=2, padding=1))
    x = mx.transpose(x, (0, 2, 1))
    x = x + params["positional_embedding"]
    layers = [np.array(x)] if include_embeddings else None
    for i in range(n_layer):
        x = _block(x, params, f"blocks.{i}", n_head)
        if layers is not None:
            layers.append(np.array(x))
    x = _layer_norm(x, params["ln_post.weight"], params["ln_post.bias"])
    if layers is None:
        return x
    return x, np.stack(layers, axis=1)


def whisper_encoder(mel: mx.array, params: dict, n_head: int, n_layer: int) -> mx.array:
    """The final encoder state, after the post layer-norm."""
    return _encode(mel, params, n_head, n_layer, include_embeddings=False)


def encoder_embeddings(mel: mx.array, params: dict, n_head: int, n_layer: int) -> np.ndarray:
    """The residual stream `include_embeddings=True` returns: conv output, then each block, stacked on axis 1.

    The post layer-norm is not in the stack. Shape (batch, n_layer + 1, time, width).
    """
    _, stacked = _encode(mel, params, n_head, n_layer, include_embeddings=True)
    return stacked


# Mel frames per encoder window, and the hop that makes 3000 mel frames into 1500 encoder steps.
MEL_WINDOW = 3000


def features_from_segments(segments: list[tuple[int, int, np.ndarray]]) -> np.ndarray:
    """`Audio2Feature._audio2feat` after the encoder: transpose, drop the batch, keep `(end - start) / 2` steps.

    Each embedding is (1, layers, time, width) or (layers, time, width). The result is (steps, layers, width).
    """
    pieces = []
    for start, end, embedding in segments:
        emb = np.asarray(embedding)
        if emb.ndim == 4:
            emb = np.transpose(emb, (0, 2, 1, 3))[0]
        else:
            emb = np.transpose(emb, (1, 0, 2))
        pieces.append(emb[: int((end - start) / 2)])
    return np.concatenate(pieces, axis=0)


def iter_mel_windows(mel: np.ndarray, window: int = MEL_WINDOW) -> list[tuple[int, int, np.ndarray]]:
    """Pad each slice of `window` mel frames to `window`, as `transcribe` does with `sample_skip`."""
    frames = mel.shape[-1]
    out = []
    seek = 0
    while seek < frames:
        end = min(seek + window, frames)
        piece = np.asarray(mel[:, seek:seek + window])
        if piece.shape[-1] < window:
            piece = np.pad(piece, ((0, 0), (0, window - piece.shape[-1])))
        out.append((seek, end, piece))
        seek += window
    return out


def _window(feature: np.ndarray, vid_idx: int, fps: float, feat_length: tuple[int, int], dim: int):
    """`Audio2Feature.get_sliced_feature` on a (length, dim) or (length, 1, dim) array."""
    length = len(feature)
    center = int(vid_idx * 50 / fps)
    left = center - feat_length[0] * 2
    right = center + (feat_length[1] + 1) * 2
    picked = []
    indices = []
    for idx in range(left, right):
        idx = min(length - 1, max(0, idx))
        picked.append(np.asarray(feature[idx]))
        indices.append(idx)
    out = np.concatenate(picked, axis=0).reshape(-1, dim)
    return out, indices


def window_count(feature_steps: int, fps: float) -> int:
    """Include the first window whose floored center lies beyond the feature."""
    if feature_steps < 1 or fps <= 0:
        raise ValueError("need nonempty audio features and a positive frame rate")
    return math.ceil((feature_steps + 1) * fps / 50) + 1


def feature_chunks(feature: np.ndarray, fps: float, feat_length=(2, 2), dim=None) -> list[np.ndarray]:
    dim = feature.shape[-1] if dim is None else dim
    return [_window(feature, i, fps, feat_length, dim)[0] for i in range(window_count(len(feature), fps))]


def audio_windows(feature: np.ndarray, fps: float, num_frames: int, feat_length: tuple[int, int] = (2, 2),
                  dim: int | None = None) -> dict:
    """The three window functions, on one feature array.

    `chunks` is `feature2chunks`. `overlap` is `crop_overlap_audio_window` from frame 0. `one` is the
    slice at frame 0, with the indices it read.
    """
    feature = np.asarray(feature)
    dim = feature.shape[-1] if dim is None else dim
    chunks = feature_chunks(feature, fps, feat_length, dim)
    overlap = np.stack([_window(feature, i, 25.0, feat_length, dim)[0] for i in range(num_frames)])
    one, indices = _window(feature, 0, fps, feat_length, dim)
    return {"chunks": chunks, "overlap": overlap, "one": one, "indices": indices}


def sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> np.ndarray:
    """Whisper's positional sinusoid. `channels` is even."""
    log_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv = np.exp(-log_increment * np.arange(channels // 2))
    scaled = np.arange(length)[:, None] * inv[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)
