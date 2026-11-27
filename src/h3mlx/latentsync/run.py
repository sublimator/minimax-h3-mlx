"""Load the weights and write the lip-synced video.

The UNet comes from `load_converted`. The VAE is `stabilityai/sd-vae-ft-mse` at the pinned revision, copied
into the port's encoder. Whisper-tiny supplies the residual stream. Faces come from InsightFace.
"""

from __future__ import annotations

import gc
import os
import resource
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from .audio import MEL_WINDOW, feature_chunks, encoder_embeddings, features_from_segments, iter_mel_windows
from .faces import FaceDetector, three_points, warp_face
from .io import read_audio, read_video, write_video
from .pipeline import RESOLUTION, loop_to_audio, render_aligned
from .unet import unet_forward
from .vae import SD_VAE_FT_MSE_REVISION, decode as vae_decode, encode as vae_encode, posterior_sample, scale_latents, unscale_latents
from .weights import load_converted


def _dtype(name: str):
    return {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[name]


def _mel(samples: np.ndarray) -> np.ndarray:
    """Whisper's log-mel, 80 bands, the same clamps."""
    audio = torch.from_numpy(np.asarray(samples, dtype=np.float32))
    window = torch.hann_window(400)
    stft = torch.stft(audio, 400, 160, window=window, return_complex=True)
    # Drop the last frame, not the last frequency bin. Whisper does `stft[:, :-1]`.
    magnitudes = stft[:, :-1].abs() ** 2
    filters = _mel_filters()
    mel = filters @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).numpy()


def _mel_filters() -> torch.Tensor:
    """The 80 filters Whisper saved from librosa, so this run does not import librosa."""
    path = Path(__file__).with_name("mel_filters.npz")
    with np.load(path) as bank:
        return torch.from_numpy(bank["mel_80"])


def whisper_features(samples: np.ndarray, params: dict, n_head: int, n_layer: int, log=None) -> np.ndarray:
    """The concatenated residual stream `Audio2Feature._audio2feat` builds from encoder embeddings."""
    if log is not None:
        log(f"start mel samples={tuple(np.shape(samples))}")
    mel = _mel(samples)
    if log is not None:
        log(f"end mel shape={mel.shape}")
    segments = []
    for start, end, piece in iter_mel_windows(mel, MEL_WINDOW):
        # The encoder context is 1500 steps, which is 3000 mel frames. A tiny test uses a shorter mel.
        if log is not None:
            log(f"start whisper window {start}:{end} mel={piece.shape}")
        embedding = encoder_embeddings(mx.array(piece[None]), params, n_head, n_layer)
        segments.append((start, end, embedding))
        if log is not None:
            log(f"end whisper window {start}:{end} embedding={np.asarray(embedding).shape}")
    features = features_from_segments(segments)
    if log is not None:
        log(f"whisper features shape={features.shape}")
    return features


def stage_line(message: str) -> None:
    """One flushed line: the stage, the process RSS, and the MLX active and peak memory."""
    rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).split()[0])
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin's ru_maxrss is bytes. Linux reports kilobytes.
    maxrss_kb = maxrss // 1024 if sys.platform == "darwin" else maxrss
    print(
        f"{message} rss_kb={rss_kb} maxrss_kb={maxrss_kb} "
        f"mlx_active={mx.get_active_memory()} mlx_peak={mx.get_peak_memory()}",
        flush=True,
    )


def _load_whisper(path: str) -> tuple[dict, int, int]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("expected a Whisper checkpoint mapping")
    state, dims = checkpoint.get("model_state_dict"), checkpoint.get("dims")
    if not isinstance(dims, dict) or any(type(dims.get(k)) is not int or dims[k] <= 0
                                         for k in ("n_audio_head", "n_audio_layer")):
        raise ValueError("expected positive Whisper encoder dimensions")
    if not isinstance(state, dict) or not state or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("expected Whisper tensor weights")
    params = {}
    for name, tensor in state.items():
        if not name.startswith("encoder.") or name.startswith("encoder.decoder"):
            continue
        key = name.removeprefix("encoder.")
        value = mx.array(tensor.float().numpy())
        if key.startswith("conv") and tensor.ndim == 3:
            value = mx.transpose(value, (0, 2, 1))
        params[key] = value
    if "conv1.weight" not in params:
        raise ValueError("missing Whisper encoder convolution")
    return params, int(dims["n_audio_head"]), int(dims["n_audio_layer"])


def _load_vae(dtype, log=None):
    from diffusers import AutoencoderKL

    if log is not None:
        log("start vae from_pretrained")
    model = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", revision=SD_VAE_FT_MSE_REVISION).eval()
    if log is not None:
        log("end vae from_pretrained")
        log("start vae copy")
    params = {}
    for name, tensor in model.state_dict().items():
        value = mx.array(tensor.float().numpy())
        if tensor.ndim == 4:
            value = mx.transpose(value, (0, 2, 3, 1))
        params[name] = value.astype(dtype)
    channels = tuple(int(c) for c in model.config.block_out_channels)
    layers = int(model.config.layers_per_block)
    groups = int(model.config.norm_num_groups)
    del model
    gc.collect()
    if log is not None:
        log(f"end vae copy tensors={len(params)} channels={channels}")
    return params, channels, layers, groups


def align_for_windows(frames, count, resolution, log):
    """Detect each necessary source face once, then apply the audio-length ping-pong order to all geometry."""
    frames = frames[:count]
    log("start detector")
    detector = FaceDetector()
    log("end detector")
    faces, matrices = [], []
    bias = None
    for index, frame in enumerate(frames):
        log(f"start detect frame {index} frame={frame.shape}")
        _box, landmarks = detector(frame)
        if landmarks is None:
            raise SystemExit("no face in a frame; the original pipeline stops there too")
        face, matrix, bias = warp_face(frame, three_points(landmarks), resolution, bias)
        faces.append(face)
        matrices.append(matrix)
        log(f"end detect frame {index} face={face.shape} landmarks={np.shape(landmarks)}")
    if len(frames) == count:
        return frames, faces, matrices
    order = loop_to_audio(np.arange(len(frames)), count)
    return [frames[i] for i in order], [faces[i] for i in order], [matrices[i] for i in order]


def write_clip(*, video: str, audio: str, out: str, weights: str, steps: int, guidance: float, seed: int,
               dtype: str, whisper: str, resolution: int = RESOLUTION, log=stage_line) -> None:
    """Detect, align, denoise and write `out`. Raises if the whisper file or a face is missing.

    `log` prints one flushed line per stage. The default reports process RSS and MLX memory.
    """
    if not Path(whisper).is_file():
        raise SystemExit(f"whisper tiny weights not found at {whisper}")
    mx.reset_peak_memory()
    dtype_mx = _dtype(dtype)
    log(f"start read video path={video}")
    frames = read_video(video)
    log(f"end read video frames={frames.shape}")
    log(f"start read audio path={audio}")
    samples = read_audio(audio)
    log(f"end read audio samples={samples.shape}")
    log(f"start whisper load path={whisper}")
    whisper_params, n_head, n_layer = _load_whisper(whisper)
    log(f"end whisper load n_head={n_head} n_layer={n_layer} tensors={len(whisper_params)}")
    log("start whisper features")
    features = whisper_features(samples, whisper_params, n_head, n_layer, log)
    log(f"end whisper features features={features.shape}")
    windows = feature_chunks(features, fps=25)
    frames, faces, matrices = align_for_windows(frames, len(windows), resolution, log)
    log(f"audio windows count={len(windows)} window={np.shape(windows[0]) if windows else None}")
    log(f"start unet load path={weights}")
    unet_params, config = load_converted(weights)
    unet_params = {key: value.astype(dtype_mx) for key, value in unet_params.items()}
    log(f"end unet load tensors={len(unet_params)}")
    vae_params, channels, layers, groups = _load_vae(dtype_mx, log)

    def encode(pixels: np.ndarray, noise: torch.Tensor):
        mean, logvar = vae_encode(mx.array(pixels, dtype=dtype_mx), vae_params, channels, layers, groups)
        sample = posterior_sample(mean, logvar, noise=mx.array(noise.float().numpy(), dtype=dtype_mx))
        latent = scale_latents(sample, 0.18215, 0.0)
        return latent.transpose(1, 0, 2, 3)[None]

    def decode(latent: mx.array):
        flat = unscale_latents(latent[0], 0.18215, 0.0).transpose(1, 0, 2, 3)
        return np.array(vae_decode(flat, vae_params, channels, layers, groups).astype(mx.float32))

    def unet(sample, timestep, audio_batch):
        return unet_forward(unet_params, config, sample.astype(dtype_mx), timestep, audio_batch.astype(dtype_mx))

    generator = torch.Generator(device="cpu").manual_seed(seed)
    log(f"start render frames={len(windows)} steps={steps} guidance={guidance}")
    rendered = render_aligned(
        frames, faces, windows, matrices,
        unet, encode, decode, steps=steps, guidance=guidance, generator=generator,
        dtype=dtype_mx, resolution=resolution, log=log,
    )
    log(f"end render frames={rendered.shape}")
    log(f"start write path={out} frames={rendered.shape}")
    write_video(out, rendered, audio)
    log(f"end write path={out}")
