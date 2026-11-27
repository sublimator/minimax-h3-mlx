"""The 16-frame lip-sync loop. DeepCache is off.

One chunk is: masked and reference latents from the aligned face, a Whisper window per frame, DDIM with
classifier-free guidance, decode, then the mouth pasted back. This module accepts a UNet and uses the released DDIM schedule.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .audio import window_count
from .io import AUDIO_RATE, FPS, probe, read_audio
from .sampler import DDIM, classifier_free_guidance, initial_latents

CHUNK = 16
RESOLUTION = 512
LATENT_CHANNELS = 4
VAE_SCALE = 8


def chunk_spans(n_frames: int, chunk: int = CHUNK) -> list[tuple[int, int]]:
    """Half-open frame ranges. The last one may be shorter than `chunk`."""
    if n_frames < 1:
        raise ValueError("a clip needs at least one frame")
    return [(start, min(start + chunk, n_frames)) for start in range(0, n_frames, chunk)]


def loop_to_audio(frames: np.ndarray, n_audio_frames: int) -> np.ndarray:
    """Ping-pong the video until it covers the audio, as `LipsyncPipeline.loop_video` does."""
    if n_audio_frames <= len(frames):
        return frames[:n_audio_frames]
    parts = []
    flips = math.ceil(n_audio_frames / len(frames))
    for i in range(flips):
        parts.append(frames if i % 2 == 0 else frames[::-1])
    return np.concatenate(parts, axis=0)[:n_audio_frames]


def paste_mouth(decoded: np.ndarray, pixels: np.ndarray, mouth: np.ndarray) -> np.ndarray:
    """Put the decoded mouth back. `mouth` is 1 on the mouth, matching `1 - mask` in the original call.

    The original passes `1 - masks` into `paste_surrounding_pixels_back`, which computes
    `decoded * argument + pixels * (1 - argument)`.
    """
    return decoded * mouth + pixels * (1.0 - mouth)


def normalize_face(face_uint8: np.ndarray) -> np.ndarray:
    """RGB uint8 HWC to the VAE range [-1, 1], NCHW."""
    chw = np.transpose(face_uint8.astype(np.float32) / 255.0, (2, 0, 1))
    return chw * 2.0 - 1.0


def denoise_chunk(latents: mx.array, unet, timestep_audio: mx.array | None, context: mx.array,
                  steps: int, guidance: float, log=None) -> mx.array:
    """DDIM over one chunk. `context` is (1, Cmask+Cmasked+Cref, F, H, W), already doubled when guidance is on.

    `unet(sample, timestep, audio)` returns noise of shape (B, 4, F, H, W). Audio is None or (B, F, tokens, dim).
    Every step is evaluated before the next one is built. The log fires on steps 0, 5, 10, ... before the
    UNet call and again after the step is evaluated.
    """
    sampler = DDIM(steps)
    guided = guidance > 1.0
    for index, timestep in enumerate(sampler.timesteps):
        model_in = mx.concatenate([latents, latents], axis=0) if guided else latents
        sample = mx.concatenate([model_in, context], axis=1)
        audio_shape = None if timestep_audio is None else tuple(timestep_audio.shape)
        if log is not None and index % 5 == 0:
            log(
                f"start ddim step {index} t={timestep} latent={tuple(latents.shape)} "
                f"sample={tuple(sample.shape)} audio={audio_shape}"
            )
        prediction = unet(sample, timestep, timestep_audio)
        if guided:
            prediction = classifier_free_guidance(prediction, guidance)
        latents = sampler.step(prediction, timestep, latents)
        mx.eval(latents)
        if log is not None and index % 5 == 0:
            log(f"end ddim step {index} latent={tuple(latents.shape)}")
    return latents


def plan(video: str, audio: str, weights: str, *, steps: int = 20, guidance: float = 1.5,
         seed: int = 1247, dtype: str = "float32", resolution: int = RESOLUTION) -> dict:
    """What a run would read. No model is loaded."""
    probe(video)
    frames = window_count(len(read_audio(audio)) // 320, FPS)
    return {
        "video": str(video),
        "audio": str(audio),
        "weights": str(weights),
        "fps": FPS,
        "audio_rate": AUDIO_RATE,
        "resolution": resolution,
        "frames_at_25fps": frames,
        "chunks": chunk_spans(frames),
        "steps": steps,
        "guidance": guidance,
        "seed": seed,
        "dtype": dtype,
        "deepcache": False,
        "vae": "stabilityai/sd-vae-ft-mse",
        "whisper": "whisper/tiny.pt",
        "detector": "buffalo_l",
        "files": [str(video), str(audio), str(weights)],
    }


def format_plan(info: dict) -> str:
    lines = [
        f"video: {info['video']}",
        f"audio: {info['audio']}",
        f"weights: {info['weights']}",
        f"frames: {info['frames_at_25fps']} at {info['fps']} fps, {info['resolution']}px",
        f"chunks: {len(info['chunks'])} of up to {CHUNK}",
        f"ddim: {info['steps']} steps, guidance {info['guidance']}, seed {info['seed']}, {info['dtype']}",
        "deepcache: off",
        "would read:",
        *(f"  {path}" for path in info["files"]),
        f"  vae {info['vae']}",
        f"  {info['whisper']}",
        f"  detector {info['detector']} in the insightface cache",
    ]
    return "\n".join(lines)


def sync_chunk_latents(noisy: mx.array, unet, audio: mx.array, mask: mx.array, masked: mx.array,
                       reference: mx.array, steps: int, guidance: float, log=None) -> mx.array:
    """One chunk from already-encoded latents. Arrays are (1, C, F, H, W) except audio (F, tokens, dim)."""
    guided = guidance > 1.0
    context = mx.concatenate([mask, masked, reference], axis=1)
    if guided:
        context = mx.concatenate([context, context], axis=0)
        null = mx.zeros_like(audio)
        audio_batch = mx.stack([null, audio])
    else:
        audio_batch = audio[None]
    return denoise_chunk(noisy, unet, audio_batch, context, steps, guidance, log)


def render_aligned(frames: list[np.ndarray] | np.ndarray, faces: list[np.ndarray], windows: list[np.ndarray], matrices: list[np.ndarray],
                   unet, encode, decode, *, steps: int, guidance: float, generator, dtype, resolution: int,
                   log=None) -> np.ndarray:
    """Denoise aligned faces and restore them onto `frames`.

    `encode(nchw, posterior_noise)` takes one frame, (1, 3, H, W) in [-1, 1], and returns (1, 4, 1, h, w).
    `decode(latent)` takes (1, 4, 1, h, w) and returns (1, 3, H, W) in [-1, 1]. `unet` matches `unet_forward`.
    Encode and decode run one frame at a time so a killed process lands on that frame's line.
    """
    import torch
    from .faces import mouth_mask, restore_face

    mask_image = mouth_mask(resolution)[:1]

    torch_dtype = {mx.float32: torch.float32, mx.float16: torch.float16, mx.bfloat16: torch.bfloat16}[dtype]
    base = draw_chunk_noise(1, resolution, resolution, generator, dtype)
    out = []
    for start, end in chunk_spans(len(faces)):
        chunk_faces = faces[start:end]
        count = len(chunk_faces)
        pixels = np.stack([normalize_face(face) for face in chunk_faces])
        if log is not None:
            log(f"start chunk {start}:{end} count={count} pixels={pixels.shape}")
        noise = mx.repeat(base, count, axis=2)
        shape = (count, LATENT_CHANNELS, *base.shape[-2:])
        # The reference samples the two complete distributions in this order even when VAE evaluation is sliced.
        masked_noise = torch.randn(shape, generator=generator, device="cpu", dtype=torch_dtype)
        reference_noise = torch.randn(shape, generator=generator, device="cpu", dtype=torch_dtype)
        reference_frames, masked_frames = [], []
        for index in range(count):
            frame_index = start + index
            one = pixels[index:index + 1]
            if log is not None:
                log(f"start vae encode frame {frame_index} reference pixels={one.shape}")
            reference_frames.append(encode(one, reference_noise[index:index + 1]))
            mx.eval(reference_frames[-1])
            if log is not None:
                log(f"end vae encode frame {frame_index} reference latent={tuple(reference_frames[-1].shape)}")
                log(f"start vae encode frame {frame_index} masked pixels={one.shape}")
            masked_frames.append(encode(one * mask_image, masked_noise[index:index + 1]))
            mx.eval(masked_frames[-1])
            if log is not None:
                log(f"end vae encode frame {frame_index} masked latent={tuple(masked_frames[-1].shape)}")
        reference = mx.concatenate(reference_frames, axis=2)
        masked = mx.concatenate(masked_frames, axis=2)
        latent_h, latent_w = int(reference.shape[-2]), int(reference.shape[-1])
        small = _resize_mask(mask_image[0], latent_h, latent_w)
        spatial = mx.repeat(mx.array(small, dtype=dtype)[None, None, None], count, axis=2)
        audio = mx.stack([mx.array(window, dtype=dtype) for window in windows[start:end]])
        if log is not None:
            log(f"start ddim chunk {start}:{end} noise={tuple(noise.shape)} audio={tuple(audio.shape)}")
        denoised = sync_chunk_latents(noise, unet, audio, spatial, masked, reference, steps, guidance, log)
        mx.eval(denoised)
        if log is not None:
            log(f"end ddim chunk {start}:{end} latent={tuple(denoised.shape)}")
        decoded_frames = []
        for index in range(count):
            frame_index = start + index
            latent = denoised[:, :, index:index + 1]
            if log is not None:
                log(f"start vae decode frame {frame_index} latent={tuple(latent.shape)}")
            one = np.asarray(decode(latent))
            decoded_frames.append(one)
            if log is not None:
                log(f"end vae decode frame {frame_index} decoded={one.shape}")
        decoded = np.concatenate(decoded_frames, axis=0)
        pasted = paste_mouth(decoded, pixels, 1.0 - mask_image)
        for index, face in enumerate(pasted):
            frame_index = start + index
            if log is not None:
                log(f"start restore frame {frame_index} face={face.shape}")
            out.append(restore_face(frames[frame_index], face, matrices[frame_index], resolution))
            if log is not None:
                log(f"end restore frame {frame_index} frame={out[-1].shape}")
        if log is not None:
            log(f"end chunk {start}:{end}")
    return np.stack(out)


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """`F.interpolate` default, which is nearest. Linear would blend the mouth edge."""
    import cv2
    return cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)


def draw_chunk_noise(frames: int, height: int, width: int, generator, dtype) -> mx.array:
    """One noise frame repeated over the chunk, the inference scheme in `initial_latents`."""
    return initial_latents((1, LATENT_CHANNELS, frames, height // VAE_SCALE, width // VAE_SCALE), generator, dtype=dtype)
