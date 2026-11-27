"""--plan-only prints the clip and does not load a model."""

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from test_latentsync_unet import tiny_config, upstream_unet


def test_plan_only_prints_the_clip_without_a_weights_file():
    with tempfile.TemporaryDirectory() as directory:
        video = str(Path(directory) / "in.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=16x16:r=25:d=0.2",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2", "-shortest", video],
            check=True,
        )
        result = subprocess.run(
            [sys.executable, "scripts/run_latentsync.py", "--video", video, "--audio", video,
             "--out", str(Path(directory) / "out.mp4"), "--weights-dir", str(Path(directory) / "missing"),
             "--plan-only", "--seed", "7"],
            check=True, capture_output=True, text=True,
        )
    assert "deepcache: off" in result.stdout
    assert "seed 7" in result.stdout
    assert "missing" in result.stdout
    assert "loaded" not in result.stdout


def test_whisper_loader_restricts_checkpoint_and_checks_dimensions(tmp_path, monkeypatch):
    import torch
    from unittest.mock import Mock
    from h3mlx.latentsync.run import _load_whisper

    file = tmp_path / "tiny.pt"
    ckpt = {"dims": {"n_audio_head": 2, "n_audio_layer": 1},
            "model_state_dict": {"encoder.conv1.weight": torch.ones(4, 8, 3)}}
    torch.save(ckpt, file)
    spy = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", spy)
    params, heads, layers = _load_whisper(str(file))
    assert spy.call_args.kwargs["weights_only"] is True
    assert params["conv1.weight"].shape == (4, 3, 8) and (heads, layers) == (2, 1)
    ckpt["dims"]["n_audio_layer"] = 0
    torch.save(ckpt, file)
    with pytest.raises(ValueError, match="dimensions"):
        _load_whisper(str(file))


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("source_count,feature_steps", [(3, 30), (8, 2)])
def test_render_matches_seeded_conditioning_and_source_order(tmp_path, monkeypatch, dtype, source_count, feature_steps):
    import mlx.core as mx
    import numpy as np
    import torch
    from h3mlx.latentsync import run
    from h3mlx.latentsync import faces

    count = feature_steps // 2 + 2
    shape = (4, 2, 2)
    torch_dtype, mlx_dtype = getattr(torch, dtype), getattr(mx, dtype)
    gen = torch.Generator().manual_seed(1247)
    base = torch.randn((1, 4, 1, 2, 2), generator=gen, dtype=torch_dtype)
    expected_chunks = []
    for start in range(0, count, 16):
        length = min(count - start, 16)
        batch_shape = (length, *shape)
        masked = torch.randn(batch_shape, generator=gen, dtype=torch_dtype) * 0.18215
        reference = torch.randn(batch_shape, generator=gen, dtype=torch_dtype) * 0.18215
        expected_chunks.append((base.expand(-1, -1, length, -1, -1),
                                masked.transpose(0, 1), reference.transpose(0, 1)))
    frames = np.broadcast_to(np.arange(source_count, dtype=np.uint8)[:, None, None, None],
                             (source_count, 16, 16, 3)).copy()
    monkeypatch.setattr(run, "read_video", lambda _: frames)
    monkeypatch.setattr(run, "read_audio", lambda _: np.zeros(1000))
    monkeypatch.setattr(run, "_load_whisper", lambda _: ({}, 1, 1))
    monkeypatch.setattr(run, "whisper_features", lambda *args: np.ones((feature_steps, 5, 4), np.float32))
    detections = []
    def detect(frame):
        detections.append(int(frame[0, 0, 0]))
        return (0, 0, 16, 16), np.ones((106, 2))
    monkeypatch.setattr(run, "FaceDetector", lambda: detect)
    def warp(frame, points, resolution, bias):
        matrix = np.eye(2, 3, dtype=np.float32)
        matrix[0, 2] = frame[0, 0, 0]
        return frame, matrix, None
    monkeypatch.setattr(run, "warp_face", warp)
    restored = []
    def restore(frame, face, matrix, resolution):
        assert face.dtype == np.float32
        assert matrix[0, 2] == frame[0, 0, 0]
        restored.append(int(frame[0, 0, 0]))
        return frame
    monkeypatch.setattr(faces, "restore_face", restore)
    monkeypatch.setattr(run, "load_converted", lambda _: ({"w": mx.ones((1,), dtype=mx.float32)}, {}))
    monkeypatch.setattr(run, "_load_vae", lambda *args: ({}, (), 0, 0))
    def encode(pixels, *args):
        assert pixels.shape == (1, 3, 16, 16) and pixels.dtype == mlx_dtype
        return mx.zeros((1, *shape), mlx_dtype), mx.zeros((1, *shape), mlx_dtype)
    monkeypatch.setattr(run, "vae_encode", encode)
    def decode(latent, *args):
        assert latent.shape == (1, *shape) and latent.dtype == mlx_dtype
        return mx.zeros((1, 3, 16, 16), mlx_dtype)
    monkeypatch.setattr(run, "vae_decode", decode)
    def unet(weights, config, sample, timestep, audio):
        assert weights["w"].dtype == sample.dtype == audio.dtype == mlx_dtype
        noisy, masked, reference = expected_chunks.pop(0)
        actual = np.array(sample.astype(mx.float32))
        for half in actual:
            np.testing.assert_array_equal(half[:4], noisy[0].float().numpy())
            np.testing.assert_allclose(half[5:9], masked.float().numpy(), rtol=.009)
            np.testing.assert_allclose(half[9:13], reference.float().numpy(), rtol=.009)
        return mx.zeros_like(sample[:, :4])
    monkeypatch.setattr(run, "unet_forward", unet)
    monkeypatch.setattr(run, "write_video", lambda out, frames, audio: None)
    file = tmp_path / "tiny.pt"
    file.touch()
    run.write_clip(video="in", audio="sound", out="out", weights="weights", whisper=str(file),
                   steps=1, guidance=1.5, seed=1247, dtype=dtype, resolution=16, log=lambda _: None)
    indices = list(range(source_count))
    assert restored == ((indices + indices[::-1]) * count)[:count]
    assert detections == indices[:count]
    assert not expected_chunks


def test_plan_counts_audio_windows_past_source_end(tmp_path):
    from h3mlx.latentsync.pipeline import plan

    video, audio = tmp_path / "short.mp4", tmp_path / "long.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=16x16:d=0.12:r=25", str(video)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1:sample_rate=16000",
                    str(audio)], check=True)
    result = plan(str(video), str(audio), "weights")
    assert result["frames_at_25fps"] == 27
    assert result["chunks"] == [(0, 16), (16, 27)]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_tiny_vae_and_unet_render_in_requested_dtype(dtype, tmp_path, monkeypatch, upstream_unet):
    import mlx.core as mx
    import numpy as np
    from diffusers import AutoencoderKL
    from h3mlx.latentsync import run
    from h3mlx.latentsync.weights import convert_state

    config = tiny_config()
    model = upstream_unet(**config).eval()
    state = model.state_dict()
    params = convert_state(state, {name: value.shape for name, value in state.items()})
    monkeypatch.setattr(run, "load_converted", lambda _: (params, config))
    vae = AutoencoderKL(block_out_channels=(4, 4, 4, 4), layers_per_block=1, latent_channels=4,
                        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                        norm_num_groups=2)
    monkeypatch.setattr(AutoencoderKL, "from_pretrained", lambda *args, **kwargs: vae)
    size = 32
    y, x = np.indices((size, size))
    frames = np.stack([x*5, y*7, x+y], axis=-1).astype(np.uint8)[None]
    monkeypatch.setattr(run, "read_video", lambda _: frames)
    monkeypatch.setattr(run, "read_audio", lambda _: np.zeros(640, np.float32))
    monkeypatch.setattr(run, "_load_whisper", lambda _: ({}, 1, 1))
    monkeypatch.setattr(run, "whisper_features", lambda *args: np.ones((2, 5, 8), np.float32))
    lmk = np.zeros((106, 2), np.float32)
    lmk[[43, 48, 49, 51, 50]] = (9, 9)
    lmk[101:106] = (23, 9)
    lmk[[74, 77, 83, 86]] = (16, 18)
    monkeypatch.setattr(run, "FaceDetector", lambda: lambda frame: ((0, 0, size, size), lmk))
    real_decode = run.vae_decode
    def decode_checked(*args):
        decoded = real_decode(*args)
        assert decoded.dtype == getattr(mx, dtype)
        assert mx.all(mx.isfinite(decoded)).item()
        return decoded
    monkeypatch.setattr(run, "vae_decode", decode_checked)
    written = []
    monkeypatch.setattr(run, "write_video", lambda path, rgb, audio: written.append(rgb))
    whisper = tmp_path / "whisper.pt"
    whisper.touch()
    run.write_clip(video="video", audio="audio", out="out", weights="tiny", steps=1, guidance=1.5, seed=7,
                   dtype=dtype, whisper=str(whisper), resolution=size, log=lambda _: None)
    assert written[0].shape == (3, size, size, 3) and written[0].dtype == np.uint8
