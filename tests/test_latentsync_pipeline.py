"""The 16-frame loop: chunking, the mouth paste, and one DDIM chunk with a stand-in UNet."""

import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from h3mlx.latentsync.pipeline import (
    chunk_spans, denoise_chunk, format_plan, loop_to_audio, paste_mouth, plan, sync_chunk_latents,
)
from h3mlx.latentsync.sampler import DDIM


def test_chunks_cover_every_frame_and_the_tail_is_short():
    spans = chunk_spans(20)
    assert spans == [(0, 16), (16, 20)]
    assert loop_to_audio(np.arange(3), 7).tolist() == [0, 1, 2, 2, 1, 0, 0]


def test_paste_keeps_the_decoded_mouth_and_the_original_elsewhere():
    decoded = np.ones((1, 2, 2))
    pixels = np.zeros((1, 2, 2))
    mouth = np.array([[[1.0, 0.0], [0.0, 0.0]]])
    got = paste_mouth(decoded, pixels, mouth)
    assert got[0, 0, 0] == 1.0
    assert got[0, 0, 1] == 0.0


def test_a_chunk_runs_ddim_with_guidance_through_the_stand_in():
    def unet(sample, timestep, audio):
        assert sample.shape[1] == 13
        np.testing.assert_array_equal(np.asarray(audio[:, 0, 0, 0]), [0, 1])
        for role, value in ((slice(4, 5), 2), (slice(5, 9), 3), (slice(9, 13), 4)):
            assert np.all(np.asarray(sample[:, role]) == value)
        np.testing.assert_array_equal(np.array(sample[0, :4]), np.array(sample[1, :4]))
        return mx.broadcast_to(mx.array([2., 4.])[:, None, None, None, None], sample[:, :4].shape)

    from h3mlx.latentsync.pipeline import draw_chunk_noise

    generator = torch.Generator().manual_seed(0)
    noisy = draw_chunk_noise(2, 16, 16, generator, mx.float32)
    audio = mx.ones((2, 3, 4))
    mask = mx.full((1, 1, 2, 2, 2), 2.)
    masked = mx.full((1, 4, 2, 2, 2), 3.)
    reference = mx.full((1, 4, 2, 2, 2), 4.)
    out = sync_chunk_latents(noisy, unet, audio, mask, masked, reference, steps=2, guidance=1.5)
    assert out.shape == noisy.shape
    sampler = DDIM(2)
    expected = noisy
    for timestep in sampler.timesteps:
        expected = sampler.step(mx.full(noisy.shape, 5.), timestep, expected)
    np.testing.assert_array_equal(np.array(out), np.array(expected))
    assert sampler.timesteps == (501, 1)


def test_render_restores_a_frame_and_the_script_can_write_it(tmp_path):
    from h3mlx.latentsync.io import write_video
    from h3mlx.latentsync.pipeline import render_aligned

    def encode(pixels, noise):
        return mx.zeros((1, 4, pixels.shape[0], 2, 2))

    def decode(latent):
        return np.zeros((latent.shape[2], 3, 16, 16), np.float32)

    def unet(sample, _timestep, _audio):
        return mx.zeros((sample.shape[0], 4, sample.shape[2], 2, 2))

    frame = np.full((16, 16, 3), 30, np.uint8)
    face = np.full((16, 16, 3), 200, np.uint8)
    rendered = render_aligned(
        frame[None], [face], [np.zeros((4, 4), np.float32)],
        [np.array([[1, 0, 0], [0, 1, 0]], np.float32)],
        unet, encode, decode, steps=1, guidance=1.0,
        generator=torch.Generator().manual_seed(0), dtype=mx.float32, resolution=16,
    )
    assert rendered.shape == (1, 16, 16, 3)
    out = tmp_path / "port.mp4"
    tone = tmp_path / "tone.wav"
    import subprocess
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.2", str(tone)],
        check=True,
    )
    write_video(str(out), rendered, str(tone))
    assert out.is_file() and out.stat().st_size > 0


def test_render_encodes_one_frame_at_a_time_and_logs_each_stage():
    from h3mlx.latentsync.pipeline import render_aligned

    batches = []

    def encode(pixels, noise):
        batches.append(pixels.shape[0])
        return mx.zeros((1, 4, 1, 2, 2))

    def decode(latent):
        assert latent.shape[2] == 1
        return np.zeros((1, 3, 16, 16), np.float32)

    def unet(sample, _timestep, _audio):
        return mx.zeros((sample.shape[0], 4, sample.shape[2], 2, 2))

    frame = np.full((16, 16, 3), 30, np.uint8)
    face = np.full((16, 16, 3), 200, np.uint8)
    lines = []
    rendered = render_aligned(
        np.stack([frame, frame]), [face, face],
        [np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32)],
        [np.array([[1, 0, 0], [0, 1, 0]], np.float32)] * 2,
        unet, encode, decode, steps=6, guidance=1.0,
        generator=torch.Generator().manual_seed(0), dtype=mx.float32, resolution=16,
        log=lines.append,
    )
    assert rendered.shape == (2, 16, 16, 3)
    assert batches == [1, 1, 1, 1]
    assert "start vae encode frame 0 reference" in lines[1]
    assert any(line.startswith("start ddim step 0 ") for line in lines)
    assert any(line.startswith("start ddim step 5 ") for line in lines)
    assert not any(line.startswith("start ddim step 1 ") for line in lines)
    assert any(line.startswith("end vae decode frame 1 ") for line in lines)
    assert any(line.startswith("end restore frame 1 ") for line in lines)


def test_stage_line_prints_rss_and_mlx_memory(capsys):
    from h3mlx.latentsync.run import stage_line

    stage_line("start read video")
    out = capsys.readouterr().out
    assert out.startswith("start read video ")
    assert "rss_kb=" in out and "maxrss_kb=" in out
    assert "mlx_active=" in out and "mlx_peak=" in out
    assert out.endswith("\n")


def test_the_latent_mask_stays_binary_like_nearest_interpolate():
    from h3mlx.latentsync.pipeline import _resize_mask

    mask = np.zeros((8, 8), np.float32)
    mask[:2, :] = 1
    small = _resize_mask(mask, 2, 2)
    assert set(np.round(small, 5).ravel().tolist()) <= {0.0, 1.0}
    assert small[0, 0] == 1 and small[1, 0] == 0


def test_plan_only_names_the_files_and_does_not_load_a_model():
    import subprocess
    with tempfile.TemporaryDirectory() as directory:
        src = str(Path(directory) / "in.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=16x16:r=25:d=0.4",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", "-shortest", src],
            check=True,
        )
        info = plan(src, src, str(Path(directory) / "weights.safetensors"), steps=20, seed=3)
    assert info["steps"] == 20 and info["deepcache"] is False
    assert info["files"][0] == src
    text = format_plan(info)
    assert "deepcache: off" in text
    assert "guidance 1.5" in text
    assert "weights.safetensors" in text
