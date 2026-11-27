"""Whisper-tiny's encoder, and Audio2Feature's windows, against the vendored torch modules.

The encoder builds its own tiny module, so it needs no fixture. The windows import LatentSync's
`Audio2Feature`, which `scripts/fetch_test_fixtures.py` copies to tests/data/release/latentsync/.
"""

import sys
import types

import mlx.core as mx
import numpy as np
import pytest
import torch
from conftest import FIXTURES, assert_close, to_mx

from h3mlx.latentsync.audio import (
    audio_windows, encoder_embeddings, features_from_segments, iter_mel_windows, sinusoids, whisper_encoder,
)

PIN = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
needs_latentsync = pytest.mark.skipif(
    not (FIXTURES / "latentsync" / "whisper" / "audio2feature.py").exists(),
    reason="run scripts/fetch_test_fixtures.py for the LatentSync audio oracle",
)


def _load_whisper(monkeypatch):
    """Import the vendored package. `audio.py` imports ffmpeg, which the encoder never calls."""
    monkeypatch.setitem(sys.modules, "ffmpeg", types.ModuleType("ffmpeg"))
    root = str(FIXTURES / "latentsync")
    sys.path.insert(0, root)
    try:
        from whisper.whisper.model import AudioEncoder
        from whisper.audio2feature import Audio2Feature
    finally:
        sys.path.pop(0)
    return AudioEncoder, Audio2Feature


def _params(module) -> dict:
    out = {}
    for name, tensor in module.state_dict().items():
        value = to_mx(tensor.float())
        if name.startswith("conv") and tensor.ndim == 3:
            value = mx.transpose(value, (0, 2, 1))  # (out, in, k) -> (out, k, in)
        out[name] = value
    return out


@needs_latentsync
def test_whisper_encoder_matches_a_tiny_random_model(monkeypatch):
    n_mels, n_ctx, n_state, n_head, n_layer = 8, 8, 16, 2, 1
    AudioEncoder, _ = _load_whisper(monkeypatch)
    torch.manual_seed(0)
    model = AudioEncoder(n_mels, n_ctx, n_state, n_head, n_layer).eval()
    # conv stride 2 with padding 1 turns length 2*n_ctx - 1 into n_ctx.
    torch.manual_seed(1)
    mel = torch.randn(1, n_mels, 2 * n_ctx - 1)
    with torch.no_grad():
        want = model(mel)
    got = whisper_encoder(to_mx(mel), _params(model), n_head, n_layer)
    mx.eval(got)
    assert_close(got, want, atol=1e-4, rtol=1e-4, what="whisper encoder")


def test_sinusoids_match_the_formula_on_a_short_length():
    got = sinusoids(4, 8)
    assert got.shape == (4, 8)
    assert got.dtype == np.float32
    assert np.allclose(got[0, :4], 0.0)  # sin(0)
    assert np.allclose(got[0, 4:], 1.0)  # cos(0)


@needs_latentsync
def test_encoder_embeddings_match_include_embeddings(monkeypatch):
    n_mels, n_ctx, n_state, n_head, n_layer = 8, 8, 16, 2, 1
    AudioEncoder, _ = _load_whisper(monkeypatch)
    torch.manual_seed(2)
    model = AudioEncoder(n_mels, n_ctx, n_state, n_head, n_layer).eval()
    mel = torch.randn(1, n_mels, 2 * n_ctx - 1)
    with torch.no_grad():
        _, want = model(mel, include_embeddings=True)
    got = encoder_embeddings(to_mx(mel), _params(model), n_head, n_layer)
    np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4)


@needs_latentsync
def test_log_mel_matches_whisper_on_a_few_seconds(monkeypatch):
    _load_whisper(monkeypatch)
    from whisper.whisper import audio as whisper_audio

    rng = np.random.default_rng(0)
    samples = rng.standard_normal(3 * 16000).astype(np.float32)
    from h3mlx.latentsync.run import _mel
    got = _mel(samples)
    want = whisper_audio.log_mel_spectrogram(samples).numpy()
    np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-5)
    assert got.shape[0] == 80 and got.shape[1] > 200


def test_feature_segments_keep_half_the_mel_span():
    embedding = np.arange(2 * 3 * 4).reshape(1, 2, 3, 4)  # batch, layers, time, width
    got = features_from_segments([(0, 4, embedding), (3000, 3004, embedding)])
    # (end-start)/2 = 2, so two steps from each window, layers moved beside time.
    assert got.shape == (4, 2, 4)
    windows = iter_mel_windows(np.zeros((8, 5)), window=4)
    assert [item[:2] for item in windows] == [(0, 4), (4, 5)]
    assert windows[1][2].shape[-1] == 4


@needs_latentsync
def test_audio_windows_match_audio2feature(monkeypatch):
    _, Audio2Feature = _load_whisper(monkeypatch)
    encoder = Audio2Feature.__new__(Audio2Feature)
    encoder.num_frames = 4
    encoder.embedding_dim = 6
    encoder.audio_feat_length = [2, 2]
    rng = np.random.default_rng(0)
    feature = torch.from_numpy(rng.standard_normal((20, 5, 6)).astype(np.float32))
    want_one, want_idx = encoder.get_sliced_feature(feature, vid_idx=0, fps=25)
    chunks = encoder.feature2chunks(feature, fps=25)
    overlap = encoder.crop_overlap_audio_window(feature, 0)
    got = audio_windows(feature.numpy(), fps=25, num_frames=4, dim=6)
    np.testing.assert_array_equal(got["one"], want_one.numpy())
    np.testing.assert_array_equal(got["indices"], want_idx)
    assert len(got["chunks"]) == len(chunks)
    for a, b in zip(got["chunks"], chunks):
        np.testing.assert_array_equal(a, b.numpy())
    np.testing.assert_array_equal(got["overlap"], overlap.numpy())
    assert (FIXTURES / "latentsync/PIN").read_text().strip() == PIN
