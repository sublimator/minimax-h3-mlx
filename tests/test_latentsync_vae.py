"""The LatentSync VAE against a tiny diffusers AutoencoderKL. No released weights."""

import mlx.core as mx
import numpy as np
import pytest
import torch
from conftest import assert_close, to_mx

from h3mlx.latentsync.vae import SD_VAE_FT_MSE_REVISION, decode, encode, scale_latents, unscale_latents

CHANNELS = (4, 8)
LAYERS = 1
GROUPS = 2
SCALE = 0.18215
SHIFT = 0.0


def tiny_vae(attention: bool):
    from diffusers import AutoencoderKL

    torch.manual_seed(0)
    model = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=CHANNELS,
        layers_per_block=LAYERS,
        latent_channels=2,
        norm_num_groups=GROUPS,
        mid_block_add_attention=attention,
        scaling_factor=SCALE,
        shift_factor=SHIFT,
    )
    model.eval()
    return model


def params_of(model) -> dict:
    out = {}
    for name, tensor in model.state_dict().items():
        value = to_mx(tensor.float())
        if tensor.ndim == 4:
            value = mx.transpose(value, (0, 2, 3, 1))
        out[name] = value
    return out


def test_posterior_sample_matches_diffusers():
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    from h3mlx.latentsync.vae import posterior_sample

    torch.manual_seed(3)
    mean = torch.randn(1, 4, 2, 2)
    logvar = torch.randn(1, 4, 2, 2).clamp(-30, 20)
    dist = DiagonalGaussianDistribution(torch.cat([mean, logvar], dim=1))
    want = dist.sample(torch.Generator().manual_seed(3))
    got = posterior_sample(mx.array(mean.numpy()), mx.array(logvar.numpy()), torch.Generator().manual_seed(3))
    mx.eval(got)
    np.testing.assert_allclose(np.array(got), want.numpy(), atol=1e-5, rtol=1e-5)


def test_the_sd_vae_revision_is_pinned():
    assert len(SD_VAE_FT_MSE_REVISION) == 40


@pytest.mark.parametrize("attention", [False, True])
def test_encode_matches_the_distribution_and_the_pipeline_scaling(attention):
    model = tiny_vae(attention)
    torch.manual_seed(1)
    image = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        posterior = model.encode(image).latent_dist
        scaled = (posterior.mean - model.config.shift_factor) * model.config.scaling_factor
    params = params_of(model)
    mean, logvar = encode(to_mx(image), params, CHANNELS, LAYERS, GROUPS)
    mx.eval(mean, logvar)
    assert_close(mean, posterior.mean, atol=1e-4, rtol=1e-4, what="vae mean")
    assert_close(logvar, posterior.logvar, atol=1e-4, rtol=1e-4, what="vae logvar")
    got = scale_latents(mean, SCALE, SHIFT)
    mx.eval(got)
    assert_close(got, scaled, atol=1e-4, rtol=1e-4, what="scaled latent")


@pytest.mark.parametrize("attention", [False, True])
def test_decode_matches_after_unscaling(attention):
    model = tiny_vae(attention)
    torch.manual_seed(2)
    latent = torch.randn(1, 2, 8, 8)
    with torch.no_grad():
        raw = latent / model.config.scaling_factor + model.config.shift_factor
        want = model.decode(raw).sample
    params = params_of(model)
    raw_mx = unscale_latents(to_mx(latent), SCALE, SHIFT)
    got = decode(raw_mx, params, CHANNELS, LAYERS, GROUPS)
    mx.eval(got)
    assert_close(got, want, atol=1e-4, rtol=1e-4, what="vae decode")
    assert got.shape == (1, 3, 16, 16)
