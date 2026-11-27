import mlx.core as mx
import numpy as np
import pytest
import torch
from diffusers import DDIMScheduler

from conftest import assert_close, to_mx
from h3mlx.latentsync.sampler import DDIM, classifier_free_guidance, initial_latents


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ddim_matches_diffusers(dtype):
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                              steps_offset=1, clip_sample=False, set_alpha_to_one=False)
    scheduler.set_timesteps(20)
    ddim = DDIM()
    assert ddim.timesteps == tuple(scheduler.timesteps.tolist())
    sample = torch.randn(1, 4, 3, 5, 7, dtype=dtype)
    noise = torch.randn_like(sample)
    for t in (ddim.timesteps[0], ddim.timesteps[9], ddim.timesteps[-1]):
        want = scheduler.step(noise, t, sample).prev_sample
        got = ddim.step(to_mx(noise), t, to_mx(sample))
        assert_close(got, want, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("torch_dtype,mx_dtype", [(torch.float32, mx.float32), (torch.float16, mx.float16),
                                                  (torch.bfloat16, mx.bfloat16)])
def test_cfg_and_initial_noise_match_pipeline(torch_dtype, mx_dtype):
    shape = (1, 4, 3, 5, 7)
    generator = torch.Generator().manual_seed(1247)
    actual = initial_latents(shape, generator, dtype=mx_dtype)
    reference = torch.Generator().manual_seed(1247)
    want = torch.randn((1, 4, 1, 5, 7), generator=reference, dtype=torch_dtype).repeat(1, 1, 3, 1, 1)
    assert torch.equal(generator.get_state(), reference.get_state())
    np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), want.float().numpy())

    pred = torch.randn((2, 4, 3, 5, 7), dtype=torch_dtype)
    null, audio = pred.chunk(2)
    assert_close(classifier_free_guidance(to_mx(pred)), null + 1.5 * (audio - null), atol=0)
