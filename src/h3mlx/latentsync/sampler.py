"""LatentSync 1.6's deterministic DDIM sampler and initial noise."""

import mlx.core as mx

from ..ops import times_scalar


class DDIM:
    """The released scaled-linear epsilon schedule, with eta=0 and no clipping."""

    def __init__(self, steps: int = 20):
        import torch

        if not 1 <= steps < 1000:
            raise ValueError("DDIM steps must be between 1 and 999 for the released offset of 1")
        stride = 1000 // steps
        self.timesteps = tuple(1 + stride * i for i in reversed(range(steps)))
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float32) ** 2
        alphas = torch.cumprod(1.0 - betas, dim=0)
        self._coefficients = {}
        for t in self.timesteps:
            current, previous = alphas[t], alphas[max(0, t - stride)]
            self._coefficients[t] = tuple(float(x.sqrt()) for x in (current, 1 - current, previous, 1 - previous))

    def step(self, noise_prediction: mx.array, timestep: int, sample: mx.array) -> mx.array:
        """Take one DDIM step. The upstream scheduler's input scaling is the identity."""
        if noise_prediction.shape != sample.shape or noise_prediction.dtype != sample.dtype:
            raise ValueError("the DDIM noise prediction must match the sample shape and dtype")
        if timestep not in self._coefficients:
            raise ValueError(f"timestep {timestep} is not in the DDIM schedule")
        sqrt_alpha, sqrt_beta, prev_alpha, prev_beta = self._coefficients[timestep]
        # Torch rounds its 0-D float32 coefficients to the latent dtype for
        # multiply. The divisor is consumed in float32.
        residual = sample - noise_prediction * mx.array(sqrt_beta, dtype=sample.dtype)
        original = (residual.astype(mx.float32) / sqrt_alpha).astype(sample.dtype)
        return original * mx.array(prev_alpha, dtype=sample.dtype) + noise_prediction * mx.array(
            prev_beta, dtype=sample.dtype)


def classifier_free_guidance(noise_prediction: mx.array, scale: float = 1.5) -> mx.array:
    """Combine the unconditional and audio-conditioned batch halves, in that order."""
    if noise_prediction.ndim == 0 or not noise_prediction.shape[0] or noise_prediction.shape[0] % 2:
        raise ValueError("guidance needs two equally sized prediction batches")
    null, audio = mx.split(noise_prediction, 2, axis=0)
    return null + times_scalar(audio - null, scale)


def initial_latents(shape: tuple[int, int, int, int, int], generator, *, dtype=mx.float32) -> mx.array:
    """Draw one frame from the caller's torch CPU generator, then repeat it over F.

    The independent per-frame noise used in training does not enter inference.
    The same generator can continue through the VAE posterior draws.
    """
    import torch

    if len(shape) != 5 or any(size <= 0 for size in shape):
        raise ValueError(f"initial latents need positive (B, C, F, H, W), got {shape}")
    torch_dtype = {mx.float32: torch.float32, mx.float16: torch.float16, mx.bfloat16: torch.bfloat16}.get(dtype)
    if torch_dtype is None:
        raise ValueError(f"unsupported latent dtype {dtype}")
    b, c, f, h, w = shape
    noise = torch.randn((b, c, 1, h, w), dtype=torch_dtype, device="cpu", generator=generator)
    return mx.repeat(mx.array(noise.float().numpy()).astype(dtype), f, axis=2)
