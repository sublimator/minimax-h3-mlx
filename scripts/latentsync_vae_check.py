"""One encode and one decode of the released SD VAE against diffusers. Run where the weights are.

    uv run python scripts/latentsync_vae_check.py

Downloads `stabilityai/sd-vae-ft-mse` at the revision pinned in `h3mlx.latentsync.vae` into the
Hugging Face cache. Nothing is written into the repo. A tiny float32 image, with Torch on CPU and MLX on its default device.
"""

import torch
from diffusers import AutoencoderKL

import mlx.core as mx

from h3mlx.latentsync.vae import SD_VAE_FT_MSE_REVISION, decode, encode

REPO = "stabilityai/sd-vae-ft-mse"


def params_of(model) -> dict:
    out = {}
    for name, tensor in model.state_dict().items():
        value = mx.array(tensor.detach().float().numpy())
        if tensor.ndim == 4:
            value = mx.transpose(value, (0, 2, 3, 1))
        out[name] = value
    return out


def main() -> None:
    torch.manual_seed(0)
    model = AutoencoderKL.from_pretrained(REPO, revision=SD_VAE_FT_MSE_REVISION).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        posterior = model.encode(image).latent_dist
        want = model.decode(posterior.mode()).sample
    channels = tuple(model.config.block_out_channels)
    layers = int(model.config.layers_per_block)
    groups = int(model.config.norm_num_groups)
    params = params_of(model)
    mean, _ = encode(mx.array(image.numpy()), params, channels, layers, groups)
    got = decode(mean, params, channels, layers, groups)
    mx.eval(got)
    err = float((got - mx.array(want.numpy())).abs().max())
    print(f"max abs decode error {err:.3e} on a 64x64 image, revision {SD_VAE_FT_MSE_REVISION}")


if __name__ == "__main__":
    main()
