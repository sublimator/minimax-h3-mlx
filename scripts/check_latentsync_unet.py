"""Compare one LatentSync UNet call with the pinned PyTorch model on the same inputs."""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from convert_latentsync import DEFAULT_REFERENCE, reference_unet

from h3mlx.latentsync import unet_forward
from h3mlx.latentsync.weights import checkpoint_state, load_converted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--height", type=int, default=16, help="latent height")
    parser.add_argument("--width", type=int, default=16, help="latent width")
    parser.add_argument("--timestep", type=int, default=951)
    parser.add_argument("--max-relative-l2", type=float, default=2e-3)
    args = parser.parse_args(argv)
    if min(args.frames, args.height, args.width) < 1 or not np.isfinite(args.max_relative_l2) or args.max_relative_l2 <= 0:
        parser.error("the shape and error bound must be positive")

    weights, config = load_converted(args.converted)
    model, reference_config = reference_unet(args.reference, args.config)
    if config != reference_config:
        parser.error("converted weights and the Torch model use different configs")
    dtype = weights["conv_in.weight"].dtype
    torch_dtype = {mx.float32: torch.float32, mx.float16: torch.float16, mx.bfloat16: torch.bfloat16}[dtype]
    state = checkpoint_state(args.checkpoint)
    # Call the base class to avoid upstream's permissive checkpoint adaptation.
    torch.nn.Module.load_state_dict(model, state, strict=True, assign=True)
    del state
    model.to(dtype=torch_dtype)

    generator = torch.Generator().manual_seed(1247)
    sample = torch.randn((1, config["in_channels"], args.frames, args.height, args.width),
                         generator=generator, dtype=torch_dtype)
    audio = torch.randn((args.frames, 10, config["cross_attention_dim"]), generator=generator, dtype=torch_dtype)
    if config["in_channels"] == 13:
        sample[:, 4] = (sample[:, 4] > 0).to(torch_dtype)

    start = time.perf_counter()
    with torch.inference_mode():
        expected = model(sample, args.timestep, encoder_hidden_states=audio).sample.float().numpy()
    torch_seconds = time.perf_counter() - start

    x, context = (mx.array(value.float().numpy()).astype(dtype) for value in (sample, audio))
    start = time.perf_counter()
    out = unet_forward(weights, config, x, args.timestep, encoder_hidden_states=context)
    actual = np.asarray(out.astype(mx.float32))
    mlx_seconds = time.perf_counter() - start
    if actual.shape != expected.shape or not (np.isfinite(actual).all() and np.isfinite(expected).all()):
        raise ValueError("the UNet produced a mismatched shape or nonfinite values")
    delta = actual.astype(np.float64) - expected
    rel_l2 = float(np.linalg.norm(delta) / max(np.linalg.norm(expected.astype(np.float64)), 1e-30))
    print(json.dumps({"shape": list(actual.shape), "dtype": str(dtype), "timestep": args.timestep,
                      "max_abs": float(np.abs(delta).max()), "relative_l2": rel_l2,
                      "allowed_relative_l2": args.max_relative_l2, "torch_seconds": torch_seconds,
                      "mlx_seconds_including_lazy_load": mlx_seconds}))
    return int(rel_l2 > args.max_relative_l2)


if __name__ == "__main__":
    sys.exit(main())
