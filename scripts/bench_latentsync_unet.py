"""Time LatentSync UNet calls at the released latent size with classifier-free batches."""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from h3mlx.latentsync import unet_forward  # noqa: E402
from h3mlx.latentsync.weights import load_converted  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="converted LatentSync safetensors")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--latent-size", type=int, default=64)
    parser.add_argument("--audio-tokens", type=int, default=50)
    parser.add_argument("--calls", type=int, default=2, help="cold call followed by warm calls")
    args = parser.parse_args(argv)
    if min(args.frames, args.latent_size, args.audio_tokens, args.calls) <= 0:
        parser.error("frames, latent size, audio tokens and calls must be positive")

    weights, config = load_converted(args.weights)
    dtype = weights["conv_in.weight"].dtype
    shape = (1, config["in_channels"], args.frames, args.latent_size, args.latent_size)
    x = mx.random.normal(shape, dtype=dtype, key=mx.random.key(1247))
    if config["in_channels"] == 13:
        x = mx.concatenate((x[:, :4], (x[:, 4:5] > 0).astype(dtype), x[:, 5:]), axis=1)
    sample = mx.concatenate((x, x))
    features = mx.random.normal((args.frames, args.audio_tokens, config["cross_attention_dim"]),
                                dtype=dtype, key=mx.random.key(1248))
    audio = mx.concatenate((mx.zeros_like(features), features))
    mx.eval(sample, audio)

    seconds, peaks = [], []
    for _ in range(args.calls):
        mx.reset_peak_memory()
        start = time.perf_counter()
        out = unet_forward(weights, config, sample, 951, encoder_hidden_states=audio)
        mx.eval(out)
        seconds.append(time.perf_counter() - start)
        peaks.append(mx.get_peak_memory() / 1e9)
        if not mx.all(mx.isfinite(out)).item():
            raise ValueError("nonfinite output from the timed UNet")
        del out
    print(json.dumps({"sample_shape": list(sample.shape), "audio_shape": list(audio.shape), "dtype": str(dtype),
                      "cold_seconds": seconds[0], "warm_seconds": seconds[1:], "mlx_peak_gb": peaks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
