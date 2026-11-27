"""Run LatentSync, or print the plan without loading a model.

The run prints one flushed line per stage (read, detect, whisper, VAE, DDIM, decode, restore, write)
with the process RSS and the MLX active and peak memory.

    uv run python scripts/run_latentsync.py --video in.mp4 --audio in.wav --out out.mp4 \
        --weights-dir weights --plan-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

from h3mlx.latentsync.pipeline import format_plan, plan


def weights_file(directory: str) -> Path:
    path = Path(directory)
    if path.is_file():
        return path
    found = sorted(path.glob("*.safetensors"))
    if len(found) != 1:
        raise SystemExit(f"{directory} should contain one .safetensors file, found {len(found)}")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="LatentSync 1.6 lip-sync")
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    weights = args.weights_dir
    directory = Path(args.weights_dir)
    if directory.is_file() or any(directory.glob("*.safetensors")):
        weights = str(weights_file(args.weights_dir))
    if args.plan_only:
        info = plan(args.video, args.audio, weights, steps=args.steps, guidance=args.guidance,
                    seed=args.seed, dtype=args.dtype)
        print(format_plan(info))
        return
    from h3mlx.latentsync.run import write_clip

    write_clip(
        video=args.video, audio=args.audio, out=args.out, weights=weights,
        steps=args.steps, guidance=args.guidance, seed=args.seed, dtype=args.dtype,
        whisper=str(Path(args.weights_dir) / "whisper" / "tiny.pt") if Path(args.weights_dir).is_dir()
        else str(Path(args.weights_dir).parent / "whisper" / "tiny.pt"),
    )
    print(args.out)


if __name__ == "__main__":
    main()
