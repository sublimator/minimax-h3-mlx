"""Compare mouth and surrounding pixels in full display coordinates at matching frame indices."""

import argparse

import numpy as np
import torch
from kornia.geometry.transform import invert_affine_transform, warp_affine
from torchvision.transforms.functional import InterpolationMode, resize

from h3mlx.latentsync.faces import crop_size, mouth_mask
from h3mlx.latentsync.io import read_native_video, read_video
from h3mlx.latentsync.run import align_for_windows


def _psnr(left: np.ndarray, right: np.ndarray) -> float:
    if not left.size:
        raise ValueError("empty comparison region")
    mse = np.mean((left.astype(np.float32) - right.astype(np.float32)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def compare(port: str, upstream: str, source: str, resolution: int = 512):
    left, right = read_native_video(port), read_native_video(upstream)
    if left.shape != right.shape:
        raise ValueError(f"output frame counts or dimensions differ: {left.shape} vs {right.shape}")
    original = read_video(source)
    if original.shape[1:] != left.shape[1:]:
        raise ValueError("source and output display dimensions differ")
    _, _, matrices = align_for_windows(original, len(left), resolution, lambda _: None)
    width, height = crop_size(resolution)
    hole = torch.from_numpy(1 - mouth_mask(resolution)[:1])
    crop = resize(hole, [height, width], InterpolationMode.BICUBIC, antialias=True)[None]
    scores = []
    for i, (a, b, matrix) in enumerate(zip(left, right, matrices, strict=True)):
        inverse = invert_affine_transform(torch.from_numpy(matrix)[None])
        region = warp_affine(crop, inverse, a.shape[:2])[0, 0].numpy() > 0.5
        if not region.any() or region.all():
            raise ValueError(f"empty mouth or outside region in frame {i}")
        mouth, outside = _psnr(a[region], b[region]), _psnr(a[~region], b[~region])
        scores.append((mouth, outside))
        print(f"{i} mouth {mouth:.2f} outside {outside:.2f}")
    mouth, outside = np.mean(scores, axis=0)
    print(f"mean mouth {mouth:.2f} outside {outside:.2f} frames {len(scores)}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--source", required=True, help="the original video used by both runs")
    args = parser.parse_args()
    compare(args.port, args.upstream, args.source)
