"""Time the fused Sol-Attn kernel against MLX's dense attention, on random bf16 tensors with a pinned routing mask.

usage: uv run python scripts/bench_sol_attn.py [--density 0.26] [--heads 8] [--tokens 12060 24048 50266] [--reps 3]

A microbenchmark of the attention call alone: random inputs, a random routing mask at the given density plus the
neighbour band (H3's own routing at native size is ~27% exact at tau 1.0), warm calls, wall time per call. It does not
include the routing (that runs from MLX ops before the kernel) or anything else in a transformer step; the M3 Ultra
takes in docs/porting-sol-attn.md section 10 measure that. Prints one JSON line per size with the machine it ran on.
"""
import argparse
import json
import platform
import subprocess
import time

import mlx.core as mx
import numpy as np

from h3mlx import sparse, sparse_metal


def chip() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--density", type=float, default=0.26)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=int, nargs="+", default=[12060, 24048, 50266])
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    for t in a.tokens:
        q, k, v = (mx.random.normal((1, t, a.heads, 128), key=mx.random.key(i)).astype(mx.bfloat16) for i in range(3))
        nt = sparse.block_count(t)
        m = np.random.default_rng(0).random((1, nt, nt, a.heads)) < a.density
        m |= (np.abs(np.arange(nt)[:, None] - np.arange(nt)[None, :]) <= 1)[None, :, :, None]
        mask = mx.array(m)
        qt, kt, vt = (x.transpose(0, 2, 1, 3) for x in (q, k, v))
        mx.eval(q, k, v, mask, qt, kt, vt)

        def dense():
            mx.eval(mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=128 ** -0.5))

        def fused():
            mx.eval(sparse_metal.sol_attn_fused(q, k, v, exact=mask))

        times = {}
        for name, f in (("dense_s", dense), ("fused_s", fused)):
            f()
            t0 = time.perf_counter()
            for _ in range(a.reps):
                f()
            times[name] = round((time.perf_counter() - t0) / a.reps, 4)
        print(json.dumps({"chip": chip(), "mlx": mx.__version__, "tokens": t, "heads": a.heads,
                          "density": round(float(m.mean()), 4), **times,
                          "fused_over_dense": round(times["fused_s"] / times["dense_s"], 3)}), flush=True)


if __name__ == "__main__":
    main()
