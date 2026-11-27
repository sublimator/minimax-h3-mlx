"""Make the Sol-Attn test fixtures on an NVIDIA GPU, with NVIDIA's own kernel as the oracle.

usage (on a machine with an NVIDIA GPU of compute capability 8.0 or newer, e.g. a Colab L4, A100 or H100):

    pip install "git+https://github.com/NVlabs/Sana.git@9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0#subdirectory=techniques/sparse_backends"
    python scripts/sol_attn_fixtures.py OUT.npz          # exits 1, and says why, unless every required result is in

`scripts/sol_attn_fixtures.ipynb` runs the same file on Colab (built by `scripts/build_sol_attn_notebook.py`).

Sol-Attn (Li et al., 2026, arXiv 2607.24027; NVlabs/Sana `techniques/sparse_backends`, Apache-2.0) is the sparse
attention HyperFlow pairs with H3. Its kernels are CUDA only (CuTe DSL on SM90/SM100/SM120, Triton on SM80/SM89), so
the MLX port is tested against fixtures made here: bf16 q, k, v in BTHD layout (head dimension 128, as the kernel
requires) and, per case, the kernel's output under several settings, the preprocessing it routed with (block
summaries `kc`, `vc` and per-query-block thresholds at tau 0 and tau 1, which give the mean and the spread), and the
routing score of every (query block, key block) pair, so a port's routing can be checked pair by pair.

Recorded with every output: the backend that made it and the preprocessing it consumed. The Triton forward
(`sol_attn.triton_ref`) is required: it runs on every GPU here, on the pointer preprocessing below SM90 and on the
descriptor (TMA) preprocessing from SM90. The public dispatch (CuTe DSL on SM90+) is optional; where it runs, the gap
between NVIDIA's two implementations is calibration data for the port's tolerances, not a guaranteed error bound.
Optional work (the CuTe runs and any preprocessing the Triton forward does not consume) runs after every required
result is in, so a failed optional launch cannot poison them; `SOL_ATTN_TRITON_ONLY=1` skips the CuTe runs.
Each case also records how far its fully routed run (tau -1000) is from dense attention computed in float32, and each
high-tau setting must leave some non-neighbour blocks approximated, so a port that routes everything exactly cannot
pass on these fixtures.

Inputs: "gaussian" rows are iid N(0, 1); "clustered" ones add a per-64-row-block mean (q and k drawn from a small set
of shared directions) so the routing has real choices to make. bf16 tensors are stored as uint16 bit patterns;
everything else as float32 or int32. The script writes only its output file.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

SANA_COMMIT = "9bfca5c4bf35774a1d44c27b0c3c91041fb8dad0"  # the pin HyperFlow's README installs
BLOCK = 64
D = 128
LOG2E = 1.4426950408889634


def S(tau, sink_start=None, sink_tokens=0, thresh_type="diag", high=False):
    return {"tau": float(tau), "thresh_type": thresh_type, "sink_start": sink_start, "sink_tokens": int(sink_tokens),
            "high_tau": high}


def standard_settings(tokens: int) -> list[dict]:
    """tau -1000 routes every block exactly (the dense check NVIDIA's own H3 integration gates on); the sinks are not
    multiples of 64, so their outward rounding to blocks is exercised; tau 3 must leave blocks approximated."""
    prefix, suffix = max(1, (tokens * 2) // 9), max(1, tokens // 7)
    return [S(-1000), S(0), S(1), S(1.6), S(3, high=True), S(1, 0, prefix), S(1, None, suffix), S(1, thresh_type="exact")]


# name, tokens, heads, per-batch kinds, seed, scale (None = 1/sqrt(128)), settings. Ragged tails (tokens % 64): 0, 40,
# 4, 1, 9; one size near a real low-res H3 call (12,060 rows at 672x384), one head to keep the file small.
CASES = [
    ("g256", 256, 2, ["gaussian"], 1, None, standard_settings(256)),
    ("g1000", 1000, 2, ["gaussian"], 2, None, standard_settings(1000)),
    ("c4100", 4100, 2, ["clustered"], 3, None, standard_settings(4100)),
    ("c2049", 2049, 1, ["clustered"], 4, None, standard_settings(2049)),
    ("b777", 777, 2, ["gaussian", "clustered"], 6, 0.06,
     [S(-1000), S(1), S(3, high=True), S(1, 63, 2), S(1, 63, 2, thresh_type="exact"), S(1, 130, 300)]),
    ("c12060", 12060, 1, ["clustered"], 5, None, [S(-1000), S(1, 0, 2680), S(3, high=True)]),
]


def make_batch(tokens: int, heads: int, kind: str, g: torch.Generator) -> list[torch.Tensor]:
    shape = (tokens, heads, D)
    q, k, v = (torch.randn(shape, generator=g) for _ in range(3))
    if kind == "clustered":
        blocks = math.ceil(tokens / BLOCK)
        directions = torch.randn((8, heads, D), generator=g)
        pick_q = torch.randint(0, 8, (blocks,), generator=g)
        pick_k = torch.randint(0, 8, (blocks,), generator=g)
        strength = 0.5 + 1.5 * torch.rand((blocks, 1, 1), generator=g)
        q = q + (directions[pick_q] * strength).repeat_interleave(BLOCK, dim=0)[:tokens]
        k = k + (directions[pick_k] * strength).repeat_interleave(BLOCK, dim=0)[:tokens]
    return [q, k, v]


def make_inputs(tokens: int, heads: int, kinds: list[str], seed: int) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    per_batch = [make_batch(tokens, heads, kind, g) for kind in kinds]
    return tuple(torch.stack([b[i] for b in per_batch]).to(torch.bfloat16).contiguous() for i in range(3))


def bits(t: torch.Tensor) -> np.ndarray:
    """A bf16 tensor's bit pattern as uint16 (numpy has no bfloat16)."""
    assert t.dtype == torch.bfloat16
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return bits(t) if t.dtype == torch.bfloat16 else t.detach().cpu().numpy()


def block_means(x: torch.Tensor, tokens: int) -> torch.Tensor:
    """(B, T, H, D) -> (B, NT, H, D) float32 means of each 64-row block (the last one ragged)."""
    blocks = math.ceil(tokens / BLOCK)
    padded = torch.nn.functional.pad(x.float(), (0, 0, 0, 0, 0, blocks * BLOCK - tokens))
    sums = padded.view(x.shape[0], blocks, BLOCK, x.shape[2], x.shape[3]).sum(2)
    lengths = torch.full((blocks,), float(BLOCK), device=x.device)
    lengths[-1] = tokens - (blocks - 1) * BLOCK
    return sums / lengths.view(1, blocks, 1, 1)


def dense(q, k, v, scale):
    """float32 attention on BTHD, returned as BTHD float32."""
    out = torch.nn.functional.scaled_dot_product_attention(
        *(t.float().transpose(1, 2) for t in (q, k, v)), scale=scale)
    return out.transpose(1, 2)


def compare(got: torch.Tensor, want: torch.Tensor) -> dict:
    diff = (got.float() - want.float()).abs()
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "rel_l2": float(torch.linalg.vector_norm(got.float() - want.float())
                            / torch.linalg.vector_norm(want.float()).clamp_min(1e-12))}


def distribution() -> dict:
    try:
        dist = importlib.metadata.distribution("sol-attn")
        direct = dist.read_text("direct_url.json")
        return {"version": dist.version, "direct_url": json.loads(direct) if direct else None}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python sol_attn_fixtures.py OUT.npz")
        return 2
    out_path = Path(sys.argv[1])
    assert not out_path.exists(), f"{out_path} exists: give a fresh path"
    dry_run = os.environ.get("SOL_ATTN_FIXTURES_DRY_RUN") == "1"
    if dry_run:  # CPU, with a stand-in `sol_attn` (tests/test_sol_attn_fixtures_dry.py): exercises this script only
        device, cap = torch.device("cpu"), (0, 0)
    else:
        assert torch.cuda.is_available(), "needs an NVIDIA GPU"
        device = torch.device("cuda")
        cap = tuple(torch.cuda.get_device_capability(device))
        assert cap[0] >= 8, f"Sol-Attn needs compute capability 8.0 or newer; this GPU is {cap}"
        cuda = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
        assert cuda >= (12, 8), f"Sol-Attn needs CUDA 12.8 or newer; torch is built for {torch.version.cuda}"

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    from sol_attn import interface
    from sol_attn import sol_attn as public_sol_attn
    from sol_attn.triton_ref import preprocess as ptr_pre
    from sol_attn.triton_ref import sol_attn as triton_sol_attn
    from sol_attn.triton_ref.fwd import _use_tma

    try:
        import triton
        triton_version = triton.__version__
    except ImportError:  # only in a dry run
        triton_version = None
    triton_only = os.environ.get("SOL_ATTN_TRITON_ONLY") == "1"
    dispatch_backend = "not probed (triton only)"
    if not triton_only:  # probing imports the optional CuTe stack, which may fail with more than ImportError
        try:
            dispatch_backend = interface._backend_for_arch(cap)
        except Exception as e:  # noqa: BLE001
            dispatch_backend, triton_only = f"probe failed: {e!r}"[:200], True
    public_backend = "triton" if triton_only else dispatch_backend  # "triton": no separate public runs
    triton_prep = "tma" if _use_tma(device) else "triton_ptr"  # what the Triton forward consumes on this GPU
    meta = {
        "why": __doc__.split("\n\n")[1],
        "sana_commit": SANA_COMMIT,
        "sol_attn_distribution": distribution(),
        "dry_run": dry_run,
        "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton_version,
        "gpu": "cpu (dry run)" if dry_run else torch.cuda.get_device_name(device), "capability": list(cap),
        "python": platform.python_version(),
        "dispatch_backend": dispatch_backend, "triton_only": triton_only, "public_backend": public_backend,
        "triton_forward_preprocessing": triton_prep,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "block": BLOCK, "head_dim": D,
        "layout": "BTHD; bf16 stored as uint16 bits; score is (B, NQ, NK, H) float32 in log2 units",
        "cases": [],
    }
    arrays: dict[str, np.ndarray] = {}
    problems: list[str] = []
    optional_jobs = []  # run after every required result is in

    def finite(*xs) -> bool:
        return all(bool(torch.isfinite(torch.as_tensor(x).float()).all()) for x in xs)

    def do_prep(case, path, prep, required):
        for tt in ("diag", "exact"):
            for tau in (0.0, 1.0):
                tag = f"{case['name']}/prepare/{path}/{tt}/tau{tau:g}"
                try:
                    kc, vc, threshold = prep(tau, tt)
                    sync()
                    ok = finite(kc, vc, threshold)
                    arrays[f"{tag}/kc"], arrays[f"{tag}/vc"] = to_numpy(kc), to_numpy(vc)
                    arrays[f"{tag}/threshold"] = to_numpy(threshold)
                    case["prepare"].append({"path": path, "thresh_type": tt, "tau": tau, "tag": tag,
                                            "required": required, "finite": ok, "kc_dtype": str(kc.dtype),
                                            "vc_dtype": str(vc.dtype), "kc_shape": list(kc.shape),
                                            "vc_shape": list(vc.shape), "threshold_shape": list(threshold.shape)})
                    if required and not ok:
                        problems.append(f"{tag}: not finite")
                except Exception as e:  # noqa: BLE001
                    case["prepare"].append({"path": path, "thresh_type": tt, "tau": tau, "required": required,
                                            "error": repr(e)[:300]})
                    if required:
                        problems.append(f"{tag}: {e!r}"[:300])

    def do_run(case, info, backend, prep, required, run, want):
        tag = f"{case['name']}/run{info['setting']}/{backend}"
        try:
            run()  # compile and autotune first, so the stored output is from a warm call
            sync()
            t0 = time.perf_counter()
            out = run()
            sync()
            ms = 1000 * (time.perf_counter() - t0)
            vs_dense = compare(out, want)
            ok = finite(out) and all(math.isfinite(x) for x in vs_dense.values())
            arrays[f"{tag}/out"] = bits(out)
            case["runs"].append({**info, "backend": backend, "preprocessing": prep, "required": required, "tag": tag,
                                 "ms": round(ms, 3), "finite": ok, "vs_dense_float32": vs_dense})
            if required and not ok:
                problems.append(f"{tag}: not finite")
        except Exception as e:  # noqa: BLE001
            case["runs"].append({**info, "backend": backend, "preprocessing": prep, "required": required,
                                 "error": repr(e)[:300]})
            if required:
                problems.append(f"{tag}: {e!r}"[:300])

    for name, tokens, heads, kinds, seed, scale, settings in CASES:
        scale = D ** -0.5 if scale is None else float(scale)
        q, k, v = (t.to(device) for t in make_inputs(tokens, heads, kinds, seed))
        for key, t in (("q", q), ("k", k), ("v", v)):
            arrays[f"{name}/{key}"] = bits(t)
        blocks = math.ceil(tokens / BLOCK)
        case = {"name": name, "tokens": tokens, "heads": heads, "batch": len(kinds), "kinds": kinds, "seed": seed,
                "scale": scale, "blocks": blocks, "prepare": [], "runs": []}
        meta["cases"].append(case)

        # preprocessing at tau 0 (threshold = mean) and tau 1 (mean + std): the consumed path now, the other later
        def ptr_prep(tau, tt, q=q, k=k, v=v, scale=scale, tokens=tokens):
            return ptr_pre.prepare(q, k, v, tau=tau, scale=scale, thresh_type=tt, tokens=tokens)

        def tma_prep(tau, tt, q=q, k=k, v=v, scale=scale):
            from sol_attn import preprocess as tma_pre
            return tma_pre.prepare(q, k, v, tau=tau, scale=scale, thresh_type=tt)

        preps = {"triton_ptr": ptr_prep, "tma": tma_prep}
        do_prep(case, triton_prep, preps[triton_prep], True)
        other = "tma" if triton_prep == "triton_ptr" else "triton_ptr"
        if other == "triton_ptr" or public_backend != "triton":
            optional_jobs.append(lambda case=case, other=other: do_prep(case, other, preps_of[case["name"]][other],
                                                                         False))
        preps_of[name] = preps

        # the routing score of every (query block, key block) pair, as the kernel forms it: mean over a query block's
        # rows of (q_row . kc) * scale * log2(e), with kc the consumed bf16 key summaries
        score = None
        if f"{name}/prepare/{triton_prep}/diag/tau0/kc" in arrays:
            kc = torch.from_numpy(arrays[f"{name}/prepare/{triton_prep}/diag/tau0/kc"].view(np.int16)).view(
                torch.bfloat16).to(device)
            score = torch.einsum("bqhd,bkhd->bqkh", block_means(q, tokens), kc[:, :blocks].float()) * (scale * LOG2E)
            arrays[f"{name}/score"] = score.cpu().numpy().astype(np.float32)
            if not finite(score):
                problems.append(f"{name}/score: not finite")
        else:
            problems.append(f"{name}/score: no consumed preprocessing to score with")

        want = dense(q, k, v, scale)
        if not finite(want):
            problems.append(f"{name}: dense reference not finite")
        for i, s in enumerate(settings):
            kwargs = {"tau": s["tau"], "thresh_type": s["thresh_type"], "sink_tokens": s["sink_tokens"],
                      "sink_start": s["sink_start"], "scale": scale}
            info = {"setting": i, **s,
                    "sink_block_range": list(interface._sink_block_range(tokens, s["sink_start"], s["sink_tokens"]))}
            if s["high_tau"]:  # non-neighbour blocks this setting leaves approximate, from scores and thresholds
                tags = [f"{name}/prepare/{triton_prep}/{s['thresh_type']}/tau{t}/threshold" for t in ("0", "1")]
                if score is None or not all(t in arrays for t in tags):
                    problems.append(f"{name} setting {i}: cannot count approximated blocks")
                else:
                    mean = torch.from_numpy(arrays[tags[0]])  # (B, NQ, H)
                    std = torch.from_numpy(arrays[tags[1]]) - mean
                    thr = mean + s["tau"] * std
                    scores = torch.from_numpy(arrays[f"{name}/score"])
                    if not finite(thr, scores):
                        problems.append(f"{name} setting {i}: non-finite thresholds or scores")
                    else:
                        exact = scores > thr[:, :, None, :]
                        ids = torch.arange(blocks)
                        far = ((ids[:, None] - ids[None, :]).abs() > 1)[None, :, :, None]
                        info["approximate_far_pairs"] = int((~exact & far).sum())
                        if info["approximate_far_pairs"] == 0:
                            problems.append(f"{name} setting {i}: tau {s['tau']} leaves no block approximated")
            do_run(case, info, "triton", triton_prep, True,
                   lambda q=q, k=k, v=v, kwargs=kwargs: triton_sol_attn(q, k, v, **kwargs), want)
            if public_backend != "triton":
                optional_jobs.append(lambda case=case, info=info, q=q, k=k, v=v, kwargs=kwargs, want=want: do_run(
                    case, info, public_backend, "tma", False,
                    lambda: public_sol_attn(q, k, v, kv_splits=1, **kwargs), want))
        done = sum(1 for r in case["runs"] if "error" not in r)
        print(f"{name}: {done}/{len(case['runs'])} required runs", flush=True)

    print(f"required work done ({len(problems)} problems); {len(optional_jobs)} optional jobs", flush=True)
    for job in optional_jobs:
        job()
    for case in meta["cases"]:
        full = [r for r in case["runs"] if r["tau"] == -1000.0 and "error" not in r]
        case["fully_routed_vs_dense"] = {r["backend"]: r["vs_dense_float32"] for r in full}
        print(case["name"], "fully routed vs dense:", case["fully_routed_vs_dense"], flush=True)

    meta["problems"] = problems
    meta["complete"] = not problems
    arrays["meta.json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez_compressed(out_path, **arrays)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    optional_errors = [r for c in meta["cases"] for r in c["runs"] + c["prepare"] if "error" in r and not r["required"]]
    print(json.dumps({"out": str(out_path), "bytes": out_path.stat().st_size, "sha256": digest, "gpu": meta["gpu"],
                      "capability": list(cap), "dispatch_backend": dispatch_backend, "triton_only": triton_only,
                      "triton_forward_preprocessing": triton_prep, "torch": meta["torch"], "triton": meta["triton"], "dry_run": dry_run,
                      "complete": meta["complete"], "problems": problems,
                      "optional_errors": len(optional_errors)}, indent=1))
    return 0 if meta["complete"] else 1


preps_of: dict[str, dict] = {}

if __name__ == "__main__":
    sys.exit(main())
