"""Sol-Attn's MLX reference ops (`h3mlx.sparse`) against NVIDIA's kernel.

Two oracles. Always: `sol_attn_transcription`, a line-by-line PyTorch reading of the Triton kernel (its block loop,
online softmax and bf16 rounding), so the dense-masked MLX reference is checked against a different formulation of
the same maths. With `H3MLX_SOL_ATTN_FIXTURES=path.npz` (made on an NVIDIA GPU by `scripts/sol_attn_fixtures.py`):
the real kernel's outputs, summaries, thresholds and routing scores.
"""

import json
import math
import os

import mlx.core as mx
import numpy as np
import pytest
import torch

from h3mlx import sparse

import sol_attn_transcription as T

D = 128


def inputs(tokens, heads=2, batch=1, seed=0, clustered=True, head_dim=D):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn((batch, tokens, heads, head_dim), generator=g) for _ in range(3))
    if clustered:  # per-block means drawn from a few shared directions, so routing has choices to make
        blocks = math.ceil(tokens / 64)
        dirs = torch.randn((6, heads, head_dim), generator=g)
        for x in (q, k):
            pick = torch.randint(0, 6, (batch, blocks), generator=g)
            strength = 0.5 + 1.5 * torch.rand((batch, blocks, 1, 1), generator=g)
            x += (dirs[pick] * strength).repeat_interleave(64, dim=1)[:, :tokens]
    return tuple(x.to(torch.bfloat16) for x in (q, k, v))


def to_mx(t: torch.Tensor) -> mx.array:
    return mx.array(t.float().numpy()).astype(mx.bfloat16)


def to_np(x: mx.array) -> np.ndarray:
    return np.array(x.astype(mx.float32))


def dense(q, k, v, scale):
    qt, kt, vt = (to_mx(x).astype(mx.float32).transpose(0, 2, 1, 3) for x in (q, k, v))
    return to_np(mx.fast.scaled_dot_product_attention(qt, kt, vt, scale=scale).transpose(0, 2, 1, 3))


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


# --- the sink --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tokens,start,count,want", [
    (1000, None, 0, (16, 16)),  # no sink: the empty range at the end
    (1000, 0, 222, (0, 4)),  # prefix, rounded out to whole blocks
    (1000, None, 142, (13, 16)),  # suffix: starts at T - count
    (777, 63, 2, (0, 2)),  # two tokens straddling a block edge cover both blocks
    (777, 130, 300, (2, 7)),
    (64, 0, 64, (0, 1)),
])
def test_sink_block_range_matches_the_interface(tokens, start, count, want):
    assert sparse.sink_block_range(tokens, start, count) == want
    assert T.sink_block_range(tokens, start, count) == want


# --- summaries and thresholds ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 63, 64, 65, 1000])
def test_summaries_match_the_transcription(tokens):
    q, k, v = inputs(tokens, seed=tokens)
    kc, vc = sparse.summarize_kv(to_mx(k), to_mx(v))
    tkc, tvc = T.reduce_kv(k, v)
    assert kc.dtype == mx.bfloat16 and vc.dtype == mx.bfloat16
    np.testing.assert_array_equal(to_np(kc), tkc.float().numpy())
    np.testing.assert_array_equal(to_np(vc), tvc.float().numpy())
    np.testing.assert_array_equal(np.array(sparse.block_lengths(tokens)),
                                  [min(64, tokens - 64 * n) for n in range(math.ceil(tokens / 64))])


@pytest.mark.parametrize("thresh_type", ["diag", "exact"])
@pytest.mark.parametrize("tau", [0.0, 1.0, 2.5])
def test_thresholds_match_the_transcription(thresh_type, tau):
    q, k, v = inputs(1000, batch=2, seed=7)
    scale = 0.07
    kc, _ = T.reduce_kv(k, v)
    fn = sparse.exact_threshold if thresh_type == "exact" else sparse.diag_threshold
    got = to_np(fn(to_mx(q), mx.array(kc.float().numpy()).astype(mx.bfloat16), scale=scale, tau=tau))
    want = (T.exact_threshold if thresh_type == "exact" else T.diag_threshold)(q, kc, scale=scale, tau=tau).numpy()
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)


def test_threshold_is_mean_plus_tau_std_of_the_scores():
    """The diagonal closed form against the scores' own mean over key blocks: equal when the summaries' channels are
    uncorrelated in expectation, so only close on random data; exact for the mean (tau 0)."""
    q, k, v = inputs(4096, heads=1, seed=3, clustered=False)
    kc, _ = sparse.summarize_kv(to_mx(k), to_mx(v))
    scores = to_np(sparse.route_scores(to_mx(q), kc, scale=D ** -0.5))  # (B, NQ, NK, H)
    mean0 = to_np(sparse.diag_threshold(to_mx(q), kc, scale=D ** -0.5, tau=0.0))
    np.testing.assert_allclose(mean0, scores.mean(axis=2), rtol=1e-4, atol=1e-4)


# --- routing and attention -------------------------------------------------------------------------------------------


def run_both(q, k, v, **kw):
    want, decided = T.forward(q, k, v, **kw)
    got = sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), **kw)
    mask = sparse.routing(to_mx(q), to_mx(k), **kw)
    return to_np(got), want.float().numpy(), np.array(mask), decided.numpy()


@pytest.mark.parametrize("tokens,kw", [
    (1000, {"tau": 1.0}),
    (1000, {"tau": 0.0}),
    (1000, {"tau": 3.0}),
    (1000, {"tau": 1.0, "sink_start": 0, "sink_tokens": 222}),
    (1000, {"tau": 1.0, "sink_tokens": 142}),
    (777, {"tau": 1.0, "sink_start": 63, "sink_tokens": 2, "scale": 0.06}),
    (777, {"tau": 1.0, "thresh_type": "exact"}),
    (129, {"tau": 1.0}),
    (127, {"tau": 1.0}),  # a 63-row tail
    (65, {"tau": 0.5}),
])
def test_reference_matches_the_kernel_transcription(tokens, kw):
    q, k, v = inputs(tokens, batch=2 if tokens == 777 else 1, seed=tokens)
    got, want, mask, decided = run_both(q, k, v, **kw)
    np.testing.assert_array_equal(mask, decided)  # same routing, block for block
    assert rel_l2(got, want) < 4e-3, rel_l2(got, want)  # the kernel rounds probabilities to bf16; the reference not
    assert np.abs(got - want).max() < 3e-2


def test_fully_routed_is_dense_attention():
    """tau -1000 routes every block exactly: NVIDIA's H3 integration gates the kernel on exactly this."""
    q, k, v = inputs(1000, batch=2, seed=11)
    got = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), tau=-1000.0))
    want = dense(q, k, v, D ** -0.5)
    assert np.array(sparse.routing(to_mx(q), to_mx(k), tau=-1000.0)).all()
    assert rel_l2(got, want) < 4e-3  # the output's bf16 rounding
    t_out, _ = T.forward(q, k, v, tau=-1000.0)
    assert rel_l2(t_out.float().numpy(), want) < 6e-3


def test_high_tau_approximates_far_blocks_and_changes_the_output():
    """A port that routed everything exactly would pass the dense check; this one cannot."""
    q, k, v = inputs(2049, heads=1, seed=5)
    mask = np.array(sparse.routing(to_mx(q), to_mx(k), tau=3.0))
    ids = np.arange(mask.shape[1])
    far = np.abs(ids[:, None] - ids[None, :]) > 1
    assert (~mask[0, :, :, 0] & far).sum() > 0.5 * far.sum()
    got = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), tau=3.0))
    assert rel_l2(got, dense(q, k, v, D ** -0.5)) > 1e-2


def test_batches_and_heads_are_independent():
    q, k, v = inputs(700, heads=2, batch=2, seed=9)
    whole = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), tau=1.0))
    for b in range(2):
        for h in range(2):
            one = to_np(sparse.sol_attn_reference(*(to_mx(x[b:b + 1, :, h:h + 1]) for x in (q, k, v)), tau=1.0))
            # equal up to one bf16 step: MLX's matmuls sum in a different order at another batch shape
            np.testing.assert_allclose(one[0, :, 0], whole[b, :, h], rtol=2 ** -7, atol=1e-6)


@pytest.mark.parametrize("tokens,kw", [
    (1000, {"tau": 1.0}),
    (1000, {"tau": 3.0}),
    (777, {"tau": 1.0, "sink_start": 63, "sink_tokens": 2, "scale": 0.06}),
    (2049, {"tau": 1.0, "sink_start": 0, "sink_tokens": 300}),
    (65, {"tau": 0.5}),
    (1000, {"tau": -1000.0}),
])
@pytest.mark.parametrize("budget", [2 << 30, 1 << 20])  # one chunk, and many small chunks
def test_gathered_matches_the_reference(tokens, kw, budget):
    q, k, v = inputs(tokens, batch=2 if tokens == 777 else 1, seed=tokens + 1)
    want = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), **kw))
    got = to_np(sparse.sol_attn_gathered(to_mx(q), to_mx(k), to_mx(v), budget_bytes=budget, **kw))
    assert got.shape == want.shape
    assert rel_l2(got, want) < 6e-3, rel_l2(got, want)  # bf16 attention and the bf16-rounded log-length weights
    assert np.abs(got - want).max() < 4e-2


def test_gathered_ragged_tail_weight_error_is_bounded_and_the_fused_kernel_has_none():
    """A 59-row last block, mostly approximated: the gathered path's bf16 log-length weight (log 59 = 4.0775 rounds to
    4.0625, 1.5% less weight) moves the output beyond the 6e-3 the full-block cases meet; the docstring bounds it at
    1.6% per summary token. The fused kernel weighs exactly."""
    from h3mlx import sparse_metal

    q, k, v = inputs(64 * 10 + 59, heads=2, seed=99)
    kw = {"tau": 3.0}
    want = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), **kw))
    gathered = to_np(sparse.sol_attn_gathered(to_mx(q), to_mx(k), to_mx(v), **kw))
    fused = to_np(sparse_metal.sol_attn_fused(to_mx(q), to_mx(k), to_mx(v), **kw))
    assert rel_l2(gathered, want) < 2e-2
    assert rel_l2(fused, want) < 5e-4


def test_gathered_chunks_hold_at_least_one_item():
    q, k, v = (to_mx(x) for x in inputs(300, heads=1, seed=5))
    st: dict = {}
    out = sparse.sol_attn_gathered(q, k, v, tau=-1000.0, budget_bytes=1, stats=st)
    assert st["chunks"] == st["items"] == 5  # one item per chunk, whatever the budget
    assert rel_l2(to_np(out), to_np(sparse.sol_attn_reference(q, k, v, tau=-1000.0))) < 6e-3


def test_gathered_with_a_pinned_mask_uses_exactly_that_mask():
    q, k, v = inputs(1000, seed=21)
    rng = np.random.default_rng(0)
    nt = 16
    mask = rng.random((1, nt, nt, 2)) < 0.3
    mask |= (np.abs(np.arange(nt)[:, None] - np.arange(nt)[None, :]) <= 1)[None, :, :, None]
    m = mx.array(mask)
    want = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), exact=m))
    got = to_np(sparse.sol_attn_gathered(to_mx(q), to_mx(k), to_mx(v), exact=m, budget_bytes=1 << 20))
    assert rel_l2(got, want) < 6e-3


# --- the real kernel, when fixtures from a GPU are present -----------------------------------------------------------

FIXTURES = os.environ.get("H3MLX_SOL_ATTN_FIXTURES")
ALLOW_DRY_RUN = False  # only test_sol_attn_fixtures_dry sets it: a dry-run archive is not NVIDIA's kernel
needs_fixtures = pytest.mark.skipif(not FIXTURES, reason="set H3MLX_SOL_ATTN_FIXTURES to a scripts/sol_attn_fixtures.py file")


def load_fixtures():
    z = np.load(FIXTURES)
    meta = json.loads(z["meta.json"].tobytes())
    assert ALLOW_DRY_RUN or not meta.get("dry_run"), "a dry-run archive (stand-in kernel), not NVIDIA's"
    return z, meta


def bf16(bits: np.ndarray) -> mx.array:
    return mx.array(bits.view(np.uint16)).view(mx.bfloat16)


@needs_fixtures
def test_fixtures_are_complete():
    _, meta = load_fixtures()
    assert meta["complete"] and not meta["problems"]


@needs_fixtures
def test_summaries_thresholds_and_scores_match_the_kernel():
    z, meta = load_fixtures()
    prep_path = meta["triton_forward_preprocessing"]
    for case in meta["cases"]:
        name, blocks, scale = case["name"], case["blocks"], case["scale"]
        q, k, v = (bf16(z[f"{name}/{x}"]) for x in "qkv")
        kc, vc = sparse.summarize_kv(k, v)
        for p in case["prepare"]:
            if p.get("path") != prep_path or "error" in p:
                continue
            tag = p["tag"]
            # `_reduce_kv_kernel` calls tl.sum on bf16 values, which reduces in bf16; this
            # port sums in float32. So the summaries may sit a few bf16 steps apart: bounded here, reported if not equal
            for field, ours in (("kc", kc), ("vc", vc)):
                theirs = to_np(bf16(z[f"{tag}/{field}"])[:, :blocks])
                mine = to_np(ours)
                np.testing.assert_allclose(mine, theirs, rtol=2 ** -5, atol=2 ** -5 * np.abs(theirs).max(),
                                           err_msg=f"{tag}/{field}")
            # the threshold formula on the kernel's own summaries, so the summation question above can't leak in
            their_kc = bf16(z[f"{tag}/kc"])[:, :blocks]
            fn = sparse.threshold_fn(p["thresh_type"])
            got = to_np(fn(q, their_kc, scale=scale, tau=p["tau"]))
            np.testing.assert_allclose(got, z[f"{tag}/threshold"][:, :blocks], rtol=1e-4, atol=1e-4, err_msg=tag)
        their_kc = bf16(z[f"{name}/prepare/{prep_path}/diag/tau0/kc"])[:, :blocks]  # what the scores were made from
        np.testing.assert_allclose(to_np(sparse.route_scores(q, their_kc, scale=scale)), z[f"{name}/score"],
                                   rtol=1e-4, atol=1e-4, err_msg=name)


@needs_fixtures
def test_routing_and_outputs_match_the_kernel():
    """Per run, the kernel's routing rebuilt from the fixture's own scores and thresholds (mean + tau * std, from its
    tau 0 and tau 1 thresholds): ours must agree on every pair decided by more than MARGIN, and the reference, run
    on that same mask, must match the kernel's output on every query block with no pair inside the margin (where the
    two float32 sums may round either way, and one flipped block moves the output by tens of percent)."""
    from h3mlx import sparse_metal

    MARGIN = 1e-3
    z, meta = load_fixtures()
    prep = meta["triton_forward_preprocessing"]
    compared = 0
    for case in meta["cases"]:
        name, scale, t, nt = case["name"], case["scale"], case["tokens"], case["blocks"]
        q, k, v = (bf16(z[f"{name}/{x}"]) for x in "qkv")
        score = z[f"{name}/score"]  # (B, NQ, NK, H)
        ids = np.arange(nt)
        band = (np.abs(ids[:, None] - ids[None, :]) <= 1)[None, :, :, None]
        for run in case["runs"]:
            if "error" in run or run["backend"] != "triton":
                continue
            tag = f"{name}/prepare/{prep}/{run['thresh_type']}"
            mean = z[f"{tag}/tau0/threshold"][:, :nt]
            thr = mean + run["tau"] * (z[f"{tag}/tau1/threshold"][:, :nt] - mean)  # (B, NQ, H)
            s0, s1 = run["sink_block_range"]  # as `interface._sink_block_range` gave it on the GPU
            assert sparse.sink_block_range(t, run["sink_start"], run["sink_tokens"]) == (s0, s1), run["tag"]
            sink = ((ids >= s0) & (ids < s1))[None, None, :, None]
            forced = band | sink
            kernel_route = (score > thr[:, :, None, :]) | forced
            near = (np.abs(score - thr[:, :, None, :]) <= MARGIN) & ~forced
            ours = np.array(sparse.routing(q, k, scale=scale, tau=run["tau"], thresh_type=run["thresh_type"],
                                           sink_tokens=run["sink_tokens"], sink_start=run["sink_start"]))
            disagree = (ours != kernel_route) & ~near
            assert not disagree.any(), (run["tag"], int(disagree.sum()))
            want = to_np(bf16(z[run["tag"] + "/out"]))
            clean_blocks = ~near.any(axis=2)  # (B, NQ, H): query blocks with no pair inside the margin
            assert clean_blocks.mean() > 0.5, (run["tag"], clean_blocks.mean())
            shared = mx.array(kernel_route)
            for label, fn, bound in (
                ("reference", sparse.sol_attn_reference, 4e-3),
                ("fused", sparse_metal.sol_attn_fused, 4e-3),
                ("gathered", sparse.sol_attn_gathered, 2e-2),  # bf16 log-length weights, documented
            ):
                got = to_np(fn(q, k, v, scale=scale, exact=shared))
                for b in range(want.shape[0]):  # per query block, so one bad block (the ragged tail) can't hide
                    for qb in range(nt):
                        rows = slice(qb * 64, min(t, qb * 64 + 64))
                        for h in range(want.shape[2]):
                            if not clean_blocks[b, qb, h]:
                                continue
                            err = rel_l2(got[b, rows, h], want[b, rows, h])
                            assert err < 4 * bound, (run["tag"], label, b, qb, h, err)
                clean_rows = np.repeat(clean_blocks, 64, axis=1)[:, :t]
                err = rel_l2(got[clean_rows], want[clean_rows])
                assert err < bound, (run["tag"], label, err)
            compared += 1
    assert compared > 0


def test_an_unknown_threshold_type_is_refused():
    q, k, v = (to_mx(x) for x in inputs(128, seed=1))
    for fn in (sparse.routing, sparse.sol_attn_reference, sparse.sol_attn_gathered):
        with pytest.raises(ValueError, match="thresh_type"):
            fn(q, k, v, thresh_type="diagonal") if fn is not sparse.routing else fn(q, k, thresh_type="diagonal")
    with pytest.raises(ValueError, match="thresh_type"):
        sparse.H3SparseAttention(thresh_type="typo")


# --- NVIDIA's H3 policy ----------------------------------------------------------------------------------------------


def test_target_video_start_is_the_last_contiguous_video_run():
    assert sparse.target_video_start(np.array([5, 6, 7, 20, 21, 22, 23]), 24) == 20
    assert sparse.target_video_start(np.array([10, 11, 12]), 13) == 10
    assert sparse.target_video_start(np.array([], dtype=np.int64), 30) == 30


class _Layout:
    def __init__(self, seq, video_indices, text_indices, num_condition_video_rows=None):
        self.token_tags = np.zeros(seq, dtype=np.int64)
        self.video_indices = np.asarray(video_indices)
        self.text_indices = np.asarray(text_indices)
        target = sparse.target_video_start(self.video_indices, seq)  # contiguous test layouts: the same row
        self.num_condition_video_rows = (int((self.video_indices < target).sum())
                                         if num_condition_video_rows is None else num_condition_video_rows)


def test_the_prefix_comes_from_the_layout_even_without_generated_audio():
    """With no generated audio the generated video directly follows the reference rows, so NVIDIA's last-contiguous-run
    rule would put the prefix at the reference rows' start; the layout knows where the generated video starts."""
    from h3mlx.packing import Ref, build_ref2va_packed_sequence

    lay = build_ref2va_packed_sequence(np.ones(5), [Ref("image")], [(1, 4, 4)], [], 2, 4, 4, 0, (1, 2, 2))
    vi = np.asarray(lay.video_indices)
    first_generated = int(vi[lay.num_condition_video_rows])
    assert first_generated == 5 + lay.num_condition_video_rows  # text, then the reference's rows, then generated
    assert sparse.generated_video_start(lay) == first_generated
    assert sparse.target_video_start(vi, len(lay.token_tags)) == 5  # NVIDIA's rule: the reference rows' start
    pol = sparse.H3SparseAttention()
    pol.begin_call(2, 8, lay)
    assert pol.prefix == first_generated and pol.sink == (0, first_generated)
    with_audio = build_ref2va_packed_sequence(np.ones(5), [Ref("image")], [(1, 4, 4)], [], 2, 4, 4, 3, (1, 2, 2))
    assert sparse.generated_video_start(with_audio) == sparse.target_video_start(with_audio.video_indices,
                                                                                 len(with_audio.token_tags))


def test_no_sink_is_hyperflows_recipe():
    """sink_mode="none": every row sparse past the dense calls and blocks, no dense prefix rows."""
    seq = 700
    layout = _Layout(seq, np.r_[200:seq], np.arange(50))
    pol = sparse.H3SparseAttention(tau=1.0, dense_steps=0, dense_layers=0, sink_mode="none")
    q, k, v = (to_mx(x) for x in inputs(seq, heads=2, seed=43))
    out = to_np(pol.begin_call(0, 8, layout)(0)(q, k, v))
    assert pol.sink == (0, 0)
    assert rel_l2(out, to_np(sparse.sol_attn_reference(q, k, v, tau=1.0))) < 5e-4


@pytest.mark.parametrize("kernel", ["fused", "gathered"])
def test_policy_keeps_dense_steps_and_layers_and_recomputes_the_prefix_densely(kernel):
    from h3mlx import ops

    seq, prefix = 1000, 300  # text 0-99, references 100-249, audio 250-299, generated video 300-999
    layout = _Layout(seq, np.r_[100:250, prefix:seq], np.arange(100))
    pol = sparse.H3SparseAttention(tau=1.0, dense_steps=2, dense_layers=2, kernel=kernel)
    for step in range(2):
        attend_for = pol.begin_call(step, 8, layout)
        assert all(attend_for(i) is ops.attention for i in range(5))
    attend_for = pol.begin_call(2, 8, layout)
    assert attend_for(0) is ops.attention and attend_for(1) is ops.attention
    q, k, v = (to_mx(x) for x in inputs(seq, heads=2, seed=31, head_dim=128))
    out = to_np(attend_for(2)(q, k, v))
    dense_all = to_np(ops.attention(q, k, v))
    np.testing.assert_array_equal(out[:, :prefix], dense_all[:, :prefix])  # the prefix rows: dense attention
    want = to_np(sparse.sol_attn_reference(q, k, v, tau=1.0, sink_start=0, sink_tokens=prefix))
    assert rel_l2(out[:, prefix:], want[:, prefix:]) < 6e-3  # the rest: Sol-Attn with the prefix as the sink
    st = pol.stats()
    assert st["sparse_calls"] == 1 and st["calls"][-1]["prefix_rows"] == prefix and st["calls"][-1]["density"]


@pytest.mark.parametrize("kernel", ["fused", "gathered"])
def test_policy_fully_routed_equals_dense_attention(kernel):
    from h3mlx import ops

    seq = 700
    layout = _Layout(seq, np.r_[200:seq], np.arange(50))
    pol = sparse.H3SparseAttention(tau=-1000.0, dense_steps=0, dense_layers=0, kernel=kernel)
    q, k, v = (to_mx(x) for x in inputs(seq, heads=2, seed=41))
    out = to_np(pol.begin_call(0, 8, layout)(0)(q, k, v))
    assert rel_l2(out, to_np(ops.attention(q, k, v))) < 4e-3


def test_dit_forward_attend_for_reaches_every_block_and_only_the_blocks():
    """`attend_for` returning `attention` reproduces the default forward bit for bit; a counting wrapper sees one call
    per transformer block, none from the token refiner."""
    from conftest import state_mx
    from conftest import to_mx as t2m
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from test_dit_tiny import TINY, packed_layout

    from h3mlx import ops

    torch.manual_seed(0)
    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    lay = packed_layout()
    video, audio, text = torch.randn(1, 12, 16), torch.randn(1, 7, 6), torch.randn(1, 5, 20)
    args = (state_mx(model), dict(model.config), t2m(video), t2m(audio), t2m(text))
    kw = {k: t2m(x) for k, x in lay.items()}
    base = ops.dit_forward(*args, **kw)
    seen = []

    def attend_for(i):
        def attend(q, k, v, mask=None):
            seen.append(i)
            return ops.attention(q, k, v, mask)
        return attend

    got = ops.dit_forward(*args, **kw, attend_for=attend_for)
    for a, b in zip(base, got):
        np.testing.assert_array_equal(np.array(a), np.array(b))
    assert seen == list(range(TINY["num_layers"]))


def test_text_sink_recomputes_the_text_rows_and_refuses_scattered_text():
    from h3mlx import ops

    seq = 700
    layout = _Layout(seq, np.r_[200:seq], np.arange(40, 120))  # text at rows 40-119, not at the start
    pol = sparse.H3SparseAttention(tau=1.0, dense_steps=0, dense_layers=0, sink_mode="text")
    attend = pol.begin_call(0, 8, layout)(0)
    assert pol.sink == (40, 80)
    q, k, v = (to_mx(x) for x in inputs(seq, heads=2, seed=47))
    out = to_np(attend(q, k, v))
    np.testing.assert_array_equal(out[:, 40:120], to_np(ops.attention(q[:, 40:120], k, v)))  # lo > 0, recomputed
    want = to_np(sparse.sol_attn_reference(q, k, v, tau=1.0, sink_start=40, sink_tokens=80))
    assert rel_l2(np.delete(out, np.s_[40:120], axis=1), np.delete(want, np.s_[40:120], axis=1)) < 5e-4
    scattered = _Layout(seq, np.r_[200:seq], np.r_[0:10, 50:60])
    with pytest.raises(ValueError, match="contiguous"):
        sparse.H3SparseAttention(sink_mode="text").begin_call(0, 8, scattered)


def test_a_masked_call_falls_back_to_dense_and_an_early_call_is_refused():
    from h3mlx import ops

    pol = sparse.H3SparseAttention(dense_steps=0, dense_layers=0)
    q, k, v = (to_mx(x) for x in inputs(256, heads=2, seed=49))
    with pytest.raises(RuntimeError, match="begin_call"):
        pol._sparse(q, k, v)
    attend = pol.begin_call(0, 8, _Layout(256, np.r_[64:256], np.arange(10)))(0)
    mask = mx.ones((1, 2, 256, 256), dtype=mx.bool_)
    np.testing.assert_array_equal(to_np(attend(q, k, v, mask)), to_np(ops.attention(q, k, v, mask)))
    assert pol.sparse_calls == 0


@pytest.mark.parametrize("kernel", ["fused", "gathered"])
def test_skipping_query_blocks_with_two_batches(kernel):
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(700, heads=2, batch=2, seed=51))
    if kernel == "fused":
        full = to_np(sparse_metal.sol_attn_fused(q, k, v, tau=1.0))
        part = to_np(sparse_metal.sol_attn_fused(q, k, v, tau=1.0, first_query_row=192))
    else:
        full = to_np(sparse.sol_attn_gathered(q, k, v, tau=1.0))
        part = to_np(sparse.sol_attn_gathered(q, k, v, tau=1.0, first_query_block=3))
    assert (part[:, :192] == 0).all()
    np.testing.assert_allclose(part[:, 192:], full[:, 192:], rtol=2 ** -7, atol=1e-6)


def test_ragged_last_block_rows_on_their_own():
    """The last 1 of 2,049 rows is invisible to a whole-tensor error; checked alone, for every path."""
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(2049, heads=2, seed=53))
    want = to_np(sparse.sol_attn_reference(q, k, v, tau=1.0))[:, 2048:]
    assert rel_l2(to_np(sparse_metal.sol_attn_fused(q, k, v, tau=1.0))[:, 2048:], want) < 5e-3
    assert rel_l2(to_np(sparse.sol_attn_gathered(q, k, v, tau=1.0))[:, 2048:], want) < 2e-2
    t_out, _ = T.forward(*(x for x in inputs(2049, heads=2, seed=53)), tau=1.0)
    assert rel_l2(t_out.float().numpy()[:, 2048:], want) < 1e-2


def test_denoise_with_an_all_dense_policy_is_the_dense_denoise_bit_for_bit():
    from conftest import state_mx
    from conftest import to_mx as t2m
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from test_denoise import tiny_layout
    from test_dit_tiny import TINY

    from h3mlx.denoise import Schedules, denoise

    torch.manual_seed(7)
    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    lay = tiny_layout()
    video, audio = torch.randn(len(lay.video_indices), 16), torch.randn(len(lay.audio_indices), 6)
    text = torch.randn(1, len(lay.text_indices), 20)
    args = (state_mx(model), dict(model.config), lay, t2m(text), t2m(video), t2m(audio), Schedules.make(4))
    base = denoise(*args)
    pol = sparse.H3SparseAttention(dense_steps=99)
    got = denoise(*args, attention=pol)
    for a, b in zip(base, got):
        np.testing.assert_array_equal(np.array(a), np.array(b))
    assert pol.sparse_calls == 0 and [c["step"] for c in pol.calls] == [0, 1, 2]


def test_fused_refuses_mismatched_shapes_and_reports_no_density_without_rows():
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(128, heads=1, seed=55, head_dim=128))
    with pytest.raises(ValueError, match="share"):
        sparse_metal.sol_attn_fused(q, k[:, :64], v)
    st: dict = {}
    out = to_np(sparse_metal.sol_attn_fused(q, k, v, first_query_row=128, stats=st))
    assert (out == 0).all() and st["density"] is None  # every row skipped: nothing to report, not NaN


def test_shapes_and_sinks_are_checked_before_any_kernel():
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(128, heads=1, seed=57, head_dim=128))
    for fn in (sparse_metal.sol_attn_fused, sparse.sol_attn_gathered, sparse.sol_attn_reference):
        with pytest.raises(ValueError, match="exact must have shape"):
            fn(q, k, v, exact=mx.ones((1, 2, 3, 1), dtype=mx.bool_))
    for fn in (sparse_metal.sol_attn_fused, sparse.sol_attn_gathered):
        with pytest.raises(ValueError, match="share"):
            fn(q, k[:, :16], v[:, :16])
    with pytest.raises(TypeError, match="sink_start"):
        sparse.sink_block_range(128, 63.5, 1)
    with pytest.raises(TypeError, match="sink_tokens"):
        sparse.sink_block_range(128, 0, 1.0)


@pytest.mark.parametrize("sink_mode", ["prefix", "text"])
def test_no_generated_video_runs_dense_like_nvidia(sink_mode):
    """NVIDIA's `_declined` runs dense unless 0 < video_start < T, whatever the sink; so do NVIDIA's two policies here."""
    from h3mlx import ops

    seq = 128
    layout = _Layout(seq, np.arange(0), np.arange(20), num_condition_video_rows=0)
    pol = sparse.H3SparseAttention(dense_steps=0, dense_layers=0, sink_mode=sink_mode)
    attend = pol.begin_call(0, 8, layout)(0)
    q, k, v = (to_mx(x) for x in inputs(seq, heads=1, seed=59, head_dim=128))
    np.testing.assert_array_equal(to_np(attend(q, k, v)), to_np(ops.attention(q, k, v)))
    assert pol.prefix == seq and pol.sparse_calls == 0 and pol.dense_calls == 1


def test_hyperflows_recipe_has_no_layout_check():
    """HyperFlow's processor goes sparse on step and block alone, so `sink_mode="none"` does too, even with no video."""
    seq = 128
    layout = _Layout(seq, np.arange(0), np.arange(20), num_condition_video_rows=0)
    pol = sparse.H3SparseAttention(dense_steps=0, dense_layers=0, sink_mode="none")
    q, k, v = (to_mx(x) for x in inputs(seq, heads=1, seed=59, head_dim=128))
    pol.begin_call(0, 8, layout)(0)(q, k, v)
    assert pol.sparse_calls == 1


def test_negative_skips_and_duplicate_text_rows_are_refused():
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(128, heads=1, seed=61, head_dim=128))
    with pytest.raises(ValueError, match="first_query_row"):
        sparse_metal.sol_attn_fused(q, k, v, first_query_row=-1)
    with pytest.raises(ValueError, match="first_query_block"):
        sparse.sol_attn_gathered(q, k, v, first_query_block=-1)
    dup = _Layout(128, np.r_[64:128], np.array([0, 0, 2]))
    with pytest.raises(ValueError, match="contiguous"):
        sparse.H3SparseAttention(sink_mode="text").begin_call(0, 8, dup)


def test_a_routing_mask_must_be_bool():
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(128, heads=1, seed=63, head_dim=128))
    for bad in (mx.full((1, 2, 2, 1), 2, dtype=mx.int32), mx.full((1, 2, 2, 1), 0.5, dtype=mx.float32)):
        for fn in (sparse_metal.sol_attn_fused, sparse.sol_attn_gathered, sparse.sol_attn_reference):
            with pytest.raises(TypeError, match="bool"):
                fn(q, k, v, exact=bad)
    st: dict = {}
    sparse.sol_attn_gathered(q, k, v, first_query_block=2, stats=st)  # every block skipped
    assert st["density"] is None and st["items"] == 0


@pytest.mark.parametrize("tokens,first,want_none", [(32, 32, True), (96, 96, True), (97, 96, False), (128, 128, True)])
def test_fused_density_is_none_only_when_no_row_is_computed(tokens, first, want_none):
    """With T inside a 64-row routing block, skipping every 32-row tile still left that block in the slice."""
    from h3mlx import sparse_metal

    q, k, v = (to_mx(x) for x in inputs(tokens, heads=1, seed=65, head_dim=128))
    st: dict = {}
    sparse_metal.sol_attn_fused(q, k, v, first_query_row=first, stats=st)
    assert (st["density"] is None) == want_none, st
