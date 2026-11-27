"""The fused Sol-Attn Metal kernel (`h3mlx.sparse_metal`) against the float32 reference (`h3mlx.sparse`), which is
itself tested against a transcription of NVIDIA's Triton kernel and (with fixtures) the kernel's own outputs."""

import numpy as np
import pytest
import mlx.core as mx

from h3mlx import ops, sparse, sparse_metal

from test_sparse import inputs, rel_l2, to_mx, to_np


@pytest.mark.parametrize("tokens,batch,kw", [
    (256, 1, {"tau": 1.0}),
    (1000, 1, {"tau": 1.0}),
    (1000, 1, {"tau": 3.0}),  # most far blocks approximated
    (1000, 1, {"tau": 0.0}),
    (777, 2, {"tau": 1.0, "sink_start": 63, "sink_tokens": 2, "scale": 0.06}),
    (2049, 1, {"tau": 1.0, "sink_start": 0, "sink_tokens": 300}),
    (1000, 1, {"tau": 1.0, "sink_tokens": 142}),
    (65, 1, {"tau": 0.5}),
    (127, 1, {"tau": 1.0}),  # a 63-row tail
    (31, 1, {"tau": 1.0}),  # fewer rows than one query tile
    (1000, 1, {"tau": 1.0, "thresh_type": "exact"}),
])
def test_fused_matches_the_reference(tokens, batch, kw):
    q, k, v = inputs(tokens, batch=batch, seed=tokens + 7)
    want = to_np(sparse.sol_attn_reference(to_mx(q), to_mx(k), to_mx(v), **kw))
    got = to_np(sparse_metal.sol_attn_fused(to_mx(q), to_mx(k), to_mx(v), **kw))
    assert np.isfinite(got).all()
    assert rel_l2(got, want) < 5e-4, rel_l2(got, want)  # float32 tiles both sides: bf16 output rounding only
    np.testing.assert_allclose(got, want, rtol=2 ** -7, atol=2e-3)


def test_fused_fully_routed_is_dense_attention():
    q, k, v = (to_mx(x) for x in inputs(1000, batch=2, seed=3))
    got = to_np(sparse_metal.sol_attn_fused(q, k, v, tau=-1000.0))
    assert rel_l2(got, to_np(ops.attention(q, k, v))) < 2e-3


def test_fused_follows_a_pinned_mask_including_an_empty_group():
    """A mask where whole groups of 16 blocks are exact (nothing approximated there) and rows where only the band is
    exact: both kinds of key block, and the all-masked summary group, take their own path."""
    q, k, v = (to_mx(x) for x in inputs(2049, heads=2, seed=11))
    nt = 33
    m = np.zeros((1, nt, nt, 2), dtype=bool)
    m |= (np.abs(np.arange(nt)[:, None] - np.arange(nt)[None, :]) <= 1)[None, :, :, None]
    m[0, :8, :16, 0] = True  # query blocks 0-7, head 0: the first summary group entirely exact
    m[0, 20, :, 1] = True  # one query block fully dense
    mm = mx.array(m)
    want = to_np(sparse.sol_attn_reference(q, k, v, exact=mm))
    got = to_np(sparse_metal.sol_attn_fused(q, k, v, exact=mm))
    assert rel_l2(got, want) < 5e-4


def test_fused_skips_rows_before_first_query_row():
    q, k, v = (to_mx(x) for x in inputs(700, heads=2, seed=13))
    full = to_np(sparse_metal.sol_attn_fused(q, k, v, tau=1.0))
    part = to_np(sparse_metal.sol_attn_fused(q, k, v, tau=1.0, first_query_row=200))
    assert (part[:, :192] == 0).all()  # whole 32-row tiles before row 200 are skipped
    np.testing.assert_array_equal(part[:, 192:], full[:, 192:])


def test_fused_refuses_what_it_cannot_run():
    q = mx.zeros((1, 64, 1, 64), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="head dimension"):
        sparse_metal.sol_attn_fused(q, q, q)
    q = mx.zeros((1, 64, 1, 128), dtype=mx.float32)
    with pytest.raises(TypeError, match="bf16"):
        sparse_metal.sol_attn_fused(q, q, q)
