"""PDD (`h3mlx.pdd`) against the inference module PAI ships beside its weights (`minimax_h3_pdd.py`, Hugging Face
alibaba-pai/MiniMax-H3-Acc-LoRAs at 335001fb), run on a tiny diffusers transformer: the grid and the plans bit for bit,
the fused heads, one forward with their LoRA and parallel heads injected, and a whole denoise loop driven by their own
forward hook. Their module is a release fixture (scripts/fetch_test_fixtures.py); without it those tests are skipped.
The file checks need no fixture."""

import importlib.util
import json

import mlx.core as mx
import numpy as np
import pytest
import torch
from conftest import FIXTURES, assert_close, state_mx, to_mx

from h3mlx import ops, pdd
from h3mlx.denoise import Schedules, denoise

PAI = FIXTURES / "pai" / "minimax_h3_pdd.py"
needs_pai = pytest.mark.skipif(not PAI.exists(), reason="run scripts/fetch_test_fixtures.py for PAI's module")
TARGETS = "to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear"


def pai_module():
    spec = importlib.util.spec_from_file_location("pai_minimax_h3_pdd", PAI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_pai
@pytest.mark.parametrize("shift,n", [(12.0, 32), (3.0, 32), (12.0, 8), (5.0, 7)])
def test_time_grid_is_upstreams_bit_for_bit(shift, n):
    want = pai_module().pdd_time_grid(shift, n).numpy()
    np.testing.assert_array_equal(pdd.time_grid(shift, n), want)


@needs_pai
@pytest.mark.parametrize("start,block", [(0, 4), (12, 4), (28, 4), (6, 2)])
def test_sampling_plan_is_upstreams_bit_for_bit(start, block):
    m = pai_module()
    steps = m.pdd_time_grid(12.0, 32).diff()
    want = m.pdd_sampling_plan(steps, start, block).float().numpy()
    got = pdd.sampling_plan(np.diff(pdd.time_grid(12.0, 32)), start, block).astype(np.float32)
    np.testing.assert_array_equal(got, want)


@needs_pai
def test_fused_head_is_upstreams():
    m = pai_module()
    torch.manual_seed(0)
    base = torch.nn.Linear(24, 10)
    head = m.MiniMaxH3ParallelHead(base, 8)
    with torch.no_grad():
        head.weight.normal_()
        head.bias.normal_()
    plan = m.pdd_sampling_plan(m.pdd_time_grid(12.0, 8).diff(), 4, 2).float()
    head.set_plan(plan)
    x = torch.randn(5, 24)
    want = head(x).detach().numpy()
    w, b = pdd.fuse_head(plan.double().numpy(), to_mx(head.weight.detach()), to_mx(head.bias.detach()))
    got = np.array(ops.linear(to_mx(x), w, b))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def tiny_with_pdd(n_steps=8, block=2, rank=4, alpha=8.0):
    """A tiny diffusers transformer, its plain state, and the same model with PAI's LoRA and parallel heads injected
    and randomised (lora_up non-zero, so the adapters count), plus the tensors a PDD file would hold for it."""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from test_dit_tiny import TINY

    m = pai_module()
    torch.manual_seed(7)
    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name and prm.ndim == 1:
                prm.normal_()
    plain = state_mx(model)
    count = m.add_lora(model, TARGETS.split(","), rank, alpha)
    m.attach_parallel_decoder(model, n_steps)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if name.endswith(("lora_up", "lora_down")) or name.startswith(("proj_out.", "audio_proj_out.")):
                prm.normal_(0, 0.05)
    file_tensors = {k: to_mx(v.detach()) for k, v in model.state_dict().items()
                    if k.endswith(("lora_up", "lora_down")) or k.split(".")[0] in pdd.HEADS}
    meta = pdd.PDDMeta(n_steps, block, rank, alpha, tuple(TARGETS.split(",")))
    return m, model, plain, file_tensors, meta, count


@needs_pai
def test_every_upstream_target_is_a_wired_linear_here():
    _, _, plain, tensors, meta, count = tiny_with_pdd()
    from test_dit_tiny import TINY

    modules, heads = pdd.plan_from_keys(tensors, meta)
    assert len(modules) == count and heads == ["audio_proj_out", "proj_out"]
    assert any(k.startswith("token_refiner.") for k in modules) and any("adaln_proj" in k for k in modules)
    pdd.attach(plain, dict(TINY), tensors, meta)  # raises on any unwired or misfit module


@needs_pai
@pytest.mark.parametrize("call", [0, 3])
def test_one_forward_with_pais_lora_and_heads(call):
    from test_dit_tiny import TINY, packed_layout

    m, model, plain, tensors, meta, _ = tiny_with_pdd()
    lay = packed_layout()
    video, audio, text = torch.randn(1, 12, 16), torch.randn(1, 7, 6), torch.randn(1, 5, 20)
    vsteps, asteps = m.pdd_time_grid(12.0, 8).diff(), m.pdd_time_grid(3.0, 8).diff()
    m.set_parallel_plan(model, m.pdd_sampling_plan(vsteps, call * 2, 2).float(),
                        m.pdd_sampling_plan(asteps, call * 2, 2).float())
    with torch.no_grad():
        want = model(video, audio, text, **lay, return_dict=False)
    params = pdd.attach(plain, dict(TINY), tensors, meta)
    pdd.Heads(meta, 12.0, 3.0).begin_call(call, params)
    got = ops.dit_forward(params, dict(TINY), to_mx(video), to_mx(audio), to_mx(text),
                          **{k: to_mx(v) for k, v in lay.items()})
    assert_close(got[0], want[0], atol=2e-4, rtol=2e-4, what="video velocity")
    assert_close(got[1], want[1], atol=2e-4, rtol=2e-4, what="audio velocity")
    plain_out = ops.dit_forward(plain, dict(TINY), to_mx(video), to_mx(audio), to_mx(text),
                                **{k: to_mx(v) for k, v in lay.items()})
    assert float(mx.abs(plain_out[0] - got[0]).max()) > 1e-2  # the adapter and heads change the output


@needs_pai
def test_a_whole_denoise_loop_driven_by_pais_hook():
    """Their `_PDDStepArm` re-arms the heads after each forward; the torch loop is test_denoise's, with
    `num_inference_steps = nfe + 1` as their predict script calls the pipeline."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
    from test_denoise import tiny_layout
    from test_dit_tiny import TINY

    m, model, plain, tensors, meta, _ = tiny_with_pdd()
    arm = m._PDDStepArm(model, m.pdd_time_grid(12.0, 8).diff(), m.pdd_time_grid(3.0, 8).diff(), 2, meta.nfe)
    model.register_forward_hook(arm)
    lay = tiny_layout()
    n_v, n_a, n_t = len(lay.video_indices), len(lay.audio_indices), len(lay.text_indices)
    torch.manual_seed(3)
    video, audio, text = torch.randn(n_v, 16), torch.randn(n_a, 6), torch.randn(1, n_t, 20)
    vs, as_ = MiniMaxH3Scheduler(shift=12.0), MiniMaxH3Scheduler(shift=3.0)
    vs.set_timesteps(meta.nfe + 1)
    as_.set_timesteps(meta.nfe + 1)
    v, a = video.clone(), audio.clone()
    ncv, nca = lay.num_condition_video_rows, lay.num_condition_audio_rows
    t_lay = {k: torch.from_numpy(getattr(lay, k)) for k in ("token_tags", "video_indices", "audio_indices",
                                                              "text_indices")}
    t_lay["position_ids"] = torch.from_numpy(lay.position_ids)
    with torch.no_grad():
        for i, (t, ta) in enumerate(zip(vs.timesteps, as_.timesteps)):
            uniq, inv = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                t_lay["video_indices"], t_lay["audio_indices"], ncv, nca, n_t, float(t), float(ta),
                max(float(t), 0.999), 1.0)
            vp, ap = model(v[None], a[None], text, uniq, inv, **t_lay, return_dict=False)
            v[ncv:] = vs.step(vp[0, ncv:].float(), t, v[ncv:], return_dict=False)[0]
            a[nca:] = as_.step(ap[0, nca:].float(), as_.timesteps[i], a[nca:], return_dict=False)[0]
    assert len(vs.timesteps) == meta.nfe
    params = pdd.attach(plain, dict(TINY), tensors, meta)
    heads = pdd.Heads(meta, 12.0, 3.0)
    got_v, got_a = denoise(params, dict(TINY), lay, to_mx(text), to_mx(video), to_mx(audio), meta.schedules(),
                           heads=heads)
    assert heads.calls == meta.nfe
    assert_close(got_v, v, atol=5e-4, rtol=5e-4, what="video rows after the PDD loop")
    assert_close(got_a, a, atol=5e-4, rtol=5e-4, what="audio rows after the PDD loop")


# --- the file, without PAI's module ------------------------------------------------------------------------------


def test_meta_from_the_released_metadata():
    meta = pdd.PDDMeta.from_metadata({"lora_alpha": "64.0", "pdd_block_size": "4", "pdd_num_steps": "32",
                                      "lora_rank": "64", "lora_targets": TARGETS})
    assert (meta.num_steps, meta.block_size, meta.nfe, meta.rank, meta.alpha) == (32, 4, 8, 64, 64.0)
    assert meta.targets == tuple(TARGETS.split(","))
    want = Schedules.make(9)
    got = meta.schedules()
    np.testing.assert_array_equal(got.video_sigmas, want.video_sigmas)
    np.testing.assert_array_equal(got.audio_sigmas, want.audio_sigmas)


@pytest.mark.parametrize("bad,match", [
    ({"pdd_num_steps": "30"}, "divisible"),
    ({"lora_rank": "0"}, "positive"),
    ({"pdd_block_size": None}, "lacks"),
])
def test_bad_metadata_is_refused(bad, match):
    meta = {"lora_alpha": "64.0", "pdd_block_size": "4", "pdd_num_steps": "32", "lora_rank": "64",
            "lora_targets": TARGETS}
    for k, v in bad.items():
        if v is None:
            meta.pop(k)
        else:
            meta[k] = v
    with pytest.raises(ValueError, match=match):
        pdd.PDDMeta.from_metadata(meta)


@pytest.mark.parametrize("keys,match", [
    (["transformer_blocks.0.attn.to_q.lora_down", "transformer_blocks.0.attn.to_q.lora_up", "pos_embed.weight"],
     "does not have"),
    (["transformer_blocks.0.attn.to_q.lora_down"], "only one of"),
    (["transformer_blocks.0.norm1.lora_down", "transformer_blocks.0.norm1.lora_up"], "does not have"),
])
def test_bad_keys_are_refused(keys, match):
    meta = pdd.PDDMeta(32, 4, 64, 64.0, tuple(TARGETS.split(",")))
    with pytest.raises(ValueError, match=match):
        pdd.plan_from_keys(keys, meta)


def test_a_call_past_the_last_block_is_refused():
    heads = pdd.Heads(pdd.PDDMeta(8, 2, 4, 4.0, ("to_q",)))
    with pytest.raises(ValueError, match="outside"):
        heads.begin_call(4, {})


def test_read_header_and_load_a_small_file(tmp_path):
    """A file shaped like PAI's for the tiny model: the header gives the meta without reading tensors; load
    attaches the LoRA and heads, and refuses a head of the wrong shape."""
    from test_dit_tiny import TINY

    hidden, rank, n = TINY["hidden_size"], 4, 8
    inner = TINY["num_attention_heads"] * TINY["attention_head_dim"]
    meta = {"lora_alpha": "4.0", "pdd_block_size": "2", "pdd_num_steps": str(n), "lora_rank": str(rank),
            "lora_targets": "to_q"}
    patch = TINY["in_channels"] * 4
    t = {"transformer_blocks.0.attn.to_q.lora_down": mx.zeros((rank, hidden)),
         "transformer_blocks.0.attn.to_q.lora_up": mx.zeros((inner, rank)),
         "proj_out.weight": mx.zeros((n, patch, hidden)), "proj_out.bias": mx.zeros((n, patch)),
         "audio_proj_out.weight": mx.zeros((n, TINY["audio_in_channels"], hidden)),
         "audio_proj_out.bias": mx.zeros((n, TINY["audio_in_channels"]))}
    path = tmp_path / "pdd.safetensors"
    mx.save_safetensors(str(path), t, metadata=meta)
    got_meta, shapes = pdd.read_header(path)
    assert got_meta.nfe == 4 and shapes["proj_out.weight"] == (n, patch, hidden)
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    plain = state_mx(MiniMaxH3Transformer3DModel(**TINY))
    params, m2, heads = pdd.load(path, plain, dict(TINY))
    assert "transformer_blocks.0.attn.to_q.lora_A.weight" in params and "proj_out.pdd_weight" in params
    assert "transformer_blocks.0.attn.to_q.lora_scaling" not in params  # alpha / rank = 1
    t["proj_out.weight"] = mx.zeros((n, patch + 1, hidden))
    mx.save_safetensors(str(path), t, metadata=meta)
    with pytest.raises(ValueError, match="proj_out.weight"):
        pdd.load(path, plain, dict(TINY))
    json.dumps(heads.meta.targets)


def _small(n=8, block=2, rank=4):
    """The tiny model's plain weights and a small PDD file's tensors and meta for it (one LoRA, both heads)."""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from test_dit_tiny import TINY

    hidden, inner = TINY["hidden_size"], TINY["num_attention_heads"] * TINY["attention_head_dim"]
    patch = TINY["in_channels"] * 4
    torch.manual_seed(5)
    plain = state_mx(MiniMaxH3Transformer3DModel(**TINY))
    rng = np.random.default_rng(1)
    r = lambda *shape: mx.array(rng.normal(0, 0.05, shape).astype(np.float32))  # noqa: E731
    t = {"transformer_blocks.0.attn.to_q.lora_down": r(rank, hidden),
         "transformer_blocks.0.attn.to_q.lora_up": r(inner, rank),
         "proj_out.weight": r(n, patch, hidden), "proj_out.bias": r(n, patch),
         "audio_proj_out.weight": r(n, TINY["audio_in_channels"], hidden),
         "audio_proj_out.bias": r(n, TINY["audio_in_channels"])}
    return plain, t, pdd.PDDMeta(n, block, rank, float(rank), ("to_q",))


def test_attach_refuses_weights_that_already_carry_an_adapter():
    from test_dit_tiny import TINY

    plain, t, meta = _small()
    once = pdd.attach(plain, dict(TINY), t, meta)
    with pytest.raises(ValueError, match="already carry"):
        pdd.attach(once, dict(TINY), t, meta)


def test_a_head_bias_without_its_weight_is_refused():
    _, t, meta = _small()
    del t["proj_out.weight"]
    with pytest.raises(ValueError, match="bias without its weight"):
        pdd.plan_from_keys(t, meta)


@pytest.mark.parametrize("key,value,match", [("lora_alpha", "nan", "lora_alpha"), ("lora_alpha", "0", "lora_alpha"),
                                             ("lora_targets", " , ", "names no module")])
def test_bad_alpha_and_empty_targets_are_refused(key, value, match):
    meta = {"lora_alpha": "64.0", "pdd_block_size": "4", "pdd_num_steps": "32", "lora_rank": "64",
            "lora_targets": TARGETS, key: value}
    with pytest.raises(ValueError, match=match):
        pdd.PDDMeta.from_metadata(meta)


def test_denoise_holds_the_heads_and_the_weights_together():
    """PDD weights without `heads` (the base heads would run), `heads` without PDD weights, and a schedule of another
    length are refused before any call; a run leaves the caller's weights as they were."""
    from test_denoise import tiny_layout
    from test_dit_tiny import TINY

    plain, t, meta = _small()
    params = pdd.attach(plain, dict(TINY), t, meta)
    lay = tiny_layout()
    rng = np.random.default_rng(2)
    text = mx.array(rng.standard_normal((1, len(lay.text_indices), 20)).astype(np.float32))
    video = mx.array(rng.standard_normal((len(lay.video_indices), 16)).astype(np.float32))
    audio = mx.array(rng.standard_normal((len(lay.audio_indices), 6)).astype(np.float32))
    run = lambda p, sched, heads: denoise(p, dict(TINY), lay, text, video, audio, sched, heads=heads)  # noqa: E731
    with pytest.raises(ValueError, match="pass the `heads`"):
        run(params, meta.schedules(), None)
    with pytest.raises(ValueError, match="without PDD weights"):
        run(plain, meta.schedules(), pdd.Heads(meta))
    with pytest.raises(ValueError, match="this schedule has 2"):
        run(params, Schedules.make(3), pdd.Heads(meta))
    before = params["proj_out.weight"]
    run(params, meta.schedules(), pdd.Heads(meta))
    assert params["proj_out.weight"] is before
