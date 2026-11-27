"""LightX2V's Turbo LoRAs (`h3mlx.turbo`) against ModelTC's own code (github.com/ModelTC/Minimax-H3-Turbo at 02e26d5):
its loader (`load_lora_adapter`: PEFT's `add_adapter` on the six targets, the file's tensors, scale 1) on a tiny
diffusers transformer, one forward against ours; its `match` reference sizing, size for size. Their files are release
fixtures (scripts/fetch_test_fixtures.py); without them those tests are skipped. The rest needs no fixture."""

import importlib.util
import sys

import mlx.core as mx
import numpy as np
import pytest
import torch
from conftest import FIXTURES, assert_close, state_mx, to_mx

from h3mlx import lora, ops, turbo
from h3mlx import references as R
from h3mlx.denoise import Schedules

MODELTC = FIXTURES / "modeltc"
needs_modeltc = pytest.mark.skipif(not (MODELTC / "inference_minimax_h3.py").exists(),
                                   reason="run scripts/fetch_test_fixtures.py for ModelTC's Turbo scripts")


def modeltc(name: str):
    sys.path.insert(0, str(MODELTC))  # inference_minimax_h3 imports its sibling resolution_util
    try:
        spec = importlib.util.spec_from_file_location(f"modeltc_{name}", MODELTC / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(MODELTC))


@needs_modeltc
@pytest.mark.parametrize("ref", [(1024, 576), (1365, 768), (2048, 1152), (768, 1365), (500, 300), (4000, 1000),
                                 (1000, 4000), (333, 777)])
@pytest.mark.parametrize("canvas", [(1024, 576), (1344, 768), (960, 544), (576, 1024)])
def test_match_sizing_is_modeltcs(ref, canvas):
    want_h, want_w = modeltc("minimax_h3_ref2va_pipeline").resolve_reference_image_size(
        *ref, target_width=canvas[0], target_height=canvas[1], mode="match")
    assert R.image_reference_size_match(*ref, *canvas) == (want_w, want_h)


def test_match_sizing_never_upscales_and_refuses_extreme_shapes():
    assert R.image_reference_size_match(512, 288, 1024, 576) == (512, 288)
    with pytest.raises(ValueError, match="1:4"):
        R.image_reference_size_match(4100, 1000, 1024, 576)


def _peft_file(path, cfg, rank=4, alpha=8.0, seed=0, drop=None, ranks=None):
    """A Turbo-shaped file for `cfg`: PEFT's `.default.` keys on the six targets of every block and refiner block,
    bf16, the alpha in the header as the release writes it."""
    rng = np.random.default_rng(seed)
    wired = lora.wired_shapes(cfg)
    t = {}
    for m in lora.block_modules(cfg):
        if m == drop:
            continue
        out_f, in_f = wired[m]
        r = (ranks or {}).get(m, rank)
        t[f"{m}.lora_A.default.weight"] = mx.array(rng.normal(0, 0.1, (r, in_f)).astype(np.float32)).astype(mx.bfloat16)
        t[f"{m}.lora_B.default.weight"] = mx.array(rng.normal(0, 0.1, (out_f, r)).astype(np.float32)).astype(mx.bfloat16)
    meta = {"format": "pt", "floating_dtype": "bfloat16"} | ({} if alpha is None else {"alpha": str(alpha)})
    mx.save_safetensors(str(path), t, metadata=meta)
    return path


@needs_modeltc
def test_one_forward_with_modeltcs_loader(tmp_path):
    """ModelTC's `load_lora_adapter` (scale 1, unfused) on a tiny transformer against `turbo.load` +
    `lora.for_sampling` on the same file; the adapter must change the output."""
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from test_dit_tiny import TINY, packed_layout

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "turbo.safetensors", cfg)
    torch.manual_seed(7)
    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name and prm.ndim == 1:
                prm.normal_()
    plain = state_mx(model)
    modeltc("inference_minimax_h3").load_lora_adapter(model, f, lora_alpha=8, lora_scale=1.0, fuse_lora=False)
    lay = packed_layout()
    video, audio, text = torch.randn(1, 12, 16), torch.randn(1, 7, 6), torch.randn(1, 5, 20)
    with torch.no_grad():
        want = model(video, audio, text, **lay, return_dict=False)
    params = lora.for_sampling(plain, cfg, turbo.load(f, cfg), 1.0)
    args = (to_mx(video), to_mx(audio), to_mx(text))
    kw = {k: to_mx(v) for k, v in lay.items()}
    got = ops.dit_forward(params, cfg, *args, **kw)
    assert_close(got[0], want[0], atol=2e-3, rtol=2e-3, what="video velocity")
    assert_close(got[1], want[1], atol=2e-3, rtol=2e-3, what="audio velocity")
    base = ops.dit_forward(plain, cfg, *args, **kw)
    assert float(mx.abs(base[0] - got[0]).max()) > 1e-2


def test_a_file_missing_a_target_is_refused(tmp_path):
    """PEFT injects a LoRA into every module the targets match; a file without one of them is not this format."""
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "turbo.safetensors", cfg, drop="token_refiner.refiner_blocks.0.attn.to_q")
    with pytest.raises(ValueError, match="missing"):
        turbo.load(f, cfg)


def test_a_released_name_must_carry_its_alpha(tmp_path):
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    name = "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"
    f = _peft_file(tmp_path / name, cfg, alpha=16.0)
    with pytest.raises(ValueError, match="released 8.0"):
        turbo.load(f, cfg)
    assert turbo.release(f).nfe == 4


def test_the_schedule_is_h3s_at_nfe_plus_one_points():
    got, want = turbo.schedules(4), Schedules.make(5)
    np.testing.assert_array_equal(got.video_sigmas, want.video_sigmas)
    np.testing.assert_array_equal(got.audio_sigmas, want.audio_sigmas)
    assert len(got.video_timesteps) == 4
    with pytest.raises(ValueError):
        turbo.schedules(0)


def test_a_file_without_an_alpha_needs_one_given(tmp_path):
    """ModelTC's loader takes the alpha from its CLI (default 8); a header without one would otherwise mean alpha =
    rank. Given beside a header alpha, the two must agree."""
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    bare = _peft_file(tmp_path / "bare.safetensors", cfg, alpha=None)
    with pytest.raises(ValueError, match="no alpha"):
        turbo.load(bare, cfg)
    adapter = turbo.load(bare, cfg, alpha=8.0)
    assert set(adapter.alpha.values()) == {8.0}
    with pytest.raises(ValueError, match="not the header's"):
        turbo.load(_peft_file(tmp_path / "eight.safetensors", cfg), cfg, alpha=16.0)


def test_mixed_ranks_are_refused(tmp_path):
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "mixed.safetensors", cfg, ranks={"transformer_blocks.0.attn.to_q": 8})
    with pytest.raises(ValueError, match="mixed LoRA ranks"):
        turbo.load(f, cfg)


def test_normalize_image_under_match_follows_the_canvas():
    from PIL import Image

    img = Image.new("RGB", (2000, 1200))
    assert R.normalize_image(img, 768, 32, match_canvas=(1024, 576)).size == R.image_reference_size_match(2000, 1200,
                                                                                                        1024, 576)
    assert R.normalize_image(img, 768, 32).size == (1280, 768)  # the short-edge rule, unchanged


def test_fl2va_files_are_the_keyframe_transformers():
    assert turbo.partition("minimax_h3_fl2v_turbo_4step_v0.1.safetensors") == "transformer"
    assert turbo.partition("minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors") == "transformer_ref"
    assert turbo.partition("my_adapter.safetensors") is None


@pytest.mark.parametrize("meta", [{"alpha": "eight"}, {"lora_adapter_metadata": ""}, {"lora_adapter_metadata": "null"}])
def test_a_header_alpha_that_is_not_a_number_counts_as_none(tmp_path, meta):
    """Anything short of a usable alpha would leave the generic reader's rank fallback (scale 1). (A zero or infinite
    one is refused by the reader itself, given alpha or not.)"""
    import mlx.core as mx
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "x.safetensors", cfg, alpha=None)
    tensors = mx.load(str(f))
    mx.save_safetensors(str(f), tensors, metadata={"format": "pt", **meta})
    with pytest.raises(ValueError, match="no alpha"):
        turbo.load(f, cfg)
    assert set(turbo.load(f, cfg, alpha=8.0).alpha.values()) == {8.0}


@pytest.mark.parametrize("bad", ["0", "inf"])
def test_a_header_alpha_that_is_zero_or_infinite_is_refused(tmp_path, bad):
    import mlx.core as mx
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "x.safetensors", cfg, alpha=None)
    mx.save_safetensors(str(f), mx.load(str(f)), metadata={"format": "pt", "alpha": bad})
    for given in (None, 8.0):
        with pytest.raises(ValueError):
            turbo.load(f, cfg, alpha=given)


def test_only_a_pure_peft_state_dict_is_a_turbo_file(tmp_path):
    """ModelTC refuses anything but <module>.lora_A/B.default.weight; a tensor alpha (or the original layout) would
    let some modules' scale differ from the header's."""
    import mlx.core as mx
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "x.safetensors", cfg)
    t = dict(mx.load(str(f)))
    t["transformer_blocks.0.attn.to_q.alpha"] = mx.array(8.0)
    mx.save_safetensors(str(f), t, metadata={"format": "pt", "alpha": "8"})
    with pytest.raises(ValueError, match="pure PEFT state dict"):
        turbo.load(f, cfg)


def test_an_original_layout_file_is_not_a_turbo_file(tmp_path):
    """Original-layout keys with PEFT's suffix (blocks.0.attn.qkv_proj.lora_A.default.weight) would be converted by the
    generic reader; ModelTC compares the raw keys with PEFT's and refuses them."""
    import mlx.core as mx
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = tmp_path / "orig.safetensors"
    mx.save_safetensors(str(f), {"blocks.0.attn.qkv_proj.lora_A.default.weight": mx.zeros((4, cfg["hidden_size"])),
                                 "blocks.0.attn.qkv_proj.lora_B.default.weight": mx.zeros((3 * cfg["hidden_size"], 4))},
                        metadata={"alpha": "8"})
    with pytest.raises(ValueError, match="not this transformer's Turbo LoRA"):
        turbo.load(f, cfg)


def test_null_metadata_falls_through_to_the_plain_alpha(tmp_path):
    """`lora.read` treats `lora_adapter_metadata: null` as absent and takes the plain `alpha`; so does Turbo."""
    import mlx.core as mx
    from test_dit_tiny import TINY

    cfg = dict(TINY)
    f = _peft_file(tmp_path / "x.safetensors", cfg, alpha=None)
    mx.save_safetensors(str(f), mx.load(str(f)), metadata={"alpha": "8", "lora_adapter_metadata": "null"})
    assert set(turbo.load(f, cfg).alpha.values()) == {8.0}
    with pytest.raises(ValueError, match="not the header's"):
        turbo.load(f, cfg, alpha=16.0)
