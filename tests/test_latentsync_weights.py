import mlx.core as mx
import numpy as np
import pytest
import torch

from h3mlx.latentsync.weights import checkpoint_state, convert_state, load_converted


def test_converted_weights_preserve_parameters_and_config(tmp_path):
    kernel = torch.arange(36, dtype=torch.float32).reshape(2, 2, 3, 3)
    positional = torch.tensor([[[1.25, -4.5]]], dtype=torch.bfloat16)
    state = {"conv_in.weight": kernel, "pos_encoder.pe": positional}
    ckpt = tmp_path / "latentsync.pt"
    torch.save({"global_step": 5, "state_dict": state}, ckpt)
    actual = convert_state(checkpoint_state(ckpt), {k: tuple(v.shape) for k, v in state.items()}, dtype=mx.float16)
    out = tmp_path / "mlx.safetensors"
    mx.save_safetensors(str(out), actual, metadata={"latentsync_unet": "1.6", "conv_layout": "OHWI",
                                                   "model_config": '{"in_channels": 2, "norm_eps": "1e-5"}'})
    got, config = load_converted(out)
    assert config == {"in_channels": 2, "norm_eps": 1e-5}
    assert all(value.dtype == mx.float16 for value in got.values())
    np.testing.assert_array_equal(np.asarray(got["conv_in.weight"]), kernel.permute(0, 2, 3, 1).numpy())
    np.testing.assert_array_equal(np.asarray(got["pos_encoder.pe"]), positional.float().numpy())


def test_converter_refuses_unknown_keys_and_invalid_shape_or_dtype():
    shapes = {"conv_in.weight": (2, 4, 3, 3)}
    with pytest.raises(ValueError, match="unexpected"):
        convert_state({"other": torch.ones(2)}, shapes)
    with pytest.raises(ValueError, match="shape"):
        convert_state({"conv_in.weight": torch.ones(2, 3, 3, 3)}, shapes)
    with pytest.raises(ValueError, match="got torch.int32"):
        convert_state({"conv_in.weight": torch.ones(shapes["conv_in.weight"], dtype=torch.int32)}, shapes)
