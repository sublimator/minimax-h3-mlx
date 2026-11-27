"""The GPU fixture pipeline, end to end, without a GPU: `scripts/sol_attn_fixtures.py` runs on CPU against a stand-in
`sol_attn` package (the Triton transcription behind NVIDIA's function signatures), and the fixture tests in
`test_sparse.py` run on the archive it writes.

This proves nothing about NVIDIA's kernel (the stand-in is our own reading of it). It proves that every line of the
script and of the fixture tests runs and that they agree on the archive's layout, so a bug there shows up here and
before the GPU run."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

import sol_attn_transcription as T
import test_sparse

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sol_attn_fixtures.py"


def stand_in_modules() -> dict:
    def prepare(q, k, v, *, tau, scale, thresh_type="diag", tokens=None):
        kc, vc = T.reduce_kv(k, v)
        fn = T.exact_threshold if thresh_type == "exact" else T.diag_threshold
        return kc, vc, fn(q, kc, scale=scale, tau=tau)

    def sol_attn(q, k, v, *, scale=None, tau=1.0, thresh_type="diag", sink_tokens=0, sink_start=None, kv_splits=1):
        return T.forward(q, k, v, scale=scale, tau=tau, thresh_type=thresh_type, sink_tokens=sink_tokens,
                         sink_start=sink_start)[0]

    pkg = types.ModuleType("sol_attn")
    pkg.__path__ = []
    interface = types.ModuleType("sol_attn.interface")
    interface._backend_for_arch = lambda cap: "triton"
    interface._sink_block_range = T.sink_block_range
    triton_ref = types.ModuleType("sol_attn.triton_ref")
    triton_ref.__path__ = []
    preprocess = types.ModuleType("sol_attn.triton_ref.preprocess")
    preprocess.prepare = prepare
    fwd = types.ModuleType("sol_attn.triton_ref.fwd")
    fwd._use_tma = lambda device: False
    triton_ref.sol_attn, triton_ref.preprocess, triton_ref.fwd = sol_attn, preprocess, fwd
    pkg.sol_attn, pkg.interface, pkg.triton_ref = sol_attn, interface, triton_ref
    return {"sol_attn": pkg, "sol_attn.interface": interface, "sol_attn.triton_ref": triton_ref,
            "sol_attn.triton_ref.preprocess": preprocess, "sol_attn.triton_ref.fwd": fwd}


def test_fixture_script_and_fixture_tests_run_end_to_end(tmp_path, monkeypatch):
    for name, mod in stand_in_modules().items():
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location("sol_attn_fixtures_dry", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    S = script.S
    monkeypatch.setattr(script, "CASES", [  # small: the stand-in is a Python loop
        ("g256", 256, 2, ["gaussian"], 1, None, script.standard_settings(256)),
        ("b200", 200, 1, ["gaussian", "clustered"], 6, 0.06,
         [S(-1000), S(1), S(3, high=True), S(1, 63, 2), S(1, 63, 2, thresh_type="exact")]),
    ])
    out = tmp_path / "dry.npz"
    monkeypatch.setenv("SOL_ATTN_FIXTURES_DRY_RUN", "1")
    monkeypatch.setattr(sys, "argv", ["sol_attn_fixtures.py", str(out)])
    assert script.main() == 0
    with np.load(out) as z:
        meta = json.loads(z["meta.json"].tobytes())
    assert meta["dry_run"] and meta["complete"] and meta["triton_forward_preprocessing"] == "triton_ptr"
    assert {c["name"] for c in meta["cases"]} == {"g256", "b200"}

    monkeypatch.setattr(test_sparse, "FIXTURES", str(out))
    monkeypatch.setattr(test_sparse, "ALLOW_DRY_RUN", True)
    test_sparse.test_fixtures_are_complete()
    test_sparse.test_summaries_thresholds_and_scores_match_the_kernel()
    test_sparse.test_routing_and_outputs_match_the_kernel()
    monkeypatch.setattr(test_sparse, "ALLOW_DRY_RUN", False)
    try:
        test_sparse.test_fixtures_are_complete()
    except AssertionError as e:
        assert "dry-run" in str(e)
    else:
        raise AssertionError("a dry-run archive passed as NVIDIA's")
