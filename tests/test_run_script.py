"""The real-run script end to end on tiny random models saved in the release's own folder layout: the same loaders,
staging, pipeline and writers as on the real run, only smaller."""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import RELEASE
from PIL import Image

HF = RELEASE
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    if not (HF / "processor").exists() or shutil.which("ffmpeg") is None:
        pytest.skip("needs the release fixtures (scripts/fetch_test_fixtures.py) and ffmpeg")
    from test_pipeline_e2e import build

    t = build()
    d = tmp_path_factory.mktemp("MiniMax-H3")
    t["qwen"].save_pretrained(d / "text_encoder")
    from test_dit_mixed_precision import to_mixed

    to_mixed(t["dit"]).save_pretrained(d / "transformer_ref", max_shard_size="200KB")  # the release's precision split
    t["vae"].save_pretrained(d / "vae")
    t["audio"].save_pretrained(d / "audio_vae")
    shutil.copytree(HF / "tokenizer", d / "tokenizer")
    shutil.copytree(HF / "processor", d / "processor")
    return d


def _args(release, tmp_path, out):
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (80, 64, 3), dtype=np.uint8)).save(tmp_path / "ref.png")
    (tmp_path / "prompt.txt").write_text("<Picture 1> walks past the stall, smiling. Audio: rain.")
    return ["--weights", str(release), "--image", str(tmp_path / "ref.png"), "--prompt-file", str(tmp_path / "prompt.txt"),
            "--out", str(out), "--height", "64", "--width", "64", "--frames", "124", "--steps", "3",
            "--ref-short-edge", "64", "--canvas-short-edge", "64"]


def _script():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import run_ref2va

    return run_ref2va


def _probe(mp4):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames",
                        "-of", "json", str(mp4)], capture_output=True, text=True, check=True)
    return {s["codec_type"]: s for s in json.loads(p.stdout)["streams"]}


def test_plan_only_needs_no_weight_files(release, tmp_path):
    """--plan-only on a tree with configs, tokenizer and processor but not a single .safetensors file."""
    bare = tmp_path / "bare"
    for sub in ("transformer_ref", "vae", "audio_vae", "text_encoder"):
        (bare / sub).mkdir(parents=True)
        shutil.copy(release / sub / "config.json", bare / sub / "config.json")
    shutil.copytree(release / "tokenizer", bare / "tokenizer")
    shutil.copytree(release / "processor", bare / "processor")
    assert not list(bare.rglob("*.safetensors"))
    out = tmp_path / "plan"
    assert _script().main(_args(bare, tmp_path, out) + ["--plan-only"]) == 0
    log = json.loads((out / "run.json").read_text())
    assert log["status"] == "planned" and log["plan"]["model_calls"] == 2 and log["plan"]["reference_size"] == [64, 80]
    assert not (out / "video.mp4").exists()


def test_run_script_writes_a_clip_and_can_redecode(release, tmp_path):
    run = _script()
    out = tmp_path / "out"
    assert run.main(_args(release, tmp_path, out)) == 0
    log = json.loads((out / "run.json").read_text())
    names = [e["event"] for e in log["events"]]
    assert log["status"] == "done"
    assert names[0] == "writer_ok"
    assert names.index("text_done") < names.index("stage_references") < names.index("stage_denoise") \
        < names.index("step") < names.index("denoised") < names.index("stage_decode") < names.index("written")
    assert log["limits"]["memory_limit_gb"] == 110.0 and "pressure" in log["events"][0]
    steps = [e for e in log["events"] if e["event"] == "step"]
    assert all(e["step_s"] > 0 and e["tflops"] > 0 for e in steps) and steps[-1]["eta_min"] == 0.0
    summ = log["summary"]
    for key in ("total_s", "text_s", "references_s", "denoise_s", "first_step_s", "step_s_mean", "decode_s", "write_s",
                "tflops_mean", "process_peak_rss_gb", "worst_pressure"):
        assert summ[key] is not None, key
    assert {"text_done", "stage_denoise", "denoised", "decoded"} <= set(summ["stage_peak_gb"])
    assert all("mlx_cache_gb" in e and "rss_gb" in e for e in log["events"])
    assert log["provenance"]["packages"]["mlx"] and len(log["image_sha256"]) == 64
    streams = _probe(out / "video.mp4")
    assert streams["video"]["width"] == 64 and int(streams["video"]["nb_frames"]) == 124 and "audio" in streams
    assert (out / "final_rows.npz").exists()

    again = tmp_path / "again"
    assert run.main(_args(release, tmp_path, again) + ["--decode-from", str(out / "final_rows.npz")]) == 0
    assert int(_probe(again / "video.mp4")["video"]["nb_frames"]) == 124
    a = json.loads((out / "run.json").read_text())["events"]
    b = json.loads((again / "run.json").read_text())["events"]
    da, db = next(e for e in a if e["event"] == "decoded"), next(e for e in b if e["event"] == "decoded")
    assert da["video_mean"] == db["video_mean"] and da["audio_rms"] == db["audio_rms"]
    assert torch is not None  # torch must be importable at runtime (noise, resampling)


def test_nan_stops_the_denoise_at_step_0():
    import mlx.core as mx
    from conftest import state_mx
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from test_denoise import tiny_layout
    from test_dit_tiny import TINY

    from h3mlx.denoise import Schedules, denoise

    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    p = state_mx(model)
    p["proj_out.bias"] = p["proj_out.bias"] * float("nan")
    lay = tiny_layout()
    args = (p, dict(model.config), lay, mx.zeros((1, len(lay.text_indices), 20)),
            mx.zeros((len(lay.video_indices), 16)), mx.zeros((len(lay.audio_indices), 6)), Schedules.make(5))
    denoise(*args)  # silently produces NaNs without the check
    with pytest.raises(FloatingPointError, match="step 0 video rows"):
        denoise(*args, check_finite=True)


def test_exif_rotated_photo_is_upright_like_diffusers(release, tmp_path):
    """A JPEG with EXIF Orientation=6 (rotate 90): diffusers' load_image applies exif_transpose; so must we."""
    from diffusers.utils import load_image

    img = Image.fromarray(np.random.default_rng(2).integers(0, 256, (48, 64, 3), dtype=np.uint8))  # 64 wide, 48 tall
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(tmp_path / "phone.jpg", exif=exif.tobytes())
    want = load_image(str(tmp_path / "phone.jpg"))
    args = _args(release, tmp_path, tmp_path / "plan")
    args[args.index("--image") + 1] = str(tmp_path / "phone.jpg")
    assert _script().main(args + ["--plan-only"]) == 0
    log = json.loads((tmp_path / "plan" / "run.json").read_text())
    assert want.size == (48, 64) and log["image_size"] == [48, 64]


def test_check_headers_passes_on_a_release_layout_and_catches_a_wrong_dtype(release, tmp_path):
    from safetensors.torch import load_file, save_file

    from h3mlx import load

    report = load.check_headers(release, keep_layers=50)
    assert report["transformer_ref"]["tensors"] > 0 and report["text_encoder"]["kept_tensors"] > 0
    broken = tmp_path / "broken"
    shutil.copytree(release, broken)
    shard = sorted((broken / "transformer_ref").glob("*.safetensors"))[0]
    sd = load_file(str(shard))
    k = next(k for k in sd if k.startswith("transformer_blocks"))
    sd[k] = sd[k].to(torch.float32) if sd[k].dtype != torch.float32 else sd[k].to(torch.bfloat16)
    save_file(sd, str(shard))
    with pytest.raises(ValueError, match="expected"):
        load.check_headers(broken, keep_layers=50)


def _hyperflow_file(release, path):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file
    from test_hyperflow import make_file

    model = MiniMaxH3Transformer3DModel.from_pretrained(release / "transformer_ref")
    tensors, md = make_file(model, dict(model.config), scale=0.05)
    save_file(tensors, str(path), metadata=md)
    return path


def test_run_script_with_hyperflow(release, tmp_path):
    """--hyperflow: the file's 9-point grid (8 calls), the plan and the file's hash logged, a clip written."""
    run = _script()
    hf = _hyperflow_file(release, tmp_path / "hf_test.safetensors")
    args = _args(release, tmp_path, tmp_path / "out")
    i = args.index("--steps")
    del args[i : i + 2]
    with pytest.raises(SystemExit):
        run.main(args + ["--steps", "3", "--hyperflow", str(hf)])  # the grid comes from the file
    assert run.main(args + ["--hyperflow", str(hf)]) == 0
    log = json.loads((tmp_path / "out" / "run.json").read_text())
    assert log["status"] == "done"
    assert log["plan"]["model_calls"] == 8 and log["plan"]["grid_points"] == 9
    assert log["plan"]["hyperflow"]["gate"] == 0.25 and log["plan"]["hyperflow"]["rank"] == 4
    f = next(e for e in log["events"] if e["event"] == "hyperflow_file")
    assert len(f["sha256"]) == 64 and f["known_sha256"] is None
    steps = [e for e in log["events"] if e["event"] == "step"]
    assert [e["i"] for e in steps] == list(range(8))
    assert int(_probe(tmp_path / "out" / "video.mp4")["video"]["nb_frames"]) == 124

    again = tmp_path / "again"  # a re-decode with --hyperflow neither hashes nor loads the adapter
    redo = _args(release, tmp_path, again)
    i = redo.index("--steps")
    del redo[i : i + 2]
    assert run.main(redo + ["--hyperflow", str(hf), "--decode-from", str(tmp_path / "out" / "final_rows.npz")]) == 0
    events = [e["event"] for e in json.loads((again / "run.json").read_text())["events"]]
    assert "hyperflow_file" not in events and "step" not in events and "decoded" in events


def test_run_script_refuses_a_released_name_with_other_bytes(release, tmp_path):
    run = _script()
    hf = _hyperflow_file(release, tmp_path / "minimax_h3_hyperflow_8step_v1.0.safetensors")
    args = _args(release, tmp_path, tmp_path / "out")
    i = args.index("--steps")
    del args[i : i + 2]
    with pytest.raises(ValueError, match="not the released"):
        run.main(args + ["--hyperflow", str(hf)])
    assert json.loads((tmp_path / "out" / "run.json").read_text())["status"] == "error"


def test_plan_only_checks_the_hyperflow_file(release, tmp_path):
    """A file the port can't run fails in the plan step (headers only), before the hash or any weights."""
    import json as _json

    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
    from safetensors.torch import save_file
    from test_hyperflow import make_file

    model = MiniMaxH3Transformer3DModel.from_pretrained(release / "transformer_ref")
    tensors, md = make_file(model, dict(model.config), scale=0.05)
    tensors["transformer.proj_in.lora_A.weight"] = torch.zeros(4, model.proj_in.in_features)
    tensors["transformer.proj_in.lora_B.weight"] = torch.zeros(model.proj_in.out_features, 4)
    bad = tmp_path / "bad.safetensors"
    save_file(tensors, str(bad), metadata=md)
    args = _args(release, tmp_path, tmp_path / "plan")
    i = args.index("--steps")
    del args[i : i + 2]
    with pytest.raises(ValueError, match="not run through ops.plinear"):
        _script().main(args + ["--hyperflow", str(bad), "--plan-only"])
    log = _json.loads((tmp_path / "plan" / "run.json").read_text())
    assert log["status"] == "error" and not any(e["event"] == "hyperflow_file" for e in log["events"])


def _wav(path, seconds, sr, channels=1, width=2):
    import wave

    t = np.arange(int(seconds * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    pcm = np.repeat(tone[:, None], channels, axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        if width == 2:
            w.writeframes((pcm * 32767).round().astype("<i2").tobytes())
        else:  # 24-bit: three bytes a sample, only to be refused
            w.writeframes(b"\0" * (3 * pcm.size))
    return path


def test_run_script_with_an_audio_reference(release, tmp_path):
    """--ref-audio: the plan's audio rows are the ones the run packs, the file is logged, a clip is written. 7 s of
    48 kHz mono against a 124-frame (5.17 s) clip: truncated to the clip, resampled to 32 kHz stereo by the pipeline."""
    run = _script()
    wav = _wav(tmp_path / "voice.wav", 7.0, 48000)
    out = tmp_path / "out"
    assert run.main(_args(release, tmp_path, out) + ["--ref-audio", str(wav)]) == 0
    log = json.loads((out / "run.json").read_text())
    assert log["status"] == "done"
    assert log["ref_audio"][0]["sample_rate"] == 48000 and log["ref_audio"][0]["seconds"] == 7.0
    assert len(log["ref_audio"][0]["sha256"]) == 64
    packed = next(e for e in log["events"] if e["event"] == "denoised")["nca"]
    hop = math.prod(json.loads((release / "audio_vae" / "config.json").read_text())["encoder_rates"])
    samples = round(124 / 24 * 32000)  # the clip's length at 32 kHz
    assert log["plan"]["reference_audio_rows"] == packed == 2 * math.ceil(samples / hop)
    assert int(_probe(out / "video.mp4")["video"]["nb_frames"]) == 124

    plain = tmp_path / "plain"  # without it, no audio condition rows at all
    assert run.main(_args(release, tmp_path, plain) + ["--plan-only"]) == 0
    assert json.loads((plain / "run.json").read_text())["plan"]["reference_audio_rows"] == 0


def test_run_script_refuses_a_24_bit_wav_before_any_model(release, tmp_path):
    bad = _wav(tmp_path / "deep.wav", 1.0, 48000, width=3)
    with pytest.raises(ValueError, match="16-bit PCM"):
        _script().main(_args(release, tmp_path, tmp_path / "out") + ["--ref-audio", str(bad)])
    assert not (tmp_path / "out" / "run.json").exists()


def test_run_script_with_sparse_attention(release, tmp_path):
    """--sparse: NVIDIA's H3 policy logged per call (dense first calls and blocks, sparse after), a clip written; fully
    routed (tau -1000) it lands where the dense run does, up to bf16 rounding."""
    run = _script()
    # the tiny release's head dim is not 128, which the fused kernel needs: the MLX-ops path runs the same policy
    flags = ["--sparse", "--sparse-dense-steps", "1", "--sparse-dense-layers", "0", "--sparse-kernel", "gathered"]
    dense, full, sp = tmp_path / "dense", tmp_path / "full", tmp_path / "sparse"
    assert run.main(_args(release, tmp_path, dense)) == 0
    assert run.main(_args(release, tmp_path, full) + flags + ["--sparse-tau", "-1000"]) == 0
    assert run.main(_args(release, tmp_path, sp) + flags) == 0
    log = json.loads((sp / "run.json").read_text())
    assert log["status"] == "done" and log["settings"]["sparse"] is True
    layers = json.loads((release / "transformer_ref" / "config.json").read_text())["num_layers"]
    st = log["sparse"]
    assert st["kernel"] == "gathered"
    assert st["sparse_calls"] == layers and st["dense_calls"] == layers  # call 0 dense, call 1 sparse (3 grid points)
    assert [c["step"] for c in st["calls"]] == [0, 1] and st["calls"][1]["prefix_rows"] > 0
    steps = [e for e in log["events"] if e["event"] == "step"]
    assert steps[0]["sparse_blocks"] == 0 and steps[1]["sparse_blocks"] == layers
    assert 0 < steps[1]["density_mean"] <= 1
    assert int(_probe(sp / "video.mp4")["video"]["nb_frames"]) == 124
    rows = {n: np.load(d / "final_rows.npz") for n, d in (("dense", dense), ("full", full), ("sparse", sp))}
    for key in ("video_rows", "audio_rows"):  # row by row, not summaries: a reordering would not pass
        want, full_rows = rows["dense"][key], rows["full"][key]
        err = np.linalg.norm(full_rows - want) / np.linalg.norm(want)
        assert err < 1e-3, (key, err)  # measured 3.4e-5 (video), 0 (audio)
        per_row = np.linalg.norm(full_rows - want, axis=-1) / np.maximum(np.linalg.norm(want, axis=-1), 1e-6)
        assert per_row.max() < 1e-2, (key, float(per_row.max()))  # every row in place (elementwise is bf16 noise)
    assert not np.array_equal(rows["sparse"]["video_rows"], rows["dense"]["video_rows"])  # tau 1 did route



def _pdd_file(release, path, n_steps=8, block=2, rank=4):
    """A PDD file for the tiny release: a LoRA on two of each block's Linears and the two parallel heads, small
    random values, PAI's metadata keys."""
    import mlx.core as mx

    cfg = json.loads((release / "transformer_ref" / "config.json").read_text())
    hidden = cfg["hidden_size"]
    inner = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    patch = cfg["in_channels"] * 4
    rng = np.random.default_rng(0)
    r = lambda *shape: mx.array(rng.normal(0, 0.02, shape).astype(np.float32)).astype(mx.bfloat16)  # noqa: E731
    t = {}
    for i in range(cfg["num_layers"]):
        t[f"transformer_blocks.{i}.attn.to_q.lora_down"] = r(rank, hidden)
        t[f"transformer_blocks.{i}.attn.to_q.lora_up"] = r(inner, rank)
        t[f"transformer_blocks.{i}.attn.to_out.0.lora_down"] = r(rank, inner)
        t[f"transformer_blocks.{i}.attn.to_out.0.lora_up"] = r(hidden, rank)
    t["proj_out.weight"], t["proj_out.bias"] = r(n_steps, patch, hidden), r(n_steps, patch)
    t["audio_proj_out.weight"] = r(n_steps, cfg["audio_in_channels"], hidden)
    t["audio_proj_out.bias"] = r(n_steps, cfg["audio_in_channels"])
    mx.save_safetensors(str(path), t, metadata={
        "lora_alpha": str(float(rank)), "pdd_block_size": str(block), "pdd_num_steps": str(n_steps),
        "lora_rank": str(rank), "lora_targets": "to_q,to_k,to_v,to_out.0,ff.net.0.proj,ff.net.2,adaln_proj.linear"})
    return path


def test_run_script_with_pdd(release, tmp_path):
    """--pdd: nfe + 1 grid points (here 4 calls), the plan, meta and file hash logged, a clip written; --steps and
    --hyperflow alongside it refused."""
    run = _script()
    f = _pdd_file(release, tmp_path / "pdd_test.safetensors")
    args = _args(release, tmp_path, tmp_path / "out")
    i = args.index("--steps")
    del args[i : i + 2]
    with pytest.raises(SystemExit):
        run.main(args + ["--steps", "3", "--pdd", str(f)])
    with pytest.raises(SystemExit):
        run.main(args + ["--pdd", str(f), "--hyperflow", str(f)])
    with pytest.raises(SystemExit):  # no dense-call count is validated for PDD: an explicit one is required
        run.main(args + ["--pdd", str(f), "--sparse"])
    fl2va = tmp_path / "MiniMax-H3-FL2VA-Acc-8Step.safetensors"  # the keyframe transformer's file, by its name
    fl2va.write_bytes(f.read_bytes())
    with pytest.raises(SystemExit):
        run.main(args + ["--pdd", str(fl2va)])
    with pytest.raises(SystemExit):  # a re-decode reads only the saved rows
        run.main(args + ["--pdd", str(f), "--decode-from", str(tmp_path / "rows.npz")])
    assert run.main(args + ["--pdd", str(f)]) == 0
    log = json.loads((tmp_path / "out" / "run.json").read_text())
    assert log["status"] == "done"
    assert log["plan"]["model_calls"] == 4 and log["plan"]["grid_points"] == 5
    p = log["plan"]["pdd"]
    assert (p["num_steps"], p["block_size"], p["nfe"], p["rank"]) == (8, 2, 4, 4)
    assert p["lora_modules"] == 2 * json.loads((release / "transformer_ref" / "config.json").read_text())["num_layers"]
    e = next(x for x in log["events"] if x["event"] == "pdd_file")
    assert len(e["sha256"]) == 64 and e["known_sha256"] is None
    assert [x["i"] for x in log["events"] if x["event"] == "step"] == [0, 1, 2, 3]
    assert int(_probe(tmp_path / "out" / "video.mp4")["video"]["nb_frames"]) == 124


def _turbo_file(release, path, rank=4, alpha=8.0):
    """A Turbo-shaped file for the tiny release: PEFT's `.default.` keys on every block's and refiner block's six
    Linears, small random bf16 values, the alpha in the header."""
    import mlx.core as mx

    from h3mlx import lora

    cfg = json.loads((release / "transformer_ref" / "config.json").read_text())
    wired, rng, t = lora.wired_shapes(cfg), np.random.default_rng(0), {}
    for m in lora.block_modules(cfg):
        out_f, in_f = wired[m]
        t[f"{m}.lora_A.default.weight"] = mx.array(rng.normal(0, 0.02, (rank, in_f)).astype(np.float32)).astype(mx.bfloat16)
        t[f"{m}.lora_B.default.weight"] = mx.array(rng.normal(0, 0.02, (out_f, rank)).astype(np.float32)).astype(mx.bfloat16)
    mx.save_safetensors(str(path), t, metadata={"format": "pt", "alpha": str(alpha)})
    return path, len(lora.block_modules(cfg))


def test_run_script_with_turbo(release, tmp_path):
    """--turbo: a file under no released name needs --steps; the plan, the file's hash and the adapter logged, a clip
    written. A released name sets the calls (so --steps is refused), the match sizing, and its sha256 is enforced.
    Other accelerations, a re-decode and --sparse without a dense-call count are refused beside it."""
    run = _script()
    f, n_modules = _turbo_file(release, tmp_path / "turbo_test.safetensors")
    args = _args(release, tmp_path, tmp_path / "out")
    i = args.index("--steps")
    del args[i : i + 2]
    fl2va = tmp_path / "minimax_h3_fl2v_turbo_4step_v0.1.safetensors"  # a keyframe-transformer file, by its name
    fl2va.write_bytes(f.read_bytes())
    for extra in (["--turbo", str(f)],  # no --steps for an unknown file
                  ["--turbo", str(f), "--pdd", str(f)],  # refused before either file is read
                  ["--turbo", str(f), "--hyperflow", str(f)],
                  ["--turbo", str(fl2va), "--steps", "5", "--ref-resize", "short-edge"],
                  ["--turbo", str(f), "--steps", "3"],  # --ref-short-edge without an explicit --ref-resize
                  ["--turbo", str(f), "--steps", "3", "--sparse"],
                  ["--turbo", str(f), "--steps", "3", "--ref-resize", "match"],  # with --ref-short-edge
                  ["--turbo", str(f), "--steps", "3", "--decode-from", str(tmp_path / "rows.npz")],
                  ["--steps", "3", "--turbo-alpha", "8"]):  # --turbo-alpha without --turbo
        with pytest.raises(SystemExit):
            run.main(args + extra)
    assert run.main(args + ["--turbo", str(f), "--steps", "3", "--ref-resize", "short-edge"]) == 0
    log = json.loads((tmp_path / "out" / "run.json").read_text())
    assert log["status"] == "done" and log["plan"]["model_calls"] == 2
    t = log["plan"]["turbo"]
    assert (t["nfe"], t["ranks"], t["alphas"], t["lora_modules"]) == (2, [4], [8.0], n_modules)
    assert t["known_release"] is False and t["reference_resize"] == "short-edge"
    e = next(x for x in log["events"] if x["event"] == "turbo_file")
    assert len(e["sha256"]) == 64 and e["known_sha256"] is None
    assert int(_probe(tmp_path / "out" / "video.mp4")["video"]["nb_frames"]) == 124
    plain = tmp_path / "plain"  # the same run without the adapter: the adapter must change the denoised rows
    p_args = list(args)
    p_args[p_args.index("--out") + 1] = str(plain)
    assert run.main(p_args + ["--steps", "3"]) == 0
    with np.load(tmp_path / "out" / "final_rows.npz") as a, np.load(plain / "final_rows.npz") as b:
        assert np.abs(a["video_rows"] - b["video_rows"]).max() > 1e-3

    named = tmp_path / "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"  # a released name, not its bytes
    named.write_bytes(f.read_bytes())
    no_edge = [a for j, a in enumerate(args) if a != "--ref-short-edge" and (j == 0 or args[j - 1] != "--ref-short-edge")]
    with pytest.raises(SystemExit):
        run.main(no_edge + ["--turbo", str(named), "--steps", "5"])
    out2 = tmp_path / "named"
    no_edge[no_edge.index("--out") + 1] = str(out2)
    with pytest.raises(ValueError, match="is not the released"):
        run.main(no_edge + ["--turbo", str(named)])
    log = json.loads((out2 / "run.json").read_text())
    assert log["plan"]["model_calls"] == 4 and log["plan"]["turbo"]["reference_resize"] == "match"
