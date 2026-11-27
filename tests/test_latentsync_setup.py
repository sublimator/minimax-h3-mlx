"""Regression tests for installation, reference isolation, and full-frame scoring."""

import hashlib
import io
from pathlib import Path
import shlex
import subprocess
import sys
import types
import zipfile

import cv2
import numpy as np
import pytest
from conftest import FIXTURES


def test_buffalo_validates_before_publishing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import latentsync_setup as setup

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("detector.onnx", b"fixture")
    valid = data.getvalue()
    monkeypatch.setattr(setup, "BUFFALO_L_SHA256", hashlib.sha256(valid).hexdigest())
    monkeypatch.setattr(setup.urllib.request, "urlretrieve", lambda url, path: path.write_bytes(b"incomplete"))
    with pytest.raises(ValueError, match="SHA-256"):
        setup.buffalo(tmp_path)
    models = tmp_path / "models"
    assert list(models.iterdir()) == []
    monkeypatch.setattr(setup.urllib.request, "urlretrieve", lambda url, path: path.write_bytes(valid))
    assert setup.buffalo(tmp_path) == setup.BUFFALO_L_SHA256
    assert (models / "buffalo_l/detector.onnx").read_bytes() == b"fixture"
    (models / "buffalo_l.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        setup.buffalo(tmp_path)


def test_venv_retry_and_ref_in_printed_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend("scripts")
    import latentsync_upstream_venv as venv
    import latentsync_setup as setup

    ref = tmp_path / "reference with spaces"
    ref.mkdir()
    (ref / "requirements.txt").write_text("--extra-index-url unused\ndecord==0.6.0\nonnxruntime-gpu==1.21.0\ntorch==2.5.1\n")
    dest = tmp_path / "env"
    (dest / "bin").mkdir(parents=True)
    python = dest / "bin/python"
    python.touch()
    monkeypatch.setattr(venv, "_python_version", lambda _: "3.11")
    calls = []
    def install(cmd, check):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(venv.subprocess, "run", install)
    with pytest.raises(subprocess.CalledProcessError):
        venv.build(ref, dest)
    venv.build(ref, dest)
    assert calls[0] == calls[1] and calls[-1][:3] == ["uv", "pip", "install"]
    assert (dest / "requirements-macos.txt").read_text() == "onnxruntime==1.21.0\ntorch==2.5.1\n"
    shared = ["--venv", str(dest), "--ref", str(ref), "--video", "a b.mp4", "--audio", "a.wav", "--checkpoint", "m.pt"]
    monkeypatch.setattr(sys, "argv", ["venv", "--print", *shared, "--out", "ref.mp4", "--whisper", "weights/whisper/tiny.pt"])
    venv.main()
    printed = shlex.split(capsys.readouterr().out)
    assert printed[0] == str(python) and printed[printed.index("--ref")+1] == str(ref)
    monkeypatch.setattr(sys, "argv", ["setup", "clip", *shared, "--weights-dir", "weights", "--port-out", "mlx.mp4",
                                      "--upstream-out", "ref.mp4"])
    setup.main()
    port, reference = capsys.readouterr().out.splitlines()
    assert shlex.split(port)[:5] == ["uv", "run", "--extra", "latentsync", "python"]
    assert shlex.split(reference) == printed


def test_reference_entry_uses_real_cpu_align_and_isolated_paths(tmp_path):
    # The driver is a small upstream-shaped fixture. It executes the pinned Kornia warp and restore.
    source = FIXTURES / "latentsync/latentsync/utils/affine_transform.py"
    if not source.is_file():
        pytest.skip("fetch LatentSync fixtures")
    ref = tmp_path / "reference"
    for name in ("scripts", "configs/unet", "latentsync/pipelines", "latentsync/utils", "latentsync/whisper", "temp"):
        (ref / name).mkdir(parents=True)
    (ref / "temp/keep").write_text("keep")
    (ref / "latentsync/utils/affine_transform.py").write_bytes(source.read_bytes())
    (ref / "latentsync/pipelines/lipsync_pipeline.py").write_text("class LipsyncPipeline: pass\n")
    (ref / "latentsync/whisper/audio2feature.py").write_text("class Audio2Feature: pass\n")
    (ref / "latentsync/utils/face_detector.py").write_text("class FaceDetector: pass\n")
    (ref / "configs/unet/stage2_512.yaml").touch()
    (ref / "scripts/inference.py").write_text("""
from pathlib import Path
import numpy as np
import sys
import torch
from latentsync.utils.affine_transform import AlignRestore

def arg(key):
    return Path(sys.argv[sys.argv.index(key) + 1])

assert not Path("temp/keep").exists()
assert arg("--video_path").read_bytes() == b"video"
assert arg("--audio_path").read_bytes() == b"audio"
assert arg("--inference_ckpt_path").read_bytes() == b"weights"
assert arg("--unet_config_path").exists()
assert Path("checkpoints/whisper/tiny.pt").read_bytes() == b"whisper"
assert torch.randn(1, device="cuda").device.type == "cpu"
aligner = AlignRestore(resolution=64, device="cuda")
assert aligner.dtype == torch.float32 and aligner.fill_value.device.type == "cpu"
frame = np.full((100,100,3), 40, np.uint8)
points = np.array([[30,30],[60,30],[45,45]], np.float32)
crop, matrix = aligner.align_warp_face(frame, points)
pasted = aligner.restore_img(frame, torch.from_numpy(crop).permute(2,0,1).float()/127.5-1, matrix)
assert pasted.shape == frame.shape
arg("--video_out_path").write_bytes(b"done")
""")
    for name, data in [("v ;.mp4", b"video"), ("a.wav", b"audio"), ("m.pt", b"weights"), ("tiny.pt", b"whisper")]:
        (tmp_path / name).write_bytes(data)
    script = Path("scripts/latentsync_upstream.py").resolve()
    subprocess.run([sys.executable, script, "--ref", "reference", "--video", "v ;.mp4", "--audio", "a.wav",
                    "--checkpoint", "m.pt", "--whisper", "tiny.pt", "--out", "final.mp4"],
                   cwd=tmp_path, check=True)
    assert (ref / "temp/keep").read_text() == "keep"
    assert (tmp_path / "final.mp4").read_bytes() == b"done"
    assert not (ref / "result.mp4").exists()


def test_decord_retained_and_fallback_slices(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import latentsync_upstream as wrapper

    real = types.ModuleType("decord")
    monkeypatch.setitem(sys.modules, "decord", real)
    monkeypatch.setitem(sys.modules, "DeepCache", types.ModuleType("DeepCache"))
    wrapper._install_shims()
    assert sys.modules["decord"] is real
    frames = np.arange(12).reshape(3, 2, 2)
    monkeypatch.setattr(wrapper, "_ffmpeg_io", lambda: types.SimpleNamespace(read_native_video=lambda _: frames))
    reader = wrapper._decord_fallback().VideoReader("video")
    np.testing.assert_array_equal(reader[1:].asnumpy(), frames[1:])


def test_compare_scores_translated_mouth_and_checks_counts(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import latentsync_compare as cmp

    res = 64
    width, height = cmp.crop_size(res)
    keep = cv2.resize(cmp.mouth_mask(res)[0], (width, height))
    ref = np.zeros((2, 105, 160, 3), np.uint8)
    port = ref.copy()
    matrices = []
    for frame, x in zip(port, (12, 90)):
        matrices.append(np.array([[1,0,-x],[0,1,-10]], np.float32))
        frame[10:10+height, x:x+width][keep < .01] = 255
    monkeypatch.setattr(cmp, "read_native_video", lambda name: port if name == "port" else ref)
    monkeypatch.setattr(cmp, "read_video", lambda _: ref)
    monkeypatch.setattr(cmp, "align_for_windows", lambda *args: (None, None, matrices))
    scores = cmp.compare("port", "ref", "src", res)
    assert all(mouth < 3 and np.isinf(outside) for mouth, outside in scores)
    matrices[0][0,2] = 500
    with pytest.raises(ValueError, match="empty"):
        cmp.compare("port", "ref", "src", res)
    port = port[:1]
    with pytest.raises(ValueError, match="counts"):
        cmp.compare("port", "ref", "src", res)


def test_frozen_extra_and_redistribution_files():
    import tomllib
    from importlib.metadata import metadata

    config = tomllib.loads(Path("pyproject.toml").read_text())
    lock = tomllib.loads(Path("uv.lock").read_text())
    project = next(pkg for pkg in lock["package"] if pkg["name"] == "h3mlx")
    required = {dep["name"] for dep in project["optional-dependencies"]["latentsync"]}
    assert {"diffusers", "insightface", "kornia", "onnxruntime"} <= required
    assert set(metadata("h3mlx").get_all("License-File")) == set(config["project"]["license-files"])
