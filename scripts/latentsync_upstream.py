"""Run the upstream inference program as a CPU float32 reference in an isolated working directory.

The CPU generator and arithmetic differ from CUDA fp16. The detector uses the CPU provider.
When decord is unavailable, ffmpeg supplies mono float32 output audio. Whisper still reads the input itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
import subprocess
import runpy
import sys
import types
from pathlib import Path


def _ffmpeg_io():
    """Load the ffmpeg helpers without importing the MLX package."""
    path = Path(__file__).resolve().parents[1] / "src" / "h3mlx" / "latentsync" / "io.py"
    spec = importlib.util.spec_from_file_location("latentsync_ffmpeg_io", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_cpu(device):
    """A CUDA device string or `torch.device` becomes CPU. Anything else is unchanged."""
    import torch

    if isinstance(device, torch.device):
        return torch.device("cpu") if device.type == "cuda" else device
    if isinstance(device, str) and (device == "cuda" or device.startswith("cuda:")):
        return "cpu"
    return device


def force_cpu_device(original):
    """Wrap a constructor so `device` is never CUDA, and a CPU aligner is float32.

    `AlignRestore` defaults to float16. Kornia's `warp_affine` calls `grid_sample`, and the
    CPU kernel has no Half implementation. The same dtype is used for the erosion and the blur.
    """
    import torch

    def wrapped(self, *args, **kwargs):
        if len(args) >= 3:
            args = list(args)
            args[2] = as_cpu(args[2])
            args = tuple(args)
        if "device" in kwargs:
            kwargs["device"] = as_cpu(kwargs["device"])
        device = kwargs["device"] if "device" in kwargs else (args[2] if len(args) >= 3 else "cpu")
        on_cpu = (isinstance(device, torch.device) and device.type == "cpu") or str(device) == "cpu"
        if on_cpu:
            if len(args) >= 4:
                args = list(args)
                args[3] = torch.float32
                args = tuple(args)
            else:
                kwargs["dtype"] = torch.float32
        return original(self, *args, **kwargs)

    return wrapped


def install_cpu_devices():
    """Map CUDA tensor construction and `.to` / `.cuda` onto CPU. Returns the originals."""
    import torch

    saved = {
        "tensor": torch.tensor,
        "ones": torch.ones,
        "zeros": torch.zeros,
        "empty": torch.empty,
        "randn": torch.randn,
        "available": torch.cuda.is_available,
        "to": torch.Tensor.to,
        "cuda": torch.Tensor.cuda,
    }

    def _factory(original):
        def wrapped(*args, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = as_cpu(kwargs["device"])
            return original(*args, **kwargs)

        return wrapped

    torch.tensor = _factory(torch.tensor)
    torch.ones = _factory(torch.ones)
    torch.zeros = _factory(torch.zeros)
    torch.empty = _factory(torch.empty)
    torch.randn = _factory(torch.randn)
    torch.cuda.is_available = lambda: False

    def _to(self, *args, **kwargs):
        if args:
            args = (as_cpu(args[0]),) + tuple(args[1:])
        if "device" in kwargs:
            kwargs["device"] = as_cpu(kwargs["device"])
        return saved["to"](self, *args, **kwargs)

    def _cuda(self, *_args, **_kwargs):
        return saved["to"](self, "cpu")

    torch.Tensor.to = _to
    torch.Tensor.cuda = _cuda
    return saved


def restore_cpu_devices(saved) -> None:
    import torch

    torch.tensor = saved["tensor"]
    torch.ones = saved["ones"]
    torch.zeros = saved["zeros"]
    torch.empty = saved["empty"]
    torch.randn = saved["randn"]
    torch.cuda.is_available = saved["available"]
    torch.Tensor.to = saved["to"]
    torch.Tensor.cuda = saved["cuda"]


def _decord_fallback():
    import numpy as np

    decord = types.ModuleType("decord")
    decord.__spec__ = importlib.util.spec_from_loader("decord", loader=None)

    class Array:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, item):
            return Array(self.values[item])

        def asnumpy(self):
            return self.values

    class Audio(Array):
        def __init__(self, path, sample_rate=16000, mono=True):
            if not mono:
                raise ValueError("the reference fallback supports mono audio")
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn",
                                           "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"])
            super().__init__(np.frombuffer(raw, dtype="<f4")[None])

    class Video(Array):
        def __init__(self, path):
            super().__init__(_ffmpeg_io().read_native_video(path))

        def seek(self, index):
            if index != 0:
                raise ValueError("the reference reader only resets to frame zero")

    decord.AudioReader = Audio
    decord.VideoReader = Video
    return decord


def _install_shims() -> None:
    try:
        import decord
    except ModuleNotFoundError as exc:
        if exc.name != "decord":
            raise
        sys.modules["decord"] = _decord_fallback()

    deepcache = types.ModuleType("DeepCache")
    deepcache.__spec__ = importlib.util.spec_from_loader("DeepCache", loader=None)

    class _Refused:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("DeepCache is off for this comparison")

    deepcache.DeepCacheSDHelper = _Refused
    sys.modules["DeepCache"] = deepcache


def _redirect_cuda(ref: Path):
    import latentsync.pipelines.lipsync_pipeline as pipe
    import latentsync.utils.face_detector as detector
    import latentsync.whisper.audio2feature as audio

    pipe.LipsyncPipeline.to = lambda self, _device=None, **kwargs: self

    original_audio = audio.Audio2Feature.__init__

    def _audio_init(self, *args, **kwargs):
        kwargs["device"] = "cpu"
        original_audio(self, *args, **kwargs)

    audio.Audio2Feature.__init__ = _audio_init

    def _face_init(self, device="cpu"):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(
            allowed_modules=["detection", "landmark_2d_106"],
            root=str(ref / "checkpoints" / "auxiliary"),
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(512, 512))

    detector.FaceDetector.__init__ = _face_init
    detector.cuda_to_int = lambda _device: -1

    import latentsync.utils.affine_transform as affine

    affine.AlignRestore.__init__ = force_cpu_device(affine.AlignRestore.__init__)
    return install_cpu_devices()


def main() -> None:
    parser = argparse.ArgumentParser(description="Upstream LatentSync on CPU, with the shims above")
    parser.add_argument("--ref", type=Path, default=os.environ.get("LATENTSYNC_REF"))
    parser.add_argument("--whisper", type=Path)
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=1.5)
    args = parser.parse_args()
    if args.ref is None:
        parser.error("provide --ref or LATENTSYNC_REF")
    ref = args.ref.resolve()
    entry = ref / "scripts" / "inference.py"
    if not entry.is_file():
        raise SystemExit(f"upstream checkout not found at {ref}")
    video, audio, checkpoint = [Path(path).resolve(strict=True) for path in (args.video, args.audio, args.checkpoint)]
    whisper = (args.whisper or ref / "checkpoints/whisper/tiny.pt").resolve(strict=True)
    out = Path(args.out).resolve()
    extension = out.suffix[1:]
    if not extension.isascii() or not extension.isalnum():
        parser.error("--out needs a video filename extension")
    result = "result." + extension
    _install_shims()
    sys.path.insert(0, str(ref))
    saved = _redirect_cuda(ref)
    caller = Path.cwd()
    argv = sys.argv
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as directory:
            work = Path(directory)
            # Only fixed local filenames enter the upstream shell commands.
            for name in ("configs", "latentsync"):
                (work / name).symlink_to(ref / name, target_is_directory=True)
            (work / "checkpoints/whisper").mkdir(parents=True)
            (work / "checkpoints/whisper/tiny.pt").symlink_to(whisper)
            (work / "input_video").symlink_to(video)
            (work / "input_audio").symlink_to(audio)
            os.chdir(work)
            try:
                sys.argv = ["inference.py", "--unet_config_path", "configs/unet/stage2_512.yaml",
                            "--inference_ckpt_path", str(checkpoint), "--video_path", "input_video",
                            "--audio_path", "input_audio", "--video_out_path", result,
                            "--inference_steps", str(args.steps), "--guidance_scale", str(args.guidance),
                            "--seed", str(args.seed)]
                runpy.run_path(str(entry), run_name="__main__")
                os.replace(result, out)
            finally:
                os.chdir(caller)
    finally:
        sys.argv = argv
        sys.path.remove(str(ref))
        restore_cpu_devices(saved)


if __name__ == "__main__":
    main()
