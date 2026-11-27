"""Prepare the detector pack or print matched port and reference commands."""

import argparse
import hashlib
import os
import shlex
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from h3mlx.latentsync.faces import BUFFALO_L_SHA256, BUFFALO_L_URL
from latentsync_upstream_venv import wrapper_command


def _verify(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != BUFFALO_L_SHA256:
        raise ValueError(f"buffalo_l SHA-256 mismatch at {path}: {digest}")
    return digest


def buffalo(root: Path) -> str:
    models = root.expanduser() / "models"
    models.mkdir(parents=True, exist_ok=True)
    archive = models / "buffalo_l.zip"
    with tempfile.TemporaryDirectory(dir=models) as directory:
        temporary = Path(directory)
        if archive.exists():
            digest = _verify(archive)
        else:
            part = temporary / "pack.zip"
            urllib.request.urlretrieve(BUFFALO_L_URL, part)
            digest = _verify(part)
            os.replace(part, archive)
        # InsightFace downloads again if only the archive exists. Publish a complete model directory.
        dest = models / "buffalo_l"
        if not dest.is_dir():
            extracted = temporary / "models"
            with zipfile.ZipFile(archive) as pack:
                pack.extractall(extracted)
            try:
                extracted.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    print(f"{digest}  {archive}")
    return digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("buffalo")
    pack.add_argument("--root", type=Path, default=os.environ.get("INSIGHTFACE_HOME", "~/.insightface"))
    clip = actions.add_parser("clip")
    for name in ("video", "audio", "weights-dir", "port-out", "upstream-out", "venv", "ref", "checkpoint"):
        clip.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    if args.action == "buffalo":
        buffalo(args.root)
        return
    port_script = Path(__file__).with_name("run_latentsync.py").resolve()
    command = ["uv", "run", "--extra", "latentsync", "python", port_script, "--video", args.video, "--audio",
               args.audio, "--out", args.port_out, "--weights-dir", args.weights_dir]
    print(shlex.join([str(arg) for arg in command]))
    print(wrapper_command(args.venv / "bin/python", args.ref, args.video, args.audio, args.upstream_out,
                          args.checkpoint, args.weights_dir / "whisper/tiny.pt"))


if __name__ == "__main__":
    main()
