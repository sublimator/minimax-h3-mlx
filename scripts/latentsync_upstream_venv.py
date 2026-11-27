"""Build the pinned CPU reference environment and print its run command."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

def substituted_requirements(text: str) -> str:
    """The pinned requirements, with the macOS lines replaced."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--extra-index-url"):
            continue
        if stripped.startswith("decord"):
            continue
        if stripped.startswith("onnxruntime-gpu"):
            lines.append("onnxruntime==1.21.0")
            continue
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


def python_for_venv(finder=shutil.which) -> str:
    """mediapipe==0.10.11 publishes no cp312 wheel."""
    found = finder("python3.11")
    if found:
        return found
    if finder("uv"):
        try:
            located = subprocess.check_output(["uv", "python", "find", "3.11"], text=True).strip()
        except subprocess.CalledProcessError:
            located = ""
        if located:
            return located
    raise SystemExit("upstream-venv needs Python 3.11 (mediapipe==0.10.11 has no cp312 wheel)")


def wrapper_command(python, ref, video, audio, out, checkpoint, whisper):
    script = Path(__file__).with_name("latentsync_upstream.py").resolve()
    args = [python, "-u", script, "--ref", ref, "--video", video, "--audio", audio,
            "--out", out, "--checkpoint", checkpoint, "--whisper", whisper]
    return shlex.join([str(arg) for arg in args])


def _python_version(python: Path) -> str:
    out = subprocess.check_output(
        [str(python), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
        text=True,
    )
    return out.strip()


def build(ref: Path, dest: Path) -> None:
    """Create `dest` on Python 3.11, install the pins, in the target environment."""
    requirements = ref / "requirements.txt"
    if not requirements.is_file():
        raise SystemExit(f"upstream requirements not found at {requirements}")
    if shutil.which("uv") is None:
        raise SystemExit("uv is required to build the upstream venv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    python = dest / "bin" / "python"
    if python.is_file() and _python_version(python) != "3.11":
        raise SystemExit(f"{dest} already contains a different Python version")
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", python_for_venv(), str(dest)], check=True)
    pinned = dest / "requirements-macos.txt"
    pinned.write_text(substituted_requirements(requirements.read_text()))
    subprocess.run(["uv", "pip", "install", "--python", str(python), "-r", str(pinned)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--print", action="store_true", help="print the command without installing")
    for name in ("video", "audio", "out", "checkpoint", "whisper"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    paths = [args.video, args.audio, args.out, args.checkpoint, args.whisper]
    if (args.print or any(paths)) and not all(paths):
        parser.error("the run command needs --video --audio --out --checkpoint --whisper")
    if not args.print:
        build(args.ref, args.venv)
    if all(paths):
        print(wrapper_command(args.venv / "bin/python", args.ref, *paths))


if __name__ == "__main__":
    main()
