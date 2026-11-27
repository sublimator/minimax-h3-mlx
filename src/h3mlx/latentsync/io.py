"""LatentSync media IO. Rendering uses the reference's 25 fps input transcode and two output encodes."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

FPS = 25
AUDIO_RATE = 16000


def _ffmpeg(*args, data=None):
    return subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-nostdin", *map(str, args)],
        input=data, stdout=subprocess.PIPE, check=True,
    ).stdout


def probe(path: str) -> dict:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
               "-show_format", "-of", "json", path]
    info = json.loads(subprocess.check_output(command))
    if not info.get("streams"):
        raise ValueError(f"no video stream in {path}")
    video = info["streams"][0]
    return {"width": int(video["width"]), "height": int(video["height"]),
            "duration": float(info["format"].get("duration", 0.0))}


def read_native_video(path: str) -> np.ndarray:
    """Decode the displayed RGB frames, preserving their count and orientation."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"no video frames decoded from {path}")
    return np.stack(frames)


def read_video(path: str) -> np.ndarray:
    """Transcode the first video stream at 25 fps/CRF 18, then decode its display geometry."""
    with tempfile.TemporaryDirectory() as directory:
        clip = Path(directory) / "video.mp4"
        _ffmpeg("-i", path, "-map", "0:v:0", "-an", "-r", FPS, "-c:v", "libx264", "-crf", 18, clip)
        return read_native_video(str(clip))


def read_audio(path: str) -> np.ndarray:
    """Whisper file conditioning: signed 16-bit PCM at 16 kHz mono, normalized to float32."""
    raw = _ffmpeg("-i", path, "-vn", "-ac", 1, "-ar", AUDIO_RATE, "-f", "s16le", "-")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def write_video(path: str, frames: np.ndarray, audio_path: str, fps: int = FPS) -> None:
    """Keep all rendered frames and mux one mono 16 kHz track clipped to their duration."""
    frames = np.ascontiguousarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not len(frames):
        raise ValueError("frames must be a nonempty uint8 (n, h, w, 3) array")
    height, width = frames.shape[1:3]
    samples = len(frames) * AUDIO_RATE // fps
    destination = Path(path)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        video = Path(directory) / "video.mp4"
        result = Path(directory) / ("output" + destination.suffix)
        audio = Path(directory) / "audio.wav"
        _ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", fps, "-i", "-",
                "-c:v", "libx264", "-crf", 13, "-pix_fmt", "yuv420p", video, data=memoryview(frames))
        _ffmpeg("-i", audio_path, "-vn", "-af", f"aresample={AUDIO_RATE},atrim=end_sample={samples}",
                "-ar", AUDIO_RATE, "-ac", 1, "-c:a", "pcm_s16le", audio)
        _ffmpeg("-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-crf", 18, "-c:a", "aac", "-q:a", 0, result)
        os.replace(result, destination)
