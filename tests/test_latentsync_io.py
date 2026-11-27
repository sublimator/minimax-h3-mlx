"""ffmpeg read and write: 25 fps frames, 16 kHz mono audio, and a muxed round trip."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from h3mlx.latentsync.io import AUDIO_RATE, FPS, read_audio, read_video, write_video


def _clip(path, frames: int, rate: int, hz: int):
    seconds = frames / rate
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=red:s=32x24:r={rate}:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={hz}:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path,
        ],
        check=True,
    )


def test_read_resamples_to_25_fps_and_16_khz():
    with tempfile.TemporaryDirectory() as directory:
        src = str(Path(directory) / "in.mp4")
        _clip(src, frames=10, rate=10, hz=8000)
        video = read_video(src)
        audio = read_audio(src)
    assert video.shape[0] == 25  # 1 second at 10 fps becomes 25
    assert video.shape[1:] == (24, 32, 3)
    assert video.dtype == np.uint8
    assert abs(len(audio) - AUDIO_RATE) < 800  # aac framing, about one second
    assert audio.dtype == np.float32


def test_write_muxes_the_source_audio():
    with tempfile.TemporaryDirectory() as directory:
        src = str(Path(directory) / "in.mp4")
        out = str(Path(directory) / "out.mp4")
        _clip(src, frames=FPS, rate=FPS, hz=AUDIO_RATE)
        frames = read_video(src)
        write_video(out, frames, src)
        again = read_video(out)
        sound = read_audio(out)
    assert again.shape == frames.shape
    assert abs(len(sound) - AUDIO_RATE) < 800


def test_rotation_audio_quantization_and_mux_tail(tmp_path):
    import json
    from h3mlx.latentsync.io import read_native_video

    def ff(*args):
        return subprocess.check_output(["ffmpeg", "-nostdin", "-y", "-v", "error", *map(str, args)])
    src, rotated = tmp_path / "src.mp4", tmp_path / "rotated.mp4"
    ff("-f", "lavfi", "-i", "color=blue:s=64x32:r=25:d=0.12", "-vf",
       "drawbox=x=0:y=0:w=32:h=32:color=red:t=fill", str(src))
    ff("-display_rotation:v:0", "90", "-i", src, "-c", "copy", rotated)
    frames = read_video(str(rotated))
    assert frames.shape == (3, 64, 32, 3)
    assert frames[0, 8, 8, 2] > 200 and frames[0, 48, 8, 0] > 200
    sound, out = tmp_path / "stereo.wav", tmp_path / "out.mp4"
    ff("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.08", "-ac", 2, sound)
    raw = ff("-i", sound, "-ac", 1, "-ar", 16000, "-f", "s16le", "-")
    np.testing.assert_array_equal(read_audio(str(sound)), np.frombuffer(raw, "<i2").astype(np.float32)/32768)
    write_video(str(out), frames, str(sound))
    assert len(read_native_video(str(out))) == 3
    streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-of", "json",
                         "-select_streams", "a", "-show_streams", str(out)]))["streams"]
    assert len(streams) == 1 and streams[0]["channels"] == 1 and streams[0]["sample_rate"] == "16000"
