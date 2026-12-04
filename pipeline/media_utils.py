"""Shared ffmpeg helpers (bundled ffmpeg via imageio-ffmpeg)."""
from pathlib import Path
import subprocess

from pipeline.shot_selector import require


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def audio_duration(path):
    require(Path(path).is_file(), "TTS 音频不存在")
    # Count decoded samples, rather than trust a caller's estimate or MP3 bitrate header.
    result = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "0:a:0",
                             "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"],
                            capture_output=True, timeout=180)
    require(result.returncode == 0 and bool(result.stdout), "无法解码 TTS 音频")
    return len(result.stdout) / (48000 * 2)
