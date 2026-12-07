"""Read RGB presentation frames without inventing a sensor clock.

The legacy FrameObservation timestamp slot carries MP4 PTS in nanoseconds;
header time is absent and every frame is tagged mp4_presentation_time. These
observations must not be published as ROS extraction generations.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from ..frame_stream import FrameObservation


def sha256(path: Path) -> str:
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


@dataclass(frozen=True)
class VideoTiming:
    time_base: str
    pts: tuple[int, ...]
    timestamps_ns: tuple[int, ...]
    width: int
    height: int


def parse_showinfo(log: str) -> VideoTiming:
    bases = re.findall(r'config in time_base:\s*(\d+/\d+)', log)
    rows = re.findall(r'\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\bs:(\d+)x(\d+)', log)
    if len(set(bases)) != 1 or not rows:
        raise ValueError('missing or changing decoded video timing')
    base = Fraction(bases[0])
    indices, pts, widths, heights = zip(*(tuple(map(int, row)) for row in rows))
    if indices != tuple(range(len(rows))) or len(set(widths)) != 1 or len(set(heights)) != 1:
        raise ValueError('noncontiguous frames or changing image dimensions')
    ns = tuple(round(p * base * 1_000_000_000) for p in pts)
    if base <= 0 or ns[0] < 0 or any(b <= a for a, b in zip(ns, ns[1:])):
        raise ValueError('presentation timestamps must be nonnegative and strictly increasing')
    ms = tuple(n // 1_000_000 for n in ns)
    if any(b <= a for a, b in zip(ms, ms[1:])):
        raise ValueError('presentation timestamps must be increasing at MediaPipe millisecond precision')
    return VideoTiming(bases[0], pts, ns, widths[0], heights[0])


def probe_video(path: Path) -> VideoTiming:
    import imageio_ffmpeg
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner',
        '-loglevel', 'info', '-xerror', '-threads', '2', '-copyts', '-i', str(path),
        '-map', '0:v:0', '-an', '-vf', 'showinfo', '-vsync', '0', '-f', 'null', '-'],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
    return parse_showinfo(result.stderr.decode('utf-8', errors='replace'))


def iter_video_frames(path: Path, timing: VideoTiming):
    """Decode every frame; reject count mismatch. Consumer owns source hash audit."""
    import imageio_ffmpeg
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
        '-xerror', '-threads', '2', '-copyts', '-i', str(path), '-map', '0:v:0',
        '-an', '-vsync', '0', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    with tempfile.TemporaryFile() as error:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=error)
        try:
            size = timing.width * timing.height * 3
            for index, ns in enumerate(timing.timestamps_ns):
                data = process.stdout.read(size)
                if len(data) != size:
                    raise ValueError(f'RGB/PTS frame count mismatch at frame {index}')
                yield FrameObservation(topic='mp4:video:0', msgtype='decoded_rgb',
                    bag_timestamp_ns=ns, header_timestamp_ns=None, encoding='rgb8',
                    width=timing.width, height=timing.height,
                    values=np.frombuffer(data, np.uint8).reshape(timing.height, timing.width, 3),
                    diagnostic_codes=('mp4_presentation_time',), frame_index=index,
                    message_index=index, sample_stride=1)
            if process.stdout.read(1):
                raise ValueError('RGB contains more frames than PTS inventory')
            if process.wait() != 0:
                error.seek(0)
                raise RuntimeError(error.read().decode('utf-8', errors='replace'))
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
