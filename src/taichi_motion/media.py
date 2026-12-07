"""Lossless depth and bounded preview-media primitives.

The functions here are intentionally backend-neutral.  They accept decoded
arrays/timestamps from a selected extractor and never open or mutate a sensor
bag.  Optional preview dependencies are imported lazily so the inspection
package remains importable without the ``preview`` extra.
"""

from __future__ import annotations

import csv
import math
from operator import index as _index
from pathlib import Path
from typing import Iterable, Sequence


def _numpy():
    import numpy as np

    return np


def _destination(path: Path, suffix: str | None = None) -> Path:
    destination = Path(path)
    if suffix is not None:
        destination = destination.with_suffix(suffix)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def save_raw_depth(array, path_without_suffix: Path) -> Path:
    """Save depth without changing its numeric values.

    Any byte-order variant of unsigned 16-bit two-dimensional depth is written
    as a native 16-bit PNG; every other real numeric dtype is written to
    NumPy's lossless ``.npy`` format. The destination is collision-safe and is
    never silently overwritten. Non-numeric and complex arrays are rejected
    before a destination is allocated.
    """

    np = _numpy()
    values = np.asarray(array)
    if values.dtype.kind not in "iuf":
        raise ValueError("depth array must have a real numeric dtype")
    if values.dtype.kind == "u" and values.dtype.itemsize == 2 and values.ndim == 2:
        destination = _destination(Path(path_without_suffix), ".png")
        from PIL import Image

        # Pillow's I;16 mode is a lossless 16-bit grayscale PNG. Converting to
        # the host-native uint16 dtype first handles both little- and
        # big-endian input without changing numeric values.
        png_values = np.asarray(values, dtype=np.uint16)
        Image.fromarray(png_values).save(destination, format="PNG")
        return destination

    destination = _destination(Path(path_without_suffix), ".npy")
    np.save(destination, values, allow_pickle=False)
    return destination


def _visualization_limits(array) -> tuple[float, float]:
    np = _numpy()
    values = np.asarray(array)
    if values.ndim != 2:
        raise ValueError("depth visualization requires a two-dimensional array")
    if values.dtype.kind not in "biuf":
        raise TypeError("depth visualization requires a numeric array")
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("depth visualization has no finite values")
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        raise ValueError("depth visualization limits must be finite")
    return minimum, maximum


def save_depth_visualization(array, path: Path) -> Path:
    """Write an independent colorized PNG and record its display limits.

    ``visualization_min`` and ``visualization_max`` are stored as PNG text
    metadata and can be read with :func:`read_visualization_limits`.  The raw
    input array is never rewritten or scaled in place.
    """

    np = _numpy()
    values = np.asarray(array)
    minimum, maximum = _visualization_limits(values)
    finite_values = np.isfinite(values)
    normalized = np.zeros(values.shape, dtype=np.float32)
    denominator = maximum - minimum
    if denominator == 0:
        denominator = 1.0
    normalized[finite_values] = np.clip(
        (values[finite_values].astype(np.float64) - minimum) / denominator,
        0.0,
        1.0,
    )

    # Matplotlib is part of the preview extra and gives a readable, perceptual
    # color map while Pillow handles the actual PNG write and metadata.
    from matplotlib import colormaps
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    rgb = (colormaps["viridis"](normalized, bytes=True)[..., :3]).astype(np.uint8)
    destination = _destination(Path(path))
    metadata = PngInfo()
    metadata.add_text("visualization_min", repr(minimum))
    metadata.add_text("visualization_max", repr(maximum))
    # Short aliases are useful to readers that call these limits depth bounds.
    metadata.add_text("depth_min", repr(minimum))
    metadata.add_text("depth_max", repr(maximum))
    Image.fromarray(rgb).save(destination, format="PNG", pnginfo=metadata)
    return destination


def read_visualization_limits(path: Path) -> tuple[float, float]:
    """Read the finite limits recorded by :func:`save_depth_visualization`."""

    from PIL import Image

    with Image.open(Path(path)) as image:
        try:
            minimum = float(image.info["visualization_min"])
            maximum = float(image.info["visualization_max"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("visualization PNG has no recorded limits") from exc
    if not math.isfinite(minimum) or not math.isfinite(maximum) or maximum < minimum:
        raise ValueError("visualization PNG contains invalid limits")
    return minimum, maximum


def _validated_timestamps(timestamps: Iterable[int]) -> list[int]:
    values: list[int] = []
    for position, timestamp in enumerate(timestamps):
        if isinstance(timestamp, bool):
            raise TypeError(f"timestamps[{position}] must be an integer")
        try:
            converted = int(_index(timestamp))
        except TypeError as exc:
            raise TypeError(f"timestamps[{position}] must be an integer") from exc
        if values and converted <= values[-1]:
            raise ValueError("timestamps must be strictly increasing")
        values.append(converted)
    if not values:
        raise ValueError("at least one timestamp is required")
    return values


def write_timestamp_intervals(timestamps: Sequence[int], path: Path) -> Path:
    """Write sensor timestamps and inter-frame intervals as UTF-8 CSV."""

    values = _validated_timestamps(timestamps)
    destination = _destination(Path(path))
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("index", "timestamp_ns", "interval_ns", "interval_s"))
        for index, timestamp in enumerate(values):
            if index == 0:
                writer.writerow((index, timestamp, "", ""))
                continue
            interval_ns = timestamp - values[index - 1]
            writer.writerow((index, timestamp, interval_ns, f"{interval_ns / 1_000_000_000:.9f}"))
    return destination


def plot_timestamp_intervals(timestamps: Sequence[int], path: Path) -> Path:
    """Plot inter-frame sensor intervals and save a deterministic PNG."""

    values = _validated_timestamps(timestamps)
    destination = _destination(Path(path))
    intervals = [
        (values[index] - values[index - 1]) / 1_000_000_000
        for index in range(1, len(values))
    ]

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    if intervals:
        axis.plot(range(1, len(values)), intervals, marker=".", linewidth=1)
    axis.set_title("Sensor timestamp intervals")
    axis.set_xlabel("Frame index")
    axis.set_ylabel("Interval (s)")
    axis.grid(True, alpha=0.25)
    figure.savefig(destination, format="png", dpi=150)
    plt.close(figure)
    return destination


def _normalize_video_frame(frame):
    np = _numpy()
    values = np.asarray(frame)
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    if values.ndim != 3 or values.shape[2] not in (3, 4):
        raise ValueError("video frames must be HxWx3, HxWx4, or grayscale HxW")
    if values.shape[2] == 4:
        values = values[..., :3]
    if values.dtype != np.uint8:
        if np.issubdtype(values.dtype, np.floating):
            scale = 255.0 if float(np.nanmax(values, initial=0.0)) <= 1.0 else 1.0
            values = np.clip(values * scale, 0.0, 255.0)
        else:
            values = np.clip(values, 0, 255)
        values = values.astype(np.uint8)
    return np.ascontiguousarray(values)


def _remove_partial(path: Path, primary_error: Exception | None = None) -> None:
    """Remove a newly-created destination without masking the primary error."""

    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup_error:
        if primary_error is None:
            raise
        primary_error.add_note(f"could not remove partial preview {path}: {cleanup_error}")


def write_preview_video(frames: Iterable, path: Path, fps: float) -> Path:
    """Encode RGB frames as H.264/yuv420p with a fast-start MP4 layout."""

    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise TypeError("fps must be a real number")
    if not math.isfinite(float(fps)) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    normalized = [_normalize_video_frame(frame) for frame in frames]
    if not normalized:
        raise ValueError("at least one video frame is required")
    height, width = normalized[0].shape[:2]
    if height < 2 or width < 2 or height % 2 or width % 2:
        raise ValueError("yuv420p video frames require positive even dimensions")
    if any(frame.shape != normalized[0].shape for frame in normalized[1:]):
        raise ValueError("all video frames must have identical dimensions")

    destination = _destination(Path(path))
    import imageio.v2 as imageio

    writer = None
    try:
        writer = imageio.get_writer(
            str(destination),
            format="FFMPEG",
            mode="I",
            fps=float(fps),
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=None,
            output_params=["-movflags", "+faststart"],
            ffmpeg_log_level="error",
        )
        for frame in normalized:
            writer.append_data(frame)
    except Exception as primary_error:
        if writer is not None:
            try:
                writer.close()
            except Exception as close_error:
                # The append/get_writer exception is the actionable failure;
                # retain it while recording a finalization failure as context.
                primary_error.add_note(f"writer close failed during cleanup: {close_error}")
        _remove_partial(destination, primary_error)
        raise
    else:
        try:
            # Closing is ffmpeg finalization, not optional housekeeping. A
            # close error must be treated like any other failed encode.
            writer.close()
        except Exception as close_error:
            _remove_partial(destination, close_error)
            raise

    try:
        verify_media(destination, expected_frames=len(normalized))
        with imageio.get_reader(str(destination)) as reader:
            metadata = reader.get_meta_data()
        codec = str(metadata.get("codec", "")).lower()
        if "264" not in codec and "h264" not in codec:
            raise RuntimeError(f"preview video codec is not H.264: {codec or 'unknown'}")
        payload = destination.read_bytes()
        if b"moov" not in payload or b"mdat" not in payload or payload.index(b"moov") > payload.index(b"mdat"):
            raise RuntimeError("preview video is not fast-start (moov atom follows mdat)")
    except Exception as verification_error:
        _remove_partial(destination, verification_error)
        raise
    return destination


def verify_media(path: Path, expected_frames: int | None = None) -> None:
    """Reopen media through ImageIO and verify it has readable frames."""

    if expected_frames is not None:
        if isinstance(expected_frames, bool) or not isinstance(expected_frames, int):
            raise TypeError("expected_frames must be an integer or None")
        if expected_frames <= 0:
            raise ValueError("expected_frames must be positive")
    media_path = Path(path)
    if not media_path.is_file():
        raise FileNotFoundError(media_path)
    import imageio.v2 as imageio

    reader = None
    try:
        reader = imageio.get_reader(str(media_path))
        metadata = reader.get_meta_data()
        if not isinstance(metadata, dict):
            raise RuntimeError(f"could not read media metadata: {media_path}")
        try:
            frame_count = int(reader.count_frames())
        except Exception:
            frame_count = 0
            for _index, _frame in enumerate(reader):
                frame_count += 1
        if frame_count <= 0:
            raise RuntimeError(f"media contains no readable frames: {media_path}")
        reader.get_data(0)
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ValueError, RuntimeError)):
            raise
        raise RuntimeError(f"could not reopen media: {media_path}") from exc
    finally:
        if reader is not None:
            reader.close()
    if expected_frames is not None and frame_count != expected_frames:
        raise ValueError(
            f"media frame count {frame_count} does not match expected frame count {expected_frames}"
        )


# Explicit aliases keep the primitive discoverable to backend code that uses
# either ``save_*`` or ``write_*`` naming without duplicating implementations.
save_video = write_preview_video
write_video = write_preview_video
write_h264_video = write_preview_video
save_h264_video = write_preview_video
encode_preview_video = write_preview_video
write_timestamp_csv = write_timestamp_intervals
save_timestamp_intervals_csv = write_timestamp_intervals
save_timestamp_plot = plot_timestamp_intervals


__all__ = [
    "plot_timestamp_intervals",
    "read_visualization_limits",
    "encode_preview_video",
    "save_depth_visualization",
    "save_h264_video",
    "save_raw_depth",
    "save_timestamp_intervals_csv",
    "save_timestamp_plot",
    "save_video",
    "verify_media",
    "write_h264_video",
    "write_preview_video",
    "write_timestamp_csv",
    "write_timestamp_intervals",
    "write_video",
]
