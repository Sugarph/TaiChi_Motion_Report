"""Deterministic contact-sheet rendering for temporal-burst audit evidence."""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from ..frame_stream import WindowFrameObservation
from .burst_evidence import ArtifactDisposition, REGION_LANDMARK_INDICES


CELL_WIDTH = 160
CELL_HEIGHT = 240
IMAGE_HEIGHT = 180
SHEET_SIZE = (11 * CELL_WIDTH, CELL_HEIGHT)

_REGION_COLORS = {
    "head": (255, 210, 40),
    "torso": (80, 220, 255),
    "left_arm": (255, 120, 80),
    "right_arm": (100, 255, 120),
    "left_leg": (210, 120, 255),
    "right_leg": (255, 120, 210),
}


def _sanitize_message(exc: Exception) -> str:
    message = " ".join(str(exc).split()) or "exception message unavailable"
    message = re.sub(r"[A-Za-z]:\\[^\s]+", "<path>", message)
    return message[:240]


def _save_png(image, target: Path) -> None:
    """Claim ``target`` without overwrite after a complete same-directory write."""

    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w+b",
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            image.save(handle, format="PNG", optimize=False, compress_level=9)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _rgb_image(observation: WindowFrameObservation):
    from PIL import Image

    values = observation.observation.values
    if not isinstance(values, np.ndarray):
        raise TypeError("RGB values must be a numpy array")
    if values.dtype != np.uint8 or values.shape != (
        observation.observation.height,
        observation.observation.width,
        3,
    ):
        raise ValueError("RGB values must be uint8 height x width x 3")
    return Image.fromarray(values).convert("RGB").resize((CELL_WIDTH, IMAGE_HEIGHT))


def _draw_candidate(draw, candidate) -> None:
    box = candidate.normalized_box
    if box is not None:
        left = int(box.left * CELL_WIDTH)
        top = int(box.top * IMAGE_HEIGHT)
        draw.rectangle(
            (
                left,
                top,
                int(box.right * CELL_WIDTH),
                int(box.bottom * IMAGE_HEIGHT),
            ),
            outline=(255, 255, 255),
            width=1,
        )
        draw.text((left + 2, top + 2), f"c{candidate.raw_detection_index}", fill=(255, 255, 255))
    for support in candidate.landmark_support_diagnostics:
        if not support.accepted or support.x is None or support.y is None:
            continue
        region = next(
            (
                region_id
                for region_id, indices in REGION_LANDMARK_INDICES.items()
                if support.index in indices
            ),
            "torso",
        )
        x = int(support.x * CELL_WIDTH)
        y = int(support.y * IMAGE_HEIGHT)
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=_REGION_COLORS[region])


def _render_sheet(observations, measurement):
    from PIL import Image, ImageDraw, ImageFont

    if tuple(item.offset for item in observations) != tuple(range(-5, 6)):
        raise ValueError("contact sheet requires exact offsets -5 through 5")
    if tuple(item.offset for item in measurement.frames) != tuple(range(-5, 6)):
        raise ValueError("measurement frames must align with contact sheet observations")
    sheet = Image.new("RGB", SHEET_SIZE, (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for position, (observation, frame) in enumerate(zip(observations, measurement.frames, strict=True)):
        cell_x = position * CELL_WIDTH
        image = _rgb_image(observation)
        sheet.paste(image, (cell_x, 0))
        cell_draw = ImageDraw.Draw(sheet)
        for candidate in frame.grouping.candidates if frame.grouping is not None else ():
            local = ImageDraw.Draw(image)
            _draw_candidate(local, candidate)
        sheet.paste(image, (cell_x, 0))
        if frame.offset == 0:
            cell_draw.rectangle(
                (cell_x + 1, 1, cell_x + CELL_WIDTH - 2, IMAGE_HEIGHT - 2),
                outline=(255, 40, 40),
                width=3,
            )
        status = frame.decision.status if frame.decision is not None else frame.inference_status
        cell_draw.text((cell_x + 4, 184), f"{frame.offset:+d} {status}", fill=(255, 255, 255), font=font)
        cell_draw.text(
            (cell_x + 4, 198),
            f"raw={frame.raw_hypothesis_count}",
            fill=(220, 220, 220),
            font=font,
        )
        reasons = frame.decision.reasons if frame.decision is not None else frame.diagnostic_codes
        cell_draw.text(
            (cell_x + 4, 212),
            (reasons[0] if reasons else "no_reason")[:24],
            fill=(190, 190, 190),
            font=font,
        )
    wording = {
        "temporally_supported_candidate": "temporally supported candidate in this burst",
        "persistent_competition": "persistent competition at anchor",
        "unresolved": "unresolved",
    }[measurement.trace.outcome]
    draw.text((4, 228), wording, fill=(255, 255, 255), font=font)
    return sheet


def render_burst_contact_sheet(
    observations: tuple[WindowFrameObservation, ...],
    measurement,
    owned_root: Path,
) -> ArtifactDisposition:
    """Attempt one required, contained contact sheet and return total evidence."""

    target: Path | None = None
    claimed = False
    try:
        root = Path(owned_root).resolve()
        anchor_id = measurement.anchor.anchor_id
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", anchor_id) is None:
            raise ValueError("anchor identifier is unsafe")
        relative = Path("contact_sheets") / f"{anchor_id}.png"
        target = (root / relative).resolve()
        if root not in target.parents:
            raise ValueError("contact sheet path escapes the owned root")
        if target.exists():
            raise FileExistsError("contact sheet target already exists")
        sheet = _render_sheet(observations, measurement)
        _save_png(sheet, target)
        claimed = True
        digest = sha256(target.read_bytes()).hexdigest()
        from PIL import Image

        with Image.open(target) as verified:
            if verified.mode != "RGB" or verified.size != SHEET_SIZE:
                raise ValueError("contact sheet verification failed")
            verified.load()
        return ArtifactDisposition(
            status="written",
            path=relative.as_posix(),
            sha256=digest,
        )
    except Exception as exc:
        if claimed and target is not None and target.exists():
            target.unlink(missing_ok=True)
        return ArtifactDisposition(
            status="failed",
            error_code="artifact_collision"
            if isinstance(exc, FileExistsError)
            else "contact_sheet_render_failed",
            exception_type=type(exc).__name__,
            sanitized_message=_sanitize_message(exc),
        )


__all__ = ["CELL_HEIGHT", "CELL_WIDTH", "SHEET_SIZE", "render_burst_contact_sheet"]
