"""Read-only RealSense playback metadata validation.

The RealSense SDK can open a recorded ``.bag`` without a connected camera.
This adapter deliberately stops at profile and calibration metadata: it does
not wait for frames, decode payloads, or write anything next to the source.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .models import CalibrationInfo, Diagnostic, StreamInfo

try:  # The dependency is installed only after RealSense evidence selects it.
    import pyrealsense2 as rs
except ImportError:  # pragma: no cover - exercised in environments without the extra
    rs = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class RealSenseInspection:
    """Normalized observations from one RealSense playback attempt."""

    streams: tuple[StreamInfo, ...]
    calibration: CalibrationInfo
    device_info: dict[str, str]
    diagnostics: tuple[Diagnostic, ...]

    @property
    def intrinsics(self) -> tuple[dict[str, object], ...]:
        """Expose intrinsics directly for small adapter consumers."""

        return self.calibration.intrinsics

    @property
    def extrinsics(self) -> tuple[dict[str, object], ...]:
        """Expose extrinsics directly for small adapter consumers."""

        return self.calibration.extrinsics

    @property
    def depth_scale(self) -> float | None:
        """Expose the depth scale directly for small adapter consumers."""

        return self.calibration.depth_scale


@dataclass(frozen=True, slots=True)
class _ProfileObservation:
    """A profile and the stable labels gathered from it."""

    profile: object
    kind: str
    source: str
    stream_index: int | None
    unique_id: int | None
    video_profile: object | None


_CAMERA_INFO_FIELDS = (
    "name",
    "serial_number",
    "firmware_version",
    "product_line",
    "physical_port",
    "usb_type_descriptor",
)


def _diagnostic(
    code: str,
    message: str,
    path: Path,
    *,
    severity: str = "warning",
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=severity,
        message=message,
        backend="pyrealsense2",
        source=str(path),
    )


def _enum_label(value: object) -> str:
    """Return a lower-case SDK enum label without relying on enum classes."""

    name = getattr(value, "name", None)
    if name is not None:
        return str(name).lower()
    text = str(value).strip().strip("<>")
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    if ":" in text:
        text = text.rsplit(":", 1)[-1]
    return text.lower()


def _safe_int(value: object) -> int | None:
    try:
        if isinstance(value, bool):
            return None
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_float(value: object) -> float | None:
    try:
        if isinstance(value, bool):
            return None
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _json_value(value: object) -> object:
    """Convert SDK tuple/enum values to report-friendly primitive values."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    name = getattr(value, "name", None)
    if name is not None:
        return str(name)
    try:
        return list(value)  # type: ignore[arg-type]
    except TypeError:
        return str(value)


def _profile_value(profile: object, method_name: str) -> object | None:
    value = getattr(profile, method_name, None)
    if callable(value):
        return value()
    return value


def _video_profile(profile: object) -> object | None:
    """Return a video view when the SDK says the profile supports one."""

    check = getattr(profile, "is_video_stream_profile", None)
    if callable(check):
        if not bool(check()):
            return None
    converter = getattr(profile, "as_video_stream_profile", None)
    if not callable(converter):
        return None
    return converter()


def _profile_observation(profile: object) -> _ProfileObservation:
    stream_type = _profile_value(profile, "stream_type")
    kind = _enum_label(stream_type) if stream_type is not None else "unknown"
    stream_name = _profile_value(profile, "stream_name")
    source = str(stream_name) if stream_name not in (None, "") else kind
    stream_index = _safe_int(_profile_value(profile, "stream_index"))
    unique_id = _safe_int(_profile_value(profile, "unique_id"))
    return _ProfileObservation(
        profile=profile,
        kind=kind,
        source=source,
        stream_index=stream_index,
        unique_id=unique_id,
        video_profile=_video_profile(profile),
    )


def _intrinsics_dict(observation: _ProfileObservation, intrinsics: object) -> dict[str, object]:
    result: dict[str, object] = {
        "kind": observation.kind,
        "source": observation.source,
    }
    if observation.stream_index is not None:
        result["stream_index"] = observation.stream_index
    if observation.unique_id is not None:
        result["unique_id"] = observation.unique_id
    for field in ("width", "height", "ppx", "ppy", "fx", "fy", "model", "coeffs"):
        value = getattr(intrinsics, field, None)
        if value is not None:
            result[field] = _json_value(value)
    return result


def _extrinsics_dict(
    source: _ProfileObservation,
    target: _ProfileObservation,
    extrinsics: object,
) -> dict[str, object]:
    result: dict[str, object] = {
        "source": source.source,
        "target": target.source,
        "source_kind": source.kind,
        "target_kind": target.kind,
    }
    for field in ("rotation", "translation"):
        value = getattr(extrinsics, field, None)
        if value is not None:
            result[field] = _json_value(value)
    if source.stream_index is not None:
        result["source_stream_index"] = source.stream_index
    if target.stream_index is not None:
        result["target_stream_index"] = target.stream_index
    return result


def _stream_info(
    observation: _ProfileObservation,
    diagnostics: list[Diagnostic],
    path: Path,
) -> StreamInfo:
    profile = observation.profile
    pixel_format: str | None = None
    fps: float | None = None
    try:
        raw_format = _profile_value(profile, "format")
        if raw_format is not None:
            pixel_format = _enum_label(raw_format)
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                "stream_profile_failed",
                f"could not read {observation.kind} stream format: {exc}",
                path,
            )
        )
    try:
        fps = _safe_float(_profile_value(profile, "fps"))
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                "stream_profile_failed",
                f"could not read {observation.kind} stream rate: {exc}",
                path,
            )
        )

    width: int | None = None
    height: int | None = None
    if observation.video_profile is not None:
        try:
            width = _safe_int(_profile_value(observation.video_profile, "width"))
            height = _safe_int(_profile_value(observation.video_profile, "height"))
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "stream_profile_failed",
                    f"could not read {observation.kind} stream resolution: {exc}",
                    path,
                )
            )

    return StreamInfo(
        kind=observation.kind,
        source=observation.source,
        width=width,
        height=height,
        encoding=pixel_format,
        pixel_format=pixel_format,
        fps=fps,
        frame_count=0,
        start_ns=None,
        end_ns=None,
    )


def _read_device_info(
    device: object,
    rs_module: object,
    path: Path,
    diagnostics: list[Diagnostic],
) -> dict[str, str]:
    camera_info = getattr(rs_module, "camera_info", None)
    get_info = getattr(device, "get_info", None)
    if camera_info is None or not callable(get_info):
        diagnostics.append(
            _diagnostic(
                "device_info_unavailable",
                "RealSense device does not expose camera_info/get_info metadata",
                path,
            )
        )
        return {}

    result: dict[str, str] = {}
    for field in _CAMERA_INFO_FIELDS:
        key = getattr(camera_info, field, None)
        if key is None:
            continue
        try:
            value = get_info(key)
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "device_info_unavailable",
                    f"could not read RealSense device info {field}: {exc}",
                    path,
                )
            )
            continue
        if value is not None and str(value):
            result[field] = str(value)
    return result


def _set_non_realtime(
    device: object,
    path: Path,
    diagnostics: list[Diagnostic],
) -> bool:
    try:
        playback = device.as_playback()  # type: ignore[attr-defined]
        playback.set_real_time(False)
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                "playback_mode_failed",
                f"could not set RealSense playback to non-real-time: {exc}",
                path,
            )
        )
        return False
    return True


def _read_depth_scale(
    device: object,
    path: Path,
    diagnostics: list[Diagnostic],
) -> float | None:
    try:
        sensor = device.first_depth_sensor()  # type: ignore[attr-defined]
        return _safe_float(sensor.get_depth_scale())
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                "depth_scale_unavailable",
                f"could not read depth scale from depth sensor: {exc}",
                path,
            )
        )
        return None


def _read_extrinsics(
    observations: tuple[_ProfileObservation, ...],
    path: Path,
    diagnostics: list[Diagnostic],
) -> tuple[dict[str, object], ...]:
    values: list[dict[str, object]] = []
    supported = tuple(
        observation
        for observation in observations
        if callable(getattr(observation.profile, "get_extrinsics_to", None))
    )
    for source, target in combinations(supported, 2):
        try:
            extrinsics = source.profile.get_extrinsics_to(target.profile)  # type: ignore[attr-defined]
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "extrinsics_unavailable",
                    f"could not read extrinsics {source.source} -> {target.source}: {exc}",
                    path,
                )
            )
            continue
        values.append(_extrinsics_dict(source, target, extrinsics))
    return tuple(values)


def validate_realsense(
    path: Path,
    rs_module: object | None = None,
) -> RealSenseInspection:
    """Validate a RealSense bag through non-real-time SDK playback.

    The source path is passed directly to the SDK and is never copied or
    opened for writing.  Every started pipeline is stopped in a ``finally``
    block, including failures while configuring or starting playback.
    """

    bag_path = Path(path)
    sdk = rs_module if rs_module is not None else rs
    if sdk is None:
        return RealSenseInspection(
            streams=(),
            calibration=CalibrationInfo(intrinsics=(), extrinsics=(), depth_scale=None),
            device_info={},
            diagnostics=(
                _diagnostic(
                    "backend_unavailable",
                    "pyrealsense2 is not installed; install only the project [realsense] optional group",
                    bag_path,
                    severity="error",
                ),
            ),
        )

    diagnostics: list[Diagnostic] = []
    streams: list[StreamInfo] = []
    intrinsics: list[dict[str, object]] = []
    extrinsics: tuple[dict[str, object], ...] = ()
    device_info: dict[str, str] = {}
    depth_scale: float | None = None
    pipeline: object | None = None

    try:
        try:
            pipeline_factory = getattr(sdk, "pipeline")
            pipeline = pipeline_factory()
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "backend_open_failed",
                    f"could not create RealSense playback pipeline: {exc}",
                    bag_path,
                    severity="error",
                )
            )
            pipeline = None

        if pipeline is not None:
            profile: object | None = None
            try:
                config_factory = getattr(sdk, "config")
                config = config_factory()
                # Keep the class-level call explicit when exposed: this is the
                # SDK's documented file-playback path and avoids camera access.
                enable_from_file = getattr(config_factory, "enable_device_from_file", None)
                if callable(enable_from_file):
                    enable_from_file(config, str(bag_path), repeat_playback=False)
                else:
                    # A minimal test double may expose only the bound method.
                    config.enable_device_from_file(str(bag_path), repeat_playback=False)
            except Exception as exc:
                diagnostics.append(
                    _diagnostic(
                        "backend_open_failed",
                        f"could not configure RealSense playback from file: {exc}",
                        bag_path,
                        severity="error",
                    )
                )
            else:
                try:
                    profile = pipeline.start(config)  # type: ignore[attr-defined]
                except Exception as exc:
                    diagnostics.append(
                        _diagnostic(
                            "backend_open_failed",
                            f"could not start RealSense playback pipeline: {exc}",
                            bag_path,
                            severity="error",
                        )
                    )

            if profile is not None:
                try:
                    device = profile.get_device()  # type: ignore[attr-defined]
                except Exception as exc:
                    device = None
                    diagnostics.append(
                        _diagnostic(
                            "device_unavailable",
                            f"could not access the RealSense playback device: {exc}",
                            bag_path,
                        )
                    )
                playback_ready = True
                if device is not None:
                    playback_ready = _set_non_realtime(device, bag_path, diagnostics)
                    if playback_ready:
                        device_info = _read_device_info(device, sdk, bag_path, diagnostics)

                if playback_ready:
                    try:
                        raw_profiles = profile.get_streams()  # type: ignore[attr-defined]
                        active_profiles = tuple(raw_profiles or ())
                    except Exception as exc:
                        active_profiles = ()
                        diagnostics.append(
                            _diagnostic(
                                "profiles_unavailable",
                                f"could not enumerate active RealSense stream profiles: {exc}",
                                bag_path,
                                severity="error",
                            )
                        )
                else:
                    active_profiles = ()

                if not playback_ready:
                    # The mode guard failed, so no profile metadata is
                    # considered valid and no second capability diagnosis is
                    # emitted for an enumeration that was intentionally
                    # skipped.
                    pass
                elif not active_profiles:
                    diagnostics.append(
                        _diagnostic(
                            "profiles_unavailable",
                            "RealSense playback returned no active stream profiles; validation cannot claim stream success",
                            bag_path,
                            severity="warning",
                        )
                    )
                else:
                    observations: list[_ProfileObservation] = []
                    for raw_profile in active_profiles:
                        try:
                            observation = _profile_observation(raw_profile)
                        except Exception as exc:
                            diagnostics.append(
                                _diagnostic(
                                    "stream_profile_failed",
                                    f"could not inspect an active RealSense stream profile: {exc}",
                                    bag_path,
                                )
                            )
                            continue
                        observations.append(observation)
                        streams.append(_stream_info(observation, diagnostics, bag_path))
                        if observation.video_profile is not None:
                            try:
                                get_intrinsics = getattr(
                                    observation.video_profile,
                                    "get_intrinsics",
                                )
                                values = get_intrinsics()
                            except Exception as exc:
                                diagnostics.append(
                                    _diagnostic(
                                        "intrinsics_unavailable",
                                        f"could not read intrinsics for {observation.source}: {exc}",
                                        bag_path,
                                    )
                                )
                            else:
                                intrinsics.append(_intrinsics_dict(observation, values))

                    observation_tuple = tuple(observations)
                    extrinsics = _read_extrinsics(observation_tuple, bag_path, diagnostics)
                    if device is not None and any(
                        observation.kind == "depth" for observation in observation_tuple
                    ):
                        depth_scale = _read_depth_scale(device, bag_path, diagnostics)
                    if streams:
                        diagnostics.append(
                            _diagnostic(
                                "frame_metadata_unavailable",
                                "RealSense profile enumeration cannot measure frame count or playback timestamp bounds without consuming frames; frame_count=0 and start_ns/end_ns=None are unmeasured, and Task 7 must merge structural ROS counts/timing",
                                bag_path,
                            )
                        )
    except Exception as exc:
        diagnostics.append(
            _diagnostic(
                "backend_open_failed",
                f"RealSense playback validation failed: {exc}",
                bag_path,
                severity="error",
            )
        )
    finally:
        if pipeline is not None:
            try:
                pipeline.stop()  # type: ignore[attr-defined]
            except Exception as exc:
                diagnostics.append(
                    _diagnostic(
                        "pipeline_stop_failed",
                        f"could not stop RealSense pipeline: {exc}",
                        bag_path,
                        severity="error",
                    )
                )

    return RealSenseInspection(
        streams=tuple(streams),
        calibration=CalibrationInfo(
            intrinsics=tuple(intrinsics),
            extrinsics=extrinsics,
            depth_scale=depth_scale,
        ),
        device_info=device_info,
        diagnostics=tuple(diagnostics),
    )


__all__ = ["RealSenseInspection", "validate_realsense"]
