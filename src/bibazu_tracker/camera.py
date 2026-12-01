"""Aravis USB3 Vision camera interface for IDS U3-328xCP-C and compatible cameras."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import gi
import numpy as np

gi.require_version("Aravis", "0.8")
from gi.repository import Aravis  # noqa: E402


# GenICam BayerRG8 has R G / G B; in OpenCV's naming convention that maps to COLOR_BAYER_BG2BGR.
_BAYER_TO_BGR_CODE: dict[str, int] = {
    "BayerRG8": cv2.COLOR_BAYER_BG2BGR,
    "BayerBG8": cv2.COLOR_BAYER_RG2BGR,
    "BayerGR8": cv2.COLOR_BAYER_GB2BGR,
    "BayerGB8": cv2.COLOR_BAYER_GR2BGR,
}


@dataclass
class CameraConfig:
    """Configuration for IDS USB3 Vision camera acquisition."""

    device_id: str | None = None
    width: int | None = None
    height: int | None = None
    offset_x: int = 0
    offset_y: int = 0
    center_roi: bool = False
    binning_x: int = 1
    binning_y: int = 1
    pixel_format: str = "BayerRG8"
    exposure_us: float | None = 15000.0
    exposure_auto: str = "Off"  # "Off" | "Once" | "Continuous"
    gain: float | None = 1.0
    gain_auto: str = "Off"  # "Off" | "Once" | "Continuous"
    balance_white_auto: str = "Off"  # "Off" | "Once" | "Continuous"
    fps: float | None = None  # None -> max allowed for current ROI / exposure / link
    trigger_mode: str = "freerun"  # "freerun" | "software" | "hardware"
    trigger_selector: str = "ExposureStart"
    trigger_source: str = "Line0"
    trigger_activation: str = "RisingEdge"
    trigger_delay_us: float = 0.0
    num_buffers: int = 64


@dataclass
class CapturedFrame:
    """Single acquired frame with hardware timestamp and metadata."""

    image_raw: np.ndarray
    pixel_format: str
    timestamp_ns: int
    frame_id: int
    host_time_s: float


@dataclass
class BurstStats:
    """Summary statistics from a burst acquisition."""

    frames_captured: int
    frames_dropped_or_incomplete: int
    elapsed_s: float
    measured_fps_host: float
    measured_fps_cam: float
    mean_dt_ms: float
    std_dt_ms: float
    min_dt_ms: float
    max_dt_ms: float


def debayer_to_bgr(raw: np.ndarray, pixel_format: str) -> np.ndarray:
    """Convert raw camera buffer array to an 8-bit BGR image."""
    if pixel_format in _BAYER_TO_BGR_CODE:
        return cv2.cvtColor(raw, _BAYER_TO_BGR_CODE[pixel_format])
    if pixel_format == "Mono8":
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if pixel_format == "BGR8":
        return raw.copy()
    if pixel_format == "RGB8":
        return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
    raise ValueError(f"Unsupported pixel format for BGR conversion: {pixel_format}")


def _align_to_inc(value: int, minimum: int, maximum: int, inc: int) -> int:
    clamped = max(minimum, min(maximum, int(value)))
    if inc <= 1:
        return clamped
    steps = (clamped - minimum) // inc
    return minimum + steps * inc


def _reshape_buffer_array(buf: Aravis.Buffer, pixel_format: str) -> np.ndarray:
    width = buf.get_image_width()
    height = buf.get_image_height()
    data = buf.get_data()
    if pixel_format in ("RGB8", "BGR8"):
        expected = width * height * 3
        arr = np.frombuffer(data, dtype=np.uint8, count=expected)
        return arr.reshape((height, width, 3)).copy()
    if pixel_format in ("Mono8", "BayerRG8", "BayerBG8", "BayerGR8", "BayerGB8"):
        expected = width * height
        arr = np.frombuffer(data, dtype=np.uint8, count=expected)
        return arr.reshape((height, width)).copy()
    if pixel_format in ("BayerRG10", "BayerRG12", "Mono10", "Mono12"):
        expected = width * height
        arr = np.frombuffer(data, dtype=np.uint16, count=expected)
        return arr.reshape((height, width)).copy()
    return np.frombuffer(data, dtype=np.uint8).copy()


class IdsAravisCamera:
    """High-level Aravis wrapper for IDS USB3 Vision cameras."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._cam: Aravis.Camera | None = None
        self._dev: Aravis.Device | None = None
        self._stream: Aravis.Stream | None = None
        self._acquiring = False

    @staticmethod
    def discover() -> list[dict[str, str]]:
        """List all Aravis-visible cameras."""
        Aravis.update_device_list()
        devices: list[dict[str, str]] = []
        for idx in range(Aravis.get_n_devices()):
            devices.append(
                {
                    "id": Aravis.get_device_id(idx) or "",
                    "vendor": Aravis.get_device_vendor(idx) or "",
                    "model": Aravis.get_device_model(idx) or "",
                    "serial": Aravis.get_device_serial_nbr(idx) or "",
                    "protocol": Aravis.get_device_protocol(idx) or "",
                }
            )
        return devices

    def open(self) -> "IdsAravisCamera":
        if self._cam is not None:
            return self
        Aravis.update_device_list()
        self._cam = Aravis.Camera.new(self.config.device_id)
        if self._cam is None:
            raise RuntimeError(f"Could not open camera (device_id={self.config.device_id!r})")
        self._dev = self._cam.get_device()
        try:
            self._cam.stop_acquisition()
        except Exception:
            pass
        self.configure(self.config)
        return self

    def close(self) -> None:
        try:
            self.stop_acquisition()
        finally:
            self._stream = None
            self._dev = None
            self._cam = None

    def __enter__(self) -> "IdsAravisCamera":
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_cam(self) -> tuple[Aravis.Camera, Aravis.Device]:
        if self._cam is None or self._dev is None:
            raise RuntimeError("Camera is not open")
        return self._cam, self._dev

    def _node_bounds_inc(self, name: str) -> tuple[int, int, int]:
        _, dev = self._require_cam()
        gc = dev.get_genicam()
        node = gc.get_node(name)
        return int(node.get_min()), int(node.get_max()), int(node.get_inc())

    def _has_available_feature(self, name: str) -> bool:
        _, dev = self._require_cam()
        gc = dev.get_genicam()
        node = gc.get_node(name)
        if node is None:
            return False
        try:
            return bool(dev.is_feature_available(name))
        except Exception:
            return False

    def configure(self, cfg: CameraConfig) -> None:
        """Apply camera configuration in dependency-safe GenICam order."""
        cam, dev = self._require_cam()
        if self._acquiring:
            self.stop_acquisition()

        self.config = cfg

        # Reset ROI and binning first so bounds are unrestricted.
        if self._has_available_feature("OffsetX"):
            dev.set_integer_feature_value("OffsetX", 0)
        if self._has_available_feature("OffsetY"):
            dev.set_integer_feature_value("OffsetY", 0)
        cam.set_binning(1, 1)

        if cfg.binning_x != 1 or cfg.binning_y != 1:
            cam.set_binning(cfg.binning_x, cfg.binning_y)

        # Configure ROI aligned to sensor increments.
        w_min, w_max, w_inc = self._node_bounds_inc("Width")
        h_min, h_max, h_inc = self._node_bounds_inc("Height")
        target_w = _align_to_inc(cfg.width if cfg.width is not None else w_max, w_min, w_max, w_inc)
        target_h = _align_to_inc(cfg.height if cfg.height is not None else h_max, h_min, h_max, h_inc)

        dev.set_integer_feature_value("Width", target_w)
        dev.set_integer_feature_value("Height", target_h)

        ox_min, ox_max, ox_inc = self._node_bounds_inc("OffsetX")
        oy_min, oy_max, oy_inc = self._node_bounds_inc("OffsetY")
        if cfg.center_roi:
            raw_ox = (w_max - target_w) // 2
            raw_oy = (h_max - target_h) // 2
        else:
            raw_ox = cfg.offset_x
            raw_oy = cfg.offset_y
        target_ox = _align_to_inc(raw_ox, ox_min, ox_max, ox_inc)
        target_oy = _align_to_inc(raw_oy, oy_min, oy_max, oy_inc)
        dev.set_integer_feature_value("OffsetX", target_ox)
        dev.set_integer_feature_value("OffsetY", target_oy)

        # Pixel format.
        available_fmts = cam.dup_available_pixel_formats_as_strings()
        if cfg.pixel_format not in available_fmts:
            raise ValueError(f"PixelFormat {cfg.pixel_format!r} not in {available_fmts}")
        cam.set_pixel_format_from_string(cfg.pixel_format)

        # Exposure & gain before frame rate (frame rate upper bound depends on exposure).
        self.set_exposure(cfg.exposure_us, auto=cfg.exposure_auto)
        self.set_gain(cfg.gain, auto=cfg.gain_auto)

        if self._has_available_feature("BalanceWhiteAuto"):
            dev.set_string_feature_value("BalanceWhiteAuto", cfg.balance_white_auto)

        if self._has_available_feature("AcquisitionMode"):
            if dev.get_string_feature_value("AcquisitionMode") != "Continuous":
                dev.set_string_feature_value("AcquisitionMode", "Continuous")
        self.set_frame_rate(cfg.fps)
        self._configure_trigger(cfg)

    def set_exposure(self, exposure_us: float | None, auto: str = "Off") -> float:
        """Set exposure mode and manual exposure time in microseconds."""
        cam, dev = self._require_cam()
        if self._has_available_feature("ExposureAuto"):
            dev.set_string_feature_value("ExposureAuto", auto)
        if auto == "Off" and exposure_us is not None:
            e_min, e_max = cam.get_exposure_time_bounds()
            clamped = max(float(e_min), min(float(e_max), float(exposure_us)))
            cam.set_exposure_time(clamped)
        return float(cam.get_exposure_time())

    def set_gain(self, gain: float | None, auto: str = "Off") -> float:
        """Set gain mode and linear gain factor."""
        cam, dev = self._require_cam()
        if self._has_available_feature("GainAuto"):
            dev.set_string_feature_value("GainAuto", auto)
        if auto == "Off" and gain is not None:
            g_min, g_max = cam.get_gain_bounds()
            clamped = max(float(g_min), min(float(g_max), float(gain)))
            cam.set_gain(clamped)
        return float(cam.get_gain())

    def set_frame_rate(self, fps: float | None) -> float:
        """Set acquisition frame rate (None = maximum allowed for current settings)."""
        cam, _ = self._require_cam()
        fps_min, fps_max = cam.get_frame_rate_bounds()
        target = float(fps_max) if fps is None else max(float(fps_min), min(float(fps_max), float(fps)))
        cam.set_frame_rate(target)
        return float(cam.get_frame_rate())

    def _configure_trigger(self, cfg: CameraConfig) -> None:
        _, dev = self._require_cam()
        mode = cfg.trigger_mode.lower()
        dev.set_string_feature_value("TriggerSelector", cfg.trigger_selector)
        if mode == "freerun":
            dev.set_string_feature_value("TriggerMode", "Off")
            return

        dev.set_string_feature_value("TriggerMode", "On")
        if mode == "software":
            dev.set_string_feature_value("TriggerSource", "Software")
        elif mode == "hardware":
            dev.set_string_feature_value("TriggerSource", cfg.trigger_source)
            if self._has_available_feature("TriggerActivation"):
                dev.set_string_feature_value("TriggerActivation", cfg.trigger_activation)
            if self._has_available_feature("TriggerDelay"):
                dev.set_float_feature_value("TriggerDelay", float(cfg.trigger_delay_us))
        else:
            raise ValueError(f"Unknown trigger_mode: {cfg.trigger_mode!r}")

    def trigger_software(self) -> None:
        """Emit a GenICam software trigger pulse."""
        _, dev = self._require_cam()
        dev.execute_command("TriggerSoftware")

    def start_acquisition(self, num_buffers: int | None = None) -> None:
        """Create stream, pre-allocate buffer pool, and start camera acquisition."""
        cam, _ = self._require_cam()
        if self._acquiring:
            return
        self._stream = cam.create_stream(None, None)
        payload = cam.get_payload()
        pool_size = num_buffers if num_buffers is not None else self.config.num_buffers
        for _ in range(pool_size):
            self._stream.push_buffer(Aravis.Buffer.new_allocate(payload))
        cam.start_acquisition()
        self._acquiring = True

    def stop_acquisition(self) -> None:
        """Stop camera acquisition and release stream buffers."""
        if self._cam is not None and self._acquiring:
            try:
                self._cam.stop_acquisition()
            except Exception:
                pass
        self._acquiring = False
        self._stream = None

    def _buffer_to_frame(self, buf: Aravis.Buffer) -> CapturedFrame:
        cam, _ = self._require_cam()
        px_fmt = cam.get_pixel_format_as_string()
        raw = _reshape_buffer_array(buf, px_fmt)
        return CapturedFrame(
            image_raw=raw,
            pixel_format=px_fmt,
            timestamp_ns=int(buf.get_timestamp()),
            frame_id=int(buf.get_frame_id()),
            host_time_s=time.monotonic(),
        )

    def grab_frame(self, timeout_ms: int = 2000) -> CapturedFrame:
        """Grab a single frame (starts acquisition temporarily if not running)."""
        self._require_cam()
        started_here = False
        if not self._acquiring:
            self.start_acquisition(num_buffers=max(4, min(16, self.config.num_buffers)))
            started_here = True

        try:
            assert self._stream is not None
            if self.config.trigger_mode == "software":
                self.trigger_software()

            deadline = time.monotonic() + timeout_ms / 1000.0
            while True:
                remaining_us = max(1000, int((deadline - time.monotonic()) * 1_000_000))
                buf = self._stream.timeout_pop_buffer(remaining_us)
                if buf is None:
                    raise TimeoutError(f"Timed out waiting for camera frame ({timeout_ms} ms)")
                status = buf.get_status()
                if status == Aravis.BufferStatus.SUCCESS:
                    frame = self._buffer_to_frame(buf)
                    self._stream.push_buffer(buf)
                    return frame
                self._stream.push_buffer(buf)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No valid frame received within {timeout_ms} ms (last status={status})")
        finally:
            if started_here:
                self.stop_acquisition()

    def grab_latest_frame(self, timeout_ms: int = 2000) -> CapturedFrame:
        """Drain queued buffers and return the newest frame for low-latency live preview."""
        self._require_cam()
        started_here = False
        if not self._acquiring:
            self.start_acquisition(num_buffers=4)
            started_here = True

        try:
            assert self._stream is not None
            if self.config.trigger_mode == "software":
                self.trigger_software()

            latest_buf: Aravis.Buffer | None = None
            while True:
                buf = self._stream.try_pop_buffer()
                if buf is None:
                    break
                if buf.get_status() == Aravis.BufferStatus.SUCCESS:
                    if latest_buf is not None:
                        self._stream.push_buffer(latest_buf)
                    latest_buf = buf
                else:
                    self._stream.push_buffer(buf)

            if latest_buf is None:
                deadline = time.monotonic() + timeout_ms / 1000.0
                last_status = None
                while True:
                    remaining_us = max(1000, int((deadline - time.monotonic()) * 1_000_000))
                    buf = self._stream.timeout_pop_buffer(remaining_us)
                    if buf is None:
                        raise TimeoutError(f"Timed out waiting for camera frame ({timeout_ms} ms)")
                    last_status = buf.get_status()
                    if last_status == Aravis.BufferStatus.SUCCESS:
                        latest_buf = buf
                        break
                    self._stream.push_buffer(buf)
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"No valid frame received within {timeout_ms} ms (last status={last_status})"
                        )

                # Drain any newer frame that arrived while waiting.
                while True:
                    newer = self._stream.try_pop_buffer()
                    if newer is None:
                        break
                    if newer.get_status() == Aravis.BufferStatus.SUCCESS:
                        self._stream.push_buffer(latest_buf)
                        latest_buf = newer
                    else:
                        self._stream.push_buffer(newer)

            frame = self._buffer_to_frame(latest_buf)
            self._stream.push_buffer(latest_buf)
            return frame
        finally:
            if started_here:
                self.stop_acquisition()

    def capture_burst(
        self,
        duration_s: float | None = None,
        num_frames: int | None = None,
        pre_trigger_frames: int = 0,
        frame_timeout_ms: int = 500,
        stop_event: threading.Event | None = None,
    ) -> tuple[list[CapturedFrame], BurstStats]:
        """Acquire frames into RAM without disk I/O during capture."""
        cam, _ = self._require_cam()
        if duration_s is None and num_frames is None:
            raise ValueError("Specify at least one of duration_s or num_frames")

        was_acquiring = self._acquiring
        if not was_acquiring:
            self.start_acquisition()

        px_fmt = cam.get_pixel_format_as_string()
        buffer: deque[CapturedFrame] | list[CapturedFrame]
        if pre_trigger_frames > 0 and num_frames is None and duration_s is None:
            buffer = deque(maxlen=pre_trigger_frames)
        else:
            buffer = []

        dropped = 0
        t_start = time.monotonic()
        t_end = t_start + duration_s if duration_s is not None else None
        assert self._stream is not None

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    break
                if t_end is not None and time.monotonic() >= t_end:
                    break
                if num_frames is not None and len(buffer) >= num_frames:
                    break

                if self.config.trigger_mode == "software":
                    self.trigger_software()

                buf = self._stream.timeout_pop_buffer(frame_timeout_ms * 1000)
                if buf is None:
                    continue
                if buf.get_status() == Aravis.BufferStatus.SUCCESS:
                    raw = _reshape_buffer_array(buf, px_fmt)
                    buffer.append(
                        CapturedFrame(
                            image_raw=raw,
                            pixel_format=px_fmt,
                            timestamp_ns=int(buf.get_timestamp()),
                            frame_id=int(buf.get_frame_id()),
                            host_time_s=time.monotonic(),
                        )
                    )
                else:
                    dropped += 1
                self._stream.push_buffer(buf)
        finally:
            elapsed = max(1e-9, time.monotonic() - t_start)
            if not was_acquiring:
                self.stop_acquisition()

        frames = list(buffer)
        stats = compute_burst_stats(frames, dropped, elapsed)
        return frames, stats

    def get_info(self) -> dict[str, Any]:
        """Return detailed camera capabilities, link speed, and current settings."""
        cam, dev = self._require_cam()
        gc = dev.get_genicam()

        def _read_opt(name: str, getter: Any, default: Any = None) -> Any:
            try:
                return getter(name)
            except Exception:
                return default

        link_bps = _read_opt("DeviceLinkSpeed", dev.get_integer_feature_value, 0)
        trig_node = gc.get_node("TriggerActivation")
        trig_activations = (
            trig_node.dup_available_string_values()
            if trig_node is not None and hasattr(trig_node, "dup_available_string_values")
            else []
        )
        return {
            "vendor": cam.get_vendor_name(),
            "model": cam.get_model_name(),
            "serial": _read_opt("DeviceSerialNumber", dev.get_string_feature_value, ""),
            "firmware": _read_opt("DeviceVersion", dev.get_string_feature_value, ""),
            "device_link_speed_Bps": link_bps,
            "device_link_speed_Mbps": round(link_bps * 8 / 1e6, 1) if link_bps else 0.0,
            "sensor_size": list(cam.get_sensor_size()),
            "current_region": list(cam.get_region()),
            "current_binning": list(cam.get_binning()),
            "pixel_format": cam.get_pixel_format_as_string(),
            "available_pixel_formats": cam.dup_available_pixel_formats_as_strings(),
            "exposure_us": float(cam.get_exposure_time()),
            "exposure_bounds_us": [float(x) for x in cam.get_exposure_time_bounds()],
            "gain": float(cam.get_gain()),
            "gain_bounds": [float(x) for x in cam.get_gain_bounds()],
            "fps": float(cam.get_frame_rate()),
            "fps_bounds": [float(x) for x in cam.get_frame_rate_bounds()],
            "trigger_selectors": cam.dup_available_triggers(),
            "trigger_sources": cam.dup_available_trigger_sources(),
            "trigger_activations": trig_activations,
            "temperature_c": _read_opt("DeviceTemperature", dev.get_float_feature_value, None),
        }


def compute_burst_stats(frames: list[CapturedFrame], dropped: int, elapsed_s: float) -> BurstStats:
    """Compute host and camera-timestamp timing statistics for a burst."""
    n = len(frames)
    host_fps = n / elapsed_s if elapsed_s > 0 else 0.0
    if n >= 2:
        ts_ns = np.array([f.timestamp_ns for f in frames], dtype=np.float64)
        dts_ms = np.diff(ts_ns) / 1e6
        valid = dts_ms[dts_ms > 0]
        if len(valid) > 0:
            mean_dt = float(np.mean(valid))
            cam_fps = 1000.0 / mean_dt
            std_dt = float(np.std(valid))
            min_dt = float(np.min(valid))
            max_dt = float(np.max(valid))
        else:
            mean_dt = std_dt = min_dt = max_dt = cam_fps = 0.0
    else:
        mean_dt = std_dt = min_dt = max_dt = cam_fps = 0.0

    return BurstStats(
        frames_captured=n,
        frames_dropped_or_incomplete=dropped,
        elapsed_s=round(elapsed_s, 4),
        measured_fps_host=round(host_fps, 2),
        measured_fps_cam=round(cam_fps, 2),
        mean_dt_ms=round(mean_dt, 3),
        std_dt_ms=round(std_dt, 3),
        min_dt_ms=round(min_dt, 3),
        max_dt_ms=round(max_dt, 3),
    )


def save_sequence(
    frames: list[CapturedFrame],
    output_dir: str | Path,
    debayer: bool = True,
    stats: BurstStats | None = None,
    config: CameraConfig | None = None,
) -> Path:
    """Persist captured frames as PNGs and write frame timing metadata.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    t0_ns = frames[0].timestamp_ns if frames else 0
    for idx, frame in enumerate(frames):
        fname = f"frame_{idx:05d}.png"
        img = debayer_to_bgr(frame.image_raw, frame.pixel_format) if debayer else frame.image_raw
        cv2.imwrite(str(out / fname), img)
        records.append(
            {
                "index": idx,
                "file": fname,
                "frame_id": frame.frame_id,
                "timestamp_ns": frame.timestamp_ns,
                "rel_time_ms": round((frame.timestamp_ns - t0_ns) / 1e6, 4),
                "host_time_s": frame.host_time_s,
                "pixel_format": frame.pixel_format,
                "shape": list(frame.image_raw.shape),
            }
        )

    meta = {
        "config": asdict(config) if config is not None else None,
        "stats": asdict(stats) if stats is not None else None,
        "num_frames": len(frames),
        "frames": records,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
