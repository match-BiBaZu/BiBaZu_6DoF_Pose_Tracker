"""CLI tool for IDS camera inspection, live preview, snapshot, benchmarking, and burst recording."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .camera import (
    BurstStats,
    CameraConfig,
    IdsAravisCamera,
    debayer_to_bgr,
    save_sequence,
)


def _base_config_from_args(args: argparse.Namespace) -> CameraConfig:
    binning = getattr(args, "binning", 1)
    exposure_us = getattr(args, "exposure_us", 15000.0)
    auto_exp = getattr(args, "auto_exposure", False)
    auto_wb = getattr(args, "auto_wb", False)
    return CameraConfig(
        device_id=getattr(args, "device", None),
        width=getattr(args, "width", None),
        height=getattr(args, "height", None),
        center_roi=getattr(args, "center_roi", True),
        binning_x=binning,
        binning_y=binning,
        pixel_format=getattr(args, "pixel_format", "BayerRG8"),
        exposure_us=None if auto_exp else exposure_us,
        exposure_auto="Once" if auto_exp else "Off",
        gain=getattr(args, "gain", 1.0),
        gain_auto="Off",
        balance_white_auto="Once" if auto_wb else "Off",
        fps=getattr(args, "fps", None),
        trigger_mode=getattr(args, "trigger", "freerun"),
        trigger_source=getattr(args, "trigger_source", "Line0"),
        trigger_activation=getattr(args, "trigger_activation", "RisingEdge"),
        num_buffers=getattr(args, "num_buffers", 64),
    )


def cmd_info(args: argparse.Namespace) -> int:
    devices = IdsAravisCamera.discover()
    if not devices:
        print("No Aravis-compatible cameras found.", file=sys.stderr)
        return 1
    print("Discovered cameras:")
    for i, d in enumerate(devices):
        print(f"  [{i}] {d['vendor']} {d['model']} (serial={d['serial']}, protocol={d['protocol']}, id={d['id']})")

    with IdsAravisCamera(CameraConfig(device_id=args.device)) as cam:
        info = cam.get_info()
    print("\nActive camera details:")
    print(json.dumps(info, indent=2))
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    cfg = _base_config_from_args(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with IdsAravisCamera(cfg) as cam:
        # Discard one warmup frame if auto-exposure/WB Once was requested so metering settles.
        if args.auto_exposure or args.auto_wb:
            _ = cam.grab_frame(timeout_ms=3000)
        frame = cam.grab_frame(timeout_ms=3000)
        info = cam.get_info()

    bgr = frame.image_raw if args.raw else debayer_to_bgr(frame.image_raw, frame.pixel_format)
    if not cv2.imwrite(str(out_path), bgr):
        raise RuntimeError(f"Failed to write image to {out_path}")

    mean_val = float(np.mean(bgr))
    clipped_pct = float(np.mean(bgr >= 254) * 100.0)
    print(f"Saved snapshot: {out_path}")
    print(
        f"  Resolution: {bgr.shape[1]}x{bgr.shape[0]} ({frame.pixel_format}), "
        f"exposure={info['exposure_us']:.1f} us, gain={info['gain']:.2f}, "
        f"mean={mean_val:.1f}/255, clipped={clipped_pct:.2f}%, ts_ns={frame.timestamp_ns}"
    )
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    profiles = [
        ("FullRes 2448x2048", dict(width=2448, height=2048, binning=1)),
        ("HD 1280x720 (ROI)", dict(width=1280, height=720, binning=1)),
        ("VGA 640x480 (ROI)", dict(width=640, height=480, binning=1)),
        ("Binning 2x2 (1224x1024)", dict(width=None, height=None, binning=2)),
        ("Binning 2x2 + 640x480", dict(width=640, height=480, binning=2)),
    ]

    print(f"Running {args.duration:.1f}s RAM-buffered burst benchmarks (exposure={args.exposure_us:.0f} us)...")
    header = f"{'Profile':<26} {'Res':<11} {'Frames':>7} {'Drop':>5} {'MaxSetFPS':>10} {'CamFPS':>8} {'HostFPS':>8} {'dt_mean(ms)':>11} {'dt_std(ms)':>10}"
    print(header)
    print("-" * len(header))

    for name, p in profiles:
        cfg = CameraConfig(
            device_id=args.device,
            width=p["width"],
            height=p["height"],
            center_roi=True,
            binning_x=p["binning"],
            binning_y=p["binning"],
            pixel_format=args.pixel_format,
            exposure_us=args.exposure_us,
            gain=args.gain,
            fps=None,  # request max allowed FPS
            trigger_mode="freerun",
            num_buffers=64,
        )
        with IdsAravisCamera(cfg) as cam:
            info = cam.get_info()
            frames, stats = cam.capture_burst(duration_s=args.duration)
        reg = info["current_region"]
        res_str = f"{reg[2]}x{reg[3]}"
        print(
            f"{name:<26} {res_str:<11} {stats.frames_captured:>7d} {stats.frames_dropped_or_incomplete:>5d} "
            f"{info['fps']:>10.2f} {stats.measured_fps_cam:>8.2f} {stats.measured_fps_host:>8.2f} "
            f"{stats.mean_dt_ms:>11.3f} {stats.std_dt_ms:>10.3f}"
        )
        del frames
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    cfg = _base_config_from_args(args)
    out_dir = Path(args.out)

    with IdsAravisCamera(cfg) as cam:
        info = cam.get_info()
        print(
            f"Recording ({cfg.trigger_mode}) {info['current_region'][2]}x{info['current_region'][3]} "
            f"@ {info['fps']:.2f} fps, exp={info['exposure_us']:.1f} us -> {out_dir}"
        )
        frames, stats = cam.capture_burst(
            duration_s=args.duration,
            num_frames=args.num_frames,
        )

    save_sequence(frames, out_dir, debayer=not args.raw, stats=stats, config=cfg)
    print("Capture stats:", json.dumps(asdict(stats), indent=2))
    return 0


def _draw_hud(
    img: np.ndarray,
    fps_ema: float,
    exposure_us: float,
    gain: float,
    clipped_pct: float,
    raw_shape: tuple[int, int],
    status_msg: str,
) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(img, (cx - 24, cy), (cx + 24, cy), (0, 255, 255), 1)
    cv2.line(img, (cx, cy - 24), (cx, cy + 24), (0, 255, 255), 1)
    cv2.circle(img, (cx, cy), 40, (0, 255, 255), 1)

    lines = [
        f"{raw_shape[1]}x{raw_shape[0]} | {fps_ema:5.1f} fps | exp: {exposure_us:7.0f} us | gain: {gain:.2f} | clip: {clipped_pct:4.1f}%",
        "Keys: [s] snapshot  [a] auto-exp  [/] exp -/+  [b] 1s burst  [q/ESC] quit",
    ]
    if status_msg:
        lines.append(status_msg)

    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (min(w - 8, 820), 18 + 24 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, text in enumerate(lines):
        color = (0, 220, 255) if i == 2 else (240, 240, 240)
        cv2.putText(img, text, (16, 30 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)
    return img


def cmd_live(args: argparse.Namespace) -> int:
    cfg = _base_config_from_args(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    win_name = "BiBaZu IDS Live Preview"

    stop_requested = False

    def _on_sigterm(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        with IdsAravisCamera(cfg) as cam:
            cam.start_acquisition(num_buffers=4)
            info = cam.get_info()
            exposure_us = float(info["exposure_us"])
            gain = float(info["gain"])
            fps_ema = 0.0
            last_t = time.monotonic()
            status_msg = ""
            status_until = 0.0

            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            print("Live preview started. Focus window and press [q] or [ESC] to quit.")
            while not stop_requested:
                frame = cam.grab_latest_frame(timeout_ms=2000)
                now = time.monotonic()
                dt = max(1e-6, now - last_t)
                last_t = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

                bgr = debayer_to_bgr(frame.image_raw, frame.pixel_format)
                clipped_pct = float(np.mean(bgr >= 254) * 100.0)

                if args.scale != 1.0:
                    disp = cv2.resize(bgr, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                else:
                    disp = bgr.copy()

                active_msg = status_msg if now < status_until else ""
                _draw_hud(disp, fps_ema, exposure_us, gain, clipped_pct, frame.image_raw.shape, active_msg)
                cv2.imshow(win_name, disp)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("s"):
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    snap_path = out_dir / f"snapshot_{ts}.png"
                    cv2.imwrite(str(snap_path), bgr)
                    status_msg = f"Saved {snap_path.name}"
                    status_until = time.monotonic() + 2.5
                    print(status_msg)
                elif key == ord("a"):
                    exposure_us = cam.set_exposure(None, auto="Once")
                    status_msg = f"Auto exposure -> {exposure_us:.0f} us"
                    status_until = time.monotonic() + 2.5
                elif key == ord("["):
                    exposure_us = cam.set_exposure(exposure_us * 0.8, auto="Off")
                    status_msg = f"Exposure -> {exposure_us:.0f} us"
                    status_until = time.monotonic() + 1.5
                elif key == ord("]"):
                    exposure_us = cam.set_exposure(exposure_us * 1.25, auto="Off")
                    status_msg = f"Exposure -> {exposure_us:.0f} us"
                    status_until = time.monotonic() + 1.5
                elif key == ord("b"):
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    burst_dir = out_dir / f"burst_{ts}"
                    frames, stats = cam.capture_burst(duration_s=1.0)
                    save_sequence(frames, burst_dir, debayer=True, stats=stats, config=cfg)
                    status_msg = f"Burst: {stats.frames_captured} frames @ {stats.measured_fps_cam:.1f} fps -> {burst_dir.name}"
                    status_until = time.monotonic() + 3.5
                    print(status_msg)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        cv2.destroyAllWindows()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BiBaZu IDS USB3 Vision camera CLI")
    parser.add_argument("--device", default=None, help="Optional Aravis device ID")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show connected camera info and GenICam bounds")
    p_info.set_defaults(func=cmd_info)

    def add_cam_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--width", type=int, default=None, help="ROI width (px)")
        p.add_argument("--height", type=int, default=None, help="ROI height (px)")
        p.add_argument("--no-center-roi", dest="center_roi", action="store_false", help="Use OffsetX=0, OffsetY=0")
        p.add_argument("--binning", type=int, default=1, help="Symmetric sensor binning factor (1..8)")
        p.add_argument("--pixel-format", default="BayerRG8", help="GenICam pixel format")
        p.add_argument("--exposure-us", type=float, default=15000.0, help="Exposure time in microseconds")
        p.add_argument("--auto-exposure", action="store_true", help="Run one-shot auto exposure")
        p.add_argument("--auto-wb", action="store_true", help="Run one-shot auto white balance")
        p.add_argument("--gain", type=float, default=1.0, help="Linear analog gain factor")
        p.add_argument("--fps", type=float, default=None, help="Target FPS (default: max allowed)")

    p_snap = sub.add_parser("snapshot", help="Capture and save a single PNG frame")
    add_cam_args(p_snap)
    p_snap.add_argument("--out", default="captures/snapshot.png", help="Output PNG path")
    p_snap.add_argument("--raw", action="store_true", help="Save raw Bayer image instead of debayered BGR")
    p_snap.set_defaults(func=cmd_snapshot)

    p_live = sub.add_parser("live", help="Interactive OpenCV live preview window")
    add_cam_args(p_live)
    p_live.add_argument("--scale", type=float, default=0.5, help="Display scale factor (default: 0.5)")
    p_live.add_argument("--out-dir", default="captures/live", help="Directory for [s] snapshots and [b] bursts")
    p_live.set_defaults(func=cmd_live)

    p_bench = sub.add_parser("benchmark", help="Benchmark real FPS across full-res, ROI, and binning profiles")
    p_bench.add_argument("--duration", type=float, default=2.0, help="Seconds per benchmark profile")
    p_bench.add_argument("--exposure-us", type=float, default=2000.0, help="Short exposure time for max-FPS test")
    p_bench.add_argument("--gain", type=float, default=1.0, help="Linear gain factor")
    p_bench.add_argument("--pixel-format", default="BayerRG8", help="Pixel format")
    p_bench.set_defaults(func=cmd_benchmark)

    p_rec = sub.add_parser("record", help="Capture a RAM-buffered burst sequence to disk")
    add_cam_args(p_rec)
    p_rec.add_argument("--duration", type=float, default=1.5, help="Recording duration in seconds")
    p_rec.add_argument("--num-frames", type=int, default=None, help="Optional max frame count")
    p_rec.add_argument("--trigger", choices=["freerun", "software", "hardware"], default="freerun")
    p_rec.add_argument("--trigger-source", default="Line0", help="Hardware trigger line (e.g. Line0, Line1)")
    p_rec.add_argument("--trigger-activation", default="RisingEdge", help="Hardware trigger edge/level")
    p_rec.add_argument("--num-buffers", type=int, default=64, help="Aravis stream ring-buffer count")
    p_rec.add_argument("--out", default="captures/burst", help="Output directory")
    p_rec.add_argument("--raw", action="store_true", help="Save raw Bayer PNGs without debayering")
    p_rec.set_defaults(func=cmd_record)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
