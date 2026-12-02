"""CLI tool for camera intrinsic & chute extrinsic calibration."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import (
    BoardConfig,
    calibrate_extrinsics_chute,
    calibrate_intrinsics,
    create_charuco_board,
    detect_board_corners,
    draw_chute_overlay,
    generate_charuco_board,
    generate_dual_charuco_a4,
    load_intrinsics,
    save_extrinsics,
    save_intrinsics,
)
from .camera import CameraConfig, IdsAravisCamera, debayer_to_bgr


_BOARD_PRESETS: dict[str, BoardConfig] = {
    "uwa-mobile-pro-v1": BoardConfig(
        board_type="charuco",
        squares_x=9,
        squares_y=7,
        square_length_mm=45.0,
        marker_length_mm=33.0,
        aruco_dict="DICT_5X5_250",
        legacy_pattern=False,
        marker_id_start=100,
    ),
    "uwa-mobile-a4": BoardConfig(
        board_type="charuco",
        squares_x=7,
        squares_y=5,
        square_length_mm=38.0,
        marker_length_mm=28.0,
        aruco_dict="DICT_4X4_100",
        legacy_pattern=False,
        marker_id_start=75,
    ),
    "chute-7x5": BoardConfig(
        board_type="charuco",
        squares_x=7,
        squares_y=5,
        square_length_mm=12.0,
        marker_length_mm=9.0,
        aruco_dict="DICT_4X4_50",
        legacy_pattern=False,
        marker_id_start=0,
    ),
    "chute-7x5-a": BoardConfig(
        board_type="charuco",
        squares_x=7,
        squares_y=5,
        square_length_mm=12.0,
        marker_length_mm=9.0,
        aruco_dict="DICT_4X4_50",
        legacy_pattern=False,
        marker_id_start=0,
    ),
    "chute-7x5-b": BoardConfig(
        board_type="charuco",
        squares_x=7,
        squares_y=5,
        square_length_mm=12.0,
        marker_length_mm=9.0,
        aruco_dict="DICT_4X4_50",
        legacy_pattern=False,
        marker_id_start=20,
    ),
}


def _board_cfg_from_args(args: argparse.Namespace) -> BoardConfig:
    if getattr(args, "preset", None):
        p = _BOARD_PRESETS[args.preset]
        return BoardConfig(
            board_type=p.board_type,
            squares_x=p.squares_x,
            squares_y=p.squares_y,
            square_length_mm=p.square_length_mm,
            marker_length_mm=p.marker_length_mm,
            aruco_dict=p.aruco_dict,
            legacy_pattern=p.legacy_pattern,
            marker_id_start=p.marker_id_start,
        )
    return BoardConfig(
        board_type=args.board_type,
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length_mm=args.square_mm,
        marker_length_mm=args.marker_mm,
        aruco_dict=args.dict,
        legacy_pattern=args.legacy_pattern,
        marker_id_start=args.marker_id_start,
    )


def _add_board_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=sorted(_BOARD_PRESETS.keys()), default=None, help="Named calibration board preset")
    p.add_argument("--board-type", choices=["charuco", "chessboard"], default="charuco")
    p.add_argument("--squares-x", type=int, default=7, help="ChArUco squares X or chessboard inner corners X")
    p.add_argument("--squares-y", type=int, default=5, help="ChArUco squares Y or chessboard inner corners Y")
    p.add_argument("--square-mm", type=float, default=12.0, help="Square side length in mm")
    p.add_argument("--marker-mm", type=float, default=9.0, help="ArUco marker side length in mm (ChArUco)")
    p.add_argument("--dict", default="DICT_4X4_50", help="OpenCV ArUco dictionary name")
    p.add_argument("--marker-id-start", type=int, default=0, help="First ArUco marker ID on ChArUco board")
    p.add_argument("--legacy-pattern", action="store_true", help="Use OpenCV <4.6 legacy ChArUco layout")


def _collect_images(images_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No calibration images found in {images_dir}")
    return paths


def cmd_generate_board(args: argparse.Namespace) -> int:
    cfg = _board_cfg_from_args(args)
    if cfg.board_type != "charuco":
        raise ValueError("generate-board only generates ChArUco boards")
    out_dir = Path(args.out_dir)
    png_path = out_dir / f"{args.prefix}.png"
    pdf_path = out_dir / f"{args.prefix}.pdf"
    png_out, pdf_out = generate_charuco_board(cfg, png_path, pdf_path, dpi=args.dpi, margin_mm=args.margin_mm)
    print(f"Generated ChArUco PNG: {png_out}")
    if pdf_out is not None:
        print(f"Generated ChArUco PDF: {pdf_out}")
    print(
        f"  Active pattern: {cfg.squares_x * cfg.square_length_mm:.1f} x {cfg.squares_y * cfg.square_length_mm:.1f} mm "
        f"({cfg.squares_x}x{cfg.squares_y} squares, sq={cfg.square_length_mm:.1f} mm, mk={cfg.marker_length_mm:.1f} mm)"
    )
    return 0


def cmd_generate_dual_board(args: argparse.Namespace) -> int:
    cfg_a = BoardConfig(
        board_type="charuco",
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length_mm=args.square_mm,
        marker_length_mm=args.marker_mm,
        aruco_dict=args.dict,
        legacy_pattern=args.legacy_pattern,
        marker_id_start=args.marker_id_start_a,
    )
    cfg_b = BoardConfig(
        board_type="charuco",
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length_mm=args.square_mm,
        marker_length_mm=args.marker_mm,
        aruco_dict=args.dict,
        legacy_pattern=args.legacy_pattern,
        marker_id_start=args.marker_id_start_b,
    )
    out_dir = Path(args.out_dir)
    pdf_path = out_dir / f"{args.prefix}.pdf"
    png_path = out_dir / f"{args.prefix}.png"
    pdf_out, png_out = generate_dual_charuco_a4(cfg_a, cfg_b, pdf_path, png_path, dpi=args.dpi)
    print(f"Generated Dual ChArUco A4 PDF: {pdf_out}")
    if png_out is not None:
        print(f"Generated Dual ChArUco A4 PNG: {png_out}")
    return 0


def cmd_capture(args: argparse.Namespace) -> int:
    cfg_board = _board_cfg_from_args(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_cfg = CameraConfig(
        width=args.width,
        height=args.height,
        exposure_us=None if args.auto_exposure else args.exposure_us,
        exposure_auto="Once" if args.auto_exposure else "Off",
        gain=args.gain,
        balance_white_auto="Once" if args.auto_wb else "Off",
        fps=args.fps,
        num_buffers=4,
    )

    max_corners = (
        (cfg_board.squares_x - 1) * (cfg_board.squares_y - 1)
        if cfg_board.board_type == "charuco"
        else cfg_board.squares_x * cfg_board.squares_y
    )
    board_label = args.preset or (
        f"{cfg_board.board_type} {cfg_board.squares_x}x{cfg_board.squares_y} "
        f"({cfg_board.square_length_mm:.0f}mm)"
    )

    charuco_board = None
    charuco_detector = None
    if cfg_board.board_type == "charuco":
        charuco_board, _ = create_charuco_board(cfg_board)
        charuco_detector = cv2.aruco.CharucoDetector(charuco_board)

    win_name = "BiBaZu Calibration Capture"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    saved = 0
    window_sized = False
    window_seen_visible = False
    status_msg = ""
    status_until = 0.0
    fps_ema = 0.0
    last_t = time.monotonic()

    stop_requested = False

    def _on_sigterm(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        with IdsAravisCamera(cam_cfg) as cam:
            cam.start_acquisition(num_buffers=4)
            exposure_us = float(cam.get_info()["exposure_us"])
            print(
                f"Calibration capture ready ({board_label}, IDs from {cfg_board.marker_id_start}): "
                "[SPACE/s] save frame, [a] auto-exp, [[ / ]] exp -/+, [q/ESC] quit."
            )
            while not stop_requested:
                frame = cam.grab_latest_frame(timeout_ms=2000)
                now = time.monotonic()
                dt = max(1e-6, now - last_t)
                last_t = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

                bgr = debayer_to_bgr(frame.image_raw, frame.pixel_format)
                if args.scale != 1.0:
                    preview_bgr = cv2.resize(bgr, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                else:
                    preview_bgr = bgr

                det = detect_board_corners(
                    preview_bgr,
                    cfg_board,
                    charuco_board=charuco_board,
                    charuco_detector=charuco_detector,
                )
                vis_disp = det.vis_bgr

                if not window_sized:
                    cv2.resizeWindow(win_name, vis_disp.shape[1], vis_disp.shape[0])
                    window_sized = True

                state_txt = (
                    f"BOARD ERKANNT ({det.num_corners}/{max_corners} Ecken)"
                    if det.ok
                    else f"Suche Board... ({det.num_corners}/{max_corners} Ecken)"
                )
                state_col = (0, 255, 0) if det.ok else (0, 165, 255)
                line1 = f"{board_label} | {fps_ema:4.1f} fps | {state_txt} | Gespeichert: {saved} | exp: {exposure_us:.0f} us"
                line2 = "Tasten: [LEERTASTE / s] Speichern   [a] Auto-Bel.   [[ / ]] Bel. -/+   [q / ESC] Beenden"
                hud_lines = [(line1, state_col), (line2, (235, 235, 235))]
                if status_msg and now < status_until:
                    hud_lines.append((status_msg, (0, 235, 255)))

                box_h = 16 + 26 * len(hud_lines)
                box_w = min(vis_disp.shape[1] - 16, 980)
                overlay = vis_disp.copy()
                cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.65, vis_disp, 0.35, 0, vis_disp)
                for idx, (text, col) in enumerate(hud_lines):
                    cv2.putText(vis_disp, text, (16, 32 + idx * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)

                cv2.imshow(win_name, vis_disp)
                key = cv2.waitKey(1) & 0xFF
                vis_prop = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE)
                if vis_prop >= 1:
                    window_seen_visible = True
                elif window_seen_visible and vis_prop < 1:
                    break

                if key in (ord("q"), 27):
                    break
                elif key == ord("a"):
                    exposure_us = cam.set_exposure(None, auto="Once")
                    status_msg = f"Auto-Belichtung -> {exposure_us:.0f} us"
                    status_until = time.monotonic() + 2.0
                    print(status_msg)
                elif key == ord("["):
                    exposure_us = cam.set_exposure(exposure_us * 0.8, auto="Off")
                    status_msg = f"Belichtung -> {exposure_us:.0f} us"
                    status_until = time.monotonic() + 1.5
                elif key == ord("]"):
                    exposure_us = cam.set_exposure(exposure_us * 1.25, auto="Off")
                    status_msg = f"Belichtung -> {exposure_us:.0f} us"
                    status_until = time.monotonic() + 1.5
                elif key in (ord(" "), ord("s")):
                    if not det.ok and not args.allow_unverified:
                        status_msg = f"Nicht gespeichert: nur {det.num_corners} Ecken erkannt"
                        status_until = time.monotonic() + 1.5
                        print(f"Skipped save: only {det.num_corners} corners detected")
                        continue
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    out_file = out_dir / f"calib_{saved:03d}_{ts}.png"
                    cv2.imwrite(str(out_file), bgr)
                    saved += 1
                    status_msg = f"Gespeichert: {out_file.name} ({det.num_corners} Ecken)"
                    status_until = time.monotonic() + 1.5
                    print(f"Saved {out_file} ({det.num_corners} corners)")
                    time.sleep(0.05)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        cv2.destroyAllWindows()
    return 0


def cmd_intrinsics(args: argparse.Namespace) -> int:
    cfg = _board_cfg_from_args(args)
    images = _collect_images(Path(args.images_dir))
    res = calibrate_intrinsics(images, cfg)
    out_yaml = save_intrinsics(res, args.out)
    print(f"Saved intrinsics: {out_yaml}")
    print(f"  Images used: {res.num_used_images}/{len(images)}, image_size={res.image_size}, RMS={res.rms_px:.4f} px")
    print(f"  K:\n{np.array2string(res.camera_matrix, precision=2)}")
    print(f"  dist_coeffs: {np.array2string(res.dist_coeffs, precision=5)}")

    # Save undistortion preview of the first image.
    sample = cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
    if sample is not None:
        undist = cv2.undistort(sample, res.camera_matrix, res.dist_coeffs)
        sample_path = out_yaml.parent / "undistorted_sample.png"
        cv2.imwrite(str(sample_path), undist)
        print(f"  Saved undistortion check: {sample_path}")
    return 0


def cmd_extrinsics(args: argparse.Namespace) -> int:
    cfg = _board_cfg_from_args(args)
    intrinsics = load_intrinsics(args.intrinsics)
    images = _collect_images(Path(args.images_dir))

    t_chute_from_board = np.eye(4, dtype=np.float64)
    if args.yaw_deg != 0.0:
        t_chute_from_board[:3, :3] = Rotation.from_euler("z", args.yaw_deg, degrees=True).as_matrix()
    t_chute_from_board[:3, 3] = [args.offset_x_mm, args.offset_y_mm, args.offset_z_mm]

    res = calibrate_extrinsics_chute(images, intrinsics, cfg, board_to_chute_4x4=t_chute_from_board)
    out_yaml = save_extrinsics(res, args.out)
    print(f"Saved chute extrinsics: {out_yaml}")
    print(
        f"  Images used: {res.num_used_images}/{len(images)}, "
        f"reproj_err={res.mean_reproj_error_px:.4f} px, "
        f"t_std_mm={res.translation_std_mm}, rot_std_deg={res.rotation_std_deg:.4f}"
    )

    sample = cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
    if sample is not None:
        overlay = draw_chute_overlay(sample, intrinsics, res.T_cam_to_chute)
        overlay_path = out_yaml.parent / "extrinsics_overlay.png"
        cv2.imwrite(str(overlay_path), overlay)
        print(f"  Saved verification overlay: {overlay_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BiBaZu ChArUco / chessboard camera calibration CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-board", help="Generate printable exact-scale ChArUco PNG + PDF")
    _add_board_args(p_gen)
    p_gen.add_argument("--dpi", type=int, default=300)
    p_gen.add_argument("--margin-mm", type=float, default=10.0)
    p_gen.add_argument("--out-dir", default="assets/calibration_boards")
    p_gen.add_argument("--prefix", default="charuco_chute_7x5_12mm")
    p_gen.set_defaults(func=cmd_generate_board)

    p_dual = sub.add_parser("generate-dual-board", help="Generate two distinct ChArUco boards on one 1:1 A4 PDF/PNG")
    p_dual.add_argument("--squares-x", type=int, default=7)
    p_dual.add_argument("--squares-y", type=int, default=5)
    p_dual.add_argument("--square-mm", type=float, default=12.0)
    p_dual.add_argument("--marker-mm", type=float, default=9.0)
    p_dual.add_argument("--dict", default="DICT_4X4_50")
    p_dual.add_argument("--legacy-pattern", action="store_true")
    p_dual.add_argument("--marker-id-start-a", type=int, default=0)
    p_dual.add_argument("--marker-id-start-b", type=int, default=20)
    p_dual.add_argument("--dpi", type=int, default=300)
    p_dual.add_argument("--out-dir", default="assets/calibration_boards")
    p_dual.add_argument("--prefix", default="charuco_chute_dual_7x5_12mm_A4")
    p_dual.set_defaults(func=cmd_generate_dual_board)

    p_cap = sub.add_parser("capture", help="Interactively capture calibration images from IDS camera")
    _add_board_args(p_cap)
    p_cap.add_argument("--out-dir", default="captures/calib_intrinsics")
    p_cap.add_argument("--width", type=int, default=None)
    p_cap.add_argument("--height", type=int, default=None)
    p_cap.add_argument("--exposure-us", type=float, default=15000.0)
    p_cap.add_argument("--auto-exposure", action="store_true")
    p_cap.add_argument("--auto-wb", action="store_true")
    p_cap.add_argument("--gain", type=float, default=1.0)
    p_cap.add_argument("--fps", type=float, default=None)
    p_cap.add_argument("--scale", type=float, default=0.5)
    p_cap.add_argument("--allow-unverified", action="store_true")
    p_cap.set_defaults(func=cmd_capture)

    p_int = sub.add_parser("intrinsics", help="Calibrate camera intrinsics from captured board images")
    _add_board_args(p_int)
    p_int.add_argument("--images-dir", required=True)
    p_int.add_argument("--out", default="calibration/intrinsics.yaml")
    p_int.set_defaults(func=cmd_intrinsics)

    p_ext = sub.add_parser("extrinsics", help="Calibrate camera-to-chute extrinsics from chute board image(s)")
    _add_board_args(p_ext)
    p_ext.add_argument("--intrinsics", required=True, help="Path to intrinsics.yaml")
    p_ext.add_argument("--images-dir", required=True)
    p_ext.add_argument("--offset-x-mm", type=float, default=0.0, help="Board origin X in chute frame (mm)")
    p_ext.add_argument("--offset-y-mm", type=float, default=0.0, help="Board origin Y in chute frame (mm)")
    p_ext.add_argument("--offset-z-mm", type=float, default=0.0, help="Board Z thickness above belt in chute frame (mm)")
    p_ext.add_argument("--yaw-deg", type=float, default=0.0, help="Board rotation about chute Z in degrees")
    p_ext.add_argument("--out", default="calibration/extrinsics.yaml")
    p_ext.set_defaults(func=cmd_extrinsics)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
