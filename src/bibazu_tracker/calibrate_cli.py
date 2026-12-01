"""CLI tool for camera intrinsic & chute extrinsic calibration."""

from __future__ import annotations

import argparse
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
    detect_board_corners,
    draw_chute_overlay,
    generate_charuco_board,
    load_intrinsics,
    save_extrinsics,
    save_intrinsics,
)
from .camera import CameraConfig, IdsAravisCamera, debayer_to_bgr


def _board_cfg_from_args(args: argparse.Namespace) -> BoardConfig:
    return BoardConfig(
        board_type=args.board_type,
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length_mm=args.square_mm,
        marker_length_mm=args.marker_mm,
        aruco_dict=args.dict,
        legacy_pattern=args.legacy_pattern,
    )


def _add_board_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--board-type", choices=["charuco", "chessboard"], default="charuco")
    p.add_argument("--squares-x", type=int, default=7, help="ChArUco squares X or chessboard inner corners X")
    p.add_argument("--squares-y", type=int, default=5, help="ChArUco squares Y or chessboard inner corners Y")
    p.add_argument("--square-mm", type=float, default=12.0, help="Square side length in mm")
    p.add_argument("--marker-mm", type=float, default=9.0, help="ArUco marker side length in mm (ChArUco)")
    p.add_argument("--dict", default="DICT_4X4_50", help="OpenCV ArUco dictionary name")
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
    )

    win_name = "BiBaZu Calibration Capture"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    saved = 0
    with IdsAravisCamera(cam_cfg) as cam:
        cam.start_acquisition()
        print("Calibration capture ready: [SPACE] save frame, [a] auto-exp, [q/ESC] quit.")
        while True:
            frame = cam.grab_frame(timeout_ms=2000)
            bgr = debayer_to_bgr(frame.image_raw, frame.pixel_format)
            det = detect_board_corners(bgr, cfg_board)
            vis = det.vis_bgr
            status = (
                f"Detected: {det.num_corners} corners | Saved: {saved} | "
                "[SPACE] save  [a] auto-exp  [q/ESC] quit"
            )
            color = (0, 255, 0) if det.ok else (0, 140, 255)
            cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 920), 48), (0, 0, 0), -1)
            cv2.putText(vis, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            if args.scale != 1.0:
                vis_disp = cv2.resize(vis, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            else:
                vis_disp = vis
            cv2.imshow(win_name, vis_disp)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("a"):
                exp = cam.set_exposure(None, auto="Once")
                print(f"Auto-exposure -> {exp:.1f} us")
            elif key == ord(" "):
                if not det.ok and not args.allow_unverified:
                    print(f"Skipped save: only {det.num_corners} corners detected")
                    continue
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                out_file = out_dir / f"calib_{saved:03d}_{ts}.png"
                cv2.imwrite(str(out_file), bgr)
                saved += 1
                print(f"Saved {out_file} ({det.num_corners} corners)")
                time.sleep(0.05)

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
