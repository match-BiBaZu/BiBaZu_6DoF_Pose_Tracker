"""Camera intrinsic and chute extrinsic calibration (ChArUco & chessboard)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image


@dataclass
class BoardConfig:
    """Calibration target geometry (lengths in millimeters)."""

    board_type: str = "charuco"  # "charuco" | "chessboard"
    squares_x: int = 7  # ChArUco: squares along X; chessboard: inner corners along X
    squares_y: int = 5  # ChArUco: squares along Y; chessboard: inner corners along Y
    square_length_mm: float = 12.0
    marker_length_mm: float = 9.0
    aruco_dict: str = "DICT_4X4_50"
    legacy_pattern: bool = False
    marker_id_start: int = 0


@dataclass
class DetectionResult:
    """Detected 2D-3D correspondences on a single calibration image."""

    ok: bool
    obj_points_mm: np.ndarray  # (N, 3) float32
    img_points_px: np.ndarray  # (N, 2) float32
    charuco_ids: np.ndarray | None
    num_corners: int
    vis_bgr: np.ndarray


@dataclass
class IntrinsicsResult:
    """Calibrated pinhole + radial/tangential camera intrinsics."""

    camera_matrix: np.ndarray  # (3, 3) float64
    dist_coeffs: np.ndarray  # (5,) or (1, 5) float64
    image_size: tuple[int, int]  # (width, height)
    rms_px: float
    per_view_errors_px: list[float]
    num_used_images: int
    board_config: BoardConfig


@dataclass
class ExtrinsicsResult:
    """Calibrated camera-to-chute transform (translation in mm)."""

    T_cam_to_chute: np.ndarray  # (4, 4) float64, p_cam_mm = R @ p_chute_mm + t
    mean_reproj_error_px: float
    translation_std_mm: list[float]
    rotation_std_deg: float
    num_used_images: int
    board_config: BoardConfig


def _get_aruco_dict(name: str) -> cv2.aruco.Dictionary:
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown OpenCV ArUco dictionary: {name!r}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def create_charuco_board(cfg: BoardConfig) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.Dictionary]:
    """Create an OpenCV CharucoBoard and Dictionary from BoardConfig."""
    if cfg.board_type != "charuco":
        raise ValueError(f"Expected board_type='charuco', got {cfg.board_type!r}")
    dictionary = _get_aruco_dict(cfg.aruco_dict)
    board = cv2.aruco.CharucoBoard(
        (int(cfg.squares_x), int(cfg.squares_y)),
        float(cfg.square_length_mm),
        float(cfg.marker_length_mm),
        dictionary,
    )
    board.setLegacyPattern(bool(cfg.legacy_pattern))
    if int(cfg.marker_id_start) != 0:
        n_markers = len(board.getIds())
        ids = np.arange(int(cfg.marker_id_start), int(cfg.marker_id_start) + n_markers, dtype=np.int32)
        board = cv2.aruco.CharucoBoard(
            (int(cfg.squares_x), int(cfg.squares_y)),
            float(cfg.square_length_mm),
            float(cfg.marker_length_mm),
            dictionary,
            ids,
        )
        board.setLegacyPattern(bool(cfg.legacy_pattern))
    return board, dictionary


def generate_charuco_board(
    cfg: BoardConfig,
    out_png: str | Path,
    out_pdf: str | Path | None = None,
    dpi: int = 300,
    margin_mm: float = 10.0,
) -> tuple[Path, Path | None]:
    """Render an exact-scale ChArUco calibration target as PNG (and optional PDF)."""
    board, _ = create_charuco_board(cfg)
    px_per_mm = dpi / 25.4
    board_w_px = int(round(cfg.squares_x * cfg.square_length_mm * px_per_mm))
    board_h_px = int(round(cfg.squares_y * cfg.square_length_mm * px_per_mm))
    margin_px = int(round(margin_mm * px_per_mm))
    header_px = int(round(16.0 * px_per_mm))
    footer_px = int(round(14.0 * px_per_mm))

    board_gray = board.generateImage((board_w_px, board_h_px), marginSize=0, borderBits=1)
    total_w = board_w_px + 2 * margin_px
    total_h = header_px + board_h_px + footer_px + margin_px
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

    y0 = header_px
    x0 = margin_px
    canvas[y0 : y0 + board_h_px, x0 : x0 + board_w_px] = cv2.cvtColor(board_gray, cv2.COLOR_GRAY2BGR)

    # Printed specification header and 50 mm scale verification bar.
    title = (
        f"BiBaZu ChArUco {cfg.squares_x}x{cfg.squares_y} | "
        f"sq={cfg.square_length_mm:.1f}mm mk={cfg.marker_length_mm:.1f}mm | {cfg.aruco_dict}"
    )
    font_scale = max(0.45, px_per_mm * 0.085)
    thickness = max(1, int(round(px_per_mm * 0.18)))
    cv2.putText(canvas, title, (margin_px, int(header_px * 0.52)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Print at 100% / Actual Size (verify 50 mm bar below)",
        (margin_px, int(header_px * 0.86)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.78,
        (60, 60, 60),
        max(1, thickness - 1),
        cv2.LINE_AA,
    )

    bar_len_mm = 50.0
    bar_len_px = int(round(bar_len_mm * px_per_mm))
    bar_y = y0 + board_h_px + int(footer_px * 0.55)
    if margin_px + bar_len_px < total_w - margin_px:
        cv2.line(canvas, (margin_px, bar_y), (margin_px + bar_len_px, bar_y), (0, 0, 0), max(2, thickness + 1))
        tick_h = int(round(2.5 * px_per_mm))
        cv2.line(canvas, (margin_px, bar_y - tick_h), (margin_px, bar_y + tick_h), (0, 0, 0), max(2, thickness))
        cv2.line(canvas, (margin_px + bar_len_px, bar_y - tick_h), (margin_px + bar_len_px, bar_y + tick_h), (0, 0, 0), max(2, thickness))
        cv2.putText(
            canvas,
            "50.0 mm",
            (margin_px + bar_len_px + int(3 * px_per_mm), bar_y + int(1.5 * px_per_mm)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.85,
            (0, 0, 0),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    png_path = Path(out_png)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    pil_img.save(str(png_path), dpi=(dpi, dpi))

    pdf_path: Path | None = None
    if out_pdf is not None:
        pdf_path = Path(out_pdf)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(str(pdf_path), format="PDF", resolution=float(dpi))

    return png_path, pdf_path


def _draw_dashed_rect(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash_px: int,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for (sx, sy), (ex, ey) in edges:
        length = float(np.hypot(ex - sx, ey - sy))
        steps = max(1, int(length // max(1, dash_px)))
        for i in range(0, steps, 2):
            t0 = i / steps
            t1 = min(1.0, (i + 1) / steps)
            p0 = (int(round(sx + (ex - sx) * t0)), int(round(sy + (ey - sy) * t0)))
            p1 = (int(round(sx + (ex - sx) * t1)), int(round(sy + (ey - sy) * t1)))
            cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)


def generate_dual_charuco_a4(
    cfg_a: BoardConfig,
    cfg_b: BoardConfig,
    out_pdf: str | Path,
    out_png: str | Path | None = None,
    dpi: int = 300,
    label_a: str = "Board A",
    label_b: str = "Board B",
) -> tuple[Path, Path | None]:
    """Render two distinct ChArUco boards with disjoint marker IDs on one 1:1 A4 portrait sheet."""
    board_a, _ = create_charuco_board(cfg_a)
    board_b, _ = create_charuco_board(cfg_b)
    ids_a = [int(i) for i in board_a.getIds().flatten()]
    ids_b = [int(i) for i in board_b.getIds().flatten()]
    if not set(ids_a).isdisjoint(set(ids_b)):
        raise ValueError(f"Marker IDs of both boards must be disjoint, got {ids_a} and {ids_b}")

    px_per_mm = dpi / 25.4
    a4_w_px = int(round(210.0 * px_per_mm))
    a4_h_px = int(round(297.0 * px_per_mm))
    canvas = np.full((a4_h_px, a4_w_px, 3), 255, dtype=np.uint8)

    font_scale = max(0.35, px_per_mm * 0.055)
    thickness = max(1, int(round(px_per_mm * 0.14)))

    # Page header.
    cv2.putText(
        canvas,
        "BiBaZu Dual Mini ChArUco (A4 1:1)",
        (int(round(20.0 * px_per_mm)), int(round(16.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 1.2,
        (0, 0, 0),
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Print at 100% / Actual Size on A4 - verify 100.0 mm scale bar below",
        (int(round(20.0 * px_per_mm)), int(round(23.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.85,
        (70, 70, 70),
        thickness,
        cv2.LINE_AA,
    )

    slots = [
        (cfg_a, board_a, ids_a, label_a, 40.0),
        (cfg_b, board_b, ids_b, label_b, 157.0),
    ]
    quiet_mm = 10.0
    for cfg, board, ids, label, card_y_mm in slots:
        pat_w_mm = cfg.squares_x * cfg.square_length_mm
        pat_h_mm = cfg.squares_y * cfg.square_length_mm
        card_w_mm = pat_w_mm + 2.0 * quiet_mm
        card_h_mm = pat_h_mm + 2.0 * quiet_mm
        if card_w_mm > 190.0:
            raise ValueError(f"Board {label} width ({card_w_mm} mm) exceeds printable A4 width")

        card_x_mm = (210.0 - card_w_mm) * 0.5
        pat_x_mm = card_x_mm + quiet_mm
        pat_y_mm = card_y_mm + quiet_mm

        pat_w_px = int(round(pat_w_mm * px_per_mm))
        pat_h_px = int(round(pat_h_mm * px_per_mm))
        pat_x_px = int(round(pat_x_mm * px_per_mm))
        pat_y_px = int(round(pat_y_mm * px_per_mm))

        board_gray = board.generateImage((pat_w_px, pat_h_px), marginSize=0, borderBits=1)
        canvas[pat_y_px : pat_y_px + pat_h_px, pat_x_px : pat_x_px + pat_w_px] = cv2.cvtColor(
            board_gray, cv2.COLOR_GRAY2BGR
        )

        # Light cut-line box around 10 mm white quiet zone.
        c_x1 = int(round(card_x_mm * px_per_mm))
        c_y1 = int(round(card_y_mm * px_per_mm))
        c_x2 = int(round((card_x_mm + card_w_mm) * px_per_mm))
        c_y2 = int(round((card_y_mm + card_h_mm) * px_per_mm))
        _draw_dashed_rect(canvas, (c_x1, c_y1), (c_x2, c_y2), (175, 175, 175), max(1, thickness - 1), int(round(3.0 * px_per_mm)))

        info_line = (
            f"{label} (IDs {min(ids)}-{max(ids)}) | {cfg.squares_x}x{cfg.squares_y} | "
            f"sq={cfg.square_length_mm:.1f}mm mk={cfg.marker_length_mm:.1f}mm | {cfg.aruco_dict}"
        )
        cv2.putText(
            canvas,
            info_line,
            (c_x1, int(round((card_y_mm - 3.5) * px_per_mm))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.88,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    # 100.0 mm horizontal scale verification bar at the bottom.
    bar_w_px = int(round(100.0 * px_per_mm))
    bar_x1 = (a4_w_px - bar_w_px) // 2
    bar_x2 = bar_x1 + bar_w_px
    bar_xm = (bar_x1 + bar_x2) // 2
    bar_y = int(round(268.0 * px_per_mm))
    tick_h = int(round(3.0 * px_per_mm))
    cv2.line(canvas, (bar_x1, bar_y), (bar_x2, bar_y), (0, 0, 0), thickness + 1)
    for tx, txt in [(bar_x1, "0"), (bar_xm, "50"), (bar_x2, "100 mm")]:
        cv2.line(canvas, (tx, bar_y - tick_h), (tx, bar_y + tick_h), (0, 0, 0), thickness)
        cv2.putText(
            canvas,
            txt,
            (tx - int(round(3.0 * px_per_mm)), bar_y + int(round(8.0 * px_per_mm))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.8,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    pdf_path = Path(out_pdf)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(pdf_path), format="PDF", resolution=float(dpi))

    png_path: Path | None = None
    if out_png is not None:
        png_path = Path(out_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(str(png_path), dpi=(dpi, dpi))

    return pdf_path, png_path


def _to_gray_and_bgr(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim == 2:
        return image, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image.copy()


def detect_board_corners(
    image: np.ndarray,
    cfg: BoardConfig,
    min_corners: int = 6,
    charuco_board: cv2.aruco.CharucoBoard | None = None,
    charuco_detector: cv2.aruco.CharucoDetector | None = None,
) -> DetectionResult:
    """Detect 2D image corners and corresponding 3D board coordinates (mm)."""
    gray, vis = _to_gray_and_bgr(image)

    if cfg.board_type == "charuco":
        board = charuco_board if charuco_board is not None else create_charuco_board(cfg)[0]
        detector = charuco_detector if charuco_detector is not None else cv2.aruco.CharucoDetector(board)
        charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
        if marker_ids is not None and len(marker_ids) > 0:
            cv2.aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)

        if charuco_corners is None or charuco_ids is None or len(charuco_ids) < min_corners:
            n = 0 if charuco_ids is None else len(charuco_ids)
            return DetectionResult(False, np.zeros((0, 3), np.float32), np.zeros((0, 2), np.float32), None, n, vis)

        all_obj = board.getChessboardCorners().astype(np.float32)
        ids_flat = charuco_ids.flatten()
        obj_pts = all_obj[ids_flat]
        img_pts = charuco_corners.reshape(-1, 2).astype(np.float32)

        # Highlight detected chessboard clearly with convex hull, inner grid lines, and crisp corner circles.
        inner_cols = max(1, int(cfg.squares_x) - 1)
        pts_int = np.round(img_pts).astype(np.int32)
        if len(pts_int) >= 3:
            hull = cv2.convexHull(pts_int)
            cv2.polylines(vis, [hull], True, (0, 255, 0), 3, cv2.LINE_AA)
        corner_map = {int(cid): (int(p[0]), int(p[1])) for cid, p in zip(ids_flat, pts_int)}
        for cid, p0 in corner_map.items():
            if (cid % inner_cols) + 1 < inner_cols and (cid + 1) in corner_map:
                cv2.line(vis, p0, corner_map[cid + 1], (0, 230, 0), 2, cv2.LINE_AA)
            if (cid + inner_cols) in corner_map:
                cv2.line(vis, p0, corner_map[cid + inner_cols], (0, 230, 0), 2, cv2.LINE_AA)
            cv2.circle(vis, p0, 6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids, (0, 255, 0))
        return DetectionResult(True, obj_pts, img_pts, ids_flat, len(ids_flat), vis)

    if cfg.board_type == "chessboard":
        pattern_size = (int(cfg.squares_x), int(cfg.squares_y))
        flags_sb = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags_sb)
        if not found:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
            if found and corners is not None:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        if not found or corners is None:
            return DetectionResult(False, np.zeros((0, 3), np.float32), np.zeros((0, 2), np.float32), None, 0, vis)

        cv2.drawChessboardCorners(vis, pattern_size, corners, True)
        cols, rows = pattern_size
        grid = np.zeros((cols * rows, 3), dtype=np.float32)
        grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(cfg.square_length_mm)
        img_pts = corners.reshape(-1, 2).astype(np.float32)
        return DetectionResult(True, grid, img_pts, None, len(img_pts), vis)

    raise ValueError(f"Unsupported board_type: {cfg.board_type!r}")


def _load_images(image_paths: list[str | Path]) -> list[tuple[Path, np.ndarray]]:
    loaded: list[tuple[Path, np.ndarray]] = []
    for p in image_paths:
        path = Path(p)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read calibration image: {path}")
        loaded.append((path, img))
    return loaded


def calibrate_intrinsics(image_paths: list[str | Path], cfg: BoardConfig) -> IntrinsicsResult:
    """Calibrate camera intrinsics from multiple views of a ChArUco or chessboard target."""
    images = _load_images(image_paths)
    if not images:
        raise ValueError("No calibration images provided")

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None

    for _, img in images:
        h, w = img.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            raise ValueError(f"Mixed image sizes in calibration set: {img_size} vs {(w, h)}")
        det = detect_board_corners(img, cfg)
        if det.ok:
            obj_points.append(det.obj_points_mm)
            img_points.append(det.img_points_px)

    if len(obj_points) < 3:
        raise RuntimeError(f"Need at least 3 valid calibration views, only detected {len(obj_points)}")

    assert img_size is not None
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    per_view: list[float] = []
    for obj, img_p, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        err = float(np.sqrt(np.mean(np.sum((img_p - proj.reshape(-1, 2)) ** 2, axis=1))))
        per_view.append(err)

    return IntrinsicsResult(
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64).reshape(-1),
        image_size=img_size,
        rms_px=float(rms),
        per_view_errors_px=per_view,
        num_used_images=len(obj_points),
        board_config=cfg,
    )


def _project_to_so3(mat: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(mat)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def calibrate_extrinsics_chute(
    image_paths: list[str | Path],
    intrinsics: IntrinsicsResult,
    cfg: BoardConfig,
    board_to_chute_4x4: np.ndarray | None = None,
) -> ExtrinsicsResult:
    """Estimate static camera-to-chute 4x4 transform (mm) from one or more board images."""
    images = _load_images(image_paths)
    if not images:
        raise ValueError("No extrinsic images provided")

    t_chute_from_board = np.eye(4, dtype=np.float64) if board_to_chute_4x4 is None else np.asarray(board_to_chute_4x4, dtype=np.float64)
    t_board_from_chute = np.linalg.inv(t_chute_from_board)

    rots: list[np.ndarray] = []
    trans: list[np.ndarray] = []
    reproj_errors: list[float] = []

    for _, img in images:
        det = detect_board_corners(img, cfg)
        if not det.ok:
            continue
        ok, rvec, tvec = cv2.solvePnP(
            det.obj_points_mm,
            det.img_points_px,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(
            det.obj_points_mm,
            det.img_points_px,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
            rvec,
            tvec,
        )
        proj, _ = cv2.projectPoints(det.obj_points_mm, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs)
        err = float(np.sqrt(np.mean(np.sum((det.img_points_px - proj.reshape(-1, 2)) ** 2, axis=1))))
        reproj_errors.append(err)

        rot_cb, _ = cv2.Rodrigues(rvec)
        t_cam_from_board = np.eye(4, dtype=np.float64)
        t_cam_from_board[:3, :3] = rot_cb
        t_cam_from_board[:3, 3] = tvec.reshape(3)

        t_cam_from_chute = t_cam_from_board @ t_board_from_chute
        rots.append(t_cam_from_chute[:3, :3])
        trans.append(t_cam_from_chute[:3, 3])

    if not rots:
        raise RuntimeError("Board could not be detected in any extrinsic calibration image")

    r_mean = _project_to_so3(np.mean(np.stack(rots, axis=0), axis=0))
    t_arr = np.stack(trans, axis=0)
    t_mean = np.mean(t_arr, axis=0)
    t_std = np.std(t_arr, axis=0)

    rot_diffs_deg: list[float] = []
    for r in rots:
        trace_val = np.clip((np.trace(r_mean.T @ r) - 1.0) * 0.5, -1.0, 1.0)
        rot_diffs_deg.append(float(np.degrees(np.arccos(trace_val))))

    t_out = np.eye(4, dtype=np.float64)
    t_out[:3, :3] = r_mean
    t_out[:3, 3] = t_mean

    return ExtrinsicsResult(
        T_cam_to_chute=t_out,
        mean_reproj_error_px=float(np.mean(reproj_errors)),
        translation_std_mm=[round(float(x), 4) for x in t_std],
        rotation_std_deg=round(float(np.std(rot_diffs_deg)), 4),
        num_used_images=len(rots),
        board_config=cfg,
    )


def draw_chute_overlay(
    bgr: np.ndarray,
    intrinsics: IntrinsicsResult,
    T_cam_to_chute: np.ndarray,
    axis_length_mm: float = 50.0,
    grid_step_mm: float = 20.0,
    grid_extent_mm: tuple[float, float] = (120.0, 80.0),
) -> np.ndarray:
    """Draw metric chute plane grid (Z=0) and coordinate axes onto a BGR image."""
    vis = bgr.copy()
    rvec, _ = cv2.Rodrigues(T_cam_to_chute[:3, :3])
    tvec = T_cam_to_chute[:3, 3].reshape(3, 1)

    max_x, max_y = grid_extent_mm
    xs = np.arange(0.0, max_x + 1e-6, grid_step_mm)
    ys = np.arange(0.0, max_y + 1e-6, grid_step_mm)

    lines_3d: list[tuple[np.ndarray, np.ndarray]] = []
    for x in xs:
        lines_3d.append((np.array([x, 0.0, 0.0]), np.array([x, max_y, 0.0])))
    for y in ys:
        lines_3d.append((np.array([0.0, y, 0.0]), np.array([max_x, y, 0.0])))

    pts_flat = np.array([p for pair in lines_3d for p in pair], dtype=np.float32)
    proj, _ = cv2.projectPoints(pts_flat, rvec, tvec, intrinsics.camera_matrix, intrinsics.dist_coeffs)
    proj_2d = np.round(proj.reshape(-1, 2)).astype(int)
    for idx in range(0, len(proj_2d), 2):
        p0 = tuple(proj_2d[idx])
        p1 = tuple(proj_2d[idx + 1])
        cv2.line(vis, p0, p1, (200, 200, 0), 1, cv2.LINE_AA)

    cv2.drawFrameAxes(vis, intrinsics.camera_matrix, intrinsics.dist_coeffs, rvec, tvec, float(axis_length_mm), 3)
    return vis


def save_intrinsics(res: IntrinsicsResult, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_width": int(res.image_size[0]),
        "image_height": int(res.image_size[1]),
        "camera_matrix": res.camera_matrix.tolist(),
        "dist_coeffs": res.dist_coeffs.tolist(),
        "rms_px": float(res.rms_px),
        "per_view_errors_px": [float(e) for e in res.per_view_errors_px],
        "num_used_images": int(res.num_used_images),
        "board_config": asdict(res.board_config),
    }
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out


def load_intrinsics(path: str | Path) -> IntrinsicsResult:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return IntrinsicsResult(
        camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
        image_size=(int(data["image_width"]), int(data["image_height"])),
        rms_px=float(data["rms_px"]),
        per_view_errors_px=[float(e) for e in data.get("per_view_errors_px", [])],
        num_used_images=int(data.get("num_used_images", 0)),
        board_config=BoardConfig(**data["board_config"]),
    )


def save_extrinsics(res: ExtrinsicsResult, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "units": "mm",
        "convention": "p_cam_mm = T_cam_to_chute @ p_chute_mm",
        "T_cam_to_chute": res.T_cam_to_chute.tolist(),
        "mean_reproj_error_px": float(res.mean_reproj_error_px),
        "translation_std_mm": list(res.translation_std_mm),
        "rotation_std_deg": float(res.rotation_std_deg),
        "num_used_images": int(res.num_used_images),
        "board_config": asdict(res.board_config),
    }
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out


def load_extrinsics(path: str | Path) -> ExtrinsicsResult:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExtrinsicsResult(
        T_cam_to_chute=np.asarray(data["T_cam_to_chute"], dtype=np.float64),
        mean_reproj_error_px=float(data["mean_reproj_error_px"]),
        translation_std_mm=[float(x) for x in data.get("translation_std_mm", [0.0, 0.0, 0.0])],
        rotation_std_deg=float(data.get("rotation_std_deg", 0.0)),
        num_used_images=int(data.get("num_used_images", 0)),
        board_config=BoardConfig(**data["board_config"]),
    )
