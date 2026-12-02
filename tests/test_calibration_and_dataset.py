"""Unit tests for ChArUco/chessboard calibration and BiBaZu_Stable_ComponentPoses loader."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bibazu_tracker.calibration import (  # noqa: E402
    BoardConfig,
    IntrinsicsResult,
    calibrate_extrinsics_chute,
    calibrate_intrinsics,
    create_charuco_board,
    detect_board_corners,
    draw_chute_overlay,
    generate_charuco_board,
    generate_dual_charuco_a4,
    load_extrinsics,
    load_intrinsics,
    save_extrinsics,
    save_intrinsics,
)
from bibazu_tracker.dataset import ComponentDataset, DEFAULT_DATASET_ROOT  # noqa: E402


def _render_planar_target_view(
    target_gray: np.ndarray,
    target_size_mm: tuple[float, float],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    T_cam_from_board: np.ndarray,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Render exact pinhole + Brown-Conrady distorted view of a planar target (mm)."""
    w_img, h_img = image_size
    u, v = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32))
    pts_px = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(pts_px, camera_matrix, dist_coeffs).reshape(-1, 2)
    rays_cam = np.concatenate([undist, np.ones((len(undist), 1), dtype=np.float64)], axis=1)

    t_board_from_cam = np.linalg.inv(T_cam_from_board)
    rot_bc = t_board_from_cam[:3, :3]
    origin_board = t_board_from_cam[:3, 3]
    dirs_board = (rot_bc @ rays_cam.T).T

    # Intersect ray (origin_board + s * dirs_board) with board plane Z = 0.
    valid_ray = np.abs(dirs_board[:, 2]) > 1e-6
    s = np.zeros(len(dirs_board), dtype=np.float64)
    s[valid_ray] = -origin_board[2] / dirs_board[valid_ray, 2]
    in_front = valid_ray & (s > 0)

    pts_board = origin_board[None, :] + s[:, None] * dirs_board
    h_t, w_t = target_gray.shape[:2]
    w_mm, h_mm = target_size_mm
    map_x = np.full((h_img * w_img,), -1.0, dtype=np.float32)
    map_y = np.full((h_img * w_img,), -1.0, dtype=np.float32)
    map_x[in_front] = (pts_board[in_front, 0] / w_mm * w_t - 0.5).astype(np.float32)
    map_y[in_front] = (pts_board[in_front, 1] / h_mm * h_t - 0.5).astype(np.float32)

    rendered = cv2.remap(
        target_gray,
        map_x.reshape(h_img, w_img),
        map_y.reshape(h_img, w_img),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=245,
    )
    return cv2.cvtColor(rendered, cv2.COLOR_GRAY2BGR)


def _make_pose_cam_from_board(
    euler_xyz_deg: tuple[float, float, float],
    center_cam_mm: tuple[float, float, float],
    board_center_mm: tuple[float, float],
) -> np.ndarray:
    rot = Rotation.from_euler("xyz", euler_xyz_deg, degrees=True).as_matrix()
    center_b = np.array([board_center_mm[0], board_center_mm[1], 0.0], dtype=np.float64)
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = rot
    t_mat[:3, 3] = np.array(center_cam_mm, dtype=np.float64) - rot @ center_b
    return t_mat


class TestCalibration(unittest.TestCase):
    def test_charuco_synthetic_intrinsics_and_extrinsics(self) -> None:
        cfg = BoardConfig(
            board_type="charuco",
            squares_x=7,
            squares_y=5,
            square_length_mm=12.0,
            marker_length_mm=9.0,
            aruco_dict="DICT_4X4_50",
        )
        board, _ = create_charuco_board(cfg)
        w_mm = cfg.squares_x * cfg.square_length_mm
        h_mm = cfg.squares_y * cfg.square_length_mm
        px_per_mm = 12
        target_gray = board.generateImage((int(w_mm * px_per_mm), int(h_mm * px_per_mm)), marginSize=0, borderBits=1)

        img_size = (1280, 960)
        k_gt = np.array([[1200.0, 0.0, 640.0], [0.0, 1200.0, 480.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_gt = np.array([-0.12, 0.02, 0.0, 0.0, 0.0], dtype=np.float64)

        view_specs = [
            ((0.0, 0.0, 0.0), (0.0, 0.0, 210.0)),
            ((25.0, -20.0, 10.0), (-45.0, -30.0, 220.0)),
            ((-28.0, 22.0, -15.0), (50.0, 35.0, 240.0)),
            ((20.0, 30.0, 30.0), (-40.0, 35.0, 260.0)),
            ((-22.0, -28.0, -30.0), (55.0, -35.0, 280.0)),
            ((32.0, 10.0, 45.0), (-30.0, 25.0, 195.0)),
            ((-30.0, -8.0, -45.0), (35.0, -25.0, 310.0)),
            ((12.0, -32.0, 20.0), (45.0, 0.0, 230.0)),
            ((-12.0, 32.0, -20.0), (-45.0, 0.0, 250.0)),
            ((22.0, 22.0, 65.0), (35.0, -30.0, 270.0)),
            ((-22.0, -22.0, -65.0), (-35.0, 30.0, 300.0)),
            ((8.0, 15.0, 90.0), (20.0, -15.0, 190.0)),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            png_p, pdf_p = generate_charuco_board(cfg, tmp_dir / "board.png", tmp_dir / "board.pdf", dpi=150)
            self.assertTrue(png_p.exists() and pdf_p is not None and pdf_p.exists())

            intr_paths: list[Path] = []
            for idx, (eul, pos) in enumerate(view_specs):
                t_cb = _make_pose_cam_from_board(eul, pos, (w_mm * 0.5, h_mm * 0.5))
                img = _render_planar_target_view(target_gray, (w_mm, h_mm), k_gt, dist_gt, t_cb, img_size)
                p = tmp_dir / f"intr_{idx:02d}.png"
                cv2.imwrite(str(p), img)
                intr_paths.append(p)

            intr = calibrate_intrinsics(intr_paths, cfg)
            self.assertEqual(intr.num_used_images, len(view_specs))
            self.assertLess(intr.rms_px, 0.5)
            self.assertLess(abs(intr.camera_matrix[0, 0] - k_gt[0, 0]) / k_gt[0, 0], 0.01)
            self.assertLess(abs(intr.camera_matrix[1, 1] - k_gt[1, 1]) / k_gt[1, 1], 0.01)

            intr_yaml = save_intrinsics(intr, tmp_dir / "intrinsics.yaml")
            intr_loaded = load_intrinsics(intr_yaml)
            np.testing.assert_allclose(intr_loaded.camera_matrix, intr.camera_matrix, atol=1e-6)

            # Extrinsic test with known T_cam_to_chute and board_to_chute offset.
            t_cam_chute_gt = _make_pose_cam_from_board((15.0, -10.0, 8.0), (10.0, -5.0, 260.0), (w_mm * 0.5, h_mm * 0.5))
            t_chute_from_board = np.eye(4, dtype=np.float64)
            t_chute_from_board[:3, 3] = [12.0, 5.0, 0.0]
            t_cam_board_gt = t_cam_chute_gt @ t_chute_from_board

            ext_paths: list[Path] = []
            for i in range(3):
                img_ext = _render_planar_target_view(target_gray, (w_mm, h_mm), k_gt, dist_gt, t_cam_board_gt, img_size)
                p = tmp_dir / f"ext_{i}.png"
                cv2.imwrite(str(p), img_ext)
                ext_paths.append(p)

            intr_gt = IntrinsicsResult(k_gt, dist_gt, img_size, 0.0, [], 1, cfg)
            ext_gt = calibrate_extrinsics_chute(ext_paths, intr_gt, cfg, board_to_chute_4x4=t_chute_from_board)
            self.assertLess(ext_gt.mean_reproj_error_px, 0.5)
            t_err_gt_mm = float(np.linalg.norm(ext_gt.T_cam_to_chute[:3, 3] - t_cam_chute_gt[:3, 3]))
            r_rel_gt = ext_gt.T_cam_to_chute[:3, :3].T @ t_cam_chute_gt[:3, :3]
            ang_err_gt_deg = float(np.degrees(np.arccos(np.clip((np.trace(r_rel_gt) - 1.0) * 0.5, -1.0, 1.0))))
            self.assertLess(t_err_gt_mm, 0.3)
            self.assertLess(ang_err_gt_deg, 0.2)

            ext = calibrate_extrinsics_chute(ext_paths, intr_loaded, cfg, board_to_chute_4x4=t_chute_from_board)
            self.assertLess(ext.mean_reproj_error_px, 0.5)
            t_err_mm = float(np.linalg.norm(ext.T_cam_to_chute[:3, 3] - t_cam_chute_gt[:3, 3]))
            r_rel = ext.T_cam_to_chute[:3, :3].T @ t_cam_chute_gt[:3, :3]
            ang_err_deg = float(np.degrees(np.arccos(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))))
            self.assertLess(t_err_mm, 1.0)
            self.assertLess(ang_err_deg, 0.3)

            ext_yaml = save_extrinsics(ext, tmp_dir / "extrinsics.yaml")
            ext_loaded = load_extrinsics(ext_yaml)
            np.testing.assert_allclose(ext_loaded.T_cam_to_chute, ext.T_cam_to_chute, atol=1e-6)

            overlay = draw_chute_overlay(cv2.imread(str(ext_paths[0])), intr_loaded, ext_loaded.T_cam_to_chute)
            self.assertEqual(overlay.shape, (img_size[1], img_size[0], 3))

    def test_chessboard_detection_and_pnp(self) -> None:
        cfg = BoardConfig(board_type="chessboard", squares_x=7, squares_y=5, square_length_mm=15.0)
        # Render an 8x6 square chessboard (which has 7x5 inner corners).
        sq_px = 60
        cols_sq, rows_sq = cfg.squares_x + 1, cfg.squares_y + 1
        board_gray = np.full((rows_sq * sq_px, cols_sq * sq_px), 255, dtype=np.uint8)
        for r in range(rows_sq):
            for c in range(cols_sq):
                if (r + c) % 2 == 0:
                    board_gray[r * sq_px : (r + 1) * sq_px, c * sq_px : (c + 1) * sq_px] = 0

        # Add one-square white border so outer corners are cleanly visible.
        pad = sq_px
        bordered = cv2.copyMakeBorder(board_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        w_mm = (cols_sq + 2) * cfg.square_length_mm
        h_mm = (rows_sq + 2) * cfg.square_length_mm
        # Shift board origin so inner corner (0,0) lies at (2*sq_mm, 2*sq_mm) on the rendered image.
        k_gt = np.array([[1000.0, 0.0, 500.0], [0.0, 1000.0, 400.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_gt = np.zeros(5, dtype=np.float64)
        t_cb = _make_pose_cam_from_board((12.0, -14.0, 6.0), (0.0, 0.0, 320.0), (w_mm * 0.5, h_mm * 0.5))
        img = _render_planar_target_view(bordered, (w_mm, h_mm), k_gt, dist_gt, t_cb, (1000, 800))

        det = detect_board_corners(img, cfg)
        self.assertTrue(det.ok)
        self.assertEqual(det.num_corners, 35)

    def test_uwa_mobile_pro_v1_marker_offset(self) -> None:
        cfg = BoardConfig(
            board_type="charuco",
            squares_x=9,
            squares_y=7,
            square_length_mm=45.0,
            marker_length_mm=33.0,
            aruco_dict="DICT_5X5_250",
            legacy_pattern=False,
            marker_id_start=100,
        )
        board, _ = create_charuco_board(cfg)
        ids = board.getIds().flatten()
        self.assertEqual(len(ids), 31)
        self.assertEqual(int(ids[0]), 100)
        self.assertEqual(int(ids[-1]), 130)

        img = board.generateImage((900, 700), marginSize=30, borderBits=1)
        det = detect_board_corners(img, cfg)
        self.assertTrue(det.ok)
        self.assertEqual(det.num_corners, 48)

    def test_dual_mini_charuco_a4_disjoint_detection(self) -> None:
        cfg_a = BoardConfig(
            board_type="charuco",
            squares_x=7,
            squares_y=5,
            square_length_mm=12.0,
            marker_length_mm=9.0,
            aruco_dict="DICT_4X4_50",
            legacy_pattern=False,
            marker_id_start=0,
        )
        cfg_b = BoardConfig(
            board_type="charuco",
            squares_x=7,
            squares_y=5,
            square_length_mm=12.0,
            marker_length_mm=9.0,
            aruco_dict="DICT_4X4_50",
            legacy_pattern=False,
            marker_id_start=20,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pdf_p, png_p = generate_dual_charuco_a4(
                cfg_a, cfg_b, tmp_dir / "dual.pdf", tmp_dir / "dual.png", dpi=150
            )
            self.assertTrue(pdf_p.exists() and png_p is not None and png_p.exists())
            sheet = cv2.imread(str(png_p), cv2.IMREAD_COLOR)
            h_img = sheet.shape[0]

            det_a = detect_board_corners(sheet, cfg_a)
            det_b = detect_board_corners(sheet, cfg_b)
            self.assertTrue(det_a.ok)
            self.assertTrue(det_b.ok)
            self.assertEqual(det_a.num_corners, 24)
            self.assertEqual(det_b.num_corners, 24)
            self.assertLess(float(np.max(det_a.img_points_px[:, 1])), h_img * 0.5)
            self.assertGreater(float(np.min(det_b.img_points_px[:, 1])), h_img * 0.5)


class TestComponentDataset(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_DATASET_ROOT.exists(), "BiBaZu_Stable_ComponentPoses not present")
    def test_load_all_39_workpieces_and_chute_grounding(self) -> None:
        ds = ComponentDataset(DEFAULT_DATASET_ROOT)
        names = ds.list_workpieces()
        self.assertEqual(len(names), 39)

        for name in names:
            wp = ds.load_workpiece(name, condition="stationary")
            self.assertGreater(len(wp.face_vertices_mm), 0, msg=f"{name} empty mesh")
            self.assertGreater(wp.volume_mm3, 0.0, msg=f"{name} non-positive volume")
            self.assertGreater(len(wp.poses), 0, msg=f"{name} no stable poses")

        for name in ("Df1a", "Qf1i", "Rf1a", "Kf1i"):
            wp = ds.load_workpiece(name, condition="stationary")
            t_chute_from_mesh = ds.pose_to_matrix_mm(wp, wp.poses[0])
            verts = wp.face_vertices_mm.reshape(-1, 3)
            verts_chute = (t_chute_from_mesh[:3, :3] @ verts.T).T + t_chute_from_mesh[:3, 3]
            min_y = float(np.min(verts_chute[:, 1]))
            min_z = float(np.min(verts_chute[:, 2]))
            self.assertLessEqual(abs(min_z), 1.0, msg=f"{name} P000 min_z={min_z:.3f} mm")
            self.assertLessEqual(abs(min_y), 1.0, msg=f"{name} P000 min_y={min_y:.3f} mm")


if __name__ == "__main__":
    unittest.main()
