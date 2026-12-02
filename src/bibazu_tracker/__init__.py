"""BiBaZu 6DoF Pose Tracker package."""

from .calibration import (
    BoardConfig,
    DetectionResult,
    ExtrinsicsResult,
    IntrinsicsResult,
    calibrate_extrinsics_chute,
    calibrate_intrinsics,
    detect_board_corners,
    draw_chute_overlay,
    generate_charuco_board,
    generate_dual_charuco_a4,
    load_extrinsics,
    load_intrinsics,
    save_extrinsics,
    save_intrinsics,
)
from .camera import CameraConfig, CapturedFrame, IdsAravisCamera, debayer_to_bgr, save_sequence
from .dataset import ComponentDataset, StablePose, WorkpieceData

__all__ = [
    "BoardConfig",
    "CameraConfig",
    "CapturedFrame",
    "ComponentDataset",
    "DetectionResult",
    "ExtrinsicsResult",
    "IdsAravisCamera",
    "IntrinsicsResult",
    "StablePose",
    "WorkpieceData",
    "calibrate_extrinsics_chute",
    "calibrate_intrinsics",
    "debayer_to_bgr",
    "detect_board_corners",
    "draw_chute_overlay",
    "generate_charuco_board",
    "generate_dual_charuco_a4",
    "load_extrinsics",
    "load_intrinsics",
    "save_extrinsics",
    "save_intrinsics",
    "save_sequence",
]
