"""Loader for BiBaZu_Stable_ComponentPoses CAD meshes, symmetries, and stable poses."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_DATASET_ROOT = Path("/home/rosmatch/BiBaZu_ws/BiBaZu_Stable_ComponentPoses")


@dataclass
class StablePose:
    """Single observed stable pose in the chute coordinate frame."""

    pose_id: str
    label: str
    rank: int
    group_id: str
    incidence_percent: float
    quaternion_xyzw: np.ndarray  # (4,) part_to_chute
    position_com_chute_mm: np.ndarray  # (3,) CoM in chute frame (mm)


@dataclass
class WorkpieceData:
    """Loaded CAD mesh, mass properties, symmetries, and stable poses for one workpiece."""

    name: str
    stl_path: Path
    face_vertices_mm: np.ndarray  # (M, 3, 3) float64
    com_mesh_mm: np.ndarray  # (3,) float64
    volume_mm3: float
    bbox_min_mm: np.ndarray  # (3,) float64
    bbox_max_mm: np.ndarray  # (3,) float64
    symmetry_symbol: str | None
    symmetry_quaternions_xyzw: np.ndarray  # (K, 4) float64
    poses: list[StablePose]


def load_stl(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load binary or ASCII STL into (unique_vertices (N,3), face_vertices (M,3,3))."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + n_tri * 50:
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            arr = np.frombuffer(raw[84:], dtype=dtype)
            face_verts = arr["v"].astype(np.float64)
            verts = face_verts.reshape(-1, 3)
            return verts, face_verts

    # Fallback ASCII STL parser.
    text = raw.decode("utf-8", errors="ignore")
    tri_verts: list[list[float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("vertex "):
            parts = stripped.split()
            if len(parts) == 4:
                tri_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not tri_verts or len(tri_verts) % 3 != 0:
        raise ValueError(f"Could not parse STL file: {p}")
    verts = np.asarray(tri_verts, dtype=np.float64)
    return verts, verts.reshape(-1, 3, 3)


def compute_mesh_com_and_volume(face_vertices_mm: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute exact uniform-density center of mass (mm) and volume (mm^3) via signed tetrahedra."""
    v0 = face_vertices_mm[:, 0, :]
    v1 = face_vertices_mm[:, 1, :]
    v2 = face_vertices_mm[:, 2, :]
    signed_vol6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    total_vol6 = float(np.sum(signed_vol6))
    if abs(total_vol6) < 1e-9:
        pts = face_vertices_mm.reshape(-1, 3)
        return np.mean(pts, axis=0), 0.0
    tet_centroids = (v0 + v1 + v2) * 0.25
    com = np.sum(signed_vol6[:, None] * tet_centroids, axis=0) / total_vol6
    return com.astype(np.float64), abs(total_vol6) / 6.0


class ComponentDataset:
    """Interface to BiBaZu_Stable_ComponentPoses CAD models and stable-pose catalogues."""

    def __init__(self, root_dir: str | Path = DEFAULT_DATASET_ROOT) -> None:
        self.root_dir = Path(root_dir)
        index_path = self.root_dir / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Dataset index.json not found at {index_path}")
        self._index = json.loads(index_path.read_text(encoding="utf-8"))

    def list_workpieces(self) -> list[str]:
        """Return all workpiece names listed in index.json."""
        return [entry["workpiece"] for entry in self._index["workpieces"]]

    def load_workpiece(self, name: str, condition: str = "stationary") -> WorkpieceData:
        """Load STL mesh, uniform-density CoM, symmetry, and stable poses for one workpiece."""
        part_dir = self.root_dir / name
        stl_path = part_dir / f"{name}.stl"
        cat_path = part_dir / "catalogue" / "grouped_10000" / condition / "catalogue.json"
        if not stl_path.exists():
            raise FileNotFoundError(f"STL not found: {stl_path}")
        if not cat_path.exists():
            raise FileNotFoundError(f"Catalogue not found: {cat_path}")

        verts, face_verts = load_stl(stl_path)
        com_mm, vol_mm3 = compute_mesh_com_and_volume(face_verts)
        bbox_min = np.min(verts, axis=0)
        bbox_max = np.max(verts, axis=0)

        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        rec = cat.get("settings", {}).get("recognition", {})
        sym_symbol = rec.get("symmetry_symbol")
        sym_quats = np.asarray(
            rec.get("symmetry_quaternions_xyzw", [[0.0, 0.0, 0.0, 1.0]]),
            dtype=np.float64,
        )

        poses: list[StablePose] = []
        for entry in cat.get("poses", []):
            poses.append(
                StablePose(
                    pose_id=str(entry["id"]),
                    label=str(entry["label"]),
                    rank=int(entry["rank"]),
                    group_id=str(entry["group_id"]),
                    incidence_percent=float(entry["incidence_percent"]),
                    quaternion_xyzw=np.asarray(entry["quaternion_xyzw"], dtype=np.float64),
                    position_com_chute_mm=np.asarray(entry["position_com_chute_mm"], dtype=np.float64),
                )
            )

        return WorkpieceData(
            name=name,
            stl_path=stl_path,
            face_vertices_mm=face_verts,
            com_mesh_mm=com_mm,
            volume_mm3=vol_mm3,
            bbox_min_mm=bbox_min,
            bbox_max_mm=bbox_max,
            symmetry_symbol=sym_symbol,
            symmetry_quaternions_xyzw=sym_quats,
            poses=poses,
        )

    @staticmethod
    def pose_to_matrix_mm(
        workpiece: WorkpieceData,
        pose: StablePose,
        x_override_mm: float | None = None,
    ) -> np.ndarray:
        """Return 4x4 transform T_chute_from_mesh (mm): p_chute = R @ (p_mesh - com_mesh) + pos_com_chute."""
        rot = Rotation.from_quat(pose.quaternion_xyzw).as_matrix()
        pos_chute = pose.position_com_chute_mm.copy()
        if x_override_mm is not None:
            pos_chute[0] = float(x_override_mm)

        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, :3] = rot
        t_mat[:3, 3] = pos_chute - rot @ workpiece.com_mesh_mm
        return t_mat
