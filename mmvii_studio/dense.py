"""Phase 5 Dense MVS providers, Point Cloud I/O & clipping, Ground Classification, DSM/DTM, and Contours.

Supports both explicit external companion providers (OpenMVS, COLMAP, verified MMVII
EpipRectification / DenseMatchEpipGen, PDAL, gdal_contour) and zero-dependency vectorized
NumPy implementations for ground classification, DSM/DTM gridding, and GeoJSON/DXF contour
extraction so every workflow runs cleanly out of the box.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from pyproj import CRS

from . import geodata
from . import metashape as ms
from . import mmvii
from . import mmvii_ori
from .project import horizontal

# Standard ASPRS LAS classification codes
ASPRS_UNCLASSIFIED = 1
ASPRS_GROUND = 2
ASPRS_LOW_VEG = 3
ASPRS_MED_VEG = 4
ASPRS_HIGH_VEG = 5
ASPRS_BUILDING = 6
ASPRS_NOISE = 7

ASPRS_CLASS_NAMES: dict[int, str] = {
    0: "Created / Never Classified",
    1: "Unclassified",
    2: "Ground",
    3: "Low Vegetation",
    4: "Medium Vegetation",
    5: "High Vegetation",
    6: "Building",
    7: "Low Point (Noise)",
    9: "Water",
}

ASPRS_CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (160, 160, 160),
    1: (180, 180, 180),
    2: (166, 118, 68),   # brown ground
    3: (144, 210, 110),  # light green
    4: (76, 175, 80),    # medium green
    5: (27, 118, 45),    # dark green
    6: (214, 72, 66),    # red buildings
    7: (255, 0, 255),    # magenta noise
    9: (45, 130, 215),   # blue water
}

STUDIO_PRODUCTS_DIR = "Studio-Products"
PREVIEW_SIZE = 2048


# ---------------- Provider Discovery ----------------

@dataclass(frozen=True)
class ProviderStatus:
    id: str
    label: str
    available: bool
    exe: str | None = None
    detail: str = ""


def available_dense_providers() -> list[ProviderStatus]:
    """Explicitly report available dense MVS, ground classification, and contour engines."""
    mmvii_exe = mmvii.find_mmvii()
    colmap_exe = shutil.which("colmap")
    omvs_exe = shutil.which("DensifyPointCloud")
    pdal_exe = shutil.which("pdal")
    gdal_c = shutil.which("gdal_contour")
    return [
        ProviderStatus(
            "openmvs", "OpenMVS (InterfaceCOLMAP + DensifyPointCloud)",
            omvs_exe is not None, omvs_exe,
            f"Found {omvs_exe}" if omvs_exe else "Install OpenMVS and add DensifyPointCloud to PATH.",
        ),
        ProviderStatus(
            "colmap", "COLMAP PatchMatch Stereo",
            colmap_exe is not None, colmap_exe,
            f"Found {colmap_exe}" if colmap_exe else "Install COLMAP and add 'colmap' to PATH.",
        ),
        ProviderStatus(
            "mmvii_epip", "MMVII Epipolar Dense Matching (EpipRectification + DenseMatchEpipGen)",
            mmvii_exe is not None, mmvii_exe,
            f"Uses {mmvii_exe}" if mmvii_exe else "Configure MMVII binary first.",
        ),
        ProviderStatus(
            "pdal", "PDAL (filters.smrf / writers.gdal)",
            pdal_exe is not None, pdal_exe,
            f"Found {pdal_exe}" if pdal_exe else "Optional — Studio uses its native NumPy filter when PDAL is absent.",
        ),
        ProviderStatus(
            "gdal_contour", "GDAL gdal_contour",
            gdal_c is not None, gdal_c,
            f"Found {gdal_c}" if gdal_c else "Optional — Studio uses native marching-squares GeoJSON/DXF when absent.",
        ),
    ]


# ---------------- MMVII -> COLMAP / OpenMVS Export & MMVII Epip CLI ----------------

def _rot_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix to unit quaternion (qw, qx, qy, qz)."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    return (qw / n, qx / n, qy / n, qz / n)


def export_mmvii_to_colmap(ori: mmvii_ori.MMVIIOrientation, out_dir: Path) -> Path:
    """Export an MMVII orientation to COLMAP text model (`cameras.txt`, `images.txt`, `points3D.txt`).

    Uses COLMAP's ``OPENCV`` model (`fx, fy, cx, cy, k1, k2, p1, p2`) and world-to-camera
    convention ``X_cam = R_w2c @ X_world + t`` where ``R_w2c = R_c2w^T`` and ``t = -R_w2c @ C``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_ids: dict[str, int] = {}
    cam_lines = ["# Camera list with one line of data per camera:",
                 "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid, (cname, cal) in enumerate(sorted(ori.calibrations.items()), 1):
        cam_ids[cname] = cid
        fx = float(cal.f + cal.b1)
        fy = float(cal.f)
        cx = float(cal.width * 0.5 + cal.cx)
        cy = float(cal.height * 0.5 + cal.cy)
        cam_lines.append(
            f"{cid} OPENCV {int(cal.width)} {int(cal.height)} "
            f"{fx:.8f} {fy:.8f} {cx:.8f} {cy:.8f} "
            f"{cal.k1:.10g} {cal.k2:.10g} {cal.p1:.10g} {cal.p2:.10g}"
        )
    (out_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")

    img_lines = ["# Image list with two lines of data per image:",
                 "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
                 "#   POINTS2D[] as (X, Y, POINT3D_ID)"]
    for iid, pose in enumerate(ori.poses, 1):
        cid = cam_ids.get(pose.calib_name, 1)
        R_w2c = np.asarray(pose.rot, dtype=np.float64).T
        C = np.asarray(pose.center, dtype=np.float64)
        t = -R_w2c @ C
        qw, qx, qy, qz = _rot_to_quat_wxyz(R_w2c)
        img_lines.append(
            f"{iid} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} "
            f"{t[0]:.12g} {t[1]:.12g} {t[2]:.12g} {cid} {pose.image_key}"
        )
        img_lines.append("")  # empty POINTS2D line
    (out_dir / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    (out_dir / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n",
        encoding="utf-8",
    )
    return out_dir


def build_mmvii_epip_rect_cmd(
    im1: str,
    im2: str,
    ori_in: str,
    *,
    tiep_dir: str = "",
    z_interval: tuple[float, float] | None = None,
    save_model: bool = True,
    mask: bool = True,
    out_dir: str = "",
) -> list[str]:
    """Exact CLI arguments for ``MMVII EpipRectification`` (`src/Epip/EpipResampingAppli.cpp`)."""
    cmd = ["EpipRectification", im1, im2, ori_in]
    if tiep_dir:
        cmd.append(f"TieP={tiep_dir}")
    elif z_interval is not None:
        cmd.append(f"ZIntv=[{mmvii._fmt(z_interval[0])},{mmvii._fmt(z_interval[1])}]")
    if save_model:
        cmd.append("SaveModel=true")
    if mask:
        cmd.append("Mask=true")
    if out_dir:
        cmd.append(f"OutDir={out_dir}")
    return cmd


def build_mmvii_dense_match_cmd(
    mode: str,
    im1: str,
    im2: str,
    *,
    out_px: str = "Px12.tif",
    sz_tile: tuple[int, int] | None = None,
) -> list[str]:
    """Exact CLI arguments for ``MMVII DenseMatchEpipGen`` (`src/DenseMatch/EpipGenDenseMatch.cpp`)."""
    cmd = ["DenseMatchEpipGen", mode, im1, im2, f"Out={out_px}"]
    if sz_tile is not None:
        cmd.append(f"SzTile=[{int(sz_tile[0])},{int(sz_tile[1])}]")
    return cmd


def build_colmap_mvs_commands(image_dir: Path, sparse_dir: Path, workspace_dir: Path,
                              downscale: int = 2) -> list[list[str]]:
    """Explicit COLMAP PatchMatch Stereo + Fusion command sequence."""
    ws = str(workspace_dir)
    max_size = 2000 if downscale >= 4 else (3200 if downscale >= 2 else 6000)
    return [
        [
            "colmap", "image_undistorter",
            "--image_path", str(image_dir),
            "--input_path", str(sparse_dir),
            "--output_path", ws,
            "--output_type", "COLMAP",
            "--max_image_size", str(max_size),
        ],
        [
            "colmap", "patch_match_stereo",
            "--workspace_path", ws,
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "true",
        ],
        [
            "colmap", "stereo_fusion",
            "--workspace_path", ws,
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_path", str(Path(workspace_dir) / "fused.ply"),
        ],
    ]


def build_openmvs_commands(image_dir: Path, colmap_ws: Path, out_mvs: Path,
                           resolution_level: int = 1) -> list[list[str]]:
    """Explicit OpenMVS InterfaceCOLMAP + DensifyPointCloud command sequence."""
    scene_mvs = out_mvs / "scene.mvs"
    return [
        [
            "InterfaceCOLMAP",
            "-i", str(colmap_ws),
            "-o", str(scene_mvs),
            "--image-folder", str(image_dir),
        ],
        [
            "DensifyPointCloud",
            str(scene_mvs),
            "--resolution-level", str(int(resolution_level)),
            "-o", str(out_mvs / "scene_dense.mvs"),
        ],
    ]


# ---------------- Point Cloud PLY Writer & 3D Region Box Clipping ----------------

@dataclass(frozen=True)
class RegionBox:
    """Axis-aligned 3D reconstruction / clipping region box (Metashape Region equivalent)."""
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float

    @classmethod
    def from_points(cls, xyz: np.ndarray, pad_frac: float = 0.05) -> "RegionBox":
        arr = np.asarray(xyz, dtype=np.float64)
        if arr.size == 0:
            return cls(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        span = np.maximum(hi - lo, 1e-3)
        pad = span * float(pad_frac)
        return cls(
            float(lo[0] - pad[0]), float(hi[0] + pad[0]),
            float(lo[1] - pad[1]), float(hi[1] + pad[1]),
            float(lo[2] - pad[2]), float(hi[2] + pad[2]),
        )

    def mask(self, xyz: np.ndarray) -> np.ndarray:
        arr = np.asarray(xyz, dtype=np.float64)
        return (
            (arr[:, 0] >= self.xmin) & (arr[:, 0] <= self.xmax)
            & (arr[:, 1] >= self.ymin) & (arr[:, 1] <= self.ymax)
            & (arr[:, 2] >= self.zmin) & (arr[:, 2] <= self.zmax)
        )

    def to_dict(self) -> dict:
        return asdict(self)


def clip_cloud_region(cloud: geodata.PointCloud, region: RegionBox) -> geodata.PointCloud:
    """Return a new PointCloud containing only points inside ``region``."""
    keep = region.mask(cloud.xyz)
    new_xyz = cloud.xyz[keep]
    new_props = {k: v[keep] for k, v in cloud.props.items()}
    return geodata.PointCloud(new_xyz, new_props, len(new_xyz))


def write_ply(
    path: Path,
    xyz: np.ndarray,
    *,
    rgb: np.ndarray | None = None,
    classification: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
) -> Path:
    """Write a binary little-endian PLY point cloud compatible with :func:`geodata.read_ply`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(xyz, dtype=np.float64)
    n = len(pts)

    fields: list[tuple[str, str]] = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        "property double x",
        "property double y",
        "property double z",
    ]
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    if classification is not None:
        fields.append(("classification", "u1"))
        header.append("property uchar classification")
    if confidence is not None:
        fields.append(("confidence", "<f4"))
        header.append("property float confidence")
    header.append("end_header\n")

    rec = np.empty(n, dtype=np.dtype(fields))
    if n:
        rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        if rgb is not None:
            c = np.asarray(rgb)
            if np.issubdtype(c.dtype, np.floating):
                c = np.clip(np.rint(c * 255.0), 0, 255).astype(np.uint8)
            else:
                c = c.astype(np.uint8, copy=False)
            rec["red"], rec["green"], rec["blue"] = c[:, 0], c[:, 1], c[:, 2]
        if classification is not None:
            rec["classification"] = np.asarray(classification, dtype=np.uint8)
        if confidence is not None:
            rec["confidence"] = np.asarray(confidence, dtype=np.float32)

    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        if n:
            rec.tofile(f)
    return path


def colorize_cloud_by_mode(
    cloud: geodata.PointCloud,
    mode: str = "Colors",
) -> np.ndarray:
    """Return Nx3 float32 RGB colors in [0, 1] for 3D display modes:
    ``Colors``, ``Elevation``, ``Classes``, or ``Confidence``.
    """
    n = len(cloud.xyz)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    m = mode.strip().lower()

    if m == "classes":
        cls_arr = cloud.props.get("classification")
        if cls_arr is None:
            cls_arr = cloud.props.get("class")
        if cls_arr is None:
            cls_arr = cloud.props.get("scalar_classification")
        if cls_arr is not None:
            cls_u = np.asarray(cls_arr, dtype=np.int32)
            out = np.full((n, 3), 0.70, dtype=np.float32)
            for code, rgb255 in ASPRS_CLASS_COLORS.items():
                sel = cls_u == code
                if sel.any():
                    out[sel] = np.array(rgb255, dtype=np.float32) / 255.0
            return out

    if m == "confidence":
        conf = cloud.props.get("confidence")
        if conf is None:
            conf = cloud.props.get("scalar_confidence")
        if conf is not None:
            v = np.asarray(conf, dtype=np.float32)
            lo, hi = float(np.nanpercentile(v, 2)), float(np.nanpercentile(v, 98))
            t = np.clip((v - lo) / (hi - lo if hi > lo else 1.0), 0.0, 1.0)
            # Red (low) -> Yellow -> Green (high)
            r = np.clip(2.0 * (1.0 - t), 0.0, 1.0)
            g = np.clip(2.0 * t, 0.0, 1.0)
            b = np.full_like(t, 0.15)
            return np.column_stack([r, g, b]).astype(np.float32)

    if m == "elevation":
        z = cloud.xyz[:, 2]
        lo, hi = float(np.nanpercentile(z, 2)), float(np.nanpercentile(z, 98))
        t = np.clip((z - lo) / (hi - lo if hi > lo else 1.0), 0.0, 1.0).astype(np.float32)
        # Terrain ramp: blue/teal -> green -> ochre -> white
        r = np.clip(1.6 * t - 0.2, 0.0, 1.0)
        g = np.clip(1.0 - np.abs(t - 0.45) * 1.4, 0.15, 1.0)
        b = np.clip(1.0 - 1.5 * t, 0.0, 1.0) + np.clip(2.0 * (t - 0.75), 0.0, 0.9)
        return np.clip(np.column_stack([r, g, b]), 0.0, 1.0).astype(np.float32)

    # Default: natural RGB colors from PLY
    return cloud.rgb().astype(np.float32)


# ---------------- Ground Point Classification (PDAL + Pure-NumPy Progressive Filter) ----------------

@dataclass(frozen=True)
class GroundClassConfig:
    """Metashape 2.3.2 ClassifyGroundPoints parameter defaults."""
    max_angle_deg: float = 10.0
    max_distance_m: float = 1.0
    cell_size_m: float = 50.0
    max_terrain_slope_deg: float = 10.0
    grid_step_m: float = 0.0  # 0 = auto (~cell_size / 25, clamped to [0.5, 5.0])


def _sliding_min_1d_axis1(arr: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(H*W) 1D sliding minimum along axis 1 via van Herk / Gil-Werman prefix-suffix blocks.

    Expects NaNs already replaced with ``+inf`` so ``np.minimum.accumulate`` runs in tight C loops.
    """
    h, w = arr.shape
    if w == 0 or radius <= 0:
        return arr.copy()
    win = 2 * radius + 1
    if radius >= w - 1:
        return np.broadcast_to(arr.min(axis=1, keepdims=True), (h, w)).copy()
    total = w + 2 * radius
    rem = (-total) % win
    padded = np.full((h, total + rem), np.inf, dtype=arr.dtype)
    padded[:, radius:radius + w] = arr
    n_blocks = padded.shape[1] // win
    blocks = padded.reshape(h, n_blocks, win)
    g = np.minimum.accumulate(blocks, axis=2).reshape(h, -1)
    h_suf = np.minimum.accumulate(blocks[:, :, ::-1], axis=2)[:, :, ::-1].reshape(h, -1)
    return np.minimum(h_suf[:, :w], g[:, win - 1:win - 1 + w])


def _morph_min_2d(grid: np.ndarray, radius: int) -> np.ndarray:
    """Separable 2D sliding minimum ignoring NaNs (pure NumPy, exact O(H*W) independent of radius)."""
    if radius <= 0:
        return grid.copy()
    work = np.where(np.isfinite(grid), grid, np.inf)
    horiz = _sliding_min_1d_axis1(work, radius)
    vert = _sliding_min_1d_axis1(np.ascontiguousarray(horiz.T), radius).T
    out = np.ascontiguousarray(vert)
    out[~np.isfinite(out)] = np.nan
    return out


def _morph_max_2d(grid: np.ndarray, radius: int) -> np.ndarray:
    """Separable 2D sliding maximum ignoring NaNs."""
    return -_morph_min_2d(-grid, radius)


def _fill_grid_nan(grid: np.ndarray, max_passes: int = 32) -> np.ndarray:
    """Iterative 4-neighbour mean diffusion to fill NaN cells in a DEM / ground surface."""
    g = grid.astype(np.float32, copy=True)
    h, w = g.shape
    acc = np.empty_like(g)
    cnt = np.empty_like(g)
    for _ in range(max_passes):
        finite = np.isfinite(g)
        missing = ~finite
        if not missing.any():
            break
        acc.fill(0.0)
        cnt.fill(0.0)
        val = np.where(finite, g, np.float32(0.0))
        if h > 1:
            acc[1:, :] += val[:-1, :]
            cnt[1:, :] += finite[:-1, :]
            acc[:-1, :] += val[1:, :]
            cnt[:-1, :] += finite[1:, :]
        if w > 1:
            acc[:, 1:] += val[:, :-1]
            cnt[:, 1:] += finite[:, :-1]
            acc[:, :-1] += val[:, 1:]
            cnt[:, :-1] += finite[:, 1:]
        fill = missing & (cnt > 0.0)
        if not fill.any():
            break
        g[fill] = acc[fill] / cnt[fill]
    return g


def classify_ground_numpy(xyz: np.ndarray, cfg: GroundClassConfig | None = None) -> np.ndarray:
    """Classify ground points (ASPRS class 2) vs non-ground (class 1) via progressive
    morphological opening (SMRF-inspired) purely in vectorized NumPy.
    """
    c = cfg or GroundClassConfig()
    pts = np.asarray(xyz, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)

    xmin, ymin = float(pts[:, 0].min()), float(pts[:, 1].min())
    xmax, ymax = float(pts[:, 0].max()), float(pts[:, 1].max())
    span = max(xmax - xmin, ymax - ymin, 1.0)
    step = c.grid_step_m if c.grid_step_m > 0 else float(np.clip(c.cell_size_m / 25.0, 0.5, 5.0))
    # Keep grid bounded for very large spans
    step = max(step, span / 1024.0)

    cols = max(2, int(math.ceil((xmax - xmin) / step)) + 1)
    rows = max(2, int(math.ceil((ymax - ymin) / step)) + 1)
    ci = np.clip(np.floor((pts[:, 0] - xmin) / step).astype(np.int32), 0, cols - 1)
    ri = np.clip(np.floor((pts[:, 1] - ymin) / step).astype(np.int32), 0, rows - 1)
    flat = ri * cols + ci

    # 1. Minimum elevation surface Z_min per cell
    z_min_flat = np.full(rows * cols, np.inf, dtype=np.float64)
    np.minimum.at(z_min_flat, flat, pts[:, 2])
    z_min_flat[~np.isfinite(z_min_flat)] = np.nan
    z_min = z_min_flat.reshape(rows, cols).astype(np.float32)
    z_base = _fill_grid_nan(z_min)

    # 2. Progressive morphological opening up to cell_size_m / 2
    max_rad = max(1, min(16, int(round((c.cell_size_m * 0.5) / step))))
    tan_slope = math.tan(math.radians(max(0.5, c.max_terrain_slope_deg)))
    obj_mask = np.zeros((rows, cols), dtype=bool)
    surf = z_base.copy()
    rad = 1
    while rad <= max_rad:
        opened = _morph_max_2d(_morph_min_2d(surf, rad), rad)
        dh_thresh = float(tan_slope * rad * step)
        obj_mask |= (surf - opened) > dh_thresh
        surf = opened
        rad = rad * 2 if rad < max_rad else max_rad + 1

    # 3. Interpolate ground surface across non-ground (building/tree) cells
    ground_grid = z_min.copy()
    ground_grid[obj_mask] = np.nan
    if np.isfinite(ground_grid).any():
        ground_grid = _fill_grid_nan(ground_grid, max_passes=max(32, max_rad * 4))
    else:
        ground_grid = surf

    # 4. Classify each point against the interpolated ground surface using
    #    both vertical distance (max_distance_m) and slope/angle allowance
    gy, gx = np.gradient(ground_grid.astype(np.float64), step)
    local_slope = np.hypot(gx, gy)
    g_z = ground_grid[ri, ci]
    pt_slope = local_slope[ri, ci]
    dz = pts[:, 2] - g_z
    max_dz = c.max_distance_m + pt_slope * step * math.tan(math.radians(max(1.0, c.max_angle_deg)))

    is_ground = np.isfinite(g_z) & (dz <= max_dz) & (dz >= -max(1.5, c.max_distance_m * 2.0))
    classes = np.full(n, ASPRS_UNCLASSIFIED, dtype=np.uint8)
    classes[is_ground] = ASPRS_GROUND
    return classes


def classify_ground_points(
    ply_in: Path,
    ply_out: Path,
    cfg: GroundClassConfig | None = None,
    *,
    provider: str = "auto",
) -> dict:
    """Classify ground points in ``ply_in`` and write classified PLY to ``ply_out``.

    Uses PDAL ``filters.smrf`` when ``provider='pdal'`` (or ``'auto'`` with ``pdal`` on PATH),
    otherwise runs :func:`classify_ground_numpy`.
    """
    c = cfg or GroundClassConfig()
    ply_in, ply_out = Path(ply_in), Path(ply_out)
    ply_out.parent.mkdir(parents=True, exist_ok=True)

    pdal_exe = shutil.which("pdal")
    use_pdal = (provider == "pdal") or (provider == "auto" and pdal_exe is not None)
    if use_pdal:
        if pdal_exe is None:
            raise FileNotFoundError("PDAL requested for ground classification, but 'pdal' is not on PATH.")
        pipeline = [
            str(ply_in),
            {
                "type": "filters.smrf",
                "slope": round(math.tan(math.radians(max(0.5, c.max_terrain_slope_deg))), 4),
                "window": float(c.cell_size_m),
                "threshold": float(c.max_distance_m),
                "scalar": round(math.tan(math.radians(max(1.0, c.max_angle_deg))), 4),
            },
            {"type": "writers.ply", "filename": str(ply_out), "storage_mode": "little endian"},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(pipeline, tf)
            pipe_path = Path(tf.name)
        try:
            subprocess.run([pdal_exe, "pipeline", str(pipe_path)], check=True, capture_output=True, text=True)
        finally:
            pipe_path.unlink(missing_ok=True)
        cloud = geodata.read_ply(ply_out, max_points=10_000_000)
        cls_arr = cloud.props.get("Classification")
        if cls_arr is None:
            cls_arr = cloud.props.get("classification", np.ones(len(cloud.xyz), dtype=np.uint8))
        n_ground = int(np.sum(np.asarray(cls_arr) == ASPRS_GROUND))
        return {
            "provider": "pdal",
            "output": str(ply_out),
            "total_points": len(cloud.xyz),
            "ground_points": n_ground,
            "ground_pct": round(100.0 * n_ground / max(1, len(cloud.xyz)), 2),
        }

    # Native NumPy progressive morphological ground filter
    cloud = geodata.read_ply(ply_in, max_points=10_000_000)
    classes = classify_ground_numpy(cloud.xyz, c)
    rgb = cloud.rgb() if cloud.colour_props() else None
    conf = cloud.props.get("confidence")
    write_ply(ply_out, cloud.xyz, rgb=rgb, classification=classes, confidence=conf)
    n_ground = int(np.sum(classes == ASPRS_GROUND))
    return {
        "provider": "native_numpy",
        "output": str(ply_out),
        "total_points": len(cloud.xyz),
        "ground_points": n_ground,
        "ground_pct": round(100.0 * n_ground / max(1, len(cloud.xyz)), 2),
    }


# ---------------- DSM / DTM Gridding from Point Cloud ----------------

@dataclass(frozen=True)
class DemConfig:
    label: str = "DSM"
    resolution: float = 0.0  # 0 = auto from point spacing
    classes: tuple[int, ...] = ()  # empty = all points (DSM); (2,) = Ground only (DTM)
    aggregation: str = "max"  # "max" (DSM), "mean", or "min" (DTM)
    interpolate: bool = True
    max_fill_passes: int = 32
    region: RegionBox | None = None


def build_dem_from_cloud(
    cloud_or_path: geodata.PointCloud | Path,
    out_dir: Path,
    crs: CRS,
    cfg: DemConfig | None = None,
) -> ms.ProductsResult:
    """Grid a point cloud into a GeoTIFF DSM or DTM (+ preview + result.json for ProductsView)."""
    t0 = time.time()
    c = cfg or DemConfig()
    cloud = geodata.read_ply(Path(cloud_or_path), max_points=10_000_000) if isinstance(cloud_or_path, (str, Path)) else cloud_or_path
    if len(cloud.xyz) == 0:
        raise ValueError("Cannot build DEM from an empty point cloud")

    xyz = cloud.xyz
    if c.region is not None:
        keep = c.region.mask(xyz)
        xyz = xyz[keep]
        props = {k: v[keep] for k, v in cloud.props.items()}
    else:
        props = cloud.props

    if c.classes:
        cls_arr = props.get("classification")
        if cls_arr is None:
            cls_arr = props.get("Classification")
        if cls_arr is None:
            cls_arr = props.get("class")
        if cls_arr is None:
            raise ValueError("Point cloud has no classification property; run Classify Ground Points first.")
        keep_c = np.isin(np.asarray(cls_arr, dtype=np.int32), list(c.classes))
        xyz = xyz[keep_c]
        if len(xyz) == 0:
            raise ValueError(f"No points match ASPRS class filter {c.classes}")

    xmin, ymin = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    xmax, ymax = float(xyz[:, 0].max()), float(xyz[:, 1].max())
    area = max((xmax - xmin) * (ymax - ymin), 1e-6)
    res = c.resolution if c.resolution > 0 else float(f"{max(math.sqrt(area / len(xyz)) * 1.5, 0.01):.2g}")

    left = math.floor(xmin / res) * res
    top = math.ceil(ymax / res) * res
    cols = max(2, int(math.ceil((xmax - left) / res)))
    rows = max(2, int(math.ceil((top - ymin) / res)))

    ci = np.clip(np.floor((xyz[:, 0] - left) / res).astype(np.int32), 0, cols - 1)
    ri = np.clip(np.floor((top - xyz[:, 1]) / res).astype(np.int32), 0, rows - 1)
    flat = ri * cols + ci
    z = xyz[:, 2]

    if c.aggregation == "max":
        g_flat = np.full(rows * cols, -np.inf, dtype=np.float64)
        np.maximum.at(g_flat, flat, z)
        g_flat[~np.isfinite(g_flat)] = np.nan
    elif c.aggregation == "min":
        g_flat = np.full(rows * cols, np.inf, dtype=np.float64)
        np.minimum.at(g_flat, flat, z)
        g_flat[~np.isfinite(g_flat)] = np.nan
    else:
        sums = np.bincount(flat, weights=z, minlength=rows * cols)
        cnts = np.bincount(flat, minlength=rows * cols)
        g_flat = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)

    dem = g_flat.reshape(rows, cols).astype(np.float32)
    if c.interpolate and np.isnan(dem).any():
        dem = _fill_grid_nan(dem, max_passes=c.max_fill_passes)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in c.label.lower()).strip("_") or "dem"
    extent = (left, left + cols * res, top - rows * res, top)
    hcrs = horizontal(crs)
    epsg = hcrs.to_epsg()
    vert = next((sc.to_epsg() for sc in crs.sub_crs_list if sc.is_vertical), None) if crs.is_compound else None

    out_vals = np.where(np.isfinite(dem), dem, np.float32(geodata.DEM_NODATA)).astype(np.float32)
    tif_name = f"{slug}.tif"
    prev_name = f"{slug}_preview.tif"
    geodata.write_geotiff(out_dir / tif_name, out_vals, extent, epsg, vert, nodata=geodata.DEM_NODATA)
    step = max(1, int(math.ceil(max(rows, cols) / PREVIEW_SIZE)))
    pv = out_vals[::step, ::step]
    pv_ext = (left, left + pv.shape[1] * step * res, top - pv.shape[0] * step * res, top)
    geodata.write_geotiff(out_dir / prev_name, pv, pv_ext, epsg, vert, nodata=geodata.DEM_NODATA)

    valid = dem[np.isfinite(dem)]
    product = {
        "name": c.label,
        "kind": "dem",
        "files": {"tif": tif_name, "preview": prev_name},
        "info": {
            "width": cols,
            "height": rows,
            "resolution": res,
            "min": float(valid.min()) if valid.size else None,
            "max": float(valid.max()) if valid.size else None,
            "classes": list(c.classes),
            "aggregation": c.aggregation,
            "points_used": int(len(xyz)),
        },
    }
    result_path = out_dir / ms.RESULT
    try:
        old = json.loads(result_path.read_text(encoding="utf-8")).get("products", []) if result_path.is_file() else []
    except ValueError:
        old = []
    info = {
        "ok": True,
        "studio": True,
        "crs_name": crs.name,
        "total_s": round(time.time() - t0, 2),
        "warnings": [],
        "products": [p for p in old if p.get("name") != product["name"]] + [product],
    }
    result_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return ms.read_products(out_dir)


# ---------------- Elevation Contours (gdal_contour + Native Marching Squares) ----------------

@dataclass(frozen=True)
class ContourConfig:
    interval: float = 1.0
    min_value: float | None = None
    max_value: float | None = None
    attribute: str = "elevation"


def _write_contours_geojson(features: list[tuple[float, list[tuple[float, float]]]], out_path: Path,
                            epsg: int | None = None, attr: str = "elevation") -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gj_feats = [
        {
            "type": "Feature",
            "properties": {attr: float(elev)},
            "geometry": {
                "type": "LineString",
                "coordinates": [[round(x, 4), round(y, 4)] for x, y in coords],
            },
        }
        for elev, coords in features
        if len(coords) >= 2
    ]
    doc: dict = {"type": "FeatureCollection", "features": gj_feats}
    if epsg:
        doc["crs"] = {"type": "name", "properties": {"name": f"EPSG:{epsg}"}}
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return out_path


def _write_contours_dxf(features: list[tuple[float, list[tuple[float, float]]]], out_path: Path) -> Path:
    """Write minimal standard ASCII DXF R12 POLYLINE contour entities (3D elevation Z)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["0", "SECTION", "2", "ENTITIES"]
    for elev, coords in features:
        if len(coords) < 2:
            continue
        lines += ["0", "POLYLINE", "8", "CONTOURS", "66", "1", "10", "0.0", "20", "0.0", "30", f"{elev:.4f}"]
        for x, y in coords:
            lines += ["0", "VERTEX", "8", "CONTOURS", "10", f"{x:.4f}", "20", f"{y:.4f}", "30", f"{elev:.4f}"]
        lines += ["0", "SEQEND"]
    lines += ["0", "ENDSEC", "0", "EOF", ""]
    out_path.write_text("\n".join(lines), encoding="ascii")
    return out_path


def generate_contours(
    dem_path: Path,
    out_path: Path,
    cfg: ContourConfig | None = None,
    *,
    provider: str = "auto",
) -> dict:
    """Generate elevation contour polylines (GeoJSON or DXF) from a DEM GeoTIFF.

    Uses ``gdal_contour`` when explicitly requested (or when writing non-GeoJSON/DXF formats
    like ``.gpkg`` / ``.shp``), and native ``contourpy`` marching squares for GeoJSON / DXF.
    """
    c = cfg or ContourConfig()
    if c.interval <= 0:
        raise ValueError(f"Contour interval must be positive, got {c.interval}")
    dem_path, out_path = Path(dem_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    gdal_exe = shutil.which("gdal_contour")
    use_gdal = (provider == "gdal_contour") or (suffix not in (".geojson", ".json", ".dxf") and gdal_exe is not None)
    if use_gdal:
        if gdal_exe is None:
            raise FileNotFoundError("gdal_contour is required for this format/provider, but was not found on PATH.")
        cmd = [gdal_exe, "-a", c.attribute, "-i", str(c.interval), str(dem_path), str(out_path)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return {"provider": "gdal_contour", "output": str(out_path), "interval": c.interval}

    # Native marching squares via contourpy (bundled with matplotlib)
    import contourpy

    r = geodata.read_geotiff(dem_path, geodata.DEM_NODATA)
    z = r.data[:, :, 0]
    finite = z[np.isfinite(z)]
    if finite.size == 0:
        raise ValueError(f"DEM {dem_path.name} contains no valid elevation values")

    zmin = float(finite.min()) if c.min_value is None else float(c.min_value)
    zmax = float(finite.max()) if c.max_value is None else float(c.max_value)
    first_lvl = math.ceil(zmin / c.interval) * c.interval
    levels: list[float] = []
    v = first_lvl
    while v <= zmax + 1e-9 and len(levels) < 10_000:
        levels.append(round(v, 6))
        v += c.interval

    rows, cols = z.shape
    xs = r.extent[0] + (np.arange(cols, dtype=np.float64) + 0.5) * r.resolution
    ys = r.extent[3] - (np.arange(rows, dtype=np.float64) + 0.5) * r.resolution_y
    cg = contourpy.contour_generator(x=xs, y=ys, z=z)

    features: list[tuple[float, list[tuple[float, float]]]] = []
    for lvl in levels:
        for seg in cg.lines(lvl):
            if len(seg) >= 2:
                features.append((lvl, [(float(p[0]), float(p[1])) for p in seg]))

    if suffix == ".dxf":
        _write_contours_dxf(features, out_path)
    else:
        _write_contours_geojson(features, out_path, epsg=r.epsg, attr=c.attribute)

    return {
        "provider": "native_contourpy",
        "output": str(out_path),
        "interval": c.interval,
        "level_count": len(levels),
        "feature_count": len(features),
        "min_z": zmin,
        "max_z": zmax,
    }
