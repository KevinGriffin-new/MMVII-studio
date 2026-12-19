"""Multispectral & multi-camera rigid rig support (MMVII BlockInstrEdit / BlockInstrInitCam / BOI).

Command schemas verified directly against `KevinGriffin-new/MMVII` C++:
  - ``BlockInstrEdit``     (`src/Instrumental/cAppli_EditBlockInstr.cpp`)
  - ``BlockInstrInitCam``  (`src/Instrumental/cAppli_BlockInstrInitCam.cpp`)
  - ``OriBundleAdj`` ``BOI`` / ``InInstrBlock`` / ``OutInstrBlock`` (`src/BundleAdjustment/BundleAdjustment.h`)

Also provides pure-NumPy rigid lever-arm & boresight estimation from any loaded
:class:`~mmvii_studio.mmvii_ori.MMVIIOrientation` so Studio can inspect master-to-slave
millimetre offsets and millidegree boresights immediately without external tools.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from . import mmvii
from . import mmvii_ori
from .exif import ImageInfo


@dataclass(frozen=True)
class RigPatternPreset:
    id: str
    label: str
    pat_disk: str
    pat_timestamp: str
    pat_sel: str


RIG_PRESETS: tuple[RigPatternPreset, ...] = (
    RigPatternPreset(
        id="micasense",
        label="MicaSense RedEdge / Altum (IMG_xxxx_N.tif)",
        pat_disk=r"IMG_.*_\d+\.tif",
        pat_timestamp=r"(IMG_\d+)_\d+\.tif",
        pat_sel=r"IMG_.*_\d+\.tif",
    ),
    RigPatternPreset(
        id="dji_m3m",
        label="DJI Mavic 3M (DJI_..._xxxx_MS_*.TIF / _D.JPG)",
        pat_disk=r"DJI_.*\.(JPG|TIF|jpg|tif)",
        pat_timestamp=r"DJI_\d+_(\d+)_.*",
        pat_sel=r"DJI_.*\.(JPG|TIF|jpg|tif)",
    ),
    RigPatternPreset(
        id="bayer_planes",
        label="Split Bayer CFA Planes (*_R/_G1/_G2/_B.tif)",
        pat_disk=r".*_(R|G1|G2|B)\.tif",
        pat_timestamp=r"(.*)_(R|G1|G2|B)\.tif",
        pat_sel=r".*_(R|G1|G2|B)\.tif",
    ),
)


@dataclass(frozen=True)
class RigBlockConfig:
    block_dir: str = "RigInit"
    block_out_dir: str = "RigCalib"
    name_bloc: str = "MultispectralRig"
    pat_disk: str = r"IMG_.*_\d+\.tif"
    pat_timestamp: str = r"(IMG_\d+)_\d+\.tif"
    pat_sel: str = r"IMG_.*_\d+\.tif"
    ori_in: str = "InitGlob"
    master_index: int = 0
    from_scratch: bool = True


@dataclass(frozen=True)
class SlaveExtrinsics:
    master_band: str
    slave_band: str
    n_captures: int
    lever_arm_m: tuple[float, float, float]  # slave center expressed in master camera frame (m)
    lever_arm_std_mm: tuple[float, float, float]
    boresight_deg: tuple[float, float, float]  # XYZ Euler rotation from master to slave (deg)
    boresight_std_deg: float


def list_mmvii_blocks(root: Path) -> list[str]:
    """List MMVII instrumental block folders under MMVII-PhgrProj/BlockInstr/."""
    base = Path(root) / "MMVII-PhgrProj" / "BlockInstr"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir())


def build_block_edit_cmd(cfg: RigBlockConfig) -> list[str]:
    """Exact CLI arguments for ``MMVII BlockInstrEdit`` (`cAppli_EditBlockInstr.cpp`)."""
    pats = f"[{cfg.pat_disk},{cfg.pat_timestamp},{cfg.pat_sel or cfg.pat_timestamp}]"
    cmd = [
        "BlockInstrEdit",
        cfg.block_dir,
        f"PatsIm4Cam={pats}",
        f"Master={int(cfg.master_index)}",
    ]
    if cfg.name_bloc:
        cmd.append(f"NameBloc={cfg.name_bloc}")
    if cfg.from_scratch:
        cmd.append("FromScratch=true")
    return cmd


def build_block_init_cmd(cfg: RigBlockConfig) -> list[str]:
    """Exact CLI arguments for ``MMVII BlockInstrInitCam`` (`cAppli_BlockInstrInitCam.cpp`)."""
    cmd = [
        "BlockInstrInitCam",
        cfg.pat_disk,
        cfg.block_dir,
        cfg.ori_in,
        cfg.block_out_dir or f"{cfg.block_dir}_Calib",
    ]
    if cfg.name_bloc:
        cmd.append(f"NameBloc={cfg.name_bloc}")
    return cmd


def build_boi_arg(
    name_bloc: str = "",
    *,
    rel_sig_tr: float = 1.0,
    rel_sig_rot: float = 1.0,
    save_sig: int = 1,
    rel_sig: bool = True,
    gauge_tr: float = 0.0,
    gauge_rot: float = 0.0,
) -> str:
    """Build exact ``BOI=[[<pair>],[<gauge>]]`` parameter string for ``MMVII OriBundleAdj``."""
    pair = [
        name_bloc,
        mmvii._fmt(rel_sig_tr),
        mmvii._fmt(rel_sig_rot),
        str(int(save_sig)),
        "true" if rel_sig else "false",
    ]
    gauge = [mmvii._fmt(gauge_tr), mmvii._fmt(gauge_rot)]
    return f"BOI=[[{','.join(pair)}],[{','.join(gauge)}]]"


def run_rig_calibration(
    project_dir: Path,
    cfg: RigBlockConfig,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[mmvii.JobResult, mmvii.JobResult]:
    """Run ``BlockInstrEdit`` followed by ``BlockInstrInitCam`` via ``mmvii.run_job``."""
    project_dir = Path(project_dir).resolve()
    c1 = build_block_edit_cmd(cfg)
    if on_log:
        on_log(f"=== [1/2] MMVII {' '.join(c1)} ===\n")
    r1 = mmvii.run_job(c1, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log,
                       job_dir=mmvii.new_job_dir(project_dir, "block-edit"))
    c2 = build_block_init_cmd(cfg)
    if on_log:
        on_log(f"=== [2/2] MMVII {' '.join(c2)} ===\n")
    r2 = mmvii.run_job(c2, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log,
                       job_dir=mmvii.new_job_dir(project_dir, "block-init-cam"))
    return r1, r2


def _rot_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-7:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def euler_xyz_deg_to_rot(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Inverse of :func:`_rot_to_euler_xyz_deg`: ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    rx, ry, rz = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def slave_pose_from_master(
    master_center: tuple[float, float, float] | np.ndarray,
    master_rot: np.ndarray,
    extrinsics: SlaveExtrinsics,
) -> tuple[tuple[float, float, float], np.ndarray]:
    """Compute slave camera world pose ``(C_s, R_s)`` from master pose and rigid ``extrinsics``.

    Exact inverse of :func:`estimate_rig_extrinsics`:
      ``C_s = C_m + R_m @ lever_arm_m`` and ``R_s = R_m @ R_ms``.
    """
    Cm = np.asarray(master_center, dtype=np.float64)
    Rm = np.asarray(master_rot, dtype=np.float64)
    t_ms = np.asarray(extrinsics.lever_arm_m, dtype=np.float64)
    R_ms = euler_xyz_deg_to_rot(*extrinsics.boresight_deg)
    Cs = Cm + Rm @ t_ms
    Rs = Rm @ R_ms
    return ((float(Cs[0]), float(Cs[1]), float(Cs[2])), Rs)


def _mean_rotation(rotations: list[np.ndarray]) -> np.ndarray:
    """Chordal L2 mean rotation via SVD projection onto SO(3)."""
    M = np.sum(rotations, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def estimate_rig_extrinsics(
    captures: Mapping[str, Mapping[str, ImageInfo]],
    ori: mmvii_ori.MMVIIOrientation,
    master_band: str,
) -> list[SlaveExtrinsics]:
    """Estimate master-to-slave rigid lever arms & boresights across multi-band captures.

    For each capture containing both ``master_band`` (pose C_m, R_m) and a slave band
    (pose C_s, R_s) present in ``ori``:
      - Lever arm in master camera frame:  ``t_ms = R_m^T @ (C_s - C_m)``
      - Relative boresight rotation:       ``R_ms = R_m^T @ R_s``
    """
    poses = ori.pose_by_image()
    by_slave: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    for band_map in captures.values():
        m_im = band_map.get(master_band)
        if m_im is None:
            continue
        pm = poses.get(Path(m_im.path).name)
        if pm is None:
            continue
        Cm = np.asarray(pm.center, dtype=np.float64)
        RmT = np.asarray(pm.rot, dtype=np.float64).T
        for band, s_im in band_map.items():
            if band == master_band:
                continue
            ps = poses.get(Path(s_im.path).name)
            if ps is None:
                continue
            Cs = np.asarray(ps.center, dtype=np.float64)
            Rs = np.asarray(ps.rot, dtype=np.float64)
            t_ms = RmT @ (Cs - Cm)
            R_ms = RmT @ Rs
            ts, rots = by_slave.setdefault(band, ([], []))
            ts.append(t_ms)
            rots.append(R_ms)

    out: list[SlaveExtrinsics] = []
    for slave_band, (ts, rots) in sorted(by_slave.items()):
        T_arr = np.vstack(ts)
        t_mean = T_arr.mean(axis=0)
        t_std_mm = (T_arr.std(axis=0, ddof=1) * 1000.0) if len(ts) > 1 else np.zeros(3)
        R_mean = _mean_rotation(rots)
        ang_errs = [mmvii_ori.rotation_angle_deg(R_mean, R) for R in rots]
        ang_std = float(np.std(ang_errs, ddof=1)) if len(ang_errs) > 1 else 0.0
        out.append(SlaveExtrinsics(
            master_band=master_band,
            slave_band=slave_band,
            n_captures=len(ts),
            lever_arm_m=(float(t_mean[0]), float(t_mean[1]), float(t_mean[2])),
            lever_arm_std_mm=(float(t_std_mm[0]), float(t_std_mm[1]), float(t_std_mm[2])),
            boresight_deg=_rot_to_euler_xyz_deg(R_mean),
            boresight_std_deg=ang_std,
        ))
    return out
