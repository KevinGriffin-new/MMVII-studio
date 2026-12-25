"""Native MMVII Structure-from-Motion alignment and bundle adjustment (Optimize Cameras).

Every command name, mandatory positional argument, and optional flag below is verified
directly against the MMVII C++ source (`KevinGriffin-new/MMVII`):
  - ``OriCreateCalib``                (`src/Sensors/CamDataBase.cpp`)
  - ``OriPoseSelecAllPAir``           (`src/PoseEstim/cAppliSelectPairsOriRel.cpp`)
  - ``OriPoseEstimRelAllPairs``       (`src/PoseEstim/cAppli_OriRel2Im.cpp`)
  - ``OriPoseEstimRelAllTriplets``    (`src/PoseEstim/cAppli_OriRel3Im.cpp`)
  - ``OriPoseEstimGlobHierarchical``  (`src/PoseEstim/HierarchSfm.cpp`)
  - ``GCPAbsOri``                     (`src/PoseEstim/GCPAbsOri.cpp`)
  - ``SysCoCreateRTL``                (`src/SysCo/CreateRTL.cpp`)
  - ``OriBundleAdj``                  (`src/BundleAdjustment/cAppliBundAdj.cpp`)

All executions run through :func:`mmvii_studio.mmvii.run_job` so they stream logs,
record persistent ``Studio-MMVII/jobs/`` manifests, respect ``PROJ_NETWORK=OFF``,
and cancel cleanly via process-group cleanup.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from . import mmvii
from . import mmvii_ori

# Exact MMVII internal calibration unknown names verified in:
#   src/Sensors/cCentralPerspCam.cpp (F, PPx, PPy)
#   src/SymbDerGen/Formulas_CamStenope.cpp (K1..K4, p1, p2, b1, b2)
CALIB_PARAMS: tuple[tuple[str, str, str], ...] = (
    ("fit_f",  "F",   "Fit f"),
    ("fit_cx", "PPx", "Fit cx"),
    ("fit_cy", "PPy", "Fit cy"),
    ("fit_k1", "K1",  "Fit k1"),
    ("fit_k2", "K2",  "Fit k2"),
    ("fit_k3", "K3",  "Fit k3"),
    ("fit_k4", "K4",  "Fit k4"),
    ("fit_p1", "p1",  "Fit p1"),
    ("fit_p2", "p2",  "Fit p2"),
    ("fit_b1", "b1",  "Fit b1"),
    ("fit_b2", "b2",  "Fit b2"),
)


@dataclass
class AlignConfig:
    """Parameters for native MMVII incremental/hierarchical photo alignment."""
    image_pattern: str = r".*\.(jpg|jpeg|tif|tiff|png)$"
    tiep_dir: str = "Studio"
    calib_out: str = "CalibInit"
    rel_out: str = "RelInit"
    ori_out: str = "InitGlob"
    proj_mode: str = "Stenope"  # MMVII eProjPC: Stenope, FE_EquiDist, etc.
    degree: tuple[int, int, int] = (3, 1, 1)  # Fraser [radial, decentering, affine]
    create_calib: bool = True
    # Optional GCP absolute orientation step after hierarchical SfM
    run_gcp_abs_ori: bool = False
    gcp2d_dir: str = ""
    gcp3d_dir: str = ""
    abs_ori_out: str = ""
    min_pair_points: int | None = None  # omit NbMinHom to preserve the installed default


@dataclass
class OptimizeConfig:
    """Metashape 2.3.2 OptimizeCameras defaults mapped to MMVII OriBundleAdj."""
    image_pattern: str = r".*\.(jpg|jpeg|tif|tiff|png)$"
    in_ori: str = "InitGlob"
    out_ori: str = "BA_Opt"
    tiep_dir: str = ""
    tiep_sigma: float = 1.0
    tiep_attenuation: float = -1.0
    tiep_threshold: float = -1.0
    tiep_exponent: float = 1.0

    # Metashape 2.3.2 OptimizeCameras defaults: f, cx, cy, k1, k2, k3, p1, p2 = True; k4, b1, b2 = False
    fit_f: bool = True
    fit_cx: bool = True
    fit_cy: bool = True
    fit_k1: bool = True
    fit_k2: bool = True
    fit_k3: bool = True
    fit_k4: bool = False
    fit_p1: bool = True
    fit_p2: bool = True
    fit_b1: bool = False
    fit_b2: bool = False

    # Optional GCP constraints
    gcp3d_dir: str = ""
    gcp3d_sigma: float = 0.02
    gcp2d_dir: str = ""
    gcp2d_sigma: float = 0.5
    gcp_filter: str = ""  # regex restricting BA to Control points (excluding Check points)

    # Optional reference camera-pose constraint (e.g. GNSS / PPK positions)
    ref_ori: str = ""
    ref_sigma_tr: float = -1.0
    ref_sigma_rot: float = -1.0

    # Optional topometry / scale bars (MMVII ImportOBS -> TopoDirIn)
    topo_dir: str = ""

    # Optional rigid multi-camera block (MMVII BlockInstrInitCam -> InInstrBlock / BOI)
    block_in_dir: str = ""
    block_out_dir: str = ""
    block_name: str = ""
    boi_rel_sig_tr: float = 1.0
    boi_rel_sig_rot: float = 1.0

    # Optional local tangent frame (RTL) setup
    create_rtl: bool = False
    rtl_name: str = "RTL"

    # Solver parameters
    nb_iter: int = 10
    lvm: float = 1e-4
    freeze_centers: str = ""
    freeze_orient: str = ""


@dataclass(frozen=True)
class PipelineStep:
    stage: str  # slug for Studio-MMVII/jobs/
    label: str  # human-readable step title
    args: tuple[str, ...]


@dataclass
class PipelineResult:
    steps: list[tuple[PipelineStep, mmvii.JobResult]] = field(default_factory=list)
    final_ori_name: str = ""
    orientation: mmvii_ori.MMVIIOrientation | None = None


def _fmt_num(v: float | int) -> str:
    return mmvii._fmt(v)


def freeze_pattern(cfg: OptimizeConfig) -> str:
    """Build the exact MMVII ``PPFzCal`` regex freezing unchecked calibration parameters.

    Returns:
      - ``""``   when every parameter is free (do not pass ``PPFzCal``)
      - ``".*"`` when every parameter is frozen
      - ``"(K4|b1|b2)"`` for a subset of frozen parameters
    """
    frozen = [mmvii_name for attr, mmvii_name, _ in CALIB_PARAMS if not getattr(cfg, attr)]
    if not frozen:
        return ""
    if len(frozen) == len(CALIB_PARAMS):
        return ".*"
    if len(frozen) == 1:
        return frozen[0]
    return "(" + "|".join(frozen) + ")"


def control_gcp_filter(control_names: Sequence[str]) -> str:
    """Build an exact MMVII ``GCPFilter`` regex matching only the given Control point names."""
    clean = [re.escape(n.strip()) for n in control_names if n and n.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return f"^{clean[0]}$"
    return "^(" + "|".join(clean) + ")$"


def image_list_pattern(image_paths: Sequence[str]) -> str:
    """Build a safe regex matching a specific list of image basenames/paths (for enabled photos)."""
    names = sorted({p.strip() for p in image_paths if p and p.strip()})
    if not names:
        return r".*"
    if len(names) == 1:
        return re.escape(names[0])
    return "(" + "|".join(re.escape(n) for n in names) + ")"


# ---------------- Command builders ----------------

def build_calib_cmd(cfg: AlignConfig) -> list[str]:
    cmd = ["OriCreateCalib", cfg.image_pattern, cfg.calib_out]
    if cfg.proj_mode and cfg.proj_mode != "Stenope":
        cmd.append(f"Proj={cfg.proj_mode}")
    if tuple(cfg.degree) != (3, 1, 1):
        d = ",".join(str(int(x)) for x in cfg.degree)
        cmd.append(f"Degree=[{d}]")
    return cmd


def build_align_steps(cfg: AlignConfig) -> list[PipelineStep]:
    """Build the ordered MMVII SfM command list verified from cAppli_OriRelPipeline.cpp."""
    if not cfg.tiep_dir.strip():
        raise ValueError("tiep_dir is required for native MMVII alignment")
    if not cfg.ori_out.strip():
        raise ValueError("ori_out is required for native MMVII alignment")

    minimum = cfg.min_pair_points
    if minimum is not None and (type(minimum) is not int or not 1 <= minimum <= 2147483647):
        raise ValueError("min_pair_points must be a positive 32-bit integer")
    # Selection also constructs the triplet graph. Excluding a pair only at
    # estimation would leave triplets referencing a missing orientation file.
    select_options = () if minimum is None else (f"NbMinTieP={minimum}",)
    pair_options = () if minimum is None else (f"NbMinHom={minimum}",)
    tiep_arg = f"InMulTieP={cfg.tiep_dir}"
    steps: list[PipelineStep] = []
    if cfg.create_calib:
        steps.append(PipelineStep(
            stage="ori-create-calib",
            label="Create initial camera calibration",
            args=tuple(build_calib_cmd(cfg)),
        ))
    steps.append(PipelineStep(
        stage="ori-select-pairs",
        label="Select overlapping image pairs",
        args=("OriPoseSelecAllPAir", cfg.image_pattern, cfg.rel_out, tiep_arg, *select_options),
    ))
    steps.append(PipelineStep(
        stage="ori-rel-pairs",
        label="Estimate pairwise relative orientations",
        args=("OriPoseEstimRelAllPairs", cfg.rel_out, cfg.calib_out, tiep_arg, *pair_options),
    ))
    steps.append(PipelineStep(
        stage="ori-rel-triplets",
        label="Estimate triplet relative orientations",
        args=("OriPoseEstimRelAllTriplets", cfg.rel_out, cfg.calib_out, tiep_arg),
    ))
    steps.append(PipelineStep(
        stage="ori-hierarch-sfm",
        label="Compute global hierarchical SfM",
        args=("OriPoseEstimGlobHierarchical", cfg.image_pattern, cfg.rel_out,
              cfg.calib_out, cfg.ori_out, tiep_arg),
    ))
    if cfg.run_gcp_abs_ori and cfg.gcp2d_dir and cfg.gcp3d_dir:
        out_abs = cfg.abs_ori_out or f"{cfg.ori_out}_GCP"
        steps.append(PipelineStep(
            stage="gcp-abs-ori",
            label="Transform to GCP absolute orientation",
            args=("GCPAbsOri", cfg.image_pattern, cfg.ori_out,
                  cfg.gcp2d_dir, cfg.gcp3d_dir, out_abs),
        ))
    return steps


def build_rtl_cmd(
    image_pattern: str,
    rtl_name: str,
    *,
    in_ori: str = "",
    gcp3d_dir: str = "",
    sys_in: str = "",
) -> list[str]:
    """Exact CLI arguments for ``MMVII SysCoCreateRTL`` (verified in src/SysCo/CreateRTL.cpp)."""
    cmd = ["SysCoCreateRTL", image_pattern, rtl_name]
    if in_ori:
        cmd.append(f"InOri={in_ori}")
    if gcp3d_dir:
        cmd.append(f"InObjCoordWorld={gcp3d_dir}")
    if sys_in:
        cmd.append(f"SysIn={sys_in}")
    return cmd


def build_bundle_adj_cmd(cfg: OptimizeConfig) -> list[str]:
    """Exact CLI arguments for ``MMVII OriBundleAdj`` (verified in src/BundleAdjustment/cAppliBundAdj.cpp)."""
    if not cfg.in_ori.strip() or not cfg.out_ori.strip():
        raise ValueError("Both input and output orientation names are required for OriBundleAdj")
    cmd = ["OriBundleAdj", cfg.image_pattern, cfg.in_ori, cfg.out_ori]

    if cfg.tiep_dir:
        cmd.append(f"TPDir={cfg.tiep_dir}")
        w_vals = [_fmt_num(cfg.tiep_sigma)]
        if cfg.tiep_attenuation > 0 or cfg.tiep_threshold > 0 or cfg.tiep_exponent != 1.0:
            w_vals.extend([
                _fmt_num(cfg.tiep_attenuation),
                _fmt_num(cfg.tiep_threshold),
                _fmt_num(cfg.tiep_exponent),
            ])
        cmd.append("TiePWeight=[" + ",".join(w_vals) + "]")

    if cfg.gcp3d_dir:
        cmd.append(f"GCP3D=[{cfg.gcp3d_dir},{_fmt_num(cfg.gcp3d_sigma)}]")
    if cfg.gcp2d_dir:
        cmd.append(f"GCP2D=[{cfg.gcp2d_dir},{_fmt_num(cfg.gcp2d_sigma)}]")
    if cfg.gcp_filter and (cfg.gcp3d_dir or cfg.gcp2d_dir):
        cmd.append(f"GCPFilter={cfg.gcp_filter}")

    if cfg.topo_dir:
        cmd.append(f"TopoDirIn={cfg.topo_dir}")

    if cfg.block_in_dir:
        from . import rig as rigmod
        cmd.append(f"InInstrBlock={cfg.block_in_dir}")
        if cfg.block_out_dir:
            cmd.append(f"OutInstrBlock={cfg.block_out_dir}")
        cmd.append(rigmod.build_boi_arg(
            cfg.block_name,
            rel_sig_tr=cfg.boi_rel_sig_tr,
            rel_sig_rot=cfg.boi_rel_sig_rot,
        ))

    if cfg.ref_ori and cfg.ref_sigma_tr > 0:
        if cfg.ref_sigma_rot > 0:
            cmd.append(f"RefOri=[{cfg.ref_ori},{_fmt_num(cfg.ref_sigma_tr)},{_fmt_num(cfg.ref_sigma_rot)}]")
        else:
            cmd.append(f"RefOri=[{cfg.ref_ori},{_fmt_num(cfg.ref_sigma_tr)}]")

    froz = freeze_pattern(cfg)
    if froz:
        cmd.append(f"PPFzCal={froz}")
    if cfg.freeze_centers:
        cmd.append(f"PatFzCenters={cfg.freeze_centers}")
    if cfg.freeze_orient:
        cmd.append(f"PatFzOrient={cfg.freeze_orient}")

    cmd.append(f"NbIter={int(cfg.nb_iter)}")
    if cfg.lvm > 0:
        cmd.append(f"LVM={_fmt_num(cfg.lvm)}")
    return cmd


def build_optimize_steps(cfg: OptimizeConfig) -> list[PipelineStep]:
    steps: list[PipelineStep] = []
    if cfg.create_rtl and cfg.rtl_name:
        steps.append(PipelineStep(
            stage="sysco-create-rtl",
            label=f"Create local tangent frame ({cfg.rtl_name})",
            args=tuple(build_rtl_cmd(cfg.image_pattern, cfg.rtl_name,
                                     in_ori=cfg.in_ori, gcp3d_dir=cfg.gcp3d_dir)),
        ))
    steps.append(PipelineStep(
        stage="ori-bundle-adj",
        label=f"Optimize cameras ({cfg.in_ori} → {cfg.out_ori})",
        args=tuple(build_bundle_adj_cmd(cfg)),
    ))
    return steps


# ---------------- Multi-step cancellable runners ----------------

def _run_steps(
    project_dir: Path,
    steps: Sequence[PipelineStep],
    final_ori_name: str,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    step_timeout: float = 600,
) -> PipelineResult:
    project_dir = Path(project_dir).resolve()
    result = PipelineResult(final_ori_name=final_ori_name)
    total = len(steps)
    for i, step in enumerate(steps, 1):
        if cancel and cancel.is_set():
            raise mmvii.MMVIICancelled(list(step.args), "", reason="cancelled before step")
        if on_log:
            on_log(f"\n=== [{i}/{total}] {step.label}: MMVII {' '.join(step.args)} ===\n")
        job_dir = mmvii.new_job_dir(project_dir, step.stage)
        jr = mmvii.run_job(step.args, cwd=project_dir, exe=exe, cancel=cancel,
                           on_log=on_log, job_dir=job_dir, timeout=step_timeout)
        result.steps.append((step, jr))

    ori_dir = project_dir / "MMVII-PhgrProj" / "Ori" / final_ori_name
    if ori_dir.is_dir():
        try:
            result.orientation = mmvii_ori.read_orientation(ori_dir)
        except Exception:
            result.orientation = None
    return result


def run_align_pipeline(
    project_dir: Path,
    cfg: AlignConfig,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    step_timeout: float = 600,
) -> PipelineResult:
    """Execute the full native MMVII alignment sequence step-by-step via ``mmvii.run_job``."""
    steps = build_align_steps(cfg)
    final_ori = (cfg.abs_ori_out or f"{cfg.ori_out}_GCP") if (
        cfg.run_gcp_abs_ori and cfg.gcp2d_dir and cfg.gcp3d_dir
    ) else cfg.ori_out
    return _run_steps(project_dir, steps, final_ori, exe=exe, cancel=cancel, on_log=on_log,
                      step_timeout=step_timeout)


def run_optimize_cameras(
    project_dir: Path,
    cfg: OptimizeConfig,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    step_timeout: float = 600,
) -> PipelineResult:
    """Execute ``MMVII OriBundleAdj`` (and optional RTL setup) via ``mmvii.run_job``."""
    steps = build_optimize_steps(cfg)
    return _run_steps(project_dir, steps, cfg.out_ori, exe=exe, cancel=cancel, on_log=on_log,
                      step_timeout=step_timeout)
