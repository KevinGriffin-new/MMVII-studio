"""Coded targets (MMVII circular targets + optional AprilTag/ArUco) and Scale Bars (MMVII ImportOBS).

All MMVII commands and formats are verified directly against `KevinGriffin-new/MMVII` C++:
  - ``CodedTargetGenerateEncoding`` (`src/CodedTarget/cGenerateEncoding.cpp`)
  - ``CodedTargetGenerate``         (`src/CodedTarget/cGenerateTarget.cpp`)
  - ``CodedTargetCircExtract``      (`src/CodedTarget/cCircTargetExtract.cpp`)
  - ``ImportOBS``                   (`src/ImportFormat/ImportOBS.cpp` & `src/Topo/ctopodata.cpp`)
    where 3D distance observations use COMP3D code ``3`` (`eCompObsType::eCompDist = 3`)
    in a ``.obs`` file: ``3 <PointA> <PointB> <distance_m> <sigma_m>``.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import markers as markmod
from . import mmvii
from . import mmvii_ori
from . import tiepoints as tpmod

# Exact MMVII eTyCodeTarget enum names (src/Serial/ElemStrToVal.cpp)
MMVII_TARGET_TYPES: tuple[str, ...] = (
    "IGNIndoor",
    "IGNDroneSym",
    "IGNDroneTop",
    "CERN",
)


# ---------------- Coded Targets ----------------

@dataclass(frozen=True)
class TargetEncodingConfig:
    target_type: str = "IGNIndoor"
    nb_bits: int = 12
    max_nb: int = 50
    prefix: str = "T_"
    out_encoding: str = "TargetEncoding.xml"
    out_full_spec: str = "TargetEncoding_FullSpecif.xml"
    generate_images: bool = True
    image_pattern: str = ".*"
    white_bg: bool = True


@dataclass(frozen=True)
class TargetExtractConfig:
    image_pattern: str = r".*\.(jpg|jpeg|tif|tiff|png)$"
    spec_file: str = "TargetEncoding_FullSpecif.xml"
    out_mesim_set: str = "Targets"
    diam_min: float = 15.0
    diam_max: float = 200.0
    out_multiep_set: str = ""


@dataclass(frozen=True)
class TargetProviderInfo:
    id: str
    label: str
    available: bool
    detail: str


def available_target_detectors() -> list[TargetProviderInfo]:
    mmvii_exe = mmvii.find_mmvii()
    cv2_aruco = False
    if importlib.util.find_spec("cv2") is not None:
        try:
            import cv2  # type: ignore
            cv2_aruco = hasattr(cv2, "aruco")
        except Exception:
            cv2_aruco = False
    return [
        TargetProviderInfo(
            id="mmvii_circ",
            label="MMVII Circular Coded Targets (CodedTargetCircExtract)",
            available=mmvii_exe is not None,
            detail=f"Uses {mmvii_exe}." if mmvii_exe else "MMVII binary not configured.",
        ),
        TargetProviderInfo(
            id="opencv_apriltag",
            label="OpenCV AprilTag / ArUco (Python)",
            available=cv2_aruco,
            detail="cv2.aruco available."
            if cv2_aruco else "Requires opencv-contrib-python (cv2.aruco).",
        ),
    ]


def build_generate_encoding_cmd(cfg: TargetEncodingConfig) -> list[str]:
    if cfg.target_type not in MMVII_TARGET_TYPES:
        raise ValueError(f"Unknown target_type {cfg.target_type!r}; expected one of {MMVII_TARGET_TYPES}")
    cmd = [
        "CodedTargetGenerateEncoding",
        cfg.target_type,
        str(int(cfg.nb_bits)),
        f"MaxNb={int(cfg.max_nb)}",
        f"Out={cfg.out_encoding}",
    ]
    if cfg.prefix:
        cmd.append(f"TargetNamePrefix={cfg.prefix}")
    return cmd


def build_generate_targets_cmd(cfg: TargetEncodingConfig) -> list[str]:
    cmd = [
        "CodedTargetGenerate",
        cfg.out_encoding,
        f"Out={cfg.out_full_spec}",
    ]
    if cfg.generate_images:
        cmd.append(f"PatIm={cfg.image_pattern or '.*'}")
    if cfg.white_bg:
        cmd.append("WhiteBG=true")
    return cmd


def build_extract_circ_targets_cmd(cfg: TargetExtractConfig) -> list[str]:
    if not cfg.spec_file.strip():
        raise ValueError("spec_file (FullSpecif XML) is required for CodedTargetCircExtract")
    if cfg.diam_min <= 0 or cfg.diam_max <= cfg.diam_min:
        raise ValueError(f"Expected 0 < diam_min < diam_max, got ({cfg.diam_min}, {cfg.diam_max})")
    cmd = [
        "CodedTargetCircExtract",
        cfg.image_pattern,
        cfg.spec_file,
        f"DiamMin={mmvii._fmt(cfg.diam_min)}",
        f"DiamMax={mmvii._fmt(cfg.diam_max)}",
        f"OutObjMesInstr={cfg.out_mesim_set or 'Targets'}",
    ]
    if cfg.out_multiep_set:
        cmd.append(f"OutMulTieP={cfg.out_multiep_set}")
    return cmd


def generate_mmvii_targets(
    project_dir: Path,
    cfg: TargetEncodingConfig,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[mmvii.JobResult, mmvii.JobResult]:
    """Run CodedTargetGenerateEncoding followed by CodedTargetGenerate via mmvii.run_job."""
    project_dir = Path(project_dir).resolve()
    c1 = build_generate_encoding_cmd(cfg)
    if on_log:
        on_log(f"=== [1/2] MMVII {' '.join(c1)} ===\n")
    r1 = mmvii.run_job(c1, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log,
                       job_dir=mmvii.new_job_dir(project_dir, "target-encoding"))
    c2 = build_generate_targets_cmd(cfg)
    if on_log:
        on_log(f"=== [2/2] MMVII {' '.join(c2)} ===\n")
    r2 = mmvii.run_job(c2, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log,
                       job_dir=mmvii.new_job_dir(project_dir, "target-generate"))
    return r1, r2


def extract_mmvii_targets(
    project_dir: Path,
    cfg: TargetExtractConfig,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
) -> tuple[mmvii.JobResult, list[markmod.MarkerObs]]:
    """Run MMVII CodedTargetCircExtract and read the resulting MesIm-*.xml observations."""
    project_dir = Path(project_dir).resolve()
    cmd = build_extract_circ_targets_cmd(cfg)
    if on_log:
        on_log(f"=== MMVII {' '.join(cmd)} ===\n")
    res = mmvii.run_job(cmd, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log,
                        job_dir=mmvii.new_job_dir(project_dir, "target-extract"))
    mes_dir = project_dir / "MMVII-PhgrProj" / "PointsMeasure" / (cfg.out_mesim_set or "Targets")
    obs = markmod.read_mesim_dir(mes_dir, state="pinned") if mes_dir.is_dir() else []
    return res, obs


def detect_apriltags_opencv(
    root: Path,
    image_paths: Sequence[str],
    *,
    dictionary: str = "DICT_APRILTAG_36h11",
    prefix: str = "tag_",
    cancel: threading.Event | None = None,
) -> list[markmod.MarkerObs]:
    """Optional explicit OpenCV AprilTag/ArUco detector returning MarkerObs centers."""
    try:
        import cv2  # type: ignore
        if not hasattr(cv2, "aruco"):
            raise ImportError("cv2.aruco module not present")
    except ImportError as e:
        raise ImportError(
            "AprilTag/ArUco detection requires opencv-contrib-python (cv2.aruco)."
        ) from e

    dict_id = getattr(cv2.aruco, dictionary, None)
    if dict_id is None:
        raise ValueError(f"Unknown cv2.aruco dictionary: {dictionary!r}")
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    root = Path(root)
    obs: list[markmod.MarkerObs] = []
    for rel in image_paths:
        if cancel and cancel.is_set():
            raise RuntimeError("Target detection cancelled")
        img = cv2.imread(str(root / rel), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        corners, ids, _ = detector.detectMarkers(img)
        if ids is None:
            continue
        for c, tid in zip(corners, ids.ravel()):
            pts = c.reshape(-1, 2)
            u, v = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            obs.append(markmod.MarkerObs(marker=f"{prefix}{int(tid)}", image=rel, u=u, v=v, state="pinned"))
    return obs


# ---------------- Scale Bars & MMVII Topometry (.obs / ImportOBS) ----------------

@dataclass
class ScaleBar:
    point_a: str
    point_b: str
    distance_m: float
    sigma_m: float = 0.001
    enabled: bool = True

    @property
    def label(self) -> str:
        return f"{self.point_a} — {self.point_b}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScaleBar":
        return cls(
            point_a=str(d["point_a"]),
            point_b=str(d["point_b"]),
            distance_m=float(d["distance_m"]),
            sigma_m=float(d.get("sigma_m", 0.001)),
            enabled=bool(d.get("enabled", True)),
        )


@dataclass(frozen=True)
class ScaleBarEval:
    scale_bar: ScaleBar
    estimated_m: float | None
    error_mm: float | None  # (estimated - given) * 1000


class ScaleBarStore:
    """Persistent store of marker-pair scale bars under Studio-ScaleBars/scalebars.json."""

    def __init__(self, bars: Sequence[ScaleBar] = ()):
        self.bars: list[ScaleBar] = list(bars)

    @staticmethod
    def file_path(root: Path) -> Path:
        return Path(root) / "Studio-ScaleBars" / "scalebars.json"

    @classmethod
    def load(cls, root: Path) -> "ScaleBarStore":
        p = cls.file_path(root)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls([ScaleBar.from_dict(d) for d in data.get("scale_bars", [])])

    def save(self, root: Path) -> Path:
        p = self.file_path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "scale_bars": [b.to_dict() for b in self.bars]}
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    def add(self, bar: ScaleBar):
        if not bar.point_a.strip() or not bar.point_b.strip():
            raise ValueError("Scale bar requires two marker names")
        if bar.point_a.strip() == bar.point_b.strip():
            raise ValueError("Scale bar endpoints must be two distinct markers")
        if bar.distance_m <= 0:
            raise ValueError("Scale bar distance must be positive")
        if bar.sigma_m <= 0:
            raise ValueError("Scale bar sigma must be positive")
        self.bars.append(bar)

    def remove_at(self, index: int):
        if 0 <= index < len(self.bars):
            self.bars.pop(index)


def _clean_pt_name(name: str) -> str:
    return re.sub(r"[\s,*]+", "_", name.strip())


def write_mmvii_obs(bars: Sequence[ScaleBar], path: Path) -> Path:
    """Write enabled scale bars as an MMVII COMP3D ``.obs`` file (code ``3`` = 3D distance).

    Verified against ``src/Topo/ctopodata.cpp`` (``InsertCompObsFile``) and
    ``src/Topo/ctopodata.h`` (``eCompObsType::eCompDist = 3``):
    comments start with ``*``, and each observation line is
    ``3 <PointA> <PointB> <distance_m> <sigma_m>``.
    """
    path = Path(path)
    if path.suffix.lower() != ".obs":
        raise ValueError(f"MMVII ImportOBS requires a '.obs' extension (got {path.name!r})")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["* MMVII Studio scale-bar 3D distance observations (code 3 = eCompDist)"]
    for b in bars:
        if not b.enabled:
            continue
        pa, pb = _clean_pt_name(b.point_a), _clean_pt_name(b.point_b)
        lines.append(f"3 {pa} {pb} {b.distance_m:.6f} {b.sigma_m:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_mmvii_obs(path: Path) -> list[ScaleBar]:
    """Parse 3D distance observations (code ``3``) from an MMVII COMP3D ``.obs`` file."""
    path = Path(path)
    out: list[ScaleBar] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("*", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            code = int(parts[0])
            if code != 3:
                continue
            out.append(ScaleBar(
                point_a=parts[1],
                point_b=parts[2],
                distance_m=float(parts[3]),
                sigma_m=float(parts[4]),
            ))
        except ValueError:
            continue
    return out


def list_mmvii_topo_dirs(root: Path) -> list[str]:
    """List MMVII topometry folders under MMVII-PhgrProj/Topo/."""
    base = Path(root) / "MMVII-PhgrProj" / "Topo"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir())


def build_import_obs_cmd(obs_file: Path, topo_dir: str) -> list[str]:
    return ["ImportOBS", str(obs_file), topo_dir]


def import_scalebars_to_mmvii(
    project_dir: Path,
    bars: Sequence[ScaleBar],
    topo_dir: str = "ScaleBars",
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
) -> mmvii.JobResult:
    """Write ``Studio-ScaleBars/<topo_dir>.obs`` and run ``MMVII ImportOBS`` via ``mmvii.run_job``."""
    project_dir = Path(project_dir).resolve()
    active = [b for b in bars if b.enabled]
    if not active:
        raise ValueError("No enabled scale bars to export to MMVII")
    obs_path = project_dir / "Studio-ScaleBars" / f"{topo_dir}.obs"
    write_mmvii_obs(active, obs_path)
    rel = obs_path.relative_to(project_dir)
    cmd = build_import_obs_cmd(rel, topo_dir)
    return mmvii.run_job(cmd, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log,
                         job_dir=mmvii.new_job_dir(project_dir, "import-obs"))


def evaluate_scalebars(
    bars: Sequence[ScaleBar],
    ori: mmvii_ori.MMVIIOrientation | None,
    marker_store: markmod.MarkerStore,
    gcp_coords: dict[str, tuple[float, float, float]] | None = None,
) -> list[ScaleBarEval]:
    """Compute estimated 3D distances and mm errors for each scale bar.

    Triangulates each endpoint marker from its 2D image observations in ``marker_store``
    against ``ori`` (reusing vectorized :func:`tiepoints.compute_tiepoint_metrics`).
    Falls back to ``gcp_coords`` when a marker has known 3D coordinates but <2 2D pins.
    """
    if not bars:
        return []

    xyz_by_marker: dict[str, tuple[float, float, float]] = {}
    if ori is not None:
        needed = sorted({b.point_a for b in bars} | {b.point_b for b in bars})
        tracks: list[tpmod.TiePointTrack] = []
        id_to_name: dict[int, str] = {}
        for tid, mname in enumerate(needed, 1):
            obs_list = marker_store.for_marker(mname)
            valid = [(o.image, o.u, o.v) for o in obs_list if o.state != "blocked"]
            if len(valid) >= 2:
                tracks.append(tpmod.TiePointTrack(tid, valid))
                id_to_name[tid] = mname
        if tracks:
            metrics = tpmod.compute_tiepoint_metrics(tpmod.TiePointSet("ScaleBars", tracks=tracks), ori)
            for m in metrics:
                if m.triangulated and m.xyz is not None:
                    xyz_by_marker[id_to_name[m.track_id]] = m.xyz

    if gcp_coords:
        for name, pt in gcp_coords.items():
            xyz_by_marker.setdefault(name, pt)

    out: list[ScaleBarEval] = []
    for b in bars:
        pa, pb = xyz_by_marker.get(b.point_a), xyz_by_marker.get(b.point_b)
        if pa is None or pb is None:
            out.append(ScaleBarEval(b, None, None))
        else:
            est = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)
            out.append(ScaleBarEval(b, est, (est - b.distance_m) * 1000.0))
    return out
