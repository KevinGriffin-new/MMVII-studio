"""Tie-point tracks, explicit companion matcher adapters, MMVII import, and Clean Tie Points.

MMVII does not ship a built-in SIFT feature matcher for standard photogrammetry, so Studio
separates tie-point generation into explicit, user-selected providers (never silent fallback):
  - ``import_nixy`` : import pre-computed multi-view tracks (``<track_id> <image> <x> <y>``)
  - ``opencv_sift`` : OpenCV SIFT + Lowe ratio + RANSAC fundamental verification (if cv2 installed)
  - ``pycolmap``    : pycolmap SIFT extraction & matching (if pycolmap installed)
  - ``tapioca``     : MicMac v1 ``mm3d Tapioca`` (if mm3d is on PATH / MICMAC_BIN)

Tracks are persisted in ``Studio-TiePoints/<name>/`` (NIXY + JSON metadata) and imported
into MMVII via ``MMVII ImportTiePMul <file> NIXY <set_name>``.

Clean Tie Points (Metashape 2.3.2's replacement for Gradual Selection) triangulates each
track against an :class:`~mmvii_studio.mmvii_ori.MMVIIOrientation` and computes:
  1. Reprojection Error (px)
  2. Reconstruction Uncertainty (condition number of ray-intersection information matrix)
  3. Image Count (number of observing cameras)
  4. Projection Accuracy (inverse sine of max ray convergence angle)
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import threading
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from . import mmvii
from . import mmvii_ori


@dataclass
class TiePointTrack:
    track_id: int
    obs: list[tuple[str, float, float]]  # [(image_name, x_px, y_px), ...]
    xyz: tuple[float, float, float] | None = None

    @property
    def image_count(self) -> int:
        return len(self.obs)


@dataclass
class TiePointSet:
    name: str
    tracks: list[TiePointTrack] = field(default_factory=list)
    provider: str = "unknown"
    metadata: dict = field(default_factory=dict)

    @property
    def observation_count(self) -> int:
        return sum(len(t.obs) for t in self.tracks)

    @property
    def image_names(self) -> list[str]:
        return sorted({im for t in self.tracks for im, _, _ in t.obs})


@dataclass(frozen=True)
class TiePointProviderInfo:
    id: str
    label: str
    available: bool
    detail: str


@dataclass(frozen=True)
class MatchOptions:
    downscale: int = 1  # 1 = full-res (High), 2 = half (Medium), 4 = quarter (Low)
    keypoint_limit: int = 8000
    tiepoint_limit: int = 4000
    ratio_threshold: float = 0.75
    ransac_reproj_px: float = 3.0
    min_inliers: int = 15
    min_track_len: int = 2
    reference_preselection: bool = False
    max_pair_distance_m: float = 0.0  # >0 enables spatial preselection when positions given


@dataclass(frozen=True)
class TiePointMetrics:
    track_id: int
    image_count: int
    triangulated: bool
    xyz: tuple[float, float, float] | None
    reprojection_error_px: float  # RMS reprojection error across observing cameras
    max_reprojection_error_px: float
    reconstruction_uncertainty: float  # sqrt(lambda_max / lambda_min) of ray info matrix
    projection_accuracy: float  # 1 / sin(max_ray_angle); smaller = stronger intersection
    max_ray_angle_deg: float


@dataclass(frozen=True)
class CleanSummary:
    total_before: int
    kept: int
    removed: int
    removed_by_criterion: dict[str, int]


# ---------------- Provider discovery (explicit, never silent) ----------------

def available_providers() -> list[TiePointProviderInfo]:
    """Report which tie-point providers are usable in this environment."""
    out = [
        TiePointProviderInfo(
            id="import_nixy",
            label="Import NIXY track file (offline)",
            available=True,
            detail="Read an existing '<id> <image> <x> <y>' track file for MMVII ImportTiePMul.",
        ),
    ]
    cv2_ok = importlib.util.find_spec("cv2") is not None
    out.append(TiePointProviderInfo(
        id="opencv_sift",
        label="OpenCV SIFT + RANSAC (Python)",
        available=cv2_ok,
        detail="cv2 installed — local SIFT feature extraction & geometric matching ready."
        if cv2_ok else "Not installed. Install with: pip install opencv-python-headless",
    ))
    pycolmap_ok = importlib.util.find_spec("pycolmap") is not None
    out.append(TiePointProviderInfo(
        id="pycolmap",
        label="pycolmap SIFT matcher",
        available=pycolmap_ok,
        detail="pycolmap installed."
        if pycolmap_ok else "Not installed. Install with: pip install pycolmap",
    ))
    mm3d = shutil.which("mm3d")
    out.append(TiePointProviderInfo(
        id="tapioca",
        label="MicMac v1 (mm3d Tapioca)",
        available=mm3d is not None,
        detail=f"Found mm3d at {mm3d}."
        if mm3d else "mm3d not found on PATH.",
    ))
    return out


# ---------------- NIXY & Studio persistence ----------------

def write_nixy(tracks: Sequence[TiePointTrack], path: Path) -> Path:
    """Write tracks in MMVII ImportTiePMul NIXY format: '<track_id> <image> <x> <y>'."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for t in tracks:
        for im, x, y in t.obs:
            if " " in im:
                raise ValueError(f"MMVII ImportTiePMul NIXY cannot parse image name with spaces: {im!r}")
            lines.append(f"{int(t.track_id)} {im} {x:.4f} {y:.4f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def read_nixy(path: Path, name: str = "", provider: str = "import_nixy") -> TiePointSet:
    """Read an MMVII ImportTiePMul NIXY text file into a TiePointSet."""
    path = Path(path)
    by_id: dict[int, list[tuple[str, float, float]]] = defaultdict(list)
    for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"{path.name}:{lineno}: expected 4 columns (N I X Y), got {len(parts)}")
        tid = int(parts[0])
        im = parts[1]
        x, y = float(parts[2]), float(parts[3])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{path.name}:{lineno}: non-finite coordinates")
        by_id[tid].append((im, x, y))
    tracks = [TiePointTrack(tid, obs) for tid, obs in sorted(by_id.items()) if len(obs) >= 2]
    return TiePointSet(name=name or path.stem, tracks=tracks, provider=provider,
                       metadata={"source": str(path)})


def studio_tiepoints_dir(root: Path, name: str) -> Path:
    return Path(root) / "Studio-TiePoints" / name


def save_tiepoints(root: Path, tp_set: TiePointSet) -> Path:
    """Persist a TiePointSet under Studio-TiePoints/<name>/ (tracks.nixy + meta.json)."""
    folder = studio_tiepoints_dir(root, tp_set.name)
    folder.mkdir(parents=True, exist_ok=True)
    nixy_path = write_nixy(tp_set.tracks, folder / "tracks.nixy")
    meta = {
        "version": 1,
        "name": tp_set.name,
        "provider": tp_set.provider,
        "track_count": len(tp_set.tracks),
        "observation_count": tp_set.observation_count,
        "images": tp_set.image_names,
        "metadata": tp_set.metadata,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return nixy_path


def load_tiepoints(root: Path, name: str) -> TiePointSet:
    folder = studio_tiepoints_dir(root, name)
    nixy = folder / "tracks.nixy"
    if not nixy.is_file():
        raise FileNotFoundError(f"No Studio tie-point set named {name!r} in {folder}")
    meta_file = folder / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    tp = read_nixy(nixy, name=name, provider=meta.get("provider", "studio"))
    tp.metadata = meta.get("metadata", {})
    return tp


def list_tiepoint_sets(root: Path) -> list[str]:
    """List Studio tie-point sets under Studio-TiePoints/."""
    base = Path(root) / "Studio-TiePoints"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir() and (d / "tracks.nixy").is_file())


def list_mmvii_tiepoint_dirs(root: Path) -> list[str]:
    """List MMVII multi-tie-point folders under MMVII-PhgrProj/MulTieP/."""
    base = Path(root) / "MMVII-PhgrProj" / "MulTieP"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir())


# ---------------- Union-Find multi-view track assembly ----------------

def build_tracks_from_pairs(
    pairwise_matches: Iterable[tuple[str, str, Sequence[tuple[int, int]]]],
    keypoints: dict[str, Sequence[tuple[float, float]]],
    *,
    min_track_len: int = 2,
) -> list[TiePointTrack]:
    """Merge verified pairwise keypoint matches into consistent multi-view tracks.

    `pairwise_matches` yields `(im1, im2, [(kp_idx1, kp_idx2), ...])`.
    `keypoints` maps `image_name -> [(x_px, y_px), ...]`.
    Any connected component that would place two distinct keypoints from the same image
    in the same track is rejected as inconsistent (standard SfM track consistency check).
    """
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(node: tuple[str, int]) -> tuple[str, int]:
        root = node
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(node, node) != root:
            nxt = parent[node]
            parent[node] = root
            node = nxt
        return root

    def union(a: tuple[str, int], b: tuple[str, int]):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for im1, im2, pairs in pairwise_matches:
        if im1 == im2:
            continue
        for i1, i2 in pairs:
            n1, n2 = (im1, int(i1)), (im2, int(i2))
            parent.setdefault(n1, n1)
            parent.setdefault(n2, n2)
            union(n1, n2)

    groups: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)

    tracks: list[TiePointTrack] = []
    next_id = 1
    for members in groups.values():
        if len(members) < min_track_len:
            continue
        seen_imgs: set[str] = set()
        consistent = True
        obs: list[tuple[str, float, float]] = []
        for im, kidx in sorted(members):
            if im in seen_imgs:
                consistent = False
                break
            seen_imgs.add(im)
            x, y = keypoints[im][kidx]
            obs.append((im, float(x), float(y)))
        if consistent and len(obs) >= min_track_len:
            tracks.append(TiePointTrack(next_id, obs))
            next_id += 1
    return tracks


# ---------------- OpenCV SIFT companion matcher ----------------

def match_photos_opencv(
    root: Path,
    image_paths: Sequence[str],
    name: str = "OpenCV_SIFT",
    options: MatchOptions = MatchOptions(),
    *,
    positions_xy: dict[str, tuple[float, float]] | None = None,
    cancel: threading.Event | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> TiePointSet:
    """Explicit OpenCV SIFT + Lowe ratio + RANSAC F-matrix matcher.

    Raises ImportError if OpenCV (`cv2`) is not installed.
    """
    try:
        import cv2  # type: ignore
    except ImportError as e:
        raise ImportError(
            "OpenCV SIFT provider requires opencv-python (or opencv-python-headless). "
            "Install with: pip install opencv-python-headless"
        ) from e

    root = Path(root)
    scale = 1.0 / max(1, int(options.downscale))
    sift = cv2.SIFT_create(nfeatures=max(100, int(options.keypoint_limit)))

    keypoints: dict[str, list[tuple[float, float]]] = {}
    descriptors: dict[str, np.ndarray] = {}
    imgs = list(image_paths)
    total_steps = len(imgs) + max(1, len(imgs) * (len(imgs) - 1) // 2)
    step = 0

    for rel in imgs:
        if cancel and cancel.is_set():
            raise RuntimeError("Tie-point matching cancelled")
        if progress:
            progress(step, total_steps, f"Detecting SIFT features: {rel}")
        step += 1
        img = cv2.imread(str(root / rel), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if scale < 1.0:
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        kps, desc = sift.detectAndCompute(img, None)
        if desc is None or len(kps) == 0:
            continue
        inv_s = 1.0 / scale
        keypoints[rel] = [(kp.pt[0] * inv_s, kp.pt[1] * inv_s) for kp in kps]
        descriptors[rel] = desc

    # Build candidate pairs (all pairs, or spatial preselection if requested)
    valid = [im for im in imgs if im in descriptors]
    cand_pairs: list[tuple[str, str]] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            a, b = valid[i], valid[j]
            if (options.reference_preselection and options.max_pair_distance_m > 0
                    and positions_xy and a in positions_xy and b in positions_xy):
                dx = positions_xy[a][0] - positions_xy[b][0]
                dy = positions_xy[a][1] - positions_xy[b][1]
                if math.hypot(dx, dy) > options.max_pair_distance_m:
                    continue
            cand_pairs.append((a, b))

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    verified_pairs: list[tuple[str, str, list[tuple[int, int]]]] = []
    for a, b in cand_pairs:
        if cancel and cancel.is_set():
            raise RuntimeError("Tie-point matching cancelled")
        if progress:
            progress(step, total_steps, f"Matching {Path(a).name} <-> {Path(b).name}")
        step += 1
        raw = matcher.knnMatch(descriptors[a], descriptors[b], k=2)
        good = []
        for pair in raw:
            if len(pair) == 2 and pair[0].distance < options.ratio_threshold * pair[1].distance:
                good.append(pair[0])
        if len(good) < max(8, options.min_inliers):
            continue
        good.sort(key=lambda m: m.distance)
        good = good[: options.tiepoint_limit]
        pts1 = np.array([keypoints[a][m.queryIdx] for m in good], dtype=np.float64)
        pts2 = np.array([keypoints[b][m.trainIdx] for m in good], dtype=np.float64)
        _, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, options.ransac_reproj_px, 0.99)
        if mask is None:
            continue
        inliers = [(good[k].queryIdx, good[k].trainIdx) for k in range(len(good)) if mask[k, 0]]
        if len(inliers) >= options.min_inliers:
            verified_pairs.append((a, b, inliers))

    tracks = build_tracks_from_pairs(verified_pairs, keypoints, min_track_len=options.min_track_len)
    return TiePointSet(
        name=name,
        tracks=tracks,
        provider="opencv_sift",
        metadata={"options": asdict(options), "verified_pairs": len(verified_pairs)},
    )


# ---------------- Import into MMVII via ImportTiePMul ----------------

def build_import_tiep_cmd(nixy_file: Path, out_set: str) -> list[str]:
    """Exact MMVII CLI arguments for ImportTiePMul (verified in ImportTiepMul.cpp)."""
    return ["ImportTiePMul", str(nixy_file), "NIXY", out_set]


def import_to_mmvii(
    project_dir: Path,
    tp_set: TiePointSet,
    out_set: str | None = None,
    *,
    exe: str | None = None,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
) -> mmvii.JobResult:
    """Write tracks to NIXY and run ``MMVII ImportTiePMul`` under a persistent job dir."""
    project_dir = Path(project_dir).resolve()
    target_set = out_set or tp_set.name
    if not tp_set.tracks:
        raise ValueError("Cannot import an empty tie-point set into MMVII")
    nixy_path = save_tiepoints(project_dir, tp_set)
    job_dir = mmvii.new_job_dir(project_dir, "import-tiep")
    rel_nixy = nixy_path.relative_to(project_dir)
    cmd = build_import_tiep_cmd(rel_nixy, target_set)
    return mmvii.run_job(cmd, cwd=project_dir, exe=exe, cancel=cancel, on_log=on_log, job_dir=job_dir)


# ---------------- Multi-view triangulation & Clean Tie Points ----------------

def _undistort_pixel_to_ray_cam(u: float, v: float, cal) -> np.ndarray:
    """Convert observed pixel (u, v) to a unit ray in camera coordinates (X/Z, Y/Z, 1).

    Inverts radial/decentering/affine distortion with a few fixed-point steps so the
    triangulation matches :func:`mmvii_ori.project_world_points`.
    """
    f = float(cal.f) if cal.f else 1.0
    ppx = cal.width / 2.0 + float(cal.cx)
    ppy = cal.height / 2.0 + float(cal.cy)
    # Remove affine b1, b2 first (Metashape convention: u = ppx + (f+b1)*x_d + b2*y_d)
    du = u - ppx
    dv = v - ppy
    yd = dv / f
    xd = (du - float(cal.b2) * yd) / max(f + float(cal.b1), 1e-9)

    # Fixed-point inversion of radial + tangential distortion:
    # xd = x*(1 + k1*r2 + k2*r4 + k3*r6 + k4*r8) + p1*(r2 + 2x^2) + 2*p2*x*y
    x, y = xd, yd
    k1, k2, k3, k4 = float(cal.k1), float(cal.k2), float(cal.k3), float(cal.k4)
    p1, p2 = float(cal.p1), float(cal.p2)
    if any(abs(c) > 1e-15 for c in (k1, k2, k3, k4, p1, p2)):
        for _ in range(6):
            r2 = x * x + y * y
            rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
            tx = p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y
            ty = p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y
            denom = rad if abs(rad) > 1e-6 else 1.0
            x = (xd - tx) / denom
            y = (yd - ty) / denom

    ray = np.array([x, y, 1.0], dtype=np.float64)
    return ray / np.linalg.norm(ray)


def triangulate_track(
    track: TiePointTrack,
    ori: mmvii_ori.MMVIIOrientation,
) -> TiePointMetrics:
    """Triangulate one multi-view track against an MMVIIOrientation and compute all 4 QC metrics."""
    pose_map = {p.image: p for p in ori.poses}
    # Also allow matching by basename when tracks store basenames and Ori stores relative paths (or vice versa)
    base_map = {Path(p.image).name: p for p in ori.poses}

    centers: list[np.ndarray] = []
    dirs_world: list[np.ndarray] = []
    cam_obs: list[tuple[mmvii_ori.MMVIICameraPose, object, float, float]] = []

    for im, u, v in track.obs:
        pose = pose_map.get(im) or base_map.get(Path(im).name)
        if pose is None:
            continue
        cal = ori.calibrations.get(pose.calib_name)
        if cal is None and len(ori.calibrations) == 1:
            cal = next(iter(ori.calibrations.values()))
        if cal is None or not cal.f:
            continue
        ray_cam = _undistort_pixel_to_ray_cam(u, v, cal)
        # MMVII rotation matrix columns are camera axes in world: v_world = R @ v_cam
        d_w = pose.rot @ ray_cam
        d_w = d_w / np.linalg.norm(d_w)
        centers.append(np.asarray(pose.center, dtype=np.float64))
        dirs_world.append(d_w)
        cam_obs.append((pose, cal, u, v))

    n_valid = len(cam_obs)
    if n_valid < 2:
        return TiePointMetrics(
            track_id=track.track_id,
            image_count=track.image_count,
            triangulated=False,
            xyz=None,
            reprojection_error_px=float("inf"),
            max_reprojection_error_px=float("inf"),
            reconstruction_uncertainty=float("inf"),
            projection_accuracy=float("inf"),
            max_ray_angle_deg=0.0,
        )

    # Optimal midpoint ray intersection: minimize sum_i || (I - d_i d_i^T) (X - C_i) ||^2
    # => A X = b, where A = sum_i (I - d_i d_i^T) is also the geometric ray information matrix!
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for C, d in zip(centers, dirs_world):
        P = I3 - np.outer(d, d)
        A += P
        b += P @ C

    eigvals = np.linalg.eigvalsh(A)
    eig_min = float(max(eigvals[0], 1e-12))
    eig_max = float(max(eigvals[-1], 1e-12))
    recon_uncertainty = math.sqrt(eig_max / eig_min)

    if eigvals[0] <= 1e-10:
        return TiePointMetrics(
            track_id=track.track_id,
            image_count=n_valid,
            triangulated=False,
            xyz=None,
            reprojection_error_px=float("inf"),
            max_reprojection_error_px=float("inf"),
            reconstruction_uncertainty=float("inf"),
            projection_accuracy=float("inf"),
            max_ray_angle_deg=0.0,
        )

    X = np.linalg.solve(A, b)

    # Check cheirality (point must be in front of every observing camera) & reprojection residuals
    errs: list[float] = []
    all_front = True
    for pose, cal, u_obs, v_obs in cam_obs:
        u_pred, v_pred = mmvii_ori.project_world_points(pose, cal, X)
        if not (math.isfinite(u_pred) and math.isfinite(v_pred)):
            all_front = False
        else:
            errs.append(math.hypot(u_pred - u_obs, v_pred - v_obs))

    # Max convergence angle between any pair of rays -> Projection Accuracy proxy (1 / sin(angle))
    max_angle_rad = 0.0
    for i in range(n_valid):
        for j in range(i + 1, n_valid):
            cos_a = float(np.clip(np.dot(dirs_world[i], dirs_world[j]), -1.0, 1.0))
            ang = math.acos(cos_a)
            if ang > max_angle_rad:
                max_angle_rad = ang

    max_angle_deg = math.degrees(max_angle_rad)
    sin_a = math.sin(max_angle_rad)
    proj_accuracy = (1.0 / sin_a) if sin_a > 1e-6 else float("inf")
    rms_err = math.sqrt(sum(e * e for e in errs) / len(errs)) if all_front else float("inf")
    max_err = max(errs) if all_front else float("inf")

    return TiePointMetrics(
        track_id=track.track_id,
        image_count=n_valid,
        triangulated=all_front,
        xyz=(float(X[0]), float(X[1]), float(X[2])) if all_front else None,
        reprojection_error_px=rms_err,
        max_reprojection_error_px=max_err,
        reconstruction_uncertainty=recon_uncertainty,
        projection_accuracy=proj_accuracy,
        max_ray_angle_deg=max_angle_deg,
    )


def compute_tiepoint_metrics(
    tp_set: TiePointSet,
    ori: mmvii_ori.MMVIIOrientation,
) -> list[TiePointMetrics]:
    """Evaluate all 4 Metashape Clean Tie Points criteria for every track in tp_set."""
    return [triangulate_track(t, ori) for t in tp_set.tracks]


def filter_tiepoints(
    tp_set: TiePointSet,
    metrics: Sequence[TiePointMetrics],
    *,
    max_reprojection_error_px: float | None = None,
    max_reconstruction_uncertainty: float | None = None,
    min_image_count: int | None = None,
    max_projection_accuracy: float | None = None,
    new_name: str | None = None,
) -> tuple[TiePointSet, CleanSummary]:
    """Filter tie-point tracks by any combination of the 4 Metashape Clean Tie Points criteria."""
    by_id = {m.track_id: m for m in metrics}
    kept: list[TiePointTrack] = []
    removed_counts = {
        "reprojection_error": 0,
        "reconstruction_uncertainty": 0,
        "image_count": 0,
        "projection_accuracy": 0,
        "not_triangulated": 0,
    }

    for t in tp_set.tracks:
        m = by_id.get(t.track_id)
        if m is None or not m.triangulated:
            removed_counts["not_triangulated"] += 1
            continue
        drop = False
        if max_reprojection_error_px is not None and m.reprojection_error_px > max_reprojection_error_px:
            removed_counts["reprojection_error"] += 1
            drop = True
        if (max_reconstruction_uncertainty is not None
                and m.reconstruction_uncertainty > max_reconstruction_uncertainty):
            removed_counts["reconstruction_uncertainty"] += 1
            drop = True
        if min_image_count is not None and m.image_count < min_image_count:
            removed_counts["image_count"] += 1
            drop = True
        if max_projection_accuracy is not None and m.projection_accuracy > max_projection_accuracy:
            removed_counts["projection_accuracy"] += 1
            drop = True
        if not drop:
            kept.append(TiePointTrack(t.track_id, list(t.obs), xyz=m.xyz))

    summary = CleanSummary(
        total_before=len(tp_set.tracks),
        kept=len(kept),
        removed=len(tp_set.tracks) - len(kept),
        removed_by_criterion=removed_counts,
    )
    cleaned = TiePointSet(
        name=new_name or f"{tp_set.name}_clean",
        tracks=kept,
        provider=tp_set.provider,
        metadata={**tp_set.metadata, "cleaned_from": tp_set.name, "clean_summary": asdict(summary)},
    )
    return cleaned, summary
