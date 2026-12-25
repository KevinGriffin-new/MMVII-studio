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

import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import shutil
import tempfile
import threading
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from . import mmvii
from . import mmvii_ori


def default_match_workers() -> int:
    """Conservative default worker count for parallel SIFT detection and pair verification."""
    return max(1, min(8, os.cpu_count() or 1))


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
    workers: int = 0  # 0 = conservative auto default_match_workers(); 1 = serial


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
    keypoints: dict[str, Sequence[tuple[float, float]] | np.ndarray],
    *,
    min_track_len: int = 2,
) -> list[TiePointTrack]:
    """Merge verified pairwise keypoint matches into consistent multi-view tracks.

    `pairwise_matches` yields `(im1, im2, [(kp_idx1, kp_idx2), ...])`.
    `keypoints` maps `image_name -> [(x_px, y_px), ...]` or an ``(N, 2)`` NumPy array.
    Any connected component that would place two distinct keypoints from the same image
    in the same track is rejected as inconsistent (standard SfM track consistency check).
    """
    sorted_imgs = sorted(keypoints)
    img_offset: dict[str, int] = {}
    img_len: dict[str, int] = {}
    offsets: list[int] = []
    total_nodes = 0
    for im in sorted_imgs:
        n_kp = len(keypoints[im])
        img_offset[im] = total_nodes
        img_len[im] = n_kp
        offsets.append(total_nodes)
        total_nodes += n_kp

    if total_nodes == 0:
        return []

    # Compact integer Union-Find indexed by node_id = img_offset[im] + kp_idx.
    # Because sorted_imgs is lexicographically ordered, integer comparison matches
    # tuple comparison (im1, i1) < (im2, i2) exactly.
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        root = node
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(node, node) != root:
            nxt = parent[node]
            parent[node] = root
            node = nxt
        return root

    for im1, im2, pairs in pairwise_matches:
        if im1 == im2:
            continue
        off1 = img_offset.get(im1)
        off2 = img_offset.get(im2)
        if off1 is None or off2 is None:
            continue
        for i1, i2 in pairs:
            n1 = off1 + int(i1)
            n2 = off2 + int(i2)
            if n1 not in parent:
                parent[n1] = n1
            if n2 not in parent:
                parent[n2] = n2
            ra, rb = find(n1), find(n2)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

    if not parent:
        return []

    groups: dict[int, list[int]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)

    import bisect

    tracks: list[TiePointTrack] = []
    next_id = 1
    for members in groups.values():
        if len(members) < min_track_len:
            continue
        members.sort()
        prev_img_idx = -1
        consistent = True
        obs: list[tuple[str, float, float]] = []
        for node in members:
            img_idx = bisect.bisect_right(offsets, node) - 1
            if img_idx == prev_img_idx:
                consistent = False
                break
            prev_img_idx = img_idx
            im = sorted_imgs[img_idx]
            kidx = node - offsets[img_idx]
            pt = keypoints[im][kidx]
            obs.append((im, float(pt[0]), float(pt[1])))
        if consistent and len(obs) >= min_track_len:
            tracks.append(TiePointTrack(next_id, obs))
            next_id += 1
    return tracks


# ---------------- OpenCV SIFT companion matcher (vectorized + spawn-pooled) ----------------

_SINGLE_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_WORKER_FEATURE_CACHE: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_WORKER_SIFT_CACHE: dict[int, object] = {}
_WORKER_CACHE_DIR: str = ""
_WORKER_CACHE_MAX = 64
_MATCH_SCORE_MAX_FLOATS = 16_000_000  # ~64 MB float32 buffer cap per chunk


def _pair_ransac_seed(im_a: str, im_b: str) -> int:
    """Deterministic 31-bit RNG seed derived solely from the ordered pair names."""
    digest = hashlib.blake2b(f"{im_a}\0{im_b}".encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def _match_descriptors_ratio(
    desc_a: np.ndarray,
    norm_a: np.ndarray,
    desc_b: np.ndarray,
    norm_b: np.ndarray,
    ratio_threshold: float,
    tiepoint_limit: int,
    min_matches: int,
    *,
    chunk_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized BLAS SGEMM squared-L2 knn(k=2) + Lowe ratio test.

    Maximizes ``s_ij = a_i·b_j - 0.5 * ||b_j||^2`` with two SIMD ``argmax``/``max``
    passes (equivalent to minimizing ``||a_i - b_j||^2 = ||a_i||^2 - 2 * s_ij``),
    avoiding full-row ``argpartition`` overhead while matching ``BFMatcher.knnMatch(k=2)``
    + Lowe ratio numerically.
    """
    na, nb = desc_a.shape[0], desc_b.shape[0]
    if na == 0 or nb < 2:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    if chunk_rows is None:
        chunk_rows = max(256, min(na, _MATCH_SCORE_MAX_FLOATS // max(nb, 1)))
    ratio_sq = np.float32(ratio_threshold * ratio_threshold)
    desc_bt = desc_b.T
    half_nb = np.float32(0.5) * norm_b
    q_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    d_parts: list[np.ndarray] = []

    for r0 in range(0, na, chunk_rows):
        r1 = min(r0 + chunk_rows, na)
        scores = desc_a[r0:r1] @ desc_bt
        scores -= half_nb[None, :]
        rows = np.arange(r1 - r0)
        j0 = np.argmax(scores, axis=1)
        s0 = scores[rows, j0]
        scores[rows, j0] = np.float32(-np.inf)
        s1 = np.max(scores, axis=1)
        na_chunk = norm_a[r0:r1]
        d0 = np.maximum(na_chunk - np.float32(2.0) * s0, np.float32(0.0))
        d1 = np.maximum(na_chunk - np.float32(2.0) * s1, np.float32(0.0))
        keep = d0 < (ratio_sq * d1)
        if keep.any():
            q_parts.append(np.flatnonzero(keep).astype(np.int32) + r0)
            t_parts.append(j0[keep].astype(np.int32))
            d_parts.append(d0[keep])

    if not q_parts:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    q_all = np.concatenate(q_parts)
    if len(q_all) < min_matches:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    t_all = np.concatenate(t_parts)
    d_all = np.concatenate(d_parts)
    # Deterministic sort by (squared_distance, queryIdx, trainIdx)
    order = np.lexsort((t_all, q_all, d_all))
    if len(order) > tiepoint_limit:
        order = order[:tiepoint_limit]
    return q_all[order], t_all[order]


def _match_worker_init(cache_dir: str) -> None:
    """Configure spawned worker threads to 1 so pool workers never oversubscribe CPU cores."""
    global _WORKER_CACHE_DIR
    import cv2  # type: ignore

    cv2.setNumThreads(1)
    _WORKER_CACHE_DIR = cache_dir
    _WORKER_FEATURE_CACHE.clear()
    _WORKER_SIFT_CACHE.clear()


def _load_cached_features(
    img_idx: int,
    cache_dir: str,
    cache: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hit = cache.get(img_idx)
    if hit is not None:
        cache.move_to_end(img_idx)
        return hit
    base = Path(cache_dir)
    kp = np.load(base / f"kp_{img_idx}.npy", mmap_mode="r")
    desc = np.load(base / f"desc_{img_idx}.npy", mmap_mode="r")
    norm = np.load(base / f"norm_{img_idx}.npy", mmap_mode="r")
    if len(cache) >= _WORKER_CACHE_MAX:
        cache.popitem(last=False)
    cache[img_idx] = (kp, desc, norm)
    return kp, desc, norm


def _detect_image_task(task: tuple[int, str, int, int, str]) -> tuple[int, int]:
    """Detect SIFT keypoints/descriptors for one image and save them to the disk cache."""
    import cv2  # type: ignore

    img_idx, abs_path, downscale, keypoint_limit, cache_dir = task
    d = max(1, int(downscale))
    reduced_flags = {
        2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
        4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
        8: cv2.IMREAD_REDUCED_GRAYSCALE_8,
    }
    if d in reduced_flags and Path(abs_path).suffix.lower() in (".jpg", ".jpeg"):
        img = cv2.imread(abs_path, reduced_flags[d])
    else:
        img = cv2.imread(abs_path, cv2.IMREAD_GRAYSCALE)
        if img is not None and d > 1:
            scale = 1.0 / d
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if img is None:
        return img_idx, 0
    nfeat = max(100, int(keypoint_limit))
    sift = _WORKER_SIFT_CACHE.get(nfeat)
    if sift is None:
        sift = cv2.SIFT_create(nfeatures=nfeat)
        _WORKER_SIFT_CACHE[nfeat] = sift
    kps, desc = sift.detectAndCompute(img, None)
    if desc is None or len(kps) == 0:
        return img_idx, 0

    inv_s = float(d)
    kp_arr = np.asarray(cv2.KeyPoint_convert(kps), dtype=np.float64) * inv_s
    desc_f32 = np.ascontiguousarray(desc, dtype=np.float32)
    norm2 = np.einsum("ij,ij->i", desc_f32, desc_f32)

    base = Path(cache_dir)
    np.save(base / f"kp_{img_idx}.npy", kp_arr)
    np.save(base / f"desc_{img_idx}.npy", desc_f32)
    np.save(base / f"norm_{img_idx}.npy", norm2)
    return img_idx, int(len(kp_arr))


def _verify_pair_batch_task(
    task: tuple[list[tuple[int, int, int, str, str]], float, int, float, int, str],
) -> list[tuple[int, str, str, np.ndarray, np.ndarray]]:
    """Verify a batch of candidate pairs using mmap-cached features and pair-deterministic RANSAC."""
    import cv2  # type: ignore

    batch, ratio_threshold, tiepoint_limit, ransac_reproj_px, min_inliers, cache_dir = task
    min_matches = max(8, min_inliers)
    verified: list[tuple[int, str, str, np.ndarray, np.ndarray]] = []
    cache = _WORKER_FEATURE_CACHE
    for pair_order, idx_a, idx_b, name_a, name_b in batch:
        kp_a, desc_a, norm_a = _load_cached_features(idx_a, cache_dir, cache)
        kp_b, desc_b, norm_b = _load_cached_features(idx_b, cache_dir, cache)
        q_idx, t_idx = _match_descriptors_ratio(
            desc_a, norm_a, desc_b, norm_b, ratio_threshold, tiepoint_limit, min_matches
        )
        if len(q_idx) < min_matches:
            continue
        pts1 = np.ascontiguousarray(kp_a[q_idx], dtype=np.float64)
        pts2 = np.ascontiguousarray(kp_b[t_idx], dtype=np.float64)
        cv2.setRNGSeed(_pair_ransac_seed(name_a, name_b))
        _, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransac_reproj_px, 0.99)
        if mask is None:
            continue
        inlier_mask = mask.ravel().astype(bool)
        if int(inlier_mask.sum()) >= min_inliers:
            verified.append((pair_order, name_a, name_b, q_idx[inlier_mask], t_idx[inlier_mask]))
    return verified


def _run_pool_cancellable(
    pool,
    fn,
    tasks: list,
    *,
    cancel: threading.Event | None,
    on_item: Callable[[int, object], None] | None = None,
) -> list:
    """Dispatch tasks to a multiprocessing Pool and terminate workers promptly on cancellation."""
    if cancel and cancel.is_set():
        raise RuntimeError("Tie-point matching cancelled")
    pending = [(idx, pool.apply_async(fn, (task,))) for idx, task in enumerate(tasks)]
    results: list[object] = [None] * len(tasks)
    remaining = list(pending)
    while remaining:
        if cancel and cancel.is_set():
            pool.terminate()
            pool.join()
            raise RuntimeError("Tie-point matching cancelled")
        still_running = []
        progressed = False
        for idx, async_res in remaining:
            if async_res.ready():
                val = async_res.get()
                results[idx] = val
                progressed = True
                if on_item is not None:
                    on_item(idx, val)
            else:
                still_running.append((idx, async_res))
        remaining = still_running
        if remaining and not progressed:
            if cancel is not None:
                cancel.wait(0.02)
            else:
                remaining[0][1].wait(0.05)
    return results


def _spawn_match_pool(workers: int, cache_dir: str):
    """Spawn a worker pool with single-threaded BLAS/OpenMP inherited before NumPy import."""
    import sys

    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if not main_file or not Path(main_file).is_file():
        return None
    ctx = multiprocessing.get_context("spawn")
    saved = {k: os.environ.get(k) for k in _SINGLE_THREAD_ENV_KEYS}
    try:
        for k in _SINGLE_THREAD_ENV_KEYS:
            os.environ[k] = "1"
        return ctx.Pool(processes=workers, initializer=_match_worker_init, initargs=(cache_dir,))
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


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
    """Explicit OpenCV SIFT + vectorized Lowe ratio + pair-deterministic RANSAC F-matrix matcher.

    Uses a spawn process pool with disk-staged ``.npy`` feature caches when ``workers > 1``
    (default: :func:`default_match_workers`). Serial and parallel runs produce identical inliers
    and tracks. Raises ImportError if OpenCV (``cv2``) is not installed.
    """
    try:
        import cv2  # type: ignore
    except ImportError as e:
        raise ImportError(
            "OpenCV SIFT provider requires opencv-python (or opencv-python-headless). "
            "Install with: pip install opencv-python-headless"
        ) from e

    root = Path(root)
    imgs = list(image_paths)
    if cancel and cancel.is_set():
        raise RuntimeError("Tie-point matching cancelled")

    req_workers = int(options.workers)
    workers = default_match_workers() if req_workers <= 0 else req_workers
    total_steps = len(imgs) + max(1, len(imgs) * (len(imgs) - 1) // 2)
    step = 0

    with tempfile.TemporaryDirectory(prefix="mmvii-sift-cache-") as cache_dir:
        detect_tasks = [
            (idx, str(root / rel), int(options.downscale), int(options.keypoint_limit), cache_dir)
            for idx, rel in enumerate(imgs)
        ]
        use_pool = workers > 1 and len(detect_tasks) > 1
        pool = None
        valid_indices: list[int] = []

        try:
            if use_pool:
                pool = _spawn_match_pool(min(workers, max(len(detect_tasks), 1)), cache_dir)
                if pool is None:
                    use_pool = False
            if use_pool and pool is not None:
                if progress:
                    progress(step, total_steps, f"Detecting SIFT features ({len(imgs)} images, {workers} workers)")

                def _on_detect(_i: int, res: object) -> None:
                    nonlocal step
                    step += 1
                    img_idx, _ = res  # type: ignore[misc]
                    if progress:
                        progress(step, total_steps, f"Detected SIFT features: {imgs[img_idx]}")

                detect_results = _run_pool_cancellable(
                    pool, _detect_image_task, detect_tasks, cancel=cancel, on_item=_on_detect
                )
                valid_indices = [idx for idx, n_kp in detect_results if n_kp > 0]
            else:
                _WORKER_FEATURE_CACHE.clear()
                for task in detect_tasks:
                    if cancel and cancel.is_set():
                        raise RuntimeError("Tie-point matching cancelled")
                    img_idx = task[0]
                    if progress:
                        progress(step, total_steps, f"Detecting SIFT features: {imgs[img_idx]}")
                    step += 1
                    idx_out, n_kp = _detect_image_task(task)
                    if n_kp > 0:
                        valid_indices.append(idx_out)

            # Build candidate pairs (all pairs, or spatial preselection if requested)
            cand_pairs: list[tuple[int, int, int, str, str]] = []
            pair_order = 0
            for ii in range(len(valid_indices)):
                idx_a = valid_indices[ii]
                a = imgs[idx_a]
                for jj in range(ii + 1, len(valid_indices)):
                    idx_b = valid_indices[jj]
                    b = imgs[idx_b]
                    if (options.reference_preselection and options.max_pair_distance_m > 0
                            and positions_xy and a in positions_xy and b in positions_xy):
                        dx = positions_xy[a][0] - positions_xy[b][0]
                        dy = positions_xy[a][1] - positions_xy[b][1]
                        if math.hypot(dx, dy) > options.max_pair_distance_m:
                            continue
                    cand_pairs.append((pair_order, idx_a, idx_b, a, b))
                    pair_order += 1

            total_steps = len(imgs) + max(1, len(cand_pairs))
            raw_verified: list[tuple[int, str, str, np.ndarray, np.ndarray]] = []

            if cand_pairs:
                if use_pool and pool is not None and len(cand_pairs) > 1:
                    batch_size = max(1, min(8, (len(cand_pairs) + workers * 4 - 1) // (workers * 4)))
                    pair_tasks = [
                        (
                            cand_pairs[k:k + batch_size],
                            float(options.ratio_threshold),
                            int(options.tiepoint_limit),
                            float(options.ransac_reproj_px),
                            int(options.min_inliers),
                            cache_dir,
                        )
                        for k in range(0, len(cand_pairs), batch_size)
                    ]

                    def _on_batch(b_idx: int, _res: object) -> None:
                        nonlocal step
                        step += len(pair_tasks[b_idx][0])
                        if progress:
                            last = pair_tasks[b_idx][0][-1]
                            progress(step, total_steps, f"Matched {Path(last[3]).name} <-> {Path(last[4]).name}")

                    batch_outputs = _run_pool_cancellable(
                        pool, _verify_pair_batch_task, pair_tasks, cancel=cancel, on_item=_on_batch
                    )
                    for part in batch_outputs:
                        raw_verified.extend(part)
                else:
                    _WORKER_FEATURE_CACHE.clear()
                    for item in cand_pairs:
                        if cancel and cancel.is_set():
                            raise RuntimeError("Tie-point matching cancelled")
                        if progress:
                            progress(step, total_steps, f"Matching {Path(item[3]).name} <-> {Path(item[4]).name}")
                        step += 1
                        raw_verified.extend(
                            _verify_pair_batch_task((
                                [item],
                                float(options.ratio_threshold),
                                int(options.tiepoint_limit),
                                float(options.ransac_reproj_px),
                                int(options.min_inliers),
                                cache_dir,
                            ))
                        )
                    _WORKER_FEATURE_CACHE.clear()
        finally:
            _WORKER_FEATURE_CACHE.clear()
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pool.terminate()
                pool.join()

        # Sort by original pair order for 100% deterministic track assembly regardless of worker timing
        raw_verified.sort(key=lambda item: item[0])
        verified_pairs = [
            (a, b, list(zip(q_arr.tolist(), t_arr.tolist())))
            for _, a, b, q_arr, t_arr in raw_verified
        ]

        # Load keypoints from disk cache only for images participating in verified pairs
        used_names = {a for a, _, _ in verified_pairs} | {b for _, b, _ in verified_pairs}
        name_to_idx = {imgs[idx]: idx for idx in valid_indices}
        keypoints: dict[str, np.ndarray] = {
            im: np.load(Path(cache_dir) / f"kp_{name_to_idx[im]}.npy")
            for im in sorted(used_names)
        }

    tracks = build_tracks_from_pairs(verified_pairs, keypoints, min_track_len=options.min_track_len)
    return TiePointSet(
        name=name,
        tracks=tracks,
        provider="opencv_sift",
        metadata={
            "options": asdict(options),
            "workers_used": min(workers, max(len(imgs), 1)) if use_pool else 1,
            "verified_pairs": len(verified_pairs),
        },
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
    """Evaluate all 4 Metashape Clean Tie Points criteria for every track in tp_set.

    Vectorized across all tracks in batched NumPy (``np.bincount`` + ``np.linalg.eigvalsh``
    + ``np.linalg.solve`` + vectorized Fraser undistort/reproject) so 25k–500k tracks run
    in fractions of a second while matching :func:`triangulate_track` numerically.
    """
    tracks = tp_set.tracks
    n_tracks = len(tracks)
    if n_tracks == 0:
        return []

    # Pre-index cameras & calibrations ONCE (never per track).
    cam_centers: list[tuple[float, float, float]] = []
    cam_rots: list[np.ndarray] = []
    cam_cals: list[object] = []
    cam_idx_by_key: dict[str, int] = {}
    default_cal = next(iter(ori.calibrations.values())) if len(ori.calibrations) == 1 else None

    for p in ori.poses:
        cal = ori.calibrations.get(p.calib_name) or default_cal
        if cal is None or not cal.f:
            continue
        cid = len(cam_centers)
        cam_centers.append(p.center)
        cam_rots.append(np.asarray(p.rot, dtype=np.float64))
        cam_cals.append(cal)
        cam_idx_by_key[p.image] = cid
        cam_idx_by_key.setdefault(Path(p.image).name, cid)

    if not cam_centers:
        return [
            TiePointMetrics(t.track_id, t.image_count, False, None,
                            float("inf"), float("inf"), float("inf"), float("inf"), 0.0)
            for t in tracks
        ]

    C_pos = np.asarray(cam_centers, dtype=np.float64)        # (C, 3)
    C_rot = np.asarray(cam_rots, dtype=np.float64)           # (C, 3, 3)
    C_rotT = np.transpose(C_rot, (0, 2, 1))                  # (C, 3, 3)

    # Extract per-camera calibration arrays for vectorized undistort/reproject
    c_f = np.array([float(c.f) for c in cam_cals], dtype=np.float64)
    c_ppx = np.array([c.width * 0.5 + float(c.cx) for c in cam_cals], dtype=np.float64)
    c_ppy = np.array([c.height * 0.5 + float(c.cy) for c in cam_cals], dtype=np.float64)
    c_k1 = np.array([float(c.k1) for c in cam_cals], dtype=np.float64)
    c_k2 = np.array([float(c.k2) for c in cam_cals], dtype=np.float64)
    c_k3 = np.array([float(c.k3) for c in cam_cals], dtype=np.float64)
    c_k4 = np.array([float(c.k4) for c in cam_cals], dtype=np.float64)
    c_p1 = np.array([float(c.p1) for c in cam_cals], dtype=np.float64)
    c_p2 = np.array([float(c.p2) for c in cam_cals], dtype=np.float64)
    c_b1 = np.array([float(c.b1) for c in cam_cals], dtype=np.float64)
    c_b2 = np.array([float(c.b2) for c in cam_cals], dtype=np.float64)
    has_dist = bool(
        np.any(np.abs(c_k1) > 1e-15) or np.any(np.abs(c_k2) > 1e-15)
        or np.any(np.abs(c_k3) > 1e-15) or np.any(np.abs(c_k4) > 1e-15)
        or np.any(np.abs(c_p1) > 1e-15) or np.any(np.abs(c_p2) > 1e-15)
    )

    # Flatten all valid observations across all tracks in one fast pass
    obs_t_list: list[int] = []
    obs_c_list: list[int] = []
    obs_u_list: list[float] = []
    obs_v_list: list[float] = []
    track_counts = np.zeros(n_tracks, dtype=np.int32)
    get_cam = cam_idx_by_key.get

    for ti, t in enumerate(tracks):
        cnt = 0
        for im, u, v in t.obs:
            cid = get_cam(im)
            if cid is None:
                # Try basename only on miss (avoids Path() overhead in the common case)
                slash = im.rfind("/")
                if slash >= 0:
                    cid = get_cam(im[slash + 1:])
            if cid is not None:
                obs_t_list.append(ti)
                obs_c_list.append(cid)
                obs_u_list.append(u)
                obs_v_list.append(v)
                cnt += 1
        track_counts[ti] = cnt

    n_obs = len(obs_t_list)
    if n_obs == 0:
        return [
            TiePointMetrics(t.track_id, t.image_count, False, None,
                            float("inf"), float("inf"), float("inf"), float("inf"), 0.0)
            for t in tracks
        ]

    obs_t = np.asarray(obs_t_list, dtype=np.int32)
    obs_c = np.asarray(obs_c_list, dtype=np.int32)
    obs_u = np.asarray(obs_u_list, dtype=np.float64)
    obs_v = np.asarray(obs_v_list, dtype=np.float64)

    # 1. Vectorized undistortion -> unit camera rays -> world rays d_w (N, 3)
    f = c_f[obs_c]
    ppx = c_ppx[obs_c]
    ppy = c_ppy[obs_c]
    b1 = c_b1[obs_c]
    b2 = c_b2[obs_c]

    yd = (obs_v - ppy) / f
    xd = ((obs_u - ppx) - b2 * yd) / np.maximum(f + b1, 1e-9)
    x = xd.copy()
    y = yd.copy()
    if has_dist:
        k1, k2, k3, k4 = c_k1[obs_c], c_k2[obs_c], c_k3[obs_c], c_k4[obs_c]
        p1, p2 = c_p1[obs_c], c_p2[obs_c]
        for _ in range(6):
            r2 = x * x + y * y
            rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
            tx = p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y
            ty = p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y
            denom = np.where(np.abs(rad) > 1e-6, rad, 1.0)
            x = (xd - tx) / denom
            y = (yd - ty) / denom

    inv_norm = 1.0 / np.sqrt(x * x + y * y + 1.0)
    ray_cam = np.empty((n_obs, 3), dtype=np.float64)
    ray_cam[:, 0] = x * inv_norm
    ray_cam[:, 1] = y * inv_norm
    ray_cam[:, 2] = inv_norm

    d_w = np.einsum("nij,nj->ni", C_rot[obs_c], ray_cam)
    d_w /= np.linalg.norm(d_w, axis=1, keepdims=True)
    dx, dy, dz = d_w[:, 0], d_w[:, 1], d_w[:, 2]

    # 2. Vectorized ray-intersection linear system A_t X_t = b_t via np.bincount
    #    P_i = I - d_i d_i^T;  b_i = P_i C_i = C_i - (d_i . C_i) d_i
    C_obs = C_pos[obs_c]
    cx_o, cy_o, cz_o = C_obs[:, 0], C_obs[:, 1], C_obs[:, 2]
    d_dot_c = dx * cx_o + dy * cy_o + dz * cz_o

    A = np.zeros((n_tracks, 3, 3), dtype=np.float64)
    A[:, 0, 0] = np.bincount(obs_t, weights=1.0 - dx * dx, minlength=n_tracks)
    A[:, 1, 1] = np.bincount(obs_t, weights=1.0 - dy * dy, minlength=n_tracks)
    A[:, 2, 2] = np.bincount(obs_t, weights=1.0 - dz * dz, minlength=n_tracks)
    a01 = np.bincount(obs_t, weights=-(dx * dy), minlength=n_tracks)
    a02 = np.bincount(obs_t, weights=-(dx * dz), minlength=n_tracks)
    a12 = np.bincount(obs_t, weights=-(dy * dz), minlength=n_tracks)
    A[:, 0, 1] = A[:, 1, 0] = a01
    A[:, 0, 2] = A[:, 2, 0] = a02
    A[:, 1, 2] = A[:, 2, 1] = a12

    b = np.empty((n_tracks, 3), dtype=np.float64)
    b[:, 0] = np.bincount(obs_t, weights=cx_o - d_dot_c * dx, minlength=n_tracks)
    b[:, 1] = np.bincount(obs_t, weights=cy_o - d_dot_c * dy, minlength=n_tracks)
    b[:, 2] = np.bincount(obs_t, weights=cz_o - d_dot_c * dz, minlength=n_tracks)

    # 3. Batched eigvalsh & linear solve for all solvable tracks at once
    solvable = track_counts >= 2
    eigvals = np.zeros((n_tracks, 3), dtype=np.float64)
    if np.any(solvable):
        eigvals[solvable] = np.linalg.eigvalsh(A[solvable])
    well_cond = solvable & (eigvals[:, 0] > 1e-10)

    recon_unc = np.full(n_tracks, float("inf"), dtype=np.float64)
    if np.any(solvable):
        e_min = np.maximum(eigvals[solvable, 0], 1e-12)
        e_max = np.maximum(eigvals[solvable, 2], 1e-12)
        recon_unc[solvable] = np.sqrt(e_max / e_min)

    X = np.full((n_tracks, 3), np.nan, dtype=np.float64)
    if np.any(well_cond):
        X[well_cond] = np.linalg.solve(A[well_cond], b[well_cond, :, None])[..., 0]

    # 4. Vectorized reprojection error & cheirality across all observations
    valid_obs_mask = well_cond[obs_t]
    all_front = well_cond.copy()
    rms_err = np.full(n_tracks, float("inf"), dtype=np.float64)
    max_err = np.full(n_tracks, float("inf"), dtype=np.float64)

    if np.any(valid_obs_mask):
        vt = obs_t[valid_obs_mask]
        vc = obs_c[valid_obs_mask]
        diff = X[vt] - C_pos[vc]
        xc = np.einsum("nij,nj->ni", C_rotT[vc], diff)
        z = xc[:, 2]
        front_obs = z > 0.0
        # Any observation behind its camera fails cheirality for that track
        if not np.all(front_obs):
            all_front[vt[~front_obs]] = False

        with np.errstate(divide="ignore", invalid="ignore"):
            xp = np.where(front_obs, xc[:, 0] / z, np.nan)
            yp = np.where(front_obs, xc[:, 1] / z, np.nan)
        r2p = xp * xp + yp * yp
        radp = 1.0 + r2p * (c_k1[vc] + r2p * (c_k2[vc] + r2p * (c_k3[vc] + r2p * c_k4[vc])))
        xdp = xp * radp + c_p1[vc] * (3.0 * xp * xp + yp * yp) + 2.0 * c_p2[vc] * xp * yp
        ydp = yp * radp + 2.0 * c_p1[vc] * xp * yp + c_p2[vc] * (xp * xp + 3.0 * yp * yp)
        up = c_ppx[vc] + xdp * c_f[vc] + xdp * c_b1[vc] + ydp * c_b2[vc]
        vp = c_ppy[vc] + ydp * c_f[vc]

        err2 = (up - obs_u[valid_obs_mask]) ** 2 + (vp - obs_v[valid_obs_mask]) ** 2
        err = np.sqrt(np.where(np.isfinite(err2), err2, 0.0))
        sum_err2 = np.bincount(vt, weights=np.where(np.isfinite(err2), err2, 0.0), minlength=n_tracks)
        max_e_arr = np.zeros(n_tracks, dtype=np.float64)
        np.maximum.at(max_e_arr, vt, err)

        ok_f = all_front & (track_counts >= 2)
        rms_err[ok_f] = np.sqrt(sum_err2[ok_f] / track_counts[ok_f])
        max_err[ok_f] = max_e_arr[ok_f]

    # 5. Vectorized max ray convergence angle per track (grouped by track length)
    #    Because obs_t is already grouped monotonically by track index 0..n_tracks-1,
    #    track offsets are just cumsum(track_counts)!
    min_dot = np.ones(n_tracks, dtype=np.float64)
    offsets = np.empty(n_tracks, dtype=np.int64)
    offsets[0] = 0
    if n_tracks > 1:
        np.cumsum(track_counts[:-1], out=offsets[1:])

    # Fast vectorized paths for lengths 2, 3, 4 (95%+ of photogrammetry tie points)
    for k_len in (2, 3, 4):
        idx_k = np.flatnonzero(well_cond & (track_counts == k_len))
        if idx_k.size == 0:
            continue
        offs = offsets[idx_k]
        md = np.ones(idx_k.size, dtype=np.float64)
        for i in range(k_len):
            di = d_w[offs + i]
            for j in range(i + 1, k_len):
                dj = d_w[offs + j]
                dots = np.einsum("ij,ij->i", di, dj)
                np.minimum(md, dots, out=md)
        min_dot[idx_k] = md

    # Exact fallback for tracks with 5+ views
    long_idx = np.flatnonzero(well_cond & (track_counts >= 5))
    for ti in long_idx:
        s = int(offsets[ti])
        e = s + int(track_counts[ti])
        D = d_w[s:e]
        G = D @ D.T
        np.fill_diagonal(G, 1.0)
        min_dot[ti] = float(G.min())

    max_ang_rad = np.arccos(np.clip(min_dot, -1.0, 1.0))
    max_ang_deg = np.degrees(max_ang_rad)
    sin_a = np.sin(max_ang_rad)
    proj_acc = np.where(well_cond & (sin_a > 1e-6), 1.0 / np.where(sin_a > 1e-6, sin_a, 1.0), float("inf"))

    # Build lightweight result list
    out: list[TiePointMetrics] = []
    for ti, t in enumerate(tracks):
        cnt = int(track_counts[ti])
        if cnt < 2 or not well_cond[ti]:
            out.append(TiePointMetrics(
                track_id=t.track_id,
                image_count=cnt if cnt >= 2 else t.image_count,
                triangulated=False,
                xyz=None,
                reprojection_error_px=float("inf"),
                max_reprojection_error_px=float("inf"),
                reconstruction_uncertainty=float(recon_unc[ti]) if cnt >= 2 else float("inf"),
                projection_accuracy=float("inf"),
                max_ray_angle_deg=0.0,
            ))
        else:
            tri_ok = bool(all_front[ti])
            out.append(TiePointMetrics(
                track_id=t.track_id,
                image_count=cnt,
                triangulated=tri_ok,
                xyz=(float(X[ti, 0]), float(X[ti, 1]), float(X[ti, 2])) if tri_ok else None,
                reprojection_error_px=float(rms_err[ti]),
                max_reprojection_error_px=float(max_err[ti]),
                reconstruction_uncertainty=float(recon_unc[ti]),
                projection_accuracy=float(proj_acc[ti]),
                max_ray_angle_deg=float(max_ang_deg[ti]),
            ))
    return out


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
