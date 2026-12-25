"""Orthorectification by differential rectification (GEOM 3071 week 9), from a Metashape alignment
and an elevation model.

For each cell of the output grid: take its height from the DEM (a DTM gives a standard ortho, a
DSM a "true" ortho, though without occlusion handling), project the ground point into the
images with each camera's pose and Metashape's frame lens model, keep the image whose centre is
nearest (nearest-nadir seamlines: a Voronoi split of the camera centres), and resample it there
(nearest neighbour, bilinear or cubic convolution). Ground points go through geocentric (ECEF)
coordinates into each camera's east/north/up frame, since Metashape's rotations are relative to
true north and grid north differs from it by the meridian convergence.

Writes into <alignment>/Studio-Ortho: ortho_<dem>.tif (GeoTIFF with an alpha band), a preview for
the Products tab, source_<dem>.tif (which image each cell came from, 0 = none) and result.json.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

from . import bands as bandsmod
from . import geodata
from . import lens as lensmod
from . import metashape as ms
from . import mmvii_ori
from . import reflectance as reflmod
from . import rig as rigmod
from .exif import ImageInfo
from .project import horizontal

OUT_DIR = "Studio-Ortho"
RESAMPLING = ["Nearest neighbour", "Bilinear", "Cubic convolution"]
TILE = 512
PREVIEW_SIZE = 2048
MAX_CELLS = 400_000_000  # about 1.2 GB for 3 uint8 bands; refuse beyond (choose coarser pixels)
DEM_MAX_PIXELS = 64_000_000  # read a DEM overview beyond this


class OrthoError(RuntimeError):
    pass


# ---------------- geometry ----------------

class LocalFrames:
    """Project CRS coordinates to geocentric (ECEF) and to east/north/up frames, on the CRS's
    ellipsoid. Heights are used as given (orthometric or ellipsoidal): the error of mixing them
    in the conversion is negligible, as long as cameras and DEM use the same heights."""

    def __init__(self, crs: CRS):
        h = horizontal(crs)
        if not h.is_projected:
            raise OrthoError(f"{h.name} is not a projected coordinate system: an ortho needs map coordinates")
        geod = h.geodetic_crs
        self.to_ll = Transformer.from_crs(h, geod, always_xy=True)
        ell = geod.ellipsoid
        f = 1 / ell.inverse_flattening if ell.inverse_flattening else 0.0
        self.a, self.e2 = ell.semi_major_metre, f * (2 - f)

    def ecef(self, x, y, h) -> np.ndarray:
        """3 x N geocentric coordinates."""
        lon, lat = self.to_ll.transform(np.ravel(x), np.ravel(y))
        lon, lat = np.radians(lon), np.radians(lat)
        h = np.ravel(h)
        sl, cl = np.sin(lat), np.cos(lat)
        n = self.a / np.sqrt(1 - self.e2 * sl * sl)
        return np.vstack([(n + h) * cl * np.cos(lon), (n + h) * cl * np.sin(lon), (n * (1 - self.e2) + h) * sl])

    def enu(self, x: float, y: float) -> np.ndarray:
        """Rows: east, north, up unit vectors (in ECEF) at a point; ECEF -> ENU."""
        lon, lat = self.to_ll.transform(x, y)
        lon, lat = np.radians(lon), np.radians(lat)
        sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
        return np.array([[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


def project(cal: lensmod.Calibration, xc: np.ndarray):
    """Metashape frame camera model: camera coordinates (3 x N, z = viewing direction) to pixel
    coordinates (u, v), with pixel centres at k + 0.5. Points behind the camera get NaN."""
    z = xc[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(z > 0, xc[0] / z, np.nan)
        y = np.where(z > 0, xc[1] / z, np.nan)
    r2 = x * x + y * y
    radial = 1 + r2 * (cal.k1 + r2 * (cal.k2 + r2 * (cal.k3 + r2 * cal.k4)))
    xd = x * radial + cal.p1 * (r2 + 2 * x * x) + 2 * cal.p2 * x * y
    yd = y * radial + cal.p2 * (r2 + 2 * y * y) + 2 * cal.p1 * x * y
    u = cal.width * 0.5 + cal.cx + xd * cal.f + xd * cal.b1 + yd * cal.b2
    v = cal.height * 0.5 + cal.cy + yd * cal.f
    return u, v


@dataclass
class PosedCamera:
    name: str
    path: Path
    centre: tuple[float, float, float]  # in the project CRS
    rot: np.ndarray  # camera-to-ENU (Metashape) or camera-to-world (MMVII): columns = x right, y down, z view
    cal: lensmod.Calibration
    rot_frame: str = "enu"  # "enu" (Metashape) or "world" (MMVII in project CRS)
    m: np.ndarray = field(default=None, repr=False)  # ECEF -> camera (enu) or world -> camera (world)
    c_ecef: np.ndarray = field(default=None, repr=False)
    c_world: np.ndarray = field(default=None, repr=False)
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)  # ground footprint: xmin, xmax, ymin, ymax

    def prepare(self, frames: LocalFrames | None = None):
        if self.rot_frame == "world":
            self.m = self.rot.T
            self.c_world = np.asarray(self.centre, dtype=float)
            self.c_ecef = None
        else:
            if frames is None:
                raise OrthoError("ENU camera requires LocalFrames")
            self.m = self.rot.T @ frames.enu(self.centre[0], self.centre[1])
            self.c_ecef = frames.ecef(*[[v] for v in self.centre])[:, 0]
            self.c_world = np.asarray(self.centre, dtype=float)

    def to_pixels(self, p_ecef: np.ndarray):
        return project(self.cal, self.m @ (p_ecef - self.c_ecef[:, None]))

    def to_pixels_world(self, px: np.ndarray, py: np.ndarray, pz: np.ndarray,
                        p_ecef: np.ndarray | None = None):
        if self.rot_frame == "world":
            pts = np.vstack([np.ravel(px), np.ravel(py), np.ravel(pz)])
            return project(self.cal, self.m @ (pts - self.c_world[:, None]))
        return self.to_pixels(p_ecef)

    def footprint(self, ground: float, pad: float = 0.1):
        """Bounding box of the image corners and edge midpoints on a level plane (no distortion)."""
        w, h, c = self.cal.width, self.cal.height, self.cal
        us = np.array([0, w / 2, w, w, w, w / 2, 0, 0], float)
        vs = np.array([0, 0, 0, h / 2, h, h, h, h / 2], float)
        d = np.vstack([(us - w / 2 - c.cx) / c.f, (vs - h / 2 - c.cy) / c.f, np.ones_like(us)])
        d = self.rot @ d  # ENU/world directions; up is negative for a downward-looking camera
        up = np.minimum(d[2], -0.05)  # cap near-horizontal rays
        t = (ground - self.centre[2]) / up
        xs, ys = self.centre[0] + t * d[0], self.centre[1] + t * d[1]
        dx, dy = (xs.max() - xs.min()) * pad, (ys.max() - ys.min()) * pad
        self.bbox = (xs.min() - dx, xs.max() + dx, ys.min() - dy, ys.max() + dy)
        return self.bbox


def cameras_from_metashape(res: ms.AlignResult, root: Path) -> tuple[list[PosedCamera], list[str]]:
    """Aligned cameras with their calibration, and notes on those left out."""
    if res.info.get("local_frame") or not res.info.get("georeferenced", True):
        raise OrthoError("The alignment is in Metashape's local frame: an ortho needs a georeferenced alignment")
    sensors = res.info.get("sensors") or []
    cals: dict[int, lensmod.Calibration] = {}
    for i in range(len(sensors)):
        f = res.out_dir / f"calibration-{i}.xml"
        if f.is_file():
            cals[i] = lensmod.read_metashape_calibration(f)
    if not cals:
        raise OrthoError(f"No calibration-N.xml in {res.out_dir}")
    cams, notes, no_pose = [], [], 0
    for c in res.cameras:
        if not (c.enabled and c.aligned and c.est and c.rot):
            no_pose += 1
            continue
        path = (Path(root) / c.path) if not Path(c.path).is_absolute() else Path(c.path)
        cal = cals.get(c.sensor) if c.sensor is not None else (next(iter(cals.values())) if len(cals) == 1 else None)
        if cal is None and path.is_file():  # results from before the sensor column: match on image size
            from PIL import Image
            with Image.open(path) as im:
                w, h = im.size
            same = [k for k in cals if (cals[k].width, cals[k].height) == (w, h)]
            cal = cals[same[0]] if len(same) == 1 else None
        if cal is None:
            notes.append(f"{c.label}: no calibration for its sensor")
            continue
        if not path.is_file():
            notes.append(f"{c.label}: image not found ({path})")
            continue
        cams.append(PosedCamera(c.label, path, c.est, np.array(c.rot, float).reshape(3, 3), cal, rot_frame="enu"))
    if no_pose:
        notes.append(f"{no_pose} image(s) not aligned or without a pose (results before 2026-10 lack rotations)")
    if res.info.get("bands") and len(res.info["bands"]) > 1:
        notes.append(f"Multispectral rig: only the master band ({res.info['bands'][0]}) is orthorectified")
    return cams, notes


def cameras_from_mmvii(ori: mmvii_ori.MMVIIOrientation, root: Path,
                       image_paths: list[str] | None = None) -> tuple[list[PosedCamera], list[str]]:
    """Build world-frame ``PosedCamera`` objects from an ``MMVIIOrientation``."""
    root = Path(root)
    by_name: dict[str, Path] = {}
    for rel in image_paths or []:
        p = Path(rel)
        full = p if p.is_absolute() else root / p
        by_name[full.name] = full
    cams, notes = [], []
    for pose in ori.poses:
        cal = ori.calibration_for(pose)
        if cal is None:
            notes.append(f"{pose.image}: calibration '{pose.calib_name}' not found in {ori.folder}")
            continue
        cand = Path(pose.image)
        if not cand.is_absolute():
            cand = root / cand
        if not cand.is_file():
            cand = by_name.get(pose.image_key, cand)
        if not cand.is_file():
            notes.append(f"{pose.image}: image not found under {root}")
            continue
        cams.append(PosedCamera(pose.image_key, cand, pose.center, pose.rot, cal, rot_frame="world"))
    return cams, notes


# ---------------- images and resampling ----------------

def read_image(path: Path) -> np.ndarray:
    """rows x cols x bands, in the file's own type (uint8, uint16, float32)."""
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
        if a.ndim == 3 and a.shape[0] < 8 and a.shape[2] > 8:  # planar
            a = np.moveaxis(a, 0, -1)
    else:
        from PIL import Image
        with Image.open(path) as im:
            a = np.asarray(im.convert("RGB") if im.mode not in ("L", "I;16", "I", "F", "RGB") else im)
    return a if a.ndim == 3 else a[:, :, None]


def _keys(t: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Cubic convolution kernel (Keys, a = -0.5)."""
    t = np.abs(t)
    t2 = t * t
    t3 = t2 * t
    return np.where(t <= 1, (a + 2) * t3 - (a + 3) * t2 + 1,
                    np.where(t < 2, a * t3 - 5 * a * t2 + 8 * a * t - 4 * a, 0.0))


def resample(img: np.ndarray, u: np.ndarray, v: np.ndarray, method: str) -> np.ndarray:
    """N x bands float32 values at pixel coordinates (centres at k + 0.5), edges clamped."""
    rows, cols = img.shape[:2]
    if method == RESAMPLING[0]:
        i = np.clip(np.floor(v).astype(np.int32), 0, rows - 1)
        j = np.clip(np.floor(u).astype(np.int32), 0, cols - 1)
        return img[i, j].astype(np.float32)
    x, y = u - 0.5, v - 0.5
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)[:, None]
    fy = (y - y0).astype(np.float32)[:, None]
    if method == RESAMPLING[1]:
        x0c = np.clip(x0, 0, cols - 1)
        x1c = np.clip(x0 + 1, 0, cols - 1)
        y0c = np.clip(y0, 0, rows - 1)
        y1c = np.clip(y0 + 1, 0, rows - 1)
        omx = np.float32(1.0) - fx
        omy = np.float32(1.0) - fy
        out = (omx * omy) * img[y0c, x0c]
        out += (fx * omy) * img[y0c, x1c]
        out += (omx * fy) * img[y1c, x0c]
        out += (fx * fy) * img[y1c, x1c]
        return out.astype(np.float32, copy=False)
    xs = [np.clip(x0 + k, 0, cols - 1) for k in (-1, 0, 1, 2)]
    ys = [np.clip(y0 + k, 0, rows - 1) for k in (-1, 0, 1, 2)]
    wx = [_keys(fx - np.float32(k)).astype(np.float32, copy=False) for k in (-1, 0, 1, 2)]
    wy = [_keys(fy - np.float32(k)).astype(np.float32, copy=False) for k in (-1, 0, 1, 2)]
    out = np.zeros((len(u), img.shape[2]), np.float32)
    for dy in range(4):
        yc, w_y = ys[dy], wy[dy]
        for dx in range(4):
            out += (wx[dx] * w_y) * img[yc, xs[dx]]
    return out


def _to_dtype(vals: np.ndarray, dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(vals), info.min, info.max).astype(dtype)
    return vals.astype(dtype)


# ---------------- true-ortho occlusion, color balancing & seamline patches ----------------

@dataclass(frozen=True)
class OrthoPatch:
    """Manual seamline patch forcing pixels inside ``polygon`` (map XY) to use ``camera_name``."""
    polygon: tuple[tuple[float, float], ...]
    camera_name: str

    def to_dict(self) -> dict:
        return {"polygon": [[float(x), float(y)] for x, y in self.polygon], "camera_name": self.camera_name}

    @classmethod
    def from_dict(cls, d: dict) -> "OrthoPatch":
        return cls(
            polygon=tuple((float(p[0]), float(p[1])) for p in d.get("polygon", [])),
            camera_name=str(d["camera_name"]),
        )


def point_in_polygon(px: np.ndarray, py: np.ndarray, polygon: list[tuple[float, float]] | tuple[tuple[float, float], ...]) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon mask for map coordinates (px, py)."""
    n = len(polygon)
    inside = np.zeros(len(px), dtype=bool)
    if n < 3:
        return inside
    x = np.asarray(px, dtype=np.float64)
    y = np.asarray(py, dtype=np.float64)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-30) + xi)
        inside ^= cross
        j = i
    return inside


def ray_visible_over_dem(
    dem: geodata.Raster,
    height_offset: float,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    cam_centre: tuple[float, float, float],
    *,
    n_steps: int = 16,
    tol: float = 0.25,
) -> np.ndarray:
    """Vectorized true-ortho visibility test along rays from ground (px, py, pz) to ``cam_centre``.

    Returns boolean array: True where line-of-sight stays above the DEM surface (within ``tol``).
    """
    m = len(px)
    if m == 0:
        return np.zeros(0, dtype=bool)
    cx, cy, cz = float(cam_centre[0]), float(cam_centre[1]), float(cam_centre[2])
    visible = np.ones(m, dtype=bool)
    # Sample interior points along ray (avoiding endpoints where z_ray == z_dem)
    ts = np.linspace(0.08, 0.92, max(2, int(n_steps)), dtype=np.float64)
    dx, dy, dz = cx - px, cy - py, cz - pz
    for t in ts:
        active = np.flatnonzero(visible)
        if active.size == 0:
            break
        rx = px[active] + t * dx[active]
        ry = py[active] + t * dy[active]
        rz = pz[active] + t * dz[active]
        z_surf = dem.sample(rx, ry) + height_offset
        blocked = np.isfinite(z_surf) & (z_surf > rz + tol)
        if blocked.any():
            visible[active[blocked]] = False
    return visible


def estimate_color_gains(
    cams: list[PosedCamera],
    frames: LocalFrames | None,
    height,
    image,
    source: np.ndarray,
    left: float,
    top: float,
    res: float,
    bands: int,
    *,
    max_pairs: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Solve regularized log-space per-camera, per-band multiplicative gains across seamlines.

    Returns ``gains`` of shape ``(len(cams), bands)`` (float32, clipped to [0.5, 2.0]).
    """
    n_cams = len(cams)
    gains = np.ones((n_cams, bands), dtype=np.float32)
    if n_cams < 2:
        return gains

    h = (source[:, 1:] != source[:, :-1]) & (source[:, 1:] > 0) & (source[:, :-1] > 0)
    v = (source[1:, :] != source[:-1, :]) & (source[1:, :] > 0) & (source[:-1, :] > 0)
    hr, hc = np.nonzero(h)
    vr, vc = np.nonzero(v)
    rr, cc = np.concatenate([hr, vr]), np.concatenate([hc, vc])
    across = np.concatenate([np.ones(len(hr), bool), np.zeros(len(vr), bool)])
    if len(rr) == 0:
        return gains

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rr), min(max_pairs, len(rr)), replace=False)
    pair_ratios: dict[tuple[int, int], list[np.ndarray]] = {}
    for k in pick:
        r, c = int(rr[k]), int(cc[k])
        if across[k]:
            a, b = int(source[r, c]) - 1, int(source[r, c + 1]) - 1
            x0, y0 = left + (c + 1) * res, top - (r + 0.5) * res
        else:
            a, b = int(source[r, c]) - 1, int(source[r + 1, c]) - 1
            x0, y0 = left + (c + 0.5) * res, top - (r + 1) * res
        if a == b or a < 0 or b < 0:
            continue
        gx = np.array([x0], dtype=np.float64)
        gy = np.array([y0], dtype=np.float64)
        gz = np.asarray(height(gx, gy), dtype=np.float64)
        if not np.isfinite(gz).all():
            continue
        p = frames.ecef(gx, gy, gz) if frames is not None else None
        vals = []
        for cam in (a, b):
            u, v_c = cams[cam].to_pixels_world(gx, gy, gz, p)
            w, hh = cams[cam].cal.width, cams[cam].cal.height
            if not (0 <= u[0] < w and 0 <= v_c[0] < hh):
                break
            vals.append(resample(image(cam), u, v_c, RESAMPLING[1])[0])
        if len(vals) == 2 and np.all(vals[0] > 1.0) and np.all(vals[1] > 1.0):
            pair_ratios.setdefault((a, b), []).append(np.log(vals[1] / vals[0]))

    if not pair_ratios:
        return gains

    # Regularized normal equations: for each pair (a, b) with median log ratio d = log(I_b / I_a),
    # we want g_a * I_a ≈ g_b * I_b  =>  log(g_a) - log(g_b) ≈ log(I_b / I_a) = d
    reg = 1e-2
    A = np.eye(n_cams, dtype=np.float64) * reg
    B = np.zeros((n_cams, bands), dtype=np.float64)
    for (a, b), logs in pair_ratios.items():
        d = np.median(np.vstack(logs), axis=0)
        w_pair = float(len(logs))
        A[a, a] += w_pair
        A[b, b] += w_pair
        A[a, b] -= w_pair
        A[b, a] -= w_pair
        B[a] += w_pair * d
        B[b] -= w_pair * d

    try:
        log_g = np.linalg.solve(A, B)
        # Keep geometric mean gain anchored near 1.0
        log_g -= log_g.mean(axis=0, keepdims=True)
        gains = np.clip(np.exp(log_g), 0.5, 2.0).astype(np.float32)
    except np.linalg.LinAlgError:
        pass
    return gains


# ---------------- the ortho ----------------

PLANAR_PRESETS: tuple[tuple[str, str], ...] = (
    ("top_xy", "Top / Geographic (XY)"),
    ("front_xz", "Front Facade (XZ)"),
    ("back_xz", "Back Facade (XZ flipped)"),
    ("right_yz", "Side Facade (YZ)"),
    ("left_yz", "Side Facade (YZ flipped)"),
    ("best_fit", "Best-Fit Camera / Cloud Plane"),
)


@dataclass
class OrthoSettings:
    dem: Path | None = None  # GeoTIFF in the project CRS; None: a level plane at `height`
    dem_label: str = "DEM"  # names the outputs: ortho_<label>.tif
    height: float = 0.0  # level plane, without a DEM
    height_offset: float = 0.0  # added to DEM heights (e.g. geoid undulation, for an orthometric DEM)
    resolution: float = 0.0  # output pixel in CRS units; 0: the images' median ground sampling distance
    resampling: str = RESAMPLING[2]
    occlusion_check: bool = False  # True-ortho DEM line-of-sight visibility check
    occlusion_steps: int = 16
    occlusion_tol: float = 0.25
    color_balance: bool = False  # Per-camera radiometric gain matching across seamlines
    patches: list[OrthoPatch] = field(default_factory=list)  # Manual Draw Patch overrides
    multispectral: bool = False  # Orthorectify all rig bands together on shared master seamlines
    use_reflectance: bool = False  # Substitute calibrated 16-bit reflectance TIFFs when present
    reflectance_dir: Path | None = None  # Defaults to <root>/Studio-Reflectance
    spectral_indices: tuple[str, ...] = ()  # e.g. ("NDVI", "NDRE", "GNDVI") or "Name=expr"
    projection_plane: str = "top_xy"  # "top_xy" (standard DEM/nadir) or "front_xz"/"back_xz"/"right_yz"/"left_yz"/"best_fit"
    cloud_ply: Path | None = None  # Optional 3D PLY cloud for relief-corrected vertical/planar facade ortho
    workers: int = 0  # 0 = conservative auto, 1 = serial, >1 = explicit worker count


def default_ortho_workers() -> int:
    """Conservative default worker count bounding simultaneous decoded-image memory."""
    return max(1, min(6, os.cpu_count() or 1))


def _can_spawn_pool() -> bool:
    """Return True when the current __main__ module can safely be imported by spawned workers."""
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(main_file and Path(main_file).is_file())


def _probe_image_format(path: Path) -> tuple[int, np.dtype, int]:
    """Return ``(bands, dtype, approx_nbytes)`` without decoding full JPEG/PNG pixel buffers."""
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            shape = page.shape
            dtype = np.dtype(page.dtype)
            if len(shape) == 2:
                rows, cols, bands = shape[0], shape[1], 1
            elif len(shape) == 3 and shape[0] < 8 and shape[2] > 8:
                bands, rows, cols = shape[0], shape[1], shape[2]
            else:
                rows, cols, bands = shape[0], shape[1], shape[2]
            return int(bands), dtype, int(rows) * int(cols) * int(bands) * dtype.itemsize
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        mode = im.mode
    if mode == "L":
        bands, dtype = 1, np.dtype(np.uint8)
    elif mode == "I;16":
        bands, dtype = 1, np.dtype(np.uint16)
    elif mode == "I":
        bands, dtype = 1, np.dtype(np.int32)
    elif mode == "F":
        bands, dtype = 1, np.dtype(np.float32)
    else:
        bands, dtype = 3, np.dtype(np.uint8)
    return bands, dtype, int(w) * int(h) * bands * dtype.itemsize


_ORTHO_WORKER_CTX: dict = {}


def _init_ortho_worker(
    dem_path: str | None,
    height_offset: float,
    ground: float,
    crs_wkt: str | None,
    left: float,
    top: float,
    res_out: float,
    resampling: str,
    dtype_str: str,
    bands: int,
    patch_size: int,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_NUM_THREADS", "1")
    dem = geodata.read_geotiff(Path(dem_path), geodata.DEM_NODATA, max_pixels=DEM_MAX_PIXELS) if dem_path else None
    frames = LocalFrames(CRS.from_wkt(crs_wkt)) if crs_wkt else None
    _ORTHO_WORKER_CTX.clear()
    _ORTHO_WORKER_CTX.update(
        dem=dem,
        height_offset=height_offset,
        ground=ground,
        frames=frames,
        left=left,
        top=top,
        res_out=res_out,
        resampling=resampling,
        dtype=np.dtype(dtype_str),
        bands=bands,
        patch_size=patch_size,
    )


def _resample_camera_from_ctx(
    ctx: dict,
    k: int,
    cam: PosedCamera,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    mask_packed: np.ndarray | None,
    n_mask_bits: int,
    seam_reqs: list[tuple[int, int, np.ndarray, np.ndarray]],
):
    bands: int = ctx["bands"]
    dtype: np.dtype = ctx["dtype"]
    img = read_image(cam.path)
    if img.shape[2] != bands:
        raise OrthoError(f"{cam.path.name} has {img.shape[2]} bands, expected {bands}")
    img = img.astype(dtype, copy=False)

    vals: np.ndarray | None = None
    if mask_packed is not None and n_mask_bits > 0:
        mask = np.unpackbits(mask_packed, count=n_mask_bits).reshape(r1 - r0, c1 - c0).astype(bool)
        rr_l, cc_l = np.nonzero(mask)
        n_pix = len(rr_l)
        vals = np.empty((n_pix, bands), dtype=dtype)
        dem = ctx["dem"]
        height_offset = ctx["height_offset"]
        ground = ctx["ground"]
        frames = ctx["frames"]
        left = ctx["left"]
        top = ctx["top"]
        res_out = ctx["res_out"]
        resampling = ctx["resampling"]
        chunk = 262_144
        for s0 in range(0, n_pix, chunk):
            s1 = min(s0 + chunk, n_pix)
            rr = r0 + rr_l[s0:s1]
            cc = c0 + cc_l[s0:s1]
            px = left + (cc + 0.5) * res_out
            py = top - (rr + 0.5) * res_out
            pz = dem.sample(px, py) + height_offset if dem is not None else np.full(len(px), ground)
            p = frames.ecef(px, py, pz) if frames is not None else None
            u, v = cam.to_pixels_world(px, py, pz, p)
            vals[s0:s1] = _to_dtype(resample(img, u, v, resampling), dtype)

    patch_size: int = ctx["patch_size"]
    seam_out: list[tuple[int, int, np.ndarray]] = []
    for pick_idx, slot, u_s, v_s in seam_reqs:
        seam_out.append((pick_idx, slot, _resample_gray_bilinear(img, u_s, v_s).reshape(patch_size, patch_size)))
    del img
    return k, r0, r1, c0, c1, vals, seam_out


def _ortho_camera_worker(task):
    return _resample_camera_from_ctx(_ORTHO_WORKER_CTX, *task)


def _slug(label: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_") or "dem"


def suggest_resolution(cams: list[PosedCamera], ground: float) -> float:
    """Median ground sampling distance of the images, rounded to two significant figures."""
    gsd = float(np.median([(c.centre[2] - ground) / c.cal.f for c in cams]))
    return float(f"{max(gsd, 1e-4):.2g}")


def orthorectify(align_dir: Path, root: Path, crs: CRS, settings: OrthoSettings | None = None,
                 on_log=None, cancelled=None) -> ms.ProductsResult:
    """Orthorectify the images of the Metashape alignment in align_dir (see the module docstring)."""
    res = ms.read_result(Path(align_dir))
    cams, notes = cameras_from_metashape(res, Path(root))
    return _orthorectify_cameras(
        cams, notes, Path(align_dir), crs, settings=settings, on_log=on_log, cancelled=cancelled,
        label=res.info.get("label"), crs_name=res.info.get("crs_name") or crs.name,
        band_names=res.info.get("bands") or [],
    )


def orthorectify_mmvii(ori_dir: Path, root: Path, crs: CRS, settings: OrthoSettings | None = None,
                       image_paths: list[str] | None = None, on_log=None, cancelled=None,
                       images: list[ImageInfo] | None = None,
                       extrinsics: list[rigmod.SlaveExtrinsics] | None = None) -> ms.ProductsResult:
    """Orthorectify images directly from an MMVII orientation folder (``Ori-PerspCentral-*.xml``).

    When ``settings.projection_plane`` is a non-top facade plane (e.g. ``'front_xz'``,
    ``'right_yz'``, ``'best_fit'``), dispatches to :func:`orthorectify_planar`.
    When ``settings.multispectral`` is True and ``images`` is provided, dispatches to
    :func:`orthorectify_multispectral` to project all synchronized rig bands onto shared
    master seamlines and compute requested spectral index rasters.
    """
    s = settings or OrthoSettings()
    plane_key = (s.projection_plane or "top_xy").strip().lower()
    if plane_key not in ("", "top_xy", "xy"):
        return orthorectify_planar(
            ori_dir, root, crs, plane=plane_key, settings=s,
            cloud_ply=s.cloud_ply, image_paths=image_paths,
            on_log=on_log, cancelled=cancelled,
        )
    if s.multispectral and images:
        return orthorectify_multispectral(
            ori_dir, root, crs, images, settings=s, extrinsics=extrinsics,
            on_log=on_log, cancelled=cancelled,
        )
    ori = mmvii_ori.read_orientation(Path(ori_dir))
    cams, notes = cameras_from_mmvii(ori, Path(root), image_paths=image_paths)
    return _orthorectify_cameras(
        cams, notes, Path(ori_dir), crs, settings=s, on_log=on_log, cancelled=cancelled,
        label=f"MMVII {ori.name}", crs_name=crs.name, band_names=[],
    )


def _orthorectify_cameras(cams: list[PosedCamera], notes: list[str], out_parent: Path, crs: CRS,
                          settings: OrthoSettings | None = None, on_log=None, cancelled=None,
                          label: str | None = None, crs_name: str | None = None,
                          band_names: list[str] | None = None) -> ms.ProductsResult:
    t0 = time.time()
    s = settings or OrthoSettings()
    log = on_log or (lambda line: None)
    for n in notes:
        log(n)
    if not cams:
        raise OrthoError("No aligned camera with a pose, calibration and image to orthorectify")
    needs_ecef = any(c.rot_frame != "world" for c in cams)
    frames = LocalFrames(crs) if needs_ecef else None
    hcrs = horizontal(crs)

    if s.dem is not None:
        dem = geodata.read_geotiff(Path(s.dem), geodata.DEM_NODATA, max_pixels=DEM_MAX_PIXELS)
        if dem.epsg and hcrs.to_epsg() and dem.epsg != hcrs.to_epsg():
            raise OrthoError(f"The DEM is in EPSG:{dem.epsg}, the project in EPSG:{hcrs.to_epsg()}: "
                             "reproject the DEM first")
        if not np.isfinite(dem.data).any():
            raise OrthoError(f"{s.dem} has no elevations")
        ground = float(np.nanmedian(dem.data)) + s.height_offset
        log(f"DEM {Path(s.dem).name}: {dem.data.shape[1]} × {dem.data.shape[0]} at {dem.resolution:.3g}, "
            f"median height {ground:.2f}")
    else:
        dem, ground = None, s.height
        log(f"No DEM: level plane at {ground:.2f} (a rectification, not an orthorectification)")

    for c in cams:
        c.prepare(frames)
        c.footprint(ground)
    res_out = s.resolution or suggest_resolution(cams, ground)
    xmin = min(c.bbox[0] for c in cams)
    xmax = max(c.bbox[1] for c in cams)
    ymin = min(c.bbox[2] for c in cams)
    ymax = max(c.bbox[3] for c in cams)
    if dem is not None:
        xmin, xmax = max(xmin, dem.extent[0]), min(xmax, dem.extent[1])
        ymin, ymax = max(ymin, dem.extent[2]), min(ymax, dem.extent[3])
        if xmin >= xmax or ymin >= ymax:
            raise OrthoError("The DEM does not cover the images")
    left, top = np.floor(xmin / res_out) * res_out, np.ceil(ymax / res_out) * res_out
    cols, rows = int(np.ceil((xmax - left) / res_out)), int(np.ceil((top - ymin) / res_out))
    if rows * cols > MAX_CELLS:
        raise OrthoError(f"{cols} × {rows} pixels at {res_out:g} is too large: choose a coarser resolution")
    mode_tags = []
    if s.occlusion_check and dem is not None:
        mode_tags.append("true-ortho occlusion")
    if s.color_balance:
        mode_tags.append("color balanced")
    if s.patches:
        mode_tags.append(f"{len(s.patches)} patch(es)")
    extra_tag = f" [{', '.join(mode_tags)}]" if mode_tags else ""
    log(f"Ortho grid {cols} × {rows} at {res_out:g} ({s.resampling}){extra_tag}, {len(cams)} images")

    bands, dtype, first_nbytes = _probe_image_format(cams[0].path)
    ortho = np.zeros((rows, cols, bands), dtype)
    source = np.zeros((rows, cols), np.uint16)
    cache: OrderedDict[int, np.ndarray] = OrderedDict()
    eff_workers = default_ortho_workers() if s.workers <= 0 else int(s.workers)
    use_two_pass = (
        s.workers > 1
        or len(cams) > 8
        or int(first_nbytes) * len(cams) > 32 * 1024 * 1024
    )
    max_cache = 4 if use_two_pass else 12

    def image(k: int) -> np.ndarray:
        if k in cache:
            cache.move_to_end(k)
            return cache[k]
        if len(cache) >= max_cache:
            cache.popitem(last=False)
        a = read_image(cams[k].path)
        if a.shape[2] != bands:
            raise OrthoError(f"{cams[k].path.name} has {a.shape[2]} bands, {cams[0].path.name} {bands}")
        cache[k] = a.astype(dtype, copy=False)
        return cache[k]

    def height(gx, gy):
        return dem.sample(gx, gy) + s.height_offset if dem is not None else np.full(np.shape(gx), ground)

    cam_index_by_name = {c.name: i for i, c in enumerate(cams)}
    tiles = [(r0, c0) for r0 in range(0, rows, TILE) for c0 in range(0, cols, TILE)]
    centres = np.array([c.centre[:2] for c in cams])
    use_occ = bool(s.occlusion_check and dem is not None)
    precomputed_seams: dict[tuple[int, int], np.ndarray] | None = None
    seam_candidates: list[tuple[int, int, float, float]] | None = None

    if use_two_pass:
        # Pass 1: assign winning camera ID per output pixel (no images loaded).
        tls = threading.local()

        def _tile_frames() -> LocalFrames | None:
            if not needs_ecef:
                return None
            fr = getattr(tls, "frames", None)
            if fr is None:
                fr = LocalFrames(crs)
                tls.frames = fr
            return fr

        def _solve_tile_source(tile_rc: tuple[int, int]):
            if cancelled and cancelled():
                return None
            r0, c0 = tile_rc
            r1, c1 = min(r0 + TILE, rows), min(c0 + TILE, cols)
            x = left + (np.arange(c0, c1) + 0.5) * res_out
            y = top - (np.arange(r0, r1) + 0.5) * res_out
            gx, gy = np.meshgrid(x, y)
            gx, gy = gx.ravel(), gy.ravel()
            z = dem.sample(gx, gy) + s.height_offset if dem is not None else np.full(gx.shape, ground)
            ok = np.isfinite(z)
            if not ok.any():
                return r0, r1, c0, c1, ()
            idx = np.flatnonzero(ok)
            px, py, pz = gx[idx], gy[idx], z[idx]
            fr = _tile_frames()
            p = fr.ecef(px, py, pz) if fr is not None else None
            best = np.full(len(idx), np.inf)
            choice = np.full(len(idx), -1)
            tb = (x[0], x[-1], y[-1], y[0])
            tx, ty = 0.5 * (tb[0] + tb[1]), 0.5 * (tb[2] + tb[3])
            overlapping = [
                k for k, c in enumerate(cams)
                if not (c.bbox[0] > tb[1] or c.bbox[1] < tb[0] or c.bbox[2] > tb[3] or c.bbox[3] < tb[2])
            ]
            overlapping.sort(key=lambda k: ((centres[k, 0] - tx) ** 2 + (centres[k, 1] - ty) ** 2, k))
            for k in overlapping:
                c = cams[k]
                d = (px - centres[k, 0]) ** 2 + (py - centres[k, 1]) ** 2
                closer = (d < best) | ((d == best) & (k < choice))
                if not closer.any():
                    continue
                if closer.all():
                    u, v = c.to_pixels_world(px, py, pz, p)
                    inside = (u >= 0) & (u < c.cal.width) & (v >= 0) & (v < c.cal.height)
                    if not inside.any():
                        continue
                    cand = np.flatnonzero(inside)
                else:
                    sel = np.flatnonzero(closer)
                    u, v = c.to_pixels_world(px[sel], py[sel], pz[sel], p[:, sel] if p is not None else None)
                    inside = (u >= 0) & (u < c.cal.width) & (v >= 0) & (v < c.cal.height)
                    if not inside.any():
                        continue
                    cand = sel[inside]
                if use_occ:
                    vis = ray_visible_over_dem(
                        dem, s.height_offset, px[cand], py[cand], pz[cand], c.centre,
                        n_steps=s.occlusion_steps, tol=s.occlusion_tol,
                    )
                    if not vis.any():
                        continue
                    cand = cand[vis]
                best[cand], choice[cand] = d[cand], k

            for patch in s.patches:
                pk = cam_index_by_name.get(patch.camera_name)
                if pk is None:
                    continue
                in_poly = point_in_polygon(px, py, patch.polygon)
                if not in_poly.any():
                    continue
                pi = np.flatnonzero(in_poly)
                u, v = cams[pk].to_pixels_world(
                    px[pi], py[pi], pz[pi], p[:, pi] if p is not None else None,
                )
                ok_p = (u >= 0) & (u < cams[pk].cal.width) & (v >= 0) & (v < cams[pk].cal.height)
                if ok_p.any():
                    choice[pi[ok_p]] = pk

            rr, cc = np.divmod(idx, c1 - c0)
            source[r0 + rr, c0 + cc] = choice + 1
            used_k = tuple(int(k) for k in np.unique(choice[choice >= 0]))
            return r0, r1, c0, c1, used_k

        cam_bbox: dict[int, list[int]] = {}
        if len(tiles) > 1:
            log("Orthorectify 0%")
        if eff_workers > 1 and len(tiles) >= 4:
            with ThreadPoolExecutor(max_workers=min(eff_workers, len(tiles))) as ex:
                for done_i, res_tile in enumerate(ex.map(_solve_tile_source, tiles), 1):
                    if cancelled and cancelled():
                        raise OrthoError("Cancelled")
                    if res_tile is None:
                        continue
                    tr0, tr1, tc0, tc1, used_k = res_tile
                    for k in used_k:
                        bb = cam_bbox.get(k)
                        if bb is None:
                            cam_bbox[k] = [tr0, tr1, tc0, tc1]
                        else:
                            if tr0 < bb[0]:
                                bb[0] = tr0
                            if tr1 > bb[1]:
                                bb[1] = tr1
                            if tc0 < bb[2]:
                                bb[2] = tc0
                            if tc1 > bb[3]:
                                bb[3] = tc1
                    if len(tiles) > 1 and done_i % max(1, len(tiles) // 5) == 0:
                        log(f"Orthorectify {50 * done_i // len(tiles)}%")
        else:
            for done_i, tile_rc in enumerate(tiles, 1):
                if cancelled and cancelled():
                    raise OrthoError("Cancelled")
                res_tile = _solve_tile_source(tile_rc)
                if res_tile is None:
                    continue
                tr0, tr1, tc0, tc1, used_k = res_tile
                for k in used_k:
                    bb = cam_bbox.get(k)
                    if bb is None:
                        cam_bbox[k] = [tr0, tr1, tc0, tc1]
                    else:
                        if tr0 < bb[0]:
                            bb[0] = tr0
                        if tr1 > bb[1]:
                            bb[1] = tr1
                        if tc0 < bb[2]:
                            bb[2] = tc0
                        if tc1 > bb[3]:
                            bb[3] = tc1
                if len(tiles) > 1 and done_i % max(1, len(tiles) // 5) == 0:
                    log(f"Orthorectify {50 * done_i // len(tiles)}%")

        # Plan seam-mismatch patch coordinates before Pass 2 so every camera image is
        # decoded once and sampled for both orthorectification and seam QA.
        seam_patch = 48
        seam_candidates = _seam_pick_candidates(source, left, top, res_out, max_points=150, seed=0)
        seam_reqs_by_cam = _plan_seam_requests(cams, frames, height, seam_candidates, res_out, patch=seam_patch)
        precomputed_seams = {}

        # Pass 2: decode each participating camera once (in parallel when workers > 1).
        active_cams = sorted(set(cam_bbox) | set(seam_reqs_by_cam))

        def _make_cam_task(k: int):
            bb = cam_bbox.get(k)
            if bb is not None:
                r0, r1, c0, c1 = bb
                sub = source[r0:r1, c0:c1] == (k + 1)
                mask_packed = np.packbits(sub)
                n_bits = int(sub.size)
            else:
                r0 = r1 = c0 = c1 = 0
                mask_packed = None
                n_bits = 0
            return (k, cams[k], r0, r1, c0, c1, mask_packed, n_bits, seam_reqs_by_cam.get(k, []))

        def _apply_cam_result(result) -> None:
            k, r0, r1, c0, c1, vals, seam_out = result
            if vals is not None:
                sub = source[r0:r1, c0:c1] == (k + 1)
                ortho[r0:r1, c0:c1][sub] = vals
            for pick_idx, slot, patch_gray in seam_out:
                precomputed_seams[(pick_idx, slot)] = patch_gray

        n_active = len(active_cams)
        use_pool = eff_workers > 1 and n_active >= 2 and _can_spawn_pool()
        if use_pool:
            pool_workers = min(eff_workers, n_active)
            ctx_mp = mp.get_context("spawn")
            initargs = (
                str(Path(s.dem)) if s.dem is not None else None,
                float(s.height_offset),
                float(ground),
                crs.to_wkt() if needs_ecef else None,
                float(left),
                float(top),
                float(res_out),
                str(s.resampling),
                np.dtype(dtype).str,
                int(bands),
                int(seam_patch),
            )
            pool = ctx_mp.Pool(processes=pool_workers, initializer=_init_ortho_worker, initargs=initargs)
            max_inflight = pool_workers * 2
            pending: list = []
            next_idx = 0
            completed = 0
            terminated = False
            try:
                while completed < n_active:
                    if cancelled and cancelled():
                        pool.terminate()
                        terminated = True
                        raise OrthoError("Cancelled")
                    while next_idx < n_active and len(pending) < max_inflight:
                        task = _make_cam_task(active_cams[next_idx])
                        pending.append(pool.apply_async(_ortho_camera_worker, (task,)))
                        next_idx += 1
                    progressed = False
                    still_pending = []
                    for ar in pending:
                        if ar.ready():
                            _apply_cam_result(ar.get())
                            completed += 1
                            progressed = True
                            if n_active > 1 and completed % max(1, n_active // 5) == 0:
                                log(f"Orthorectify {50 + 50 * completed // n_active}%")
                        else:
                            still_pending.append(ar)
                    pending = still_pending
                    if not progressed and pending:
                        pending[0].wait(0.05)
                pool.close()
            except Exception:
                if not terminated:
                    pool.terminate()
                raise
            finally:
                pool.join()
        else:
            local_ctx = {
                "dem": dem,
                "height_offset": float(s.height_offset),
                "ground": float(ground),
                "frames": frames,
                "left": float(left),
                "top": float(top),
                "res_out": float(res_out),
                "resampling": str(s.resampling),
                "dtype": np.dtype(dtype),
                "bands": int(bands),
                "patch_size": int(seam_patch),
            }
            for done_i, k in enumerate(active_cams, 1):
                if cancelled and cancelled():
                    raise OrthoError("Cancelled")
                _apply_cam_result(_resample_camera_from_ctx(local_ctx, *_make_cam_task(k)))
                if n_active > 1 and done_i % max(1, n_active // 5) == 0:
                    log(f"Orthorectify {50 + 50 * done_i // n_active}%")
        if len(tiles) > 1:
            log("Orthorectify 100%")
    else:
        for t, (r0, c0) in enumerate(tiles):
            if cancelled and cancelled():
                raise OrthoError("Cancelled")
            if len(tiles) > 1 and t % max(1, len(tiles) // 10) == 0:
                log(f"Orthorectify {100 * t // len(tiles)}%")
            r1, c1 = min(r0 + TILE, rows), min(c0 + TILE, cols)
            x = left + (np.arange(c0, c1) + 0.5) * res_out
            y = top - (np.arange(r0, r1) + 0.5) * res_out
            gx, gy = np.meshgrid(x, y)
            gx, gy = gx.ravel(), gy.ravel()
            z = dem.sample(gx, gy) + s.height_offset if dem is not None else np.full(gx.shape, ground)
            ok = np.isfinite(z)
            if not ok.any():
                continue
            idx = np.flatnonzero(ok)
            px, py, pz = gx[idx], gy[idx], z[idx]
            p = frames.ecef(px, py, pz) if frames is not None else None
            best = np.full(len(idx), np.inf)
            choice = np.full(len(idx), -1)
            bu, bv = np.zeros(len(idx)), np.zeros(len(idx))
            tb = (x[0], x[-1], y[-1], y[0])
            tx, ty = 0.5 * (tb[0] + tb[1]), 0.5 * (tb[2] + tb[3])
            # Visit overlapping cameras nearest to the tile centre first so `best`
            # tightens early and farther cameras skip projecting most tile pixels.
            overlapping = [
                k for k, c in enumerate(cams)
                if not (c.bbox[0] > tb[1] or c.bbox[1] < tb[0] or c.bbox[2] > tb[3] or c.bbox[3] < tb[2])
            ]
            overlapping.sort(key=lambda k: ((centres[k, 0] - tx) ** 2 + (centres[k, 1] - ty) ** 2, k))
            for k in overlapping:
                c = cams[k]
                d = (px - centres[k, 0]) ** 2 + (py - centres[k, 1]) ** 2
                # Preserve exact lowest-index tie-breaking from sequential camera order.
                closer = (d < best) | ((d == best) & (k < choice))
                if not closer.any():
                    continue
                if closer.all():
                    u, v = c.to_pixels_world(px, py, pz, p)
                    inside = (u >= 0) & (u < c.cal.width) & (v >= 0) & (v < c.cal.height)
                    if not inside.any():
                        continue
                    cand = np.flatnonzero(inside)
                else:
                    sel = np.flatnonzero(closer)
                    u, v = c.to_pixels_world(px[sel], py[sel], pz[sel], p[:, sel] if p is not None else None)
                    inside = (u >= 0) & (u < c.cal.width) & (v >= 0) & (v < c.cal.height)
                    if not inside.any():
                        continue
                    cand = sel[inside]
                u_in, v_in = u[inside], v[inside]
                if use_occ:
                    vis = ray_visible_over_dem(
                        dem, s.height_offset, px[cand], py[cand], pz[cand], c.centre,
                        n_steps=s.occlusion_steps, tol=s.occlusion_tol,
                    )
                    if not vis.any():
                        continue
                    cand, u_in, v_in = cand[vis], u_in[vis], v_in[vis]
                best[cand], choice[cand], bu[cand], bv[cand] = d[cand], k, u_in, v_in

            # Apply manual Draw Patch polygon overrides
            for patch in s.patches:
                pk = cam_index_by_name.get(patch.camera_name)
                if pk is None:
                    continue
                in_poly = point_in_polygon(px, py, patch.polygon)
                if not in_poly.any():
                    continue
                pi = np.flatnonzero(in_poly)
                u, v = cams[pk].to_pixels_world(
                    px[pi], py[pi], pz[pi], p[:, pi] if p is not None else None,
                )
                ok_p = (u >= 0) & (u < cams[pk].cal.width) & (v >= 0) & (v < cams[pk].cal.height)
                if ok_p.any():
                    sel_p = pi[ok_p]
                    choice[sel_p] = pk
                    bu[sel_p], bv[sel_p] = u[ok_p], v[ok_p]

            tile_out = np.zeros((len(idx), bands), dtype)
            for k in np.unique(choice[choice >= 0]):
                sel = choice == k
                tile_out[sel] = _to_dtype(resample(image(int(k)), bu[sel], bv[sel], s.resampling), dtype)
            rr, cc = np.divmod(idx, c1 - c0)
            ortho[r0 + rr, c0 + cc] = tile_out
            source[r0 + rr, c0 + cc] = choice + 1
        if len(tiles) > 1:
            log("Orthorectify 100%")

    gains = None
    if s.color_balance and len(cams) >= 2:
        log("Color balancing across seamlines…")
        gains = estimate_color_gains(cams, frames, height, image, source, left, top, res_out, bands)
        cache.clear()
        for k in np.unique(source[source > 0]) - 1:
            g = gains[int(k)]
            if np.allclose(g, 1.0, atol=1e-3):
                continue
            sel = source == (int(k) + 1)
            ortho[sel] = _to_dtype(ortho[sel].astype(np.float32) * g[None, :], dtype)

    covered = source > 0
    out = Path(out_parent) / OUT_DIR
    out.mkdir(exist_ok=True)
    slug = _slug(s.dem_label)

    log("Seamline mismatch…")
    seams = seam_mismatch(
        cams, frames, height, image, source, left, top, res_out,
        precomputed=precomputed_seams, candidates=seam_candidates,
    )
    cache.clear()
    precomputed_seams = None
    with open(out / f"seams_{slug}.csv", "w") as f:
        f.write("x,y,image_a,image_b,dx,dy,mismatch,ncc\n")
        for m in seams:
            f.write(f"{m.x:.3f},{m.y:.3f},{cams[m.a].name},{cams[m.b].name},{m.dx:.4f},{m.dy:.4f},"
                    f"{m.mismatch:.4f},{m.ncc:.3f}\n")
    sm = np.array([m.mismatch for m in seams])
    seam_info = {"points": len(seams), "median": float(np.median(sm)) if len(sm) else None,
                 "rms": float(np.sqrt(np.mean(sm ** 2))) if len(sm) else None,
                 "p95": float(np.percentile(sm, 95)) if len(sm) else None,
                 "max": float(sm.max()) if len(sm) else None,
                 "search_limit": 6 * res_out}  # shifts at the limit are lower bounds
    if len(sm):
        log(f"Seamline mismatch at {len(sm)} points: median {seam_info['median']:.3f}, "
            f"95 % {seam_info['p95']:.3f}, max {seam_info['max']:.3f}")
    extent = (left, left + cols * res_out, top - rows * res_out, top)
    epsg = hcrs.to_epsg()
    vert = next((c.to_epsg() for c in crs.sub_crs_list if c.is_vertical), None) if crs.is_compound else None
    geodata.write_geotiff(out / f"ortho_{slug}.tif", ortho, extent, epsg, vert, alpha=covered)
    step = max(1, int(np.ceil(max(rows, cols) / PREVIEW_SIZE)))
    pv, pa = ortho[::step, ::step], covered[::step, ::step]
    geodata.write_geotiff(out / f"ortho_{slug}_preview.tif", pv,
                          (left, left + pv.shape[1] * step * res_out, top - pv.shape[0] * step * res_out, top),
                          epsg, vert, alpha=pa)
    geodata.write_geotiff(out / f"source_{slug}.tif", source, extent, epsg, vert)
    geodata.write_geotiff(out / f"source_{slug}_preview.tif", source[::step, ::step],
                          (left, left + pv.shape[1] * step * res_out, top - pv.shape[0] * step * res_out, top),
                          epsg, vert)

    used = np.unique(source[covered]) - 1
    bnames = list(band_names or [])
    if bnames:
        bnames = bnames[:1] if bands == 1 else bnames[:bands]
    elif bands == 3 and dtype == np.uint8:
        bnames = ["RGB"]
    else:
        bnames = [label or f"Band {k + 1}" for k in range(bands)][:bands]
    product = {"name": f"Studio ortho on {s.dem_label}", "kind": "ortho",
               "files": {"tif": f"ortho_{slug}.tif", "preview": f"ortho_{slug}_preview.tif",
                         "source": f"source_{slug}.tif", "source_preview": f"source_{slug}_preview.tif",
                         "seams": f"seams_{slug}.csv"},
               "info": {"resolution": res_out, "width": cols, "height": rows, "bands": bnames,
                        "left": extent[0], "right": extent[1], "bottom": extent[2], "top": extent[3],
                        "dem": str(s.dem) if s.dem else None, "dem_label": s.dem_label,
                        "plane_height": None if s.dem else s.height, "height_offset": s.height_offset,
                        "resampling": s.resampling,
                        "occlusion_check": use_occ,
                        "color_balance": bool(s.color_balance),
                        "color_gains": gains.tolist() if gains is not None else None,
                        "patches": [pt.to_dict() for pt in s.patches],
                        "seamlines": "nearest nadir" + (" + occlusion" if use_occ else "") + (
                            f" + {len(s.patches)} patch(es)" if s.patches else ""),
                        "images_used": len(used), "coverage": float(covered.mean()), "seam_mismatch": seam_info,
                        "sources": [cams[k].name for k in range(len(cams))], "notes": notes}}
    result_path = out / ms.RESULT
    try:
        old = json.loads(result_path.read_text()).get("products", []) if result_path.is_file() else []
    except ValueError:
        old = []
    info = {"ok": True, "studio": True, "label": label, "crs_name": crs_name,
            "total_s": round(time.time() - t0, 1), "warnings": [],
            "products": [p for p in old if p.get("name") != product["name"]] + [product]}
    result_path.write_text(json.dumps(info, indent=1))
    log(f"Ortho on {s.dem_label}: {cols} × {rows} at {res_out:g}, {100 * covered.mean():.0f}% covered "
        f"from {len(used)} images → {out / product['files']['tif']}")
    return read_studio(Path(out_parent))


def apply_ortho_patch(
    out_parent: Path,
    product_name: str,
    patch: OrthoPatch,
    cams: list[PosedCamera],
    crs: CRS,
) -> ms.ProductsResult:
    """Apply a single interactive ``Draw Patch`` polygon in-place to an existing Studio ortho."""
    out = studio_dir(out_parent)
    result_path = out / ms.RESULT
    if not result_path.is_file():
        raise OrthoError(f"No Studio ortho result.json found in {out}")
    doc = json.loads(result_path.read_text(encoding="utf-8"))
    prod = next((p for p in doc.get("products", []) if p.get("name") == product_name), None)
    if prod is None:
        raise OrthoError(f"Studio ortho product {product_name!r} not found")

    pinfo = prod["info"]
    sources: list[str] = pinfo.get("sources") or []
    cam_by_name = {c.name: c for c in cams}
    cam = cam_by_name.get(patch.camera_name)
    if cam is None:
        raise OrthoError(f"Patch camera {patch.camera_name!r} not found among aligned cameras")
    src_id = (sources.index(patch.camera_name) + 1) if patch.camera_name in sources else (len(sources) + 1)
    if patch.camera_name not in sources:
        sources.append(patch.camera_name)

    frames = LocalFrames(crs) if cam.rot_frame != "world" else None
    cam.prepare(frames)

    tif_path = out / prod["files"]["tif"]
    src_path = out / prod["files"]["source"]
    import tifffile
    raw_ortho = tifffile.imread(tif_path)
    raw_src = tifffile.imread(src_path)
    if raw_ortho.ndim == 2:
        raw_ortho = raw_ortho[:, :, None]
    has_alpha = raw_ortho.shape[2] > len(pinfo.get("bands") or []) and raw_ortho.shape[2] >= 2
    if has_alpha:
        ortho_data = raw_ortho[:, :, :-1].copy()
        covered = raw_ortho[:, :, -1] > 0
    else:
        ortho_data = raw_ortho.copy()
        covered = raw_src > 0

    rows, cols, bands = ortho_data.shape
    left, right, bottom, top = pinfo["left"], pinfo["right"], pinfo["bottom"], pinfo["top"]
    res_out = float(pinfo["resolution"])

    # Compute tight pixel bbox of the patch polygon
    pxs = [p[0] for p in patch.polygon]
    pys = [p[1] for p in patch.polygon]
    c0 = max(0, int(np.floor((min(pxs) - left) / res_out)))
    c1 = min(cols, int(np.ceil((max(pxs) - left) / res_out)))
    r0 = max(0, int(np.floor((top - max(pys)) / res_out)))
    r1 = min(rows, int(np.ceil((top - min(pys)) / res_out)))
    if c0 >= c1 or r0 >= r1:
        return read_studio(Path(out_parent))

    xs = left + (np.arange(c0, c1) + 0.5) * res_out
    ys = top - (np.arange(r0, r1) + 0.5) * res_out
    gx, gy = np.meshgrid(xs, ys)
    gx_f, gy_f = gx.ravel(), gy.ravel()
    in_poly = point_in_polygon(gx_f, gy_f, patch.polygon)
    if not in_poly.any():
        return read_studio(Path(out_parent))

    dem_p = pinfo.get("dem")
    h_off = float(pinfo.get("height_offset") or 0.0)
    if dem_p and Path(dem_p).is_file():
        dem = geodata.read_geotiff(Path(dem_p), geodata.DEM_NODATA, max_pixels=DEM_MAX_PIXELS)
        gz = dem.sample(gx_f[in_poly], gy_f[in_poly]) + h_off
    else:
        gz = np.full(int(in_poly.sum()), float(pinfo.get("plane_height") or 0.0), dtype=np.float64)

    ok_z = np.isfinite(gz)
    sel_poly = np.flatnonzero(in_poly)[ok_z]
    if sel_poly.size == 0:
        return read_studio(Path(out_parent))

    px_s, py_s, pz_s = gx_f[sel_poly], gy_f[sel_poly], gz[ok_z]
    p_ecef = frames.ecef(px_s, py_s, pz_s) if frames is not None else None
    u, v = cam.to_pixels_world(px_s, py_s, pz_s, p_ecef)
    in_im = (u >= 0) & (u < cam.cal.width) & (v >= 0) & (v < cam.cal.height)
    if not in_im.any():
        raise OrthoError(f"Camera {patch.camera_name!r} does not cover the drawn patch polygon.")

    sel_final = sel_poly[in_im]
    img_arr = read_image(cam.path).astype(ortho_data.dtype, copy=False)
    vals = resample(img_arr, u[in_im], v[in_im], pinfo.get("resampling") or RESAMPLING[1])
    gains = pinfo.get("color_gains")
    if gains and (src_id - 1) < len(gains):
        vals = vals * np.asarray(gains[src_id - 1], dtype=np.float32)[None, :]
    rr, cc = np.divmod(sel_final, c1 - c0)
    ortho_data[r0 + rr, c0 + cc] = _to_dtype(vals, ortho_data.dtype)
    raw_src[r0 + rr, c0 + cc] = src_id
    covered[r0 + rr, c0 + cc] = True

    extent = (left, right, bottom, top)
    hcrs = horizontal(crs)
    epsg = hcrs.to_epsg()
    vert = next((c.to_epsg() for c in crs.sub_crs_list if c.is_vertical), None) if crs.is_compound else None
    geodata.write_geotiff(tif_path, ortho_data, extent, epsg, vert, alpha=covered)
    step = max(1, int(np.ceil(max(rows, cols) / PREVIEW_SIZE)))
    pv, pa = ortho_data[::step, ::step], covered[::step, ::step]
    pv_ext = (left, left + pv.shape[1] * step * res_out, top - pv.shape[0] * step * res_out, top)
    geodata.write_geotiff(out / prod["files"]["preview"], pv, pv_ext, epsg, vert, alpha=pa)
    geodata.write_geotiff(src_path, raw_src, extent, epsg, vert)
    geodata.write_geotiff(out / prod["files"]["source_preview"], raw_src[::step, ::step], pv_ext, epsg, vert)

    patches = list(pinfo.get("patches") or [])
    patches.append(patch.to_dict())
    pinfo["patches"] = patches
    pinfo["sources"] = sources
    pinfo["coverage"] = float(covered.mean())
    result_path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return read_studio(Path(out_parent))


@dataclass
class SeamPoint:
    x: float  # map coordinates of the seam point
    y: float
    a: int  # the two images meeting there (camera indices)
    b: int
    dx: float  # shift of image b's rendering against image a's, map units
    dy: float
    ncc: float  # correlation at the best shift

    @property
    def mismatch(self) -> float:
        return float(np.hypot(self.dx, self.dy))


def _ncc_shift(a: np.ndarray, b: np.ndarray, search: int):
    """Integer shift (di, dj) of b against a maximising normalised cross-correlation over the
    centre of a, refined to sub-pixel by a parabola; and the correlation."""
    n = a.shape[0]
    k = n - 2 * search
    m = 2 * search + 1
    core = slice(search, n - search)
    ta = np.asarray(a[core, core], dtype=np.float64)
    ta = ta - ta.mean()
    na = float(np.sqrt(np.dot(ta.ravel(), ta.ravel())))
    if na == 0.0:
        return None
    # Global mean subtraction keeps summed-area variance numerically exact (~1e-15 vs direct loop)
    b0 = np.asarray(b, dtype=np.float64)
    b0 = b0 - b0.mean()
    sb = np.zeros((n + 1, n + 1), dtype=np.float64)
    sb[1:, 1:] = b0.cumsum(axis=0).cumsum(axis=1)
    sb2 = np.zeros((n + 1, n + 1), dtype=np.float64)
    sb2[1:, 1:] = (b0 * b0).cumsum(axis=0).cumsum(axis=1)
    sum_b = sb[k:, k:] - sb[:-k, k:] - sb[k:, :-k] + sb[:-k, :-k]
    sum_b2 = sb2[k:, k:] - sb2[:-k, k:] - sb2[k:, :-k] + sb2[:-k, :-k]
    nb = np.sqrt(np.maximum(0.0, sum_b2 - (sum_b * sum_b) / float(k * k)))
    # Cross-correlation sum(ta * tb) for all (m, m) shifts via 2D real FFT (O(n^2 log n))
    fb = np.fft.rfft2(b0, s=(n, n))
    ft = np.fft.rfft2(ta, s=(n, n))
    cc = np.fft.irfft2(fb * np.conj(ft), s=(n, n))[:m, :m]
    valid = nb > 1e-12
    scores = np.full((m, m), -1.0, dtype=np.float64)
    scores[valid] = cc[valid] / (na * nb[valid])
    i, j = np.unravel_index(np.argmax(scores), scores.shape)

    def refine(m1, c, p1):
        d = m1 - 2 * c + p1
        return 0.5 * (m1 - p1) / d if d < 0 else 0.0

    di = refine(scores[i - 1, j], scores[i, j], scores[i + 1, j]) if 0 < i < 2 * search else 0.0
    dj = refine(scores[i, j - 1], scores[i, j], scores[i, j + 1]) if 0 < j < 2 * search else 0.0
    return i - search + di, j - search + dj, float(scores[i, j])


def _resample_gray_bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Fast 2D float32 bilinear grayscale sampler directly from a 2D or HxWxC image.

    Linear bilinear interpolation commutes with channel averaging, so averaging
    the gathered patch corners avoids allocating or caching full-resolution
    float32 grayscale copies of every camera image.
    """
    if len(u) == 0:
        return np.empty(0, dtype=np.float32)
    rows, cols = img.shape[:2]
    x = u - 0.5
    y = v - 0.5
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    x0c = np.clip(x0, 0, cols - 1)
    x1c = np.clip(x0 + 1, 0, cols - 1)
    y0c = np.clip(y0, 0, rows - 1)
    y1c = np.clip(y0 + 1, 0, rows - 1)
    omx = np.float32(1.0) - fx
    omy = np.float32(1.0) - fy
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 1:
        g = img[:, :, 0]
    else:
        rmin, rmax = int(y0c.min()), int(y1c.max()) + 1
        cmin, cmax = int(x0c.min()), int(x1c.max()) + 1
        if (rmax - rmin) * (cmax - cmin) <= 4 * max(len(u), 1):
            sub = img[rmin:rmax, cmin:cmax]
            if sub.shape[2] == 3:
                g = (sub[:, :, 0].astype(np.float32) + sub[:, :, 1] + sub[:, :, 2]) / np.float32(3.0)
            else:
                g = sub.mean(axis=2, dtype=np.float32)
            y0c = y0c - rmin
            y1c = y1c - rmin
            x0c = x0c - cmin
            x1c = x1c - cmin
        elif img.shape[2] == 3:
            def _rgb_mean(p: np.ndarray) -> np.ndarray:
                return (p[:, 0].astype(np.float32) + p[:, 1] + p[:, 2]) / np.float32(3.0)

            out = (omx * omy) * _rgb_mean(img[y0c, x0c])
            out += (fx * omy) * _rgb_mean(img[y0c, x1c])
            out += (omx * fy) * _rgb_mean(img[y1c, x0c])
            out += (fx * fy) * _rgb_mean(img[y1c, x1c])
            return out
        else:
            out = (omx * omy) * img[y0c, x0c].mean(axis=-1, dtype=np.float32)
            out += (fx * omy) * img[y0c, x1c].mean(axis=-1, dtype=np.float32)
            out += (omx * fy) * img[y1c, x0c].mean(axis=-1, dtype=np.float32)
            out += (fx * fy) * img[y1c, x1c].mean(axis=-1, dtype=np.float32)
            return out
    out = (omx * omy) * g[y0c, x0c]
    out += (fx * omy) * g[y0c, x1c]
    out += (omx * fy) * g[y1c, x0c]
    out += (fx * fy) * g[y1c, x1c]
    return out


def _seam_pick_candidates(
    source: np.ndarray,
    left: float,
    top: float,
    res: float,
    *,
    max_points: int = 150,
    seed: int = 0,
) -> list[tuple[int, int, float, float]]:
    h = (source[:, 1:] != source[:, :-1]) & (source[:, 1:] > 0) & (source[:, :-1] > 0)  # east-west neighbours
    v = (source[1:, :] != source[:-1, :]) & (source[1:, :] > 0) & (source[:-1, :] > 0)  # north-south
    hr, hc = np.nonzero(h)
    vr, vc = np.nonzero(v)
    rr, cc = np.concatenate([hr, vr]), np.concatenate([hc, vc])
    across = np.concatenate([np.ones(len(hr), bool), np.zeros(len(vr), bool)])
    if not len(rr):
        return []
    pick = np.random.default_rng(seed).choice(len(rr), min(max_points * 3, len(rr)), replace=False)
    out: list[tuple[int, int, float, float]] = []
    for k in pick:
        r, c = int(rr[k]), int(cc[k])
        if across[k]:
            out.append((int(source[r, c]) - 1, int(source[r, c + 1]) - 1,
                        left + (c + 1) * res, top - (r + 0.5) * res))
        else:
            out.append((int(source[r, c]) - 1, int(source[r + 1, c]) - 1,
                        left + (c + 0.5) * res, top - (r + 1) * res))
    return out


def _plan_seam_requests(
    cams: list[PosedCamera],
    frames: LocalFrames | None,
    height,
    candidates: list[tuple[int, int, float, float]],
    res: float,
    *,
    patch: int = 48,
) -> dict[int, list[tuple[int, int, np.ndarray, np.ndarray]]]:
    """Project seam candidate patches once and group pixel requests by camera index."""
    if not candidates:
        return {}
    half = patch // 2
    off = (np.arange(patch) - half + 0.5) * res
    ox, oy = np.meshgrid(off, -off)
    ox_flat, oy_flat = ox.ravel(), oy.ravel()
    by_cam: dict[int, list[tuple[int, int, np.ndarray, np.ndarray]]] = {}
    for pick_idx, (a, b, x0, y0) in enumerate(candidates):
        px = x0 + ox_flat
        py = y0 + oy_flat
        gz = height(px, py)
        if not np.isfinite(gz).all():
            continue
        p = frames.ecef(px, py, gz) if frames is not None else None
        uvs = []
        for cam in (a, b):
            u, v = cams[cam].to_pixels_world(px, py, gz, p)
            w, hh = cams[cam].cal.width, cams[cam].cal.height
            if not ((u >= 0) & (u < w) & (v >= 0) & (v < hh)).all():
                break
            uvs.append((u, v))
        if len(uvs) == 2:
            by_cam.setdefault(a, []).append((pick_idx, 0, uvs[0][0], uvs[0][1]))
            by_cam.setdefault(b, []).append((pick_idx, 1, uvs[1][0], uvs[1][1]))
    return by_cam


def seam_mismatch(cams: list[PosedCamera], frames: LocalFrames | None, height, image, source: np.ndarray,
                  left: float, top: float, res: float, max_points: int = 150, patch: int = 48,
                  search: int = 6, min_ncc: float = 0.6, seed: int = 0,
                  precomputed: dict[tuple[int, int], np.ndarray] | None = None,
                  candidates: list[tuple[int, int, float, float]] | None = None) -> list[SeamPoint]:
    """Geometric mismatch along the seamlines: at sample points where two images meet, render
    the same ground patch from both, and find the shift that best aligns them. A shift of
    zero means features continue across the seam; ASPRS allows up to 2 * RMSE_H."""
    if candidates is None:
        candidates = _seam_pick_candidates(source, left, top, res, max_points=max_points, seed=seed)
    if not candidates:
        return []
    half = patch // 2
    off = (np.arange(patch) - half + 0.5) * res
    ox, oy = np.meshgrid(off, -off)
    ox_flat, oy_flat = ox.ravel(), oy.ravel()

    # Process random candidates in batches grouped by camera pair so both images
    # stay hot in the caller's bounded LRU cache without biasing camera coverage
    # or keeping an unbounded full-frame grayscale cache in memory.
    out: list[SeamPoint] = []
    pos = 0
    total = len(candidates)
    while pos < total and len(out) < max_points:
        need = max_points - len(out)
        batch_len = min(total - pos, need if pos == 0 else max(need * 2, 16))
        batch = [(pick_idx, *candidates[pick_idx]) for pick_idx in range(pos, pos + batch_len)]
        pos += batch_len
        batch.sort(key=lambda item: (min(item[1], item[2]), max(item[1], item[2])))
        for pick_idx, a, b, x0, y0 in batch:
            if precomputed is not None:
                g0 = precomputed.get((pick_idx, 0))
                g1 = precomputed.get((pick_idx, 1))
                if g0 is None or g1 is None:
                    continue
                grey = [g0, g1]
            else:
                px = x0 + ox_flat
                py = y0 + oy_flat
                gz = height(px, py)
                if not np.isfinite(gz).all():
                    continue
                p = frames.ecef(px, py, gz) if frames is not None else None
                grey = []
                for cam in (a, b):
                    u, v = cams[cam].to_pixels_world(px, py, gz, p)
                    w, hh = cams[cam].cal.width, cams[cam].cal.height
                    if not ((u >= 0) & (u < w) & (v >= 0) & (v < hh)).all():
                        break
                    grey.append(_resample_gray_bilinear(image(cam), u, v).reshape(patch, patch))
                if len(grey) < 2:
                    continue
            found = _ncc_shift(grey[0], grey[1], search)
            if found is None or found[2] < min_ncc:
                continue
            di, dj, score = found
            # b's patch matches a's when shifted by (di, dj) cells: rows run south
            out.append(SeamPoint(x0, y0, a, b, float(dj * res), float(-di * res), score))
            if len(out) >= max_points:
                break
    return out


# ---------------- multi-band multispectral rig orthorectification ----------------

@dataclass
class MultiBandCapture:
    """One synchronized multi-band rig capture with master pose and per-band posed cameras."""
    capture_id: str
    master_band: str
    master_cam: PosedCamera
    band_cams: dict[str, PosedCamera]  # band_name -> PosedCamera (same capture instant)


def resolve_reflectance_path(
    image_path: Path,
    band: str,
    root: Path,
    reflectance_dir: Path | None = None,
) -> Path | None:
    """Locate a calibrated 16-bit reflectance TIFF matching ``image_path`` if present."""
    base = Path(reflectance_dir) if reflectance_dir is not None else (Path(root) / "Studio-Reflectance")
    if not base.is_dir():
        return None
    stem = image_path.stem
    name = image_path.name
    for cand in (
        base / band / f"{stem}_refl.tif",
        base / f"{stem}_refl.tif",
        base / band / name,
        base / name,
    ):
        if cand.is_file():
            return cand
    return None


def parse_spectral_index_specs(specs: tuple[str, ...] | list[str]) -> list[tuple[str, str]]:
    """Parse spectral index requests such as ``('NDVI', 'NDRE', 'Custom=(NIR-Green)/(NIR+Green)')``."""
    preset_lower = {k.lower(): (k, v) for k, v in reflmod.INDEX_PRESETS.items()}
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in specs:
        tok = str(raw).strip()
        if not tok:
            continue
        if "=" in tok:
            name, expr = tok.split("=", 1)
            name, expr = name.strip(), expr.strip()
            if name and expr and name.lower() not in seen:
                seen.add(name.lower())
                out.append((name, expr))
        elif tok.lower() in preset_lower:
            name, expr = preset_lower[tok.lower()]
            if name.lower() not in seen:
                seen.add(name.lower())
                out.append((name, expr))
        else:
            raise OrthoError(
                f"Unknown spectral index {tok!r}. Use a preset ({', '.join(reflmod.INDEX_PRESETS)}) "
                "or 'Name=formula'."
            )
    return out


def assemble_multispectral_captures(
    ori: mmvii_ori.MMVIIOrientation,
    images: list[ImageInfo],
    root: Path,
    *,
    extrinsics: list[rigmod.SlaveExtrinsics] | None = None,
    use_reflectance: bool = False,
    reflectance_dir: Path | None = None,
) -> tuple[list[MultiBandCapture], list[str], str, list[str], bool]:
    """Assemble synchronized multi-band rig captures with exact or extrapolated slave poses.

    Returns ``(captures, band_order, master_band, notes, reflectance_used)``.
    """
    root = Path(root)
    notes: list[str] = []
    raw_caps = bandsmod.group_captures(images)
    if not raw_caps:
        raise OrthoError("No images available to group into multispectral captures")

    all_bands = sorted({b for bmap in raw_caps.values() for b in bmap}, key=bandsmod.band_sort_key)
    non_rgb = [b for b in all_bands if b != "RGB"]
    # On rigs like DJI Mavic 3M (Green/Red/RedEdge/NIR + RGB), build the multi-band stack
    # from the narrow-band multispectral sensors so every band is 1-channel radiometric data.
    band_order = non_rgb if len(non_rgb) >= 2 else all_bands
    if len(band_order) < 2:
        raise OrthoError(f"Multispectral orthomosaic needs at least 2 spectral bands (found {band_order})")

    poses_by_name = ori.pose_by_image()

    # Choose master band: band with the most poses in ori (ties broken by canonical order)
    pose_counts = {
        b: sum(
            1 for bmap in raw_caps.values()
            if b in bmap and Path(bmap[b].path).name in poses_by_name
        )
        for b in band_order
    }
    master_band = max(band_order, key=lambda b: (pose_counts[b], -band_order.index(b)))
    if pose_counts[master_band] == 0:
        raise OrthoError(f"No poses in MMVII orientation '{ori.name}' match any project multispectral image")

    # Gather rig extrinsics: caller-supplied first, supplemented by auto-estimation from ori
    ext_by_slave: dict[str, rigmod.SlaveExtrinsics] = {}
    for ext in extrinsics or []:
        if ext.master_band == master_band:
            ext_by_slave[ext.slave_band] = ext
    if len(ext_by_slave) < len(band_order) - 1:
        for est in rigmod.estimate_rig_extrinsics(raw_caps, ori, master_band):
            ext_by_slave.setdefault(est.slave_band, est)

    # Infer a default calibration per band from posed images of that band (fallback to master)
    band_cal: dict[str, lensmod.Calibration] = {}
    for b in band_order:
        for bmap in raw_caps.values():
            im = bmap.get(b)
            if im is None:
                continue
            pose = poses_by_name.get(Path(im.path).name)
            if pose is not None:
                cal = ori.calibration_for(pose)
                if cal is not None:
                    band_cal[b] = cal
                    break
        if b not in band_cal:
            # Try matching calibration key containing band name (e.g. "Calib_NIR")
            for cname, cal in ori.calibrations.items():
                if b.lower() in cname.lower():
                    band_cal[b] = cal
                    break
    master_fallback_cal = band_cal.get(master_band) or (
        next(iter(ori.calibrations.values())) if ori.calibrations else None
    )
    if master_fallback_cal is None:
        raise OrthoError(f"No camera calibrations found in {ori.folder}")

    def _resolve_img(im: ImageInfo, band: str) -> tuple[Path, bool]:
        raw_p = Path(im.path)
        full = raw_p if raw_p.is_absolute() else (root / raw_p)
        if use_reflectance:
            refl_p = resolve_reflectance_path(full, band, root, reflectance_dir=reflectance_dir)
            if refl_p is not None:
                return refl_p, True
        return full, False

    captures: list[MultiBandCapture] = []
    n_extrap = 0
    n_refl = 0
    n_total_band_imgs = 0
    skipped_incomplete = 0

    for cap_id, bmap in raw_caps.items():
        if not all(b in bmap for b in band_order):
            skipped_incomplete += 1
            continue
        m_im = bmap[master_band]
        m_pose = poses_by_name.get(Path(m_im.path).name)
        if m_pose is None:
            continue
        m_cal = ori.calibration_for(m_pose) or band_cal.get(master_band) or master_fallback_cal
        m_path, m_is_refl = _resolve_img(m_im, master_band)
        if not m_path.is_file():
            continue
        m_cam = PosedCamera(m_pose.image_key, m_path, m_pose.center, m_pose.rot, m_cal, rot_frame="world")

        band_cams: dict[str, PosedCamera] = {master_band: m_cam}
        n_total_band_imgs += 1
        if m_is_refl:
            n_refl += 1

        ok_cap = True
        for b in band_order:
            if b == master_band:
                continue
            s_im = bmap[b]
            s_path, s_is_refl = _resolve_img(s_im, b)
            if not s_path.is_file():
                ok_cap = False
                break
            s_pose = poses_by_name.get(Path(s_im.path).name)
            if s_pose is not None:
                s_cal = ori.calibration_for(s_pose) or band_cal.get(b) or master_fallback_cal
                s_cam = PosedCamera(s_pose.image_key, s_path, s_pose.center, s_pose.rot, s_cal, rot_frame="world")
            elif b in ext_by_slave:
                s_center, s_rot = rigmod.slave_pose_from_master(m_pose.center, m_pose.rot, ext_by_slave[b])
                s_cal = band_cal.get(b) or master_fallback_cal
                s_cam = PosedCamera(Path(s_im.path).name, s_path, s_center, s_rot, s_cal, rot_frame="world")
                n_extrap += 1
            else:
                # Zero-offset rigid fallback (same pose as master) with explicit warning note
                s_cal = band_cal.get(b) or master_fallback_cal
                s_cam = PosedCamera(Path(s_im.path).name, s_path, m_pose.center, m_pose.rot, s_cal, rot_frame="world")
                n_extrap += 1
            band_cams[b] = s_cam
            n_total_band_imgs += 1
            if s_is_refl:
                n_refl += 1

        if ok_cap:
            captures.append(MultiBandCapture(cap_id, master_band, m_cam, band_cams))

    if not captures:
        raise OrthoError(
            f"No complete multispectral captures found with all bands ({', '.join(band_order)}) "
            f"and poses in '{ori.name}'"
        )
    if skipped_incomplete:
        notes.append(f"Skipped {skipped_incomplete} incomplete capture(s) missing one or more bands")
    if n_extrap:
        notes.append(f"Computed {n_extrap} slave camera pose(s) via rigid rig lever-arm/boresight transform")
    refl_used = bool(use_reflectance and n_refl > 0)
    if use_reflectance:
        if n_refl == n_total_band_imgs:
            notes.append(f"Using calibrated 16-bit reflectance images ({n_refl}/{n_total_band_imgs})")
        elif n_refl > 0:
            notes.append(f"Partially using calibrated reflectance images ({n_refl}/{n_total_band_imgs}); missing bands fell back to raw")
        else:
            notes.append("Calibrated reflectance requested, but no matching *_refl.tif files were found — using raw bands")
    return captures, band_order, master_band, notes, refl_used


def orthorectify_multispectral(
    ori_dir: Path,
    root: Path,
    crs: CRS,
    images: list[ImageInfo],
    settings: OrthoSettings | None = None,
    *,
    extrinsics: list[rigmod.SlaveExtrinsics] | None = None,
    on_log=None,
    cancelled=None,
) -> ms.ProductsResult:
    """Orthorectify ALL bands of a multispectral rig onto shared master-band seamlines.

    Every ground cell ``(X, Y, Z)`` chooses one capture ``k`` via the master band (nearest-nadir
    + optional DEM occlusion check + optional Draw Patch overrides). Each spectral band ``b``
    then independently projects ``(X, Y, Z)`` through capture ``k``'s band-``b`` camera pose and
    lens calibration so physical lever-arm parallax and per-lens distortion are eliminated and
    all bands share exact capture seamlines.

    Writes ``ortho_ms_<slug>.tif`` (``N_bands`` + alpha), preview, ``source_ms_<slug>.tif``,
    ``seams_ms_<slug>.csv``, plus any requested spectral index GeoTIFFs (``NDVI``, ``NDRE``,
    ``GNDVI``, ``SAVI``, or custom band-math formulas) into ``<ori_dir>/Studio-Ortho/``.
    """
    t0 = time.time()
    s = settings or OrthoSettings(multispectral=True)
    log = on_log or (lambda line: None)
    ori_dir = Path(ori_dir)
    root = Path(root)
    ori = mmvii_ori.read_orientation(ori_dir)

    captures, band_order, master_band, notes, refl_used = assemble_multispectral_captures(
        ori, images, root, extrinsics=extrinsics,
        use_reflectance=s.use_reflectance, reflectance_dir=s.reflectance_dir,
    )
    for n in notes:
        log(n)

    index_specs = parse_spectral_index_specs(s.spectral_indices)
    hcrs = horizontal(crs)

    if s.dem is not None:
        dem = geodata.read_geotiff(Path(s.dem), geodata.DEM_NODATA, max_pixels=DEM_MAX_PIXELS)
        if dem.epsg and hcrs.to_epsg() and dem.epsg != hcrs.to_epsg():
            raise OrthoError(f"The DEM is in EPSG:{dem.epsg}, the project in EPSG:{hcrs.to_epsg()}: reproject first")
        if not np.isfinite(dem.data).any():
            raise OrthoError(f"{s.dem} has no valid elevations")
        height = lambda x, y: dem.sample(x, y) + s.height_offset  # noqa: E731
        ground = float(np.nanmedian(dem.data)) + s.height_offset
    else:
        dem = None
        ground = s.height
        height = lambda x, y: np.full_like(x, ground, dtype=float)  # noqa: E731

    master_cams = [c.master_cam for c in captures]
    for cap in captures:
        for cam in cap.band_cams.values():
            cam.prepare(None)
    for cam in master_cams:
        cam.footprint(ground)

    res_out = s.resolution or suggest_resolution(master_cams, ground)
    xs0 = min(c.bbox[0] for c in master_cams)
    xs1 = max(c.bbox[1] for c in master_cams)
    ys0 = min(c.bbox[2] for c in master_cams)
    ys1 = max(c.bbox[3] for c in master_cams)
    if dem is not None:
        l, r_, b_, t_ = dem.extent
        xs0, xs1, ys0, ys1 = max(xs0, l), min(xs1, r_), max(ys0, b_), min(ys1, t_)
    if xs0 >= xs1 or ys0 >= ys1:
        raise OrthoError("The cameras' footprints do not overlap the DEM")

    left = float(np.floor(xs0 / res_out) * res_out)
    top = float(np.ceil(ys1 / res_out) * res_out)
    cols = max(1, int(np.ceil((xs1 - left) / res_out)))
    rows = max(1, int(np.ceil((top - ys0) / res_out)))
    n_bands = len(band_order)
    if rows * cols * n_bands > MAX_CELLS * 2:
        raise OrthoError(f"Multispectral ortho grid is {cols} × {rows} × {n_bands} — choose a larger pixel size")

    # Determine output dtype from the first capture's first band
    sample_img = read_image(captures[0].band_cams[band_order[0]].path)
    dtype = sample_img.dtype
    use_occ = bool(s.occlusion_check and dem is not None)

    log(
        f"Multispectral ortho ({len(captures)} captures, bands={', '.join(band_order)}, master={master_band}): "
        f"{cols} × {rows} at {res_out:g} ({s.resampling.lower()}"
        f"{', occlusion' if use_occ else ''}{', color-balanced' if s.color_balance else ''}"
        f"{', reflectance' if refl_used else ''})"
    )

    # 1. Shared capture seamline assignment on the master band
    source = np.zeros((rows, cols), dtype=np.uint16)
    cx = np.array([c.centre[0] for c in master_cams], dtype=np.float64)
    cy = np.array([c.centre[1] for c in master_cams], dtype=np.float64)
    cam_by_name = {c.name: idx for idx, c in enumerate(master_cams)}

    for r0 in range(0, rows, TILE):
        if cancelled and cancelled.is_set():
            raise OrthoError("Cancelled")
        r1 = min(r0 + TILE, rows)
        ys = top - (np.arange(r0, r1) + 0.5) * res_out
        for c0 in range(0, cols, TILE):
            c1 = min(c0 + TILE, cols)
            xs = left + (np.arange(c0, c1) + 0.5) * res_out
            gx, gy = np.meshgrid(xs, ys)
            gx_f, gy_f = gx.ravel(), gy.ravel()
            gz_f = height(gx_f, gy_f)
            ok_z = np.isfinite(gz_f)
            if not ok_z.any():
                continue
            cand_idxs = [
                k for k, cam in enumerate(master_cams)
                if cam.bbox[1] >= xs[0] and cam.bbox[0] <= xs[-1] and cam.bbox[3] >= ys[-1] and cam.bbox[2] <= ys[0]
            ]
            if not cand_idxs:
                continue
            best_d2 = np.full(gx_f.shape, np.inf, dtype=np.float64)
            best_id = np.zeros(gx_f.shape, dtype=np.uint16)
            for k in cand_idxs:
                cam = master_cams[k]
                d2 = (gx_f - cx[k]) ** 2 + (gy_f - cy[k]) ** 2
                need = ok_z & (d2 < best_d2)
                if not need.any():
                    continue
                sel = np.flatnonzero(need)
                u, v = cam.to_pixels_world(gx_f[sel], gy_f[sel], gz_f[sel], None)
                inside = (u >= 0.0) & (u < cam.cal.width) & (v >= 0.0) & (v < cam.cal.height)
                if not inside.any():
                    continue
                hit = sel[inside]
                if use_occ and dem is not None:
                    vis = ray_visible_over_dem(
                        dem, s.height_offset, gx_f[hit], gy_f[hit], gz_f[hit], cam.centre,
                        n_steps=s.occlusion_steps, tol=s.occlusion_tol,
                    )
                    hit = hit[vis]
                    if hit.size == 0:
                        continue
                best_d2[hit] = d2[hit]
                best_id[hit] = k + 1

            for pt in s.patches:
                k_patch = cam_by_name.get(pt.camera_name)
                if k_patch is None:
                    continue
                in_p = ok_z & point_in_polygon(gx_f, gy_f, pt.polygon)
                if not in_p.any():
                    continue
                sel = np.flatnonzero(in_p)
                cam = master_cams[k_patch]
                u, v = cam.to_pixels_world(gx_f[sel], gy_f[sel], gz_f[sel], None)
                inside = (u >= 0.0) & (u < cam.cal.width) & (v >= 0.0) & (v < cam.cal.height)
                if inside.any():
                    best_id[sel[inside]] = k_patch + 1

            source[r0:r1, c0:c1] = best_id.reshape(r1 - r0, c1 - c0)

    # 2. Resample every spectral band independently using each band's own pose & calibration
    ortho = np.zeros((rows, cols, n_bands), dtype=dtype)
    band_valid = np.zeros((rows, cols, n_bands), dtype=bool)
    all_gains: dict[str, list[float]] = {}

    # Pre-group pixel coordinates per winning capture once across all bands
    used_captures = [int(cid) - 1 for cid in np.unique(source) if cid > 0]
    cap_pixels: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in used_captures:
        rr, cc = np.nonzero(source == (k + 1))
        px = left + (cc + 0.5) * res_out
        py = top - (rr + 0.5) * res_out
        pz = height(px, py)
        cap_pixels[k] = (rr, cc, px, py, pz)

    def _read_single_band(path: Path) -> np.ndarray:
        arr = read_image(path)
        if arr.shape[2] == 1:
            return arr
        return arr[:, :, :1]

    for bi, band in enumerate(band_order):
        if cancelled and cancelled.is_set():
            raise OrthoError("Cancelled")
        band_cams_list = [cap.band_cams[band] for cap in captures]
        gains_b: np.ndarray | None = None
        if s.color_balance and len(used_captures) >= 2:
            img_cache: dict[int, np.ndarray] = {}

            def _get_b(idx: int) -> np.ndarray:
                if idx not in img_cache:
                    img_cache[idx] = _read_single_band(band_cams_list[idx].path)
                return img_cache[idx]

            gains_b = estimate_color_gains(
                band_cams_list, None, height, _get_b, source, left, top, res_out, 1,
            )[:, 0]
            all_gains[band] = [round(float(g), 5) for g in gains_b]

        for k in used_captures:
            rr, cc, px, py, pz = cap_pixels[k]
            bcam = captures[k].band_cams[band]
            u, v = bcam.to_pixels_world(px, py, pz, None)
            inside = (u >= 0.0) & (u < bcam.cal.width) & (v >= 0.0) & (v < bcam.cal.height)
            if not inside.any():
                continue
            img_b = _read_single_band(bcam.path)
            vals = resample(img_b, u[inside], v[inside], s.resampling)[:, 0]
            if gains_b is not None:
                vals = vals * float(gains_b[k])
            ortho[rr[inside], cc[inside], bi] = _to_dtype(vals[:, None], dtype)[:, 0]
            band_valid[rr[inside], cc[inside], bi] = True

    covered = band_valid.all(axis=2)
    source_eff = np.where(covered, source, np.uint16(0))

    # 3. Seamline mismatch on master band
    m_cache: dict[int, np.ndarray] = {}

    def _m_img(idx: int) -> np.ndarray:
        if idx not in m_cache:
            m_cache[idx] = _read_single_band(master_cams[idx].path)
        return m_cache[idx]

    seams = seam_mismatch(master_cams, None, height, _m_img, source_eff, left, top, res_out)
    out = studio_dir(ori_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = f"ms_{_slug(s.dem_label)}"
    with open(out / f"seams_{slug}.csv", "w", encoding="utf-8") as f:
        f.write("x,y,image_a,image_b,dx,dy,mismatch,ncc\n")
        for m in seams:
            f.write(
                f"{m.x:.3f},{m.y:.3f},{master_cams[m.a].name},{master_cams[m.b].name},"
                f"{m.dx:.4f},{m.dy:.4f},{m.mismatch:.4f},{m.ncc:.3f}\n"
            )
    sm = np.array([m.mismatch for m in seams])
    seam_info = {
        "points": len(seams),
        "median": float(np.median(sm)) if len(sm) else None,
        "rms": float(np.sqrt(np.mean(sm ** 2))) if len(sm) else None,
        "p95": float(np.percentile(sm, 95)) if len(sm) else None,
        "max": float(sm.max()) if len(sm) else None,
        "search_limit": 6 * res_out,
    }

    extent = (left, left + cols * res_out, top - rows * res_out, top)
    epsg = hcrs.to_epsg()
    vert = next((c.to_epsg() for c in crs.sub_crs_list if c.is_vertical), None) if crs.is_compound else None

    geodata.write_geotiff(out / f"ortho_{slug}.tif", ortho, extent, epsg, vert, alpha=covered)
    step = max(1, int(np.ceil(max(rows, cols) / PREVIEW_SIZE)))
    pv, pa = ortho[::step, ::step], covered[::step, ::step]
    pv_ext = (left, left + pv.shape[1] * step * res_out, top - pv.shape[0] * step * res_out, top)
    geodata.write_geotiff(out / f"ortho_{slug}_preview.tif", pv, pv_ext, epsg, vert, alpha=pa)
    geodata.write_geotiff(out / f"source_{slug}.tif", source_eff, extent, epsg, vert)
    geodata.write_geotiff(out / f"source_{slug}_preview.tif", source_eff[::step, ::step], pv_ext, epsg, vert)

    used_ids = np.unique(source_eff[covered]) - 1
    ortho_product = {
        "name": f"Studio multispectral ortho on {s.dem_label}",
        "kind": "ortho",
        "files": {
            "tif": f"ortho_{slug}.tif",
            "preview": f"ortho_{slug}_preview.tif",
            "source": f"source_{slug}.tif",
            "source_preview": f"source_{slug}_preview.tif",
            "seams": f"seams_{slug}.csv",
        },
        "info": {
            "resolution": res_out,
            "width": cols,
            "height": rows,
            "bands": band_order,
            "master_band": master_band,
            "multispectral": True,
            "reflectance_calibrated": refl_used,
            "reflectance_scale": reflmod.REFLECTANCE_U16_SCALE if refl_used else None,
            "left": extent[0],
            "right": extent[1],
            "bottom": extent[2],
            "top": extent[3],
            "dem": str(s.dem) if s.dem else None,
            "dem_label": s.dem_label,
            "plane_height": None if s.dem else s.height,
            "height_offset": s.height_offset,
            "resampling": s.resampling,
            "occlusion_check": use_occ,
            "color_balance": bool(s.color_balance),
            "color_gains_by_band": all_gains if all_gains else None,
            "patches": [pt.to_dict() for pt in s.patches],
            "seamlines": "shared master nearest nadir" + (" + occlusion" if use_occ else ""),
            "images_used": int(len(used_ids)),
            "coverage": float(covered.mean()),
            "seam_mismatch": seam_info,
            "sources": [master_cams[k].name for k in range(len(master_cams))],
            "notes": notes,
        },
    }

    # 4. Compute requested spectral indices (NDVI, NDRE, GNDVI, SAVI, custom band math)
    new_products: list[dict] = [ortho_product]
    if index_specs:
        scale = float(reflmod.REFLECTANCE_U16_SCALE) if (refl_used and dtype == np.uint16) else 1.0
        band_arrays = {
            b: np.where(covered, ortho[:, :, bi].astype(np.float32) / scale, np.nan)
            for bi, b in enumerate(band_order)
        }
        for idx_name, formula in index_specs:
            try:
                idx_arr = reflmod.evaluate_band_math(formula, band_arrays).astype(np.float32)
            except KeyError as e:
                log(f"Skipping spectral index {idx_name}: missing band {e}")
                continue
            idx_arr = np.where(covered & np.isfinite(idx_arr), idx_arr, np.nan).astype(np.float32)
            idx_slug = _slug(idx_name)
            idx_tif = f"index_{idx_slug}_{slug}.tif"
            idx_prev = f"index_{idx_slug}_{slug}_preview.tif"
            geodata.write_geotiff(out / idx_tif, idx_arr, extent, epsg, vert)
            geodata.write_geotiff(out / idx_prev, idx_arr[::step, ::step], pv_ext, epsg, vert)
            valid_idx = idx_arr[np.isfinite(idx_arr)]
            new_products.append({
                "name": f"{idx_name} on {s.dem_label}",
                "kind": "index",
                "files": {"tif": idx_tif, "preview": idx_prev},
                "info": {
                    "index_name": idx_name,
                    "formula": formula,
                    "resolution": res_out,
                    "width": cols,
                    "height": rows,
                    "reflectance_calibrated": refl_used,
                    "min": float(valid_idx.min()) if valid_idx.size else None,
                    "max": float(valid_idx.max()) if valid_idx.size else None,
                    "mean": float(valid_idx.mean()) if valid_idx.size else None,
                },
            })
            log(f"Computed spectral index {idx_name} ({formula}) → {out / idx_tif}")

    result_path = out / ms.RESULT
    try:
        old = json.loads(result_path.read_text(encoding="utf-8")).get("products", []) if result_path.is_file() else []
    except ValueError:
        old = []
    new_names = {p["name"] for p in new_products}
    info = {
        "ok": True,
        "studio": True,
        "label": f"MMVII {ori.name}",
        "crs_name": crs.name,
        "total_s": round(time.time() - t0, 1),
        "warnings": [],
        "products": [p for p in old if p.get("name") not in new_names] + new_products,
    }
    result_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(
        f"Multispectral ortho ({', '.join(band_order)}): {cols} × {rows} at {res_out:g}, "
        f"{100 * covered.mean():.0f}% covered → {out / ortho_product['files']['tif']}"
    )
    return read_studio(ori_dir)


# ---------------- planar / vertical-facade orthomosaic projection (Phase 8B) ----------------

@dataclass(frozen=True)
class OrthoPlane:
    """Orthonormal 3D projection plane for building-facade and arbitrary planar orthomosaics.

    Defines a right-handed local frame ``(u_axis, v_axis, normal)`` rooted at ``origin``:
      - ``u_axis``: horizontal right along the facade (+X in output ortho)
      - ``v_axis``: vertical up along the facade (+Y in output ortho; image row 0 is top)
      - ``normal``: ``u_axis × v_axis`` pointing outward toward the cameras (+depth)
    """
    name: str
    origin: tuple[float, float, float]
    u_axis: tuple[float, float, float]
    v_axis: tuple[float, float, float]
    normal: tuple[float, float, float]

    def basis_matrix(self) -> np.ndarray:
        """3×3 orthogonal matrix ``Q`` whose rows are ``[u_axis; v_axis; normal]``."""
        return np.vstack([self.u_axis, self.v_axis, self.normal]).astype(np.float64)

    def world_to_plane(self, pts_xyz: np.ndarray) -> np.ndarray:
        """Map ``(N, 3)`` or ``(3,)`` world points into ``(u, v, depth)`` plane coordinates."""
        pts = np.asarray(pts_xyz, dtype=np.float64)
        o = np.asarray(self.origin, dtype=np.float64)
        Q = self.basis_matrix()
        if pts.ndim == 1:
            return Q @ (pts - o)
        return (pts - o) @ Q.T

    def plane_to_world(self, u: np.ndarray | float, v: np.ndarray | float, d: np.ndarray | float = 0.0) -> np.ndarray:
        """Map plane coordinates ``(u, v, d)`` back into 3D world coordinates."""
        o = np.asarray(self.origin, dtype=np.float64)
        Q = self.basis_matrix()
        if np.ndim(u) == 0 and np.ndim(v) == 0 and np.ndim(d) == 0:
            return o + Q.T @ np.array([float(u), float(v), float(d)], dtype=np.float64)
        uvd = np.column_stack([np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64),
                               np.broadcast_to(np.asarray(d, dtype=np.float64), np.shape(u))])
        return o + uvd @ Q

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "origin": list(self.origin),
            "u_axis": list(self.u_axis),
            "v_axis": list(self.v_axis),
            "normal": list(self.normal),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OrthoPlane":
        return cls(
            name=str(d.get("name", "Custom")),
            origin=tuple(float(x) for x in d["origin"][:3]),
            u_axis=tuple(float(x) for x in d["u_axis"][:3]),
            v_axis=tuple(float(x) for x in d["v_axis"][:3]),
            normal=tuple(float(x) for x in d["normal"][:3]),
        )


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise OrthoError("Degenerate plane axes (collinear or coincident points)")
    return v / n


def plane_from_three_points(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    *,
    name: str = "Custom 3-Point",
    camera_centers: np.ndarray | None = None,
) -> OrthoPlane:
    """Build an orthonormal :class:`OrthoPlane` from 3 non-collinear world points (Metashape Markers mode).

    ``p0 -> p1`` sets horizontal ``+u`` (Right); ``p0 -> p2`` defines the plane and ``+v`` (Up),
    orthogonalized via Gram-Schmidt; ``normal = u × v`` is flipped (with ``u``) if needed so
    cameras lie on the ``+normal`` side.
    """
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    c = np.asarray(p2, dtype=np.float64)
    u = _unit(b - a)
    v_raw = (c - a) - np.dot(c - a, u) * u
    v = _unit(v_raw)
    n = _unit(np.cross(u, v))
    if camera_centers is not None and len(camera_centers):
        mean_c = np.asarray(camera_centers, dtype=np.float64).mean(axis=0)
        if float(np.dot(mean_c - a, n)) < 0.0:
            # Flip normal & u so camera sits on +n while +v stays upright
            n = -n
            u = -u
    return OrthoPlane(
        name=name,
        origin=(float(a[0]), float(a[1]), float(a[2])),
        u_axis=(float(u[0]), float(u[1]), float(u[2])),
        v_axis=(float(v[0]), float(v[1]), float(v[2])),
        normal=(float(n[0]), float(n[1]), float(n[2])),
    )


def plane_from_preset(
    preset: str,
    cams: list[PosedCamera],
    *,
    points_xyz: np.ndarray | None = None,
) -> OrthoPlane:
    """Construct an :class:`OrthoPlane` from a named preset (``front_xz``, ``back_xz``,
    ``right_yz``, ``left_yz``, ``top_xy``, or ``best_fit``)."""
    key = (preset or "top_xy").strip().lower()
    cam_centers = np.array([c.centre for c in cams], dtype=np.float64) if cams else np.zeros((1, 3))
    cam_mean = cam_centers.mean(axis=0)

    if points_xyz is not None and len(points_xyz) >= 3:
        pts = np.asarray(points_xyz, dtype=np.float64)
        origin = pts.mean(axis=0)
    else:
        pts = None
        # Place reference plane ahead of the camera centroid along the mean viewing ray
        if cams:
            mean_view = np.mean([c.rot[:, 2] for c in cams], axis=0)
            vnorm = float(np.linalg.norm(mean_view))
            view_dir = mean_view / vnorm if vnorm > 1e-6 else np.array([0.0, 0.0, -1.0])
            # Estimate standoff distance from camera baseline spread (or default 10 m)
            spread = float(np.linalg.norm(cam_centers.max(axis=0) - cam_centers.min(axis=0)))
            standoff = max(spread * 0.8, 5.0)
            origin = cam_mean + view_dir * standoff
        else:
            origin = np.zeros(3, dtype=np.float64)

    if key in ("top_xy", "xy"):
        u, v, n = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        label = "Top XY"
    elif key in ("front_xz", "xz"):
        u, v, n = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
        label = "Front XZ"
    elif key == "back_xz":
        u, v, n = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])
        label = "Back XZ"
    elif key in ("right_yz", "yz"):
        u, v, n = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        label = "Side YZ"
    elif key == "left_yz":
        u, v, n = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])
        label = "Side YZ flipped"
    elif key == "best_fit":
        label = "Best-Fit Facade"
        if pts is not None and len(pts) >= 3:
            # SVD plane fit: smallest singular vector is the surface normal
            centered = pts - origin
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            n = _unit(vh[-1])
            if float(np.dot(cam_mean - origin, n)) < 0.0:
                n = -n
        elif cams:
            mean_view = np.mean([c.rot[:, 2] for c in cams], axis=0)
            n = _unit(-mean_view)
        else:
            n = np.array([0.0, -1.0, 0.0])
        # Keep +v aligned as closely as possible with world +Z (skyward) so facades render upright
        up_ref = np.array([0.0, 0.0, 1.0]) if abs(float(n[2])) < 0.92 else np.array([0.0, 1.0, 0.0])
        u = _unit(np.cross(up_ref, n))
        v = _unit(np.cross(n, u))
    else:
        raise OrthoError(f"Unknown projection plane preset {preset!r}")

    # Ensure cameras sit on the +normal side of the plane for axis-aligned presets too
    if key in ("xz", "yz") and float(np.dot(cam_mean - origin, n)) < 0.0:
        n = -n
        u = -u

    return OrthoPlane(
        name=label,
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        u_axis=(float(u[0]), float(u[1]), float(u[2])),
        v_axis=(float(v[0]), float(v[1]), float(v[2])),
        normal=(float(n[0]), float(n[1]), float(n[2])),
    )


def rasterize_facade_depth(
    pts_xyz: np.ndarray,
    plane: OrthoPlane,
    out_tif: Path,
    resolution: float,
    *,
    fill_holes: bool = True,
) -> Path:
    """Project a 3D point cloud onto ``plane`` and write a facade depth GeoTIFF ``d(u, v)``.

    Takes the maximum signed depth ``d`` per cell (surface closest to the cameras), enabling
    relief-corrected building-facade orthorectification and True-Ortho occlusion checking.
    """
    from . import dense as densemod

    uvd = plane.world_to_plane(pts_xyz)
    if len(uvd) == 0:
        raise OrthoError("Point cloud is empty — cannot build facade depth map")
    res = max(float(resolution), 1e-4)
    umin, umax = float(uvd[:, 0].min()), float(uvd[:, 0].max())
    vmin, vmax = float(uvd[:, 1].min()), float(uvd[:, 1].max())
    left = float(np.floor(umin / res) * res)
    top = float(np.ceil(vmax / res) * res)
    cols = max(2, int(np.ceil((umax - left) / res)))
    rows = max(2, int(np.ceil((top - vmin) / res)))
    if rows * cols > MAX_CELLS:
        raise OrthoError(f"Facade depth grid is {cols} × {rows} — increase pixel size")

    ci = np.clip(np.floor((uvd[:, 0] - left) / res).astype(np.int32), 0, cols - 1)
    ri = np.clip(np.floor((top - uvd[:, 1]) / res).astype(np.int32), 0, rows - 1)
    flat = ri * cols + ci

    grid = np.full(rows * cols, -np.inf, dtype=np.float64)
    np.maximum.at(grid, flat, uvd[:, 2])
    grid[~np.isfinite(grid)] = np.nan
    arr = grid.reshape(rows, cols).astype(np.float32)
    if fill_holes and np.isnan(arr).any():
        arr = densemod._fill_grid_nan(arr, max_passes=24)

    extent = (left, left + cols * res, top - rows * res, top)
    out_tif = Path(out_tif)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    geodata.write_geotiff(out_tif, arr, extent, epsg=None)
    return out_tif


def _transform_camera_to_plane(cam: PosedCamera, plane: OrthoPlane) -> PosedCamera:
    """Rigidly transform a world-frame ``PosedCamera`` into ``plane``'s orthonormal ``(u, v, n)`` frame.

    Because ``Q = [u; v; n]`` is orthogonal (``Q^T Q = I``), the pinhole projection
    ``R_p^T (P_p - C_p) == R_w^T (P_w - C_w)`` is an exact algebraic identity.
    """
    Q = plane.basis_matrix()
    c_p = plane.world_to_plane(np.asarray(cam.centre, dtype=np.float64))
    r_p = Q @ np.asarray(cam.rot, dtype=np.float64)
    return PosedCamera(
        name=cam.name,
        path=cam.path,
        centre=(float(c_p[0]), float(c_p[1]), float(c_p[2])),
        rot=r_p,
        cal=cam.cal,
        rot_frame="world",
    )


def orthorectify_planar(
    ori_dir: Path,
    root: Path,
    crs: CRS,
    plane: OrthoPlane | str = "best_fit",
    settings: OrthoSettings | None = None,
    *,
    cloud_ply: Path | None = None,
    image_paths: list[str] | None = None,
    on_log=None,
    cancelled=None,
) -> ms.ProductsResult:
    """Orthorectify terrestrial/oblique MMVII cameras onto an arbitrary 3D facade plane.

    Supports axis-aligned planes (``'front_xz'``, ``'back_xz'``, ``'right_yz'``, ``'left_yz'``),
    SVD ``'best_fit'`` facade planes, or custom 3-point :class:`OrthoPlane` instances. When
    ``cloud_ply`` is supplied, projects the 3D cloud into a facade depth map so protruding
    architectural relief (balconies, columns, recesses) is true-orthorectified with optional
    ray-visibility occlusion checking.
    """
    from .project import LOCAL_METRIC_CRS

    s = settings or OrthoSettings()
    log = on_log or (lambda line: None)
    ori_dir = Path(ori_dir)
    root = Path(root)
    ori = mmvii_ori.read_orientation(ori_dir)
    world_cams, notes = cameras_from_mmvii(ori, root, image_paths=image_paths)
    if not world_cams:
        raise OrthoError(f"No usable cameras in {ori_dir}")

    pts_xyz: np.ndarray | None = None
    ply_p = cloud_ply or s.cloud_ply
    if ply_p is not None and Path(ply_p).is_file():
        pc = geodata.read_ply(Path(ply_p))
        pts_xyz = pc.xyz

    ortho_plane = (
        plane if isinstance(plane, OrthoPlane)
        else plane_from_preset(str(plane), world_cams, points_xyz=pts_xyz)
    )
    plane_cams = [_transform_camera_to_plane(c, ortho_plane) for c in world_cams]
    # Keep only cameras on the +normal side of the facade plane
    front_cams = [c for c in plane_cams if c.centre[2] > 1e-3]
    if not front_cams:
        raise OrthoError(f"No cameras lie in front (+normal side) of projection plane '{ortho_plane.name}'")

    label = s.dem_label if (s.dem_label and s.dem_label != "DEM") else f"planar_{_slug(ortho_plane.name)}"
    slug = _slug(label)
    out_dir = studio_dir(ori_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    facade_dem: Path | None = None
    if pts_xyz is not None and len(pts_xyz) >= 3:
        res_depth = s.resolution or suggest_resolution(front_cams, 0.0)
        facade_dem = rasterize_facade_depth(
            pts_xyz, ortho_plane, out_dir / f"facade_depth_{slug}.tif", res_depth,
        )
        log(f"Rasterized facade relief depth map ({ortho_plane.name}) → {facade_dem.name}")

    planar_settings = OrthoSettings(
        dem=facade_dem,
        dem_label=label,
        height=0.0 if facade_dem is not None else float(s.height),
        height_offset=float(s.height_offset) if facade_dem is not None else 0.0,
        resolution=float(s.resolution),
        resampling=s.resampling,
        occlusion_check=bool(s.occlusion_check and facade_dem is not None),
        occlusion_steps=s.occlusion_steps,
        occlusion_tol=s.occlusion_tol,
        color_balance=s.color_balance,
        patches=list(s.patches),
        projection_plane="top_xy",
    )

    log(f"Planar facade ortho ({ortho_plane.name}): {len(front_cams)} camera(s), origin={tuple(round(x, 3) for x in ortho_plane.origin)}")
    res = _orthorectify_cameras(
        front_cams, notes, ori_dir, LOCAL_METRIC_CRS, settings=planar_settings,
        on_log=on_log, cancelled=cancelled,
        label=f"MMVII {ori.name} ({ortho_plane.name})",
        crs_name=f"Planar {ortho_plane.name} (m)",
        band_names=[],
    )

    # Persist exact 3D OrthoPlane metadata into result.json for downstream inspection
    rpath = out_dir / ms.RESULT
    if rpath.is_file():
        doc = json.loads(rpath.read_text(encoding="utf-8"))
        for pr in doc.get("products", []):
            if pr.get("kind") == "ortho" and pr.get("files", {}).get("tif") == f"ortho_{slug}.tif":
                pr.setdefault("info", {})["plane"] = ortho_plane.to_dict()
                if facade_dem is not None:
                    pr["info"]["facade_depth_tif"] = facade_dem.name
        rpath.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        return read_studio(ori_dir)
    return res


def studio_dir(align_dir: Path) -> Path:
    return Path(align_dir) / OUT_DIR


def read_studio(align_dir: Path) -> ms.ProductsResult | None:
    out = studio_dir(align_dir)
    return ms.read_products(out) if ms.has_products(out) else None


def merge_products(metashape: ms.ProductsResult | None, studio: ms.ProductsResult | None) -> ms.ProductsResult | None:
    """Metashape's products followed by Studio's orthos (their files made absolute) for one view."""
    if studio is None:
        return metashape
    extra = [ms.Product(p.name, p.kind, {r: str(studio.out_dir / f) for r, f in p.files.items()}, p.info)
             for p in studio.products]
    if metashape is None:
        return ms.ProductsResult(studio.out_dir, studio.info, extra)
    return ms.ProductsResult(metashape.out_dir, metashape.info, metashape.products + extra)
