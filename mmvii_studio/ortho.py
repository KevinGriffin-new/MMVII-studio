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
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

from . import geodata
from . import lens as lensmod
from . import metashape as ms
from . import mmvii_ori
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
    return np.where(t <= 1, (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1,
                    np.where(t < 2, a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a, 0.0))


def resample(img: np.ndarray, u: np.ndarray, v: np.ndarray, method: str) -> np.ndarray:
    """N x bands float32 values at pixel coordinates (centres at k + 0.5), edges clamped."""
    rows, cols = img.shape[:2]
    if method == RESAMPLING[0]:
        i = np.clip(np.floor(v).astype(int), 0, rows - 1)
        j = np.clip(np.floor(u).astype(int), 0, cols - 1)
        return img[i, j].astype(np.float32)
    x, y = u - 0.5, v - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    if method == RESAMPLING[1]:
        taps = [(0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)]
    else:
        wx = [_keys(fx - k) for k in (-1, 0, 1, 2)]
        wy = [_keys(fy - k) for k in (-1, 0, 1, 2)]
        taps = [(dx, dy, wx[dx + 1] * wy[dy + 1]) for dy in (-1, 0, 1, 2) for dx in (-1, 0, 1, 2)]
    out = np.zeros((len(u), img.shape[2]), np.float32)
    for dx, dy, w in taps:
        out += w * img[np.clip(y0 + dy, 0, rows - 1), np.clip(x0 + dx, 0, cols - 1)]
    return out


def _to_dtype(vals: np.ndarray, dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(vals), info.min, info.max).astype(dtype)
    return vals.astype(dtype)


# ---------------- the ortho ----------------

@dataclass
class OrthoSettings:
    dem: Path | None = None  # GeoTIFF in the project CRS; None: a level plane at `height`
    dem_label: str = "DEM"  # names the outputs: ortho_<label>.tif
    height: float = 0.0  # level plane, without a DEM
    height_offset: float = 0.0  # added to DEM heights (e.g. geoid undulation, for an orthometric DEM)
    resolution: float = 0.0  # output pixel in CRS units; 0: the images' median ground sampling distance
    resampling: str = RESAMPLING[2]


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
                       image_paths: list[str] | None = None, on_log=None, cancelled=None) -> ms.ProductsResult:
    """Orthorectify images directly from an MMVII orientation folder (``Ori-PerspCentral-*.xml``)."""
    ori = mmvii_ori.read_orientation(Path(ori_dir))
    cams, notes = cameras_from_mmvii(ori, Path(root), image_paths=image_paths)
    return _orthorectify_cameras(
        cams, notes, Path(ori_dir), crs, settings=settings, on_log=on_log, cancelled=cancelled,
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
    log(f"Ortho grid {cols} × {rows} at {res_out:g} ({s.resampling}), {len(cams)} images")

    first = read_image(cams[0].path)
    bands, dtype = first.shape[2], first.dtype
    ortho = np.zeros((rows, cols, bands), dtype)
    source = np.zeros((rows, cols), np.uint16)
    cache: dict[int, np.ndarray] = {0: first}

    def image(k: int) -> np.ndarray:
        if k not in cache:
            if len(cache) >= 12:
                cache.pop(next(iter(cache)))
            a = read_image(cams[k].path)
            if a.shape[2] != bands:
                raise OrthoError(f"{cams[k].path.name} has {a.shape[2]} bands, {cams[0].path.name} {bands}")
            cache[k] = a.astype(dtype, copy=False)
        return cache[k]

    tiles = [(r0, c0) for r0 in range(0, rows, TILE) for c0 in range(0, cols, TILE)]
    centres = np.array([c.centre[:2] for c in cams])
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
        for k, c in enumerate(cams):
            if c.bbox[0] > tb[1] or c.bbox[1] < tb[0] or c.bbox[2] > tb[3] or c.bbox[3] < tb[2]:
                continue
            u, v = c.to_pixels_world(px, py, pz, p)
            inside = (u >= 0) & (u < c.cal.width) & (v >= 0) & (v < c.cal.height)
            d = (px - centres[k, 0]) ** 2 + (py - centres[k, 1]) ** 2
            better = inside & (d < best)
            best[better], choice[better], bu[better], bv[better] = d[better], k, u[better], v[better]
        tile_out = np.zeros((len(idx), bands), dtype)
        for k in np.unique(choice[choice >= 0]):
            sel = choice == k
            tile_out[sel] = _to_dtype(resample(image(int(k)), bu[sel], bv[sel], s.resampling), dtype)
        rr, cc = np.divmod(idx, c1 - c0)
        ortho[r0 + rr, c0 + cc] = tile_out
        source[r0 + rr, c0 + cc] = choice + 1
    if len(tiles) > 1:
        log("Orthorectify 100%")

    covered = source > 0
    out = Path(out_parent) / OUT_DIR
    out.mkdir(exist_ok=True)
    slug = _slug(s.dem_label)

    def height(gx, gy):
        return dem.sample(gx, gy) + s.height_offset if dem is not None else np.full(np.shape(gx), ground)

    log("Seamline mismatch…")
    seams = seam_mismatch(cams, frames, height, image, source, left, top, res_out)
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
                        "resampling": s.resampling, "seamlines": "nearest nadir (closest camera centre)",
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
    core = slice(search, n - search)
    ta = a[core, core]
    ta = ta - ta.mean()
    na = np.sqrt((ta * ta).sum())
    if na == 0:
        return None
    scores = np.full((2 * search + 1, 2 * search + 1), -1.0)
    for i in range(-search, search + 1):
        for j in range(-search, search + 1):
            tb = b[search + i:n - search + i, search + j:n - search + j]
            tb = tb - tb.mean()
            nb = np.sqrt((tb * tb).sum())
            if nb > 0:
                scores[i + search, j + search] = float((ta * tb).sum() / (na * nb))
    i, j = np.unravel_index(np.argmax(scores), scores.shape)

    def refine(m1, c, p1):
        d = m1 - 2 * c + p1
        return 0.5 * (m1 - p1) / d if d < 0 else 0.0

    di = refine(scores[i - 1, j], scores[i, j], scores[i + 1, j]) if 0 < i < 2 * search else 0.0
    dj = refine(scores[i, j - 1], scores[i, j], scores[i, j + 1]) if 0 < j < 2 * search else 0.0
    return i - search + di, j - search + dj, float(scores[i, j])


def seam_mismatch(cams: list[PosedCamera], frames: LocalFrames | None, height, image, source: np.ndarray,
                  left: float, top: float, res: float, max_points: int = 150, patch: int = 48,
                  search: int = 6, min_ncc: float = 0.6, seed: int = 0) -> list[SeamPoint]:
    """Geometric mismatch along the seamlines: at sample points where two images meet, render
    the same ground patch from both, and find the shift that best aligns them. A shift of
    zero means features continue across the seam; ASPRS allows up to 2 * RMSE_H."""
    h = (source[:, 1:] != source[:, :-1]) & (source[:, 1:] > 0) & (source[:, :-1] > 0)  # east-west neighbours
    v = (source[1:, :] != source[:-1, :]) & (source[1:, :] > 0) & (source[:-1, :] > 0)  # north-south
    hr, hc = np.nonzero(h)
    vr, vc = np.nonzero(v)
    rr, cc = np.concatenate([hr, vr]), np.concatenate([hc, vc])
    across = np.concatenate([np.ones(len(hr), bool), np.zeros(len(vr), bool)])
    if not len(rr):
        return []
    pick = np.random.default_rng(seed).choice(len(rr), min(max_points * 3, len(rr)), replace=False)
    half = patch // 2
    off = (np.arange(patch) - half + 0.5) * res
    out = []
    for k in pick:
        r, c = int(rr[k]), int(cc[k])
        if across[k]:
            a, b = int(source[r, c]) - 1, int(source[r, c + 1]) - 1
            x0, y0 = left + (c + 1) * res, top - (r + 0.5) * res  # on the seam
        else:
            a, b = int(source[r, c]) - 1, int(source[r + 1, c]) - 1
            x0, y0 = left + (c + 0.5) * res, top - (r + 1) * res
        gx, gy = np.meshgrid(x0 + off, y0 - off)
        gz = height(gx.ravel(), gy.ravel())
        if not np.isfinite(gz).all():
            continue
        px, py = gx.ravel(), gy.ravel()
        p = frames.ecef(px, py, gz) if frames is not None else None
        grey = []
        for cam in (a, b):
            u, v = cams[cam].to_pixels_world(px, py, gz, p)
            w, hh = cams[cam].cal.width, cams[cam].cal.height
            if not ((u >= 0) & (u < w) & (v >= 0) & (v < hh)).all():
                break
            vals = resample(image(cam), u, v, RESAMPLING[1])
            grey.append(vals.mean(axis=1).reshape(patch, patch))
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
