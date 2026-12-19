"""Phase 6 2D/3D Shapes, Elevation Profiles, and Stockpile Cut/Fill Volume Measurement.

Provides:
  - Persistent per-project ``ShapeStore`` (``Studio-Shapes/shapes.json``) for Point,
    Polyline, and Polygon shapes with GeoJSON import/export and ASCII DXF R12 export.
  - ``sample_elevation_profile()`` sampling any DEM GeoTIFF along a 2D/3D polyline with
    cumulative distance, 2D/3D lengths, elevation gain/loss, and CSV export.
  - ``compute_stockpile_volume()`` computing cut, fill, net volume, 2D planar area,
    3D surface area, and perimeter inside a closed polygon against a best-fit boundary
    plane, mean boundary level, or user-specified custom elevation.
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from . import geodata
from . import ortho as orthomod

SHAPES_DIR = "Studio-Shapes"
SHAPES_FILE = "shapes.json"


@dataclass
class Shape:
    """A 2D or 3D vector shape (Metashape Shapes layer equivalent)."""
    id: str
    name: str
    kind: str  # "point" | "polyline" | "polygon"
    coords: list[tuple[float, float, float | None]]  # [(x, y, z_or_None), ...]
    layer: str = "Default"
    attributes: dict[str, object] = field(default_factory=dict)

    @property
    def xy(self) -> list[tuple[float, float]]:
        return [(float(p[0]), float(p[1])) for p in self.coords]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "coords": [[float(p[0]), float(p[1]), None if p[2] is None else float(p[2])] for p in self.coords],
            "layer": self.layer,
            "attributes": dict(self.attributes),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Shape":
        pts: list[tuple[float, float, float | None]] = []
        for p in d.get("coords", []):
            z = None if (len(p) < 3 or p[2] is None) else float(p[2])
            pts.append((float(p[0]), float(p[1]), z))
        return cls(
            id=str(d.get("id") or uuid.uuid4().hex[:8]),
            name=str(d.get("name") or "Shape"),
            kind=str(d.get("kind") or "polygon"),
            coords=pts,
            layer=str(d.get("layer") or "Default"),
            attributes=dict(d.get("attributes") or {}),
        )


def polygon_area_2d(xy: Sequence[tuple[float, float]]) -> float:
    """Shoelace planar area of a closed 2D polygon."""
    if len(xy) < 3:
        return 0.0
    xs = np.array([p[0] for p in xy], dtype=np.float64)
    ys = np.array([p[1] for p in xy], dtype=np.float64)
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def polyline_length_2d(xy: Sequence[tuple[float, float]], closed: bool = False) -> float:
    """Planar 2D length (or perimeter when ``closed=True``)."""
    if len(xy) < 2:
        return 0.0
    pts = np.asarray(xy, dtype=np.float64)
    if closed and not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0:1]])
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


class ShapeStore:
    """Persistent collection of 2D/3D shapes stored under ``<project>/Studio-Shapes/shapes.json``."""

    def __init__(self, root: Path, shapes: list[Shape] | None = None):
        self.root = Path(root)
        self.shapes: list[Shape] = list(shapes or [])

    @property
    def path(self) -> Path:
        return self.root / SHAPES_DIR / SHAPES_FILE

    @classmethod
    def load(cls, root: Path) -> "ShapeStore":
        store = cls(root)
        if store.path.is_file():
            try:
                data = json.loads(store.path.read_text(encoding="utf-8"))
                store.shapes = [Shape.from_dict(s) for s in data.get("shapes", [])]
            except (OSError, ValueError, KeyError):
                store.shapes = []
        return store

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "shapes": [s.to_dict() for s in self.shapes]}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.path

    def add(
        self,
        name: str,
        kind: str,
        coords: Sequence[tuple[float, ...]],
        *,
        layer: str = "Default",
        attributes: dict[str, object] | None = None,
    ) -> Shape:
        if kind not in ("point", "polyline", "polygon"):
            raise ValueError(f"Unsupported shape kind {kind!r}; expected point, polyline, or polygon")
        norm: list[tuple[float, float, float | None]] = []
        for p in coords:
            z = None if (len(p) < 3 or p[2] is None) else float(p[2])
            norm.append((float(p[0]), float(p[1]), z))
        sh = Shape(
            id=uuid.uuid4().hex[:8],
            name=name.strip() or f"{kind.title()} {len(self.shapes) + 1}",
            kind=kind,
            coords=norm,
            layer=layer,
            attributes=dict(attributes or {}),
        )
        self.shapes.append(sh)
        return sh

    def remove(self, shape_id: str) -> bool:
        before = len(self.shapes)
        self.shapes = [s for s in self.shapes if s.id != shape_id]
        return len(self.shapes) < before

    def get(self, shape_id_or_name: str) -> Shape | None:
        for s in self.shapes:
            if s.id == shape_id_or_name or s.name == shape_id_or_name:
                return s
        return None

    def export_geojson(self, out_path: Path, epsg: int | None = None) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        feats: list[dict] = []
        for s in self.shapes:
            def _pt(p: tuple[float, float, float | None]) -> list[float]:
                return [round(p[0], 4), round(p[1], 4)] if p[2] is None else [round(p[0], 4), round(p[1], 4), round(p[2], 4)]

            if s.kind == "point" and s.coords:
                geom = {"type": "Point", "coordinates": _pt(s.coords[0])}
            elif s.kind == "polyline" and len(s.coords) >= 2:
                geom = {"type": "LineString", "coordinates": [_pt(p) for p in s.coords]}
            elif s.kind == "polygon" and len(s.coords) >= 3:
                ring = [_pt(p) for p in s.coords]
                if ring[0] != ring[-1]:
                    ring.append(ring[0])
                geom = {"type": "Polygon", "coordinates": [ring]}
            else:
                continue
            props = {"id": s.id, "name": s.name, "layer": s.layer, **s.attributes}
            feats.append({"type": "Feature", "properties": props, "geometry": geom})
        doc: dict = {"type": "FeatureCollection", "features": feats}
        if epsg:
            doc["crs"] = {"type": "name", "properties": {"name": f"EPSG:{epsg}"}}
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return out_path

    def import_geojson(self, path: Path) -> list[Shape]:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        added: list[Shape] = []
        for idx, feat in enumerate(doc.get("features", []), 1):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates") or []
            props = dict(feat.get("properties") or {})
            name = str(props.pop("name", "") or f"Shape {idx}")
            layer = str(props.pop("layer", "Imported"))
            props.pop("id", None)
            if gtype == "Point" and len(coords) >= 2:
                added.append(self.add(name, "point", [tuple(coords)], layer=layer, attributes=props))
            elif gtype == "LineString" and len(coords) >= 2:
                added.append(self.add(name, "polyline", [tuple(c) for c in coords], layer=layer, attributes=props))
            elif gtype == "Polygon" and coords and len(coords[0]) >= 3:
                ring = [tuple(c) for c in coords[0]]
                if len(ring) > 3 and ring[0][:2] == ring[-1][:2]:
                    ring = ring[:-1]
                added.append(self.add(name, "polygon", ring, layer=layer, attributes=props))
        return added

    def export_dxf(self, out_path: Path) -> Path:
        """Export shapes to standard ASCII DXF R12 (POINT / 3D POLYLINE entities)."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["0", "SECTION", "2", "ENTITIES"]
        for s in self.shapes:
            layer = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in s.layer) or "SHAPES"
            if s.kind == "point" and s.coords:
                x, y, z = s.coords[0]
                lines += ["0", "POINT", "8", layer, "10", f"{x:.4f}", "20", f"{y:.4f}", "30", f"{z or 0.0:.4f}"]
            elif s.kind in ("polyline", "polygon") and len(s.coords) >= 2:
                pts = list(s.coords)
                flags = "1" if s.kind == "polygon" else "0"
                lines += ["0", "POLYLINE", "8", layer, "66", "1", "70", flags, "10", "0.0", "20", "0.0", "30", "0.0"]
                for x, y, z in pts:
                    lines += ["0", "VERTEX", "8", layer, "10", f"{x:.4f}", "20", f"{y:.4f}", "30", f"{z or 0.0:.4f}"]
                lines += ["0", "SEQEND"]
        lines += ["0", "ENDSEC", "0", "EOF", ""]
        out_path.write_text("\n".join(lines), encoding="ascii")
        return out_path


# ---------------- Elevation Profile ----------------

@dataclass(frozen=True)
class ElevationProfile:
    distances: np.ndarray   # cumulative 2D distance along polyline
    elevations: np.ndarray  # DEM elevation at each sample (NaN where NoData)
    xs: np.ndarray
    ys: np.ndarray
    length_2d: float
    length_3d: float
    min_z: float | None
    max_z: float | None
    elevation_gain: float
    elevation_loss: float

    def to_dict(self) -> dict:
        return {
            "samples": int(len(self.distances)),
            "length_2d": round(self.length_2d, 4),
            "length_3d": round(self.length_3d, 4),
            "min_z": None if self.min_z is None else round(self.min_z, 4),
            "max_z": None if self.max_z is None else round(self.max_z, 4),
            "elevation_gain": round(self.elevation_gain, 4),
            "elevation_loss": round(self.elevation_loss, 4),
        }

    def write_csv(self, out_csv: Path) -> Path:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        lines = ["distance,x,y,elevation"]
        for d, x, y, z in zip(self.distances, self.xs, self.ys, self.elevations):
            zs = f"{z:.4f}" if math.isfinite(float(z)) else ""
            lines.append(f"{d:.4f},{x:.4f},{y:.4f},{zs}")
        out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_csv


def sample_elevation_profile(
    dem_path: Path,
    polyline_xy: Sequence[tuple[float, float]],
    *,
    n_samples: int = 200,
) -> ElevationProfile:
    """Sample a DEM GeoTIFF uniformly along a 2D polyline."""
    if len(polyline_xy) < 2:
        raise ValueError("Elevation profile requires at least 2 vertices")
    pts = np.asarray([(p[0], p[1]) for p in polyline_xy], dtype=np.float64)
    segs = np.diff(pts, axis=0)
    seg_len = np.hypot(segs[:, 0], segs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_2d = float(cum[-1])
    if total_2d <= 0.0:
        raise ValueError("Polyline has zero length")

    n = max(2, int(n_samples))
    dists = np.linspace(0.0, total_2d, n, dtype=np.float64)
    xs = np.interp(dists, cum, pts[:, 0])
    ys = np.interp(dists, cum, pts[:, 1])

    dem = geodata.read_geotiff(Path(dem_path), geodata.DEM_NODATA)
    zs = dem.sample(xs, ys).astype(np.float64)

    ok = np.isfinite(zs)
    if ok.sum() >= 2:
        d_ok = dists[ok]
        z_ok = zs[ok]
        dd = np.diff(d_ok)
        dz = np.diff(z_ok)
        length_3d = float(np.hypot(dd, dz).sum())
        gain = float(dz[dz > 0].sum())
        loss = float((-dz[dz < 0]).sum())
        min_z, max_z = float(z_ok.min()), float(z_ok.max())
    else:
        length_3d = total_2d
        gain, loss = 0.0, 0.0
        min_z = float(zs[ok][0]) if ok.any() else None
        max_z = min_z

    return ElevationProfile(
        distances=dists,
        elevations=zs,
        xs=xs,
        ys=ys,
        length_2d=total_2d,
        length_3d=length_3d,
        min_z=min_z,
        max_z=max_z,
        elevation_gain=gain,
        elevation_loss=loss,
    )


# ---------------- Stockpile Cut / Fill Volume ----------------

@dataclass(frozen=True)
class VolumeReport:
    """Metashape-compatible stockpile cut/fill volume measurement over a DEM polygon."""
    base_mode: str            # "best_fit_plane" | "mean_boundary" | "custom_level"
    base_plane_abc: tuple[float, float, float]  # z_base = a*(x-x0) + b*(y-y0) + c
    origin_xy: tuple[float, float]
    cut_volume: float         # volume above base plane (positive)
    fill_volume: float        # volume below base plane (positive magnitude)
    net_volume: float         # cut - fill
    area_2d: float            # planar polygon area (m^2 or CRS^2)
    area_3d: float            # DEM surface area inside polygon
    perimeter: float          # polygon perimeter
    min_z: float
    mean_z: float
    max_z: float
    pixel_count: int
    pixel_resolution: float

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("cut_volume", "fill_volume", "net_volume", "area_2d", "area_3d", "perimeter", "min_z", "mean_z", "max_z"):
            d[k] = round(float(d[k]), 4)
        return d


def compute_stockpile_volume(
    dem_path: Path,
    polygon_xy: Sequence[tuple[float, float]],
    *,
    base_mode: str = "best_fit_plane",
    custom_level: float = 0.0,
) -> VolumeReport:
    """Measure cut, fill, net volume, 2D planar area, and 3D surface area inside ``polygon_xy``.

    ``base_mode`` matches Metashape 2.3.2's Volume dialog:
      - ``"best_fit_plane"``: least-squares plane fitted to DEM elevations along the polygon perimeter
      - ``"mean_boundary"``: horizontal plane at the mean elevation of the polygon perimeter
      - ``"custom_level"``: horizontal plane at ``custom_level``
    """
    if len(polygon_xy) < 3:
        raise ValueError("Volume measurement requires a closed polygon with at least 3 vertices")
    poly = [(float(p[0]), float(p[1])) for p in polygon_xy]
    if base_mode not in ("best_fit_plane", "mean_boundary", "custom_level"):
        raise ValueError(f"Unknown base_mode {base_mode!r}")

    dem = geodata.read_geotiff(Path(dem_path), geodata.DEM_NODATA)
    z_grid = dem.data[:, :, 0].astype(np.float64)
    rows, cols = z_grid.shape
    left, right, bottom, top = dem.extent
    res_x, res_y = dem.resolution, dem.resolution_y

    pxs = [p[0] for p in poly]
    pys = [p[1] for p in poly]
    c0 = max(0, int(math.floor((min(pxs) - left) / res_x)))
    c1 = min(cols, int(math.ceil((max(pxs) - left) / res_x)))
    r0 = max(0, int(math.floor((top - max(pys)) / res_y)))
    r1 = min(rows, int(math.ceil((top - min(pys)) / res_y)))
    if c0 >= c1 or r0 >= r1:
        raise ValueError("Polygon does not overlap the DEM extent")

    xs = left + (np.arange(c0, c1, dtype=np.float64) + 0.5) * res_x
    ys = top - (np.arange(r0, r1, dtype=np.float64) + 0.5) * res_y
    gx, gy = np.meshgrid(xs, ys)
    sub_z = z_grid[r0:r1, c0:c1]

    inside = orthomod.point_in_polygon(gx.ravel(), gy.ravel(), poly).reshape(sub_z.shape)
    valid = inside & np.isfinite(sub_z)
    if not valid.any():
        raise ValueError("No valid DEM pixels inside polygon")

    x0 = float(np.mean(pxs))
    y0 = float(np.mean(pys))

    # Sample boundary densely along polygon perimeter for best_fit_plane / mean_boundary
    closed_poly = poly + [poly[0]]
    bx_list, by_list = [], []
    for (ax, ay), (bx, by) in zip(closed_poly[:-1], closed_poly[1:]):
        dist = math.hypot(bx - ax, by - ay)
        n_seg = max(2, int(math.ceil(dist / max(min(res_x, res_y), 1e-6))))
        ts = np.linspace(0.0, 1.0, n_seg, endpoint=False)
        bx_list.append(ax + ts * (bx - ax))
        by_list.append(ay + ts * (by - ay))
    bx_arr = np.concatenate(bx_list)
    by_arr = np.concatenate(by_list)
    bz_arr = dem.sample(bx_arr, by_arr).astype(np.float64)
    bok = np.isfinite(bz_arr)

    if base_mode == "custom_level":
        a, b, c = 0.0, 0.0, float(custom_level)
    elif base_mode == "mean_boundary":
        if not bok.any():
            raise ValueError("No valid DEM elevations on polygon boundary")
        a, b, c = 0.0, 0.0, float(bz_arr[bok].mean())
    else:  # best_fit_plane
        if bok.sum() < 3:
            if not bok.any():
                raise ValueError("No valid DEM elevations on polygon boundary")
            a, b, c = 0.0, 0.0, float(bz_arr[bok].mean())
        else:
            A = np.column_stack([bx_arr[bok] - x0, by_arr[bok] - y0, np.ones(int(bok.sum()), dtype=np.float64)])
            coef, *_ = np.linalg.lstsq(A, bz_arr[bok], rcond=None)
            a, b, c = float(coef[0]), float(coef[1]), float(coef[2])

    vx = gx[valid]
    vy = gy[valid]
    vz = sub_z[valid]
    z_base = a * (vx - x0) + b * (vy - y0) + c
    dh = vz - z_base

    cell_area = res_x * res_y
    cut_vol = float(np.maximum(dh, 0.0).sum() * cell_area)
    fill_vol = float(np.maximum(-dh, 0.0).sum() * cell_area)

    # 3D surface area via gradient magnitude sqrt(1 + (dz/dx)^2 + (dz/dy)^2)
    if sub_z.shape[0] >= 2 and sub_z.shape[1] >= 2:
        gy_z, gx_z = np.gradient(sub_z, res_y, res_x)
        sec = np.sqrt(1.0 + np.nan_to_num(gx_z, nan=0.0) ** 2 + np.nan_to_num(gy_z, nan=0.0) ** 2)
        area_3d = float(sec[valid].sum() * cell_area)
    else:
        area_3d = float(valid.sum() * cell_area)

    return VolumeReport(
        base_mode=base_mode,
        base_plane_abc=(a, b, c),
        origin_xy=(x0, y0),
        cut_volume=cut_vol,
        fill_volume=fill_vol,
        net_volume=cut_vol - fill_vol,
        area_2d=polygon_area_2d(poly),
        area_3d=area_3d,
        perimeter=polyline_length_2d(poly, closed=True),
        min_z=float(vz.min()),
        mean_z=float(vz.mean()),
        max_z=float(vz.max()),
        pixel_count=int(valid.sum()),
        pixel_resolution=float(min(res_x, res_y)),
    )
