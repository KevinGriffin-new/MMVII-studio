"""External Camera Reference CSV import, GNSS antenna lever-arm compensation, and export.

Unlocks the Agisoft Metashape "Aerial images with GCPs and GNSS offset" workflow where
camera positions (and optional yaw/pitch/roll + accuracies) live in a separate CSV/TXT
file rather than (or overriding) EXIF GPS headers, with a physical lever-arm offset
between the GNSS phase center and the camera optical center.
"""
from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from pyproj import CRS, Transformer

from . import gcp as gcpmod
from .project import LOCAL_CRS_TOKEN, Project, horizontal, is_local_crs, parse_crs

CAM_ROLES = ("name", "x", "y", "z", "yaw", "pitch", "roll", "sigma_xy", "sigma_z")

_HEADER_HINTS = {
    "name": r"^(name|label|photo|image|file|filename|cam|camera|id)\b",
    "x": r"^(x|east|easting|lon|long|longitude)\b",
    "y": r"^(y|north|northing|lat|latitude)\b",
    "z": r"^(z|alt|altitude|elev|elevation|h|height|ellip)\b",
    "yaw": r"^(yaw|heading|omega|kappa|az|azimuth)\b",
    "pitch": r"^(pitch|phi|tilt)\b",
    "roll": r"^(roll|bank)\b",
    "sigma_xy": r"^(sigma_?xy|acc_?xy|h_?acc|std_?xy|accuracy_?xy|sigma_?x)\b",
    "sigma_z": r"^(sigma_?z|acc_?z|v_?acc|std_?z|accuracy_?z)\b",
}


@dataclass(frozen=True)
class GnssOffset:
    """Physical lever-arm vector from camera optical center to GNSS antenna phase center (meters).

    In the aircraft/body frame (Metashape convention):
      - ``dx_m``: Right (+starboard)
      - ``dy_m``: Forward (+nose)
      - ``dz_m``: Up (+zenith)

    Subtracting the rotated lever-arm from the measured GNSS antenna position yields the
    camera optical center in map/ENU coordinates.
    """
    dx_m: float = 0.0
    dy_m: float = 0.0
    dz_m: float = 0.0

    @property
    def is_zero(self) -> bool:
        return abs(self.dx_m) < 1e-12 and abs(self.dy_m) < 1e-12 and abs(self.dz_m) < 1e-12


@dataclass
class CameraRef:
    name: str
    x: float  # easting or longitude
    y: float  # northing or latitude
    z: float  # elevation / ellipsoidal altitude
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    sigma_xy: float | None = None
    sigma_z: float | None = None


@dataclass
class CameraTableSpec:
    delimiter: str | None = None  # None = whitespace
    skip_rows: int = 0
    columns: dict[str, int] = field(default_factory=dict)


@dataclass
class CameraRefApplySummary:
    total_refs: int
    matched: int
    unmatched_refs: list[str]
    unmatched_images: list[str]
    src_crs: str
    gnss_offset: GnssOffset


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _body_to_enu_rotation(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Rotation matrix mapping body-frame (Right, Forward, Up) -> world ENU (East, North, Up).

    ``yaw_deg`` is clockwise from North (0° = facing North, 90° = facing East).
    ``pitch_deg`` is nose-up positive; ``roll_deg`` is right-wing-down positive.
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)

    # Yaw clockwise around +Up (Z): at yaw=0, body Right->East, Forward->North, Up->Up
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Pitch around body +Right (X): nose up (+Forward tilts toward +Up)
    cp, sp = math.cos(p), math.sin(p)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    # Roll around body +Forward (Y): right-wing down (+Right tilts toward -Up)
    cr, sr = math.cos(r), math.sin(r)
    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    return rz @ rx @ ry


def gnss_to_camera_enu_delta(offset: GnssOffset, yaw_deg: float | None = None,
                             pitch_deg: float | None = None, roll_deg: float | None = None) -> tuple[float, float, float]:
    """Return ``(dE, dN, dU)`` meters to ADD to an antenna coordinate to obtain the optical center."""
    if offset.is_zero:
        return (0.0, 0.0, 0.0)
    R = _body_to_enu_rotation(
        0.0 if yaw_deg is None else float(yaw_deg),
        0.0 if pitch_deg is None else float(pitch_deg),
        0.0 if roll_deg is None else float(roll_deg),
    )
    ant_enu = R @ np.array([offset.dx_m, offset.dy_m, offset.dz_m], dtype=np.float64)
    # Camera optical center = antenna_pos - ant_enu
    return (float(-ant_enu[0]), float(-ant_enu[1]), float(-ant_enu[2]))


def guess_camera_csv_spec(text: str) -> CameraTableSpec:
    """Auto-detect delimiter, header rows, and column indices for a camera reference CSV/TXT."""
    text = text.lstrip("\ufeff")
    delim = gcpmod.sniff_delimiter(text)
    rows = gcpmod.read_rows(text, delim)
    skip = 0
    while skip < len(rows) and sum(_is_num(c) for c in rows[skip]) < 3:
        skip += 1
    spec = CameraTableSpec(delimiter=delim, skip_rows=skip)
    if skip >= len(rows):
        return spec

    row = rows[skip]
    nums = [i for i, c in enumerate(row) if _is_num(c)]
    names = [i for i, c in enumerate(row) if not _is_num(c)]
    spec.columns["name"] = names[0] if names else 0
    coords = [i for i in nums if i != spec.columns["name"]]
    for role, col in zip(("x", "y", "z", "yaw", "pitch", "roll", "sigma_xy", "sigma_z"), coords):
        spec.columns[role] = col

    # read_rows drops commented headers, so they must not increase skip_rows.
    headers = rows[:skip]
    if not headers:
        for line in text.splitlines():
            if not line.strip():
                continue
            if not line.lstrip().startswith("#"):
                break
            headers.extend(gcpmod.read_rows(line.lstrip()[1:].strip(), delim))
    for header in reversed(headers):
        found: dict[str, int] = {}
        for i, raw_h in enumerate(header):
            h = re.sub(r"[\s/\-()\[\]]+", "_", raw_h.strip().lower()).strip("_")
            h = h.removeprefix("wgs84_")
            h = {"std_dev_hz_m": "sigma_xy", "std_dev_u_m": "sigma_z"}.get(h, h)
            for role, pat in _HEADER_HINTS.items():
                if role not in found and re.match(pat, h):
                    found[role] = i
        if {"name", "x", "y", "z"} <= found.keys():
            spec.columns = found
            break
    return spec


def parse_camera_csv(text: str, spec: CameraTableSpec | None = None) -> tuple[list[CameraRef], list[str]]:
    """Parse camera reference rows from delimited text. Returns ``(refs, warnings)``."""
    text = text.lstrip("\ufeff")
    s = spec or guess_camera_csv_spec(text)
    missing = {"name", "x", "y", "z"} - s.columns.keys()
    if missing:
        raise ValueError(f"Camera CSV is missing required columns: {', '.join(sorted(missing))}")
    rows = gcpmod.read_rows(text, s.delimiter)[s.skip_rows:]
    refs: list[CameraRef] = []
    warnings: list[str] = []

    def _opt_float(row: list[str], role: str) -> float | None:
        idx = s.columns.get(role)
        if idx is None or idx >= len(row):
            return None
        val = row[idx].strip()
        if not val:
            return None
        return float(val)

    for k, row in enumerate(rows, start=s.skip_rows + 1):
        try:
            name = row[s.columns["name"]].strip()
            x = float(row[s.columns["x"]])
            y = float(row[s.columns["y"]])
            z = float(row[s.columns["z"]])
            if not (name and all(math.isfinite(v) for v in (x, y, z))):
                raise ValueError("non-finite coordinate")
            refs.append(CameraRef(
                name=name,
                x=x,
                y=y,
                z=z,
                yaw=_opt_float(row, "yaw"),
                pitch=_opt_float(row, "pitch"),
                roll=_opt_float(row, "roll"),
                sigma_xy=_opt_float(row, "sigma_xy"),
                sigma_z=_opt_float(row, "sigma_z"),
            ))
        except (IndexError, ValueError):
            warnings.append(f"row {k}: skipped unreadable camera reference")
    return refs, warnings


def read_camera_csv(path: Path, spec: CameraTableSpec | None = None) -> tuple[list[CameraRef], list[str]]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return parse_camera_csv(text, spec=spec)


def apply_camera_refs_to_project(
    proj: Project,
    refs: Sequence[CameraRef],
    src_crs: str | CRS = "EPSG:4326",
    gnss_offset: GnssOffset | None = None,
    *,
    save: bool = True,
) -> CameraRefApplySummary:
    """Attach external camera coordinates (+ optional YPR, accuracies, and GNSS lever-arm offset)
    to matching ``proj.images`` entries.

    Geographic or projected input coordinates are transformed to WGS84 ``(lon, lat, alt)`` for
    ``ImageInfo`` storage (applying the metric GNSS lever-arm offset in a local tangent /
    projected metric frame so meter offsets remain exact even when ``src_crs`` is EPSG:4326).
    """
    offset = gnss_offset or GnssOffset()
    crs_obj = parse_crs(src_crs) if isinstance(src_crs, str) else src_crs
    crs_label = LOCAL_CRS_TOKEN if is_local_crs(crs_obj) else (
        f"EPSG:{crs_obj.to_epsg()}" if crs_obj.to_epsg() else crs_obj.name
    )

    by_rel = {im.path: im for im in proj.images}
    by_name = {Path(im.path).name: im for im in proj.images}
    by_name_lower = {Path(im.path).name.lower(): im for im in proj.images}
    by_stem_lower = {Path(im.path).stem.lower(): im for im in proj.images}

    to_wgs84: Transformer | None = None
    if not is_local_crs(crs_obj) and not horizontal(crs_obj).is_geographic:
        to_wgs84 = Transformer.from_crs(horizontal(crs_obj), CRS.from_epsg(4326), always_xy=True)

    matched_paths: set[str] = set()
    unmatched_refs: list[str] = []

    for ref in refs:
        key = ref.name.replace("\\", "/")
        im = (
            by_rel.get(key)
            or by_name.get(Path(key).name)
            or by_name_lower.get(Path(key).name.lower())
            or by_stem_lower.get(Path(key).stem.lower())
        )
        if im is None:
            unmatched_refs.append(ref.name)
            continue

        dE, dN, dU = gnss_to_camera_enu_delta(offset, ref.yaw, ref.pitch, ref.roll)

        if is_local_crs(crs_obj):
            # Local engineering frame: apply metric offset directly; store X/Y/Z in lon/lat/alt only if not local?
            # Keep local projects GPS-free unless user explicitly provided a geographic/projected CRS,
            # while still recording YPR/sigma and optional local XYZ via alt.
            im.lon = float(ref.x + dE)
            im.lat = float(ref.y + dN)
            im.alt = float(ref.z + dU)
        elif horizontal(crs_obj).is_geographic:
            lon, lat, alt = float(ref.x), float(ref.y), float(ref.z)
            if not offset.is_zero:
                # Convert metric ENU delta to degrees at camera latitude (WGS84 ellipsoid radii)
                lat_rad = math.radians(lat)
                m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2 * lat_rad) + 1.175 * math.cos(4 * lat_rad)
                m_per_deg_lon = 111_412.84 * math.cos(lat_rad) - 93.5 * math.cos(3 * lat_rad)
                if abs(m_per_deg_lon) > 1e-3:
                    lon += dE / m_per_deg_lon
                lat += dN / m_per_deg_lat
                alt += dU
            im.lon = lon
            im.lat = lat
            im.alt = alt
        else:
            assert to_wgs84 is not None
            # Projected metric CRS: apply metric offset directly in map XY before converting to WGS84
            mx = float(ref.x) + dE
            my = float(ref.y) + dN
            mz = float(ref.z) + dU
            lon, lat = to_wgs84.transform(mx, my)
            im.lon = float(lon)
            im.lat = float(lat)
            im.alt = mz

        if ref.yaw is not None:
            im.yaw = float(ref.yaw)
        if ref.pitch is not None:
            im.pitch = float(ref.pitch)
        if ref.roll is not None:
            im.roll = float(ref.roll)
        if ref.sigma_xy is not None:
            im.sigma_xy = float(ref.sigma_xy)
        if ref.sigma_z is not None:
            im.sigma_z = float(ref.sigma_z)
        matched_paths.add(im.path)

    unmatched_images = [im.path for im in proj.images if im.path not in matched_paths]
    if save:
        proj.save()

    return CameraRefApplySummary(
        total_refs=len(refs),
        matched=len(matched_paths),
        unmatched_refs=unmatched_refs,
        unmatched_images=unmatched_images,
        src_crs=crs_label,
        gnss_offset=offset,
    )


def export_camera_refs_csv(proj: Project, out_csv: Path, dst_crs: str | CRS | None = None) -> Path:
    """Export ``proj.images`` with coordinates to a standard CSV (name,x,y,z,yaw,pitch,roll,sigma_xy,sigma_z)."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    crs = parse_crs(dst_crs) if isinstance(dst_crs, str) else (dst_crs or CRS.from_epsg(4326))
    to_dst: Transformer | None = None
    if not is_local_crs(crs) and not horizontal(crs).is_geographic:
        to_dst = Transformer.from_crs(CRS.from_epsg(4326), horizontal(crs), always_xy=True)

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["name", "x", "y", "z", "yaw", "pitch", "roll", "sigma_xy", "sigma_z"])
    for im in proj.images:
        if not im.has_gps:
            continue
        assert im.lon is not None and im.lat is not None
        if to_dst is not None:
            x, y = to_dst.transform(im.lon, im.lat)
        else:
            x, y = im.lon, im.lat
        z = im.alt if im.alt is not None else 0.0
        w.writerow([
            Path(im.path).name,
            f"{x:.8f}" if horizontal(crs).is_geographic else f"{x:.4f}",
            f"{y:.8f}" if horizontal(crs).is_geographic else f"{y:.4f}",
            f"{z:.4f}",
            "" if im.yaw is None else f"{im.yaw:.4f}",
            "" if im.pitch is None else f"{im.pitch:.4f}",
            "" if im.roll is None else f"{im.roll:.4f}",
            "" if im.sigma_xy is None else f"{im.sigma_xy:.4f}",
            "" if im.sigma_z is None else f"{im.sigma_z:.4f}",
        ])
    out_csv.write_text(buf.getvalue(), encoding="utf-8")
    return out_csv


def write_mmvii_camera_centers(refs: Sequence[CameraRef], out_path: Path, *, swap_xy: bool = False) -> str:
    """Write a clean whitespace-delimited camera center file for MMVII ImportInitExt.

    Returns the MMVII format token (``'NXYZ'`` or ``'NXYZSxyz'``).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with_sigma = any(r.sigma_xy is not None or r.sigma_z is not None for r in refs)
    lines = ["# written by MMVII Studio camera_ref"]
    for r in refs:
        a, b = (r.y, r.x) if swap_xy else (r.x, r.y)
        line = f"{Path(r.name).name} {a!r} {b!r} {r.z!r}"
        if with_sigma:
            sxy = r.sigma_xy if r.sigma_xy is not None else 1.0
            sz = r.sigma_z if r.sigma_z is not None else sxy
            line += f" {sxy!r} {sxy!r} {sz!r}"
        lines.append(line)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "NXYZSxyz" if with_sigma else "NXYZ"
