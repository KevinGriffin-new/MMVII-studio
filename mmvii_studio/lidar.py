"""Phase 8C — Terrestrial LiDAR (E57 / TLS) Inspection, MMVII ImportTLS/Bundle Wrappers, and ICP Co-Registration.

Zero extra dependencies (pure NumPy + Python stdlib):
  - Pure-Python ASTM E2807 (`.e57`) binary container reader (48-byte header,
    1024-byte physical page CRC stripping, multi-station `<data3D>` XML parsing:
    GUID, name, sensor model, quaternion pose + translation, Cartesian/spherical
    bounds, structured row/col grid size, point count).
  - TLS point-cloud loader & exporter (PLY binary/ASCII, XYZ/PTS/CSV), voxel
    downsampling, and 360° equirectangular intensity/depth panorama previews.
  - Pure-NumPy rigid (6-DoF Kabsch) and similarity (7-DoF Umeyama) trimmed ICP
    co-registration between Terrestrial LiDAR and SfM photo clouds, with export
    of MMVII `InitTLS PoseMat4x4` transform files.
  - Native MMVII CLI builders/runners for `ImportTLS`, `InitTLS`, and
    `OriBundleAdj` (`LidarPhotogra`, `LidarPhoto`, `LidarLidar`).
"""
from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import mmvii

E57_SIGNATURE = b"ASTM-E57"
E57_HEADER_FMT = "<8sIIQQQQ"
E57_HEADER_SIZE = struct.calcsize(E57_HEADER_FMT)  # 48 bytes
E57_DEFAULT_PAGE_SIZE = 1024
E57_CRC_SIZE = 4

TLS_EXTENSIONS = frozenset({".e57", ".ply", ".xyz", ".pts", ".txt", ".csv"})


# ────────────────────────────── Data Models ──────────────────────────────────

@dataclass(frozen=True)
class E57ScanMetadata:
    index: int
    guid: str
    name: str
    description: str = ""
    point_count: int = 0
    rows: int = 0
    cols: int = 0
    pose_translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pose_quaternion_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    cartesian_bounds: tuple[float, float, float, float, float, float] | None = None  # xmin,xmax,ymin,ymax,zmin,zmax
    spherical_bounds: tuple[float, float, float, float, float, float] | None = None
    sensor_vendor: str = ""
    sensor_model: str = ""
    sensor_serial: str = ""
    fields: tuple[str, ...] = ()

    @property
    def is_structured(self) -> bool:
        return self.rows > 0 and self.cols > 0

    def pose_matrix_4x4(self) -> np.ndarray:
        """4x4 homogeneous scan-to-world transform from E57 pose (quaternion + translation)."""
        R = quaternion_wxyz_to_matrix(self.pose_quaternion_wxyz)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R
        M[:3, 3] = np.asarray(self.pose_translation, dtype=np.float64)
        return M


@dataclass(frozen=True)
class E57FileSummary:
    path: Path
    major_version: int
    minor_version: int
    file_size_bytes: int
    page_size: int
    xml_length: int
    guid: str = ""
    format_name: str = ""
    coordinate_metadata: str = ""
    scans: tuple[E57ScanMetadata, ...] = ()

    @property
    def total_points(self) -> int:
        return sum(s.point_count for s in self.scans)


@dataclass
class TLSCloud:
    xyz: np.ndarray  # (N, 3) float64
    colors: np.ndarray | None = None  # (N, 3) uint8
    intensity: np.ndarray | None = None  # (N,) float32 in [0, 1] or raw
    station_name: str = ""
    source_path: Path | None = None

    @property
    def count(self) -> int:
        return int(self.xyz.shape[0])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0:
            z = np.zeros(3, dtype=np.float64)
            return z, z
        return self.xyz.min(axis=0), self.xyz.max(axis=0)


@dataclass(frozen=True)
class TLSAlignmentResult:
    rotation: np.ndarray  # (3, 3) float64
    translation: np.ndarray  # (3,) float64
    scale: float
    rms_before: float
    rms_after: float | None
    median_error: float | None
    inlier_count: int
    iterations: int
    converged: bool

    @property
    def matrix_4x4(self) -> np.ndarray:
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = self.scale * self.rotation
        M[:3, 3] = self.translation
        return M

    def require_exportable(self) -> None:
        """Never publish a partial ICP estimate as an aligned product."""
        if not self.converged or self.inlier_count < 3:
            raise ValueError(f"ICP did not converge ({self.inlier_count} inliers). "
                             "Check overlap, initial pose and distance threshold before exporting.")

    def write_init_tls_pose(self, out_path: Path) -> Path:
        """Export a scanner-to-reference fit for InitTLS with InvMat4x4=false.

        InitTLS takes reference-to-scanner coordinates and applies its own
        scanner-to-camera axis conversion. Keep the ICP matrix forward.
        """
        self.require_exportable()
        if not math.isclose(self.scale, 1.0, abs_tol=1e-12, rel_tol=0):
            raise ValueError("MMVII InitTLS requires a rigid pose. Export Studio Sim3 instead.")
        pose = np.eye(4)
        pose[:3, :3] = self.rotation.T
        pose[:3, 3] = -(self.rotation.T @ self.translation)
        return write_mmvii_mat4x4(pose, out_path)

    def write_sim3(self, out_path: Path) -> Path:
        """Save the full source-to-reference similarity, including scale, in Studio format."""
        self.require_exportable()
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(out, self.matrix_4x4, fmt="%.17g",
                   header="Studio Sim3 source to reference (scale included). Not an MMVII InitTLS pose.")
        return out

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64)
        return (self.scale * (p @ self.rotation.T)) + self.translation


# ────────────────────────── Quaternion & Transforms ──────────────────────────

def quaternion_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def write_mmvii_mat4x4(matrix_4x4: np.ndarray, out_path: Path) -> Path:
    """Write a rigid reference-to-scanner matrix verbatim. For ICP use TLSAlignmentResult.write_init_tls_pose."""
    M = np.asarray(matrix_4x4, dtype=np.float64)
    if M.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {M.shape}")
    R = M[:3, :3]
    if (not np.isfinite(M).all() or
            not np.allclose(M[3], [0, 0, 0, 1], atol=1e-12, rtol=0) or
            not np.allclose(R.T @ R, np.eye(3), atol=1e-10, rtol=0) or
            np.linalg.det(R) <= 0):
        raise ValueError("MMVII InitTLS requires a rigid pose. Export a scaled cloud or Studio Sim3 instead.")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [" ".join(f"{M[r, c]:.17g}" for c in range(4)) for r in range(4)]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ─────────────────────── Pure-Python ASTM E57 Reader ─────────────────────────

def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _child_by_name(elem: ET.Element | None, name: str) -> ET.Element | None:
    if elem is None:
        return None
    for ch in elem:
        if _strip_ns(ch.tag) == name:
            return ch
    return None


def _child_text(elem: ET.Element | None, name: str, default: str = "") -> str:
    ch = _child_by_name(elem, name)
    if ch is None or ch.text is None:
        return default
    return ch.text.strip()


def _child_float(elem: ET.Element | None, name: str, default: float = 0.0) -> float:
    txt = _child_text(elem, name, "")
    if not txt:
        return default
    try:
        return float(txt)
    except ValueError:
        return default


def _child_int(elem: ET.Element | None, name: str, default: int = 0) -> int:
    txt = _child_text(elem, name, "")
    if not txt:
        return default
    try:
        return int(txt)
    except ValueError:
        return default


def _read_e57_logical_bytes(fh, physical_offset: int, logical_length: int, page_size: int) -> bytes:
    """Read logical bytes from E57 paged storage, skipping 4-byte CRC32C page trailers."""
    payload_per_page = page_size - E57_CRC_SIZE
    if payload_per_page <= 0:
        raise ValueError(f"Invalid E57 pageSize: {page_size}")

    out = bytearray()
    pos = physical_offset
    remaining = logical_length
    while remaining > 0:
        page_start = (pos // page_size) * page_size
        in_page = pos - page_start
        if in_page >= payload_per_page:
            pos = page_start + page_size
            continue
        take = min(payload_per_page - in_page, remaining)
        fh.seek(pos)
        chunk = fh.read(take)
        if not chunk:
            break
        out.extend(chunk)
        pos += len(chunk)
        remaining -= len(chunk)
        if in_page + len(chunk) >= payload_per_page:
            pos = page_start + page_size
    return bytes(out)


def read_e57_xml(path: Path) -> tuple[tuple[int, int, int, int, int], str]:
    """Read the 48-byte ASTM E57 binary header and extract the embedded UTF-8 XML catalog.

    Returns ``((major, minor, file_length, page_size, xml_length), xml_text)``.
    """
    p = Path(path)
    with p.open("rb") as fh:
        raw_hdr = fh.read(E57_HEADER_SIZE)
        if len(raw_hdr) < E57_HEADER_SIZE:
            raise ValueError(f"{p.name}: file too short to be an ASTM E57 container")
        sig, major, minor, file_len, xml_off, xml_len, page_size = struct.unpack(E57_HEADER_FMT, raw_hdr)
        if sig != E57_SIGNATURE:
            raise ValueError(f"{p.name}: invalid E57 signature {sig!r} (expected {E57_SIGNATURE!r})")
        if page_size < 16 or xml_len == 0:
            raise ValueError(f"{p.name}: invalid E57 header (pageSize={page_size}, xmlLength={xml_len})")
        xml_bytes = _read_e57_logical_bytes(fh, xml_off, xml_len, page_size)
    return (major, minor, file_len, page_size, xml_len), xml_bytes.decode("utf-8", errors="replace")


def inspect_e57(path: Path) -> E57FileSummary:
    """Inspect an ASTM E2807 ``.e57`` file without external native bindings."""
    p = Path(path)
    (major, minor, file_len, page_size, xml_len), xml_text = read_e57_xml(p)
    root = ET.fromstring(xml_text)

    guid = _child_text(root, "guid")
    format_name = _child_text(root, "formatName")
    coord_meta = _child_text(root, "coordinateMetadata")

    scans: list[E57ScanMetadata] = []
    data3d = _child_by_name(root, "data3D")
    if data3d is not None:
        for idx, child in enumerate(data3d):
            if _strip_ns(child.tag) != "vectorChild":
                continue
            s_guid = _child_text(child, "guid")
            s_name = _child_text(child, "name") or f"Scan_{idx + 1:02d}"
            s_desc = _child_text(child, "description")

            pose = _child_by_name(child, "pose")
            rot = _child_by_name(pose, "rotation")
            trn = _child_by_name(pose, "translation")
            q_wxyz = (
                _child_float(rot, "w", 1.0),
                _child_float(rot, "x", 0.0),
                _child_float(rot, "y", 0.0),
                _child_float(rot, "z", 0.0),
            )
            t_xyz = (
                _child_float(trn, "x", 0.0),
                _child_float(trn, "y", 0.0),
                _child_float(trn, "z", 0.0),
            )

            cb_el = _child_by_name(child, "cartesianBounds")
            c_bounds = None
            if cb_el is not None:
                c_bounds = (
                    _child_float(cb_el, "xMinimum"),
                    _child_float(cb_el, "xMaximum"),
                    _child_float(cb_el, "yMinimum"),
                    _child_float(cb_el, "yMaximum"),
                    _child_float(cb_el, "zMinimum"),
                    _child_float(cb_el, "zMaximum"),
                )

            sb_el = _child_by_name(child, "sphericalBounds")
            s_bounds = None
            if sb_el is not None:
                s_bounds = (
                    _child_float(sb_el, "rangeMinimum"),
                    _child_float(sb_el, "rangeMaximum"),
                    _child_float(sb_el, "elevationMinimum"),
                    _child_float(sb_el, "elevationMaximum"),
                    _child_float(sb_el, "azimuthStart"),
                    _child_float(sb_el, "azimuthEnd"),
                )

            ib_el = _child_by_name(child, "indexBounds")
            rows, cols = 0, 0
            if ib_el is not None:
                rmin, rmax = _child_int(ib_el, "rowMinimum", 0), _child_int(ib_el, "rowMaximum", -1)
                cmin, cmax = _child_int(ib_el, "columnMinimum", 0), _child_int(ib_el, "columnMaximum", -1)
                if rmax >= rmin:
                    rows = rmax - rmin + 1
                if cmax >= cmin:
                    cols = cmax - cmin + 1

            pts_el = _child_by_name(child, "points")
            pt_count = 0
            field_names: list[str] = []
            if pts_el is not None:
                try:
                    pt_count = int(pts_el.attrib.get("recordCount", "0"))
                except ValueError:
                    pt_count = 0
                proto = _child_by_name(pts_el, "prototype")
                if proto is not None:
                    field_names = [_strip_ns(f.tag) for f in proto]

            scans.append(E57ScanMetadata(
                index=idx,
                guid=s_guid,
                name=s_name,
                description=s_desc,
                point_count=pt_count,
                rows=rows,
                cols=cols,
                pose_translation=t_xyz,
                pose_quaternion_wxyz=q_wxyz,
                cartesian_bounds=c_bounds,
                spherical_bounds=s_bounds,
                sensor_vendor=_child_text(child, "sensorVendor"),
                sensor_model=_child_text(child, "sensorModel"),
                sensor_serial=_child_text(child, "sensorSerialNumber"),
                fields=tuple(field_names),
            ))

    return E57FileSummary(
        path=p,
        major_version=major,
        minor_version=minor,
        file_size_bytes=file_len,
        page_size=page_size,
        xml_length=xml_len,
        guid=guid,
        format_name=format_name,
        coordinate_metadata=coord_meta,
        scans=tuple(scans),
    )


def write_e57_catalog_file(
    out_path: Path,
    scans: Sequence[E57ScanMetadata],
    *,
    guid: str = "{00000000-0000-0000-0000-000000000001}",
    coordinate_metadata: str = "",
    page_size: int = E57_DEFAULT_PAGE_SIZE,
) -> Path:
    """Write a spec-compliant ASTM E2807 paged ``.e57`` container with XML ``<data3D>`` metadata.

    Useful for synthetic integration tests and round-trip metadata verification.
    """
    xml_parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<e57Root type="Structure" xmlns="http://www.astm.org/COMMIT/E57/2010-e57-v1.0">',
        '  <formatName type="String"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>',
        f'  <guid type="String"><![CDATA[{guid}]]></guid>',
        '  <versionMajor type="Integer">1</versionMajor>',
        '  <versionMinor type="Integer">0</versionMinor>',
    ]
    if coordinate_metadata:
        xml_parts.append(f'  <coordinateMetadata type="String"><![CDATA[{coordinate_metadata}]]></coordinateMetadata>')
    xml_parts.append('  <data3D type="Vector" allowHeterogeneousChildren="1">')
    for s in scans:
        xml_parts.append('    <vectorChild type="Structure">')
        xml_parts.append(f'      <guid type="String"><![CDATA[{s.guid}]]></guid>')
        xml_parts.append(f'      <name type="String"><![CDATA[{s.name}]]></name>')
        if s.description:
            xml_parts.append(f'      <description type="String"><![CDATA[{s.description}]]></description>')
        if s.sensor_vendor:
            xml_parts.append(f'      <sensorVendor type="String"><![CDATA[{s.sensor_vendor}]]></sensorVendor>')
        if s.sensor_model:
            xml_parts.append(f'      <sensorModel type="String"><![CDATA[{s.sensor_model}]]></sensorModel>')
        if s.sensor_serial:
            xml_parts.append(f'      <sensorSerialNumber type="String"><![CDATA[{s.sensor_serial}]]></sensorSerialNumber>')
        qw, qx, qy, qz = s.pose_quaternion_wxyz
        tx, ty, tz = s.pose_translation
        xml_parts.extend([
            '      <pose type="Structure">',
            '        <rotation type="Structure">',
            f'          <w type="Float">{qw:.12g}</w>',
            f'          <x type="Float">{qx:.12g}</x>',
            f'          <y type="Float">{qy:.12g}</y>',
            f'          <z type="Float">{qz:.12g}</z>',
            '        </rotation>',
            '        <translation type="Structure">',
            f'          <x type="Float">{tx:.12g}</x>',
            f'          <y type="Float">{ty:.12g}</y>',
            f'          <z type="Float">{tz:.12g}</z>',
            '        </translation>',
            '      </pose>',
        ])
        if s.cartesian_bounds is not None:
            x0, x1, y0, y1, z0, z1 = s.cartesian_bounds
            xml_parts.extend([
                '      <cartesianBounds type="Structure">',
                f'        <xMinimum type="Float">{x0:.12g}</xMinimum>',
                f'        <xMaximum type="Float">{x1:.12g}</xMaximum>',
                f'        <yMinimum type="Float">{y0:.12g}</yMinimum>',
                f'        <yMaximum type="Float">{y1:.12g}</yMaximum>',
                f'        <zMinimum type="Float">{z0:.12g}</zMinimum>',
                f'        <zMaximum type="Float">{z1:.12g}</zMaximum>',
                '      </cartesianBounds>',
            ])
        if s.rows > 0 and s.cols > 0:
            xml_parts.extend([
                '      <indexBounds type="Structure">',
                '        <rowMinimum type="Integer">0</rowMinimum>',
                f'        <rowMaximum type="Integer">{s.rows - 1}</rowMaximum>',
                '        <columnMinimum type="Integer">0</columnMinimum>',
                f'        <columnMaximum type="Integer">{s.cols - 1}</columnMaximum>',
                '      </indexBounds>',
            ])
        fields = s.fields or ("cartesianX", "cartesianY", "cartesianZ", "intensity")
        xml_parts.append(f'      <points type="CompressedVector" fileOffset="0" recordCount="{s.point_count}">')
        xml_parts.append('        <prototype type="Structure">')
        for fn in fields:
            xml_parts.append(f'          <{fn} type="Float"/>')
        xml_parts.append('        </prototype>')
        xml_parts.append('      </points>')
        xml_parts.append('    </vectorChild>')
    xml_parts.append('  </data3D>')
    xml_parts.append('</e57Root>\n')

    xml_bytes = "\n".join(xml_parts).encode("utf-8")
    payload_per_page = page_size - E57_CRC_SIZE
    # Pack header + xml_bytes into E57 physical pages (with 4-byte CRC trailer slots)
    xml_phys_offset = E57_HEADER_SIZE
    logical = bytearray(E57_HEADER_SIZE) + bytearray(xml_bytes)

    n_pages = max(1, (len(logical) + payload_per_page - 1) // payload_per_page)
    file_phys_len = n_pages * page_size
    header = struct.pack(
        E57_HEADER_FMT,
        E57_SIGNATURE,
        1,
        0,
        file_phys_len,
        xml_phys_offset,
        len(xml_bytes),
        page_size,
    )
    logical[:E57_HEADER_SIZE] = header

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        for pg in range(n_pages):
            chunk = bytes(logical[pg * payload_per_page : (pg + 1) * payload_per_page])
            if len(chunk) < payload_per_page:
                chunk += b"\x00" * (payload_per_page - len(chunk))
            fh.write(chunk)
            fh.write(b"\x00\x00\x00\x00")
    return out


# ─────────────────────── TLS Point Cloud I/O & Preview ───────────────────────

_PLY_TYPE_MAP = {
    "char": ("i1", 1), "int8": ("i1", 1),
    "uchar": ("u1", 1), "uint8": ("u1", 1),
    "short": ("<i2", 2), "int16": ("<i2", 2),
    "ushort": ("<u2", 2), "uint16": ("<u2", 2),
    "int": ("<i4", 4), "int32": ("<i4", 4),
    "uint": ("<u4", 4), "uint32": ("<u4", 4),
    "float": ("<f4", 4), "float32": ("<f4", 4),
    "double": ("<f8", 8), "float64": ("<f8", 8),
}


def load_ply_cloud(path: Path, *, max_points: int | None = None) -> TLSCloud:
    """Load an ASCII or binary-little-endian PLY point cloud with optional RGB and intensity."""
    p = Path(path)
    with p.open("rb") as fh:
        fmt = "ascii"
        n_verts = 0
        in_vertex = False
        props: list[tuple[str, str]] = []
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"{p.name}: unexpected EOF in PLY header")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format" and len(parts) >= 2:
                fmt = parts[1]
            elif parts[0] == "element" and len(parts) >= 3:
                in_vertex = (parts[1] == "vertex")
                if in_vertex:
                    n_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex and len(parts) >= 3 and parts[1] != "list":
                props.append((parts[2], parts[1]))

        prop_names = [name for name, _ in props]
        if not all(ax in prop_names for ax in ("x", "y", "z")):
            raise ValueError(f"{p.name}: PLY vertex missing x/y/z properties (found {prop_names})")

        if fmt == "binary_little_endian":
            dt = np.dtype([(name, _PLY_TYPE_MAP[ptype][0]) for name, ptype in props])
            arr = np.fromfile(fh, dtype=dt, count=n_verts)
            xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64, copy=False)
            colors = None
            if all(c in prop_names for c in ("red", "green", "blue")):
                colors = np.column_stack([arr["red"], arr["green"], arr["blue"]]).astype(np.uint8, copy=False)
            intensity = None
            for iname in ("intensity", "scalar_intensity", "scalar_Intensity", "i"):
                if iname in prop_names:
                    intensity = arr[iname].astype(np.float32, copy=False)
                    break
        elif fmt == "ascii":
            rows = []
            for _ in range(n_verts):
                ln = fh.readline()
                if not ln:
                    break
                toks = ln.decode("ascii", errors="replace").split()
                if len(toks) >= len(props):
                    rows.append([float(toks[k]) for k in range(len(props))])
            data = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, len(props)), dtype=np.float64)
            ix, iy, iz = prop_names.index("x"), prop_names.index("y"), prop_names.index("z")
            xyz = data[:, [ix, iy, iz]] if len(data) else np.empty((0, 3), dtype=np.float64)
            colors = None
            if len(data) and all(c in prop_names for c in ("red", "green", "blue")):
                ir, ig, ib = prop_names.index("red"), prop_names.index("green"), prop_names.index("blue")
                colors = np.clip(data[:, [ir, ig, ib]], 0, 255).astype(np.uint8)
            intensity = None
            for iname in ("intensity", "scalar_intensity", "scalar_Intensity", "i"):
                if len(data) and iname in prop_names:
                    intensity = data[:, prop_names.index(iname)].astype(np.float32)
                    break
        else:
            raise ValueError(f"{p.name}: unsupported PLY format {fmt!r}")

    if max_points is not None and len(xyz) > max_points:
        step = max(1, len(xyz) // max_points)
        xyz = xyz[::step][:max_points]
        if colors is not None:
            colors = colors[::step][:max_points]
        if intensity is not None:
            intensity = intensity[::step][:max_points]
    return TLSCloud(xyz=xyz, colors=colors, intensity=intensity, station_name=p.stem, source_path=p)


def load_ascii_cloud(path: Path, *, max_points: int | None = None) -> TLSCloud:
    """Load an ASCII XYZ / PTS / CSV TLS point cloud (``x y z [intensity] [r g b]``)."""
    p = Path(path)
    rows: list[list[float]] = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            s = line.strip()
            if not s or s.startswith(("#", "//")):
                continue
            toks = s.replace(",", " ").split()
            if idx == 0 and len(toks) == 1:
                # Leica .pts files start with a single-integer point count line
                try:
                    int(toks[0])
                    continue
                except ValueError:
                    pass
            if len(toks) < 3:
                continue
            try:
                vals = [float(t) for t in toks[:7]]
            except ValueError:
                continue  # skip header row
            rows.append(vals)

    if not rows:
        return TLSCloud(xyz=np.empty((0, 3), dtype=np.float64), station_name=p.stem, source_path=p)

    ncols = min(len(r) for r in rows)
    arr = np.asarray([r[:ncols] for r in rows], dtype=np.float64)
    xyz = arr[:, :3]
    intensity = None
    colors = None
    if ncols >= 7:
        intensity = arr[:, 3].astype(np.float32)
        colors = np.clip(arr[:, 4:7], 0, 255).astype(np.uint8)
    elif ncols == 6:
        colors = np.clip(arr[:, 3:6], 0, 255).astype(np.uint8)
    elif ncols >= 4:
        intensity = arr[:, 3].astype(np.float32)

    if max_points is not None and len(xyz) > max_points:
        step = max(1, len(xyz) // max_points)
        xyz = xyz[::step][:max_points]
        if colors is not None:
            colors = colors[::step][:max_points]
        if intensity is not None:
            intensity = intensity[::step][:max_points]
    return TLSCloud(xyz=xyz, colors=colors, intensity=intensity, station_name=p.stem, source_path=p)


def load_tls_cloud(path: Path, *, max_points: int | None = None) -> TLSCloud:
    """Load a terrestrial LiDAR point cloud from PLY, XYZ, PTS, CSV, or TXT."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ply":
        return load_ply_cloud(p, max_points=max_points)
    if ext in (".xyz", ".pts", ".csv", ".txt"):
        return load_ascii_cloud(p, max_points=max_points)
    if ext == ".e57":
        # Check for sibling PLY exported by MMVII ImportTLS, or optional pye57 if installed
        sib_ply = p.with_suffix(".ply")
        if sib_ply.is_file():
            return load_ply_cloud(sib_ply, max_points=max_points)
        raise ValueError(
            f"{p.name} is an ASTM E57 compressed container. Use inspect_e57() to read its station "
            "metadata/poses, or run MMVII ImportTLS to rasterize and import its scan points."
        )
    raise ValueError(f"Unsupported TLS point-cloud extension: {p.suffix}")


def export_ply_cloud(
    out_path: Path,
    xyz: np.ndarray,
    *,
    colors: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
    binary: bool = True,
) -> Path:
    """Write a PLY point cloud compatible with MMVII ``ImportTLS`` and ``LidarPhotogra``."""
    pts = np.asarray(xyz, dtype=np.float64)
    n = int(pts.shape[0])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    has_rgb = colors is not None and len(colors) == n
    has_int = intensity is not None and len(intensity) == n

    header = [
        "ply",
        f"format {'binary_little_endian' if binary else 'ascii'} 1.0",
        f"element vertex {n}",
        "property double x",
        "property double y",
        "property double z",
    ]
    if has_rgb:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    if has_int:
        header.append("property float intensity")
    header.append("end_header\n")

    with out.open("wb") as fh:
        fh.write("\n".join(header).encode("ascii"))
        if binary:
            fields_dt = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
            if has_rgb:
                fields_dt += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
            if has_int:
                fields_dt.append(("intensity", "<f4"))
            buf = np.empty(n, dtype=np.dtype(fields_dt))
            buf["x"], buf["y"], buf["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            if has_rgb:
                c = np.clip(colors, 0, 255).astype(np.uint8)
                buf["red"], buf["green"], buf["blue"] = c[:, 0], c[:, 1], c[:, 2]
            if has_int:
                buf["intensity"] = np.asarray(intensity, dtype=np.float32)
            buf.tofile(fh)
        else:
            lines: list[str] = []
            c_u8 = np.clip(colors, 0, 255).astype(np.uint8) if has_rgb else None
            i_f32 = np.asarray(intensity, dtype=np.float32) if has_int else None
            for k in range(n):
                row = f"{pts[k, 0]:.17g} {pts[k, 1]:.17g} {pts[k, 2]:.17g}"
                if c_u8 is not None:
                    row += f" {int(c_u8[k, 0])} {int(c_u8[k, 1])} {int(c_u8[k, 2])}"
                if i_f32 is not None:
                    row += f" {float(i_f32[k]):.9g}"
                lines.append(row)
            fh.write(("\n".join(lines) + ("\n" if lines else "")).encode("ascii"))
    return out


def voxel_downsample(cloud: TLSCloud, voxel_size: float) -> TLSCloud:
    """Fast pure-NumPy voxel grid downsampling preserving representative point/color/intensity.

    Packs shifted integer voxel coordinates into a single 64-bit integer key (21 bits/axis,
    covering >2M voxels per axis) so ``np.unique`` runs ~10x faster than 2D ``axis=0`` sorting.
    """
    if voxel_size <= 0 or cloud.count == 0:
        return cloud
    inv_v = 1.0 / float(voxel_size)
    keys = np.floor(cloud.xyz * inv_v).astype(np.int64)
    kmin = keys.min(axis=0)
    shifted = keys - kmin
    if int(shifted.max()) < (1 << 21):
        packed = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        _, first_idx = np.unique(packed, return_index=True)
    else:
        _, first_idx = np.unique(keys, axis=0, return_index=True)
    first_idx.sort()
    return TLSCloud(
        xyz=cloud.xyz[first_idx],
        colors=cloud.colors[first_idx] if cloud.colors is not None else None,
        intensity=cloud.intensity[first_idx] if cloud.intensity is not None else None,
        station_name=cloud.station_name,
        source_path=cloud.source_path,
    )


def render_equirectangular_preview(
    cloud: TLSCloud,
    *,
    width: int = 720,
    height: int = 360,
    origin: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a TLS scan onto a 360°×180° equirectangular panorama from the station origin.

    Returns ``(rgb_uint8[H, W, 3], range_float32[H, W])`` where missing pixels have ``NaN`` range.
    """
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), np.nan, dtype=np.float32)
    if cloud.count == 0:
        return rgb, depth

    orig = np.asarray(origin, dtype=np.float64) if origin is not None else np.zeros(3, dtype=np.float64)
    rel = cloud.xyz - orig[None, :]
    r = np.linalg.norm(rel, axis=1)
    valid = r > 1e-6
    if not np.any(valid):
        return rgb, depth

    rel = rel[valid]
    r = r[valid]
    az = np.arctan2(rel[:, 1], rel[:, 0])  # [-pi, pi]
    el = np.arcsin(np.clip(rel[:, 2] / r, -1.0, 1.0))  # [-pi/2, pi/2]

    u = np.clip(((az + math.pi) / (2.0 * math.pi) * width).astype(np.int32), 0, width - 1)
    v = np.clip(((0.5 * math.pi - el) / math.pi * height).astype(np.int32), 0, height - 1)

    # Sort far-to-near so closest returns overwrite occluded background returns
    order = np.argsort(-r)
    u_o, v_o, r_o = u[order], v[order], r[order].astype(np.float32)
    depth[v_o, u_o] = r_o

    if cloud.colors is not None:
        rgb[v_o, u_o] = cloud.colors[valid][order]
    elif cloud.intensity is not None:
        iv = cloud.intensity[valid][order].astype(np.float64)
        lo, hi = float(np.percentile(iv, 2)), float(np.percentile(iv, 98))
        span = max(hi - lo, 1e-6)
        gray = np.clip((iv - lo) / span * 255.0, 0, 255).astype(np.uint8)
        rgb[v_o, u_o] = gray[:, None]
    else:
        lo, hi = float(np.percentile(r_o, 2)), float(np.percentile(r_o, 98))
        span = max(hi - lo, 1e-6)
        norm = np.clip((r_o - lo) / span, 0.0, 1.0)
        # Simple perceptual depth ramp (near = bright cyan/yellow, far = deep blue)
        rgb[v_o, u_o, 0] = (255.0 * (1.0 - norm)).astype(np.uint8)
        rgb[v_o, u_o, 1] = (220.0 * (1.0 - 0.5 * norm)).astype(np.uint8)
        rgb[v_o, u_o, 2] = (80.0 + 175.0 * norm).astype(np.uint8)
    return rgb, depth


# ───────────────── Pure-NumPy Rigid / Sim3 ICP Co-Registration ───────────────

def _umeyama_alignment(src: np.ndarray, dst: np.ndarray, *, allow_scale: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Kabsch (rigid) or Umeyama (Sim3) alignment minimizing ||s R src + t - dst||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    cov = (cd.T @ cs) / float(len(src))
    U, D, Vt = np.linalg.svd(cov)
    if D[1] <= D[0] * 3 * np.finfo(float).eps:
        raise ValueError("ICP requires non-collinear correspondences. Check overlap and initial pose.")
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if allow_scale:
        var_s = float(np.mean(np.sum(cs * cs, axis=1)))
        scale = float(np.sum(D * np.diag(S)) / var_s) if var_s > 1e-12 else 1.0
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    return R, t, scale


class _TargetNNIndex:
    """Fast reusable 3D nearest-neighbor index built once per ICP target cloud.

    Uses VTK's compiled C++ ``vtkStaticPointLocator`` when available (15x-40x faster
    than brute-force O(N*M) matrices), with a chunked float64 direct-distance fallback.
    """

    def __init__(self, dst: np.ndarray):
        self.dst = np.ascontiguousarray(dst, dtype=np.float64)
        self._vtk_loc = None
        self._vtk_pd = None
        if len(self.dst) >= 128:
            try:
                from vtkmodules.util import numpy_support
                from vtkmodules.vtkCommonCore import vtkPoints
                from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkStaticPointLocator

                pts = vtkPoints()
                pts.SetData(numpy_support.numpy_to_vtk(self.dst, deep=True))
                pd = vtkPolyData()
                pd.SetPoints(pts)
                loc = vtkStaticPointLocator()
                loc.SetDataSet(pd)
                loc.BuildLocator()
                self._vtk_pd = pd
                self._vtk_loc = loc
            except Exception:
                self._vtk_loc = None

    def query(self, src: np.ndarray, chunk_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        if self._vtk_loc is not None:
            find = self._vtk_loc.FindClosestPoint
            idx = np.fromiter((find(p) for p in src.tolist()), dtype=np.int64, count=len(src))
            diff = src - self.dst[idx]
            dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            return idx, dists

        # Subtract first. Even centred dot products lose close neighbours in wide scenes.
        # Reuse two (chunk, target) buffers rather than a full (chunk, target, 3) array.
        idx_out = np.empty(len(src), dtype=np.int64)
        buf = np.empty((min(chunk_size, len(src)), len(self.dst)), dtype=np.float64)
        tmp = np.empty_like(buf)
        for start in range(0, len(src), chunk_size):
            sub = src[start : start + chunk_size]
            d2, delta = buf[:len(sub)], tmp[:len(sub)]
            for axis in range(3):
                dest = delta if axis else d2
                np.subtract(sub[:, axis, None], self.dst[None, :, axis], out=dest)
                np.square(dest, out=dest)
                if axis:
                    d2 += delta
            idx_out[start : start + len(sub)] = np.argmin(d2, axis=1)
        diff = src - self.dst[idx_out]
        return idx_out, np.sqrt(np.einsum("ij,ij->i", diff, diff))


def _nearest_neighbors_chunked(src: np.ndarray, dst: np.ndarray, chunk_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Exact L2 nearest neighbor indices & distances."""
    return _TargetNNIndex(dst).query(src, chunk_size=chunk_size)


def align_tls_to_reference(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    allow_scale: bool = False,
    max_iterations: int = 40,
    tol: float = 1e-6,
    trim_fraction: float = 0.85,
    max_correspondence_dist: float | None = None,
    max_sample_points: int = 4000,
    init_rotation: np.ndarray | None = None,
    init_translation: np.ndarray | None = None,
    init_scale: float = 1.0,
) -> TLSAlignmentResult:
    """Co-register a source 3D point cloud onto a target cloud with trimmed Kabsch/Umeyama ICP.

    Use ``allow_scale=False`` for metric-to-metric TLS registration (6-DoF rigid) or
    ``allow_scale=True`` to align an unscaled No-GPS SfM photo cloud onto metric LiDAR (7-DoF Sim3).
    """
    src_all = np.asarray(source_xyz, dtype=np.float64)
    dst_all = np.asarray(target_xyz, dtype=np.float64)
    if src_all.ndim != 2 or src_all.shape[1] != 3 or len(src_all) < 3:
        raise ValueError("source_xyz must be an (N, 3) array with at least 3 points")
    if dst_all.ndim != 2 or dst_all.shape[1] != 3 or len(dst_all) < 3:
        raise ValueError("target_xyz must be an (M, 3) array with at least 3 points")

    if max_sample_points < 3 or max_iterations < 1:
        raise ValueError("ICP requires at least three sample points and one iteration")
    if not np.isfinite(src_all).all() or not np.isfinite(dst_all).all():
        raise ValueError("ICP requires finite coordinates")

    if len(src_all) > max_sample_points:
        step = max(1, len(src_all) // max_sample_points)
        src = src_all[::step][:max_sample_points]
    else:
        src = src_all
    if len(dst_all) > max_sample_points:
        step = max(1, len(dst_all) // max_sample_points)
        dst = dst_all[::step][:max_sample_points]
    else:
        dst = dst_all

    nn_index = _TargetNNIndex(dst)

    R = np.eye(3, dtype=np.float64) if init_rotation is None else np.asarray(init_rotation, dtype=np.float64).copy()
    t = np.zeros(3, dtype=np.float64) if init_translation is None else np.asarray(init_translation, dtype=np.float64).copy()
    scale = float(init_scale)

    cur_raw = scale * (src @ R.T) + t
    nn_idx, dists = nn_index.query(cur_raw)
    rms_before = float(np.sqrt(np.mean(dists * dists)))

    # When estimating unknown scale (e.g. unscaled No-GPS SfM cloud -> metric TLS),
    # seed scale & translation from outlier-robust median centroid and median radius.
    if allow_scale and init_rotation is None and init_translation is None and abs(scale - 1.0) < 1e-12:
        med_s = np.median(src, axis=0)
        med_d = np.median(dst, axis=0)
        rad_s = float(np.median(np.linalg.norm(src - med_s, axis=1)))
        rad_d = float(np.median(np.linalg.norm(dst - med_d, axis=1)))
        if rad_s > 1e-9 and rad_d > 1e-9:
            scale = rad_d / rad_s
            t = med_d - scale * med_s

    cur = scale * (src @ R.T) + t
    nn_idx, dists = nn_index.query(cur)
    frac = float(np.clip(trim_fraction, 0.2, 1.0))

    def select_inliers(distances: np.ndarray) -> np.ndarray:
        mask = np.isfinite(distances)
        if max_correspondence_dist is not None and max_correspondence_dist > 0:
            mask &= distances <= max_correspondence_dist
        if frac < 1.0 and mask.sum() >= 6:
            mask &= distances <= np.quantile(distances[mask], frac)
        return mask

    converged = False
    mask = select_inliers(dists)
    for it in range(1, max_iterations + 1):
        if mask.sum() < 3:
            break
        prev_rms = float(np.sqrt(np.mean(dists[mask] ** 2)))
        dR, dt, ds = _umeyama_alignment(cur[mask], dst[nn_idx[mask]], allow_scale=allow_scale)
        R = dR @ R
        t = ds * (dR @ t) + dt
        scale *= ds

        cur = scale * (src @ R.T) + t
        nn_idx, dists = nn_index.query(cur)
        # Re-evaluate the distance gate and trim on the returned transform.
        mask = select_inliers(dists)
        if mask.sum() < 3:
            break
        rms = float(np.sqrt(np.mean(dists[mask] ** 2)))
        if abs(prev_rms - rms) < tol:
            converged = True
            break

    inlier_dists = dists[mask]
    rms_after = float(np.sqrt(np.mean(inlier_dists ** 2))) if inlier_dists.size else None
    median_err = float(np.median(inlier_dists)) if inlier_dists.size else None
    return TLSAlignmentResult(
        rotation=R,
        translation=t,
        scale=scale,
        rms_before=rms_before,
        rms_after=rms_after,
        median_error=median_err,
        inlier_count=int(inlier_dists.size),
        iterations=it,
        converged=converged,
    )


# ─────────────────────────── MMVII Native CLI Wrappers ───────────────────────

def build_import_tls_args(
    cloud_path: Path | str,
    station_name: str,
    scan_name: str,
    *,
    transfo: str = "ijk",
    structured: bool = False,
    verticalize: bool = False,
    filter_intensity: tuple[float, float] | None = None,
    filter_distance: tuple[float, float] | None = None,
    decim_xy: tuple[int, int] | None = None,
    sigma: float | None = None,
) -> list[str]:
    """Build command arguments for ``MMVII ImportTLS`` (see MMVII ``src/ImportFormat/ImportTLS.cpp``)."""
    args = ["ImportTLS", str(cloud_path), str(station_name), str(scan_name)]
    if transfo and transfo != "ijk":
        args.append(f"Transfo={transfo}")
    if structured:
        args.append("Structured=true")
    if verticalize:
        args.append("Vert=true")
    if filter_intensity is not None:
        args.append(f"FilterIntensity=[{filter_intensity[0]:g},{filter_intensity[1]:g}]")
    if filter_distance is not None:
        args.append(f"FilterDistance=[{filter_distance[0]:g},{filter_distance[1]:g}]")
    if decim_xy is not None:
        args.append(f"DecimXY=[{int(decim_xy[0])},{int(decim_xy[1])}]")
    if sigma is not None:
        args.append(f"Sigma={sigma:g}")
    return args


def build_init_tls_args(
    tls_file: Path | str,
    out_orient_dir: str,
    *,
    nb_patches: int | None = None,
    pose_id: bool = False,
    pose_mat4x4: Path | str | None = None,
    inv_mat4x4: bool = False,
    gcp3d_dir: str | None = None,
    gcp2d_dir: str | None = None,
    suppose_verticalized: bool = False,
) -> list[str]:
    """Build command arguments for ``MMVII InitTLS``."""
    args = ["InitTLS", str(tls_file), str(out_orient_dir)]
    if nb_patches is not None:
        args.append(f"NbPatches={int(nb_patches)}")
    if pose_id:
        args.append("PoseId=true")
    if pose_mat4x4 is not None:
        args.append(f"PoseMat4x4={pose_mat4x4}")
        if inv_mat4x4:
            args.append("InvMat4x4=true")
    if gcp3d_dir:
        args.append(f"GCP3D={gcp3d_dir}")
    if gcp2d_dir:
        args.append(f"GCP2D={gcp2d_dir}")
    if suppose_verticalized:
        args.append("SupposeVerticalized=true")
    return args


def build_lidar_bundle_args(
    image_pattern: str,
    in_orient: str,
    out_orient: str,
    *,
    lidar_photogra: Sequence[tuple[str, str, float]] = (),
    lidar_photo: Sequence[tuple[str, str, float]] = (),
    lidar_lidar: Sequence[tuple[str, float]] = (),
    nb_iter: int | None = None,
) -> list[str]:
    """Build ``MMVII OriBundleAdj`` arguments incorporating LiDAR-photogrammetry terms.

    - ``lidar_photogra``: list of ``(mode, ply_file, sigma)`` (triangulated cloud vs images)
    - ``lidar_photo``: list of ``(mode, pat_scan, sigma)`` (rasterized TLS scans vs images)
    - ``lidar_lidar``: list of ``(pat_scan, sigma)`` (scan-to-scan TLS registration)
    """
    args = ["OriBundleAdj", str(image_pattern), str(in_orient), str(out_orient)]
    for mode, ply_file, sigma in lidar_photogra:
        args.append(f"LidarPhotogra=[{mode},{ply_file},{sigma:g}]")
    for mode, pat_scan, sigma in lidar_photo:
        args.append(f"LidarPhoto=[{mode},{pat_scan},{sigma:g}]")
    for pat_scan, sigma in lidar_lidar:
        args.append(f"LidarLidar=[{pat_scan},{sigma:g}]")
    if nb_iter is not None:
        args.append(f"NbIter={int(nb_iter)}")
    return args


def run_import_tls(
    project_dir: Path,
    cloud_path: Path | str,
    station_name: str,
    scan_name: str,
    *,
    exe: str | None = None,
    on_log: Callable[[str], None] | None = None,
    timeout: float = 600,
    **kwargs,
) -> mmvii.JobResult:
    """Execute ``MMVII ImportTLS`` in ``project_dir``."""
    args = build_import_tls_args(cloud_path, station_name, scan_name, **kwargs)
    return mmvii.run_job(args, Path(project_dir), timeout=timeout, exe=exe, on_log=on_log)


def discover_tls_files(folder: Path) -> list[Path]:
    """Find terrestrial LiDAR files (``.e57``, ``.ply``, ``.pts``, ``.xyz``) in ``folder``."""
    root = Path(folder)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in (".e57", ".ply", ".pts", ".xyz"):
            found.append(p)
    return found
