"""Read and write MMVII perspective camera orientations and internal calibrations.

MMVII stores orientations in ``MMVII-PhgrProj/Ori/<name>/``:
- ``Calib-PerspCentral-<calib>.xml``: Fraser-mode perspective calibration
  (``NbPix``, ``F``, ``PP`` from top-left, radial ``K1..K4``, decentric ``p1, p2``,
  normalized affinity ``b1, b2``).
- ``Ori-PerspCentral-<image>.xml``: ``CameraPose`` with ``Center`` and
  ``RotMatrix`` (``AxeI``, ``AxeJ``, ``AxeK`` as the columns of the camera-to-world
  rotation matrix, matching ``cSensorCamPC::Pt_W2L = Pose().Inverse(P)``).

Calibrations convert bidirectionally with Studio's ``lens.Calibration`` (Metashape's
frame model in pixels: ``cx, cy`` from image centre and pixel-scaled ``b1, b2``).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path, PurePath

import numpy as np

from . import lens as lensmod


def _unquote(s: str | None) -> str:
    s = (s or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s


def _floats(text: str | None) -> list[float]:
    if not text:
        return []
    return [float(v) for v in text.split()]


def _fmt_float(v: float) -> str:
    return f"{float(v):.15g}"


@dataclass
class MMVIICameraPose:
    """One camera pose from ``Ori-PerspCentral-<image>.xml``."""
    image: str
    calib_name: str
    center: tuple[float, float, float]
    rot: np.ndarray  # 3x3 camera-to-world rotation (columns = AxeI right, AxeJ down, AxeK view)
    ypr: tuple[float, float, float] | None = None
    wpk: tuple[float, float, float] | None = None
    file_path: Path | None = None

    @property
    def image_key(self) -> str:
        return PurePath(self.image.replace("\\", "/")).name


@dataclass
class MMVIIOrientation:
    """An MMVII orientation directory (poses + internal calibrations)."""
    name: str
    folder: Path
    poses: list[MMVIICameraPose] = field(default_factory=list)
    calibrations: dict[str, lensmod.Calibration] = field(default_factory=dict)

    def pose_by_image(self) -> dict[str, MMVIICameraPose]:
        return {p.image_key: p for p in self.poses}

    def calibration_for(self, pose: MMVIICameraPose) -> lensmod.Calibration | None:
        if pose.calib_name in self.calibrations:
            return self.calibrations[pose.calib_name]
        if len(self.calibrations) == 1:
            return next(iter(self.calibrations.values()))
        return None


def list_orientations(root: Path) -> list[Path]:
    """Return orientation folders under ``<root>/MMVII-PhgrProj/Ori/`` containing camera poses."""
    base = Path(root) / "MMVII-PhgrProj" / "Ori"
    if not base.is_dir():
        return []
    return [d for d in sorted(base.iterdir()) if d.is_dir() and any(d.glob("Ori-PerspCentral-*.xml"))]


def read_mmvii_calibration(path: Path, source: str | None = None) -> tuple[str, lensmod.Calibration]:
    """Read ``Calib-PerspCentral-*.xml`` into ``(calib_name, lens.Calibration)``.

    MMVII Fraser coefficients ``b1, b2`` act on normalized image coordinates before scaling
    by ``F``, whereas Metashape's ``b1, b2`` are scaled in pixels; this multiplies by ``F``.
    """
    root = ET.parse(path).getroot()
    ic = root.find(".//InternalCalibration")
    if ic is None:
        raise ValueError(f"No <InternalCalibration> element in {path}")
    name = _unquote(ic.findtext("Name")) or path.stem
    nb = _floats(ic.findtext("./PixelFrame/NbPix"))
    if len(nb) < 2:
        raise ValueError(f"Missing <PixelFrame><NbPix> in {path}")
    width, height = int(round(nb[0])), int(round(nb[1]))
    f_vals = _floats(ic.findtext("./PerfectProj/F"))
    if not f_vals or f_vals[0] <= 0:
        raise ValueError(f"Missing or non-positive <PerfectProj><F> in {path}")
    f = f_vals[0]
    pp = _floats(ic.findtext("./PerfectProj/PP"))
    pp_x, pp_y = (pp[0], pp[1]) if len(pp) >= 2 else (width / 2.0, height / 2.0)

    def _num(xpath: str) -> float:
        vals = _floats(ic.findtext(xpath))
        return vals[0] if vals else 0.0

    k1 = _num("./Distorsion/Radial/K1")
    k2 = _num("./Distorsion/Radial/K2")
    k3 = _num("./Distorsion/Radial/K3")
    k4 = _num("./Distorsion/Radial/K4")
    p1 = _num("./Distorsion/Decentric/p1")
    p2 = _num("./Distorsion/Decentric/p2")
    b1_norm = _num("./Distorsion/Polynomial/b1")
    b2_norm = _num("./Distorsion/Polynomial/b2")

    cal = lensmod.Calibration(
        source=source or f"MMVII ({name})",
        width=width,
        height=height,
        f=f,
        cx=pp_x - width / 2.0,
        cy=pp_y - height / 2.0,
        k1=k1,
        k2=k2,
        k3=k3,
        k4=k4,
        p1=p1,
        p2=p2,
        b1=b1_norm * f,
        b2=b2_norm * f,
    )
    return name, cal


def write_mmvii_calibration(path: Path, name: str, cal: lensmod.Calibration,
                            info: list[str] | None = None) -> Path:
    """Write a Fraser-mode ``Calib-PerspCentral-*.xml`` compatible with MMVII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pp_x = cal.width / 2.0 + cal.cx
    pp_y = cal.height / 2.0 + cal.cy
    b1_norm = cal.b1 / cal.f if cal.f else 0.0
    b2_norm = cal.b2 / cal.f if cal.f else 0.0
    deg_rad = 4 if abs(cal.k4) > 0 else 3
    deg_dec = 1
    deg_poly = 1

    radial_lines = [
        f"               <K1>{_fmt_float(cal.k1)}</K1> <!--(X,Y) * (X^2+Y^2)-->",
        f"               <K2>{_fmt_float(cal.k2)}</K2> <!--(X,Y) * (X^2+Y^2)^2-->",
        f"               <K3>{_fmt_float(cal.k3)}</K3> <!--(X,Y) * (X^2+Y^2)^3-->",
    ]
    if deg_rad >= 4:
        radial_lines.append(f"               <K4>{_fmt_float(cal.k4)}</K4> <!--(X,Y) * (X^2+Y^2)^4-->")

    info_items = info if info is not None else ["Written by MMVII Studio"]
    info_xml = "\n".join(f'            <el>"{item}"</el>' for item in info_items)
    xml = "\n".join([
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>',
        "<Root>",
        '   <Type>"MMVII_Serialization"</Type>',
        '   <Version>"0.0.0"</Version>',
        "   <Data>",
        "      <InternalCalibration>",
        f'         <Name>"{name}"</Name>',
        "         <PixelFrame>",
        f"            <NbPix>{int(cal.width)} {int(cal.height)}</NbPix>",
        "         </PixelFrame>",
        '         <Projection>"Stenope"</Projection>',
        "         <Auxiliary>",
        "            <SzBuffer>-1</SzBuffer>",
        f"            <Degree>{deg_rad} {deg_dec} {deg_poly}</Degree>",
        f"            <DegreeApproxInv>{deg_rad} {deg_dec} {deg_poly}</DegreeApproxInv>",
        "            <IsFraserMode>1</IsFraserMode>",
        "         </Auxiliary>",
        "         <PerfectProj>",
        f"            <F>{_fmt_float(cal.f)}</F>",
        f"            <PP>{_fmt_float(pp_x)} {_fmt_float(pp_y)}</PP>",
        "         </PerfectProj>",
        "         <Distorsion>",
        "            <Radial>",
        *radial_lines,
        "            </Radial>",
        "            <Decentric>",
        f"               <p1>{_fmt_float(cal.p1)}</p1> <!--(3X2+Y2,2XY)-->",
        f"               <p2>{_fmt_float(cal.p2)}</p2> <!--(2XY,X2+3Y2)-->",
        "            </Decentric>",
        "            <Polynomial>",
        f"               <b1>{_fmt_float(b1_norm)}</b1> <!--(X,0)-->",
        f"               <b2>{_fmt_float(b2_norm)}</b2> <!--(Y,0)-->",
        "            </Polynomial>",
        "         </Distorsion>",
        "         <Informations>",
        info_xml,
        "         </Informations>",
        "      </InternalCalibration>",
        "   </Data>",
        "</Root>",
        "",
    ])
    path.write_text(xml, encoding="utf-8")
    return path


def read_mmvii_pose(path: Path) -> MMVIICameraPose:
    """Read ``Ori-PerspCentral-<image>.xml`` into an ``MMVIICameraPose``."""
    root = ET.parse(path).getroot()
    pose = root.find(".//CameraPose")
    if pose is None:
        raise ValueError(f"No <CameraPose> element in {path}")
    image = _unquote(pose.findtext("NameImage"))
    if not image:
        raise ValueError(f"Missing <NameImage> in {path}")
    calib_name = _unquote(pose.findtext("NameInternalCalib"))
    c_vals = _floats(pose.findtext("Center"))
    if len(c_vals) < 3:
        raise ValueError(f"Missing <Center> in {path}")
    rm = pose.find("RotMatrix")
    if rm is None:
        raise ValueError(f"Missing <RotMatrix> in {path}")
    ax_i = _floats(rm.findtext("AxeI"))
    ax_j = _floats(rm.findtext("AxeJ"))
    ax_k = _floats(rm.findtext("AxeK"))
    if len(ax_i) < 3 or len(ax_j) < 3 or len(ax_k) < 3:
        raise ValueError(f"Incomplete <RotMatrix> axes in {path}")
    rot = np.column_stack([ax_i[:3], ax_j[:3], ax_k[:3]]).astype(float)
    ypr_vals = _floats(pose.findtext("YPR"))
    wpk_vals = _floats(pose.findtext("WPK"))
    return MMVIICameraPose(
        image=image,
        calib_name=calib_name,
        center=(c_vals[0], c_vals[1], c_vals[2]),
        rot=rot,
        ypr=tuple(ypr_vals[:3]) if len(ypr_vals) >= 3 else None,
        wpk=tuple(wpk_vals[:3]) if len(wpk_vals) >= 3 else None,
        file_path=Path(path),
    )


def write_mmvii_pose(path: Path, pose: MMVIICameraPose) -> Path:
    """Write ``Ori-PerspCentral-<image>.xml`` compatible with MMVII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rot = np.asarray(pose.rot, dtype=float).reshape(3, 3)
    ax_i, ax_j, ax_k = rot[:, 0], rot[:, 1], rot[:, 2]
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>',
        "<Root>",
        '   <Type>"MMVII_Serialization"</Type>',
        '   <Version>"0.0.0"</Version>',
        "   <Data>",
        "      <CameraPose>",
        f'         <NameImage>"{pose.image}"</NameImage>',
        f'         <NameInternalCalib>"{pose.calib_name}"</NameInternalCalib>',
        f"         <Center>{_fmt_float(pose.center[0])} {_fmt_float(pose.center[1])} {_fmt_float(pose.center[2])}</Center>",
        "         <RotMatrix>",
        f"            <AxeI>{_fmt_float(ax_i[0])} {_fmt_float(ax_i[1])} {_fmt_float(ax_i[2])}</AxeI>",
        f"            <AxeJ>{_fmt_float(ax_j[0])} {_fmt_float(ax_j[1])} {_fmt_float(ax_j[2])}</AxeJ>",
        f"            <AxeK>{_fmt_float(ax_k[0])} {_fmt_float(ax_k[1])} {_fmt_float(ax_k[2])}</AxeK>",
        "         </RotMatrix>",
    ]
    if pose.wpk is not None:
        lines.append(
            f"         <WPK>{_fmt_float(pose.wpk[0])} {_fmt_float(pose.wpk[1])} {_fmt_float(pose.wpk[2])}</WPK>"
        )
    if pose.ypr is not None:
        lines.append(
            f"         <YPR>{_fmt_float(pose.ypr[0])} {_fmt_float(pose.ypr[1])} {_fmt_float(pose.ypr[2])}</YPR>"
        )
    lines += [
        "      </CameraPose>",
        "   </Data>",
        "</Root>",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def read_orientation(folder: Path) -> MMVIIOrientation:
    """Read all poses and calibrations from an MMVII orientation folder."""
    folder = Path(folder)
    cals: dict[str, lensmod.Calibration] = {}
    for f in sorted(folder.glob("Calib-PerspCentral-*.xml")) + sorted(folder.glob("CalibIntr_*.xml")):
        name, cal = read_mmvii_calibration(f, source=f"MMVII ({folder.name})")
        cals[name] = cal
    poses: list[MMVIICameraPose] = []
    for f in sorted(folder.glob("Ori-PerspCentral-*.xml")):
        poses.append(read_mmvii_pose(f))
    return MMVIIOrientation(name=folder.name, folder=folder, poses=poses, calibrations=cals)


def write_orientation(folder: Path, ori: MMVIIOrientation) -> Path:
    """Write calibrations and poses of an ``MMVIIOrientation`` into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, cal in ori.calibrations.items():
        fname = name if name.startswith(("Calib-PerspCentral-", "CalibIntr_")) else f"Calib-PerspCentral-{name}"
        if not fname.endswith(".xml"):
            fname += ".xml"
        write_mmvii_calibration(folder / fname, name, cal)
    for pose in ori.poses:
        write_mmvii_pose(folder / f"Ori-PerspCentral-{pose.image_key}.xml", pose)
    return folder


def project_world_points(pose: MMVIICameraPose, cal: lensmod.Calibration,
                         pts_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world points ``(N, 3)`` or ``(3,)`` into pixel coordinates ``(u, v)``.

    Uses MMVII's ``Pt_W2L(P) = R^T (P - C)`` and the Fraser/Metashape lens model.
    Points behind the camera (``z <= 0``) return ``NaN``.
    """
    pts = np.asarray(pts_xyz, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    c = np.asarray(pose.center, dtype=float)
    xc = pose.rot.T @ (pts - c).T  # 3 x N
    z = xc[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(z > 0, xc[0] / z, np.nan)
        y = np.where(z > 0, xc[1] / z, np.nan)
    r2 = x * x + y * y
    radial = 1.0 + r2 * (cal.k1 + r2 * (cal.k2 + r2 * (cal.k3 + r2 * cal.k4)))
    xd = x * radial + cal.p1 * (3.0 * x * x + y * y) + 2.0 * cal.p2 * x * y
    yd = y * radial + 2.0 * cal.p1 * x * y + cal.p2 * (x * x + 3.0 * y * y)
    u = cal.width * 0.5 + cal.cx + xd * cal.f + xd * cal.b1 + yd * cal.b2
    v = cal.height * 0.5 + cal.cy + yd * cal.f
    return (float(u[0]), float(v[0])) if single else (u, v)


def rotation_angle_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    """Geodesic angle (degrees) between two 3x3 rotation matrices (stable near 0)."""
    diff = np.linalg.norm(np.asarray(r1, float) - np.asarray(r2, float))
    s = np.clip(diff / (2.0 * np.sqrt(2.0)), 0.0, 1.0)
    return float(np.degrees(2.0 * np.arcsin(s)))
