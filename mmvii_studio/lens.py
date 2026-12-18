"""Lens information: what the image metadata says about a camera's lens, sensor and band, what
that implies for coverage (field of view, ground sampling distance), and the calibration that
Metashape estimated (the book's Optimize Cameras, ch. 1.3).

All calibrations use Metashape's frame model in pixels: f, principal point offset (cx, cy) from
the image centre, radial k1..k4, tangential p1, p2, affinity b1, b2. Radial distortion moves a
point at radius r (pixels from the principal point) by r·(k1ρ² + k2ρ⁴ + k3ρ⁶ + k4ρ⁸), ρ = r/f.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .exif import _xmp_bytes, parse_xmp

PARAMS = ["f", "cx", "cy", "k1", "k2", "k3", "k4", "p1", "p2", "b1", "b2"]

# MicaSense RedEdge-M band centres and widths (nm), the book's ch. 1.2 table. Used when the
# image XMP has no CentralWavelength (early firmware).
REDEDGE_M_BANDS = {"Blue": (475, 20), "Green": (560, 20), "Red": (668, 10), "NIR": (840, 40), "RedEdge": (717, 10)}


@dataclass
class Calibration:
    source: str
    width: int
    height: int
    f: float
    cx: float = 0.0
    cy: float = 0.0
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    k4: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    b1: float = 0.0
    b2: float = 0.0

    def radial_px(self, r):
        """Radial displacement in pixels at radius r (pixels; a float or a numpy array)."""
        rho2 = (r / self.f) ** 2
        return r * rho2 * (self.k1 + rho2 * (self.k2 + rho2 * (self.k3 + rho2 * self.k4)))

    @property
    def corner_radius(self) -> float:
        return math.hypot(self.width / 2, self.height / 2)


@dataclass
class LensInfo:
    """One camera / band. Pixel values are in pixels, lengths in mm."""
    width: int
    height: int
    focal_mm: float | None = None
    pixel_mm: float | None = None
    focal_35mm: float | None = None
    band: str = ""
    wavelength_nm: float | None = None
    fwhm_nm: float | None = None
    wavelength_source: str = ""
    factory: Calibration | None = None  # from XMP (MicaSense, DJI)
    notes: list[str] = field(default_factory=list)

    @property
    def focal_px(self) -> float | None:
        if self.factory is not None:
            return self.factory.f
        if self.focal_mm and self.pixel_mm:
            return self.focal_mm / self.pixel_mm
        if self.focal_35mm:  # 35 mm equivalent: 36 mm across the diagonal-matched frame width
            return self.focal_35mm / 43.27 * math.hypot(self.width, self.height)
        return None

    @property
    def sensor_mm(self) -> tuple[float, float] | None:
        if not self.pixel_mm:
            return None
        return self.width * self.pixel_mm, self.height * self.pixel_mm

    def fov_deg(self) -> tuple[float, float, float] | None:
        """Horizontal, vertical and diagonal field of view."""
        f = self.focal_px
        if not f:
            return None
        return tuple(math.degrees(2 * math.atan(s / 2 / f))
                     for s in (self.width, self.height, math.hypot(self.width, self.height)))

    def gsd_m(self, height_m: float) -> float | None:
        """Ground sampling distance (m per pixel) for a nadir image taken height_m above the ground."""
        f = self.focal_px
        return height_m / f if f and height_m > 0 else None

    def footprint_m(self, height_m: float) -> tuple[float, float] | None:
        g = self.gsd_m(height_m)
        return (self.width * g, self.height * g) if g else None


def _floats(text: str | None) -> list[float]:
    if not text:
        return []
    try:
        return [float(v) for v in re.split(r"[,;\s]+", text.strip()) if v]
    except ValueError:
        return []


def _xmp_seq(xmp: str, key: str) -> list[float]:
    """Values of an rdf:Seq property, e.g. MicaSense's Camera:PerspectiveDistortion."""
    m = re.search(rf"<{key}>\s*<rdf:Seq>(.*?)</rdf:Seq>", xmp, re.S)
    if not m:
        return []
    return _floats(" ".join(re.findall(r"<rdf:li>([^<]*)</rdf:li>", m.group(1))))


def read_lens(path: Path, focal_mm=None, pixel_mm=None, focal_35mm=None, band="", band_index=None) -> LensInfo:
    """Lens information of one image; EXIF values come from the project scan, the rest from XMP."""
    with Image.open(path) as img:
        width, height = img.size
        raw = _xmp_bytes(img)
    xmp_text = raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else (raw or "")
    xmp = parse_xmp(xmp_text)
    info = LensInfo(width, height, focal_mm, pixel_mm, focal_35mm, band)

    wl, fw = _floats(xmp.get("Camera:CentralWavelength")), _floats(xmp.get("Camera:WavelengthFWHM"))
    if wl:
        info.wavelength_nm, info.fwhm_nm, info.wavelength_source = wl[0], (fw or [None])[0], "image XMP"
    elif band_index is not None and band in REDEDGE_M_BANDS:
        info.wavelength_nm, info.fwhm_nm = REDEDGE_M_BANDS[band]
        info.wavelength_source = "RedEdge-M specification (book ch. 1.2)"

    # MicaSense: focal length and principal point in mm, distortion k1, k2, k3, p1, p2
    f_mm = _floats(xmp.get("Camera:PerspectiveFocalLength"))
    if f_mm and pixel_mm:
        pp = _floats(xmp.get("Camera:PrincipalPoint"))
        d = _xmp_seq(xmp_text, "Camera:PerspectiveDistortion") or _floats(xmp.get("Camera:PerspectiveDistortion"))
        d += [0.0] * (5 - len(d))
        c = Calibration("MicaSense XMP", width, height, f_mm[0] / pixel_mm, k1=d[0], k2=d[1], k3=d[2],
                        p1=d[3], p2=d[4])
        if len(pp) == 2:  # mm from the top-left corner
            c.cx, c.cy = pp[0] / pixel_mm - width / 2, pp[1] / pixel_mm - height / 2
        info.factory = c
        info.notes.append("MicaSense lists p1, p2 in OpenCV order; Metashape swaps them.")
    elif f_mm:
        info.notes.append("XMP has a calibrated focal length but no pixel size: not converted to pixels.")

    # DJI: DewarpData = "date;fx,fy,cx,cy,k1,k2,p1,p2,k3", cx/cy relative to the calibrated optical centre
    dw = xmp.get("drone-dji:DewarpData", "")
    vals = _floats(dw.split(";", 1)[-1]) if dw else []
    if len(vals) == 9 and info.factory is None:
        fx, fy, dcx, dcy, k1, k2, p1, p2, k3 = vals
        ox = _floats(xmp.get("drone-dji:CalibratedOpticalCenterX")) or [width / 2]
        oy = _floats(xmp.get("drone-dji:CalibratedOpticalCenterY")) or [height / 2]
        info.factory = Calibration("DJI DewarpData", width, height, (fx + fy) / 2, cx=ox[0] + dcx - width / 2,
                                   cy=oy[0] + dcy - height / 2, k1=k1, k2=k2, k3=k3, p1=p1, p2=p2,
                                   b1=fx - fy if abs(fx - fy) > 1e-9 else 0.0)
        info.notes.append("DJI lists p1, p2 in OpenCV order; Metashape swaps them.")
    return info


def read_metashape_calibration(path: Path) -> Calibration:
    """A Metashape calibration XML (Tools ▸ Camera Calibration ▸ Export, or calibration-N.xml)."""
    root = ET.parse(path).getroot()
    vals = {e.tag: e.text for e in root}
    num = lambda k, d=0.0: float(vals[k]) if vals.get(k) not in (None, "") else d  # noqa: E731
    return Calibration("Metashape", int(num("width")), int(num("height")), num("f"),
                       **{k: num(k) for k in PARAMS[1:]})


def write_metashape_calibration(path: Path, cal: Calibration) -> Path:
    """Write a Metashape frame calibration XML (``Tools ▸ Camera Calibration ▸ Import``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<calibration>",
        "  <projection>frame</projection>",
        f"  <width>{int(cal.width)}</width>",
        f"  <height>{int(cal.height)}</height>",
        f"  <f>{cal.f:.15g}</f>",
    ]
    for name in PARAMS[1:]:
        val = getattr(cal, name)
        if val != 0.0:
            lines.append(f"  <{name}>{val:.15g}</{name}>")
    lines.append("</calibration>\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def calibration_files(out_dir: Path, sensors: list[dict]) -> list[tuple[dict, Path]]:
    """(sensor info from result.json, calibration-N.xml) for each sensor that has one."""
    return [(s, Path(out_dir) / f"calibration-{i}.xml") for i, s in enumerate(sensors)
            if (Path(out_dir) / f"calibration-{i}.xml").is_file()]


def match_sensor(sensors: list[tuple[dict, Path]], band: str, width: int, height: int) -> Path | None:
    """The calibration for a band: a sensor listing the band, else the only one of that image size."""
    same_size = [(s, p) for s, p in sensors if (s.get("width"), s.get("height")) == (width, height)]
    for s, p in same_size:
        if band and (band in (s.get("bands") or []) or band.lower() in str(s.get("label", "")).lower()):
            return p
    return same_size[0][1] if len(same_size) == 1 else None


def match_mmvii_calibration(calibs: dict[str, Calibration], band: str, width: int, height: int) -> Calibration | None:
    """Pick the MMVII calibration matching (band, width, height), falling back to a unique size match."""
    same = [(name, c) for name, c in calibs.items() if (c.width, c.height) == (width, height)]
    for name, c in same:
        if band and band.lower() in name.lower():
            return c
    return same[0][1] if len(same) == 1 else (same[0][1] if same else None)


def param_rows(cals: list[Calibration]) -> list[list]:
    """Table rows: parameter, then its value in each calibration."""
    return [[name] + [getattr(c, name) for c in cals] for name in PARAMS]


