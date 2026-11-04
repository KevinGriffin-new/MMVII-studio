"""Accuracy assessment of orthos and elevation models against surveyed check points, after the
ASPRS Positional Accuracy Standards for Digital Geospatial Data, Edition 2, Version 2 (2024).

- Horizontal (section 7.3, 7.12): RMSE_X, RMSE_Y of measured minus surveyed coordinates; the
  product's fit RMSE_H1 = sqrt(RMSE_X^2 + RMSE_Y^2), combined with the survey's own error RMSE_H2
  into RMSE_H = sqrt(RMSE_H1^2 + RMSE_H2^2). Vertical likewise with RMSE_V1, RMSE_V2;
  RMSE_3D = sqrt(RMSE_H^2 + RMSE_V^2).
- Every component also gets mean, median, sample standard deviation, min and max (7.16, D.1).
- A component error over 3 times the target RMSE of that component is a blunder (7.2); a mean
  error over 25 % of the target is a bias to investigate (7.2). RMSE_X target = RMSE_H / 1.414.
- Fewer than 30 check points changes the reporting statement (7.14, 7.16.1).
- Orthomosaic seamline mismatch must be at most 2 * RMSE_H (Table 7.1).
- DEM heights are taken from the pixel that contains the check point (C.11).

Check points are measured on an ortho (horizontal) and in a DEM (vertical). Studio keeps them,
their roles and measurements in <project>/Studio-QC/qc.json.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import geodata

QC_DIR = "Studio-QC"
QC_FILE = "qc.json"
ROLES = ["Check", "Control", "Ignore"]
MIN_CHECKPOINTS = 30
STANDARD = "ASPRS Positional Accuracy Standards for Digital Geospatial Data, Edition 2, Version 2 (2024)"


@dataclass
class CheckPoint:
    name: str
    x: float  # surveyed, project CRS
    y: float
    z: float | None
    role: str = "Check"  # Check (independent), Control (used in the adjustment), Ignore
    mx: float | None = None  # measured on the ortho
    my: float | None = None
    mz: float | None = None  # from the DEM
    note: str = ""

    @property
    def dx(self):
        return None if self.mx is None else self.mx - self.x

    @property
    def dy(self):
        return None if self.my is None else self.my - self.y

    @property
    def dz(self):
        return None if self.mz is None or self.z is None else self.mz - self.z


@dataclass
class ComponentStats:
    n: int
    mean: float
    median: float
    std: float  # sample standard deviation (n - 1)
    min: float
    max: float
    rmse: float


def component(errors) -> ComponentStats | None:
    e = np.asarray([v for v in errors if v is not None and math.isfinite(v)], float)
    if e.size == 0:
        return None
    return ComponentStats(int(e.size), float(e.mean()), float(np.median(e)),
                          float(e.std(ddof=1)) if e.size > 1 else 0.0, float(e.min()), float(e.max()),
                          float(np.sqrt(np.mean(e * e))))


@dataclass
class Assessment:
    """Accuracy of one product (or pair: ortho and DEM) from the points of one role."""
    role: str
    x: ComponentStats | None
    y: ComponentStats | None
    z: ComponentStats | None
    rmse_h1: float | None
    rmse_v1: float | None
    rmse_h2: float
    rmse_v2: float
    rmse_h: float | None
    rmse_v: float | None
    rmse_3d: float | None
    target_h: float | None
    target_v: float | None
    blunders: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_h(self) -> int:
        return self.x.n if self.x else 0

    @property
    def n_v(self) -> int:
        return self.z.n if self.z else 0

    @property
    def meets_h(self) -> bool | None:
        return None if self.rmse_h is None or not self.target_h else self.rmse_h <= self.target_h

    @property
    def meets_v(self) -> bool | None:
        return None if self.rmse_v is None or not self.target_v else self.rmse_v <= self.target_v


def assess(points: list[CheckPoint], role: str = "Check", rmse_h2: float = 0.0, rmse_v2: float = 0.0,
           target_h: float | None = None, target_v: float | None = None) -> Assessment:
    """Statistics of the points with this role. Errors are measured minus surveyed. Horizontal
    statistics use the points measured in both x and y."""
    pts = [p for p in points if p.role == role]
    hp = [p for p in pts if p.dx is not None and p.dy is not None]
    sx, sy = component([p.dx for p in hp]), component([p.dy for p in hp])
    sz = component([p.dz for p in pts])
    h1 = math.hypot(sx.rmse, sy.rmse) if sx and sy else None
    v1 = sz.rmse if sz else None
    h = math.hypot(h1, rmse_h2) if h1 is not None else None
    v = math.hypot(v1, rmse_v2) if v1 is not None else None
    a = Assessment(role, sx, sy, sz, h1, v1, rmse_h2, rmse_v2, h, v,
                   math.hypot(h, v) if h is not None and v is not None else None, target_h, target_v)
    tx = target_h / math.sqrt(2) if target_h else None  # B.5: RMSE_X = RMSE_Y = RMSE_H / 1.414
    for p in pts:
        for comp, err, t in (("X", p.dx, tx), ("Y", p.dy, tx), ("Z", p.dz, target_v)):
            if err is not None and t and abs(err) > 3 * t:
                a.blunders.append(f"{p.name}: {comp} error {err:+.3f} exceeds 3 × target ({3 * t:.3f})")
    for comp, st, t in (("X", sx, tx), ("Y", sy, tx), ("Z", sz, target_v)):
        if st and t and abs(st.mean) > 0.25 * t:
            a.warnings.append(f"Mean {comp} error {st.mean:+.3f} is over 25 % of the target RMSE ({0.25 * t:.3f}): "
                              "investigate a systematic error (bias)")
    if role == "Check":
        for kind, n in (("horizontal", a.n_h), ("vertical", a.n_v)):
            if 0 < n < MIN_CHECKPOINTS:
                a.warnings.append(f"Only {n} {kind} check points: the standard calls for at least {MIN_CHECKPOINTS}")
    return a


def statements(a: Assessment, cm_per_unit: float = 100.0) -> list[str]:
    """The reporting statements of section 7.16.1 (data user or consultant, independent check
    points), with values in cm. Without a target class the class is left blank."""
    def cm(v):
        return f"{v * cm_per_unit:.1f}" if v is not None else "__"

    out = []
    for kind, n, rmse, target, label, cls in (
            ("horizontal", a.n_h, a.rmse_h, a.target_h, "RMSEH", "Horizontal Positional Accuracy Class"),
            ("vertical", a.n_v, a.rmse_v, a.target_v, "RMSEV", "Vertical Accuracy Class")):
        if not n:
            continue
        if kind == "horizontal":
            found = f"The tested horizontal positional accuracy was found to be RMSEH = {cm(rmse)}(cm)"
        else:
            found = f"The Non-Vegetated Vertical Accuracy (NVA) was found to be RMSEV = {cm(rmse)}(cm)"
        if n >= MIN_CHECKPOINTS:
            out.append(f"This data set was tested to meet {STANDARD} for a {cm(target)}(cm) {label} {cls}. "
                       f"{found}.")
        else:
            out.append(f"This data set was tested as required by {STANDARD}. Although the Standards call for a "
                       f"minimum of thirty (30) checkpoints, this test was performed using ONLY {n} checkpoints. "
                       f"This data set was produced to meet a {cm(target)}(cm) {label} {cls}. {found} using the "
                       "reduced number of checkpoints" + (" in the NVA tested area." if kind == "vertical" else "."))
    return out


def requirements(target_h: float | None, target_v: float | None, with_elevation: bool) -> list[str]:
    """What sections 7.9, 7.10 and 7.13 ask of the aerial triangulation and the survey points for
    these targets."""
    out = []
    if target_h:
        out.append(f"Aerial triangulation: RMSE_H1(AT) ≤ {target_h / 2:.3f} (½ × target RMSE_H)")
        out.append(f"Ground control: RMSE_H(GCP) ≤ {target_h / 2:.3f}; check points at least twice as accurate as "
                   "the product")
    if with_elevation and target_v:
        out.append(f"Aerial triangulation: RMSE_V1(AT) ≤ {target_v / 2:.3f}; ground control RMSE_V(GCP) ≤ "
                   f"{target_v / 2:.3f}")
    elif target_h:
        out.append(f"Aerial triangulation for orthos only: RMSE_V1(AT) ≤ {target_h:.3f}; "
                   f"RMSE_V(GCP) ≤ {target_h:.3f}")
    if target_h:
        out.append(f"Orthomosaic seamline mismatch ≤ {2 * target_h:.3f} (2 × RMSE_H, Table 7.1)")
    return out


# ---------------- measurements ----------------

def dem_heights(points: list[CheckPoint], dem: geodata.Raster, offset: float = 0.0):
    """Set mz from the DEM pixel containing each point (NaN outside or on no data -> None)."""
    z = dem.value_at(np.array([p.x for p in points]), np.array([p.y for p in points]))
    for p, v in zip(points, z):
        p.mz = float(v) + offset if np.isfinite(v) else None


def nodata_holes(valid: np.ndarray, max_holes: int = 1000) -> tuple[int, int]:
    """(number of holes, hole pixels): regions without data enclosed by data, i.e. not
    connected to the outside of the coverage."""
    from PIL import Image, ImageDraw
    m = np.pad(~valid, 1, constant_values=True).astype(np.uint8) * 255
    im = Image.fromarray(m).copy()  # images made from arrays are read-only: floodfill would do nothing
    ImageDraw.floodfill(im, (0, 0), 128)  # the outside
    a = np.asarray(im)
    holes = int((a == 255).sum())
    if not holes:
        return 0, 0
    count = 0
    while count < max_holes:
        ys, xs = np.nonzero(np.asarray(im) == 255)
        if not len(ys):
            break
        ImageDraw.floodfill(im, (int(xs[0]), int(ys[0])), 64)
        count += 1
    return count, holes


# ---------------- persistence ----------------

def qc_path(root: Path) -> Path:
    return Path(root) / QC_DIR / QC_FILE


def load(root: Path) -> dict:
    f = qc_path(root)
    try:
        return json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        return {}


def save(root: Path, state: dict):
    f = qc_path(root)
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(state, indent=1))


def points_from_state(state: dict) -> list[CheckPoint]:
    return [CheckPoint(**p) for p in state.get("points", [])]


def points_to_state(points: list[CheckPoint]) -> list[dict]:
    return [asdict(p) for p in points]


def write_residuals(path: Path, points: list[CheckPoint]):
    """One row per point: surveyed, measured, errors (measured minus surveyed)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "role", "x", "y", "z", "measured_x", "measured_y", "dem_z", "dx", "dy", "dh", "dz", "note"])
        for p in points:
            dh = math.hypot(p.dx, p.dy) if p.dx is not None and p.dy is not None else None
            w.writerow([p.name, p.role, p.x, p.y, p.z, p.mx, p.my, p.mz]
                       + ["" if v is None else f"{v:.4f}" for v in (p.dx, p.dy, dh, p.dz)] + [p.note])


def report_text(product: str, dem: str, a: Assessment, control: Assessment | None, extra: list[str],
                units: str = "m", cm_per_unit: float = 100.0) -> str:
    """A plain-text accuracy report."""
    def f(v):
        return "—" if v is None else f"{v:.3f}"

    lines = [f"Accuracy assessment — {STANDARD}", f"Ortho: {product or '—'}", f"DEM: {dem or '—'}", ""]
    for asm in (a, control):
        if asm is None or not (asm.n_h or asm.n_v):
            continue
        title = "Independent check points" if asm.role == "Check" else "Control points (not independent)"
        lines += [f"{title}: {asm.n_h} horizontal, {asm.n_v} vertical", f"  units: {units}",
                  "  component      n     mean   median  std dev      min      max     RMSE"]
        for name, st in (("X (easting)", asm.x), ("Y (northing)", asm.y), ("Z (height)", asm.z)):
            if st:
                lines.append(f"  {name:<12} {st.n:>3} {st.mean:>8.3f} {st.median:>8.3f} {st.std:>8.3f} "
                             f"{st.min:>8.3f} {st.max:>8.3f} {st.rmse:>8.3f}")
        lines += [f"  RMSE_H1 {f(asm.rmse_h1)}  RMSE_H2 (survey) {f(asm.rmse_h2)}  → RMSE_H {f(asm.rmse_h)}"
                  + ("" if asm.meets_h is None else f"  ({'meets' if asm.meets_h else 'FAILS'} {f(asm.target_h)})"),
                  f"  RMSE_V1 {f(asm.rmse_v1)}  RMSE_V2 (survey) {f(asm.rmse_v2)}  → RMSE_V {f(asm.rmse_v)}"
                  + ("" if asm.meets_v is None else f"  ({'meets' if asm.meets_v else 'FAILS'} {f(asm.target_v)})"),
                  f"  RMSE_3D {f(asm.rmse_3d)}"]
        lines += [f"  blunder: {b}" for b in asm.blunders] + [f"  warning: {w}" for w in asm.warnings]
        lines.append("")
    st = statements(a, cm_per_unit)
    if st:
        lines += ["Reporting statements (section 7.16.1):"] + [f"  “{s}”" for s in st] + [""]
    lines += extra
    return "\n".join(lines)
