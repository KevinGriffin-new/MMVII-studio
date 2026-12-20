"""Right-handed local engineering coordinates for display and explicit export."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import geodata


@dataclass(frozen=True)
class LocalFrame:
    points: np.ndarray  # source O, point on +X, point in XY on the +Y side
    distance_m: float | None = None
    axes: np.ndarray = field(init=False, repr=False)
    scale: float = field(init=False)

    def __post_init__(self):
        pts = np.array(self.points, dtype=np.float64, copy=True)
        if pts.shape != (3, 3) or not np.isfinite(pts).all():
            raise ValueError("Enter three finite XYZ triples.")
        x, side = pts[1:] - pts[0]
        length = np.linalg.norm(x)
        z = np.cross(x, side)
        normal = np.linalg.norm(z)
        if not np.isfinite([length, normal]).all() or length == 0 or normal <= 1e-8 * length * np.linalg.norm(side):
            raise ValueError("Choose three distinct points well away from a straight line.")
        x /= length
        z /= normal
        scale = 1.0 if self.distance_m is None else float(self.distance_m) / length
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("The measured distance must be positive and finite.")
        axes = np.vstack((x, np.cross(z, x), z))
        pts.setflags(write=False)
        axes.setflags(write=False)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "scale", float(scale))

    @property
    def units(self):
        return "m" if self.distance_m is not None else "source units (scale unverified)"

    def local(self, xyz):
        return ((np.asarray(xyz, dtype=float) - self.points[0]) @ self.axes.T) * self.scale

    def source(self, xyz):
        return (np.asarray(xyz, dtype=float) / self.scale) @ self.axes + self.points[0]

    def save(self, root: Path):
        data = {"version": 1, "points": self.points.tolist(), "distance_m": self.distance_m}
        path = root / "Studio-LocalFrame.json"
        with NamedTemporaryFile(dir=root, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, root: Path):
        path = root / "Studio-LocalFrame.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Unsupported local frame format")
        return cls(data.get("points"), data.get("distance_m"))

    def export_cloud(self, src: Path, dest: Path):
        """Use every source vertex, independent of viewport budget."""
        if dest.suffix.lower() != ".ply" or src.resolve() == dest.resolve() or (dest.exists() and src.samefile(dest)):
            raise ValueError("Choose a separate .ply output file.")
        pc = geodata.read_ply(src)
        props = dict(pc.props)
        for names in (("nx", "ny", "nz"), ("normal_x", "normal_y", "normal_z")):
            if all(k in props for k in names):
                normals = np.column_stack([props[k] for k in names]) @ self.axes.T
                props.update(zip(names, normals.T))
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            geodata.write_ply(path, self.local(pc.xyz), props)
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)
