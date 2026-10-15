"""Compare camera centres from Metashape with MMVII's (or any other set, e.g. a synthetic truth).

MMVII writes one MMVII-PhgrProj/Ori/<name>/Ori-PerspCentral-<image>.xml per image, with the
centre in the orientation's frame. That frame is only the project CRS once the block is
georeferenced, so the comparison reports both the raw differences and the residuals after
the best similarity (7-parameter Helmert) transform from the MMVII frame to Metashape's.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path, PurePath

import numpy as np

Point = tuple[float, float, float]


def _unquote(s: str | None) -> str:
    s = (s or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s


def read_mmvii_ori(folder: Path) -> dict[str, Point]:
    """Image name -> centre, from an MMVII orientation folder."""
    out = {}
    for f in sorted(Path(folder).glob("Ori-PerspCentral-*.xml")):
        pose = ET.parse(f).getroot().find(".//CameraPose")
        if pose is None:
            continue
        x, y, z = (float(v) for v in (pose.findtext("Center") or "").split()[:3])
        out[_unquote(pose.findtext("NameImage"))] = (x, y, z)
    return out


def list_mmvii_oris(root: Path) -> list[Path]:
    base = Path(root) / "MMVII-PhgrProj" / "Ori"
    if not base.is_dir():
        return []
    return [d for d in sorted(base.iterdir()) if d.is_dir() and any(d.glob("Ori-PerspCentral-*.xml"))]


@dataclass
class Similarity:
    """dst ≈ scale * R @ src + t"""
    scale: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, pts: np.ndarray) -> np.ndarray:
        return self.scale * pts @ self.R.T + self.t


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> Similarity:
    """Least-squares similarity src -> dst (Umeyama 1991). Needs 3+ non-collinear points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3:
        raise ValueError("Need at least 3 common cameras to fit a similarity")
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    if S[1] < 1e-12 * max(S[0], 1e-300):
        raise ValueError("Camera centres are collinear: the similarity is undetermined")
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = float(np.trace(np.diag(S) @ D) / (a ** 2).sum() * len(src))
    return Similarity(scale, R, md - scale * R @ ms)


@dataclass
class CenterDiff:
    name: str
    ref: Point  # Metashape
    other: Point  # MMVII, in its own frame
    raw: Point  # other - ref
    residual: Point | None = None  # fitted(other) - ref

    @property
    def raw_dist(self) -> float:
        return float(np.linalg.norm(self.raw))

    @property
    def residual_dist(self) -> float | None:
        return None if self.residual is None else float(np.linalg.norm(self.residual))


@dataclass
class Comparison:
    rows: list[CenterDiff] = field(default_factory=list)
    similarity: Similarity | None = None
    only_ref: list[str] = field(default_factory=list)
    only_other: list[str] = field(default_factory=list)
    label: str = ""  # e.g. the MMVII orientation name

    @staticmethod
    def _rms(d):
        d = [v for v in d if v is not None]
        return float(np.sqrt(np.mean(np.square(d)))) if d else None

    @property
    def raw_rms(self) -> float | None:
        return self._rms([r.raw_dist for r in self.rows])

    @property
    def residual_rms(self) -> float | None:
        return self._rms([r.residual_dist for r in self.rows])

    def summary(self) -> str:
        if not self.rows:
            return "No camera in common."
        s = f"{len(self.rows)} common cameras; raw RMS {self.raw_rms:.3f}"
        if self.similarity is not None:
            s += f"; after similarity (scale {self.similarity.scale:.6f}) RMS {self.residual_rms:.3f}"
        if self.only_ref or self.only_other:
            s += f"; {len(self.only_ref)} only in Metashape, {len(self.only_other)} only in the other"
        return s


def image_key(name: str) -> str:
    """Match by file name: Metashape gives paths relative to the project, MMVII bare names."""
    return PurePath(name.replace("\\", "/")).name


def compare_centers(ref: dict[str, Point], other: dict[str, Point], fit: bool = True,
                    label: str = "") -> Comparison:
    r = {image_key(k): v for k, v in ref.items()}
    o = {image_key(k): v for k, v in other.items()}
    common = sorted(r.keys() & o.keys())
    cmp = Comparison(only_ref=sorted(r.keys() - o.keys()), only_other=sorted(o.keys() - r.keys()),
                     label=label)
    if not common:
        return cmp
    a = np.array([o[k] for k in common])
    b = np.array([r[k] for k in common])
    fitted = None
    if fit and len(common) >= 3:
        try:
            cmp.similarity = fit_similarity(a, b)
            fitted = cmp.similarity.apply(a)
        except ValueError:
            pass
    for i, k in enumerate(common):
        cmp.rows.append(CenterDiff(k, tuple(b[i]), tuple(a[i]), tuple(a[i] - b[i]),
                                   None if fitted is None else tuple(fitted[i] - b[i])))
    return cmp
