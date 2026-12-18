"""2D image marker observations, Studio persistence, and MMVII ``MesIm`` / ``ImportMesImGCP`` I/O.

MMVII stores 2D image measures of GCPs/markers in
``MMVII-PhgrProj/PointsMeasure/<set_name>/MesIm-<image>.xml`` with root ``<SetMesIm>``.
``MMVII ImportMesImGCP <file> NIXY <set_name>`` imports whitespace-separated
``<marker_name> <image_name> <u> <v>`` rows into that directory.
"""
from __future__ import annotations

import json
import math
import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Callable

from . import mmvii

STORE_DIR = "Studio-Markers"
STORE_FILE = "markers.json"
_MESIM_DIR = Path("MMVII-PhgrProj") / "PointsMeasure"


def _image_key(image: str) -> str:
    return PurePath(str(image).replace("\\", "/")).name


def _unquote(s: str | None) -> str:
    s = (s or "").strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s


@dataclass
class MarkerObs:
    """One 2D observation of a named marker on an image."""
    marker: str
    image: str  # project-relative path or filename
    u: float  # pixel column (x)
    v: float  # pixel row (y)
    state: str = "pinned"  # "pinned" (green), "detected" (blue), "blocked"
    sigma: float = 1.0  # pixel standard deviation

    @property
    def image_key(self) -> str:
        return _image_key(self.image)

    def to_dict(self) -> dict:
        return {
            "marker": self.marker,
            "image": self.image,
            "u": self.u,
            "v": self.v,
            "state": self.state,
            "sigma": self.sigma,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MarkerObs":
        return cls(
            marker=str(d["marker"]),
            image=str(d["image"]),
            u=float(d["u"]),
            v=float(d["v"]),
            state=str(d.get("state", "pinned")),
            sigma=float(d.get("sigma", 1.0)),
        )


class MarkerStore:
    """In-memory + JSON-backed store of 2D marker observations for a project."""

    def __init__(self, observations: list[MarkerObs] | None = None):
        # Keyed by (image_key, marker_name)
        self._obs: dict[tuple[str, str], MarkerObs] = {}
        for o in observations or []:
            self.set_obs(o)

    def set_obs(self, obs: MarkerObs):
        if not (math.isfinite(obs.u) and math.isfinite(obs.v)):
            raise ValueError("Marker coordinates must be finite")
        self._obs[(obs.image_key, obs.marker)] = obs

    def get(self, image: str, marker: str) -> MarkerObs | None:
        return self._obs.get((_image_key(image), marker))

    def remove(self, image: str, marker: str) -> bool:
        return self._obs.pop((_image_key(image), marker), None) is not None

    def all_observations(self, include_blocked: bool = False) -> list[MarkerObs]:
        return [
            o for o in self._obs.values()
            if include_blocked or o.state != "blocked"
        ]

    def for_image(self, image: str, include_blocked: bool = False) -> dict[str, MarkerObs]:
        key = _image_key(image)
        return {
            o.marker: o for (ik, _m), o in self._obs.items()
            if ik == key and (include_blocked or o.state != "blocked")
        }

    def for_marker(self, marker: str, include_blocked: bool = False) -> list[MarkerObs]:
        return [
            o for (_ik, m), o in self._obs.items()
            if m == marker and (include_blocked or o.state != "blocked")
        ]

    def count_for_image(self, image: str) -> int:
        return len(self.for_image(image))

    def count_for_marker(self, marker: str) -> int:
        return len(self.for_marker(marker))

    def markers(self) -> list[str]:
        return sorted({o.marker for o in self._obs.values()})

    @classmethod
    def load(cls, root: Path) -> "MarkerStore":
        p = Path(root) / STORE_DIR / STORE_FILE
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls([MarkerObs.from_dict(d) for d in data.get("observations", [])])

    def save(self, root: Path) -> Path:
        folder = Path(root) / STORE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / STORE_FILE
        payload = {"version": 1, "observations": [o.to_dict() for o in self._obs.values()]}
        dest.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        return dest


def write_mesim_xml(folder: Path, store: MarkerStore) -> list[Path]:
    """Write native MMVII ``MesIm-<image>.xml`` files directly into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    by_img: dict[str, list[MarkerObs]] = {}
    for obs in store.all_observations(include_blocked=False):
        by_img.setdefault(obs.image_key, []).append(obs)
    written: list[Path] = []
    for img_name, items in sorted(by_img.items()):
        items.sort(key=lambda o: o.marker)
        lines = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>',
            "<Root>",
            '   <Type>"MMVII_Serialization"</Type>',
            '   <Version>"0.0.0"</Version>',
            "   <Data>",
            "      <SetMesIm>",
            f'         <NameIm>"{img_name}"</NameIm>',
            "         <Measures>",
        ]
        for o in items:
            s2 = o.sigma * o.sigma
            lines += [
                "            <el>",
                f'               <Name>"{o.marker}"</Name>',
                f"               <Pt>{o.u:.12g} {o.v:.12g}</Pt>",
                f"               <Sigma2>{s2:.12g} 0 {s2:.12g}</Sigma2>",
                "            </el>",
            ]
        lines += [
            "         </Measures>",
            "      </SetMesIm>",
            "   </Data>",
            "</Root>",
            "",
        ]
        out = folder / f"MesIm-{img_name}.xml"
        out.write_text("\n".join(lines), encoding="utf-8")
        written.append(out)
    return written


def read_mesim_dir(folder: Path, state: str = "pinned") -> list[MarkerObs]:
    """Read MMVII ``MesIm-*.xml`` files from ``folder`` into ``MarkerObs`` records."""
    folder = Path(folder)
    obs: list[MarkerObs] = []
    for f in sorted(folder.glob("MesIm-*.xml")):
        root = ET.parse(f).getroot()
        smi = root.find(".//SetMesIm")
        if smi is None:
            continue
        img_name = _unquote(smi.findtext("NameIm"))
        if not img_name:
            continue
        for el in smi.iterfind("./Measures/el"):
            mname = _unquote(el.findtext("Name"))
            pt = [float(v) for v in (el.findtext("Pt") or "").split()[:2]]
            if not mname or len(pt) < 2:
                continue
            s2 = [float(v) for v in (el.findtext("Sigma2") or "").split()]
            sigma = math.sqrt(max(s2[0], 0.0)) if s2 else 1.0
            obs.append(MarkerObs(marker=mname, image=img_name, u=pt[0], v=pt[1], state=state, sigma=sigma))
    return obs


def write_import_txt(path: Path, store: MarkerStore) -> Path:
    """Write a clean ``NIXY`` whitespace file (``marker image u v``) for ``MMVII ImportMesImGCP``."""
    path = Path(path)
    obs = sorted(store.all_observations(include_blocked=False), key=lambda o: (o.image_key, o.marker))
    with open(path, "w", encoding="utf-8") as f:
        for o in obs:
            m_clean = re.sub(r"[\s,]+", "_", o.marker)
            f.write(f"{m_clean} {o.image_key} {o.u:.6f} {o.v:.6f}\n")
    return path


def export_with_mmvii(root: Path, out_set: str, store: MarkerStore, *,
                      exe: str | None = None, on_log: Callable[[str], None] | None = None,
                      cancel: threading.Event | None = None, timeout: float = 600) -> str:
    """Run ``MMVII ImportMesImGCP`` to write ``MMVII-PhgrProj/PointsMeasure/<out_set>/MesIm-*.xml``."""
    root = Path(root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", out_set):
        raise ValueError("Measure set name may only contain letters, digits, '_' and '-'")
    active = store.all_observations(include_blocked=False)
    if not active:
        raise ValueError("No 2D marker observations to export")
    if cancel is not None and cancel.is_set():
        raise mmvii.MMVIICancelled([], "", reason="cancelled")
    executable, _ = mmvii.resolve_executable(exe)
    folder = root / _MESIM_DIR / out_set
    before = {p: p.stat().st_mtime_ns for p in folder.glob("MesIm-*.xml")}
    src = root / f"MesIm-{out_set}.txt"
    write_import_txt(src, store)
    args = ["ImportMesImGCP", src.name, "NIXY", out_set]

    def validate():
        files = list(folder.glob("MesIm-*.xml"))
        changed = [p for p in files if p.stat().st_size and p.stat().st_mtime_ns != before.get(p)]
        if not changed:
            raise ValueError("ImportMesImGCP produced no new or updated nonempty MesIm XML")
        parsed = read_mesim_dir(folder)
        got = {(o.image_key, o.marker) for o in parsed}
        want = {(o.image_key, re.sub(r"[\s,]+", "_", o.marker)) for o in active}
        if not want <= got:
            raise ValueError("ImportMesImGCP output is missing exported observations")
        return changed

    return mmvii.run(args, cwd=root, timeout=timeout, exe=executable, on_log=on_log,
                     cancel=cancel, job_dir=mmvii.new_job_dir(root, "import-mesim"),
                     validate_outputs=validate)


def list_mmvii_mesim_sets(root: Path) -> list[str]:
    """List MMVII 2D marker measurement folders under MMVII-PhgrProj/PointsMeasure/."""
    base = Path(root) / _MESIM_DIR
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir())
