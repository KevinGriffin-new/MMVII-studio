"""Phase 6 Python Scripting API (``mmvii_studio.studio_api``) & ``-r script.py`` runner.

Designed as an ergonomic, Metashape-inspired scripting interface for both:
  1. Headless CLI automation: ``mmvii-studio -r pipeline.py [project_folder]``
  2. Interactive GUI Console dock (``Studio``, ``doc``, ``chunk`` pre-bound)

Example::

    import mmvii_studio.studio_api as Studio

    doc = Studio.open_project("/path/to/survey")
    chunk = doc.chunk
    chunk.scan_images()
    chunk.classify_ground("dense.ply", "dense_cls.ply", provider="native")
    chunk.build_dem("dense_cls.ply", label="DTM", classes=(2,), aggregation="mean")
    vol = chunk.measure_volume("Studio-Products/dtm.tif", [(0, 0), (10, 0), (10, 10), (0, 10)])
    chunk.generate_report("Studio-Products/report.pdf")
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any, Sequence

from . import batch as batchmod
from . import dense as densemod
from . import mesh as meshmod
from . import markers as markersmod
from . import mmvii_ori
from . import ortho as orthomod
from . import quality as qualmod
from . import report as reportmod
from . import shapes as shapesmod
from . import targets as targmod
from .project import Project


class Chunk:
    """High-level handle to one MMVII Studio project folder (Metashape ``Chunk`` equivalent)."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.project = Project.open(self.root)

    @property
    def label(self) -> str:
        return self.root.name

    @property
    def crs(self):
        return self.project.effective_crs()

    @crs.setter
    def crs(self, value: str):
        self.project.crs = str(value or "")
        self.project.save()

    @property
    def images(self):
        return self.project.images

    @property
    def orientations(self) -> list[Path]:
        return mmvii_ori.list_orientations(self.root)

    @property
    def markers(self) -> markersmod.MarkerStore:
        return markersmod.MarkerStore.load(self.root)

    @property
    def scalebars(self) -> targmod.ScaleBarStore:
        return targmod.ScaleBarStore.load(self.root)

    @property
    def shapes(self) -> shapesmod.ShapeStore:
        return shapesmod.ShapeStore.load(self.root)

    def _rel(self, p: str | Path) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (self.root / pp)

    def scan_images(self) -> int:
        self.project.scan_images()
        self.project.save()
        return len(self.project.images)

    def analyze_quality(self, *, threshold: float = 0.5, disable_below: bool = False) -> dict[str, float]:
        if not self.project.images:
            self.scan_images()
        scores = qualmod.analyze_images([Path(im.path) for im in self.project.images])
        out: dict[str, float] = {}
        for im in self.project.images:
            sc = scores.get(str(im.path))
            if sc is not None:
                im.quality = float(sc.score)
                out[Path(im.path).name] = float(sc.score)
                if disable_below and sc.score < threshold:
                    im.enabled = False
        self.project.save()
        return out

    def classify_ground(
        self,
        ply_in: str | Path,
        ply_out: str | Path | None = None,
        *,
        provider: str = "auto",
        max_angle_deg: float = 10.0,
        max_distance_m: float = 1.0,
        cell_size_m: float = 50.0,
        max_terrain_slope_deg: float = 10.0,
    ) -> dict:
        src = self._rel(ply_in)
        dst = self._rel(ply_out) if ply_out else (self.root / densemod.STUDIO_PRODUCTS_DIR / f"{src.stem}_classified.ply")
        cfg = densemod.GroundClassConfig(
            max_angle_deg=max_angle_deg,
            max_distance_m=max_distance_m,
            cell_size_m=cell_size_m,
            max_terrain_slope_deg=max_terrain_slope_deg,
        )
        return densemod.classify_ground_points(src, dst, cfg, provider=provider)

    def build_dem(
        self,
        ply_in: str | Path,
        *,
        label: str = "DSM",
        resolution: float = 0.0,
        classes: Sequence[int] = (),
        aggregation: str = "max",
        interpolate: bool = True,
    ):
        cfg = densemod.DemConfig(
            label=label,
            resolution=resolution,
            classes=tuple(int(c) for c in classes),
            aggregation=aggregation,
            interpolate=interpolate,
        )
        return densemod.build_dem_from_cloud(
            self._rel(ply_in), self.root / densemod.STUDIO_PRODUCTS_DIR, self.crs, cfg,
        )

    def generate_contours(
        self,
        dem_path: str | Path,
        out_path: str | Path = "Studio-Products/contours.geojson",
        *,
        interval: float = 1.0,
        provider: str = "auto",
    ) -> dict:
        return densemod.generate_contours(
            self._rel(dem_path), self._rel(out_path), densemod.ContourConfig(interval=interval), provider=provider,
        )

    def build_mesh(
        self,
        dem_path: str | Path,
        out_obj: str | Path = "Studio-Products/surface_mesh.obj",
        *,
        stride: int = 1,
        ortho_texture: str | Path | None = None,
    ) -> dict:
        tex = self._rel(ortho_texture) if ortho_texture else None
        return meshmod.build_mesh_from_dem(self._rel(dem_path), self._rel(out_obj), stride=stride, ortho_texture=tex)

    def build_ortho(
        self,
        ori_dir: str | Path | None = None,
        *,
        dem_path: str | Path | None = None,
        dem_label: str = "DEM",
        resolution: float = 0.0,
        occlusion_check: bool = False,
        color_balance: bool = False,
        multispectral: bool = False,
        use_reflectance: bool = False,
        spectral_indices: Sequence[str] = (),
        extrinsics=None,
    ):
        if ori_dir is None:
            oris = self.orientations
            if not oris:
                raise FileNotFoundError("No MMVII orientation found in project")
            od = oris[0]
        else:
            od = self._rel(ori_dir)
        s = orthomod.OrthoSettings(
            dem=self._rel(dem_path) if dem_path else None,
            dem_label=dem_label,
            resolution=resolution,
            occlusion_check=occlusion_check,
            color_balance=color_balance,
            multispectral=multispectral,
            use_reflectance=use_reflectance,
            spectral_indices=tuple(spectral_indices),
        )
        return orthomod.orthorectify_mmvii(
            od, self.root, self.crs, s, image_paths=[im.path for im in self.images],
            images=self.images, extrinsics=extrinsics,
        )

    def measure_profile(
        self,
        dem_path: str | Path,
        polyline_xy: Sequence[tuple[float, float]],
        *,
        n_samples: int = 200,
    ) -> shapesmod.ElevationProfile:
        return shapesmod.sample_elevation_profile(self._rel(dem_path), polyline_xy, n_samples=n_samples)

    def measure_volume(
        self,
        dem_path: str | Path,
        polygon_xy: Sequence[tuple[float, float]],
        *,
        base_mode: str = "best_fit_plane",
        custom_level: float = 0.0,
    ) -> shapesmod.VolumeReport:
        return shapesmod.compute_stockpile_volume(
            self._rel(dem_path), polygon_xy, base_mode=base_mode, custom_level=custom_level,
        )

    def generate_report(
        self,
        out_pdf: str | Path = "Studio-Products/processing_report.pdf",
        *,
        title: str | None = None,
        description: str = "",
    ) -> dict:
        opt = reportmod.ReportOptions(
            title=title or f"MMVII Studio Report — {self.label}",
            description=description,
        )
        return reportmod.generate_pdf_report(self.root, self._rel(out_pdf), opt)

    def run_batch(self, plan: batchmod.BatchPlan | str | Path, on_log=None) -> batchmod.BatchResult:
        if isinstance(plan, (str, Path)):
            plan = batchmod.BatchPlan.load(self._rel(plan))
        return batchmod.run_batch(self.root, plan, on_log=on_log)


class Document:
    """Metashape-style ``Document`` holding one or more ``Chunk`` handles."""

    def __init__(self, root: str | Path | None = None):
        self.chunks: list[Chunk] = []
        self.chunk: Chunk | None = None
        if root is not None:
            self.open(root)

    def open(self, root: str | Path) -> Chunk:
        c = Chunk(Path(root))
        self.chunks = [c]
        self.chunk = c
        return c

    def addChunk(self, root: str | Path) -> Chunk:  # noqa: N802 (Metashape naming parity)
        c = Chunk(Path(root))
        self.chunks.append(c)
        if self.chunk is None:
            self.chunk = c
        return c


class _AppNamespace:
    """Lightweight singleton mirroring ``Metashape.app``."""

    def __init__(self):
        self.document: Document = Document()


app = _AppNamespace()


def open_project(root: str | Path) -> Document:
    """Open ``root`` into a new :class:`Document` and bind ``Studio.app.document``."""
    doc = Document(root)
    app.document = doc
    return doc


def run_script(
    script_path: str | Path,
    *,
    project_root: str | Path | None = None,
    script_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute a Python automation script (``mmvii-studio -r script.py``).

    Pre-binds ``Studio`` (this module), ``doc`` (:class:`Document`), and ``chunk`` (if
    ``project_root`` was given) in the script's globals and restores ``sys.argv`` afterward.
    """
    sp = Path(script_path).resolve()
    if not sp.is_file():
        raise FileNotFoundError(f"Script not found: {sp}")

    doc = open_project(project_root) if project_root else Document()
    app.document = doc

    old_argv = list(sys.argv)
    sys.argv = [str(sp), *[str(a) for a in script_args]]
    init_globals = {
        "Studio": sys.modules[__name__],
        "doc": doc,
        "chunk": doc.chunk,
        "BatchPlan": batchmod.BatchPlan,
        "BatchStep": batchmod.BatchStep,
    }
    try:
        return runpy.run_path(str(sp), init_globals=init_globals, run_name="__main__")
    finally:
        sys.argv = old_argv


__all__ = [
    "app",
    "Chunk",
    "Document",
    "open_project",
    "run_script",
    "batchmod",
    "densemod",
    "meshmod",
    "shapesmod",
    "reportmod",
]
