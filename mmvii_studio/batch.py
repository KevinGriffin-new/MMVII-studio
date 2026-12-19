"""Phase 6 Batch Process Pipeline Runner (Metashape ``Workflow -> Batch Process...`` equivalent).

Allows chaining repeatable photogrammetry stages into a JSON-serializable ``BatchPlan`` and
executing them sequentially (either headless from CLI/scripts or inside Studio's Jobs dock)
with per-step status, wall-clock timing, cancellation support, and optional stop-on-error.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import dense as densemod
from . import mesh as meshmod
from . import mmvii
from . import mmvii_ori
from . import ortho as orthomod
from . import quality as qualmod
from . import report as reportmod
from .project import Project

SUPPORTED_TASKS: tuple[tuple[str, str], ...] = (
    ("scan_images", "Scan / Refresh Project Images"),
    ("analyze_quality", "Analyze Image Quality"),
    ("classify_ground", "Classify Ground Points (PDAL / Native NumPy)"),
    ("build_dem", "Build DEM (DSM / DTM)"),
    ("build_contours", "Generate Contours (GeoJSON / DXF)"),
    ("build_mesh", "Build 2.5D Surface Mesh (OBJ + Texture)"),
    ("build_ortho", "Build Orthomosaic (True-Ortho)"),
    ("generate_report", "Generate PDF Processing Report"),
    ("run_mmvii", "Run Custom MMVII Command"),
)

TASK_LABELS: dict[str, str] = dict(SUPPORTED_TASKS)


@dataclass
class BatchStep:
    task: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    label: str = ""

    def display_name(self) -> str:
        return self.label or TASK_LABELS.get(self.task, self.task)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "params": dict(self.params),
            "enabled": bool(self.enabled),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BatchStep":
        return cls(
            task=str(d["task"]),
            params=dict(d.get("params") or {}),
            enabled=bool(d.get("enabled", True)),
            label=str(d.get("label") or ""),
        )


@dataclass
class BatchPlan:
    steps: list[BatchStep] = field(default_factory=list)
    stop_on_error: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "stop_on_error": bool(self.stop_on_error),
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BatchPlan":
        return cls(
            steps=[BatchStep.from_dict(s) for s in d.get("steps", [])],
            stop_on_error=bool(d.get("stop_on_error", True)),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "BatchPlan":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class BatchStepResult:
    index: int
    task: str
    label: str
    status: str  # "ok" | "skipped" | "failed" | "cancelled"
    elapsed_s: float
    output: Any = None
    error: str = ""


@dataclass
class BatchResult:
    project_root: str
    total_s: float
    steps: list[BatchStepResult]

    @property
    def ok(self) -> bool:
        return all(s.status in ("ok", "skipped") for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_root": self.project_root,
            "ok": self.ok,
            "total_s": round(self.total_s, 3),
            "steps": [asdict(s) for s in self.steps],
        }


def _resolve_path(root: Path, raw: str | Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def _execute_step(root: Path, step: BatchStep, on_log: Callable[[str], None] | None = None) -> Any:
    p = step.params
    t = step.task
    proj = Project.open(root)
    crs = proj.effective_crs()

    if t == "scan_images":
        proj.scan_images()
        proj.save()
        return {"images": len(proj.images)}

    if t == "analyze_quality":
        if not proj.images:
            proj.scan_images()
        paths = [Path(im.path) for im in proj.images]
        scores = qualmod.analyze_images(paths)
        thr = float(p.get("threshold", 0.5))
        disable_below = bool(p.get("disable_below", False))
        disabled = 0
        for im in proj.images:
            sc = scores.get(str(im.path))
            if sc is not None:
                im.quality = float(sc.score)
                if disable_below and sc.score < thr:
                    im.enabled = False
                    disabled += 1
        proj.save()
        return {"scored": len(scores), "disabled": disabled, "threshold": thr}

    if t == "classify_ground":
        ply_in = _resolve_path(root, p.get("ply_in"))
        if ply_in is None or not ply_in.is_file():
            raise FileNotFoundError(f"classify_ground: input PLY not found: {ply_in}")
        ply_out = _resolve_path(root, p.get("ply_out")) or (root / densemod.STUDIO_PRODUCTS_DIR / f"{ply_in.stem}_classified.ply")
        cfg = densemod.GroundClassConfig(
            max_angle_deg=float(p.get("max_angle_deg", 10.0)),
            max_distance_m=float(p.get("max_distance_m", 1.0)),
            cell_size_m=float(p.get("cell_size_m", 50.0)),
            max_terrain_slope_deg=float(p.get("max_terrain_slope_deg", 10.0)),
            grid_step_m=float(p.get("grid_step_m", 0.0)),
        )
        return densemod.classify_ground_points(ply_in, ply_out, cfg, provider=str(p.get("provider", "auto")))

    if t == "build_dem":
        ply_in = _resolve_path(root, p.get("ply_in"))
        if ply_in is None or not ply_in.is_file():
            raise FileNotFoundError(f"build_dem: input PLY not found: {ply_in}")
        out_dir = _resolve_path(root, p.get("out_dir")) or (root / densemod.STUDIO_PRODUCTS_DIR)
        classes = tuple(int(c) for c in p.get("classes", ()))
        cfg = densemod.DemConfig(
            label=str(p.get("label", "DSM")),
            resolution=float(p.get("resolution", 0.0)),
            classes=classes,
            aggregation=str(p.get("aggregation", "max")),
            interpolate=bool(p.get("interpolate", True)),
        )
        res = densemod.build_dem_from_cloud(ply_in, out_dir, crs, cfg)
        prod = res.get(cfg.label)
        return {"label": cfg.label, "tif": str(prod.path(res.out_dir, "tif")) if prod else None}

    if t == "build_contours":
        dem_path = _resolve_path(root, p.get("dem_path"))
        if dem_path is None or not dem_path.is_file():
            raise FileNotFoundError(f"build_contours: DEM not found: {dem_path}")
        out_path = _resolve_path(root, p.get("out_path")) or (root / densemod.STUDIO_PRODUCTS_DIR / "contours.geojson")
        cfg = densemod.ContourConfig(interval=float(p.get("interval", 1.0)))
        return densemod.generate_contours(dem_path, out_path, cfg, provider=str(p.get("provider", "auto")))

    if t == "build_mesh":
        dem_path = _resolve_path(root, p.get("dem_path"))
        if dem_path is None or not dem_path.is_file():
            raise FileNotFoundError(f"build_mesh: DEM not found: {dem_path}")
        out_obj = _resolve_path(root, p.get("out_obj")) or (root / densemod.STUDIO_PRODUCTS_DIR / "surface_mesh.obj")
        ortho_tex = _resolve_path(root, p.get("ortho_texture"))
        return meshmod.build_mesh_from_dem(
            dem_path, out_obj, stride=int(p.get("stride", 1)), ortho_texture=ortho_tex,
        )

    if t == "build_ortho":
        ori_raw = p.get("ori_dir")
        if ori_raw:
            ori_dir = _resolve_path(root, ori_raw)
        else:
            oris = mmvii_ori.list_orientations(root)
            if not oris:
                raise FileNotFoundError("build_ortho: no MMVII orientation found in project")
            ori_dir = oris[0]
        dem_path = _resolve_path(root, p.get("dem_path"))
        s = orthomod.OrthoSettings(
            dem=dem_path,
            dem_label=str(p.get("dem_label", dem_path.stem if dem_path else "Plane")),
            height=float(p.get("height", 0.0)),
            resolution=float(p.get("resolution", 0.0)),
            resampling=str(p.get("resampling", orthomod.RESAMPLING[1])),
            occlusion_check=bool(p.get("occlusion_check", False)),
            color_balance=bool(p.get("color_balance", False)),
            multispectral=bool(p.get("multispectral", False)),
            use_reflectance=bool(p.get("use_reflectance", False)),
            spectral_indices=tuple(str(x) for x in p.get("spectral_indices", ())),
            projection_plane=str(p.get("projection_plane", "top_xy")),
            cloud_ply=_resolve_path(root, p.get("cloud_ply")),
        )
        imgs = [im.path for im in proj.images]
        res = orthomod.orthorectify_mmvii(
            ori_dir, root, crs, s, image_paths=imgs, images=proj.images, on_log=on_log,
        )
        return {"out_dir": str(res.out_dir), "products": [pr.name for pr in res.products]}

    if t == "generate_report":
        out_pdf = _resolve_path(root, p.get("out_pdf")) or (root / densemod.STUDIO_PRODUCTS_DIR / "processing_report.pdf")
        opt = reportmod.ReportOptions(
            title=str(p.get("title", f"MMVII Studio Report — {root.name}")),
            description=str(p.get("description", "")),
        )
        return reportmod.generate_pdf_report(root, out_pdf, opt)

    if t == "run_mmvii":
        cmd_args = [str(a) for a in p.get("args", [])]
        if not cmd_args:
            raise ValueError("run_mmvii requires non-empty 'args' list")
        res = mmvii.run_job(cmd_args, cwd=root, on_output=on_log)
        if res.returncode != 0:
            raise RuntimeError(f"MMVII {cmd_args[0]} exited with code {res.returncode}")
        return {"returncode": res.returncode, "elapsed_s": res.elapsed_s}

    raise ValueError(f"Unknown batch task: {t!r}")


def run_batch(
    project_root: Path,
    plan: BatchPlan,
    *,
    on_log: Callable[[str], None] | None = None,
    on_step: Callable[[int, int, BatchStep, str], None] | None = None,
    cancelled: threading.Event | None = None,
) -> BatchResult:
    """Execute ``plan`` sequentially against ``project_root``."""
    root = Path(project_root)
    t0 = time.perf_counter()
    results: list[BatchStepResult] = []
    n = len(plan.steps)

    def _log(msg: str):
        if on_log:
            on_log(msg)

    for i, step in enumerate(plan.steps):
        if cancelled is not None and cancelled.is_set():
            results.append(BatchStepResult(i, step.task, step.display_name(), "cancelled", 0.0))
            _log(f"[{i + 1}/{n}] Cancelled before {step.display_name()}")
            break
        if not step.enabled:
            results.append(BatchStepResult(i, step.task, step.display_name(), "skipped", 0.0))
            _log(f"[{i + 1}/{n}] Skipped {step.display_name()}")
            continue

        _log(f"[{i + 1}/{n}] Running {step.display_name()}…")
        if on_step:
            on_step(i, n, step, "running")
        ts = time.perf_counter()
        try:
            out = _execute_step(root, step, on_log=on_log)
            dt = round(time.perf_counter() - ts, 3)
            results.append(BatchStepResult(i, step.task, step.display_name(), "ok", dt, output=out))
            _log(f"[{i + 1}/{n}] Completed {step.display_name()} in {dt:.2f}s")
            if on_step:
                on_step(i, n, step, "ok")
        except Exception as e:
            dt = round(time.perf_counter() - ts, 3)
            results.append(BatchStepResult(i, step.task, step.display_name(), "failed", dt, error=str(e)))
            _log(f"[{i + 1}/{n}] FAILED {step.display_name()}: {e}")
            if on_step:
                on_step(i, n, step, "failed")
            if plan.stop_on_error:
                break

    return BatchResult(project_root=str(root), total_s=time.perf_counter() - t0, steps=results)
