"""Headless Model Context Protocol (MCP) stdio server for MMVII Studio (Tier 1 + Tier 2).

Zero-extra-dependency JSON-RPC 2.0 implementation speaking the MCP stdio transport
(`2024-11-05`, `2025-03-26`, `2025-06-18`) so AI coding/photogrammetry clients
(Antigravity, Claude Desktop, Claude Code, Cursor, etc.) can inspect projects,
score image quality, clean tie points, run MMVII SfM / bundle adjustment / coded
targets / scale bars / rigid-rig calibration, calibrate multispectral reflectance,
classify ground points, generate DSM/DTM/contours/meshes/true & multispectral
orthomosaics, measure elevation profiles & stockpile volumes, manage vector shapes,
execute batch plans, generate PDF processing reports, and run benchmarks without
launching Qt.

Launch with:
  mmvii-studio --mcp
  mmvii-studio-mcp
  python -m mmvii_studio --mcp
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import threading
import time
import traceback
import uuid
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

from . import __version__

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"


def _package_version() -> str:
    try:
        from importlib import metadata
        return metadata.version("mmvii-studio")
    except Exception:
        return __version__


def _json_safe(obj: Any) -> Any:
    """Convert dataclasses, Paths, NumPy types, and non-finite floats into strict JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    # NumPy scalar / array support without importing numpy eagerly
    mod = type(obj).__module__
    if mod.startswith("numpy"):
        if hasattr(obj, "tolist"):
            return _json_safe(obj.tolist())
        if hasattr(obj, "item"):
            return _json_safe(obj.item())
    return str(obj)


# ---------------- Background Job Manager (for long-running MMVII jobs) ----------------

class _JobRecord:
    def __init__(self, job_id: str, kind: str, project_dir: str):
        self.job_id = job_id
        self.kind = kind
        self.project_dir = project_dir
        self.state = "running"  # running | succeeded | failed | cancelled
        self.started_at = time.monotonic()
        self.finished_at: float | None = None
        self.cancel_event = threading.Event()
        self.log_lines: list[str] = []
        self.result: Any = None
        self.error: str | None = None
        self._lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def append_log(self, chunk: str) -> None:
        with self._lock:
            for line in chunk.splitlines():
                self.log_lines.append(line)
            if len(self.log_lines) > 400:
                self.log_lines = self.log_lines[-400:]

    def snapshot(self, tail_lines: int = 40) -> dict[str, Any]:
        with self._lock:
            end = self.finished_at if self.finished_at is not None else time.monotonic()
            return {
                "job_id": self.job_id,
                "kind": self.kind,
                "project_dir": self.project_dir,
                "state": self.state,
                "elapsed_s": round(max(0.0, end - self.started_at), 3),
                "error": self.error,
                "result": _json_safe(self.result),
                "log_tail": self.log_lines[-max(0, tail_lines):] if tail_lines > 0 else [],
            }


class JobManager:
    """Tracks asynchronous MMVII jobs started through MCP so clients never time out."""

    def __init__(self):
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = threading.Lock()

    def start(
        self,
        kind: str,
        project_dir: str,
        fn: Callable[[threading.Event, Callable[[str], None]], Any],
        *,
        wait: bool = False,
    ) -> dict[str, Any]:
        jid = f"job-{uuid.uuid4().hex[:10]}"
        rec = _JobRecord(jid, kind, project_dir)
        with self._lock:
            self._jobs[jid] = rec

        def _runner() -> None:
            try:
                res = fn(rec.cancel_event, rec.append_log)
                with rec._lock:
                    rec.result = res
                    rec.state = "cancelled" if rec.cancel_event.is_set() else "succeeded"
                    rec.finished_at = time.monotonic()
            except Exception as exc:
                from . import mmvii
                with rec._lock:
                    if isinstance(exc, mmvii.MMVIICancelled) or rec.cancel_event.is_set():
                        rec.state = "cancelled"
                    else:
                        rec.state = "failed"
                    rec.error = str(exc)
                    rec.finished_at = time.monotonic()

        if wait:
            _runner()
            return rec.snapshot()

        t = threading.Thread(target=_runner, name=f"mcp-{jid}", daemon=True)
        rec.thread = t
        t.start()
        return rec.snapshot(tail_lines=10)

    def get(self, job_id: str, tail_lines: int = 40) -> dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is None:
            raise ValueError(f"Unknown job_id {job_id!r}")
        return rec.snapshot(tail_lines=tail_lines)

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock:
            recs = list(self._jobs.values())
        return [r.snapshot(tail_lines=0) for r in recs]

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is None:
            raise ValueError(f"Unknown job_id {job_id!r}")
        rec.cancel_event.set()
        return rec.snapshot(tail_lines=20)

    def cancel_all(self) -> None:
        with self._lock:
            recs = list(self._jobs.values())
        for r in recs:
            r.cancel_event.set()


# ---------------- Tool Implementations ----------------

def _req_dir(args: dict[str, Any], key: str = "project_dir") -> Path:
    raw = str(args.get(key, "")).strip()
    if not raw:
        raise ValueError(f"Missing required parameter {key!r}")
    p = Path(raw).expanduser().resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {p}")
    return p


def _tool_studio_doctor(_args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import env_discovery
    report = env_discovery.check_environment()
    return {
        "version": _package_version(),
        "summary": report.summary(),
        "mmvii_exe": report.mmvii_exe,
        "mmvii_source": report.mmvii_source,
        "mmvii_error": report.mmvii_error,
        "mmvii_health": _json_safe(report.mmvii_health),
        "discovered_mmvii": [
            {"path": str(p), "source": src, "complete": h.complete}
            for p, src, h in report.discovered_mmvii
        ],
        "rtklib_exe": report.rtklib_exe,
        "metashape_exe": report.metashape_exe,
        "proj_data_dir": report.proj_data_dir,
        "python_version": report.python_version,
        "platform": report.platform_str,
    }


def _tool_project_inspect(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import markers, mmvii_ori, rig, targets, tiepoints
    from .project import Project

    root = _req_dir(args)
    proj = Project.open(root)
    if bool(args.get("scan", False)) or (not proj.images and bool(args.get("auto_scan", True))):
        proj.scan_images()
        if bool(args.get("save", True)):
            proj.save()

    crs = proj.effective_crs()
    mstore = markers.MarkerStore.load(root)
    sbstore = targets.ScaleBarStore.load(root)

    return {
        "project_dir": str(root),
        "crs": proj.crs or f"auto ({crs.name})",
        "effective_crs_name": crs.name,
        "effective_epsg": crs.to_epsg(),
        "image_count": len(proj.images),
        "enabled_image_count": sum(1 for im in proj.images if im.enabled),
        "capture_count": len(proj.captures),
        "bands": proj.bands,
        "cameras": proj.cameras_summary(),
        "scan_errors": proj.scan_errors[:20],
        "gcp_sets": [{"name": s.name, "count": len(s.points)} for s in proj.gcp_sets()],
        "mmvii_orientations": [d.name for d in mmvii_ori.list_orientations(root)],
        "mmvii_tiepoint_dirs": tiepoints.list_mmvii_tiepoint_dirs(root),
        "studio_tiepoint_sets": tiepoints.list_tiepoint_sets(root),
        "mmvii_mesim_sets": markers.list_mmvii_mesim_sets(root),
        "studio_markers": mstore.markers(),
        "studio_marker_observations": len(mstore.all_observations()),
        "scale_bars": [b.to_dict() for b in sbstore.bars],
        "mmvii_topo_dirs": targets.list_mmvii_topo_dirs(root),
        "mmvii_block_dirs": rig.list_mmvii_blocks(root),
    }


def _tool_analyze_image_quality(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    import numpy as np
    from . import quality as qualmod
    from .project import Project

    root = _req_dir(args)
    proj = Project.open(root)
    if not proj.images:
        proj.scan_images()
    band = str(args.get("band", "")).strip()
    imgs = [im for im in proj.images if not band or im.band == band]
    if not imgs:
        raise ValueError(f"No images found in {root}" + (f" for band {band!r}" if band else ""))

    results, errors = qualmod.analyze_images(root, [im.path for im in imgs])
    for im in proj.images:
        if im.path in results:
            im.quality = results[im.path].score

    disable_below = args.get("disable_below")
    disabled_paths: list[str] = []
    if disable_below is not None:
        thr = float(disable_below)
        for im in imgs:
            if im.quality is not None and im.quality < thr:
                im.enabled = False
                disabled_paths.append(im.path)

    qualmod.save_quality_report(root, results)
    proj.save()

    scores = [r.score for r in results.values()]
    ranked = sorted(results.values(), key=lambda r: r.score)
    return {
        "analyzed": len(results),
        "errors": errors[:20],
        "min_score": float(min(scores)) if scores else None,
        "median_score": float(np.median(scores)) if scores else None,
        "max_score": float(max(scores)) if scores else None,
        "disabled_below": disable_below,
        "disabled_count": len(disabled_paths),
        "disabled_images": disabled_paths[:50],
        "lowest_5": [{"path": r.path, "score": round(r.score, 4)} for r in ranked[:5]],
        "highest_5": [{"path": r.path, "score": round(r.score, 4)} for r in ranked[-5:]],
    }


def _tool_inspect_orientation(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    import numpy as np
    from . import mmvii_ori

    root = _req_dir(args)
    ori_name = str(args.get("orientation", "")).strip()
    oris = mmvii_ori.list_orientations(root)
    if not oris:
        raise FileNotFoundError(f"No MMVII orientations found under {root / 'MMVII-PhgrProj' / 'Ori'}")
    folder = next((d for d in oris if d.name == ori_name), None) if ori_name else oris[0]
    if folder is None:
        raise FileNotFoundError(f"Orientation {ori_name!r} not found; available: {[d.name for d in oris]}")

    ori = mmvii_ori.read_orientation(folder)
    centers = np.array([p.center for p in ori.poses], dtype=float) if ori.poses else np.empty((0, 3))
    bbox = None
    if len(centers):
        bbox = {
            "min": centers.min(axis=0).tolist(),
            "max": centers.max(axis=0).tolist(),
            "mean": centers.mean(axis=0).tolist(),
        }
    return {
        "name": ori.name,
        "folder": str(ori.folder),
        "pose_count": len(ori.poses),
        "calibrations": {
            k: {
                "width": c.width,
                "height": c.height,
                "f_px": c.f,
                "cx": c.cx,
                "cy": c.cy,
                "k1": c.k1,
                "k2": c.k2,
                "k3": c.k3,
                "p1": c.p1,
                "p2": c.p2,
            }
            for k, c in ori.calibrations.items()
        },
        "camera_centers_bbox": bbox,
        "sample_poses": [
            {
                "image": p.image,
                "calib": p.calib_name,
                "center": list(p.center),
                "ypr_deg": list(p.ypr) if p.ypr is not None else None,
            }
            for p in ori.poses[:10]
        ],
    }


def _tool_compare_orientations(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import compare as cmpmod

    root = _req_dir(args)
    ref_name = str(args.get("ref_orientation", "")).strip()
    other_name = str(args.get("other_orientation", "")).strip()
    if not ref_name or not other_name:
        raise ValueError("Both 'ref_orientation' and 'other_orientation' are required")
    ori_base = root / "MMVII-PhgrProj" / "Ori"
    ref_dir, other_dir = ori_base / ref_name, ori_base / other_name
    if not ref_dir.is_dir():
        raise FileNotFoundError(f"Orientation folder not found: {ref_dir}")
    if not other_dir.is_dir():
        raise FileNotFoundError(f"Orientation folder not found: {other_dir}")

    ref_pts = cmpmod.read_mmvii_ori(ref_dir)
    other_pts = cmpmod.read_mmvii_ori(other_dir)
    res = cmpmod.compare_centers(ref_pts, other_pts, label=other_name)
    return {
        "ref_orientation": ref_name,
        "other_orientation": other_name,
        "common_cameras": len(res.rows),
        "only_in_ref": len(res.only_ref),
        "only_in_other": len(res.only_other),
        "raw_rms_m": res.raw_rms,
        "residual_rms_m": res.residual_rms,
        "similarity_scale": res.similarity.scale if res.similarity else None,
        "summary": res.summary(),
    }


def _tool_clean_tiepoints(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import mmvii_ori, tiepoints as tpmod

    root = _req_dir(args)
    tp_name = str(args.get("tiepoint_set", "")).strip()
    ori_name = str(args.get("orientation", "")).strip()
    if not tp_name or not ori_name:
        raise ValueError("Both 'tiepoint_set' and 'orientation' are required")

    ori_dir = root / "MMVII-PhgrProj" / "Ori" / ori_name
    if not ori_dir.is_dir():
        raise FileNotFoundError(f"Orientation not found: {ori_dir}")

    ori = mmvii_ori.read_orientation(ori_dir)
    tp_set = tpmod.load_tiepoints(root, tp_name)
    metrics = tpmod.compute_tiepoint_metrics(tp_set, ori)

    new_name = str(args.get("out_set") or f"{tp_name}_clean").strip()
    cleaned, summary = tpmod.filter_tiepoints(
        tp_set,
        metrics,
        max_reprojection_error_px=args.get("max_reprojection_error_px"),
        max_reconstruction_uncertainty=args.get("max_reconstruction_uncertainty"),
        min_image_count=args.get("min_image_count"),
        max_projection_accuracy=args.get("max_projection_accuracy"),
        new_name=new_name,
    )
    dry_run = bool(args.get("dry_run", False))
    saved_path = None
    if not dry_run:
        saved_path = str(tpmod.save_tiepoints(root, cleaned))

    return {
        "input_set": tp_name,
        "output_set": new_name,
        "dry_run": dry_run,
        "saved_path": saved_path,
        "total_before": summary.total_before,
        "kept": summary.kept,
        "removed": summary.removed,
        "removed_by_criterion": summary.removed_by_criterion,
    }


def _tool_evaluate_scalebars(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import markers as markmod, mmvii_ori, targets as targmod
    from .project import Project

    root = _req_dir(args)
    proj = Project.open(root)
    sb_store = targmod.ScaleBarStore.load(root)

    # Optional add_bar mutation before evaluating
    add_bar = args.get("add_bar")
    if isinstance(add_bar, dict):
        sb_store.add(targmod.ScaleBar(
            point_a=str(add_bar["point_a"]),
            point_b=str(add_bar["point_b"]),
            distance_m=float(add_bar["distance_m"]),
            sigma_m=float(add_bar.get("sigma_m", 0.001)),
            enabled=bool(add_bar.get("enabled", True)),
        ))
        sb_store.save(root)

    ori = None
    ori_name = str(args.get("orientation", "")).strip()
    if ori_name:
        ori_dir = root / "MMVII-PhgrProj" / "Ori" / ori_name
        if not ori_dir.is_dir():
            raise FileNotFoundError(f"Orientation not found: {ori_dir}")
        ori = mmvii_ori.read_orientation(ori_dir)
    else:
        oris = mmvii_ori.list_orientations(root)
        if oris:
            ori = mmvii_ori.read_orientation(oris[0])

    mstore = markmod.MarkerStore.load(root)
    gcp_xyz: dict[str, tuple[float, float, float]] = {}
    for gset in proj.gcp_sets():
        for pt in gset.points:
            gcp_xyz.setdefault(pt.name, (pt.x, pt.y, pt.z))

    evals = targmod.evaluate_scalebars(sb_store.bars, ori, mstore, gcp_coords=gcp_xyz)

    obs_written = None
    obs_out = str(args.get("write_obs_path", "")).strip()
    if obs_out:
        obs_p = Path(obs_out)
        if not obs_p.is_absolute():
            obs_p = root / obs_p
        obs_written = str(targmod.write_mmvii_obs(sb_store.bars, obs_p))

    return {
        "orientation": ori.name if ori else None,
        "count": len(evals),
        "obs_written": obs_written,
        "scale_bars": [
            {
                "label": ev.scale_bar.label,
                "point_a": ev.scale_bar.point_a,
                "point_b": ev.scale_bar.point_b,
                "distance_m": ev.scale_bar.distance_m,
                "sigma_mm": round(ev.scale_bar.sigma_m * 1000.0, 3),
                "enabled": ev.scale_bar.enabled,
                "estimated_m": ev.estimated_m,
                "error_mm": ev.error_mm,
            }
            for ev in evals
        ],
    }


def _tool_estimate_rig_extrinsics(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import mmvii_ori, rig as rigmod
    from .project import Project

    root = _req_dir(args)
    proj = Project.open(root)
    if not proj.images:
        proj.scan_images()
    ori_name = str(args.get("orientation", "")).strip()
    oris = mmvii_ori.list_orientations(root)
    folder = next((d for d in oris if d.name == ori_name), None) if ori_name else (oris[0] if oris else None)
    if folder is None:
        raise FileNotFoundError(f"Orientation {ori_name!r} not found")

    ori = mmvii_ori.read_orientation(folder)
    master_band = str(args.get("master_band") or (proj.bands[0] if proj.bands else "")).strip()
    if not master_band:
        raise ValueError("Specify 'master_band' (project has no detected spectral bands)")

    exts = rigmod.estimate_rig_extrinsics(proj.captures, ori, master_band)
    return {
        "orientation": ori.name,
        "master_band": master_band,
        "slaves": [
            {
                "slave_band": ex.slave_band,
                "n_captures": ex.n_captures,
                "lever_arm_mm": [round(v * 1000.0, 3) for v in ex.lever_arm_m],
                "lever_arm_std_mm": [round(v, 3) for v in ex.lever_arm_std_mm],
                "boresight_deg": [round(v, 4) for v in ex.boresight_deg],
                "boresight_std_deg": round(ex.boresight_std_deg, 5),
            }
            for ex in exts
        ],
    }


def _tool_calibrate_reflectance(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import reflectance as reflmod
    from .project import Project

    root = _req_dir(args)
    panel_raw = str(args.get("panel_image", "")).strip()
    if not panel_raw:
        raise ValueError("Missing required 'panel_image' path")
    panel_path = Path(panel_raw)
    if not panel_path.is_absolute():
        panel_path = root / panel_path
    if not panel_path.is_file():
        raise FileNotFoundError(f"Panel image not found: {panel_path}")

    band = str(args.get("band", "")).strip()
    albedo = float(args.get("panel_albedo", reflmod.DEFAULT_PANEL_ALBEDO.get(band, 0.49)))
    use_dls = bool(args.get("use_sun_sensor", True))
    roi_in = args.get("roi")
    roi = tuple(int(v) for v in roi_in) if isinstance(roi_in, (list, tuple)) and len(roi_in) == 4 else None

    cal = reflmod.calibrate_panel_factor(panel_path, albedo, band=band, roi=roi)

    proj = Project.open(root)
    if not proj.images:
        proj.scan_images()
    rel_paths = args.get("images")
    if isinstance(rel_paths, list) and rel_paths:
        targets_list = [str(p) for p in rel_paths]
    else:
        targets_list = [
            im.path for im in proj.images
            if im.enabled and (not band or im.band == band)
            and (root / im.path).resolve() != panel_path.resolve()
        ]
    if not targets_list:
        raise ValueError(f"No enabled target images found for band {band!r}")

    out_root = str(args.get("out_dir", "Studio-Reflectance")).strip() or "Studio-Reflectance"
    out_dir = Path(out_root) if Path(out_root).is_absolute() else (root / out_root / (cal.band or "Band"))
    written, errors = reflmod.calibrate_band_images(
        root, targets_list, cal, out_dir, use_sun_sensor=use_dls,
    )
    return {
        "calibration": cal.to_dict(),
        "use_sun_sensor": use_dls,
        "output_dir": str(out_dir),
        "written_count": len(written),
        "written_sample": [str(p) for p in written[:10]],
        "errors": errors[:20],
    }


def _tool_evaluate_band_math(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    from . import reflectance as reflmod

    expr = str(args.get("expression", "")).strip()
    if expr in reflmod.INDEX_PRESETS:
        expr = reflmod.INDEX_PRESETS[expr]
    if not expr:
        raise ValueError("Provide 'expression' (e.g. 'NDVI' or '(NIR - Red) / (NIR + Red)')")

    band_paths = args.get("bands")
    if not isinstance(band_paths, dict) or not band_paths:
        raise ValueError("Provide 'bands' mapping band names to image paths (e.g. {'NIR': '...', 'Red': '...'})")

    scale = float(args.get("u16_scale", reflmod.REFLECTANCE_U16_SCALE))
    arrays: dict[str, np.ndarray] = {}
    for bname, raw_p in band_paths.items():
        p = Path(str(raw_p)).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Band image for {bname!r} not found: {p}")
        with Image.open(p) as img:
            arr = np.asarray(img)
        if arr.ndim == 3:
            arr = arr[..., 0]
        farr = arr.astype(np.float32)
        if arr.dtype == np.uint16 and scale > 0:
            farr = farr / np.float32(scale)
        arrays[str(bname)] = farr

    out = reflmod.evaluate_band_math(expr, arrays)
    finite = out[np.isfinite(out)]
    saved_path = None
    out_raw = str(args.get("out_path", "")).strip()
    if out_raw:
        dest = Path(out_raw).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out.astype(np.float32), mode="F").save(dest)
        saved_path = str(dest)

    return {
        "expression": expr,
        "shape": list(out.shape),
        "valid_pixels": int(finite.size),
        "total_pixels": int(out.size),
        "min": float(finite.min()) if finite.size else None,
        "median": float(np.median(finite)) if finite.size else None,
        "mean": float(finite.mean()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "saved_path": saved_path,
    }


def _tool_start_mmvii_job(args: dict[str, Any], jobs: JobManager) -> dict[str, Any]:
    from . import markers as markmod, mmvii_sfm, rig as rigmod, targets as targmod

    root = _req_dir(args)
    kind = str(args.get("kind", "")).strip()
    params = args.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("'params' must be a JSON object")
    wait = bool(args.get("wait", False))
    exe = str(args.get("mmvii_exe", "")).strip() or None

    if kind == "align_photos":
        allowed = {f.name for f in fields(mmvii_sfm.AlignConfig)}
        kw = {k: v for k, v in params.items() if k in allowed}
        if "degree" in kw and isinstance(kw["degree"], list):
            kw["degree"] = tuple(int(x) for x in kw["degree"][:3])
        cfg = mmvii_sfm.AlignConfig(**kw)

        def _fn(cancel, on_log):
            res = mmvii_sfm.run_align_pipeline(root, cfg, exe=exe, cancel=cancel, on_log=on_log)
            return {
                "steps": len(res.steps),
                "orientation": res.orientation.name if res.orientation else None,
                "poses": len(res.orientation.poses) if res.orientation else 0,
            }

    elif kind == "optimize_cameras":
        allowed = set(mmvii_sfm.OptimizeConfig.__dataclass_fields__)
        kw = {k: v for k, v in params.items() if k in allowed}
        cfg = mmvii_sfm.OptimizeConfig(**kw)

        def _fn(cancel, on_log):
            res = mmvii_sfm.run_optimize_cameras(root, cfg, exe=exe, cancel=cancel, on_log=on_log)
            return {
                "steps": len(res.steps),
                "orientation": res.orientation.name if res.orientation else None,
                "poses": len(res.orientation.poses) if res.orientation else 0,
            }

    elif kind == "generate_coded_targets":
        allowed = set(targmod.TargetEncodingConfig.__dataclass_fields__)
        cfg = targmod.TargetEncodingConfig(**{k: v for k, v in params.items() if k in allowed})

        def _fn(cancel, on_log):
            r1, r2 = targmod.generate_mmvii_targets(root, cfg, exe=exe, cancel=cancel, on_log=on_log)
            return {"encoding_rc": r1.returncode, "generate_rc": r2.returncode, "spec_file": cfg.out_full_spec}

    elif kind == "detect_coded_targets":
        allowed = set(targmod.TargetExtractConfig.__dataclass_fields__)
        cfg = targmod.TargetExtractConfig(**{k: v for k, v in params.items() if k in allowed})
        load_into_store = bool(params.get("import_to_marker_store", True))

        def _fn(cancel, on_log):
            res, obs = targmod.extract_mmvii_targets(root, cfg, exe=exe, cancel=cancel, on_log=on_log)
            if load_into_store and obs:
                ms = markmod.MarkerStore.load(root)
                for o in obs:
                    ms.set_obs(o)
                ms.save(root)
            return {
                "returncode": res.returncode,
                "detected_observations": len(obs),
                "imported_to_marker_store": bool(load_into_store and obs),
            }

    elif kind == "import_scalebars":
        topo_dir = str(params.get("topo_dir", "ScaleBars")).strip() or "ScaleBars"
        sb_store = targmod.ScaleBarStore.load(root)
        bars = list(sb_store.bars)

        def _fn(cancel, on_log):
            res = targmod.import_scalebars_to_mmvii(root, bars, topo_dir=topo_dir, exe=exe, cancel=cancel, on_log=on_log)
            return {"returncode": res.returncode, "topo_dir": topo_dir, "bars_exported": sum(1 for b in bars if b.enabled)}

    elif kind == "calibrate_rig":
        allowed = set(rigmod.RigBlockConfig.__dataclass_fields__)
        cfg = rigmod.RigBlockConfig(**{k: v for k, v in params.items() if k in allowed})

        def _fn(cancel, on_log):
            r1, r2 = rigmod.run_rig_calibration(root, cfg, exe=exe, cancel=cancel, on_log=on_log)
            return {"edit_rc": r1.returncode, "init_rc": r2.returncode, "block_out_dir": cfg.block_out_dir}

    else:
        raise ValueError(
            f"Unsupported job kind {kind!r}; expected one of: "
            "align_photos, optimize_cameras, generate_coded_targets, "
            "detect_coded_targets, import_scalebars, calibrate_rig"
        )

    return jobs.start(kind, str(root), _fn, wait=wait)


def _tool_job_status(args: dict[str, Any], jobs: JobManager) -> dict[str, Any]:
    job_id = str(args.get("job_id", "")).strip()
    tail_lines = int(args.get("tail_lines", 40))
    if not job_id:
        return {"jobs": jobs.list_all()}
    return jobs.get(job_id, tail_lines=tail_lines)


def _tool_job_cancel(args: dict[str, Any], jobs: JobManager) -> dict[str, Any]:
    job_id = str(args.get("job_id", "")).strip()
    if not job_id:
        raise ValueError("Missing required 'job_id'")
    return jobs.cancel(job_id)


def _tool_run_benchmarks(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import bench

    preset = str(args.get("preset", "small")).strip() or "small"
    cases_in = args.get("cases")
    cases = [str(c) for c in cases_in] if isinstance(cases_in, list) and cases_in else None
    return bench.run_suite(preset_name=preset, cases=cases)


# ---------------- Tier 2 Tool Implementations (Production, GIS & Reports) ----------------

def _resolve_proj_path(root: Path, raw: Any, default: Path | None = None) -> Path | None:
    s = str(raw or "").strip()
    if not s:
        return default
    p = Path(s).expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def _extract_xy_from_args(root: Path, args: dict[str, Any], *, coord_key: str, expected_kind: str) -> list[tuple[float, float]]:
    raw_coords = args.get(coord_key)
    if isinstance(raw_coords, list) and raw_coords:
        pts = [(float(pt[0]), float(pt[1])) for pt in raw_coords]
        return pts
    shape_name = str(args.get("shape_name", "")).strip()
    if shape_name:
        from . import shapes as shapesmod
        store = shapesmod.ShapeStore.load(root)
        match = next((s for s in store.shapes if s.name == shape_name or s.id == shape_name), None)
        if match is None:
            avail = [s.name for s in store.shapes]
            raise FileNotFoundError(f"Shape {shape_name!r} not found in project; available: {avail}")
        if expected_kind and match.kind != expected_kind:
            raise ValueError(f"Shape {shape_name!r} has kind {match.kind!r}, expected {expected_kind!r}")
        return [(float(pt[0]), float(pt[1])) for pt in match.coords]
    raise ValueError(f"Provide either {coord_key!r} (list of [x, y] pairs) or 'shape_name'")


def _tool_classify_ground_points(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import dense as densemod

    root = _req_dir(args)
    ply_in = _resolve_proj_path(root, args.get("ply_in"))
    if ply_in is None or not ply_in.is_file():
        raise FileNotFoundError(f"Input PLY point cloud not found: {ply_in}")
    default_out = root / densemod.STUDIO_PRODUCTS_DIR / f"{ply_in.stem}_classified.ply"
    ply_out = _resolve_proj_path(root, args.get("ply_out"), default=default_out)
    assert ply_out is not None
    cfg = densemod.GroundClassConfig(
        max_angle_deg=float(args.get("max_angle_deg", 10.0)),
        max_distance_m=float(args.get("max_distance_m", 1.0)),
        cell_size_m=float(args.get("cell_size_m", 50.0)),
        max_terrain_slope_deg=float(args.get("max_terrain_slope_deg", 10.0)),
        grid_step_m=float(args.get("grid_step_m", 0.0)),
    )
    provider = str(args.get("provider", "auto")).strip() or "auto"
    return densemod.classify_ground_points(ply_in, ply_out, cfg, provider=provider)


def _tool_build_dem(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import dense as densemod
    from .project import Project

    root = _req_dir(args)
    proj = Project.open(root)
    crs = proj.effective_crs()
    ply_in = _resolve_proj_path(root, args.get("ply_in"))
    if ply_in is None or not ply_in.is_file():
        raise FileNotFoundError(f"Input PLY point cloud not found: {ply_in}")
    out_dir = _resolve_proj_path(root, args.get("out_dir"), default=root / densemod.STUDIO_PRODUCTS_DIR)
    assert out_dir is not None
    classes_raw = args.get("classes") or ()
    classes = tuple(int(c) for c in classes_raw)
    cfg = densemod.DemConfig(
        label=str(args.get("label", "DSM")).strip() or "DSM",
        resolution=float(args.get("resolution", 0.0)),
        classes=classes,
        aggregation=str(args.get("aggregation", "max")).strip() or "max",
        interpolate=bool(args.get("interpolate", True)),
    )
    res = densemod.build_dem_from_cloud(ply_in, out_dir, crs, cfg)
    prod = res.get(cfg.label)
    return {
        "label": cfg.label,
        "out_dir": str(res.out_dir),
        "tif_path": str(prod.path(res.out_dir, "tif")) if prod else None,
        "preview_path": str(prod.path(res.out_dir, "preview")) if prod and "preview" in prod.files else None,
        "info": prod.info if prod else {},
        "classes": list(classes),
        "aggregation": cfg.aggregation,
    }


def _tool_generate_contours(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import dense as densemod

    root = _req_dir(args)
    dem_path = _resolve_proj_path(root, args.get("dem_path"))
    if dem_path is None or not dem_path.is_file():
        raise FileNotFoundError(f"Input DEM GeoTIFF not found: {dem_path}")
    out_path = _resolve_proj_path(
        root, args.get("out_path"), default=root / densemod.STUDIO_PRODUCTS_DIR / "contours.geojson"
    )
    assert out_path is not None
    min_v = args.get("min_elevation") if args.get("min_elevation") is not None else args.get("min_value")
    max_v = args.get("max_elevation") if args.get("max_elevation") is not None else args.get("max_value")
    cfg = densemod.ContourConfig(
        interval=float(args.get("interval", 1.0)),
        min_value=float(min_v) if min_v is not None else None,
        max_value=float(max_v) if max_v is not None else None,
    )
    provider = str(args.get("provider", "auto")).strip() or "auto"
    return densemod.generate_contours(dem_path, out_path, cfg, provider=provider)


def _tool_build_mesh(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import dense as densemod, mesh as meshmod

    root = _req_dir(args)
    dem_path = _resolve_proj_path(root, args.get("dem_path"))
    if dem_path is None or not dem_path.is_file():
        raise FileNotFoundError(f"Input DEM GeoTIFF not found: {dem_path}")
    out_obj = _resolve_proj_path(
        root, args.get("out_obj"), default=root / densemod.STUDIO_PRODUCTS_DIR / "surface_mesh.obj"
    )
    assert out_obj is not None
    ortho_tex = _resolve_proj_path(root, args.get("ortho_texture"))
    if ortho_tex is not None and not ortho_tex.is_file():
        raise FileNotFoundError(f"Ortho texture GeoTIFF not found: {ortho_tex}")
    stride = max(1, int(args.get("stride", 1)))
    return meshmod.build_mesh_from_dem(dem_path, out_obj, stride=stride, ortho_texture=ortho_tex)


def _tool_build_ortho(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import mmvii_ori, ortho as orthomod
    from .project import Project

    root = _req_dir(args)
    proj = Project.open(root)
    if not proj.images:
        proj.scan_images()
    crs = proj.effective_crs()

    ori_raw = str(args.get("ori_dir") or args.get("orientation") or "").strip()
    if ori_raw:
        ori_dir = _resolve_proj_path(root, ori_raw)
        if ori_dir is None or not ori_dir.is_dir():
            alt = root / "MMVII-PhgrProj" / "Ori" / ori_raw
            ori_dir = alt if alt.is_dir() else ori_dir
    else:
        oris = mmvii_ori.list_orientations(root)
        ori_dir = oris[0] if oris else None
    if ori_dir is None or not ori_dir.is_dir():
        raise FileNotFoundError(f"MMVII orientation folder not found: {ori_dir or '(none in project)'}")

    dem_path = _resolve_proj_path(root, args.get("dem_path"))
    if args.get("dem_path") and (dem_path is None or not dem_path.is_file()):
        raise FileNotFoundError(f"DEM GeoTIFF not found: {dem_path}")

    settings = orthomod.OrthoSettings(
        dem=dem_path,
        dem_label=str(args.get("dem_label") or (dem_path.stem if dem_path else "Plane")),
        height=float(args.get("height", 0.0)),
        resolution=float(args.get("resolution", 0.0)),
        resampling=str(args.get("resampling", orthomod.RESAMPLING[1])),
        occlusion_check=bool(args.get("occlusion_check", False)),
        color_balance=bool(args.get("color_balance", False)),
        multispectral=bool(args.get("multispectral", False)),
        use_reflectance=bool(args.get("use_reflectance", False)),
        spectral_indices=tuple(str(x) for x in (args.get("spectral_indices") or ())),
    )
    img_paths = [im.path for im in proj.images if im.enabled]
    res = orthomod.orthorectify_mmvii(
        ori_dir, root, crs, settings, image_paths=img_paths, images=proj.images,
    )
    return {
        "out_dir": str(res.out_dir),
        "multispectral": settings.multispectral,
        "use_reflectance": settings.use_reflectance,
        "products": [
            {
                "name": pr.name,
                "kind": pr.kind,
                "info": pr.info,
                "files": {k: str(res.out_dir / v) for k, v in pr.files.items()},
            }
            for pr in res.products
        ],
    }


def _tool_measure_elevation_profile(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    import numpy as np
    from . import shapes as shapesmod

    root = _req_dir(args)
    dem_path = _resolve_proj_path(root, args.get("dem_path"))
    if dem_path is None or not dem_path.is_file():
        raise FileNotFoundError(f"DEM GeoTIFF not found: {dem_path}")
    polyline = _extract_xy_from_args(root, args, coord_key="coords", expected_kind="polyline")
    n_samples = max(2, int(args.get("n_samples", 200)))
    prof = shapesmod.sample_elevation_profile(dem_path, polyline, n_samples=n_samples)
    include_samples = bool(args.get("include_samples", False))
    finite_z = prof.elevations[np.isfinite(prof.elevations)]
    out: dict[str, Any] = {
        "dem_path": str(dem_path),
        "vertex_count": len(polyline),
        "sample_count": int(len(prof.distances)),
        "valid_samples": int(finite_z.size),
        "length_2d_m": round(prof.length_2d, 4),
        "length_3d_m": round(prof.length_3d, 4),
        "min_z": prof.min_z,
        "max_z": prof.max_z,
        "elevation_gain_m": round(prof.elevation_gain, 4),
        "elevation_loss_m": round(prof.elevation_loss, 4),
    }
    if include_samples:
        out["distances"] = [round(float(d), 4) for d in prof.distances]
        out["elevations"] = [float(z) if math.isfinite(float(z)) else None for z in prof.elevations]
    return out


def _tool_measure_stockpile_volume(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import shapes as shapesmod

    root = _req_dir(args)
    dem_path = _resolve_proj_path(root, args.get("dem_path"))
    if dem_path is None or not dem_path.is_file():
        raise FileNotFoundError(f"DEM GeoTIFF not found: {dem_path}")
    polygon = _extract_xy_from_args(root, args, coord_key="polygon", expected_kind="polygon")
    base_mode = str(args.get("base_mode", "best_fit_plane")).strip() or "best_fit_plane"
    custom_level = float(args.get("custom_level", 0.0))
    rep = shapesmod.compute_stockpile_volume(
        dem_path, polygon, base_mode=base_mode, custom_level=custom_level,
    )
    return {
        "dem_path": str(dem_path),
        "base_mode": rep.base_mode,
        "cut_volume_m3": round(rep.cut_volume, 4),
        "fill_volume_m3": round(rep.fill_volume, 4),
        "net_volume_m3": round(rep.net_volume, 4),
        "area_2d_m2": round(rep.area_2d, 4),
        "area_3d_m2": round(rep.area_3d, 4),
        "perimeter_m": round(rep.perimeter, 4),
        "min_z": rep.min_z,
        "mean_z": rep.mean_z,
        "max_z": rep.max_z,
        "pixel_count": rep.pixel_count,
        "pixel_resolution_m": rep.pixel_resolution,
    }


def _tool_manage_shapes(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import dense as densemod, shapes as shapesmod
    from .project import Project

    root = _req_dir(args)
    action = str(args.get("action", "list")).strip().lower()
    store = shapesmod.ShapeStore.load(root)

    if action == "list":
        return {
            "count": len(store.shapes),
            "shapes": [s.to_dict() for s in store.shapes],
        }

    if action == "add":
        name = str(args.get("name", "")).strip()
        kind = str(args.get("kind", "")).strip().lower()
        coords_raw = args.get("coords")
        if not name or kind not in ("point", "polyline", "polygon"):
            raise ValueError("action='add' requires 'name' and 'kind' ('point', 'polyline', or 'polygon')")
        if not isinstance(coords_raw, list) or not coords_raw:
            raise ValueError("action='add' requires non-empty 'coords' list of [x, y] or [x, y, z] tuples")
        coords = [tuple(float(v) for v in pt) for pt in coords_raw]
        layer = str(args.get("layer", "Default")).strip() or "Default"
        attrs = args.get("attributes") if isinstance(args.get("attributes"), dict) else None
        sh = store.add(name, kind, coords, layer=layer, attributes=attrs)
        store.save()
        return {"added": sh.to_dict(), "count": len(store.shapes)}

    if action == "remove":
        target = str(args.get("shape_id") or args.get("name") or "").strip()
        if not target:
            raise ValueError("action='remove' requires 'shape_id' or 'name'")
        match = next((s for s in store.shapes if s.id == target or s.name == target), None)
        if match is None:
            return {"removed": False, "target": target, "count": len(store.shapes)}
        removed = store.remove(match.id)
        store.save()
        return {"removed": removed, "shape_id": match.id, "name": match.name, "count": len(store.shapes)}

    if action == "export_geojson":
        out_path = _resolve_proj_path(
            root, args.get("out_path"), default=root / densemod.STUDIO_PRODUCTS_DIR / "shapes.geojson"
        )
        assert out_path is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        epsg = Project.open(root).effective_crs().to_epsg()
        written = store.export_geojson(out_path, epsg=epsg)
        return {"exported": str(written), "format": "geojson", "count": len(store.shapes), "epsg": epsg}

    if action == "export_dxf":
        out_path = _resolve_proj_path(
            root, args.get("out_path"), default=root / densemod.STUDIO_PRODUCTS_DIR / "shapes.dxf"
        )
        assert out_path is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written = store.export_dxf(out_path)
        return {"exported": str(written), "format": "dxf", "count": len(store.shapes)}

    raise ValueError(
        f"Unsupported shapes action {action!r}; expected one of: list, add, remove, export_geojson, export_dxf"
    )


def _tool_run_batch_plan(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import batch as batchmod

    root = _req_dir(args)
    plan_raw = args.get("plan_path")
    steps_raw = args.get("steps")
    if plan_raw:
        plan_path = _resolve_proj_path(root, plan_raw)
        if plan_path is None or not plan_path.is_file():
            raise FileNotFoundError(f"Batch plan JSON not found: {plan_path}")
        plan = batchmod.BatchPlan.load(plan_path)
    elif isinstance(steps_raw, list) and steps_raw:
        steps = [
            batchmod.BatchStep(
                task=str(s["task"]),
                params=dict(s.get("params") or {}),
                enabled=bool(s.get("enabled", True)),
                label=str(s.get("label", "")),
            )
            for s in steps_raw
        ]
        plan = batchmod.BatchPlan(
            steps=steps,
            stop_on_error=bool(args.get("stop_on_error", True)),
        )
    else:
        raise ValueError("Provide either 'plan_path' (JSON file) or 'steps' (list of batch step objects)")

    if "stop_on_error" in args:
        plan.stop_on_error = bool(args["stop_on_error"])

    res = batchmod.run_batch(root, plan)
    return {
        "project_root": res.project_root,
        "ok": res.ok,
        "elapsed_s": round(res.total_s, 3),
        "steps": [
            {
                "index": st.index,
                "task": st.task,
                "label": st.label,
                "status": st.status,
                "elapsed_s": round(st.elapsed_s, 3),
                "output": _json_safe(st.output),
                "error": st.error,
            }
            for st in res.steps
        ],
    }


def _tool_generate_pdf_report(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import dense as densemod, report as reportmod

    root = _req_dir(args)
    out_pdf = _resolve_proj_path(
        root, args.get("out_pdf"), default=root / densemod.STUDIO_PRODUCTS_DIR / "processing_report.pdf"
    )
    assert out_pdf is not None
    opt = reportmod.ReportOptions(
        title=str(args.get("title") or f"MMVII Studio Report — {root.name}"),
        description=str(args.get("description") or ""),
    )
    return reportmod.generate_pdf_report(root, out_pdf, opt)


def _tool_suggest_workflow(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import wizard as wizmod

    root = _req_dir(args)
    max_scan = max(1, int(args.get("max_scan", 120)))
    rec = wizmod.classify_project_folder(root, max_scan=max_scan)
    override = str(args.get("workflow_override", "")).strip()
    if override:
        rec = wizmod.build_recommendation_for_workflow(
            override, rec.scan, confidence="user-selected", signals=rec.signals,
        )
    if bool(args.get("apply_setup", False)):
        wizmod.apply_wizard_setup(
            root,
            rec,
            apply_crs=bool(args.get("apply_crs", True)),
            save_batch_plan=bool(args.get("save_batch_plan", False)),
            scan_images=False,
        )
    return rec.to_dict()


def _tool_inspect_tls_scans(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import lidar as lidarmod

    target = Path(str(args.get("path") or args.get("project_dir") or "")).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")

    files = [target] if target.is_file() else lidarmod.discover_tls_files(target)
    entries: list[dict[str, Any]] = []
    for f in files:
        ext = f.suffix.lower()
        if ext == ".e57":
            summary = lidarmod.inspect_e57(f)
            scans_out = []
            for s in summary.scans:
                scans_out.append({
                    "index": s.index,
                    "guid": s.guid,
                    "name": s.name,
                    "description": s.description,
                    "point_count": s.point_count,
                    "rows": s.rows,
                    "cols": s.cols,
                    "is_structured": s.is_structured,
                    "pose_translation": list(s.pose_translation),
                    "pose_quaternion_wxyz": list(s.pose_quaternion_wxyz),
                    "cartesian_bounds": list(s.cartesian_bounds) if s.cartesian_bounds else None,
                    "sensor_vendor": s.sensor_vendor,
                    "sensor_model": s.sensor_model,
                    "sensor_serial": s.sensor_serial,
                    "fields": list(s.fields),
                })
            station = summary.scans[0].name if summary.scans else f.stem
            entries.append({
                "path": str(f),
                "format": "e57",
                "version": f"{summary.major_version}.{summary.minor_version}",
                "file_size_bytes": summary.file_size_bytes,
                "total_points": summary.total_points,
                "scan_count": len(summary.scans),
                "scans": scans_out,
                "suggested_import_tls_args": lidarmod.build_import_tls_args(f, station, station),
            })
        else:
            cloud = lidarmod.load_tls_cloud(f, max_points=int(args.get("max_points", 100000)))
            lo, hi = cloud.bounds()
            entries.append({
                "path": str(f),
                "format": ext.lstrip("."),
                "point_count": cloud.count,
                "has_colors": cloud.colors is not None,
                "has_intensity": cloud.intensity is not None,
                "bounds_min": [round(float(v), 6) for v in lo],
                "bounds_max": [round(float(v), 6) for v in hi],
                "suggested_import_tls_args": lidarmod.build_import_tls_args(f, f.stem, f.stem),
            })
    return {"target": str(target), "file_count": len(entries), "files": entries}


def _tool_align_tls_clouds(args: dict[str, Any], _jobs: JobManager) -> dict[str, Any]:
    from . import lidar as lidarmod

    src_path = Path(str(args["source_cloud"])).expanduser()
    ref_path = Path(str(args["reference_cloud"])).expanduser()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source cloud not found: {src_path}")
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference cloud not found: {ref_path}")

    src_cloud = lidarmod.load_tls_cloud(src_path)
    ref_cloud = lidarmod.load_tls_cloud(ref_path)
    res = lidarmod.align_tls_to_reference(
        src_cloud.xyz,
        ref_cloud.xyz,
        allow_scale=bool(args.get("allow_scale", False)),
        max_iterations=int(args.get("max_iterations", 40)),
        trim_fraction=float(args.get("trim_fraction", 0.85)),
        max_correspondence_dist=(
            float(args["max_correspondence_dist"])
            if args.get("max_correspondence_dist") is not None else None
        ),
    )

    if args.get("out_ply") or args.get("out_mat4x4") or args.get("out_sim3"):
        res.require_exportable()
    if args.get("out_mat4x4") and args.get("allow_scale"):
        raise ValueError("MMVII InitTLS requires a rigid pose. Use out_sim3 or out_ply with allow_scale.")

    out: dict[str, Any] = {
        "source_cloud": str(src_path),
        "reference_cloud": str(ref_path),
        "allow_scale": bool(args.get("allow_scale", False)),
        "scale": res.scale,
        "translation": res.translation.tolist(),
        "rotation": res.rotation.tolist(),
        "matrix_4x4": res.matrix_4x4.tolist(),
        "rms_before": res.rms_before,
        "rms_after": res.rms_after,
        "median_error": res.median_error,
        "inlier_count": res.inlier_count,
        "iterations": res.iterations,
        "converged": res.converged,
    }
    if args.get("out_ply"):
        out_ply = Path(str(args["out_ply"])).expanduser()
        aligned_xyz = res.transform_points(src_cloud.xyz)
        lidarmod.export_ply_cloud(out_ply, aligned_xyz, colors=src_cloud.colors, intensity=src_cloud.intensity)
        out["out_ply"] = str(out_ply)
    if args.get("out_sim3"):
        out["out_sim3"] = str(res.write_sim3(Path(str(args["out_sim3"])).expanduser()))
    if args.get("out_mat4x4"):
        out_mat = Path(str(args["out_mat4x4"])).expanduser()
        res.write_init_tls_pose(out_mat)
        out["out_mat4x4"] = str(out_mat)
    return out


# ---------------- Tool Registry (Schemas + Dispatch) ----------------

TOOL_SPECS: list[tuple[dict[str, Any], Callable[[dict[str, Any], JobManager], dict[str, Any]]]] = [
    (
        {
            "name": "studio_doctor",
            "description": "Check detected MMVII binary & resource health, RTKLIB, Metashape, PROJ, and Python environment.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        _tool_studio_doctor,
    ),
    (
        {
            "name": "project_inspect",
            "description": "Inspect an MMVII Studio project folder: CRS, images, captures, bands, cameras, GCP sets, MMVII orientations, tie points, markers, scale bars, topometry, and rigid rig blocks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Absolute path to the project folder."},
                    "scan": {"type": "boolean", "description": "Force a fresh EXIF/XMP image scan (default false; auto-scans if no images cached)."},
                    "save": {"type": "boolean", "description": "Persist studio.json after scanning (default true)."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_project_inspect,
    ),
    (
        {
            "name": "analyze_image_quality",
            "description": "Compute native sharpness quality scores (Tenengrad + Laplacian) across project images and optionally disable blurry frames below a threshold.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Project folder path."},
                    "band": {"type": "string", "description": "Optional spectral band filter (e.g. 'NIR', 'Red')."},
                    "disable_below": {"type": "number", "description": "Optional quality threshold (e.g. 0.50); images below this are disabled in studio.json."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_analyze_image_quality,
    ),
    (
        {
            "name": "inspect_orientation",
            "description": "Read an MMVII orientation folder (MMVII-PhgrProj/Ori/<name>) and return camera pose counts, bounding box, and internal calibration parameters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "orientation": {"type": "string", "description": "Orientation folder name under MMVII-PhgrProj/Ori/ (defaults to first found)."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_inspect_orientation,
    ),
    (
        {
            "name": "compare_orientations",
            "description": "Compare camera centers between two MMVII orientations, reporting raw RMS and 7-parameter similarity-transform residual RMS (m).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "ref_orientation": {"type": "string", "description": "Reference orientation name."},
                    "other_orientation": {"type": "string", "description": "Orientation name to compare against reference."},
                },
                "required": ["project_dir", "ref_orientation", "other_orientation"],
            },
        },
        _tool_compare_orientations,
    ),
    (
        {
            "name": "clean_tiepoints",
            "description": "Triangulate a Studio tie-point set against an MMVII orientation and filter tracks by reprojection error, reconstruction uncertainty, image count, and projection accuracy.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "tiepoint_set": {"type": "string", "description": "Name of Studio tie-point set under Studio-TiePoints/."},
                    "orientation": {"type": "string", "description": "MMVII orientation name under MMVII-PhgrProj/Ori/."},
                    "out_set": {"type": "string", "description": "Output set name (defaults to <tiepoint_set>_clean)."},
                    "max_reprojection_error_px": {"type": "number"},
                    "max_reconstruction_uncertainty": {"type": "number"},
                    "min_image_count": {"type": "integer"},
                    "max_projection_accuracy": {"type": "number"},
                    "dry_run": {"type": "boolean", "description": "Preview counts without writing cleaned set."},
                },
                "required": ["project_dir", "tiepoint_set", "orientation"],
            },
        },
        _tool_clean_tiepoints,
    ),
    (
        {
            "name": "evaluate_scalebars",
            "description": "Evaluate persistent Studio scale bars against an MMVII orientation + MarkerStore (3D triangulated distance and mm error), optionally adding a bar or writing a COMP3D .obs file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "orientation": {"type": "string", "description": "Optional MMVII orientation name."},
                    "add_bar": {
                        "type": "object",
                        "description": "Optional new scale bar to add and save before evaluating.",
                        "properties": {
                            "point_a": {"type": "string"},
                            "point_b": {"type": "string"},
                            "distance_m": {"type": "number"},
                            "sigma_m": {"type": "number"},
                        },
                        "required": ["point_a", "point_b", "distance_m"],
                    },
                    "write_obs_path": {"type": "string", "description": "Optional .obs output path for MMVII ImportOBS."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_evaluate_scalebars,
    ),
    (
        {
            "name": "estimate_rig_extrinsics",
            "description": "Estimate multispectral rigid rig master-to-slave lever arms (mm) and boresight angles (deg) from an MMVII orientation across multi-band captures.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "orientation": {"type": "string"},
                    "master_band": {"type": "string", "description": "Master band name (e.g. 'Blue')."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_estimate_rig_extrinsics,
    ),
    (
        {
            "name": "calibrate_reflectance",
            "description": "Run native MicaSense/DJI radiometric & reflectance calibration (black level, vignette, exposure/gain, panel ROI, DLS sun sensor) writing 16-bit reflectance TIFFs (32768 = 100%).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "panel_image": {"type": "string", "description": "Path to calibrated reflectance panel image (absolute or relative to project_dir)."},
                    "band": {"type": "string", "description": "Band name to calibrate (e.g. 'NIR', 'Red')."},
                    "panel_albedo": {"type": "number", "description": "Known panel albedo in (0, 1] (default 0.49)."},
                    "use_sun_sensor": {"type": "boolean", "description": "Apply DLS irradiance compensation (default true)."},
                    "out_dir": {"type": "string", "description": "Output root folder (default Studio-Reflectance)."},
                    "images": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit list of relative image paths."},
                },
                "required": ["project_dir", "panel_image"],
            },
        },
        _tool_calibrate_reflectance,
    ),
    (
        {
            "name": "evaluate_band_math",
            "description": "Safely evaluate a spectral index preset ('NDVI', 'NDRE', 'GNDVI', 'SAVI', 'OSAVI', 'EVI2') or custom AST-validated formula over single-band images, optionally writing a float32 TIFF.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Preset name (e.g. 'NDVI') or formula (e.g. '(NIR - Red) / (NIR + Red)')."},
                    "bands": {"type": "object", "description": "Mapping of band variable name -> image file path.", "additionalProperties": {"type": "string"}},
                    "u16_scale": {"type": "number", "description": "Divisor for uint16 reflectance TIFFs (default 32768.0)."},
                    "out_path": {"type": "string", "description": "Optional output float32 TIFF path."},
                },
                "required": ["expression", "bands"],
            },
        },
        _tool_evaluate_band_math,
    ),
    (
        {
            "name": "start_mmvii_job",
            "description": "Start a native MMVII photogrammetry job (asynchronously by default so long jobs never time out; pass wait=true for short jobs). Supported kinds: align_photos, optimize_cameras, generate_coded_targets, detect_coded_targets, import_scalebars, calibrate_rig.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": [
                            "align_photos",
                            "optimize_cameras",
                            "generate_coded_targets",
                            "detect_coded_targets",
                            "import_scalebars",
                            "calibrate_rig",
                        ],
                    },
                    "params": {"type": "object", "description": "Kind-specific configuration parameters matching the MMVII Studio dataclass fields."},
                    "wait": {"type": "boolean", "description": "If true, block until the MMVII job completes (default false)."},
                    "mmvii_exe": {"type": "string", "description": "Optional explicit path to the MMVII binary."},
                },
                "required": ["project_dir", "kind"],
            },
        },
        _tool_start_mmvii_job,
    ),
    (
        {
            "name": "job_status",
            "description": "Check the state, elapsed time, result, and tail log lines of an MMVII job started via start_mmvii_job (omit job_id to list all jobs).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "tail_lines": {"type": "integer", "description": "Number of recent log lines to return (default 40)."},
                },
            },
        },
        _tool_job_status,
    ),
    (
        {
            "name": "job_cancel",
            "description": "Cancel a running MMVII background job cleanly.",
            "inputSchema": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
            },
        },
        _tool_job_cancel,
    ),
    (
        {
            "name": "run_benchmarks",
            "description": "Run the timed MMVII Studio performance benchmark suite (small, ci, or medium preset) and return wall-clock latency, throughput, and budget status.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": {"type": "string", "enum": ["small", "ci", "medium"], "description": "Benchmark workload preset (default 'small')."},
                    "cases": {"type": "array", "items": {"type": "string"}, "description": "Optional subset of benchmark case names."},
                },
            },
        },
        _tool_run_benchmarks,
    ),
    (
        {
            "name": "classify_ground_points",
            "description": "Classify ground (ASPRS class 2) vs non-ground points in a PLY point cloud using PDAL SMRF (when installed) or the native NumPy progressive morphological filter.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "ply_in": {"type": "string", "description": "Input PLY point cloud path (relative to project_dir or absolute)."},
                    "ply_out": {"type": "string", "description": "Optional output classified PLY path (default Studio-Products/<stem>_classified.ply)."},
                    "provider": {"type": "string", "enum": ["auto", "pdal", "native"], "description": "Ground classification backend (default 'auto')."},
                    "max_angle_deg": {"type": "number", "description": "Max terrain slope angle in degrees (default 10.0)."},
                    "max_distance_m": {"type": "number", "description": "Max elevation above ground surface in meters (default 1.0)."},
                    "cell_size_m": {"type": "number", "description": "Max morphological window width in meters (default 50.0)."},
                    "max_terrain_slope_deg": {"type": "number", "description": "Max regional slope angle in degrees (default 10.0)."},
                    "grid_step_m": {"type": "number", "description": "Optional grid step in meters (0 = auto)."},
                },
                "required": ["project_dir", "ply_in"],
            },
        },
        _tool_classify_ground_points,
    ),
    (
        {
            "name": "build_dem",
            "description": "Rasterize a PLY point cloud into a GeoTIFF DSM or DTM (filter by ASPRS classes=[2] for bare-earth DTM).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "ply_in": {"type": "string", "description": "Input PLY point cloud path."},
                    "out_dir": {"type": "string", "description": "Output folder (default Studio-Products)."},
                    "label": {"type": "string", "description": "Product label, e.g. 'DSM' or 'DTM' (default 'DSM')."},
                    "resolution": {"type": "number", "description": "Ground sample distance in CRS units (0 = auto)."},
                    "classes": {"type": "array", "items": {"type": "integer"}, "description": "Optional ASPRS class filter (e.g. [2] for ground-only DTM)."},
                    "aggregation": {"type": "string", "enum": ["max", "mean", "min"], "description": "Per-cell Z aggregation (default 'max')."},
                    "interpolate": {"type": "boolean", "description": "Fill small empty holes by interpolation (default true)."},
                },
                "required": ["project_dir", "ply_in"],
            },
        },
        _tool_build_dem,
    ),
    (
        {
            "name": "generate_contours",
            "description": "Extract elevation contour lines from a DEM GeoTIFF into GeoJSON or DXF.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "dem_path": {"type": "string", "description": "Input DEM GeoTIFF path."},
                    "out_path": {"type": "string", "description": "Output .geojson or .dxf path (default Studio-Products/contours.geojson)."},
                    "interval": {"type": "number", "description": "Contour elevation interval in meters (default 1.0)."},
                    "min_elevation": {"type": "number", "description": "Optional minimum contour elevation."},
                    "max_elevation": {"type": "number", "description": "Optional maximum contour elevation."},
                    "provider": {"type": "string", "enum": ["auto", "gdal", "native"], "description": "Contour extraction backend (default 'auto')."},
                },
                "required": ["project_dir", "dem_path"],
            },
        },
        _tool_generate_contours,
    ),
    (
        {
            "name": "build_mesh",
            "description": "Generate a 2.5D Wavefront OBJ (+ optional MTL/PNG texture) surface mesh from a DEM GeoTIFF.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "dem_path": {"type": "string", "description": "Input DEM GeoTIFF path."},
                    "out_obj": {"type": "string", "description": "Output .obj path (default Studio-Products/surface_mesh.obj)."},
                    "stride": {"type": "integer", "description": "Grid decimation stride >= 1 (default 1)."},
                    "ortho_texture": {"type": "string", "description": "Optional orthomosaic GeoTIFF path to drape as UV texture."},
                },
                "required": ["project_dir", "dem_path"],
            },
        },
        _tool_build_mesh,
    ),
    (
        {
            "name": "build_ortho",
            "description": "Orthorectify MMVII oriented images onto a DEM or plane — supports RGB/single-band True-Ortho (with occlusion check & color balancing) AND full multi-band multispectral rig orthomosaic with calibrated reflectance and NDVI/NDRE/GNDVI index GeoTIFFs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "orientation": {"type": "string", "description": "MMVII orientation folder name or path (defaults to first orientation in project)."},
                    "dem_path": {"type": "string", "description": "Optional DEM GeoTIFF path (omit for horizontal plane at 'height')."},
                    "dem_label": {"type": "string", "description": "Label embedded in output filename (e.g. 'DSM')."},
                    "height": {"type": "number", "description": "Plane elevation when dem_path is omitted (default 0.0)."},
                    "resolution": {"type": "number", "description": "Output GSD in meters (0 = auto)."},
                    "resampling": {"type": "string", "enum": ["Nearest", "Bilinear", "Bicubic"], "description": "Pixel resampling mode (default 'Bilinear')."},
                    "occlusion_check": {"type": "boolean", "description": "Enable DEM ray-visibility occlusion check for True-Ortho (default false)."},
                    "color_balance": {"type": "boolean", "description": "Enable per-camera gain/offset radiometric balancing (default false)."},
                    "multispectral": {"type": "boolean", "description": "Assemble multi-band multispectral rig orthomosaic on shared seamlines (default false)."},
                    "use_reflectance": {"type": "boolean", "description": "Substitute calibrated 16-bit reflectance TIFFs from Studio-Reflectance/ (default false)."},
                    "spectral_indices": {"type": "array", "items": {"type": "string"}, "description": "Spectral index presets or formulas to compute from multispectral ortho (e.g. ['NDVI', 'NDRE', 'GNDVI'])."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_build_ortho,
    ),
    (
        {
            "name": "measure_elevation_profile",
            "description": "Sample a DEM GeoTIFF along a polyline (given as inline [[x, y], ...] coordinates or a named project shape) and return 2D/3D length, min/max elevation, and gain/loss.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "dem_path": {"type": "string", "description": "DEM GeoTIFF path."},
                    "coords": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Inline polyline vertices [[x, y], ...]."},
                    "shape_name": {"type": "string", "description": "Alternative to coords: name or ID of a saved polyline shape in ShapeStore."},
                    "n_samples": {"type": "integer", "description": "Number of evenly spaced samples along the polyline (default 200)."},
                    "include_samples": {"type": "boolean", "description": "Include full distances and elevations arrays in output (default false)."},
                },
                "required": ["project_dir", "dem_path"],
            },
        },
        _tool_measure_elevation_profile,
    ),
    (
        {
            "name": "measure_stockpile_volume",
            "description": "Compute cut, fill, and net volumes plus 2D/3D area over a closed polygon (inline [[x, y], ...] or named project shape) on a DEM GeoTIFF.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "dem_path": {"type": "string", "description": "DEM GeoTIFF path."},
                    "polygon": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Inline polygon vertices [[x, y], ...]."},
                    "shape_name": {"type": "string", "description": "Alternative to polygon: name or ID of a saved polygon shape in ShapeStore."},
                    "base_mode": {"type": "string", "enum": ["best_fit_plane", "mean_level", "min_level", "custom_level"], "description": "Reference base surface mode (default 'best_fit_plane')."},
                    "custom_level": {"type": "number", "description": "Base elevation when base_mode='custom_level'."},
                },
                "required": ["project_dir", "dem_path"],
            },
        },
        _tool_measure_stockpile_volume,
    ),
    (
        {
            "name": "manage_shapes",
            "description": "List, add, remove, or export (GeoJSON / DXF) persistent 2D/3D vector shapes stored in the project's ShapeStore.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "action": {"type": "string", "enum": ["list", "add", "remove", "export_geojson", "export_dxf"]},
                    "name": {"type": "string", "description": "Shape name (for add or remove)."},
                    "shape_id": {"type": "string", "description": "Shape ID (for remove)."},
                    "kind": {"type": "string", "enum": ["point", "polyline", "polygon"], "description": "Shape geometry kind (for add)."},
                    "coords": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Vertex coordinates [[x, y], ...] or [[x, y, z], ...] (for add)."},
                    "layer": {"type": "string", "description": "Layer name (default 'Default')."},
                    "attributes": {"type": "object", "description": "Optional custom key/value attributes (for add)."},
                    "out_path": {"type": "string", "description": "Export path (for export_geojson or export_dxf)."},
                },
                "required": ["project_dir", "action"],
            },
        },
        _tool_manage_shapes,
    ),
    (
        {
            "name": "run_batch_plan",
            "description": "Execute a multi-step MMVII Studio BatchPlan sequentially from a saved JSON plan file or an inline list of steps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "plan_path": {"type": "string", "description": "Path to a saved BatchPlan JSON file (relative to project_dir or absolute)."},
                    "name": {"type": "string", "description": "Plan name when providing inline 'steps'."},
                    "steps": {
                        "type": "array",
                        "description": "Inline list of batch steps ({task, params, enabled?, label?}).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": {"type": "string"},
                                "params": {"type": "object"},
                                "enabled": {"type": "boolean"},
                                "label": {"type": "string"},
                            },
                            "required": ["task"],
                        },
                    },
                    "stop_on_error": {"type": "boolean", "description": "Abort remaining steps on first failure (default true)."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_run_batch_plan,
    ),
    (
        {
            "name": "generate_pdf_report",
            "description": "Generate a multi-page Metashape-style PDF Processing Report summarizing project cameras, calibration, tie points, GCPs, products, and survey overview.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string"},
                    "out_pdf": {"type": "string", "description": "Output PDF path (default Studio-Products/processing_report.pdf)."},
                    "title": {"type": "string", "description": "Report title."},
                    "description": {"type": "string", "description": "Optional project notes / description."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_generate_pdf_report,
    ),
    (
        {
            "name": "suggest_workflow",
            "description": "Inspect photo EXIF/XMP metadata and companion files (.csv, .MRK, RINEX, .e57, .las/.laz, .ply, blank background photo) to classify the photogrammetry/LiDAR shoot and return recommended CRS, ordered steps, and a tailored BatchPlan.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": {"type": "string", "description": "Folder containing photos or scans to classify."},
                    "max_scan": {"type": "integer", "description": "Max images to sample for metadata inspection (default 120)."},
                    "workflow_override": {"type": "string", "description": "Optional explicit workflow_id to generate steps/plan for instead of auto-detection."},
                    "apply_setup": {"type": "boolean", "description": "If true, persist recommended CRS (and optional batch_plan.json) into project_dir (default false)."},
                    "apply_crs": {"type": "boolean", "description": "With apply_setup=true, write recommended CRS to studio.json (default true)."},
                    "save_batch_plan": {"type": "boolean", "description": "With apply_setup=true, write suggested batch_plan.json into project_dir (default false)."},
                },
                "required": ["project_dir"],
            },
        },
        _tool_suggest_workflow,
    ),
    (
        {
            "name": "inspect_tls_scans",
            "description": "Inspect ASTM E57 (.e57) terrestrial laser scans or PLY/PTS/XYZ point clouds (or scan a directory), returning station GUIDs, sensor models, quaternion poses, bounds, point counts, and suggested MMVII ImportTLS CLI args.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to a .e57/.ply/.pts/.xyz file or folder containing TLS scans."},
                    "project_dir": {"type": "string", "description": "Alias for path when scanning a project folder."},
                    "max_points": {"type": "integer", "description": "Max points to sample when inspecting PLY/ASCII clouds (default 100000)."},
                },
            },
        },
        _tool_inspect_tls_scans,
    ),
    (
        {
            "name": "align_tls_clouds",
            "description": "Co-register a source TLS or SfM point cloud (.ply/.pts/.xyz) onto a reference cloud using trimmed Kabsch (6-DoF rigid) or Umeyama (7-DoF Sim3) ICP, optionally exporting an aligned PLY, Studio Sim3 or rigid MMVII pose.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_cloud": {"type": "string", "description": "Path to the source point cloud to align (.ply/.pts/.xyz)."},
                    "reference_cloud": {"type": "string", "description": "Path to the target/reference point cloud (.ply/.pts/.xyz)."},
                    "allow_scale": {"type": "boolean", "description": "Estimate uniform scale (7-DoF Sim3) for unscaled No-GPS photo clouds (default false)."},
                    "max_iterations": {"type": "integer", "description": "Max ICP iterations (default 40)."},
                    "trim_fraction": {"type": "number", "description": "Fraction of closest correspondences kept per iteration (default 0.85)."},
                    "max_correspondence_dist": {"type": "number", "description": "Optional max distance cutoff for correspondences."},
                    "out_ply": {"type": "string", "description": "Optional path to write the transformed source cloud (.ply)."},
                    "out_mat4x4": {"type": "string", "description": "Rigid reference-to-scanner pose for InitTLS (InvMat4x4=false). Requires allow_scale=false."},
                    "out_sim3": {"type": "string", "description": "Studio source-to-reference matrix including scale. Not for MMVII InitTLS."},
                },
                "required": ["source_cloud", "reference_cloud"],
            },
        },
        _tool_align_tls_clouds,
    ),
]

TOOL_HANDLERS: dict[str, Callable[[dict[str, Any], JobManager], dict[str, Any]]] = {
    spec["name"]: fn for spec, fn in TOOL_SPECS
}


# ---------------- Resources & Prompts ----------------

RESOURCES: list[dict[str, Any]] = [
    {
        "uri": "mmvii-studio://doctor",
        "name": "Environment Diagnostics",
        "description": "Live MMVII, RTKLIB, Metashape, and PROJ readiness report.",
        "mimeType": "application/json",
    },
    {
        "uri": "mmvii-studio://spectral-indices",
        "name": "Spectral Index Presets",
        "description": "Built-in safe band-math index expressions (NDVI, NDRE, GNDVI, SAVI, OSAVI, EVI2, ...).",
        "mimeType": "application/json",
    },
    {
        "uri": "mmvii-studio://rig-presets",
        "name": "Multispectral Rig Presets",
        "description": "Regex patterns for MMVII BlockInstrEdit (MicaSense, DJI Mavic 3M, Split Bayer).",
        "mimeType": "application/json",
    },
    {
        "uri": "mmvii-studio://benchmarks/presets",
        "name": "Benchmark Presets",
        "description": "Available performance benchmark presets, workloads, and CI latency budgets.",
        "mimeType": "application/json",
    },
    {
        "uri": "mmvii-studio://batch-tasks",
        "name": "Batch Process Tasks",
        "description": "Supported BatchPlan task names and display labels for run_batch_plan.",
        "mimeType": "application/json",
    },
]

PROMPTS: list[dict[str, Any]] = [
    {
        "name": "photogrammetry_qc_audit",
        "description": "Inspect a project, score image sharpness, review orientation/scale-bar residuals, and summarize readiness.",
        "arguments": [
            {"name": "project_dir", "description": "Absolute path to the MMVII Studio project folder.", "required": True},
        ],
    },
    {
        "name": "multispectral_reflectance_pipeline",
        "description": "Inspect bands, check rigid rig lever arms, calibrate reflectance panels, and compute NDVI/NDRE.",
        "arguments": [
            {"name": "project_dir", "description": "Absolute path to the multispectral project folder.", "required": True},
        ],
    },
    {
        "name": "full_mapping_and_volume_pipeline",
        "description": "Run ground classification, build DSM/DTM/contours/mesh/orthomosaic, measure stockpile volume, and export a PDF processing report.",
        "arguments": [
            {"name": "project_dir", "description": "Absolute path to the MMVII Studio project folder.", "required": True},
        ],
    },
]


def _read_resource(uri: str, jobs: JobManager) -> dict[str, Any]:
    if uri == "mmvii-studio://doctor":
        payload = _tool_studio_doctor({}, jobs)
    elif uri == "mmvii-studio://spectral-indices":
        from . import reflectance as reflmod
        payload = {"presets": reflmod.INDEX_PRESETS, "default_panel_albedo": reflmod.DEFAULT_PANEL_ALBEDO}
    elif uri == "mmvii-studio://rig-presets":
        from . import rig as rigmod
        payload = {"presets": [_json_safe(p) for p in rigmod.RIG_PRESETS]}
    elif uri == "mmvii-studio://benchmarks/presets":
        from . import bench
        payload = {"cases": list(bench.ALL_CASES), "presets": {k: _json_safe(v) for k, v in bench.PRESETS.items()}}
    elif uri == "mmvii-studio://batch-tasks":
        from . import batch as batchmod
        payload = {
            "tasks": [k for k, _ in batchmod.SUPPORTED_TASKS],
            "labels": dict(batchmod.TASK_LABELS),
        }
    else:
        raise KeyError(f"Unknown resource URI: {uri!r}")

    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(_json_safe(payload), indent=2),
            }
        ]
    }


def _get_prompt(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    pdir = str((arguments or {}).get("project_dir", "<project_dir>"))
    if name == "photogrammetry_qc_audit":
        text = (
            f"Run a photogrammetry QC audit on {pdir}: "
            "1) Call studio_doctor to verify MMVII/PROJ health. "
            "2) Call project_inspect to review images, CRS, GCPs, orientations, and scale bars. "
            "3) Call analyze_image_quality to flag blurry frames (< 0.50). "
            "4) If an MMVII orientation exists, call inspect_orientation and evaluate_scalebars. "
            "Summarize any blockers or accuracy issues concisely."
        )
    elif name == "multispectral_reflectance_pipeline":
        text = (
            f"Inspect and calibrate multispectral imagery in {pdir}: "
            "1) Call project_inspect to list bands and captures. "
            "2) If aligned, call estimate_rig_extrinsics to verify inter-band lever arms and boresights. "
            "3) Calibrate Red and NIR bands with calibrate_reflectance using the panel images and DLS. "
            "4) Compute NDVI with evaluate_band_math and report summary statistics."
        )
    elif name == "full_mapping_and_volume_pipeline":
        text = (
            f"Run the end-to-end mapping, GIS, and reporting pipeline on {pdir}: "
            "1) Call project_inspect to locate dense point clouds, orientations, and saved shapes. "
            "2) Call classify_ground_points on the dense PLY, then build_dem for DSM (all classes) and DTM (classes=[2]). "
            "3) Call generate_contours and build_mesh on the DSM. "
            "4) Call build_ortho (setting multispectral=true and spectral_indices=['NDVI','NDRE'] if multi-band). "
            "5) Call manage_shapes(action='list') and measure_stockpile_volume / measure_elevation_profile on any polygons/polylines. "
            "6) Call generate_pdf_report and summarize all generated deliverables and metrics."
        )
    else:
        raise KeyError(f"Unknown prompt: {name!r}")
    return {
        "description": next((p["description"] for p in PROMPTS if p["name"] == name), ""),
        "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
    }


# ---------------- JSON-RPC 2.0 MCP Server Engine ----------------

class MCPServer:
    """Self-contained MCP JSON-RPC 2.0 server over stdio (or any in-memory streams)."""

    def __init__(self, jobs: JobManager | None = None):
        self.jobs = jobs or JobManager()
        self.initialized = False
        self.protocol_version = DEFAULT_PROTOCOL_VERSION

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": _json_safe(result)}

    @staticmethod
    def _err(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = _json_safe(data)
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Process one parsed JSON-RPC object. Returns response dict or None for notifications."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            return self._err(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")

        req_id = msg.get("id")
        is_notification = "id" not in msg
        method = str(msg["method"])
        params = msg.get("params") or {}

        # Notifications produce no response
        if is_notification:
            if method == "notifications/initialized":
                self.initialized = True
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion", ""))
            self.protocol_version = (
                client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            )
            return self._ok(req_id, {
                "protocolVersion": self.protocol_version,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "mmvii-studio",
                    "version": _package_version(),
                },
            })

        if method == "ping":
            return self._ok(req_id, {})

        if method == "tools/list":
            return self._ok(req_id, {"tools": [spec for spec, _ in TOOL_SPECS]})

        if method == "tools/call":
            if not isinstance(params, dict) or not params.get("name"):
                return self._err(req_id, -32602, "tools/call requires 'name'")
            tname = str(params["name"])
            targs = params.get("arguments") or {}
            if not isinstance(targs, dict):
                return self._err(req_id, -32602, "'arguments' must be an object")
            handler = TOOL_HANDLERS.get(tname)
            if handler is None:
                return self._err(req_id, -32602, f"Unknown tool: {tname!r}")
            try:
                # Never allow stray print() calls inside modules to corrupt JSON-RPC stdout
                with contextlib.redirect_stdout(sys.stderr):
                    payload = _json_safe(handler(targs, self.jobs))
                return self._ok(req_id, {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                })
            except Exception as exc:
                err_payload = {
                    "error": str(exc),
                    "type": type(exc).__name__,
                }
                return self._ok(req_id, {
                    "content": [{"type": "text", "text": json.dumps(err_payload, indent=2)}],
                    "structuredContent": err_payload,
                    "isError": True,
                })

        if method == "resources/list":
            return self._ok(req_id, {"resources": RESOURCES})

        if method == "resources/read":
            uri = str(params.get("uri", "")).strip()
            if not uri:
                return self._err(req_id, -32602, "resources/read requires 'uri'")
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    return self._ok(req_id, _read_resource(uri, self.jobs))
            except KeyError as exc:
                return self._err(req_id, -32002, str(exc))
            except Exception as exc:
                return self._err(req_id, -32603, str(exc))

        if method == "prompts/list":
            return self._ok(req_id, {"prompts": PROMPTS})

        if method == "prompts/get":
            pname = str(params.get("name", "")).strip()
            if not pname:
                return self._err(req_id, -32602, "prompts/get requires 'name'")
            try:
                return self._ok(req_id, _get_prompt(pname, params.get("arguments") or {}))
            except KeyError as exc:
                return self._err(req_id, -32602, str(exc))

        return self._err(req_id, -32601, f"Method not found: {method}")

    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        """Run the newline-delimited JSON-RPC 2.0 stdio loop until EOF."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        write_lock = threading.Lock()

        def _send(obj: dict[str, Any]) -> None:
            line = json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
            with write_lock:
                out_stream.write(line)
                out_stream.flush()

        try:
            for raw in in_stream:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError as exc:
                    _send(self._err(None, -32700, f"Parse error: {exc}"))
                    continue
                try:
                    resp = self.handle_message(msg)
                except Exception as exc:
                    traceback.print_exc(file=sys.stderr)
                    resp = self._err(
                        msg.get("id") if isinstance(msg, dict) else None,
                        -32603,
                        f"Internal error: {exc}",
                    )
                if resp is not None:
                    _send(resp)
        finally:
            self.jobs.cancel_all()
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for `mmvii-studio-mcp` and `mmvii-studio --mcp`."""
    _ = argv
    return MCPServer().serve()


if __name__ == "__main__":
    raise SystemExit(main())
