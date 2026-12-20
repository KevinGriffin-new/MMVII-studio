"""Import & Workflow Wizard: inspect photo metadata and companion files to recommend a workflow.

Scans a folder's EXIF/XMP metadata (GPS, spectral bands, camera models, aspect ratios, RAW)
and companion files (``.csv``, ``.MRK``, RINEX ``.obs``, ``.e57``, ``.las``/``.laz``, ``.ply``,
blank background photos, depth maps) to classify the shoot into one of 10 standard
photogrammetry / LiDAR workflows, propose a CRS, list actionable steps, and generate a
tailored ``BatchPlan``.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import batch as batchmod
from . import exif as exifmod
from . import gcp as gcpmod
from . import camera_ref, mmvii_ori
from .project import LOCAL_CRS_TOKEN, Project, is_local_crs, utm_for

_SKIP_DIRS = {
    "MMVII-PhgrProj", "Metashape", "Studio-Ortho", "Studio-Products",
    "Studio-PPK", "Studio-Reflectance", "Studio-TiePoints", "Studio-Masks",
    "Studio-ScaleBars", "Studio-Shapes", "Studio-Quality", "Studio-Markers",
    ".git", ".venv", "__pycache__",
}

_BG_NAME_RE = re.compile(r"(^|[_\-\s])(bg|background|empty|blank|backdrop)([_\-\s\d]|$)", re.IGNORECASE)
_PANEL_NAME_RE = re.compile(r"(^|[_\-\s])(panel|calib|cal_panel|reflectance_panel)([_\-\s\d]|$)", re.IGNORECASE)
_FACADE_HINT_RE = re.compile(r"(facade|building|wall|elevation|arch|church|tower|bridge)", re.IGNORECASE)
_DEPTH_NAME_RE = re.compile(r"([_\-]depth|depth[_\-])", re.IGNORECASE)
_RINEX_EXT_RE = re.compile(r"^\.(obs|rnx|\d\do)$", re.IGNORECASE)


WORKFLOW_CATALOG: dict[str, tuple[str, str]] = {
    "multispectral_drone": (
        "Multispectral Drone Survey",
        "Multi-band rig (MicaSense / DJI Mavic 3M): rigid rig calibration, panel+DLS reflectance, multi-band ortho & NDVI/NDRE.",
    ),
    "aerial_ppk": (
        "Aerial Drone Mapping (PPK / RTK)",
        "Georeferenced drone survey with raw GNSS logs (.MRK / RINEX): RTKLIB PPK geotags, DSM/DTM, contours, True-Ortho & ASPRS QC.",
    ),
    "aerial_mapping": (
        "Aerial Mapping (GPS / GCPs / Camera CSV)",
        "Georeferenced aerial photography with optional GCPs or external Camera Reference CSV + GNSS antenna offset.",
    ),
    "terrestrial_lidar": (
        "Terrestrial LiDAR (E57) + Photogrammetry",
        "Static terrestrial laser scans (.e57) via MMVII ImportTLS with optional joint photo bundle adjustment.",
    ),
    "aerial_lidar": (
        "Aerial LiDAR Point Cloud",
        "Airborne laser scanning (.las/.laz) ground classification, DSM/DTM, contours, and stockpile volume analysis.",
    ),
    "spherical_panorama": (
        "Spherical 360° Panoramas",
        "Equirectangular 2:1 panoramas (or single-station 360° shoot) for interior or panoramic modeling.",
    ),
    "local_object": (
        "Walk-around object or scene (local frame)",
        "Move around a stationary subject, such as a park bench. A local frame needs no GPS or geoid model.",
    ),
    "turntable_masks": (
        "Close-Range Turntable (with Background Masks)",
        "Fixed camera, rotating subject. Use a blank background shot to mask stationary features before alignment.",
    ),
    "building_facade": (
        "Building Facade / Planar Orthomosaic",
        "Terrestrial architectural shoot in Local metric (or surveyed GCP) frame with vertical/angled planar facade orthomosaic.",
    ),
    "close_range_metrology": (
        "Close-Range Metrology (No-GPS / Coded Targets / Scale Bars)",
        "Close-range photogrammetry in a Local metric (m) frame scaled by coded targets, local GCPs, and scale bars.",
    ),
    "rgbd_depth": (
        "RGB-D Depth Images (iPad / LiDAR Camera)",
        "Close-range photos paired with depth maps (e.g. iPad Pro TrueDepth/LiDAR) in a Local metric frame.",
    ),
}


@dataclass(frozen=True)
class WizardStep:
    title: str
    menu_or_tool: str
    detail: str
    available_now: bool = True


@dataclass
class FolderScanSummary:
    folder: str
    image_count: int = 0
    sampled_images: int = 0
    gps_count: int = 0
    reference_count: int = 0
    relative_altitude_count: int = 0
    has_control_files: bool = False
    bands: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    raw_count: int = 0
    braw_count: int = 0
    equirectangular_count: int = 0
    portrait_count: int = 0
    median_lon: float | None = None
    median_lat: float | None = None
    existing_crs: str = ""
    gcp_crs: str = ""
    has_mmvii_ori: bool = False
    has_reflectance_dir: bool = False
    csv_files: list[str] = field(default_factory=list)
    mrk_files: list[str] = field(default_factory=list)
    rinex_files: list[str] = field(default_factory=list)
    e57_files: list[str] = field(default_factory=list)
    las_files: list[str] = field(default_factory=list)
    ply_files: list[str] = field(default_factory=list)
    depth_files: list[str] = field(default_factory=list)
    background_candidates: list[str] = field(default_factory=list)
    panel_candidates: list[str] = field(default_factory=list)


@dataclass
class WorkflowRecommendation:
    workflow_id: str
    title: str
    summary: str
    confidence: str  # "high" | "medium" | "low"
    signals: list[str]
    recommended_crs: str
    steps: list[WizardStep]
    suggested_batch_plan: dict[str, Any]
    scan: FolderScanSummary
    notes: list[str] = field(default_factory=list)
    scale_guidance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iter_project_files(root: Path, max_depth: int = 2) -> list[Path]:
    """Walk ``root`` up to ``max_depth`` skipping Studio/MMVII internal output directories."""
    out: list[Path] = []
    root_parts = len(root.parts)
    for p in sorted(root.rglob("*")):
        rel_parts = p.parts[root_parts:]
        if not rel_parts or len(rel_parts) > max_depth + 1:
            continue
        if any(part in _SKIP_DIRS or part.startswith(".") for part in rel_parts[:-1]):
            continue
        if p.is_file() and not p.name.startswith("."):
            out.append(p)
    return out


def _has_gpano_xmp(path: Path) -> bool:
    """Quickly peek at the first 64 KB of an image for GPano equirectangular XMP metadata."""
    try:
        head = path.read_bytes()[:65536]
    except OSError:
        return False
    return b"GPano:ProjectionType" in head and b"equirectangular" in head.lower()


def scan_folder_metadata(folder: Path, *, max_scan: int = 120) -> FolderScanSummary:
    """Inspect a folder's images and companion files without modifying anything on disk."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {root}")

    summary = FolderScanSummary(folder=str(root))
    proj = Project.open(root)
    summary.existing_crs = proj.crs or ""
    summary.has_mmvii_ori = bool(mmvii_ori.list_orientations(root))
    summary.has_reflectance_dir = (root / "Studio-Reflectance").is_dir()

    summary.has_control_files = (root / "Studio-ScaleBars" / "scalebars.json").is_file()
    for gs in proj.gcp_sets():
        summary.has_control_files = True
        if gs.crs and not is_local_crs(gs.crs):
            summary.gcp_crs = gs.crs
            break

    files = _iter_project_files(root, max_depth=2)
    img_files: list[Path] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        suf = p.suffix.lower()
        if suf in exifmod.IMAGE_SUFFIXES:
            if _DEPTH_NAME_RE.search(p.stem):
                summary.depth_files.append(rel)
                continue
            img_files.append(p)
            if _BG_NAME_RE.search(p.stem):
                summary.background_candidates.append(rel)
            if _PANEL_NAME_RE.search(p.stem):
                summary.panel_candidates.append(rel)
        elif suf == ".braw":
            summary.braw_count += 1
        elif suf in (".csv", ".txt", ".tsv"):
            # Skip known non-data text files
            if p.name.lower() not in ("readme.txt", "license.txt", "requirements.txt"):
                summary.csv_files.append(rel)
        elif suf == ".mrk":
            summary.mrk_files.append(rel)
        elif _RINEX_EXT_RE.match(suf):
            summary.rinex_files.append(rel)
        elif suf == ".e57":
            summary.e57_files.append(rel)
        elif suf in (".las", ".laz"):
            summary.las_files.append(rel)
        elif suf == ".ply":
            summary.ply_files.append(rel)
        elif suf in (".exr", ".heic"):
            summary.depth_files.append(rel)

    # Reuse already-cached ImageInfo from studio.json when present and up-to-date
    infos: list[exifmod.ImageInfo] = []
    if proj.images:
        summary.image_count = len(proj.images)
        infos = proj.images[:max_scan]
    else:
        summary.image_count = len(img_files)
        # Uniform stride sampling if a folder has hundreds/thousands of images
        if len(img_files) > max_scan:
            step = max(1, len(img_files) // max_scan)
            sample_paths = img_files[::step][:max_scan]
        else:
            sample_paths = img_files
        for p in sample_paths:
            try:
                infos.append(exifmod.read_image_info(p, root))
            except Exception:
                continue

    summary.sampled_images = len(infos)
    lons: list[float] = []
    lats: list[float] = []
    bands_set: set[str] = set()
    cams_set: set[str] = set()

    for im in infos:
        if im.has_gps and im.lon is not None and im.lat is not None:
            summary.gps_count += 1
            lons.append(im.lon)
            lats.append(im.lat)
        if im.rel_alt is not None:
            summary.relative_altitude_count += 1
        if im.band:
            bands_set.add(im.band)
        cam_lbl = f"{im.make} {im.model}".strip()
        if cam_lbl:
            cams_set.add(cam_lbl)
        if im.is_raw:
            summary.raw_count += 1
        if im.width > 0 and im.height > 0:
            ratio = im.width / float(im.height)
            if abs(ratio - 2.0) < 0.03:
                summary.equirectangular_count += 1
            elif im.height > im.width:
                summary.portrait_count += 1
            else:
                # Check GPano XMP on first few images if ratio isn't 2:1
                if summary.equirectangular_count == 0 and len(infos) <= 20:
                    fp = root / im.path
                    if fp.is_file() and _has_gpano_xmp(fp):
                        summary.equirectangular_count += 1

    summary.bands = sorted(bands_set)
    summary.cameras = sorted(cams_set)
    # GeoScan distributes camera positions separately from the photo EXIF.
    tables = [root / rel for rel in summary.csv_files
              if Path(rel).name.casefold() == "cameras_wgs84.txt"]
    if root.name.casefold() == "images":
        sibling = root.parent / "Metadata" / "Cameras_WGS84.txt"
        if sibling.is_file():
            tables.append(sibling)
    names = {Path(im.path).name.casefold() for im in infos}
    for table in tables:
        try:
            text = table.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        try:
            spec = camera_ref.guess_camera_csv_spec(text)
            labels = text.lstrip().split("\n", 1)[0].lstrip("# ").split("\t")
            if any(labels[spec.columns[key]].strip().lower() != expected
                   for key, expected in (("x", "wgs84_lon"), ("y", "wgs84_lat"), ("z", "wgs84_h"))):
                continue
            refs, _ = camera_ref.parse_camera_csv(text, spec)
        except (KeyError, IndexError, ValueError):
            continue
        matched = {Path(r.name).name.casefold(): r for r in refs
                   if Path(r.name).name.casefold() in names
                   and -180 <= r.x <= 180 and -80 <= r.y <= 84}
        if len(matched) < 2:
            continue
        summary.reference_count = len(matched)
        if not lons:
            lons = [r.x for r in matched.values()]
            lats = [r.y for r in matched.values()]
        if table.parent == root.parent / "Metadata":
            summary.csv_files.append("../Metadata/Cameras_WGS84.txt")
        break
    if lons and lats:
        lons_s = sorted(lons)
        lats_s = sorted(lats)
        summary.median_lon = lons_s[len(lons_s) // 2]
        summary.median_lat = lats_s[len(lats_s) // 2]
    return summary


def _recommended_crs_for(workflow_id: str, scan: FolderScanSummary) -> str:
    if scan.existing_crs:
        return scan.existing_crs
    if scan.gcp_crs:
        return scan.gcp_crs
    if workflow_id in ("local_object", "turntable_masks", "close_range_metrology"):
        return LOCAL_CRS_TOKEN
    if scan.median_lon is not None and scan.median_lat is not None:
        utm = utm_for(scan.median_lon, scan.median_lat)
        return f"EPSG:{utm.to_epsg()}" if utm.to_epsg() else utm.name
    if workflow_id in ("aerial_mapping", "aerial_ppk", "multispectral_drone", "aerial_lidar"):
        return "EPSG:4326"
    return LOCAL_CRS_TOKEN


def build_recommendation_for_workflow(
    workflow_id: str,
    scan: FolderScanSummary,
    *,
    confidence: str = "high",
    signals: list[str] | None = None,
) -> WorkflowRecommendation:
    """Build CRS, actionable checklist steps, and tailored BatchPlan for a chosen workflow profile."""
    if workflow_id not in WORKFLOW_CATALOG:
        raise ValueError(f"Unknown workflow_id {workflow_id!r}; expected one of {tuple(WORKFLOW_CATALOG)}")
    title, summary_txt = WORKFLOW_CATALOG[workflow_id]
    rec_crs = _recommended_crs_for(workflow_id, scan)
    ply_default = scan.ply_files[0] if scan.ply_files else "dense.ply"
    sigs = list(signals or [])
    notes: list[str] = []
    steps: list[WizardStep] = []
    batch_steps: list[batchmod.BatchStep] = []

    if workflow_id == "multispectral_drone":
        steps = [
            WizardStep("Scan & verify spectral bands", "File ▸ Import ▸ Scan images",
                       f"Detected bands: {', '.join(scan.bands) or 'multispectral'}"),
            WizardStep("Score image sharpness", "Workflow ▸ Analyze Image Quality…",
                       "Disable blurry frames before alignment."),
            WizardStep("Calibrate reflectance (Panel + DLS)", "Tools ▸ Calibrate Reflectance…",
                       "Convert raw 16-bit bands into calibrated reflectance TIFFs under Studio-Reflectance/."),
            WizardStep("Align & calibrate rigid rig", "Tools ▸ Camera ▸ Multispectral Rigid Rig…",
                       "Solve master-to-slave lever arms & boresights via MMVII BlockInstr."),
            WizardStep("Build DSM/DTM & Multi-band Ortho + NDVI/NDRE", "Ortho ▸ Orthorectify…",
                       "Enable 'Multispectral rig' + 'Use calibrated reflectance' + NDVI/NDRE/GNDVI."),
            WizardStep("Generate PDF Processing Report", "File ▸ Export ▸ Generate Report (PDF)…",
                       "Export camera, calibration, overlap, and spectral product summary."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("classify_ground", {"ply_in": ply_default, "provider": "auto"}),
            batchmod.BatchStep("build_dem", {"ply_in": f"Studio-Products/{Path(ply_default).stem}_classified.ply", "label": "DSM", "aggregation": "max"}),
            batchmod.BatchStep("build_dem", {"ply_in": f"Studio-Products/{Path(ply_default).stem}_classified.ply", "label": "DTM", "classes": [2], "aggregation": "mean"}),
            batchmod.BatchStep("build_ortho", {
                "dem_path": "Studio-Products/dsm.tif", "dem_label": "DSM",
                "multispectral": True, "use_reflectance": True,
                "spectral_indices": ["NDVI", "NDRE", "GNDVI"],
            }),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Multispectral Report"}),
        ]

    elif workflow_id == "aerial_ppk":
        steps = [
            WizardStep("Run RTKLIB PPK geotagging", "File ▸ Import ▸ PPK geotags (DJI MRK + .pos)…",
                       f"Process {', '.join((scan.mrk_files + scan.rinex_files)[:3])} with rnx2rtkp."),
            WizardStep("Import surveyed GCPs / check points", "File ▸ Import ▸ Ground control points…",
                       "Pin GCPs in Photo Viewer for sub-decimeter accuracy and ASPRS 2024 QC."),
            WizardStep("Align & optimize cameras", "Workflow ▸ Align Photos (Native MMVII)…",
                       "Run MMVII SfM and bundle adjustment in RTL."),
            WizardStep("Classify ground & build DSM/DTM/Contours", "Tools ▸ Point Cloud ▸ Classify Ground Points…",
                       "Generate bare-earth DTM and 1 m contours."),
            WizardStep("Build True-Ortho & PDF Report", "Ortho ▸ Orthorectify…",
                       "Enable True-Ortho occlusion check and color balancing across flight lines."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("classify_ground", {"ply_in": ply_default, "provider": "auto"}),
            batchmod.BatchStep("build_dem", {"ply_in": f"Studio-Products/{Path(ply_default).stem}_classified.ply", "label": "DSM", "aggregation": "max"}),
            batchmod.BatchStep("build_dem", {"ply_in": f"Studio-Products/{Path(ply_default).stem}_classified.ply", "label": "DTM", "classes": [2], "aggregation": "mean"}),
            batchmod.BatchStep("build_contours", {"dem_path": "Studio-Products/dsm.tif", "interval": 1.0}),
            batchmod.BatchStep("build_ortho", {"dem_path": "Studio-Products/dsm.tif", "occlusion_check": True, "color_balance": True}),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Aerial PPK Report"}),
        ]

    elif workflow_id == "aerial_mapping":
        if scan.csv_files:
            steps.append(WizardStep(
                "Import external Camera Reference CSV / GCPs",
                "File ▸ Import ▸ Camera reference CSV (with GNSS offset)…",
                f"Detected CSV/TXT file(s): {', '.join(scan.csv_files[:4])}. Apply GNSS antenna lever-arm offset if present.",
            ))
        steps += [
            WizardStep("Analyze image quality", "Workflow ▸ Analyze Image Quality…",
                       "Flag or disable motion-blurred frames."),
            WizardStep("Align photos & pin GCPs", "Workflow ▸ Align Photos (Native MMVII)…",
                       "Run SfM, pin GCPs in Photo Viewer, and run Optimize Cameras."),
            WizardStep("Classify ground, build DSM/DTM & Contours", "Tools ▸ Point Cloud ▸ Classify Ground Points…",
                       "Separate ground (class 2) from buildings/trees."),
            WizardStep("Build True-Ortho & ASPRS 2024 QC", "Ortho ▸ Orthorectify…",
                       "Enable occlusion check & color balancing, then validate check points in QC tab."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("classify_ground", {"ply_in": ply_default, "provider": "auto"}),
            batchmod.BatchStep("build_dem", {"ply_in": f"Studio-Products/{Path(ply_default).stem}_classified.ply", "label": "DSM", "aggregation": "max"}),
            batchmod.BatchStep("build_dem", {"ply_in": f"Studio-Products/{Path(ply_default).stem}_classified.ply", "label": "DTM", "classes": [2], "aggregation": "mean"}),
            batchmod.BatchStep("build_contours", {"dem_path": "Studio-Products/dsm.tif", "interval": 1.0}),
            batchmod.BatchStep("build_ortho", {"dem_path": "Studio-Products/dsm.tif", "occlusion_check": True, "color_balance": True}),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Aerial Survey Report"}),
        ]

    elif workflow_id == "local_object":
        steps = [
            WizardStep("Confirm the working frame", "File ▸ Coordinate system…",
                       f"Use {rec_crs}. For a local survey, choose a stable origin, X direction and reference plane."),
            WizardStep("Align overlapping views", "Workflow ▸ Align Photos (Native MMVII)…",
                       "Keep the stationary scene visible. If the object rotated instead, select Turntable."),
            WizardStep("Optional metric scale", "Tools ▸ Markers ▸ Scale Bars…",
                       "Pin two endpoints of a measured distance in several views. Apply scale and check a second distance."),
            WizardStep("Build the model", "Workflow ▸ Build Point Cloud / Build Model…",
                       "Use multi-view stereo for surfaces including the sides and underside."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Object Report"}),
        ]

    elif workflow_id == "turntable_masks":
        bg_hint = scan.background_candidates[0] if scan.background_candidates else None
        if not bg_hint:
            notes.append("No blank frame detected. Supply a matching empty view or prepare masks separately.")
        steps = [
            WizardStep("Confirm the working frame", "File ▸ Coordinate system…",
                       f"Use {rec_crs}. For a local frame, consider the rotation centre as origin and spindle as Z."),
            WizardStep("Generate background masks", "File ▸ Import ▸ Generate Masks from background…",
                       f"Compare against {bg_hint} to generate Studio-Masks/." if bg_hint else
                       "Supply a matching empty view or prepare masks separately."),
            WizardStep("Align photos with masked tie points", "Workflow ▸ Align Photos (Native MMVII)…",
                       "Filter background tie points with Studio-Masks before bundle adjustment."),
            WizardStep("Scale with scale bars or known dimension", "Tools ▸ Markers ▸ Scale Bars…",
                       "Optional metric scaling for close-range artifact measurement."),
            WizardStep("Build dense cloud & 3D mesh", "Workflow ▸ Build Point Cloud / Build Model…",
                       "Use OpenMVS / COLMAP MVS for closed 3D turntable geometry."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Close-Range Turntable Report"}),
        ]

    elif workflow_id == "building_facade":
        steps = [
            WizardStep("Confirm CRS (Local metric or surveyed GCPs)", "File ▸ Coordinate system…",
                       f"Recommended CRS: {rec_crs}."),
            WizardStep("Align terrestrial facade photos", "Workflow ▸ Align Photos (Native MMVII)…",
                       "Solve camera poses and Fraser lens calibration."),
            WizardStep("Build dense facade point cloud", "Workflow ▸ Build Point Cloud (Dense MVS)…",
                       "Produces 3D relief cloud (balconies, columns, recesses)."),
            WizardStep("Build Planar / Vertical-Facade Orthomosaic", "Ortho ▸ Orthorectify…",
                       "Choose Projection plane = 'Best-Fit Camera / Cloud Plane' or 'Front Facade (XZ)'."),
            WizardStep("Generate PDF Report", "File ▸ Export ▸ Generate Report (PDF)…",
                       "Summarize facade survey geometry and orthomosaic outputs."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("build_ortho", {
                "dem_label": "facade", "projection_plane": "best_fit",
                "cloud_ply": ply_default, "occlusion_check": True, "color_balance": True,
            }),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Facade Survey Report"}),
        ]

    elif workflow_id == "close_range_metrology":
        steps = [
            WizardStep("Confirm the working frame", "File ▸ Coordinate system…",
                       f"Recommended CRS: {rec_crs} (no GPS needed)."),
            WizardStep("Detect coded targets / pin markers", "Tools ▸ Markers ▸ Detect Markers…",
                       "Extract MMVII circular/AprilTag targets or pin points in Photo Viewer."),
            WizardStep("Add scale bars or import local GCPs", "Tools ▸ Markers ▸ Scale Bars…",
                       "Define known metric distances (MMVII ImportOBS) or import local XYZ targets."),
            WizardStep("Align & optimize cameras", "Workflow ▸ Align Photos (Native MMVII)…",
                       "Verify sub-millimeter scale-bar residuals and reprojection errors."),
            WizardStep("Build local DEM, Mesh, Ortho & Volume", "Workflow ▸ Build Model / Orthomosaic…",
                       "Measure local relief, cross-sections, and volumes in meters."),
        ]
        batch_steps = [
            batchmod.BatchStep("analyze_quality", {"threshold": 0.5, "disable_below": False}),
            batchmod.BatchStep("build_dem", {"ply_in": ply_default, "label": "DSM", "aggregation": "max"}),
            batchmod.BatchStep("build_mesh", {"dem_path": "Studio-Products/dsm.tif", "stride": 1}),
            batchmod.BatchStep("build_ortho", {"dem_path": "Studio-Products/dsm.tif"}),
            batchmod.BatchStep("generate_report", {"title": f"{Path(scan.folder).name} — Close-Range Report"}),
        ]

    elif workflow_id == "terrestrial_lidar":
        steps = [
            WizardStep("Import E57 terrestrial laser scans", "MMVII ImportTLS (Phase 8C UI)",
                       f"Detected {len(scan.e57_files)} E57 file(s): {', '.join(scan.e57_files[:3])}. "
                       "MMVII C++ supports ImportTLS + libE57Format; dedicated Studio E57 wizard is on Phase 8C roadmap.",
                       available_now=False),
            WizardStep("Joint TLS + Photo Bundle Adjustment", "MMVII Bundle_LidarPhotogra",
                       "Combine terrestrial scans with RGB photos if both are present.",
                       available_now=False),
            WizardStep("Build DSM / Facade Ortho / Measurements", "Workflow ▸ Build DEM / Orthomosaic…",
                       "Once exported to PLY, full ground classification, DEM, contours, and planar ortho work natively.",
                       available_now=True),
        ]
        notes.append("MMVII C++ already compiles libE57Format/ImportTLS; Studio GUI E57 wrapper is tracked in Phase 8C.")

    elif workflow_id == "aerial_lidar":
        steps = [
            WizardStep("Convert or load LAS/LAZ point cloud", "PDAL / LAS ingest (Phase 9 roadmap)",
                       f"Detected {len(scan.las_files)} LAS/LAZ file(s). Convert to PLY via `pdal translate` today; native LAS/LAZ LOD streaming is Phase 9.",
                       available_now=False),
            WizardStep("Classify ground & build DSM/DTM", "Tools ▸ Point Cloud ▸ Classify Ground Points…",
                       "Run PDAL SMRF or native NumPy progressive morphological filter."),
            WizardStep("Generate contours & stockpile volumes", "Tools ▸ Shapes, Elevation Profile & Volume…",
                       "Extract GeoJSON/DXF contours and cut/fill volumes."),
        ]
        notes.append("Native LAS/LAZ 100M+ point LOD streaming is tracked in Phase 9; PLY clouds work natively today.")

    elif workflow_id == "spherical_panorama":
        steps = [
            WizardStep("Confirm Local metric CRS", "File ▸ Coordinate system…",
                       "360° equirectangular panoramas use a local metric frame unless GPS-geotagged."),
            WizardStep("Spherical / Equirectangular camera model", "Phase 10 roadmap",
                       "Equirectangular ray projection & 360° panorama viewer are tracked in Phase 10.",
                       available_now=False),
        ]
        notes.append("Detected 2:1 equirectangular / GPano imagery; spherical camera model is tracked in Phase 10.")

    elif workflow_id == "rgbd_depth":
        steps = [
            WizardStep("Confirm Local metric CRS", "File ▸ Coordinate system…",
                       "RGB-D captures operate in Local metric (m)."),
            WizardStep("Extract & fuse RGB-D depth maps", "Phase 10 roadmap",
                       "Apple HEIC/paired depth-map fusion is tracked in Phase 10; standard RGB SfM works today.",
                       available_now=False),
        ]
        notes.append("RGB-D depth fusion is tracked in Phase 10; RGB frames can still be processed with standard Close-Range SfM.")

    scale_guidance = ""
    if workflow_id in ("local_object", "turntable_masks", "close_range_metrology"):
        steps.append(WizardStep("Define a local frame after reconstruction", "Model ▸ Define local frame…",
                                "Pick an origin, a point on +X and a point on the +Y side of the XY plane. "
                                "Enter the measured X baseline for a metric view and local PLY export."))
        scale_guidance = (
            "Control files found. Verify the applied scale against an independent distance."
            if scan.has_control_files else
            "Assume arbitrary units until a known distance or surveyed control establishes scale."
        )
        if scan.gps_count and is_local_crs(rec_crs):
            notes.append("Camera GPS tags were retained. They do not establish object scale or a vertical datum.")
    plan = batchmod.BatchPlan(steps=batch_steps, stop_on_error=True)
    return WorkflowRecommendation(
        workflow_id=workflow_id,
        title=title,
        summary=summary_txt,
        confidence=confidence,
        signals=sigs,
        recommended_crs=rec_crs,
        steps=steps,
        suggested_batch_plan=plan.to_dict(),
        scan=scan,
        notes=notes,
        scale_guidance=scale_guidance,
    )


def classify_project_folder(folder: Path, *, max_scan: int = 120) -> WorkflowRecommendation:
    """Inspect ``folder`` and return a deterministic :class:`WorkflowRecommendation`."""
    scan = scan_folder_metadata(folder, max_scan=max_scan)
    signals: list[str] = []
    if scan.image_count:
        signals.append(
            f"Found {scan.image_count} image(s)"
            + (f" (sampled {scan.sampled_images})" if scan.sampled_images < scan.image_count else "")
        )
    if scan.cameras:
        signals.append(f"Camera(s): {', '.join(scan.cameras[:4])}")
    if scan.reference_count:
        signals.append(f"WGS84 camera table matches {scan.reference_count} sampled images")
    if scan.gps_count:
        signals.append(f"GPS EXIF/XMP present on {scan.gps_count}/{max(1, scan.sampled_images)} sampled image(s)")
    elif scan.image_count:
        signals.append("No GPS EXIF/XMP metadata detected in sampled images")

    ms_bands = [b for b in scan.bands if b.upper() != "RGB"]
    if ms_bands:
        signals.append(f"Detected {len(ms_bands)} spectral band(s): {', '.join(ms_bands)}")
    if scan.mrk_files:
        signals.append(f"Found DJI PPK MRK file(s): {', '.join(scan.mrk_files[:3])}")
    if scan.rinex_files:
        signals.append(f"Found RINEX GNSS file(s): {', '.join(scan.rinex_files[:3])}")
    if scan.csv_files:
        signals.append(f"Found CSV/TXT table(s): {', '.join(scan.csv_files[:4])}")
    if scan.e57_files:
        signals.append(f"Found {len(scan.e57_files)} E57 terrestrial LiDAR scan(s)")
    if scan.las_files:
        signals.append(f"Found {len(scan.las_files)} LAS/LAZ airborne LiDAR file(s)")
    if scan.ply_files:
        signals.append(f"Found existing PLY point cloud(s): {', '.join(scan.ply_files[:3])}")
    if scan.background_candidates:
        signals.append(f"Found blank background photo candidate(s): {', '.join(scan.background_candidates[:3])}")
    if scan.depth_files:
        signals.append(f"Found {len(scan.depth_files)} depth / HEIC file(s)")
    if scan.equirectangular_count:
        signals.append(f"Found {scan.equirectangular_count} equirectangular 2:1 panorama(s)")
    if scan.raw_count:
        signals.append(f"Includes {scan.raw_count} camera RAW file(s)")
    if scan.braw_count:
        signals.append(f"Includes {scan.braw_count} Blackmagic RAW (.braw) clip(s)")

    folder_name = Path(scan.folder).name
    has_gps = scan.gps_count > 0 or scan.reference_count > 0
    is_equirect = scan.sampled_images > 0 and (scan.equirectangular_count / scan.sampled_images) >= 0.5
    is_ipad_depth = any("ipad" in c.lower() for c in scan.cameras) and bool(scan.depth_files)

    turntable_hint = bool(re.search(r"turn[ _-]?table|record[ _-]?player", folder_name, re.I))
    if scan.relative_altitude_count:
        signals.append(f"Relative flight altitude on {scan.relative_altitude_count} sampled image(s)")
    if scan.has_control_files:
        signals.append("Scale bar or ground control files present")
    if turntable_hint:
        signals.append("Folder name suggests a turntable capture")

    if scan.e57_files:
        wf, conf = "terrestrial_lidar", "high"
    elif scan.las_files and scan.image_count == 0:
        wf, conf = "aerial_lidar", "high"
    elif len(ms_bands) >= 2:
        wf, conf = "multispectral_drone", "high"
    elif is_equirect:
        wf, conf = "spherical_panorama", "high"
    elif scan.depth_files or is_ipad_depth:
        wf, conf = "rgbd_depth", "high" if scan.depth_files else "medium"
    elif has_gps and (scan.mrk_files or scan.rinex_files):
        wf, conf = "aerial_ppk", "high"
    elif has_gps and scan.relative_altitude_count:
        wf, conf = "aerial_mapping", "high"
    elif scan.background_candidates or (turntable_hint and scan.image_count):
        wf = "turntable_masks"
        conf = "high" if turntable_hint and scan.background_candidates else "medium"
    elif has_gps and (
        scan.reference_count or any(Path(f).stem.lower() in {"cameras", "camera_reference"} for f in scan.csv_files)
        or any(re.search(r"mavic|phantom|matrice|inspire|zenmuse|anafi", cam, re.I) for cam in scan.cameras)
    ):
        wf, conf = "aerial_mapping", "medium"
    elif scan.has_control_files and scan.image_count:
        wf, conf = "close_range_metrology", "medium"
    elif _FACADE_HINT_RE.search(folder_name):
        wf, conf = "building_facade", "medium"
    elif scan.las_files:
        wf, conf = "aerial_lidar", "medium"
    elif scan.image_count:
        wf, conf = "local_object", "low"
        signals.append("Capture geometry uncertain. Confirm walk-around, turntable or aerial mapping.")
    else:
        wf, conf = "close_range_metrology", "low"

    return build_recommendation_for_workflow(wf, scan, confidence=conf, signals=signals)


def apply_wizard_setup(
    folder: Path,
    rec: WorkflowRecommendation,
    *,
    apply_crs: bool = True,
    save_batch_plan: bool = False,
    scan_images: bool = False,
) -> Project:
    """Apply a :class:`WorkflowRecommendation` to ``folder`` (CRS + optional ``batch_plan.json``)."""
    root = Path(folder).expanduser().resolve()
    proj = Project.open(root)
    if scan_images and not proj.images:
        proj.scan_images()
    if apply_crs and rec.recommended_crs:
        proj.crs = rec.recommended_crs
    proj.save()
    if save_batch_plan and rec.suggested_batch_plan.get("steps"):
        plan = batchmod.BatchPlan.from_dict(rec.suggested_batch_plan)
        plan.save(root / "batch_plan.json")
    return proj


def format_recommendation_text(rec: WorkflowRecommendation) -> str:
    """Render a concise human-readable report for CLI ``mmvii-studio --wizard <folder>``."""
    lines = [
        f"MMVII Studio Import Wizard — {rec.scan.folder}",
        f"  Detected workflow : {rec.title} [{rec.workflow_id}] (confidence: {rec.confidence})",
        f"  Summary           : {rec.summary}",
        f"  Recommended CRS   : {rec.recommended_crs}",
        "",
        "Observed signals:",
    ]
    if rec.scale_guidance:
        lines.insert(4, f"  Scale             : {rec.scale_guidance}")
    for s in rec.signals:
        lines.append(f"  - {s}")
    lines.append("")
    lines.append("Recommended steps:")
    for idx, st in enumerate(rec.steps, 1):
        badge = "Ready" if st.available_now else "Roadmap"
        lines.append(f"  {idx}. [{badge}] {st.title} ({st.menu_or_tool})")
        lines.append(f"     {st.detail}")
    if rec.notes:
        lines.append("")
        lines.append("Notes:")
        for n in rec.notes:
            lines.append(f"  * {n}")
    return "\n".join(lines)
