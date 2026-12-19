"""Tests for No-GPS / Local metric CRS support and synthetic demo dataset generators."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pyproj import CRS

from mmvii_studio import batch, demo, dense, geodata, markers, mesh, mmvii_ori, ortho, report, shapes, targets
from mmvii_studio.exif import ImageInfo
from mmvii_studio.project import (
    LOCAL_CRS_TOKEN,
    LOCAL_METRIC_CRS,
    Project,
    is_local_crs,
    missing_grids,
    parse_crs,
    reproject_xy,
    to_map_xy,
)


def test_local_crs_parsing_and_helpers():
    for tok in ("LOCAL", "local", "Local", "local_metric", "local-metric"):
        c = parse_crs(tok)
        assert c.name == "Local metric (m)"
        assert is_local_crs(c)
        assert is_local_crs(tok)
        assert not c.is_geographic
        assert c.to_epsg() is None

    utm = parse_crs("EPSG:32610")
    assert not is_local_crs(utm)
    assert not is_local_crs("EPSG:32610")
    assert not is_local_crs(None)


def test_project_no_gps_effective_crs_and_gcp_adoption(tmp_path: Path):
    # Case 1: No GPS images, no GCPs -> falls back to Local metric (m)
    imgs = [ImageInfo(path="a.jpg", band="RGB", width=100, height=100)]
    p = Project(root=tmp_path, images=imgs)
    assert p.has_gps is False
    assert p.is_local_frame is True
    assert p.effective_crs() == LOCAL_METRIC_CRS
    assert missing_grids(LOCAL_METRIC_CRS, LOCAL_METRIC_CRS) == []
    # to_map_xy and reproject_xy are safe identity transforms for local metric projects
    assert to_map_xy([(1.5, -2.5)], LOCAL_METRIC_CRS) == [(1.5, -2.5)]
    assert reproject_xy([(1.5, -2.5)], LOCAL_METRIC_CRS, LOCAL_METRIC_CRS) == [(1.5, -2.5)]

    # Case 2: No GPS images, but a surveyed GCP set in EPSG:32610 -> adopts EPSG:32610!
    demo._write_mmvii_gcp_xml(
        tmp_path / "MMVII-PhgrProj" / "ObjCoordWorld" / "Survey",
        "Survey",
        [("G1", 500000.0, 5455000.0, 100.0, 0.02)],
        "EPSG:32610",
    )
    assert len(p.gcp_sets()) == 1
    assert p.gcp_sets()[0].crs == "EPSG:32610"
    eff = p.effective_crs()
    assert eff.to_epsg() == 32610
    assert p.is_local_frame is False


def test_drone_multispectral_demo_end_to_end_batch(tmp_path: Path):
    proj_dir = tmp_path / "drone_demo"
    meta = demo.generate_drone_multispectral_demo(proj_dir)
    assert meta["images"] == 20
    assert meta["captures"] == 4
    assert len(meta["bands"]) == 5

    p = Project.open(proj_dir)
    assert p.has_gps is True
    assert p.is_local_frame is False
    assert p.effective_crs().to_epsg() == 32610
    gsets = p.gcp_sets()
    assert len(gsets) == 1 and len(gsets[0].points) == 5 and gsets[0].crs == "EPSG:32610"

    # Run the bundled batch_plan.json end-to-end!
    plan = batch.BatchPlan.load(proj_dir / "batch_plan.json")
    bres = batch.run_batch(proj_dir, plan)
    assert bres.ok, [(r.kind, r.error) for r in bres.steps if not r.ok]

    prod = proj_dir / "Studio-Products"
    assert (prod / "dense_classified.ply").is_file()
    assert (prod / "dsm.tif").is_file()
    assert (prod / "dtm.tif").is_file()
    assert (prod / "contours.geojson").is_file()
    assert (prod / "site_mesh.obj").is_file()
    assert (prod / "processing_report.pdf").is_file()
    assert (prod / "processing_report.pdf").read_bytes().startswith(b"%PDF-")

    # Verify 5-band multispectral reflectance orthomosaic + NDVI/NDRE/GNDVI outputs
    ortho_step = next(r for r in bres.steps if r.task == "build_ortho")
    ortho_out = Path(ortho_step.output["out_dir"])
    ms_tifs = sorted(ortho_out.glob("ortho_ms_*.tif"))
    ms_tifs = [p for p in ms_tifs if not p.name.endswith("_preview.tif")]
    assert len(ms_tifs) == 1
    ndvi_tifs = sorted(ortho_out.glob("index_ndvi_*.tif"))
    ndvi_tifs = [p for p in ndvi_tifs if not p.name.endswith("_preview.tif")]
    assert len(ndvi_tifs) == 1
    ndvi_r = geodata.read_geotiff(ndvi_tifs[0])
    # West half is vegetated (high NDVI > 0.4), east half is bare soil (NDVI ~ 0)
    valid_ndvi = ndvi_r.data[np.isfinite(ndvi_r.data)]
    assert valid_ndvi.size > 100
    assert float(np.nanpercentile(valid_ndvi, 90)) > 0.4

    # Measure gravel stockpile volume using the bundled polygon shape
    store = shapes.ShapeStore.load(proj_dir)
    pile_poly = next(s for s in store.shapes if s.name == "Gravel Stockpile")
    vol = shapes.compute_stockpile_volume(
        prod / "dsm.tif", [(pt[0], pt[1]) for pt in pile_poly.coords], base_mode="best_fit_plane",
    )
    assert vol.cut_volume > 100.0  # 4.5m tall, 10m radius cone ~ 470 m^3


def test_close_range_nogps_demo_pipeline(tmp_path: Path):
    proj_dir = tmp_path / "close_range_demo"
    meta = demo.generate_close_range_nogps_demo(proj_dir)
    assert meta["has_gps"] is False
    assert meta["images"] == 6
    assert meta["gcps"] == 5
    assert meta["scalebars"] == 2

    p = Project.open(proj_dir)
    assert p.has_gps is False
    assert p.is_local_frame is True
    assert p.effective_crs().name == "Local metric (m)"
    assert len(p.gcp_sets()) == 1 and len(p.gcp_sets()[0].points) == 5

    mstore = markers.MarkerStore.load(proj_dir)
    assert len(mstore.all_observations()) >= 20
    sstore = targets.ScaleBarStore.load(proj_dir)
    assert len(sstore.bars) == 2

    # Build local metric DEM, mesh, true-ortho, volume, and PDF report with zero GPS
    prod = proj_dir / "Studio-Products"
    prod.mkdir(exist_ok=True)
    dem_res = dense.build_dem_from_cloud(
        proj_dir / "artifact.ply", prod, p.effective_crs(),
        dense.DemConfig(label="DSM", resolution=0.05),
    )
    dsm_tif = dem_res.get("DSM").path(dem_res.out_dir, "tif")
    assert dsm_tif.is_file()

    mres = mesh.build_mesh_from_dem(dsm_tif, prod / "artifact_mesh.obj", stride=1)
    assert mres["vertices"] > 100 and mres["faces"] > 100

    ori_dir = proj_dir / "MMVII-PhgrProj" / "Ori" / "CloseRange"
    ores = ortho.orthorectify_mmvii(
        ori_dir, proj_dir, p.effective_crs(),
        ortho.OrthoSettings(dem=dsm_tif, dem_label="DSM", resolution=0.02),
        image_paths=[im.path for im in p.images],
    )
    assert ores.out_dir.is_dir() and len(ores.products) >= 1

    store = shapes.ShapeStore.load(proj_dir)
    dome = next(s for s in store.shapes if s.name == "Artifact Dome")
    vol = shapes.compute_stockpile_volume(
        dsm_tif, [(pt[0], pt[1]) for pt in dome.coords], base_mode="best_fit_plane",
    )
    assert vol.cut_volume > 0.01

    pdf_info = report.generate_pdf_report(
        proj_dir, prod / "report.pdf", report.ReportOptions(title="Close-Range No-GPS Test"),
    )
    pdf_path = Path(pdf_info["pdf_path"])
    assert pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF-")


def test_gui_opens_nogps_project_and_plots_mmvii_poses(tmp_path: Path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QPushButton
    from mmvii_studio.gui.main_window import CRSDialog, MainWindow

    app = QApplication.instance() or QApplication([])

    proj_dir = tmp_path / "gui_nogps"
    demo.generate_close_range_nogps_demo(proj_dir)

    win = MainWindow()
    win.open_project(proj_dir)
    assert win.project is not None
    assert win.project.is_local_frame is True
    assert win.mmvii_ori is not None and len(win.mmvii_ori.poses) == 6
    # Map view should have received the 6 MMVII poses even though 0 images have GPS
    assert len(win.map_view._cams) == 6
    win.close()

    # CRSDialog quick local-metric button sets the field to LOCAL and validates
    dlg = CRSDialog("EPSG:32610", "Local metric (m)")
    local_btn = next(b for b in dlg.findChildren(QPushButton) if "Local metric" in b.text())
    local_btn.click()
    assert dlg.edit.text() == LOCAL_CRS_TOKEN
    assert dlg.edit.is_valid()
    dlg.close()


def test_create_demo_dataset_cli(tmp_path: Path):
    import json
    out_dir = tmp_path / "cli_nogps"
    script = Path(__file__).resolve().parents[1] / "scripts" / "create_demo_dataset.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--preset", "close-range-nogps", "--out", str(out_dir)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(proc.stdout)
    assert info["preset"] == "close-range-nogps"
    assert info["has_gps"] is False
    assert (out_dir / "studio.json").is_file()
