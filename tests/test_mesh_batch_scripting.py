"""Phase 6 tests: OpenMVS & 2.5D Mesh/Texture, 2D/3D Shapes (GeoJSON/DXF), Elevation Profile,
Stockpile Cut/Fill Volume, Batch Process pipeline runner, studio_api & `-r script.py`,
multi-page PDF Processing Report, and headless Qt UI integration.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
from pyproj import CRS

from mmvii_studio import __main__ as cli_main
from mmvii_studio import batch as batchmod
from mmvii_studio import dense as densemod
from mmvii_studio import geodata
from mmvii_studio import lens as lensmod
from mmvii_studio import markers as markersmod
from mmvii_studio import mesh as meshmod
from mmvii_studio import mmvii_ori
from mmvii_studio import report as reportmod
from mmvii_studio import shapes as shapesmod
from mmvii_studio import studio_api
from mmvii_studio import targets as targmod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_synthetic_dem(path: Path, z: np.ndarray, extent=(0.0, 40.0, 0.0, 40.0), epsg: int = 32610) -> Path:
    geodata.write_geotiff(path, z.astype(np.float32), extent, epsg)
    return path


def _write_synthetic_ortho(path: Path, extent=(0.0, 40.0, 0.0, 40.0), epsg: int = 32610) -> Path:
    h, w = 40, 40
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([xx * 6, yy * 6, np.full_like(xx, 120)], axis=-1).clip(0, 255).astype(np.uint8)
    geodata.write_geotiff(path, rgb, extent, epsg)
    return path


def _write_synthetic_cloud_ply(path: Path) -> Path:
    xs = np.linspace(500000.0, 500030.0, 31)
    ys = np.linspace(4500000.0, 4500030.0, 31)
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    z_g = 100.0 + 0.05 * (x - 500000.0)
    is_pile = (x >= 500010.0) & (x <= 500020.0) & (y >= 4500010.0) & (y <= 4500020.0)
    z = np.where(is_pile, z_g + 5.0, z_g)
    xyz = np.column_stack([x, y, z])
    rgb = np.full((len(xyz), 3), 140, dtype=np.uint8)
    return densemod.write_ply(path, xyz, rgb=rgb)


# ---------------------------------------------------------------------------
# 1. Mesh & Texture (mesh.py)
# ---------------------------------------------------------------------------

def test_mesh_providers_openmvs_cmds_and_dem_heightfield_obj(tmp_path):
    provs = meshmod.available_mesh_providers()
    assert [p.id for p in provs] == ["openmvs_mesh", "dem_heightfield"]
    assert provs[1].available is True

    cmds = meshmod.build_openmvs_mesh_commands(
        tmp_path / "scene_dense.mvs", tmp_path / "mvs_out", decimate=0.4, refine=True, texture=True,
    )
    assert [c[0] for c in cmds] == ["ReconstructMesh", "RefineMesh", "TextureMesh"]
    assert "--decimate" in cmds[0] and "--max-texture-size" in cmds[2]

    # 20x20 DEM at 1 m/px -> vertex centres span 19m x 19m => 361 m^2 flat area
    z_flat = np.full((20, 20), 50.0, dtype=np.float32)
    dem_path = _write_synthetic_dem(tmp_path / "flat.tif", z_flat, extent=(0.0, 20.0, 0.0, 20.0))
    ortho_path = _write_synthetic_ortho(tmp_path / "ortho.tif", extent=(0.0, 20.0, 0.0, 20.0))

    out_obj = tmp_path / "flat_mesh.obj"
    res = meshmod.build_mesh_from_dem(dem_path, out_obj, stride=1, ortho_texture=ortho_path)
    assert res["vertices"] == 400
    assert res["faces"] == 19 * 19 * 2
    assert math.isclose(res["surface_area_m2"], 361.0, rel_tol=1e-3)
    assert out_obj.is_file()
    assert Path(res["mtl_path"]).is_file()
    assert Path(res["texture_path"]).is_file()

    # Roundtrip read_obj_mesh
    md = meshmod.read_obj_mesh(out_obj)
    assert md.n_vertices == 400
    assert md.n_faces == 722
    assert md.uvs is not None and md.uvs.shape == (400, 2)
    assert float(md.uvs.min()) >= 0.0 and float(md.uvs.max()) <= 1.0
    assert md.texture_path is not None and md.texture_path.is_file()

    # 45-degree sloped DEM -> surface area should be 361 * sqrt(2) ≈ 510.53 m^2
    _, cols = np.mgrid[0:20, 0:20]
    dem_slope = _write_synthetic_dem(tmp_path / "slope45.tif", cols.astype(np.float32), extent=(0.0, 20.0, 0.0, 20.0))
    res_s = meshmod.build_mesh_from_dem(dem_slope, tmp_path / "slope45.obj", stride=1)
    assert math.isclose(res_s["surface_area_m2"], 361.0 * math.sqrt(2.0), rel_tol=1e-2)


# ---------------------------------------------------------------------------
# 2. Shapes (GeoJSON/DXF), Elevation Profile & Stockpile Volume (shapes.py)
# ---------------------------------------------------------------------------

def test_shapes_store_geojson_dxf_and_measurements(tmp_path):
    store = shapesmod.ShapeStore(tmp_path)
    s_pt = store.add("BenchMark 1", "point", [(10.0, 20.0, 105.5)])
    s_ln = store.add("Transect A", "polyline", [(2.0, 20.0), (22.0, 20.0)])
    s_pg = store.add("Stockpile 1", "polygon", [(8.0, 8.0), (24.0, 8.0), (24.0, 24.0), (8.0, 24.0)])
    store.save()

    reloaded = shapesmod.ShapeStore.load(tmp_path)
    assert len(reloaded.shapes) == 3
    assert reloaded.get(s_pt.id).name == "BenchMark 1"

    # GeoJSON roundtrip
    gj = tmp_path / "shapes.geojson"
    reloaded.export_geojson(gj, epsg=32610)
    store2 = shapesmod.ShapeStore(tmp_path / "other")
    added = store2.import_geojson(gj)
    assert len(added) == 3
    assert [s.kind for s in added] == ["point", "polyline", "polygon"]

    # DXF R12 export
    dxf = tmp_path / "shapes.dxf"
    reloaded.export_dxf(dxf)
    dxf_txt = dxf.read_text(encoding="ascii")
    assert "POINT" in dxf_txt and "POLYLINE" in dxf_txt and "VERTEX" in dxf_txt and "SEQEND" in dxf_txt

    # Analytical Elevation Profile on a linear ramp: z = 100 + 0.5 * x over x in [2..22] (20m run, +10m rise)
    rows, cols = np.mgrid[0:40, 0:40]
    x_center = cols.astype(np.float32) + 0.5
    ramp_dem = _write_synthetic_dem(tmp_path / "ramp.tif", 100.0 + 0.5 * x_center, extent=(0.0, 40.0, 0.0, 40.0))
    prof = shapesmod.sample_elevation_profile(ramp_dem, s_ln.xy, n_samples=101)
    assert math.isclose(prof.length_2d, 20.0, rel_tol=1e-4)
    assert math.isclose(prof.elevation_gain, 10.0, rel_tol=2e-2)
    assert math.isclose(prof.elevation_loss, 0.0, abs_tol=1e-3)
    assert math.isclose(prof.length_3d, math.hypot(20.0, 10.0), rel_tol=2e-2)
    csv_out = prof.write_csv(tmp_path / "profile.csv")
    assert len(csv_out.read_text().splitlines()) == 102

    # Analytical Stockpile Volume: flat z=10 ground with a 10m x 10m x +4m block (+400 m^3 cut)
    # and an adjacent 10m x 5m x -2m excavation pit (+100 m^3 fill)
    z_vol = np.full((40, 40), 10.0, dtype=np.float32)
    # Rows run from top (y=40) down to bottom (y=0); cols run x=0..40
    # Block at x in [10, 20), y in [10, 20) -> rows [20..30), cols [10..20)
    z_vol[20:30, 10:20] = 14.0
    vol_dem = _write_synthetic_dem(tmp_path / "stockpile.tif", z_vol, extent=(0.0, 40.0, 0.0, 40.0))

    # Polygon surrounding the block on z=10 boundary: [8..24] x [8..24]
    vr_best = shapesmod.compute_stockpile_volume(vol_dem, s_pg.xy, base_mode="best_fit_plane")
    assert math.isclose(vr_best.cut_volume, 400.0, rel_tol=1e-3)
    assert math.isclose(vr_best.fill_volume, 0.0, abs_tol=1e-3)
    assert math.isclose(vr_best.net_volume, 400.0, rel_tol=1e-3)
    assert math.isclose(vr_best.area_2d, 256.0, rel_tol=1e-3)

    vr_mean = shapesmod.compute_stockpile_volume(vol_dem, s_pg.xy, base_mode="mean_boundary")
    assert math.isclose(vr_mean.cut_volume, 400.0, rel_tol=1e-3)

    # Custom base at z=12m: 100 cells at z=14 give +200 m^3 cut, 156 cells at z=10 give 312 m^3 fill
    vr_cust = shapesmod.compute_stockpile_volume(vol_dem, s_pg.xy, base_mode="custom_level", custom_level=12.0)
    assert math.isclose(vr_cust.cut_volume, 200.0, rel_tol=1e-3)
    assert math.isclose(vr_cust.fill_volume, 312.0, rel_tol=1e-3)
    assert math.isclose(vr_cust.net_volume, -112.0, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 3. Batch Process runner (batch.py)
# ---------------------------------------------------------------------------

def test_batch_plan_persistence_execution_and_cancellation(tmp_path):
    ply_in = _write_synthetic_cloud_ply(tmp_path / "dense.ply")

    plan = batchmod.BatchPlan(steps=[
        batchmod.BatchStep("classify_ground", {"ply_in": ply_in.name, "provider": "native", "cell_size_m": 20.0, "grid_step_m": 1.0}),
        batchmod.BatchStep("build_dem", {"ply_in": "Studio-Products/dense_classified.ply", "label": "DSM", "resolution": 1.0, "aggregation": "max"}),
        batchmod.BatchStep("build_dem", {"ply_in": "Studio-Products/dense_classified.ply", "label": "DTM", "resolution": 1.0, "classes": [2], "aggregation": "mean"}),
        batchmod.BatchStep("build_contours", {"dem_path": "Studio-Products/dsm.tif", "out_path": "Studio-Products/c.geojson", "interval": 1.0, "provider": "native"}),
        batchmod.BatchStep("build_mesh", {"dem_path": "Studio-Products/dsm.tif", "out_obj": "Studio-Products/mesh.obj", "stride": 2}),
        batchmod.BatchStep("scan_images", {}, enabled=False, label="Disabled step"),
        batchmod.BatchStep("generate_report", {"out_pdf": "Studio-Products/batch_report.pdf", "title": "Batch Test Report"}),
    ])
    plan_file = plan.save(tmp_path / "plan.json")
    loaded = batchmod.BatchPlan.load(plan_file)
    assert len(loaded.steps) == 7

    logs: list[str] = []
    res = batchmod.run_batch(tmp_path, loaded, on_log=logs.append)
    assert res.ok is True
    assert [s.status for s in res.steps] == ["ok", "ok", "ok", "ok", "ok", "skipped", "ok"]
    assert (tmp_path / "Studio-Products" / "dsm.tif").is_file()
    assert (tmp_path / "Studio-Products" / "dtm.tif").is_file()
    assert (tmp_path / "Studio-Products" / "c.geojson").is_file()
    assert (tmp_path / "Studio-Products" / "mesh.obj").is_file()
    pdf_path = tmp_path / "Studio-Products" / "batch_report.pdf"
    assert pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF-")

    # Cancellation stops immediately
    cancel_ev = threading.Event()
    cancel_ev.set()
    res_c = batchmod.run_batch(tmp_path, loaded, cancelled=cancel_ev)
    assert len(res_c.steps) == 1 and res_c.steps[0].status == "cancelled"


# ---------------------------------------------------------------------------
# 4. studio_api & headless `-r script.py` + Multi-page PDF Report
# ---------------------------------------------------------------------------

def test_studio_api_cli_run_script_and_multipage_pdf_report(tmp_path):
    proj_dir = tmp_path / "survey"
    proj_dir.mkdir()
    _write_synthetic_cloud_ply(proj_dir / "cloud.ply")

    # Add MMVII orientation, GCP marker, scale bar, and shape so all 4 PDF pages render!
    ori_dir = proj_dir / "MMVII-PhgrProj" / "Ori" / "InitGlob"
    cal = lensmod.Calibration(source="Cam1", width=4000, height=3000, f=3200.0, k1=-0.04, k2=0.01)
    ori = mmvii_ori.MMVIIOrientation(
        name="InitGlob", folder=ori_dir, calibrations={"Cam1": cal},
        poses=[
            mmvii_ori.MMVIICameraPose(image="IMG_1.JPG", calib_name="Cam1", center=(500005.0, 4500010.0, 150.0), rot=np.eye(3)),
            mmvii_ori.MMVIICameraPose(image="IMG_2.JPG", calib_name="Cam1", center=(500025.0, 4500020.0, 150.0), rot=np.eye(3)),
        ],
    )
    mmvii_ori.write_orientation(ori_dir, ori)

    ms_store = markersmod.MarkerStore([
        markersmod.MarkerObs(marker="GCP1", image="IMG_1.JPG", u=1000.0, v=800.0),
        markersmod.MarkerObs(marker="GCP1", image="IMG_2.JPG", u=1100.0, v=820.0),
    ])
    ms_store.save(proj_dir)

    sb_store = targmod.ScaleBarStore([
        targmod.ScaleBar(point_a="GCP1", point_b="CHK1", distance_m=14.1421, sigma_m=0.002),
    ])
    sb_store.save(proj_dir)

    sh_store = shapesmod.ShapeStore(proj_dir)
    sh_store.add("Pile", "polygon", [(500008.0, 4500008.0), (500022.0, 4500008.0), (500022.0, 4500022.0), (500008.0, 4500022.0)])
    sh_store.save()

    # Write a standalone Metashape-style automation script and execute via `mmvii-studio -r script.py project`
    script = tmp_path / "run_pipeline.py"
    script.write_text(
        "assert chunk is not None\n"
        "chunk.crs = 'EPSG:32610'\n"
        "chunk.classify_ground('cloud.ply', 'Studio-Products/cls.ply', provider='native')\n"
        "chunk.build_dem('Studio-Products/cls.ply', label='DSM', resolution=1.0, aggregation='max')\n"
        "vr = chunk.measure_volume('Studio-Products/dsm.tif', [(500008, 4500008), (500022, 4500008), (500022, 4500022), (500008, 4500022)])\n"
        "rep = chunk.generate_report('Studio-Products/script_report.pdf', title='Scripted Report')\n"
        "import json, pathlib\n"
        "(chunk.root / 'script_out.json').write_text(json.dumps({'cut': vr.cut_volume, 'pages': rep['pages']}))\n",
        encoding="utf-8",
    )

    rc = cli_main.main(["-r", str(script), str(proj_dir)])
    assert rc == 0

    out = json.loads((proj_dir / "script_out.json").read_text())
    assert out["cut"] > 300.0
    assert out["pages"] == 4  # Cover+Map, Calibration, GCPs+ScaleBars, DEM+Products
    pdf_file = proj_dir / "Studio-Products" / "script_report.pdf"
    assert pdf_file.is_file() and pdf_file.read_bytes().startswith(b"%PDF-") and pdf_file.stat().st_size > 5_000


# ---------------------------------------------------------------------------
# 5. Headless Qt UI tests (Console, Dialogs, SceneView Mesh, MainWindow)
# ---------------------------------------------------------------------------

def test_phase6_qt_ui_console_dialogs_and_main_window(tmp_path):
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.console_dock import PythonConsoleDock
    from mmvii_studio.gui.main_window import MainWindow
    from mmvii_studio.gui.phase6_dialogs import (
        BatchProcessDialog, BuildMeshDialog, GenerateReportDialog, ShapesMeasureDialog,
    )
    from mmvii_studio.gui.scene_view import SceneView

    app = QApplication.instance() or QApplication([])

    z = np.full((24, 24), 10.0, dtype=np.float32)
    z[8:16, 8:16] = 14.0
    dem_p = _write_synthetic_dem(tmp_path / "dem.tif", z, extent=(0.0, 24.0, 0.0, 24.0))
    obj_p = tmp_path / "m.obj"
    meshmod.build_mesh_from_dem(dem_p, obj_p, stride=2)
    md = meshmod.read_obj_mesh(obj_p)

    # SceneView Mesh layer
    sv = SceneView()
    sv.set_data([], [], "mesh test", mesh_data=md)
    assert sv.boxes["Mesh"].isEnabled()
    assert str(md.n_faces) in sv.boxes["Mesh"].text()

    # PythonConsoleDock execution
    cons = PythonConsoleDock()
    cons.bind_project(tmp_path)
    out = cons.execute_code("chunk.label")
    assert tmp_path.name in out

    # Dialogs
    d_mesh = BuildMeshDialog(tmp_path, [("DSM", dem_p)], [], has_region=True)
    assert d_mesh.provider_id() in ("openmvs_mesh", "dem_heightfield")

    sstore = shapesmod.ShapeStore(tmp_path)
    sstore.add("P1", "polygon", [(4.0, 4.0), (20.0, 4.0), (20.0, 20.0), (4.0, 20.0)])
    sstore.save()
    d_sh = ShapesMeasureDialog(tmp_path, sstore, [("DSM", dem_p)], epsg=32610)
    d_sh.list_widget.setCurrentRow(0)
    d_sh._compute_volume()
    assert d_sh.last_volume is not None and d_sh.last_volume[1].cut_volume > 100.0
    d_sh._compute_profile()
    assert d_sh.last_profile is not None and d_sh.last_profile[1].length_2d > 50.0

    d_batch = BatchProcessDialog(tmp_path)
    d_batch._add_step()
    assert len(d_batch.batch_plan().steps) == 1

    d_rep = GenerateReportDialog(tmp_path)
    assert d_rep.output_path().suffix == ".pdf"

    # MainWindow Phase 6 actions + Python Console binding
    mw = MainWindow()
    for attr in ("act_build_mesh", "act_batch_process", "act_shapes", "act_generate_report", "act_run_script", "py_console_dock"):
        assert hasattr(mw, attr)
    mw.open_project(tmp_path)
    assert mw.shape_store is not None and len(mw.shape_store.shapes) == 1
    assert mw.py_console.namespace["chunk"].root == tmp_path.resolve()
    mw.close()
    app.processEvents()
