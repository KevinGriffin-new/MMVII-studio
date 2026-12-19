"""Phase 5 tests: Dense MVS providers, 3D Region Box & cloud modes, Ground Classification,
DSM/DTM gridding, Contours (GeoJSON/DXF), True-Ortho (occlusion, color balance, Draw Patch),
DEM Slope/Aspect, and headless Qt UI integration.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pyproj import CRS

from mmvii_studio import dense as densemod
from mmvii_studio import geodata
from mmvii_studio import lens as lensmod
from mmvii_studio import metashape as ms
from mmvii_studio import mmvii_ori
from mmvii_studio import ortho as orthomod


# ---------------------------------------------------------------------------
# 1. Slope & Aspect derivatives (geodata.py)
# ---------------------------------------------------------------------------

def test_slope_and_aspect_analytical_planes():
    # Flat horizontal plane -> slope 0 deg everywhere
    flat = np.full((25, 25), 100.0, dtype=np.float32)
    sl_flat = geodata.slope_deg(flat, resolution=1.0)
    assert np.allclose(sl_flat, 0.0, atol=1e-4)

    # 45-degree east-facing slope: z decreases eastward (dz/dx = -1, dz/dy = 0)
    # Row increases southward, col increases eastward.
    rows, cols = np.mgrid[0:25, 0:25]
    east_plane = (100.0 - cols.astype(np.float32))
    sl_e = geodata.slope_deg(east_plane, resolution=1.0)
    asp_e = geodata.aspect_deg(east_plane, resolution=1.0)
    assert np.allclose(sl_e[2:-2, 2:-2], 45.0, atol=1e-2)
    assert np.allclose(asp_e[2:-2, 2:-2], 90.0, atol=1e-1)  # East = 90 deg

    # 45-degree south-facing slope: z decreases southward (dz/drow = -1)
    south_plane = (100.0 - rows.astype(np.float32))
    sl_s = geodata.slope_deg(south_plane, resolution=1.0)
    asp_s = geodata.aspect_deg(south_plane, resolution=1.0)
    assert np.allclose(sl_s[2:-2, 2:-2], 45.0, atol=1e-2)
    assert np.allclose(asp_s[2:-2, 2:-2], 180.0, atol=1e-1)  # South = 180 deg

    # NaN preservation
    east_plane[12, 12] = np.nan
    assert np.isnan(geodata.slope_deg(east_plane, 1.0)[12, 12])
    assert np.isnan(geodata.aspect_deg(east_plane, 1.0)[12, 12])


# ---------------------------------------------------------------------------
# 2. Dense MVS providers, MMVII -> COLMAP export & verified CLI builders
# ---------------------------------------------------------------------------

def _sample_mmvii_orientation() -> mmvii_ori.MMVIIOrientation:
    cal = lensmod.Calibration(
        source="CalCam", width=4000, height=3000, f=3200.0, cx=12.5, cy=-8.0,
        k1=-0.05, k2=0.01, p1=1e-4, p2=-2e-4, b1=1.5,
    )
    # 90-degree yaw rotation around Z for pose 2
    R1 = np.eye(3, dtype=np.float64)
    c, s = math.cos(0.35), math.sin(0.35)
    R2 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    poses = [
        mmvii_ori.MMVIICameraPose(image="IMG_0001.JPG", calib_name="CalCam", center=(500.0, 600.0, 120.0), rot=R1),
        mmvii_ori.MMVIICameraPose(image="IMG_0002.JPG", calib_name="CalCam", center=(520.0, 605.0, 121.5), rot=R2),
    ]
    return mmvii_ori.MMVIIOrientation(
        name="InitGlob", folder=Path("/tmp/Ori-InitGlob"),
        calibrations={"CalCam": cal}, poses=poses,
    )


def _quat_wxyz_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def test_available_dense_providers_and_cli_builders(tmp_path):
    provs = densemod.available_dense_providers()
    ids = [p.id for p in provs]
    assert ids == ["openmvs", "colmap", "mmvii_epip", "pdal", "gdal_contour"]

    c_rect = densemod.build_mmvii_epip_rect_cmd(
        "IMG_1.tif", "IMG_2.tif", "InitGlob", tiep_dir="TieP", out_dir="EpipOut",
    )
    assert c_rect == [
        "EpipRectification", "IMG_1.tif", "IMG_2.tif", "InitGlob",
        "TieP=TieP", "SaveModel=true", "Mask=true", "OutDir=EpipOut",
    ]
    c_rect_z = densemod.build_mmvii_epip_rect_cmd(
        "IMG_1.tif", "IMG_2.tif", "InitGlob", z_interval=(10.0, 50.0), save_model=False, mask=False,
    )
    assert c_rect_z == ["EpipRectification", "IMG_1.tif", "IMG_2.tif", "InitGlob", "ZIntv=[10,50]"]

    c_match = densemod.build_mmvii_dense_match_cmd("Epip", "E1.tif", "E2.tif", out_px="Px.tif", sz_tile=(512, 512))
    assert c_match == ["DenseMatchEpipGen", "Epip", "E1.tif", "E2.tif", "Out=Px.tif", "SzTile=[512,512]"]

    col_cmds = densemod.build_colmap_mvs_commands(tmp_path / "imgs", tmp_path / "sparse", tmp_path / "ws", downscale=4)
    assert [c[1] for c in col_cmds] == ["image_undistorter", "patch_match_stereo", "stereo_fusion"]
    assert "2000" in col_cmds[0]

    omvs_cmds = densemod.build_openmvs_commands(tmp_path / "imgs", tmp_path / "ws", tmp_path / "mvs", resolution_level=2)
    assert [c[0] for c in omvs_cmds] == ["InterfaceCOLMAP", "DensifyPointCloud"]
    assert "--resolution-level" in omvs_cmds[1]


def test_export_mmvii_to_colmap_geometry_roundtrip(tmp_path):
    ori = _sample_mmvii_orientation()
    out = densemod.export_mmvii_to_colmap(ori, tmp_path / "sparse")
    assert (out / "cameras.txt").is_file()
    assert (out / "images.txt").is_file()
    assert (out / "points3D.txt").is_file()

    cam_rows = [ln for ln in (out / "cameras.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    assert len(cam_rows) == 1
    parts = cam_rows[0].split()
    assert parts[1] == "OPENCV"
    assert int(parts[2]) == 4000 and int(parts[3]) == 3000
    assert math.isclose(float(parts[4]), 3201.5, rel_tol=1e-6)  # fx = f + b1
    assert math.isclose(float(parts[5]), 3200.0, rel_tol=1e-6)  # fy = f
    assert math.isclose(float(parts[6]), 2012.5, rel_tol=1e-6)  # cx = W/2 + cx
    assert math.isclose(float(parts[7]), 1492.0, rel_tol=1e-6)  # cy = H/2 + cy

    img_rows = [ln for ln in (out / "images.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    assert len(img_rows) == 2
    for row, pose in zip(img_rows, ori.poses):
        p = row.split()
        qw, qx, qy, qz = map(float, p[1:5])
        t = np.array(list(map(float, p[5:8])), dtype=np.float64)
        R_w2c = _quat_wxyz_to_rot(qw, qx, qy, qz)
        assert np.allclose(R_w2c, pose.rot.T, atol=1e-6)
        C_rec = -R_w2c.T @ t
        assert np.allclose(C_rec, np.array(pose.center), atol=1e-5)
        assert p[9] == pose.image_key


# ---------------------------------------------------------------------------
# 3. PLY write/read roundtrip, RegionBox clipping & Cloud display modes
# ---------------------------------------------------------------------------

def test_ply_roundtrip_region_clip_and_color_modes(tmp_path):
    xyz = np.array([
        [0.0, 0.0, 10.0],
        [5.0, 5.0, 15.0],
        [10.0, 10.0, 20.0],
        [50.0, 50.0, 30.0],
    ], dtype=np.float64)
    rgb = np.array([
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [128, 128, 128],
    ], dtype=np.uint8)
    cls = np.array([densemod.ASPRS_GROUND, densemod.ASPRS_BUILDING, densemod.ASPRS_HIGH_VEG, densemod.ASPRS_UNCLASSIFIED], dtype=np.uint8)
    conf = np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float32)

    ply = densemod.write_ply(tmp_path / "cloud.ply", xyz, rgb=rgb, classification=cls, confidence=conf)
    pc = geodata.read_ply(ply, max_points=1000)
    assert pc.total == 4
    assert np.allclose(pc.xyz, xyz)
    assert np.array_equal(pc.props["classification"], cls)
    assert np.allclose(pc.props["confidence"], conf, atol=1e-5)

    # Region clipping keeps only the first 3 points
    box = densemod.RegionBox(-1.0, 12.0, -1.0, 12.0, 0.0, 25.0)
    clipped = densemod.clip_cloud_region(pc, box)
    assert len(clipped.xyz) == 3
    assert len(clipped.props["classification"]) == 3

    # All 4 colorization modes return valid Nx3 float32 in [0, 1]
    for mode in ("Colors", "Elevation", "Classes", "Confidence"):
        cols = densemod.colorize_cloud_by_mode(pc, mode)
        assert cols.shape == (4, 3)
        assert cols.dtype == np.float32
        assert float(cols.min()) >= 0.0 and float(cols.max()) <= 1.0
    # Ground point (idx 0) should match brown ASPRS class 2 color
    cls_cols = densemod.colorize_cloud_by_mode(pc, "Classes")
    expected_ground = np.array(densemod.ASPRS_CLASS_COLORS[densemod.ASPRS_GROUND], dtype=np.float32) / 255.0
    assert np.allclose(cls_cols[0], expected_ground, atol=1e-3)


# ---------------------------------------------------------------------------
# 4. Ground classification, DSM/DTM gridding, and GeoJSON/DXF Contours
# ---------------------------------------------------------------------------

def _synthetic_terrain_with_building_ply(path: Path) -> tuple[Path, np.ndarray]:
    """Create a 40m x 40m gently sloped terrain with a 10m x 10m, +12m tall building in the center."""
    xs = np.linspace(500000.0, 500040.0, 81)
    ys = np.linspace(4500000.0, 4500040.0, 81)
    gx, gy = np.meshgrid(xs, ys)
    x = gx.ravel()
    y = gy.ravel()
    z_ground = 100.0 + 0.05 * (x - 500000.0) + 0.02 * (y - 4500000.0)
    is_bldg = (x >= 500015.0) & (x <= 500025.0) & (y >= 4500015.0) & (y <= 4500025.0)
    z = np.where(is_bldg, z_ground + 12.0, z_ground)
    xyz = np.column_stack([x, y, z])
    rgb = np.where(is_bldg[:, None], np.array([200, 60, 60], dtype=np.uint8), np.array([80, 140, 70], dtype=np.uint8))
    densemod.write_ply(path, xyz, rgb=rgb)
    return path, is_bldg


def test_ground_classification_dsm_dtm_and_contours(tmp_path):
    ply_in, is_bldg = _synthetic_terrain_with_building_ply(tmp_path / "scene.ply")
    ply_cls = tmp_path / "scene_classified.ply"

    cfg = densemod.GroundClassConfig(
        max_angle_deg=10.0, max_distance_m=1.0, cell_size_m=24.0, max_terrain_slope_deg=10.0, grid_step_m=1.0,
    )
    res = densemod.classify_ground_points(ply_in, ply_cls, cfg, provider="native")
    assert res["provider"] == "native_numpy"
    assert res["total_points"] == len(is_bldg)

    pc = geodata.read_ply(ply_cls, max_points=100_000)
    cls = pc.props["classification"]
    ground_recall = float(np.mean(cls[~is_bldg] == densemod.ASPRS_GROUND))
    bldg_rejection = float(np.mean(cls[is_bldg] != densemod.ASPRS_GROUND))
    assert ground_recall > 0.92, f"Expected >92% ground recall, got {ground_recall:.2%}"
    assert bldg_rejection > 0.90, f"Expected >90% building rejection, got {bldg_rejection:.2%}"

    # Build DSM (all points, max Z) and DTM (ASPRS ground class 2 only, mean Z)
    crs = CRS.from_epsg(32610)
    sp_dir = tmp_path / densemod.STUDIO_PRODUCTS_DIR
    dsm_res = densemod.build_dem_from_cloud(
        ply_cls, sp_dir, crs, densemod.DemConfig(label="DSM", resolution=1.0, classes=(), aggregation="max"),
    )
    dtm_res = densemod.build_dem_from_cloud(
        ply_cls, sp_dir, crs, densemod.DemConfig(label="DTM", resolution=1.0, classes=(2,), aggregation="mean"),
    )
    assert dsm_res.get("DSM") is not None
    assert dtm_res.get("DSM") is not None and dtm_res.get("DTM") is not None

    dsm_tif = dtm_res.get("DSM").path(sp_dir, "tif")
    dtm_tif = dtm_res.get("DTM").path(sp_dir, "tif")
    r_dsm = geodata.read_geotiff(dsm_tif, geodata.DEM_NODATA)
    r_dtm = geodata.read_geotiff(dtm_tif, geodata.DEM_NODATA)
    dsm_max = float(np.nanmax(r_dsm.data))
    dtm_max = float(np.nanmax(r_dtm.data))
    assert dsm_max >= 111.5, f"DSM should capture the +12m building peak, got {dsm_max}"
    assert dtm_max <= 104.5, f"DTM should strip the building, got {dtm_max}"

    # Generate GeoJSON contours from DSM
    gj_path = sp_dir / "contours_dsm.geojson"
    c_gj = densemod.generate_contours(dsm_tif, gj_path, densemod.ContourConfig(interval=1.0), provider="native")
    assert c_gj["provider"] == "native_contourpy"
    assert c_gj["feature_count"] > 5
    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert gj["crs"]["properties"]["name"] == "EPSG:32610"
    assert all(f["geometry"]["type"] == "LineString" and "elevation" in f["properties"] for f in gj["features"])

    # Generate DXF contours from DTM
    dxf_path = sp_dir / "contours_dtm.dxf"
    c_dxf = densemod.generate_contours(dtm_tif, dxf_path, densemod.ContourConfig(interval=0.5), provider="native")
    assert c_dxf["feature_count"] > 0
    dxf_txt = dxf_path.read_text(encoding="ascii")
    assert "POLYLINE" in dxf_txt and "VERTEX" in dxf_txt and "SEQEND" in dxf_txt


# ---------------------------------------------------------------------------
# 5. True-Ortho: Occlusion, Radiometric Color Balancing & Draw Patch
# ---------------------------------------------------------------------------

def test_point_in_polygon_and_ray_visibility_over_wall(tmp_path):
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    px = np.array([5.0, -2.0, 15.0, 1.0])
    py = np.array([5.0, 5.0, 5.0, 9.0])
    assert list(orthomod.point_in_polygon(px, py, poly)) == [True, False, False, True]

    # Build a 40x40m DSM at z=0 with a 15m tall north-south wall at x in [18, 22]
    dem_arr = np.zeros((40, 40), dtype=np.float32)
    dem_arr[:, 18:22] = 15.0
    extent = (0.0, 40.0, 0.0, 40.0)
    dem_path = tmp_path / "wall_dsm.tif"
    geodata.write_geotiff(dem_path, dem_arr, extent, 32610)
    dem = geodata.read_geotiff(dem_path, geodata.DEM_NODATA)

    # Ground points in the courtyard east of the wall (x=25, y=20, z=0)
    gx = np.array([25.0, 10.0])
    gy = np.array([20.0, 20.0])
    gz = np.array([0.0, 0.0])

    # Oblique camera west of the wall at (10, 20, 20): sees x=10, blocked from x=25 by the 15m wall!
    vis_west = orthomod.ray_visible_over_dem(dem, 0.0, gx, gy, gz, (10.0, 20.0, 20.0), n_steps=20, tol=0.25)
    assert list(vis_west) == [False, True]

    # Nadir camera east of the wall at (26, 20, 20): sees x=25 cleanly, blocked from x=10 by wall!
    vis_east = orthomod.ray_visible_over_dem(dem, 0.0, gx, gy, gz, (26.0, 20.0, 20.0), n_steps=20, tol=0.25)
    assert list(vis_east) == [True, False]


def _make_two_camera_mmvii_project(tmp_path: Path) -> tuple[Path, Path, Path, list[Path], CRS]:
    """Create a 2-camera nadir MMVII orientation where cam 2 has 0.55x exposure of cam 1."""
    crs = CRS.from_epsg(32610)
    ori_dir = tmp_path / "MMVII-PhgrProj" / "Ori" / "TestOri"
    ori_dir.mkdir(parents=True)

    # Render both cameras viewing the exact same world-space ground albedo (X, Y) at z=0:
    # For nadir camera at (cx, cy, 50) with f=200, pixel (u, v) sees world:
    #   X = cx + (u - 100) * (50 / 200), Y = cy - (v - 100) * (50 / 200)
    w, h, f_px = 200, 200, 200.0
    yy, xx = np.mgrid[0:h, 0:w]

    def _render_cam(cx: float, cy: float, exposure: float, blue_bias: float = 0.0) -> np.ndarray:
        wx = cx + (xx - w * 0.5) * (50.0 / f_px)
        wy = cy - (yy - h * 0.5) * (50.0 / f_px)
        pat = 180.0 + 20.0 * np.sin(wx * 0.25) + 15.0 * np.cos(wy * 0.25)
        rgb = np.stack([pat, pat * 0.9, pat * 0.8], axis=-1) * exposure
        rgb[:, :, 2] += blue_bias
        return np.clip(rgb, 0, 255).astype(np.uint8)

    img1 = _render_cam(100.0, 100.0, exposure=1.0)
    img2 = _render_cam(120.0, 100.0, exposure=0.55, blue_bias=25.0)

    p1 = tmp_path / "cam1.png"
    p2 = tmp_path / "cam2.png"
    Image.fromarray(img1).save(p1)
    Image.fromarray(img2).save(p2)

    # Nadir camera rotation: camera X=+East, Y=-North (down in image), Z=-Up (into ground)
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    cal = lensmod.Calibration(source="CamA", width=w, height=h, f=f_px, cx=0.0, cy=0.0)
    ori = mmvii_ori.MMVIIOrientation(
        name="TestOri",
        folder=ori_dir,
        calibrations={"CamA": cal},
        poses=[
            mmvii_ori.MMVIICameraPose(image="cam1.png", calib_name="CamA", center=(100.0, 100.0, 50.0), rot=R_nadir),
            mmvii_ori.MMVIICameraPose(image="cam2.png", calib_name="CamA", center=(120.0, 100.0, 50.0), rot=R_nadir),
        ],
    )
    mmvii_ori.write_orientation(ori_dir, ori)

    # Flat DEM at z=0 covering [60..160] x [60..140]
    dem_path = tmp_path / "flat_dem.tif"
    geodata.write_geotiff(dem_path, np.zeros((40, 50), dtype=np.float32), (60.0, 160.0, 60.0, 140.0), 32610)
    return tmp_path, ori_dir, dem_path, [p1, p2], crs


def test_true_ortho_color_balance_occlusion_and_draw_patch(tmp_path):
    root, ori_dir, dem_path, imgs, crs = _make_two_camera_mmvii_project(tmp_path)

    # 1. Baseline without color balance
    s_raw = orthomod.OrthoSettings(
        dem=dem_path, dem_label="Raw", resolution=0.5, resampling="Bilinear",
        occlusion_check=True, color_balance=False,
    )
    res_raw = orthomod.orthorectify_mmvii(ori_dir, root, crs, s_raw, image_paths=imgs)
    prod_raw = res_raw.get("Studio ortho on Raw")
    assert prod_raw is not None
    assert prod_raw.info["occlusion_check"] is True
    assert prod_raw.info["color_balance"] is False

    # 2. Color-balanced true-ortho
    s_bal = orthomod.OrthoSettings(
        dem=dem_path, dem_label="Balanced", resolution=0.5, resampling="Bilinear",
        occlusion_check=True, color_balance=True,
    )
    res_bal = orthomod.orthorectify_mmvii(ori_dir, root, crs, s_bal, image_paths=imgs)
    prod_bal = res_bal.get("Studio ortho on Balanced")
    assert prod_bal is not None
    assert prod_bal.info["color_balance"] is True
    assert prod_bal.info["color_gains"] is not None

    import tifffile
    o_raw = tifffile.imread(prod_raw.path(res_raw.out_dir, "tif"))
    o_bal = tifffile.imread(prod_bal.path(res_bal.out_dir, "tif"))
    src = tifffile.imread(prod_bal.path(res_bal.out_dir, "source"))

    # Measure mean red-channel jump between cam 1 (src==1) and cam 2 (src==2)
    step_raw = abs(float(o_raw[src == 1, 0].mean()) - float(o_raw[src == 2, 0].mean()))
    step_bal = abs(float(o_bal[src == 1, 0].mean()) - float(o_bal[src == 2, 0].mean()))
    assert step_raw > 50.0, f"Expected large exposure step without balancing, got {step_raw:.1f}"
    assert step_bal < step_raw * 0.25, f"Color balancing should reduce step sharply ({step_raw:.1f} -> {step_bal:.1f})"

    # 3. Interactive Draw Patch: override a polygon inside cam 1's territory (x in [102..108], y in [95..105]) to use cam2
    ori_loaded = mmvii_ori.read_orientation(ori_dir)
    cams, _ = orthomod.cameras_from_mmvii(ori_loaded, root, imgs)
    patch = orthomod.OrthoPatch(
        polygon=((102.0, 95.0), (108.0, 95.0), (108.0, 105.0), (102.0, 105.0)),
        camera_name="cam2.png",
    )
    # Confirm those pixels originally used cam 1 (id 1)
    pinfo = prod_bal.info
    left, top, res_out = pinfo["left"], pinfo["top"], pinfo["resolution"]
    c_mid = int((105.0 - left) / res_out)
    r_mid = int((top - 100.0) / res_out)
    assert src[r_mid, c_mid] == 1

    res_patched = orthomod.apply_ortho_patch(ori_dir, prod_bal.name, patch, cams, crs)
    prod_patched = res_patched.get(prod_bal.name)
    src_after = tifffile.imread(prod_patched.path(res_patched.out_dir, "source"))
    assert src_after[r_mid, c_mid] == 2
    assert len(prod_patched.info["patches"]) == 1
    assert prod_patched.info["patches"][0]["camera_name"] == "cam2.png"


# ---------------------------------------------------------------------------
# 6. Headless Qt UI tests (SceneView, ProductsView, Dialogs, MainWindow)
# ---------------------------------------------------------------------------

def test_phase5_qt_ui_widgets_and_main_window(tmp_path):
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.dense_dem_dialogs import (
        BuildContoursDialog, BuildDemDialog, BuildDenseCloudDialog, ClassifyGroundDialog,
    )
    from mmvii_studio.gui.main_window import MainWindow
    from mmvii_studio.gui.ortho_dialog import OrthoDialog
    from mmvii_studio.gui.products_view import DEM_ASPECT, DEM_SLOPE, ProductsView
    from mmvii_studio.gui.scene_view import SceneView

    app = QApplication.instance() or QApplication([])

    # Build a synthetic classified cloud + DSM + contours
    ply_in, _ = _synthetic_terrain_with_building_ply(tmp_path / "ui_scene.ply")
    ply_cls = tmp_path / "ui_scene_cls.ply"
    densemod.classify_ground_points(ply_in, ply_cls, provider="native")
    sp_dir = tmp_path / densemod.STUDIO_PRODUCTS_DIR
    dsm_res = densemod.build_dem_from_cloud(
        ply_cls, sp_dir, CRS.from_epsg(32610), densemod.DemConfig(label="DSM", resolution=1.0),
    )
    dsm_tif = dsm_res.get("DSM").path(sp_dir, "tif")
    gj_path = sp_dir / "ui_contours.geojson"
    densemod.generate_contours(dsm_tif, gj_path, densemod.ContourConfig(interval=2.0), provider="native")

    # SceneView: cloud_obj, RegionBox, cloud_mode switching, predefined views
    sv = SceneView()
    pc = geodata.read_ply(ply_cls, max_points=5000)
    sv.set_data([], [], "test cloud", cloud_obj=pc)
    assert sv.current_region() is not None
    assert sv.boxes["Region box"].isEnabled()
    for mode in ("Colors", "Elevation", "Classes", "Confidence"):
        sv.cloud_mode.setCurrentText(mode)
    for view_name in ("Top", "Front", "Side", "Reset"):
        sv.set_predefined_view(view_name)

    # ProductsView: DEM Slope/Aspect modes + Contours overlay + Draw Patch signal
    pv = ProductsView()
    pv.set_result(dsm_res, "m")
    modes = [pv.mode.itemText(i) for i in range(pv.mode.count())]
    assert DEM_SLOPE in modes and DEM_ASPECT in modes
    pv.mode.setCurrentText(DEM_SLOPE)
    pv.mode.setCurrentText(DEM_ASPECT)
    pv.set_contours(gj_path)
    assert pv.cb_contours.isEnabled() and pv.cb_contours.isChecked()
    assert len(pv._contours) > 0

    # Test Draw Patch polygon vertices & signal emission
    emitted: list[tuple[str, list]] = []
    pv.patchRequested.connect(lambda name, pts: emitted.append((name, pts)))
    pv._patch_pts = [(1.0, 2.0), (5.0, 2.0), (5.0, 6.0)]
    pv._apply_patch()
    assert len(emitted) == 1
    assert emitted[0][0] == "DSM" and len(emitted[0][1]) == 3

    # Dialogs
    od = OrthoDialog("MMVII Test", [("DSM", dsm_tif)], "m", tmp_path)
    od.cb_occlusion.setChecked(True)
    od.cb_color_balance.setChecked(True)
    oset = od.settings()
    assert oset.occlusion_check is True and oset.color_balance is True

    d_cloud = BuildDenseCloudDialog(tmp_path, ["InitGlob"], "InitGlob")
    assert d_cloud.provider_id() == "import_ply"
    d_gnd = ClassifyGroundDialog(tmp_path, ply_in)
    assert d_gnd.config().cell_size_m == 50.0
    d_dem = BuildDemDialog(tmp_path, ply_cls, has_region=True)
    d_dem.kind_combo.setCurrentIndex(1)  # DTM
    cfg_dtm = d_dem.dem_config(region=sv.current_region())
    assert cfg_dtm.classes == (2,) and cfg_dtm.region is not None
    d_cnt = BuildContoursDialog(tmp_path, [("DSM", dsm_tif)])
    assert d_cnt.contour_config().interval == 1.0

    # MainWindow menu actions & Studio-Products merging
    mw = MainWindow()
    for attr in ("act_build_cloud", "act_build_dem", "act_classify_ground", "act_contours"):
        assert hasattr(mw, attr)
    mw.open_project(tmp_path)
    assert mw._merged_products is not None
    assert mw._merged_products.get("DSM") is not None
    avail_dems = mw._available_dems()
    assert any(label == "DSM" for label, _ in avail_dems)
    mw.close()
    app.processEvents()
