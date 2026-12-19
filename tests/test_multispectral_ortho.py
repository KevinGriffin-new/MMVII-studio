"""Phase 7 tests: Full Multi-Band Multispectral Rig Orthomosaic, rigid lever-arm/boresight
slave projection, calibrated reflectance substitution, spectral index GeoTIFFs (NDVI, NDRE,
GNDVI, custom band math), and headless Qt UI integration.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import CRS

from mmvii_studio import geodata
from mmvii_studio import lens as lensmod
from mmvii_studio import mmvii_ori
from mmvii_studio import ortho as orthomod
from mmvii_studio import reflectance as reflmod
from mmvii_studio import rig as rigmod
from mmvii_studio.exif import ImageInfo


# ---------------------------------------------------------------------------
# 1. Rigid rig forward/inverse kinematics roundtrip
# ---------------------------------------------------------------------------

def test_rig_slave_pose_forward_inverse_roundtrip():
    R_master = rigmod.euler_xyz_deg_to_rot(2.5, -1.8, 35.0)
    C_master = (500100.0, 4500200.0, 120.0)
    ext = rigmod.SlaveExtrinsics(
        master_band="Blue",
        slave_band="NIR",
        n_captures=10,
        lever_arm_m=(0.045, -0.028, 0.006),
        lever_arm_std_mm=(0.1, 0.1, 0.1),
        boresight_deg=(0.85, -0.42, 0.15),
        boresight_std_deg=0.01,
    )
    C_slave, R_slave = rigmod.slave_pose_from_master(C_master, R_master, ext)

    # Invert via exact formulas from estimate_rig_extrinsics
    t_rec = R_master.T @ (np.array(C_slave) - np.array(C_master))
    R_ms = R_master.T @ R_slave
    euler_rec = rigmod._rot_to_euler_xyz_deg(R_ms)
    assert np.allclose(t_rec, np.array(ext.lever_arm_m), atol=1e-9)
    assert np.allclose(euler_rec, np.array(ext.boresight_deg), atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Full 5-band MicaSense rig orthorectification (direct poses + rigid extrapolation)
# ---------------------------------------------------------------------------

def _make_five_band_rig_scene(tmp_path: Path, *, include_slave_poses: bool = True, write_reflectance: bool = True):
    """Build a synthetic 2-capture, 5-band MicaSense RedEdge rig viewing a sharp
    Vegetation (X < 110) / Bare Soil (X >= 110) boundary with large physical lens lever arms
    and boresight tilts so band co-registration is strictly verified.
    """
    crs = CRS.from_epsg(32610)
    ori_dir = tmp_path / "MMVII-PhgrProj" / "Ori" / "RigOri"
    ori_dir.mkdir(parents=True)

    w, h, f_px = 160, 160, 160.0
    cal = lensmod.Calibration(source="MicaCam", width=w, height=h, f=f_px, cx=0.0, cy=0.0)
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    # True surface reflectance for Vegetation (X < 110) vs Bare Soil (X >= 110)
    band_defs = [
        # (band_name, micasense_idx, veg_refl, soil_refl, lever_arm_m, boresight_deg)
        ("Blue",    1, 0.10, 0.18, (0.0,  0.0,  0.0), (0.0,  0.0,  0.0)),
        ("Green",   2, 0.20, 0.22, (1.2,  0.0,  0.0), (0.0,  1.2,  0.0)),
        ("Red",     3, 0.10, 0.25, (-1.2, 0.5,  0.0), (1.0,  0.0,  0.0)),
        ("RedEdge", 5, 0.30, 0.25, (0.5, -1.2,  0.0), (-0.8, 0.6,  0.0)),
        ("NIR",     4, 0.60, 0.25, (-0.8, -0.8, 0.0), (0.6, -1.0,  0.5)),
    ]

    capture_centers = [(100.0, 100.0, 50.0), (120.0, 100.0, 50.0)]
    images: list[ImageInfo] = []
    poses: list[mmvii_ori.MMVIICameraPose] = []
    extrinsics_list: list[rigmod.SlaveExtrinsics] = []

    for bname, _, _, _, lever, bore in band_defs:
        if bname != "Blue":
            extrinsics_list.append(rigmod.SlaveExtrinsics(
                master_band="Blue", slave_band=bname, n_captures=2,
                lever_arm_m=lever, lever_arm_std_mm=(0.0, 0.0, 0.0),
                boresight_deg=bore, boresight_std_deg=0.0,
            ))

    # Ray-cast each camera pixel onto the z=0 plane to synthesize exact imagery for that camera's pose
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    dx_c = (uu - w * 0.5) / f_px
    dy_c = (vv - h * 0.5) / f_px
    dirs_c = np.stack([dx_c, dy_c, np.ones_like(dx_c)], axis=-1)  # (h, w, 3)

    for cap_idx, C_m in enumerate(capture_centers, 1):
        for bname, ms_idx, veg_r, soil_r, lever, bore in band_defs:
            if bname == "Blue":
                C_cam, R_cam = C_m, R_nadir
            else:
                ext = next(e for e in extrinsics_list if e.slave_band == bname)
                C_cam, R_cam = rigmod.slave_pose_from_master(C_m, R_nadir, ext)

            # Ray in world: P(t) = C_cam + t * (R_cam @ d_c); intersect with z = 0
            dirs_w = np.einsum("ij,hwj->hwi", R_cam, dirs_c)
            t = -C_cam[2] / dirs_w[:, :, 2]
            wx = C_cam[0] + t * dirs_w[:, :, 0]
            refl_true = np.where(wx < 110.0, veg_r, soil_r)

            fname = f"IMG_{cap_idx:04d}_{ms_idx}.tif"
            raw_path = tmp_path / fname
            # Save raw with deliberately different per-band gain so reflectance substitution is distinguishable
            raw_u16 = np.clip(np.rint(refl_true * 20000.0 * (1.0 + 0.2 * ms_idx)), 0, 65535).astype(np.uint16)
            Image.fromarray(raw_u16).save(raw_path)

            if write_reflectance:
                rdir = tmp_path / "Studio-Reflectance" / bname
                rdir.mkdir(parents=True, exist_ok=True)
                refl_u16 = np.clip(np.rint(refl_true * reflmod.REFLECTANCE_U16_SCALE), 0, 65535).astype(np.uint16)
                Image.fromarray(refl_u16).save(rdir / f"{raw_path.stem}_refl.tif")

            images.append(ImageInfo(path=fname, band=bname, width=w, height=h))
            if include_slave_poses or bname == "Blue":
                poses.append(mmvii_ori.MMVIICameraPose(
                    image=fname, calib_name="MicaCam", center=C_cam, rot=R_cam,
                ))

    ori = mmvii_ori.MMVIIOrientation(
        name="RigOri", folder=ori_dir, calibrations={"MicaCam": cal}, poses=poses,
    )
    mmvii_ori.write_orientation(ori_dir, ori)

    dem_path = tmp_path / "flat_dem.tif"
    geodata.write_geotiff(dem_path, np.zeros((40, 50), dtype=np.float32), (60.0, 160.0, 60.0, 140.0), 32610)
    return tmp_path, ori_dir, dem_path, images, extrinsics_list, crs


def test_multispectral_ortho_direct_poses_reflectance_and_indices(tmp_path):
    root, ori_dir, dem_path, images, _, crs = _make_five_band_rig_scene(
        tmp_path, include_slave_poses=True, write_reflectance=True,
    )
    s = orthomod.OrthoSettings(
        dem=dem_path,
        dem_label="Flat",
        resolution=0.5,
        resampling="Nearest neighbour",
        multispectral=True,
        use_reflectance=True,
        spectral_indices=("NDVI", "NDRE", "GNDVI", "RVI=NIR / Red"),
    )
    res = orthomod.orthorectify_mmvii(ori_dir, root, crs, settings=s, images=images)

    ortho_prod = res.get("Studio multispectral ortho on Flat")
    assert ortho_prod is not None
    assert ortho_prod.info["bands"] == ["Blue", "Green", "Red", "RedEdge", "NIR"]
    assert ortho_prod.info["reflectance_calibrated"] is True
    assert ortho_prod.info["multispectral"] is True

    # Check multi-band GeoTIFF shape and exact co-registered reflectance across the X=110 boundary
    r_ms = geodata.read_geotiff(ortho_prod.path(res.out_dir, "tif"))
    assert r_ms.data.shape[2] == 5

    # Check generated spectral index products
    for name in ("NDVI on Flat", "NDRE on Flat", "GNDVI on Flat", "RVI on Flat"):
        assert res.get(name) is not None, f"Expected index product {name}"

    r_ndvi = geodata.read_geotiff(res.get("NDVI on Flat").path(res.out_dir, "tif"))
    r_ndre = geodata.read_geotiff(res.get("NDRE on Flat").path(res.out_dir, "tif"))
    r_gndvi = geodata.read_geotiff(res.get("GNDVI on Flat").path(res.out_dir, "tif"))
    r_rvi = geodata.read_geotiff(res.get("RVI on Flat").path(res.out_dir, "tif"))

    # Sample vegetation (X=102, Y=100) and soil (X=118, Y=100) — AND right next to boundary (X=108.5 vs X=111.5)
    # proving zero lever-arm parallax across all 5 bands!
    for vx in (102.0, 108.5):
        assert math.isclose(float(r_ndvi.sample(np.array([vx]), np.array([100.0]))[0]), 0.5 / 0.7, abs_tol=0.02)
        assert math.isclose(float(r_ndre.sample(np.array([vx]), np.array([100.0]))[0]), 0.3 / 0.9, abs_tol=0.02)
        assert math.isclose(float(r_gndvi.sample(np.array([vx]), np.array([100.0]))[0]), 0.4 / 0.8, abs_tol=0.02)
        assert math.isclose(float(r_rvi.sample(np.array([vx]), np.array([100.0]))[0]), 6.0, abs_tol=0.1)

    for sx in (111.5, 118.0):
        assert math.isclose(float(r_ndvi.sample(np.array([sx]), np.array([100.0]))[0]), 0.0, abs_tol=0.02)
        assert math.isclose(float(r_ndre.sample(np.array([sx]), np.array([100.0]))[0]), 0.0, abs_tol=0.02)
        assert math.isclose(float(r_rvi.sample(np.array([sx]), np.array([100.0]))[0]), 1.0, abs_tol=0.05)


def test_multispectral_ortho_rigid_extrapolated_slave_poses(tmp_path):
    """When ori only contains master-band poses, slave poses are rigidly computed from extrinsics."""
    root, ori_dir, dem_path, images, extrinsics, crs = _make_five_band_rig_scene(
        tmp_path, include_slave_poses=False, write_reflectance=True,
    )
    s = orthomod.OrthoSettings(
        dem=dem_path,
        dem_label="Extrapolated",
        resolution=0.5,
        resampling="Nearest neighbour",
        multispectral=True,
        use_reflectance=True,
        spectral_indices=("NDVI",),
    )
    res = orthomod.orthorectify_multispectral(ori_dir, root, crs, images, settings=s, extrinsics=extrinsics)
    ortho_prod = res.get("Studio multispectral ortho on Extrapolated")
    assert ortho_prod is not None
    assert any("lever-arm/boresight" in n for n in ortho_prod.info["notes"])

    r_ndvi = geodata.read_geotiff(res.get("NDVI on Extrapolated").path(res.out_dir, "tif"))
    # Right beside the X=110 boundary: exact NDVI proves slave poses were extrapolated accurately!
    assert math.isclose(float(r_ndvi.sample(np.array([108.5]), np.array([100.0]))[0]), 0.5 / 0.7, abs_tol=0.02)
    assert math.isclose(float(r_ndvi.sample(np.array([111.5]), np.array([100.0]))[0]), 0.0, abs_tol=0.02)


# ---------------------------------------------------------------------------
# 3. Headless Qt UI tests (OrthoDialog multispectral + ProductsView NDRE/GNDVI)
# ---------------------------------------------------------------------------

def test_multispectral_ortho_qt_ui(tmp_path):
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.ortho_dialog import OrthoDialog
    from mmvii_studio.gui.products_view import ProductsView, display_modes

    app = QApplication.instance() or QApplication([])
    root, ori_dir, dem_path, images, _, crs = _make_five_band_rig_scene(
        tmp_path, include_slave_poses=True, write_reflectance=True,
    )

    dlg = OrthoDialog(
        "MMVII RigOri", [("Flat", dem_path)], "m", root,
        bands=["Blue", "Green", "Red", "RedEdge", "NIR"], has_reflectance=True,
    )
    s = dlg.settings()
    assert s.multispectral is True
    assert s.use_reflectance is True
    assert s.spectral_indices == ("NDVI", "NDRE", "GNDVI")

    res = orthomod.orthorectify_mmvii(ori_dir, root, crs, settings=s, images=images)
    pv = ProductsView()
    pv.set_result(res, "m")

    ms_prod = res.get("Studio multispectral ortho on Flat")
    modes = display_modes(ms_prod)
    for expected in ("Natural colour (R, G, B)", "Colour infrared (NIR, R, G)",
                     "NDVI (from preview)", "NDRE (from preview)", "GNDVI (from preview)"):
        assert expected in modes

    # Exercise switching through all multispectral + index modes without error
    for m in ("Natural colour (R, G, B)", "Colour infrared (NIR, R, G)", "NDVI (from preview)",
              "NDRE (from preview)", "GNDVI (from preview)", "NIR"):
        pv.mode.setCurrentText(m)
    pv.layer.setCurrentText("NDRE on Flat")
    assert pv.mode.currentText() == "NDRE"
    app.processEvents()
