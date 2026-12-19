"""Tests for Phase 8B: Planar / Vertical-Facade Orthomosaic Projection."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmvii_studio import batch, dense, geodata, lens as lensmod, mmvii_ori, ortho
from mmvii_studio.exif import ImageInfo
from mmvii_studio.project import LOCAL_CRS_TOKEN, LOCAL_METRIC_CRS, Project


def test_ortho_plane_geometry_and_three_points():
    # Vertical XZ wall at Y=5, cameras at Y=-5
    cams_c = np.array([[-3.0, -5.0, 2.0], [3.0, -5.0, 2.0]])
    pl = ortho.plane_from_three_points(
        (0.0, 5.0, 0.0),
        (4.0, 5.0, 0.0),  # +u = +X
        (0.0, 5.0, 3.0),  # +v = +Z
        camera_centers=cams_c,
    )
    Q = pl.basis_matrix()
    np.testing.assert_allclose(Q @ Q.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(Q) == pytest.approx(1.0, abs=1e-12)
    # Normal must point toward cameras (-Y)
    assert pl.normal[1] == pytest.approx(-1.0, abs=1e-12)

    pts = np.array([[2.5, 5.0, 1.5], [-1.0, 3.0, 4.0]])
    uvd = pl.world_to_plane(pts)
    assert uvd[0] == pytest.approx([2.5, 1.5, 0.0], abs=1e-12)
    assert uvd[1] == pytest.approx([-1.0, 4.0, 2.0], abs=1e-12)  # 2m in front of wall
    back = pl.plane_to_world(uvd[:, 0], uvd[:, 1], uvd[:, 2])
    np.testing.assert_allclose(back, pts, atol=1e-12)

    pl2 = ortho.OrthoPlane.from_dict(pl.to_dict())
    assert pl2 == pl


def _render_facade_project(root: Path, yaw_wall_deg: float = 0.0):
    """Synthesize a textured vertical building facade (10m wide x 6m tall + protruding 1m balcony)
    optionally rotated by ``yaw_wall_deg`` around world Z, photographed by 3 terrestrial cameras."""
    root.mkdir(parents=True, exist_ok=True)
    rad = math.radians(yaw_wall_deg)
    c, s = math.cos(rad), math.sin(rad)
    # Wall local axes in world: u_w (right along wall), v_w (+Z up), n_w (outward toward cameras)
    u_w = np.array([c, s, 0.0])
    v_w = np.array([0.0, 0.0, 1.0])
    n_w = np.cross(u_w, v_w)  # at yaw=0: (0, -1, 0)

    def wall_color(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Distinct color quadrants + white window grid so upright/left-right geometry is verifiable."""
        r = np.where(u >= 0.0, 210.0, 70.0)
        g = np.where(v >= 3.0, 200.0, 80.0)
        b = np.where((np.abs(u) < 1.5) & (v >= 2.0) & (v <= 4.0), 230.0, 60.0)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)

    # Dense PLY of the facade: u in [-5, 5], v in [0, 6], balcony protruding +1.0m at center
    us = np.linspace(-5.0, 5.0, 51)
    vs = np.linspace(0.0, 6.0, 31)
    gu, gv = np.meshgrid(us, vs)
    uf, vf = gu.ravel(), gv.ravel()
    balcony = (np.abs(uf) <= 1.5) & (vf >= 2.0) & (vf <= 4.0)
    df = np.where(balcony, 1.0, 0.0)
    pts_w = uf[:, None] * u_w + vf[:, None] * v_w + df[:, None] * n_w
    ply_path = dense.write_ply(root / "facade.ply", pts_w, rgb=wall_color(uf, vf))

    # 3 terrestrial cameras 10m in front of the facade (+10 * n_w) looking horizontally in -n_w
    w, h, f_px = 240, 180, 210.0
    cal = lensmod.Calibration("FacadeCam", width=w, height=h, f=f_px, k1=-0.01)
    # Camera axes: x_cam = +u_w (right), y_cam = -v_w (down), z_cam = -n_w (looking at wall)
    R_cam = np.column_stack([u_w, -v_w, -n_w])

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    dirs_c = np.stack([(uu - w * 0.5) / f_px, (vv - h * 0.5) / f_px, np.ones_like(uu)], axis=-1)
    dirs_w = np.einsum("ij,hwj->hwi", R_cam, dirs_c)

    poses: list[mmvii_ori.MMVIICameraPose] = []
    images: list[ImageInfo] = []
    for i, u_cam in enumerate((-2.8, 0.0, 2.8), 1):
        C = u_cam * u_w + 3.0 * v_w + 10.0 * n_w
        # Ray-plane intersection with wall plane (d = 0) and balcony plane (d = 1)
        denom = np.einsum("hwi,i->hw", dirs_w, n_w)
        t_wall = -np.dot(C, n_w) / denom
        p_wall = C + t_wall[:, :, None] * dirs_w
        u_hit = np.einsum("hwi,i->hw", p_wall, u_w)
        v_hit = np.einsum("hwi,i->hw", p_wall, v_w)

        t_bal = (1.0 - np.dot(C, n_w)) / denom
        p_bal = C + t_bal[:, :, None] * dirs_w
        ub = np.einsum("hwi,i->hw", p_bal, u_w)
        vb = np.einsum("hwi,i->hw", p_bal, v_w)
        on_bal = (np.abs(ub) <= 1.5) & (vb >= 2.0) & (vb <= 4.0)
        u_eff = np.where(on_bal, ub, u_hit)
        v_eff = np.where(on_bal, vb, v_hit)

        img = wall_color(u_eff, v_eff)
        fname = f"FACADE_{i:02d}.png"
        Image.fromarray(img, "RGB").save(root / fname)
        images.append(ImageInfo(path=fname, band="RGB", width=w, height=h))
        poses.append(mmvii_ori.MMVIICameraPose(fname, "FacadeCam", tuple(C.tolist()), R_cam))

    ori_dir = root / "MMVII-PhgrProj" / "Ori" / "FacadeOri"
    mmvii_ori.write_orientation(ori_dir, mmvii_ori.MMVIIOrientation("FacadeOri", ori_dir, poses, {"FacadeCam": cal}))
    Project(root=root, crs=LOCAL_CRS_TOKEN, images=images).save()
    return ori_dir, ply_path, n_w


def test_vertical_front_xz_facade_ortho_with_relief_and_batch(tmp_path: Path):
    proj_dir = tmp_path / "building_xz"
    ori_dir, ply_path, _ = _render_facade_project(proj_dir, yaw_wall_deg=0.0)

    # Dispatch through orthorectify_mmvii with projection_plane='front_xz' + cloud_ply
    s = ortho.OrthoSettings(
        dem_label="front_wall",
        resolution=0.1,
        resampling=ortho.RESAMPLING[1],
        occlusion_check=True,
        projection_plane="front_xz",
        cloud_ply=ply_path,
    )
    res = ortho.orthorectify_mmvii(ori_dir, proj_dir, LOCAL_METRIC_CRS, settings=s)
    assert res is not None
    prod = next(p for p in res.products if p.kind == "ortho")
    tif = prod.path(res.out_dir, "tif")
    assert tif.is_file()
    assert "plane" in prod.info and prod.info["plane"]["name"] == "Front XZ"
    assert (res.out_dir / prod.info["facade_depth_tif"]).is_file()

    # Check rendered facade colors: top-right (X=+3, Z=4.8) must be bright R+G (~210, 200, 60)
    # and bottom-left (X=-3, Z=1.2) must be dark (~70, 80, 60), proving upright + non-mirrored projection!
    r = geodata.read_geotiff(tif)
    pl = ortho.OrthoPlane.from_dict(prod.info["plane"])
    l, r_, b, t = r.extent
    h, w = r.data.shape[:2]

    def sample_world_rgb(x_w: float, y_w: float, z_w: float) -> np.ndarray:
        u_val, v_val, _ = pl.world_to_plane(np.array([x_w, y_w, z_w]))
        col = int(np.clip((u_val - l) / (r_ - l) * w, 0, w - 1))
        row = int(np.clip((t - v_val) / (t - b) * h, 0, h - 1))
        return r.data[row, col, :3]

    tr = sample_world_rgb(3.0, 0.0, 4.8)
    bl = sample_world_rgb(-3.0, 0.0, 1.2)
    bal = sample_world_rgb(0.0, -1.0, 3.0)
    assert tr[0] > 180 and tr[1] > 170 and tr[2] < 90
    assert bl[0] < 100 and bl[1] < 110 and bl[2] < 90
    assert bal[2] > 190  # blue-coded protruding balcony at center

    # Also verify batch.run_batch supports projection_plane + cloud_ply
    plan = batch.BatchPlan(steps=[
        batch.BatchStep("build_ortho", {
            "ori_dir": "MMVII-PhgrProj/Ori/FacadeOri",
            "dem_label": "batch_xz",
            "resolution": 0.15,
            "projection_plane": "front_xz",
            "cloud_ply": "facade.ply",
        }),
    ])
    bres = batch.run_batch(proj_dir, plan)
    assert bres.ok, [(st.task, st.error) for st in bres.steps if not st.ok]


def test_angled_facade_best_fit_svd_plane(tmp_path: Path):
    proj_dir = tmp_path / "building_angled"
    ori_dir, ply_path, true_normal = _render_facade_project(proj_dir, yaw_wall_deg=35.0)

    s = ortho.OrthoSettings(dem_label="angled_facade", resolution=0.1, resampling=ortho.RESAMPLING[1])
    res = ortho.orthorectify_planar(
        ori_dir, proj_dir, LOCAL_METRIC_CRS, plane="best_fit", settings=s, cloud_ply=ply_path,
    )
    prod = next(p for p in res.products if p.kind == "ortho")
    plane_meta = prod.info["plane"]
    # SVD normal must align with the true 35°-rotated facade normal (facing the cameras)
    dot_n = float(np.dot(plane_meta["normal"], true_normal))
    assert dot_n > 0.99
    # +v axis must point skyward (+Z)
    assert plane_meta["v_axis"][2] > 0.99
    assert prod.path(res.out_dir, "tif").is_file()


def test_ortho_dialog_projection_plane_selector(tmp_path: Path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.ortho_dialog import OrthoDialog

    _ = QApplication.instance() or QApplication([])
    dlg = OrthoDialog("MMVII FacadeOri", [], "m", tmp_path)
    idx = dlg.plane_combo.findData("front_xz")
    assert idx >= 0
    dlg.plane_combo.setCurrentIndex(idx)
    st = dlg.settings()
    assert st.projection_plane == "front_xz"
    assert st.dem is None
    assert "front_xz" in st.dem_label
    dlg.close()
