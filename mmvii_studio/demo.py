"""Synthetic demo dataset generators for MMVII Studio tutorials and end-to-end walkthroughs.

Generates two complete, physically accurate, ready-to-open Studio project folders:
  1. ``drone-multispectral``: 4-capture, 5-band MicaSense RedEdge drone survey in UTM 10N
     (EPSG:32610) with GPS, calibrated 16-bit reflectance TIFFs, surveyed GCPs, solved MMVII
     orientation, dense PLY point cloud (terrain + building + gravel stockpile), vector shapes,
     and a runnable ``batch_plan.json``.
  2. ``close-range-nogps``: 6-photo handheld/terrestrial shoot with NO GPS metadata at all,
     referenced in a Local metric (m) frame via local GCPs, pinned 2D marker observations,
     and two scale bars, plus solved MMVII orientation and dense PLY point cloud.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import CRS, Transformer

from . import batch as batchmod
from . import dense as densemod
from . import lens as lensmod
from . import markers as markersmod
from . import mmvii_ori
from . import reflectance as reflmod
from . import rig as rigmod
from . import shapes as shapesmod
from . import targets as targmod
from .exif import ImageInfo
from .project import LOCAL_CRS_TOKEN, Project


def _write_mmvii_gcp_xml(folder: Path, set_name: str, points: list[tuple[str, float, float, float, float]], crs_str: str):
    """Write MMVII ObjCoordWorld files (CurSysCo.xml + MesGCP-*.xml) readable by ``gcp.read_mmvii_set``."""
    folder.mkdir(parents=True, exist_ok=True)
    sysco = [
        '<?xml version="1.0" encoding="ISO8859-1" standalone="yes" ?>',
        "<Root>",
        "  <SysCoData>",
        f'    <Def>"{crs_str}"</Def>',
        "  </SysCoData>",
        "</Root>",
        "",
    ]
    (folder / "CurSysCo.xml").write_text("\n".join(sysco), encoding="utf-8")

    lines = [
        '<?xml version="1.0" encoding="ISO8859-1" standalone="yes" ?>',
        "<Root>",
        "  <SetGCP>",
        f'    <Name>"{set_name}"</Name>',
        "    <Measures>",
    ]
    for name, x, y, z, sig in points:
        s2 = sig * sig
        lines += [
            "      <el>",
            f'        <Name>"{name}"</Name>',
            f"        <Pt>{x:.4f} {y:.4f} {z:.4f}</Pt>",
            f"        <__Opt__Sigma2>{s2:.8f} {s2:.8f} {s2:.8f}</__Opt__Sigma2>",
            "      </el>",
        ]
    lines += ["    </Measures>", "  </SetGCP>", "</Root>", ""]
    (folder / f"MesGCP-{set_name}.xml").write_text("\n".join(lines), encoding="utf-8")



def generate_drone_multispectral_demo(out_dir: Path) -> dict:
    """Create a complete 5-band MicaSense drone mapping demo project in ``out_dir``."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    crs = CRS.from_epsg(32610)
    to_ll = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)

    # Site origin in UTM 10N (BCIT Burnaby / Vancouver area)
    x0, y0, z0 = 499950.0, 5455000.0, 100.0

    # 1. Dense cloud PLY: 80m x 80m gentle slope + building (+10m) + gravel stockpile (+4m cone)
    xs = np.linspace(x0, x0 + 80.0, 81)
    ys = np.linspace(y0, y0 + 80.0, 81)
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    z_ground = z0 + 0.04 * (x - x0) + 0.02 * (y - y0)
    is_bldg = (x >= x0 + 12.0) & (x <= x0 + 24.0) & (y >= y0 + 48.0) & (y <= y0 + 62.0)
    dist_pile = np.hypot(x - (x0 + 55.0), y - (y0 + 30.0))
    pile_h = np.maximum(0.0, 4.5 * (1.0 - dist_pile / 10.0))
    z = np.where(is_bldg, z_ground + 10.0, z_ground + pile_h)
    xyz = np.column_stack([x, y, z])
    is_veg = (x < x0 + 42.0) & (~is_bldg)
    rgb = np.zeros((len(xyz), 3), dtype=np.uint8)
    rgb[is_veg] = (65, 138, 62)
    rgb[~is_veg] = (165, 145, 120)
    rgb[is_bldg] = (190, 80, 70)
    ply_path = densemod.write_ply(root / "dense.ply", xyz, rgb=rgb)

    # 2. 4 captures x 5 MicaSense RedEdge bands (Blue, Green, Red, RedEdge, NIR)
    w, h, f_px = 200, 200, 180.0
    cal = lensmod.Calibration(source="MicaSense_RedEdge", width=w, height=h, f=f_px, cx=0.0, cy=0.0, k1=-0.02)
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    band_defs = [
        ("Blue",    1, 0.09, 0.19, (0.00,  0.00, 0.0), (0.0,  0.0, 0.0)),
        ("Green",   2, 0.18, 0.23, (0.03,  0.00, 0.0), (0.0,  0.2, 0.0)),
        ("Red",     3, 0.08, 0.26, (-0.03, 0.02, 0.0), (0.15, 0.0, 0.0)),
        ("RedEdge", 5, 0.30, 0.25, (0.02, -0.03, 0.0), (-0.1, 0.1, 0.0)),
        ("NIR",     4, 0.62, 0.26, (-0.02, -0.02, 0.0), (0.1, -0.15, 0.1)),
    ]
    cap_centers = [
        (x0 + 25.0, y0 + 25.0, z0 + 60.0),
        (x0 + 55.0, y0 + 25.0, z0 + 60.0),
        (x0 + 25.0, y0 + 55.0, z0 + 60.0),
        (x0 + 55.0, y0 + 55.0, z0 + 60.0),
    ]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    dirs_c = np.stack([(uu - w * 0.5) / f_px, (vv - h * 0.5) / f_px, np.ones_like(uu)], axis=-1)

    images: list[ImageInfo] = []
    poses: list[mmvii_ori.MMVIICameraPose] = []
    for ci, C_m in enumerate(cap_centers, 1):
        lon, lat = to_ll.transform(C_m[0], C_m[1])
        for bname, ms_idx, veg_r, soil_r, lever, bore in band_defs:
            if bname == "Blue":
                C_cam, R_cam = C_m, R_nadir
            else:
                ext = rigmod.SlaveExtrinsics("Blue", bname, 4, lever, (0.0, 0.0, 0.0), bore, 0.0)
                C_cam, R_cam = rigmod.slave_pose_from_master(C_m, R_nadir, ext)
            dirs_w = np.einsum("ij,hwj->hwi", R_cam, dirs_c)
            t = (z0 - C_cam[2]) / dirs_w[:, :, 2]
            wx = C_cam[0] + t * dirs_w[:, :, 0]
            wy = C_cam[1] + t * dirs_w[:, :, 1]
            # Smooth field texture + Vegetation (west half) vs Soil/Stockpile (east half)
            tex = 1.0 + 0.06 * np.sin((wx - x0) * 0.4) * np.cos((wy - y0) * 0.4)
            refl_true = np.where(wx < x0 + 42.0, veg_r, soil_r) * tex

            fname = f"IMG_{ci:04d}_{ms_idx}.tif"
            raw_u16 = np.clip(np.rint(refl_true * 22000.0 * (1.0 + 0.1 * ms_idx)), 0, 65535).astype(np.uint16)
            Image.fromarray(raw_u16).save(root / fname)

            rdir = root / "Studio-Reflectance" / bname
            rdir.mkdir(parents=True, exist_ok=True)
            refl_u16 = np.clip(np.rint(refl_true * reflmod.REFLECTANCE_U16_SCALE), 0, 65535).astype(np.uint16)
            Image.fromarray(refl_u16).save(rdir / f"IMG_{ci:04d}_{ms_idx}_refl.tif")

            images.append(ImageInfo(
                path=fname, band=bname, band_index=ms_idx, width=w, height=h,
                make="MicaSense", model="RedEdge-M", focal_mm=5.4, pixel_size_mm=0.00375,
                lon=float(lon), lat=float(lat), alt=float(C_m[2]), rel_alt=60.0,
            ))
            poses.append(mmvii_ori.MMVIICameraPose(
                image=fname, calib_name="MicaSense_RedEdge", center=C_cam, rot=R_cam,
            ))

    ori_dir = root / "MMVII-PhgrProj" / "Ori" / "InitGlob"
    mmvii_ori.write_orientation(ori_dir, mmvii_ori.MMVIIOrientation(
        name="InitGlob", folder=ori_dir, calibrations={"MicaSense_RedEdge": cal}, poses=poses,
    ))

    # 3. Surveyed UTM 10N GCPs (both CSV for import tutorial and pre-imported MMVII XML)
    gcps = [
        ("GCP1", x0 + 10.0, y0 + 10.0, z0 + 0.60, 0.02),
        ("GCP2", x0 + 70.0, y0 + 10.0, z0 + 3.00, 0.02),
        ("GCP3", x0 + 10.0, y0 + 70.0, z0 + 1.80, 0.02),
        ("GCP4", x0 + 70.0, y0 + 70.0, z0 + 4.20, 0.02),
        ("CHK1", x0 + 40.0, y0 + 40.0, z0 + 2.40, 0.02),
    ]
    csv_lines = ["name,easting,northing,elevation,sigma"] + [
        f"{n},{gx_:.3f},{gy_:.3f},{gz_:.3f},{sg:.3f}" for n, gx_, gy_, gz_, sg in gcps
    ]
    (root / "gcps_utm10n.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    _write_mmvii_gcp_xml(root / "MMVII-PhgrProj" / "ObjCoordWorld" / "SurveyGCP", "SurveyGCP", gcps, "EPSG:32610")

    # 4. Shapes (Stockpile polygon + Transect polyline) & ready-to-run BatchPlan
    sh = shapesmod.ShapeStore(root)
    sh.add("Gravel Stockpile", "polygon", [
        (x0 + 43.0, y0 + 18.0), (x0 + 67.0, y0 + 18.0), (x0 + 67.0, y0 + 42.0), (x0 + 43.0, y0 + 42.0),
    ])
    sh.add("Site Transect", "polyline", [(x0 + 8.0, y0 + 30.0), (x0 + 72.0, y0 + 30.0)])
    sh.save()

    plan = batchmod.BatchPlan(steps=[
        batchmod.BatchStep("classify_ground", {"ply_in": "dense.ply", "provider": "native", "cell_size_m": 24.0, "grid_step_m": 1.0}),
        batchmod.BatchStep("build_dem", {"ply_in": "Studio-Products/dense_classified.ply", "label": "DSM", "resolution": 1.0, "aggregation": "max"}),
        batchmod.BatchStep("build_dem", {"ply_in": "Studio-Products/dense_classified.ply", "label": "DTM", "resolution": 1.0, "classes": [2], "aggregation": "mean"}),
        batchmod.BatchStep("build_contours", {"dem_path": "Studio-Products/dsm.tif", "out_path": "Studio-Products/contours.geojson", "interval": 1.0, "provider": "native"}),
        batchmod.BatchStep("build_ortho", {
            "ori_dir": "MMVII-PhgrProj/Ori/InitGlob", "dem_path": "Studio-Products/dsm.tif",
            "dem_label": "DSM", "resolution": 0.5, "multispectral": True,
            "use_reflectance": True, "spectral_indices": ["NDVI", "NDRE", "GNDVI"],
        }),
        batchmod.BatchStep("build_mesh", {"dem_path": "Studio-Products/dsm.tif", "out_obj": "Studio-Products/site_mesh.obj", "stride": 2}),
        batchmod.BatchStep("generate_report", {"out_pdf": "Studio-Products/processing_report.pdf", "title": "Drone Multispectral Demo Report"}),
    ])
    plan.save(root / "batch_plan.json")

    proj = Project(root=root, crs="EPSG:32610", images=images)
    proj.save()
    return {
        "preset": "drone-multispectral",
        "root": str(root),
        "crs": "EPSG:32610",
        "images": len(images),
        "captures": len(cap_centers),
        "bands": [b[0] for b in band_defs],
        "ply": str(ply_path),
    }


def generate_close_range_nogps_demo(out_dir: Path) -> dict:
    """Create a complete close-range / NO-GPS photogrammetry demo project in Local metric (m)."""
    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # 1. Local metric dense cloud: 2m x 2m relief sculpture / stepped calibration target on a table
    xs = np.linspace(-1.0, 1.0, 41)
    ys = np.linspace(-1.0, 1.0, 41)
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    r = np.hypot(x, y)
    z = np.where(r < 0.45, 0.18 * np.cos(r * math.pi / 0.9), 0.0)
    xyz = np.column_stack([x, y, z])
    rgb = np.column_stack([
        np.clip(160 + 60 * np.sin(x * 4.0), 0, 255),
        np.clip(145 + 40 * np.cos(y * 4.0), 0, 255),
        np.clip(120 + 70 * (z / 0.18), 0, 255),
    ]).astype(np.uint8)
    ply_path = densemod.write_ply(root / "artifact.ply", xyz, rgb=rgb)

    # 2. 6 handheld RGB photos (NO GPS!) looking down/convergently at the 2m x 2m artifact
    w, h, f_px = 320, 240, 260.0
    cal = lensmod.Calibration(source="HandCam_35mm", width=w, height=h, f=f_px, cx=0.0, cy=0.0, k1=-0.015)

    def _look_at_rot(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        z_ax = target - cam_pos
        z_ax = z_ax / np.linalg.norm(z_ax)
        up = np.array([0.0, 1.0, 0.0]) if abs(z_ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x_ax = np.cross(up, z_ax)
        x_ax = x_ax / np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        return np.column_stack([x_ax, y_ax, z_ax])

    cam_positions = [
        (-0.7, -0.6, 2.2),
        (0.0, -0.7, 2.2),
        (0.7, -0.6, 2.2),
        (0.7, 0.6, 2.2),
        (0.0, 0.7, 2.2),
        (-0.7, 0.6, 2.2),
    ]
    local_gcps = [
        ("T1", -0.80, -0.80, 0.0, 0.001),
        ("T2",  0.80, -0.80, 0.0, 0.001),
        ("T3",  0.80,  0.80, 0.0, 0.001),
        ("T4", -0.80,  0.80, 0.0, 0.001),
        ("T5",  0.00,  0.00, 0.18, 0.001),
    ]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    dirs_c = np.stack([(uu - w * 0.5) / f_px, (vv - h * 0.5) / f_px, np.ones_like(uu)], axis=-1)

    images: list[ImageInfo] = []
    poses: list[mmvii_ori.MMVIICameraPose] = []
    obs_list: list[markersmod.MarkerObs] = []

    for i, cpos in enumerate(cam_positions, 1):
        C = np.array(cpos, dtype=np.float64)
        R = _look_at_rot(C, np.array([0.0, 0.0, 0.05]))
        dirs_w = np.einsum("ij,hwj->hwi", R, dirs_c)
        t = -C[2] / np.where(np.abs(dirs_w[:, :, 2]) > 1e-6, dirs_w[:, :, 2], -1e-6)
        wx = C[0] + t * dirs_w[:, :, 0]
        wy = C[1] + t * dirs_w[:, :, 1]
        checker = ((np.floor(wx * 5.0) + np.floor(wy * 5.0)) % 2 == 0).astype(np.float32)
        dome = np.clip(1.0 - np.hypot(wx, wy) / 0.5, 0.0, 1.0)
        img = np.stack([
            110 + 70 * checker + 50 * dome,
            100 + 60 * checker + 70 * dome,
            95 + 45 * checker + 90 * dome,
        ], axis=-1).clip(0, 255).astype(np.uint8)

        fname = f"DSC_{i:04d}.jpg"
        Image.fromarray(img).save(root / fname, quality=92)
        # Deliberately NO lon/lat/alt GPS fields!
        images.append(ImageInfo(
            path=fname, band="RGB", width=w, height=h,
            make="Canon", model="EOS_R5", focal_mm=35.0, pixel_size_mm=0.0044,
        ))
        pose = mmvii_ori.MMVIICameraPose(image=fname, calib_name="HandCam_35mm", center=tuple(cpos), rot=R)
        poses.append(pose)

        # Project local GCPs into this image as pinned 2D marker observations
        g_xyz = np.array([[g[1], g[2], g[3]] for g in local_gcps], dtype=np.float64)
        us, vs = mmvii_ori.project_world_points(pose, cal, g_xyz)
        for (gname, *_), u_px, v_px in zip(local_gcps, us, vs):
            if np.isfinite(u_px) and np.isfinite(v_px) and 0 <= u_px < w and 0 <= v_px < h:
                obs_list.append(markersmod.MarkerObs(marker=gname, image=fname, u=float(u_px), v=float(v_px)))

    ori_dir = root / "MMVII-PhgrProj" / "Ori" / "CloseRange"
    mmvii_ori.write_orientation(ori_dir, mmvii_ori.MMVIIOrientation(
        name="CloseRange", folder=ori_dir, calibrations={"HandCam_35mm": cal}, poses=poses,
    ))

    # Local metric GCPs (CSV + MMVII XML), MarkerStore, and 2 Scale Bars
    csv_lines = ["name,x,y,z,sigma"] + [f"{n},{gx_:.4f},{gy_:.4f},{gz_:.4f},{sg:.4f}" for n, gx_, gy_, gz_, sg in local_gcps]
    (root / "gcps_local.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    _write_mmvii_gcp_xml(root / "MMVII-PhgrProj" / "ObjCoordWorld" / "LocalGCP", "LocalGCP", local_gcps, LOCAL_CRS_TOKEN)

    markersmod.MarkerStore(obs_list).save(root)
    targmod.ScaleBarStore([
        targmod.ScaleBar(point_a="T1", point_b="T2", distance_m=1.6000, sigma_m=0.0005),
        targmod.ScaleBar(point_a="T2", point_b="T3", distance_m=1.6000, sigma_m=0.0005),
    ]).save(root)

    sh = shapesmod.ShapeStore(root)
    sh.add("Artifact Dome", "polygon", [(-0.55, -0.55), (0.55, -0.55), (0.55, 0.55), (-0.55, 0.55)])
    sh.add("Cross Section", "polyline", [(-0.85, 0.0), (0.85, 0.0)])
    sh.save()

    proj = Project(root=root, crs=LOCAL_CRS_TOKEN, images=images)
    proj.save()
    return {
        "preset": "close-range-nogps",
        "root": str(root),
        "crs": LOCAL_CRS_TOKEN,
        "images": len(images),
        "has_gps": False,
        "gcps": len(local_gcps),
        "scalebars": 2,
        "ply": str(ply_path),
    }


DEMO_PRESETS = {
    "drone-multispectral": generate_drone_multispectral_demo,
    "close-range-nogps": generate_close_range_nogps_demo,
}
