"""Tests for Phase 8C — Terrestrial LiDAR (ASTM E57, PLY/PTS/XYZ, 360° preview, rigid/Sim3 ICP, MMVII CLI, GUI & MCP)."""
from __future__ import annotations

import math
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from mmvii_studio import lidar
from mmvii_studio.gui.lidar_dialog import TerrestrialLidarDialog
from mmvii_studio.mcp_server import MCPServer


def test_e57_multipage_container_roundtrip(tmp_path):
    """Verify ASTM E2807 header, multi-page 1024-byte CRC stripping, and multi-station XML parsing."""
    # Create 3 scan stations so XML spans multiple 1024-byte physical pages
    scans = [
        lidar.E57ScanMetadata(
            index=0,
            guid="{11111111-1111-1111-1111-111111111111}",
            name="Facade_North_01",
            description="Leica RTC360 north facade station",
            point_count=2_450_000,
            rows=2048,
            cols=4096,
            pose_translation=(10.25, -4.5, 1.65),
            pose_quaternion_wxyz=(math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)),
            cartesian_bounds=(-15.0, 25.0, -12.0, 18.0, -1.5, 22.0),
            sensor_vendor="Leica Geosystems",
            sensor_model="RTC360",
            sensor_serial="SN-001234",
            fields=("cartesianX", "cartesianY", "cartesianZ", "intensity", "colorRed", "colorGreen", "colorBlue"),
        ),
        lidar.E57ScanMetadata(
            index=1,
            guid="{22222222-2222-2222-2222-222222222222}",
            name="Facade_East_02",
            description="Second terrestrial station with long metadata payload to cross page boundary",
            point_count=1_800_000,
            rows=1024,
            cols=2048,
            pose_translation=(22.0, 6.0, 1.70),
            pose_quaternion_wxyz=(1.0, 0.0, 0.0, 0.0),
            sensor_vendor="FARO",
            sensor_model="Focus S350",
        ),
        lidar.E57ScanMetadata(
            index=2,
            guid="{33333333-3333-3333-3333-333333333333}",
            name="Courtyard_03",
            point_count=950_000,
            pose_translation=(-3.0, 12.0, 1.55),
        ),
    ]
    e57_path = tmp_path / "building_scans.e57"
    lidar.write_e57_catalog_file(e57_path, scans, coordinate_metadata="EPSG:6653")

    # Confirm the written XML actually crossed at least two 1024-byte physical pages
    assert e57_path.stat().st_size >= 2 * lidar.E57_DEFAULT_PAGE_SIZE

    summary = lidar.inspect_e57(e57_path)
    assert summary.major_version == 1
    assert summary.minor_version == 0
    assert summary.coordinate_metadata == "EPSG:6653"
    assert len(summary.scans) == 3
    assert summary.total_points == 5_200_000

    s0 = summary.scans[0]
    assert s0.name == "Facade_North_01"
    assert s0.is_structured and (s0.rows, s0.cols) == (2048, 4096)
    assert s0.sensor_vendor == "Leica Geosystems" and s0.sensor_model == "RTC360"
    assert np.allclose(s0.pose_translation, (10.25, -4.5, 1.65))
    assert s0.cartesian_bounds == pytest.approx((-15.0, 25.0, -12.0, 18.0, -1.5, 22.0))
    assert "colorRed" in s0.fields

    # 90-degree Z rotation check
    M = s0.pose_matrix_4x4()
    v_rot = M[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(v_rot, [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(M[:3, 3], [10.25, -4.5, 1.65])

    assert not summary.scans[2].is_structured


def test_e57_invalid_signature_rejected(tmp_path):
    bad = tmp_path / "not_e57.e57"
    bad.write_bytes(b"NOT-E57!" + b"\x00" * 100)
    with pytest.raises(ValueError, match="invalid E57 signature"):
        lidar.inspect_e57(bad)


def test_ply_pts_voxel_and_equirectangular_preview(tmp_path):
    rng = np.random.default_rng(7)
    az = rng.uniform(-math.pi, math.pi, size=600)
    el = rng.uniform(-0.6, 0.6, size=600)
    r = rng.uniform(3.0, 15.0, size=600)
    xyz = np.column_stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)])
    colors = rng.integers(30, 240, size=(600, 3), dtype=np.uint8)
    intensity = rng.uniform(0.1, 0.9, size=600).astype(np.float32)

    # Binary PLY roundtrip
    bin_ply = tmp_path / "scan_bin.ply"
    lidar.export_ply_cloud(bin_ply, xyz, colors=colors, intensity=intensity, binary=True)
    c_bin = lidar.load_tls_cloud(bin_ply)
    assert c_bin.count == 600
    assert np.allclose(c_bin.xyz, xyz, atol=1e-4)
    assert c_bin.colors is not None and np.array_equal(c_bin.colors, colors)
    assert c_bin.intensity is not None and np.allclose(c_bin.intensity, intensity, atol=1e-4)

    # ASCII PLY roundtrip
    asc_ply = tmp_path / "scan_asc.ply"
    lidar.export_ply_cloud(asc_ply, xyz[:50], colors=colors[:50], intensity=intensity[:50], binary=False)
    c_asc = lidar.load_tls_cloud(asc_ply)
    assert c_asc.count == 50
    assert np.allclose(c_asc.xyz, xyz[:50], atol=1e-4)

    # Leica PTS roundtrip (first line is point count)
    pts_file = tmp_path / "station.pts"
    pts_lines = ["3", "1.0 2.0 3.0 0.5 100 120 140", "4.0 5.0 6.0 0.8 200 210 220", "7.0 8.0 9.0 0.2 50 60 70"]
    pts_file.write_text("\n".join(pts_lines) + "\n", encoding="utf-8")
    c_pts = lidar.load_tls_cloud(pts_file)
    assert c_pts.count == 3
    assert c_pts.colors is not None and c_pts.intensity is not None
    assert np.allclose(c_pts.xyz[1], [4.0, 5.0, 6.0])

    # Voxel downsample reduces point count
    ds = lidar.voxel_downsample(c_bin, voxel_size=2.0)
    assert 0 < ds.count < c_bin.count

    # Equirectangular panorama rendering
    rgb, depth = lidar.render_equirectangular_preview(c_bin, width=180, height=90)
    assert rgb.shape == (90, 180, 3) and rgb.dtype == np.uint8
    assert depth.shape == (90, 180)
    assert int(np.isfinite(depth).sum()) > 100


def test_icp_rigid_and_sim3_coregistration(tmp_path):
    """Verify 6-DoF rigid ICP and 7-DoF Sim3 ICP recover known transforms cleanly even with outliers."""
    rng = np.random.default_rng(42)
    # Asymmetric 3D L-shaped building corner so rigid/Sim3 alignment is uniquely constrained
    n_wall = 120
    wall_a = np.column_stack([rng.uniform(0, 8, n_wall), np.zeros(n_wall), rng.uniform(0, 5, n_wall)])
    wall_b = np.column_stack([np.zeros(n_wall), rng.uniform(0, 6, n_wall), rng.uniform(0, 5, n_wall)])
    roof = np.column_stack([rng.uniform(0, 8, n_wall), rng.uniform(0, 6, n_wall), np.full(n_wall, 5.0)])
    target = np.vstack([wall_a, wall_b, roof])

    # Known small rotation (12 deg around Z, 5 deg around X) + translation
    az, ax = math.radians(12.0), math.radians(5.0)
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    R_true = Rz @ Rx
    t_true = np.array([0.45, -0.35, 0.25])

    # Generate source = inverse-transformed target + 5% gross outliers
    source_clean = (target - t_true) @ R_true
    outliers = rng.uniform(-20, 20, size=(18, 3))
    source = np.vstack([source_clean, outliers])

    res_rigid = lidar.align_tls_to_reference(source, target, allow_scale=False, max_iterations=60, trim_fraction=0.90)
    assert res_rigid.rms_after < 1e-3
    assert res_rigid.rms_after < res_rigid.rms_before * 0.01
    assert np.allclose(res_rigid.rotation, R_true, atol=1e-3)
    assert np.allclose(res_rigid.translation, t_true, atol=1e-3)
    assert res_rigid.scale == pytest.approx(1.0)

    # 7-DoF Sim3 recovery (unscaled No-GPS photo cloud at scale 0.72 -> metric TLS cloud)
    s_true = 1.38
    source_sim = ((target - t_true) / s_true) @ R_true
    res_sim = lidar.align_tls_to_reference(source_sim, target, allow_scale=True, max_iterations=80, trim_fraction=0.95)
    assert res_sim.rms_after < 1e-3
    assert res_sim.scale == pytest.approx(s_true, rel=1e-3)
    assert np.allclose(res_sim.rotation, R_true, atol=1e-3)
    assert np.allclose(res_sim.translation, t_true, atol=1e-3)

    # Export MMVII InitTLS PoseMat4x4
    with pytest.raises(ValueError, match="rigid"):
        lidar.write_mmvii_mat4x4(res_sim.matrix_4x4, tmp_path / "pose.mat4x4")
    assert not (tmp_path / "pose.mat4x4").exists()
    with pytest.raises(ValueError, match="rigid"):
        res_sim.write_init_tls_pose(tmp_path / "pose.mat4x4")
    rigid_path = res_rigid.write_init_tls_pose(tmp_path / "pose.mat4x4")
    np.testing.assert_allclose(np.loadtxt(rigid_path) @ res_rigid.matrix_4x4, np.eye(4), atol=1e-12)
    mat_path = res_sim.write_sim3(tmp_path / "sim3.txt")
    loaded_mat = np.loadtxt(mat_path)
    assert loaded_mat.shape == (4, 4)
    assert np.allclose(loaded_mat, res_sim.matrix_4x4, atol=1e-6)


def test_mmvii_tls_cli_builders():
    imp = lidar.build_import_tls_args(
        "scan01.e57",
        "St1",
        "Scan1",
        structured=True,
        verticalize=True,
        filter_intensity=(0.05, 0.95),
        filter_distance=(0.5, 120.0),
        decim_xy=(2, 2),
        sigma=0.003,
    )
    assert imp[:4] == ["ImportTLS", "scan01.e57", "St1", "Scan1"]
    assert "Structured=true" in imp
    assert "Vert=true" in imp
    assert "FilterIntensity=[0.05,0.95]" in imp
    assert "FilterDistance=[0.5,120]" in imp
    assert "DecimXY=[2,2]" in imp
    assert "Sigma=0.003" in imp

    init_args = lidar.build_init_tls_args(
        "TLS_St1_Scan1.xml",
        "OriTLS",
        nb_patches=4000,
        pose_mat4x4="pose.mat4x4",
        inv_mat4x4=True,
    )
    assert init_args[:3] == ["InitTLS", "TLS_St1_Scan1.xml", "OriTLS"]
    assert "NbPatches=4000" in init_args
    assert "PoseMat4x4=pose.mat4x4" in init_args
    assert "InvMat4x4=true" in init_args

    ba = lidar.build_lidar_bundle_args(
        ".*JPG",
        "OriInit",
        "OriLidar",
        lidar_photogra=[("Census", "building.ply", 0.05)],
        lidar_photo=[("Correl", "TLS_.*", 0.02)],
        lidar_lidar=[("TLS_.*", 0.01)],
        nb_iter=15,
    )
    assert ba[:4] == ["OriBundleAdj", ".*JPG", "OriInit", "OriLidar"]
    assert "LidarPhotogra=[Census,building.ply,0.05]" in ba
    assert "LidarPhoto=[Correl,TLS_.*,0.02]" in ba
    assert "LidarLidar=[TLS_.*,0.01]" in ba
    assert "NbIter=15" in ba


def test_mcp_tls_tools_and_qt_dialog(tmp_path):
    # Stage an E57 file + two PLY clouds for ICP alignment
    e57 = tmp_path / "station1.e57"
    lidar.write_e57_catalog_file(
        e57,
        [lidar.E57ScanMetadata(0, "{aaaa}", "Station_A", point_count=50000, rows=200, cols=250, pose_translation=(1, 2, 3))],
    )

    rng = np.random.default_rng(11)
    ref_pts = np.vstack([
        np.column_stack([rng.uniform(0, 5, 60), np.zeros(60), rng.uniform(0, 4, 60)]),
        np.column_stack([np.zeros(60), rng.uniform(0, 5, 60), rng.uniform(0, 4, 60)]),
    ])
    src_pts = ref_pts + np.array([0.3, -0.2, 0.1])
    ref_ply = lidar.export_ply_cloud(tmp_path / "ref.ply", ref_pts)
    src_ply = lidar.export_ply_cloud(tmp_path / "src.ply", src_pts)

    srv = MCPServer()
    resp_list = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tool_names = {t["name"] for t in resp_list["result"]["tools"]}
    assert "inspect_tls_scans" in tool_names
    assert "align_tls_clouds" in tool_names

    resp_insp = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "inspect_tls_scans", "arguments": {"path": str(e57)}},
    })
    sc = resp_insp["result"]["structuredContent"]
    assert sc["file_count"] == 1
    assert sc["files"][0]["format"] == "e57"
    assert sc["files"][0]["scans"][0]["name"] == "Station_A"
    assert sc["files"][0]["suggested_import_tls_args"][0] == "ImportTLS"

    out_ply = tmp_path / "aligned.ply"
    out_mat = tmp_path / "aligned.mat4x4"
    resp_aln = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "align_tls_clouds",
            "arguments": {
                "source_cloud": str(src_ply),
                "reference_cloud": str(ref_ply),
                "out_ply": str(out_ply),
                "out_mat4x4": str(out_mat),
            },
        },
    })
    aln_sc = resp_aln["result"]["structuredContent"]
    assert aln_sc["rms_after"] < 1e-4
    assert out_ply.is_file() and out_mat.is_file()
    np.testing.assert_allclose(np.loadtxt(out_mat) @ aln_sc["matrix_4x4"], np.eye(4), atol=1e-12)

    # Headless Qt dialog inspection check
    app = QApplication.instance() or QApplication([])
    dlg = TerrestrialLidarDialog(project_root=tmp_path)
    try:
        dlg.ed_path.setText(str(e57))
        dlg.inspect_current()
        assert dlg.table.rowCount() == 1
        assert dlg.table.item(0, 0).text() == "Station_A"
        assert "ImportTLS" in dlg.lbl_cmd.text()
        assert dlg.cb_structured.isChecked()
    finally:
        dlg.close()
        app.processEvents()


@pytest.mark.parametrize("binary", [True, False])
def test_projected_ply_preserves_millimetres(tmp_path, binary):
    xyz = np.array([[500000.123456789, 5500000.001, 8.123456789],
                    [500000.123456789, 5500000.002, 8.123456789]])
    rgb = np.array([[1, 2, 3], [255, 0, 77]], dtype=np.uint8)
    intensity = np.array([.12345678, .25], dtype=np.float32)
    path = lidar.export_ply_cloud(tmp_path / "utm.ply", xyz, binary=binary, colors=rgb, intensity=intensity)
    cloud = lidar.load_ply_cloud(path)
    np.testing.assert_array_equal(cloud.xyz, xyz)
    np.testing.assert_array_equal(cloud.colors, rgb)
    np.testing.assert_array_equal(cloud.intensity, intensity)


@pytest.mark.parametrize("origin", [(0, 0, 0), (500000, 5500000, 100), (-2300000, -3700000, 4700000)])
@pytest.mark.parametrize("count", [4, 256])
def test_nearest_and_rigid_fit_at_different_origins(origin, count):
    # Small clouds force NumPy. Larger clouds exercise the optional VTK locator.
    pts = np.random.default_rng(34).uniform(0, 1000, (count, 3))
    pts[:4] = [[0, 0, 0], [0, .001, 0], [1000, 1000, 100], [0, 0, 1]]
    pts += origin
    src = pts + [.0002, -.0001, .0001]
    idx, dist = lidar._nearest_neighbors_chunked(src, pts, chunk_size=3)
    expected = np.linalg.norm(src[:, None] - pts[None, :], axis=2)
    np.testing.assert_array_equal(idx, expected.argmin(axis=1))
    np.testing.assert_allclose(dist, expected.min(axis=1), atol=1e-13, rtol=0)
    fit = lidar.align_tls_to_reference(src, pts, trim_fraction=1.0)
    assert fit.converged and fit.inlier_count == count
    np.testing.assert_allclose(fit.transform_points(src), pts, rtol=0, atol=1e-7)


def _call_align(src, ref, **options):
    return MCPServer().handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "align_tls_clouds", "arguments": {
            "source_cloud": str(src), "reference_cloud": str(ref), **options}},
    })["result"]


def test_icp_insufficient_overlap_does_not_export(tmp_path):
    pts = np.vstack([np.zeros(3), np.eye(3)])
    src = lidar.export_ply_cloud(tmp_path / "src.ply", pts)
    ref = lidar.export_ply_cloud(tmp_path / "ref.ply", pts + 100)
    out = tmp_path / "existing.ply"
    out.write_bytes(b"previous result")
    pose = tmp_path / "pose.mat4x4"
    diag = _call_align(src, ref, max_correspondence_dist=.05)["structuredContent"]
    assert diag["inlier_count"] == 0 and not diag["converged"]
    assert diag["rms_after"] is None and diag["median_error"] is None
    error = _call_align(src, ref, max_correspondence_dist=.05, out_ply=str(out), out_mat4x4=str(pose))
    assert error["isError"] and not pose.exists()
    assert out.read_bytes() == b"previous result"
    partial = pts.copy()
    partial[2:] += 100
    fit = lidar.align_tls_to_reference(pts, partial, max_correspondence_dist=.05)
    assert fit.inlier_count == 2 and not fit.converged
    with pytest.raises(ValueError, match="did not converge"):
        fit.require_exportable()


def test_sim3_mcp_keeps_scale_and_rejects_rigid_export(tmp_path):
    pts = np.random.default_rng(42).normal(size=(80, 3))
    target = pts * 1.23456789123 + [500000., 5500000., 200.]
    src = lidar.export_ply_cloud(tmp_path / "src.ply", pts)
    ref = lidar.export_ply_cloud(tmp_path / "ref.ply", target)
    out = tmp_path / "aligned.ply"
    mat = tmp_path / "transform.txt"
    rejected = _call_align(src, ref, allow_scale=True, out_ply=str(out), out_mat4x4=str(mat))
    assert rejected["isError"] and not out.exists() and not mat.exists()
    ok = _call_align(src, ref, allow_scale=True, out_ply=str(out), out_sim3=str(mat))
    result = ok["structuredContent"]
    assert result["converged"]
    np.testing.assert_array_equal(result["matrix_4x4"], np.loadtxt(mat))
    np.testing.assert_allclose(lidar.load_ply_cloud(out).xyz, target, atol=1e-7, rtol=0)


def test_icp_rejects_degenerate_fit_and_iteration_limit():
    line = np.arange(12.).reshape(4, 3)
    with pytest.raises(ValueError, match="non-collinear"):
        lidar.align_tls_to_reference(line, line)
    pts = np.vstack([np.zeros(3), np.eye(3)])
    fit = lidar.align_tls_to_reference(pts, pts + .02, max_iterations=1)
    assert not fit.converged
    with pytest.raises(ValueError, match="did not converge"):
        fit.require_exportable()


def test_inlier_count_uses_final_pose():
    # Four initial matches move the fifth point inside the distance gate.
    pts = np.vstack([np.zeros(3), np.eye(3), np.ones(3)])
    ref = pts + [.04, 0, 0]
    ref[-1, 0] += .02
    fit = lidar.align_tls_to_reference(pts, ref, max_iterations=1, max_correspondence_dist=.05)
    assert fit.inlier_count == 5
    assert fit.rms_after == pytest.approx(.02 / np.sqrt(5))


def test_native_init_tls_recovers_scanner_pose(tmp_path):
    """Run the real PLY -> ImportTLS -> InitTLS path when MMVII is installed."""
    import xml.etree.ElementTree as ET
    from mmvii_studio import mmvii

    if not mmvii.find_mmvii():
        pytest.skip("MMVII binary not available")
    # A regular angular raster, with vertical samples contiguous in each column.
    angles = np.linspace(-np.pi / 4, np.pi / 4, 101)
    theta, phi = np.meshgrid(angles, angles, indexing="ij")
    xyz = (5 + .2 * theta.ravel()[:, None]) * np.column_stack([(np.cos(theta) * np.cos(phi)).ravel(),
                               (np.sin(theta) * np.cos(phi)).ravel(), np.sin(phi).ravel()])
    lidar.export_ply_cloud(tmp_path / "scan.ply", xyz, intensity=np.linspace(.1, .9, len(xyz)))
    args = lidar.build_import_tls_args("scan.ply", "St1", "Sc1", structured=True)
    mmvii.run(args, cwd=tmp_path, timeout=30)

    R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    center = np.array([2., 3., 4.])
    fit = lidar.align_tls_to_reference(xyz, xyz @ R.T + center, init_rotation=R,
                                       init_translation=center, trim_fraction=1.)
    fit.write_init_tls_pose(tmp_path / "pose.txt")
    args = lidar.build_init_tls_args("St1-Sc1.tsl.gif", "Check", nb_patches=20, pose_mat4x4="pose.txt")
    mmvii.run(args, cwd=tmp_path, timeout=30)
    ori = tmp_path / "MMVII-PhgrProj" / "Ori" / "Check" / "Ori-Scan-St1-Sc1.tsl.gif.xml"
    pose = ET.parse(ori).find(".//CameraPose")
    np.testing.assert_allclose(np.fromstring(pose.findtext("Center"), sep=" "), center, atol=1e-9, rtol=0)
    axes = np.column_stack([np.fromstring(pose.findtext(f"RotMatrix/Axe{k}"), sep=" ") for k in "IJK"])
    # MMVII camera right, down and forward correspond to scanner -Y, -Z and X.
    expected = np.column_stack([-R[:, 1], -R[:, 2], R[:, 0]])
    np.testing.assert_allclose(axes, expected, atol=1e-9, rtol=0)
