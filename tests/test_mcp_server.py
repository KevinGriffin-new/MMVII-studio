"""Tests for the Tier 1 headless MCP stdio server (mmvii_studio.mcp_server)."""
from __future__ import annotations

import io
import json
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmvii_studio import lens as lensmod
from mmvii_studio import markers as markmod
from mmvii_studio import mcp_server
from mmvii_studio import mmvii_ori
from mmvii_studio import reflectance as reflmod
from mmvii_studio import tiepoints as tpmod


def _call_tool(srv: mcp_server.MCPServer, name: str, arguments: dict | None = None, req_id: int = 1) -> dict:
    resp = srv.handle_message({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    })
    assert resp is not None and "result" in resp
    return resp["result"]


def _make_fake_mmvii(tmp_path: Path, sleep_s: float = 0.0) -> Path:
    exe = tmp_path / "fake_mmvii.py"
    exe.write_text(
        f"""#!/usr/bin/env python3
import sys, time
print("fake MMVII starting:", " ".join(sys.argv[1:]), flush=True)
if {sleep_s!r} > 0:
    time.sleep({sleep_s!r})
print("fake MMVII done", flush=True)
""",
        encoding="utf-8",
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def test_mcp_protocol_lifecycle_resources_and_prompts():
    srv = mcp_server.MCPServer()

    # Initialize negotiates protocol version and exposes capabilities
    init = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "pytest", "version": "1.0"}},
    })
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert init["result"]["serverInfo"]["name"] == "mmvii-studio"
    assert "tools" in init["result"]["capabilities"]

    # Notifications must return None (no response frame)
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.initialized is True

    # Ping
    assert srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}

    # tools/list returns all registered tools with JSON inputSchemas
    tlist = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
    names = {t["name"] for t in tlist}
    assert {"studio_doctor", "project_inspect", "analyze_image_quality", "clean_tiepoints",
            "evaluate_scalebars", "start_mmvii_job", "job_status", "job_cancel", "run_benchmarks"} <= names
    assert all(isinstance(t.get("inputSchema"), dict) for t in tlist)

    # resources/list & resources/read
    rlist = srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})["result"]["resources"]
    uris = {r["uri"] for r in rlist}
    assert "mmvii-studio://spectral-indices" in uris
    rread = srv.handle_message({
        "jsonrpc": "2.0", "id": 5, "method": "resources/read",
        "params": {"uri": "mmvii-studio://spectral-indices"},
    })["result"]["contents"]
    data = json.loads(rread[0]["text"])
    assert "NDVI" in data["presets"]

    # prompts/list & prompts/get
    plist = srv.handle_message({"jsonrpc": "2.0", "id": 6, "method": "prompts/list"})["result"]["prompts"]
    assert any(p["name"] == "photogrammetry_qc_audit" for p in plist)
    pget = srv.handle_message({
        "jsonrpc": "2.0", "id": 7, "method": "prompts/get",
        "params": {"name": "photogrammetry_qc_audit", "arguments": {"project_dir": "/tmp/demo"}},
    })["result"]
    assert "/tmp/demo" in pget["messages"][0]["content"]["text"]

    # Error handling for unknown method & unknown tool
    bad_m = srv.handle_message({"jsonrpc": "2.0", "id": 8, "method": "no/such/method"})
    assert bad_m["error"]["code"] == -32601
    bad_t = srv.handle_message({
        "jsonrpc": "2.0", "id": 9, "method": "tools/call",
        "params": {"name": "nonexistent_tool", "arguments": {}},
    })
    assert bad_t["error"]["code"] == -32602


def test_mcp_project_quality_ori_tiepoints_scalebars_and_bandmath(tmp_path):
    srv = mcp_server.MCPServer()
    proj = tmp_path / "flight"
    proj.mkdir()

    # Create two synthetic images (sharp vs blurry)
    yy, xx = np.mgrid[0:128, 0:128]
    sharp = (((xx // 4 + yy // 4) % 2) * 220).astype(np.uint8)
    blurry = np.full((128, 128), 120, dtype=np.uint8)
    Image.fromarray(np.stack([sharp, sharp, sharp], axis=-1), "RGB").save(proj / "IMG_0001.jpg", quality=95)
    Image.fromarray(np.stack([blurry, blurry, blurry], axis=-1), "RGB").save(proj / "IMG_0002.jpg", quality=95)

    # 1. studio_doctor
    doc = _call_tool(srv, "studio_doctor")
    assert not doc["isError"]
    assert "version" in doc["structuredContent"]

    # 2. project_inspect (auto-scans images)
    insp = _call_tool(srv, "project_inspect", {"project_dir": str(proj), "scan": True})
    assert not insp["isError"]
    assert insp["structuredContent"]["image_count"] == 2

    # 3. analyze_image_quality with disable_below threshold
    qual = _call_tool(srv, "analyze_image_quality", {"project_dir": str(proj), "disable_below": 0.2})
    assert not qual["isError"]
    assert qual["structuredContent"]["analyzed"] == 2
    assert qual["structuredContent"]["disabled_count"] >= 1
    assert "IMG_0002.jpg" in qual["structuredContent"]["disabled_images"]

    # 4. Write two MMVII orientations + Studio tie points + MarkerStore pins
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    cal = lensmod.Calibration("MMVII", width=1000, height=800, f=800.0)
    poses_a = [
        mmvii_ori.MMVIICameraPose("cam0.jpg", "C1", (-5.0, 0.0, 20.0), rot),
        mmvii_ori.MMVIICameraPose("cam1.jpg", "C1", (5.0, 0.0, 20.0), rot),
        mmvii_ori.MMVIICameraPose("cam2.jpg", "C1", (0.0, 5.0, 20.0), rot),
    ]
    ori_a = mmvii_ori.MMVIIOrientation("OriA", proj / "MMVII-PhgrProj" / "Ori" / "OriA", poses_a, {"C1": cal})
    mmvii_ori.write_orientation(ori_a.folder, ori_a)

    poses_b = [
        mmvii_ori.MMVIICameraPose(p.image, p.calib_name, (p.center[0] + 0.01, p.center[1], p.center[2]), p.rot)
        for p in poses_a
    ]
    ori_b = mmvii_ori.MMVIIOrientation("OriB", proj / "MMVII-PhgrProj" / "Ori" / "OriB", poses_b, {"C1": cal})
    mmvii_ori.write_orientation(ori_b.folder, ori_b)

    # inspect_orientation & compare_orientations
    oi = _call_tool(srv, "inspect_orientation", {"project_dir": str(proj), "orientation": "OriA"})
    assert not oi["isError"] and oi["structuredContent"]["pose_count"] == 3

    cmp_res = _call_tool(srv, "compare_orientations", {
        "project_dir": str(proj), "ref_orientation": "OriA", "other_orientation": "OriB",
    })
    assert not cmp_res["isError"]
    assert cmp_res["structuredContent"]["common_cameras"] == 3
    assert cmp_res["structuredContent"]["raw_rms_m"] == pytest.approx(0.01, abs=1e-6)
    assert cmp_res["structuredContent"]["residual_rms_m"] < 1e-6

    # clean_tiepoints (1 clean track + 1 bad outlier track)
    good_obs, bad_obs = [], []
    pt_true = np.array([0.0, 0.0, 0.0])
    for idx, p in enumerate(poses_a):
        u, v = mmvii_ori.project_world_points(p, cal, pt_true)
        good_obs.append((p.image, float(u), float(v)))
        bad_obs.append((p.image, float(u + (15.0 if idx == 2 else 0.0)), float(v)))
    tp_set = tpmod.TiePointSet("Set1", tracks=[tpmod.TiePointTrack(1, good_obs), tpmod.TiePointTrack(2, bad_obs)])
    tpmod.save_tiepoints(proj, tp_set)

    cln = _call_tool(srv, "clean_tiepoints", {
        "project_dir": str(proj), "tiepoint_set": "Set1", "orientation": "OriA",
        "max_reprojection_error_px": 1.0, "out_set": "Set1_clean",
    })
    assert not cln["isError"]
    assert cln["structuredContent"]["kept"] == 1
    assert cln["structuredContent"]["removed"] == 1

    # evaluate_scalebars (adds a bar, triangulates 2.000m true distance vs 1.998m given -> +2.0 mm error)
    ms_store = markmod.MarkerStore()
    for p in poses_a:
        for mname, pt in (("A", np.array([-1.0, 0.0, 0.0])), ("B", np.array([1.0, 0.0, 0.0]))):
            u, v = mmvii_ori.project_world_points(p, cal, pt)
            ms_store.set_obs(markmod.MarkerObs(mname, p.image, float(u), float(v), "pinned"))
    ms_store.save(proj)

    sb = _call_tool(srv, "evaluate_scalebars", {
        "project_dir": str(proj),
        "orientation": "OriA",
        "add_bar": {"point_a": "A", "point_b": "B", "distance_m": 1.998, "sigma_m": 0.001},
        "write_obs_path": "Studio-ScaleBars/mcp.obs",
    })
    assert not sb["isError"]
    bar0 = sb["structuredContent"]["scale_bars"][0]
    assert bar0["estimated_m"] == pytest.approx(2.000, abs=1e-5)
    assert bar0["error_mm"] == pytest.approx(+2.0, abs=1e-2)
    assert Path(sb["structuredContent"]["obs_written"]).is_file()

    # evaluate_band_math (uint16 reflectance TIFFs -> float32 NDVI TIFF)
    nir_p = tmp_path / "nir.tif"
    red_p = tmp_path / "red.tif"
    ndvi_p = tmp_path / "ndvi.tif"
    Image.fromarray(np.full((16, 16), int(0.8 * reflmod.REFLECTANCE_U16_SCALE), dtype=np.uint16)).save(nir_p)
    Image.fromarray(np.full((16, 16), int(0.2 * reflmod.REFLECTANCE_U16_SCALE), dtype=np.uint16)).save(red_p)

    bm = _call_tool(srv, "evaluate_band_math", {
        "expression": "NDVI",
        "bands": {"NIR": str(nir_p), "Red": str(red_p)},
        "out_path": str(ndvi_p),
    })
    assert not bm["isError"]
    assert bm["structuredContent"]["median"] == pytest.approx(0.6, abs=1e-3)
    assert ndvi_p.is_file()


@pytest.mark.skipif(sys.platform == "win32",
                    reason="fake MMVII is a POSIX shebang script; Windows requires a real "
                           ".exe (non-.exe launchers are rejected by design)")
def test_mcp_async_and_sync_mmvii_jobs_and_cancel(tmp_path):
    srv = mcp_server.MCPServer()
    proj = tmp_path / "job_proj"
    proj.mkdir()

    # Sync job with fake MMVII
    exe_fast = _make_fake_mmvii(tmp_path, sleep_s=0.0)
    res_sync = _call_tool(srv, "start_mmvii_job", {
        "project_dir": str(proj),
        "kind": "generate_coded_targets",
        "params": {"target_type": "IGNIndoor", "nb_bits": 12, "max_nb": 10},
        "wait": True,
        "mmvii_exe": str(exe_fast),
    })
    assert not res_sync["isError"]
    assert res_sync["structuredContent"]["state"] == "succeeded"
    assert res_sync["structuredContent"]["result"]["encoding_rc"] == 0

    # Async slow job + cancellation
    exe_slow = _make_fake_mmvii(tmp_path / "slow", sleep_s=5.0) if False else None
    slow_dir = tmp_path / "slow"
    slow_dir.mkdir()
    exe_slow = _make_fake_mmvii(slow_dir, sleep_s=5.0)
    res_async = _call_tool(srv, "start_mmvii_job", {
        "project_dir": str(proj),
        "kind": "generate_coded_targets",
        "wait": False,
        "mmvii_exe": str(exe_slow),
    })
    assert not res_async["isError"]
    jid = res_async["structuredContent"]["job_id"]
    assert res_async["structuredContent"]["state"] in ("running", "succeeded")

    _call_tool(srv, "job_cancel", {"job_id": jid})
    for _ in range(30):
        st = _call_tool(srv, "job_status", {"job_id": jid})["structuredContent"]
        if st["state"] != "running":
            break
        time.sleep(0.05)
    assert st["state"] == "cancelled"

    # Tool error returns isError=True cleanly instead of crashing the server
    err = _call_tool(srv, "project_inspect", {"project_dir": str(tmp_path / "does_not_exist")})
    assert err["isError"] is True
    assert "does not exist" in err["structuredContent"]["error"].lower()


def test_mcp_stdio_subprocess_roundtrip():
    """Spawn `python -m mmvii_studio --mcp` as a real stdio subprocess and verify clean JSON-RPC framing."""
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "studio_doctor", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "run_benchmarks", "arguments": {"preset": "small", "cases": ["track_build"]}}},
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "mmvii_studio", "--mcp"],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    # Every single stdout line must be valid JSON-RPC (no stray prints!)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3  # 3 requests with id; 1 notification produces no response
    resps = [json.loads(ln) for ln in lines]
    assert [r["id"] for r in resps] == [1, 2, 3]
    assert resps[0]["result"]["serverInfo"]["name"] == "mmvii-studio"
    assert resps[1]["result"]["isError"] is False
    assert resps[2]["result"]["structuredContent"]["all_budgets_passed"] is True


def test_mcp_tier2_tools_end_to_end(tmp_path):
    """Exercise all Tier 2 MCP tools end-to-end on a synthetic project via JSON-RPC."""
    from mmvii_studio import dense as densemod
    from mmvii_studio.exif import ImageInfo
    from mmvii_studio.project import Project

    srv = mcp_server.MCPServer()

    # 1. Verify Tier 2 tools, resource, and prompt are registered
    tlist = srv.handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})["result"]["tools"]
    tnames = {t["name"] for t in tlist}
    tier2_expected = {
        "classify_ground_points",
        "build_dem",
        "generate_contours",
        "build_mesh",
        "build_ortho",
        "measure_elevation_profile",
        "measure_stockpile_volume",
        "manage_shapes",
        "run_batch_plan",
        "generate_pdf_report",
    }
    assert tier2_expected <= tnames

    rread = srv.handle_message({
        "jsonrpc": "2.0", "id": 11, "method": "resources/read",
        "params": {"uri": "mmvii-studio://batch-tasks"},
    })["result"]["contents"]
    btasks = json.loads(rread[0]["text"])
    assert "build_dem" in btasks["tasks"] and "build_ortho" in btasks["tasks"]

    pget = srv.handle_message({
        "jsonrpc": "2.0", "id": 12, "method": "prompts/get",
        "params": {"name": "full_mapping_and_volume_pipeline", "arguments": {"project_dir": str(tmp_path)}},
    })["result"]
    assert "classify_ground_points" in pget["messages"][0]["content"]["text"]

    # 2. Build a synthetic UTM 10N project with dense PLY (ground + building + stockpile) and 2 oriented RGB cameras
    proj_dir = tmp_path / "tier2_site"
    proj_dir.mkdir()
    x0, y0, z0 = 500000.0, 5455000.0, 100.0
    xs = np.linspace(x0, x0 + 40.0, 41)
    ys = np.linspace(y0, y0 + 40.0, 41)
    gx, gy = np.meshgrid(xs, ys)
    x, y = gx.ravel(), gy.ravel()
    z_g = z0 + 0.03 * (x - x0)
    is_bldg = (x >= x0 + 6.0) & (x <= x0 + 14.0) & (y >= y0 + 24.0) & (y <= y0 + 34.0)
    dist = np.hypot(x - (x0 + 28.0), y - (y0 + 16.0))
    pile = np.maximum(0.0, 4.0 * (1.0 - dist / 6.0))
    z = np.where(is_bldg, z_g + 8.0, z_g + pile)
    rgb = np.full((len(x), 3), (120, 145, 110), dtype=np.uint8)
    rgb[is_bldg] = (190, 80, 70)
    densemod.write_ply(proj_dir / "site.ply", np.column_stack([x, y, z]), rgb=rgb)

    w, h, f_px = 160, 160, 150.0
    cal = lensmod.Calibration("Cam", width=w, height=h, f=f_px)
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    poses, imgs = [], []
    for i, cx_w in enumerate((x0 + 15.0, x0 + 25.0), 1):
        fname = f"IMG_{i:04d}.jpg"
        arr = np.full((h, w, 3), (90 + 30 * i, 140, 110), dtype=np.uint8)
        Image.fromarray(arr).save(proj_dir / fname, quality=92)
        imgs.append(ImageInfo(path=fname, band="RGB", width=w, height=h, lon=-123.0, lat=49.25, alt=z0 + 45.0))
        poses.append(mmvii_ori.MMVIICameraPose(fname, "Cam", (cx_w, y0 + 20.0, z0 + 45.0), R_nadir))
    ori_dir = proj_dir / "MMVII-PhgrProj" / "Ori" / "Init"
    mmvii_ori.write_orientation(ori_dir, mmvii_ori.MMVIIOrientation("Init", ori_dir, poses, {"Cam": cal}))
    Project(root=proj_dir, crs="EPSG:32610", images=imgs).save()

    # 3. classify_ground_points
    gc = _call_tool(srv, "classify_ground_points", {
        "project_dir": str(proj_dir), "ply_in": "site.ply", "provider": "native", "cell_size_m": 16.0, "grid_step_m": 1.0,
    })
    assert not gc["isError"], gc
    assert gc["structuredContent"]["ground_points"] > 500
    assert (gc["structuredContent"]["total_points"] - gc["structuredContent"]["ground_points"]) > 20

    # 4. build_dem (DSM + DTM)
    dsm = _call_tool(srv, "build_dem", {
        "project_dir": str(proj_dir), "ply_in": "Studio-Products/site_classified.ply",
        "label": "DSM", "resolution": 1.0, "aggregation": "max",
    })
    assert not dsm["isError"], dsm
    dsm_tif = dsm["structuredContent"]["tif_path"]
    assert Path(dsm_tif).is_file()

    dtm = _call_tool(srv, "build_dem", {
        "project_dir": str(proj_dir), "ply_in": "Studio-Products/site_classified.ply",
        "label": "DTM", "resolution": 1.0, "classes": [2], "aggregation": "mean",
    })
    assert not dtm["isError"], dtm
    assert Path(dtm["structuredContent"]["tif_path"]).is_file()

    # 5. generate_contours (GeoJSON + DXF)
    cnt = _call_tool(srv, "generate_contours", {
        "project_dir": str(proj_dir), "dem_path": dsm_tif, "interval": 1.0, "provider": "native",
    })
    assert not cnt["isError"], cnt
    assert cnt["structuredContent"]["feature_count"] > 0

    # 6. build_ortho (True-Ortho with occlusion check + color balance)
    ort = _call_tool(srv, "build_ortho", {
        "project_dir": str(proj_dir), "orientation": "Init", "dem_path": dsm_tif,
        "resolution": 0.5, "occlusion_check": True, "color_balance": True,
    })
    assert not ort["isError"], ort
    assert len(ort["structuredContent"]["products"]) >= 1
    ortho_tif = ort["structuredContent"]["products"][0]["files"]["tif"]
    assert Path(ortho_tif).is_file()

    # 7. build_mesh (textured with the orthomosaic)
    msh = _call_tool(srv, "build_mesh", {
        "project_dir": str(proj_dir), "dem_path": dsm_tif, "stride": 2, "ortho_texture": ortho_tif,
    })
    assert not msh["isError"], msh
    assert msh["structuredContent"]["vertices"] > 50
    assert Path(msh["structuredContent"]["obj_path"]).is_file()
    assert msh["structuredContent"]["mtl_path"] is not None

    # 8. manage_shapes: add polygon + polyline, list, export GeoJSON & DXF
    add_poly = _call_tool(srv, "manage_shapes", {
        "project_dir": str(proj_dir), "action": "add", "name": "Stockpile", "kind": "polygon",
        "coords": [[x0 + 20.0, y0 + 8.0], [x0 + 36.0, y0 + 8.0], [x0 + 36.0, y0 + 24.0], [x0 + 20.0, y0 + 24.0]],
    })
    assert not add_poly["isError"] and add_poly["structuredContent"]["count"] == 1

    add_line = _call_tool(srv, "manage_shapes", {
        "project_dir": str(proj_dir), "action": "add", "name": "Transect", "kind": "polyline",
        "coords": [[x0 + 4.0, y0 + 16.0], [x0 + 36.0, y0 + 16.0]],
    })
    assert not add_line["isError"] and add_line["structuredContent"]["count"] == 2

    exp_gj = _call_tool(srv, "manage_shapes", {"project_dir": str(proj_dir), "action": "export_geojson"})
    assert not exp_gj["isError"] and Path(exp_gj["structuredContent"]["exported"]).is_file()
    exp_dxf = _call_tool(srv, "manage_shapes", {"project_dir": str(proj_dir), "action": "export_dxf"})
    assert not exp_dxf["isError"] and Path(exp_dxf["structuredContent"]["exported"]).is_file()

    # 9. measure_stockpile_volume (by saved shape_name) & measure_elevation_profile (by shape_name + include_samples)
    vol = _call_tool(srv, "measure_stockpile_volume", {
        "project_dir": str(proj_dir), "dem_path": dsm_tif, "shape_name": "Stockpile", "base_mode": "best_fit_plane",
    })
    assert not vol["isError"], vol
    assert vol["structuredContent"]["cut_volume_m3"] > 50.0

    prof = _call_tool(srv, "measure_elevation_profile", {
        "project_dir": str(proj_dir), "dem_path": dsm_tif, "shape_name": "Transect",
        "n_samples": 40, "include_samples": True,
    })
    assert not prof["isError"], prof
    assert prof["structuredContent"]["length_2d_m"] == pytest.approx(32.0, abs=0.1)
    assert len(prof["structuredContent"]["elevations"]) == 40

    # Remove shape by name
    rem = _call_tool(srv, "manage_shapes", {"project_dir": str(proj_dir), "action": "remove", "name": "Transect"})
    assert not rem["isError"] and rem["structuredContent"]["removed"] is True and rem["structuredContent"]["count"] == 1

    # 10. run_batch_plan (inline steps) + generate_pdf_report
    bp = _call_tool(srv, "run_batch_plan", {
        "project_dir": str(proj_dir),
        "name": "MCP Mini Batch",
        "steps": [
            {"task": "build_contours", "params": {"dem_path": dsm_tif, "out_path": "Studio-Products/batch_cnt.dxf", "interval": 2.0, "provider": "native"}},
            {"task": "generate_report", "params": {"out_pdf": "Studio-Products/batch_report.pdf", "title": "MCP Batch PDF"}},
        ],
    })
    assert not bp["isError"], bp
    assert bp["structuredContent"]["ok"] is True
    assert (proj_dir / "Studio-Products" / "batch_cnt.dxf").is_file()
    assert (proj_dir / "Studio-Products" / "batch_report.pdf").read_bytes().startswith(b"%PDF-")

    pdf = _call_tool(srv, "generate_pdf_report", {
        "project_dir": str(proj_dir), "out_pdf": "Studio-Products/direct_report.pdf", "title": "Direct MCP PDF",
    })
    assert not pdf["isError"], pdf
    assert Path(pdf["structuredContent"]["pdf_path"]).read_bytes().startswith(b"%PDF-")

    # Error handling: missing DEM returns isError=True cleanly
    bad_vol = _call_tool(srv, "measure_stockpile_volume", {
        "project_dir": str(proj_dir), "dem_path": "nope.tif", "shape_name": "Stockpile",
    })
    assert bad_vol["isError"] is True

