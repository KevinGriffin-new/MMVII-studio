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
