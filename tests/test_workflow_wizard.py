"""Tests for the Import & Workflow Wizard (wizard.py, CLI --wizard, MCP suggest_workflow, GUI dialog)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmvii_studio import __main__ as studio_main
from mmvii_studio import demo, mcp_server, wizard
from mmvii_studio.exif import ImageInfo
from mmvii_studio.project import LOCAL_CRS_TOKEN, Project


def _save_rgb(path: Path, w: int = 80, h: int = 60, color=(120, 140, 110)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((h, w, 3), color, dtype=np.uint8), "RGB").save(path)


def test_wizard_detects_both_bundled_demo_datasets(tmp_path: Path):
    # 1. Drone multispectral demo -> multispectral_drone + EPSG:32610
    d_ms = tmp_path / "demo_ms"
    demo.generate_drone_multispectral_demo(d_ms)
    rec_ms = wizard.classify_project_folder(d_ms)
    assert rec_ms.workflow_id == "multispectral_drone"
    assert rec_ms.confidence == "high"
    assert rec_ms.recommended_crs == "EPSG:32610"
    assert any("spectral band" in s.lower() for s in rec_ms.signals)

    # 2. Close-range no-GPS demo -> close_range_metrology + LOCAL
    d_cr = tmp_path / "demo_cr"
    demo.generate_close_range_nogps_demo(d_cr)
    rec_cr = wizard.classify_project_folder(d_cr)
    assert rec_cr.workflow_id == "close_range_metrology"
    assert rec_cr.recommended_crs == LOCAL_CRS_TOKEN
    assert any("no gps" in s.lower() for s in rec_cr.signals)


def test_wizard_detects_all_agisoft_dataset_profiles(tmp_path: Path):
    # Aerial PPK (GPS + DJI MRK + RINEX)
    p_ppk = tmp_path / "flight_ppk"
    p_ppk.mkdir()
    _save_rgb(p_ppk / "DJI_0001.jpg")
    (p_ppk / "100_0001_Timestamp.MRK").write_text("1 100.0 [2300]\n", encoding="utf-8")
    (p_ppk / "base.obs").write_text("RINEX\n", encoding="utf-8")
    Project(root=p_ppk, images=[ImageInfo(path="DJI_0001.jpg", width=80, height=60, lon=-123.0, lat=49.25, alt=120.0)]).save()
    r_ppk = wizard.classify_project_folder(p_ppk)
    assert r_ppk.workflow_id == "aerial_ppk"
    assert r_ppk.recommended_crs == "EPSG:32610"

    # Aerial Mapping with Camera Reference CSV
    p_air = tmp_path / "aerial_gcp"
    p_air.mkdir()
    _save_rgb(p_air / "IMG_01.jpg")
    (p_air / "cameras.csv").write_text("name,x,y,z\nIMG_01.jpg,-123.0,49.25,100.0\n", encoding="utf-8")
    Project(root=p_air, images=[ImageInfo(path="IMG_01.jpg", width=80, height=60, lon=-123.0, lat=49.25, alt=100.0)]).save()
    r_air = wizard.classify_project_folder(p_air)
    assert r_air.workflow_id == "aerial_mapping"
    assert any("Camera Reference CSV" in st.title for st in r_air.steps)

    # Turntable with background shot (Witcher-style)
    p_turn = tmp_path / "witcher_turntable"
    _save_rgb(p_turn / "bg_empty.jpg")
    _save_rgb(p_turn / "shot_001.jpg")
    _save_rgb(p_turn / "shot_002.jpg")
    r_turn = wizard.classify_project_folder(p_turn)
    assert r_turn.workflow_id == "turntable_masks"
    assert r_turn.recommended_crs == LOCAL_CRS_TOKEN
    assert "bg_empty.jpg" in r_turn.scan.background_candidates

    # Building Facade (folder name hint + no GPS)
    p_fac = tmp_path / "historic_building_facade"
    _save_rgb(p_fac / "wall_01.jpg")
    _save_rgb(p_fac / "wall_02.jpg")
    r_fac = wizard.classify_project_folder(p_fac)
    assert r_fac.workflow_id == "building_facade"
    assert any("planar" in st.title.lower() for st in r_fac.steps)

    # Spherical 360° equirectangular panoramas (2:1 ratio)
    p_sph = tmp_path / "interior_panos"
    _save_rgb(p_sph / "pano_01.jpg", w=200, h=100)
    _save_rgb(p_sph / "pano_02.jpg", w=200, h=100)
    r_sph = wizard.classify_project_folder(p_sph)
    assert r_sph.workflow_id == "spherical_panorama"
    assert r_sph.scan.equirectangular_count == 2

    # Terrestrial LiDAR (.e57)
    p_tls = tmp_path / "tls_site"
    p_tls.mkdir()
    (p_tls / "station_01.e57").write_bytes(b"ASTM-E57")
    r_tls = wizard.classify_project_folder(p_tls)
    assert r_tls.workflow_id == "terrestrial_lidar"

    # Aerial LiDAR (.las/.laz)
    p_als = tmp_path / "als_site"
    p_als.mkdir()
    (p_als / "block01.laz").write_bytes(b"LASF")
    r_als = wizard.classify_project_folder(p_als)
    assert r_als.workflow_id == "aerial_lidar"

    # RGB-D depth images
    p_rgbd = tmp_path / "ipad_scan"
    _save_rgb(p_rgbd / "frame_001.jpg")
    _save_rgb(p_rgbd / "frame_001_depth.png")
    r_rgbd = wizard.classify_project_folder(p_rgbd)
    assert r_rgbd.workflow_id == "rgbd_depth"


def test_wizard_override_apply_cli_and_mcp(tmp_path: Path, capsys):
    proj_dir = tmp_path / "raw_shoot"
    _save_rgb(proj_dir / "IMG_01.jpg")
    _save_rgb(proj_dir / "IMG_02.jpg")

    # CLI --wizard (plain text + JSON)
    rc_txt = studio_main.main(["--wizard", str(proj_dir)])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "MMVII Studio Import Wizard" in out_txt
    assert "local_object" in out_txt

    rc_json = studio_main.main(["--wizard", str(proj_dir), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["workflow_id"] == "local_object"
    assert payload["recommended_crs"] == LOCAL_CRS_TOKEN

    # MCP suggest_workflow with workflow_override + apply_setup
    srv = mcp_server.MCPServer()
    resp = srv.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {
            "name": "suggest_workflow",
            "arguments": {
                "project_dir": str(proj_dir),
                "workflow_override": "building_facade",
                "apply_setup": True,
                "save_batch_plan": True,
            },
        },
    })["result"]
    assert not resp["isError"], resp
    sc = resp["structuredContent"]
    assert sc["workflow_id"] == "building_facade"
    assert sc["confidence"] == "user-selected"
    assert (proj_dir / "studio.json").is_file()
    assert (proj_dir / "batch_plan.json").is_file()
    assert Project.open(proj_dir).crs == LOCAL_CRS_TOKEN


def test_wizard_dialog_headless(tmp_path: Path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.wizard_dialog import ImportWorkflowWizardDialog

    _ = QApplication.instance() or QApplication([])
    proj_dir = tmp_path / "turntable_gui"
    _save_rgb(proj_dir / "background.jpg")
    _save_rgb(proj_dir / "item_01.jpg")

    dlg = ImportWorkflowWizardDialog(initial_folder=proj_dir)
    rec = dlg.recommendation()
    assert rec is not None
    assert rec.workflow_id == "turntable_masks"
    assert dlg.steps_list.count() >= 3
    assert "arbitrary units" in dlg.summary_lbl.text()
    dlg.workflow_combo.setCurrentIndex(dlg.workflow_combo.findData("local_object"))
    assert dlg.recommendation().workflow_id == "local_object"
    assert "park bench" in dlg.summary_lbl.text()

    # User overrides workflow to building_facade -> steps & recommendation update live
    idx = dlg.workflow_combo.findData("building_facade")
    assert idx >= 0
    dlg.workflow_combo.setCurrentIndex(idx)
    rec2 = dlg.recommendation()
    assert rec2 is not None and rec2.workflow_id == "building_facade"
    dlg.close()


def test_walkaround_phone_gps_does_not_imply_flight_or_scale(tmp_path):
    root = tmp_path / "bench"
    root.mkdir()
    images = [ImageInfo(path=f"{i}.jpg", width=600, height=800, make="Apple",
                        model="iPhone", lon=-123., lat=49.) for i in range(15)]
    Project(root=root, images=images).save()
    rec = wizard.classify_project_folder(root)
    assert rec.workflow_id == "local_object"
    assert rec.confidence == "low"
    assert rec.recommended_crs == LOCAL_CRS_TOKEN
    assert "arbitrary units" in wizard.format_recommendation_text(rec)
    assert wizard.apply_wizard_setup(root, rec).images[0].lon == -123.
    assert wizard.build_recommendation_for_workflow("aerial_mapping", rec.scan).recommended_crs == "EPSG:32610"


def test_turntable_with_phone_gps_and_no_blank_frame(tmp_path):
    root = tmp_path / "record_player"
    root.mkdir()
    Project(root=root, images=[ImageInfo(path="a.jpg", lon=-123., lat=49.)]).save()
    rec = wizard.classify_project_folder(root)
    assert rec.workflow_id == "turntable_masks"
    assert rec.recommended_crs == LOCAL_CRS_TOKEN
    assert any("No blank frame" in n for n in rec.notes)


@pytest.mark.parametrize("model,alt", [("Mavic 3", None), ("FC3170", 60.)])
def test_flight_evidence_preserves_aerial_mapping(tmp_path, model, alt):
    Project(root=tmp_path, images=[ImageInfo(path="a.jpg", model=model,
            lon=-123., lat=49., rel_alt=alt)]).save()
    rec = wizard.classify_project_folder(tmp_path)
    assert rec.workflow_id == "aerial_mapping"
    assert rec.recommended_crs == "EPSG:32610"


@pytest.mark.parametrize("workflow", ["local_object", "turntable_masks", "close_range_metrology"])
def test_preserve_control_frame_and_project_override(tmp_path, workflow):
    scan = wizard.FolderScanSummary(str(tmp_path), gcp_crs="EPSG:26910", has_control_files=True)
    rec = wizard.build_recommendation_for_workflow(workflow, scan)
    assert rec.recommended_crs == "EPSG:26910"
    assert "Verify" in rec.scale_guidance
    scan.existing_crs = "EPSG:3005"
    assert wizard.build_recommendation_for_workflow(workflow, scan).recommended_crs == "EPSG:3005"


@pytest.mark.parametrize("sibling", [False, True])
def test_geoscan_camera_table(tmp_path, sibling):
    from mmvii_studio import camera_ref

    root = tmp_path / "Images" if sibling else tmp_path
    for name in ("a.JPG", "b.JPG"):
        _save_rgb(root / name)
    table = (tmp_path / "Metadata" if sibling else root) / "Cameras_WGS84.txt"
    table.parent.mkdir(exist_ok=True)
    header = ("# file\t WGS84_lat\t WGS84_lon\t WGS84_H\t roll\t pitch\t yaw\t time\t"
              "Std Dev n (m)\tStd Dev e (m)\tStd Dev u (m)\tStd Dev Hz (m)\n")
    row = "{}.JPG\t59.84\t31.46\t225\t1\t2\t-179\t12:00\t.01\t.02\t.03\t.04\n"
    table.write_text(header + row.format("other") + row.format("a"))
    assert wizard.classify_project_folder(root).workflow_id == "local_object"
    table.write_text(header + row.format("a") + row.format("b"))
    refs, warnings = camera_ref.read_camera_csv(table)
    assert not warnings and len(refs) == 2
    r = refs[0]
    assert (r.x, r.y, r.z, r.roll, r.pitch, r.yaw) == (31.46, 59.84, 225, 1, 2, -179)
    assert (r.sigma_xy, r.sigma_z) == (.04, .03)
    rec = wizard.classify_project_folder(root)
    assert rec.workflow_id == "aerial_mapping"
    assert rec.recommended_crs == "EPSG:32636"
    assert rec.scan.reference_count == 2 and rec.scan.gps_count == 0
    project = Project.open(root)
    project.crs = LOCAL_CRS_TOKEN
    project.save()
    assert wizard.classify_project_folder(root).recommended_crs == LOCAL_CRS_TOKEN
