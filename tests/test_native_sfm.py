"""Tests for native image quality, tie-point adapters, Clean Tie Points, and MMVII SfM / BA."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import stat
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from mmvii_studio import lens as lensmod
from mmvii_studio import mmvii
from mmvii_studio import mmvii_ori
from mmvii_studio import mmvii_sfm as sfm
from mmvii_studio import quality as qualmod
from mmvii_studio import tiepoints as tpmod
from mmvii_studio.gui import main_window as gui
from mmvii_studio.gui.sfm_dialogs import (AnalyzeQualityDialog, CleanTiePointsDialog,
                                          NativeAlignDialog, OptimizeCamerasDialog)
from mmvii_studio.project import Project


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# ---------------- 1. Native Image Quality ----------------

def test_image_quality_distinguishes_sharp_blurred_and_flat(tmp_path):
    rng = np.random.default_rng(42)
    # High-contrast checkerboard + fine texture
    yy, xx = np.mgrid[0:256, 0:256]
    tex = (((xx // 8 + yy // 8) % 2) * 180 + rng.integers(0, 50, size=(256, 256))).astype(np.uint8)
    sharp_img = Image.fromarray(tex, "L")
    blur_img = sharp_img.filter(ImageFilter.GaussianBlur(radius=4.0))
    flat_img = Image.new("L", (256, 256), 128)

    p_sharp = tmp_path / "sharp.png"
    p_blur = tmp_path / "blur.png"
    p_flat = tmp_path / "flat.png"
    sharp_img.save(p_sharp)
    blur_img.save(p_blur)
    flat_img.save(p_flat)

    q_sharp = qualmod.estimate_image_quality(p_sharp, "sharp.png")
    q_blur = qualmod.estimate_image_quality(p_blur, "blur.png")
    q_flat = qualmod.estimate_image_quality(p_flat, "flat.png")

    assert q_sharp.score > 0.65
    assert q_blur.score < q_sharp.score - 0.25
    assert q_flat.score == pytest.approx(0.0, abs=1e-4)

    # 16-bit TIFF support
    p16 = tmp_path / "sharp16.tif"
    Image.fromarray(tex.astype(np.uint16) * 200).save(p16)
    q16 = qualmod.estimate_image_quality(p16, "sharp16.tif")
    assert q16.score > 0.60


def test_quality_report_roundtrip_and_project_rescan_preserves_flags(tmp_path):
    Image.new("RGB", (64, 64), (100, 120, 140)).save(tmp_path / "a.png")
    results, errors = qualmod.analyze_images(tmp_path, ["a.png"])
    assert not errors and "a.png" in results
    qualmod.save_quality_report(tmp_path, results)
    loaded = qualmod.load_quality_report(tmp_path)
    assert loaded["a.png"].score == pytest.approx(results["a.png"].score)

    proj = Project.open(tmp_path)
    proj.scan_images()
    proj.images[0].quality = 0.42
    proj.images[0].enabled = False
    proj.save()

    proj2 = Project.open(tmp_path)
    assert proj2.images[0].quality == pytest.approx(0.42)
    assert proj2.images[0].enabled is False
    # Re-scanning should preserve quality & enabled flags
    proj2.scan_images()
    assert proj2.images[0].quality == pytest.approx(0.42)
    assert proj2.images[0].enabled is False


# ---------------- 2. Tie Points & Clean Tie Points ----------------

def test_nixy_and_studio_tiepoint_roundtrip(tmp_path):
    tracks = [
        tpmod.TiePointTrack(1, [("a.jpg", 10.5, 20.25), ("b.jpg", 12.0, 21.0)]),
        tpmod.TiePointTrack(2, [("a.jpg", 50.0, 60.0), ("b.jpg", 55.0, 61.0), ("c.jpg", 58.0, 62.0)]),
    ]
    tp = tpmod.TiePointSet("TestTP", tracks=tracks, provider="import_nixy")
    tpmod.save_tiepoints(tmp_path, tp)
    assert tpmod.list_tiepoint_sets(tmp_path) == ["TestTP"]

    got = tpmod.load_tiepoints(tmp_path, "TestTP")
    assert len(got.tracks) == 2
    assert got.observation_count == 5
    assert got.image_names == ["a.jpg", "b.jpg", "c.jpg"]
    assert got.tracks[1].obs[2] == ("c.jpg", pytest.approx(58.0), pytest.approx(62.0))


def test_build_tracks_merges_multi_view_and_rejects_same_image_collisions():
    kps = {
        "a.jpg": [(10.0, 10.0), (20.0, 20.0)],
        "b.jpg": [(11.0, 10.0), (21.0, 20.0)],
        "c.jpg": [(12.0, 10.0)],
    }
    pairs = [
        ("a.jpg", "b.jpg", [(0, 0), (1, 1)]),
        ("b.jpg", "c.jpg", [(0, 0)]),
        # Inconsistent edge: connects (a, 1) via (b, 1) back to a different kp in a? Make collision:
        ("a.jpg", "b.jpg", [(0, 1)]),  # merges track 0 and track 1 -> puts both a:0 and a:1 in one component
    ]
    # First test clean case (without inconsistent edge)
    clean = tpmod.build_tracks_from_pairs(pairs[:2], kps)
    assert len(clean) == 2
    lens = sorted(t.image_count for t in clean)
    assert lens == [2, 3]

    # With inconsistent collision, merged component has two keypoints in a.jpg -> rejected
    bad = tpmod.build_tracks_from_pairs(pairs, kps)
    assert bad == []


def test_available_providers_is_explicit():
    provs = {p.id: p for p in tpmod.available_providers()}
    assert "import_nixy" in provs and provs["import_nixy"].available is True
    assert {"opencv_sift", "pycolmap", "tapioca"} <= set(provs)


def _synthetic_nadir_orientation(tmp_path: Path) -> mmvii_ori.MMVIIOrientation:
    # 3 nadir cameras looking along -Z (camera +X = world +X, +Y = -Y, +Z = -Z)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    cal = lensmod.Calibration("MMVII", width=1000, height=800, f=800.0, k1=-0.02, p1=0.0005)
    poses = [
        mmvii_ori.MMVIICameraPose("cam0.jpg", "Cal1", (-20.0, 0.0, 50.0), rot),
        mmvii_ori.MMVIICameraPose("cam1.jpg", "Cal1", (0.0, 0.0, 50.0), rot),
        mmvii_ori.MMVIICameraPose("cam2.jpg", "Cal1", (20.0, 0.0, 50.0), rot),
        # Very close camera to cam1 to produce a weak-geometry narrow-baseline track
        mmvii_ori.MMVIICameraPose("cam1b.jpg", "Cal1", (0.5, 0.0, 50.0), rot),
    ]
    return mmvii_ori.MMVIIOrientation(
        name="SynthOri",
        folder=tmp_path / "MMVII-PhgrProj" / "Ori" / "SynthOri",
        poses=poses,
        calibrations={"Cal1": cal},
    )


def test_triangulate_and_clean_tiepoints_all_four_criteria(tmp_path):
    ori = _synthetic_nadir_orientation(tmp_path)
    cal = ori.calibrations["Cal1"]
    p_map = {p.image: p for p in ori.poses}

    def proj(im: str, X: np.ndarray) -> tuple[float, float]:
        u, v = mmvii_ori.project_world_points(p_map[im], cal, X)
        assert np.isfinite(u) and np.isfinite(v)
        return float(u), float(v)

    X1 = np.array([2.0, 3.0, 0.0])   # Clean 3-view track (strong geometry)
    X2 = np.array([-3.0, -2.0, 0.0])  # Outlier 3-view track (+6 px blunder in cam2)
    X3 = np.array([0.0, 5.0, 0.0])   # 2-view narrow-baseline track (cam1 & cam1b, 0.5m baseline at 50m)

    u2, v2 = proj("cam2.jpg", X2)
    tp = tpmod.TiePointSet(
        name="Raw",
        tracks=[
            tpmod.TiePointTrack(1, [(im, *proj(im, X1)) for im in ("cam0.jpg", "cam1.jpg", "cam2.jpg")]),
            tpmod.TiePointTrack(2, [
                ("cam0.jpg", *proj("cam0.jpg", X2)),
                ("cam1.jpg", *proj("cam1.jpg", X2)),
                ("cam2.jpg", u2, v2 + 6.0),
            ]),
            tpmod.TiePointTrack(3, [(im, *proj(im, X3)) for im in ("cam1.jpg", "cam1b.jpg")]),
        ],
    )

    metrics = tpmod.compute_tiepoint_metrics(tp, ori)
    m1, m2, m3 = metrics

    assert m1.triangulated and m1.reprojection_error_px < 0.02
    assert np.allclose(m1.xyz, X1, atol=1e-3)
    assert m1.image_count == 3
    assert m1.reconstruction_uncertainty < 5.0
    assert m1.max_ray_angle_deg > 35.0

    # Track 2 has large reprojection error from the 6 px blunder
    assert m2.reprojection_error_px > 2.0
    # Track 3 has narrow baseline -> huge reconstruction uncertainty & projection accuracy
    assert m3.image_count == 2
    assert m3.reconstruction_uncertainty > 50.0
    assert m3.projection_accuracy > 50.0

    # Filter with Metashape criteria -> keeps only track 1
    cleaned, summary = tpmod.filter_tiepoints(
        tp, metrics,
        max_reprojection_error_px=1.0,
        max_reconstruction_uncertainty=25.0,
        min_image_count=3,
        max_projection_accuracy=10.0,
    )
    assert [t.track_id for t in cleaned.tracks] == [1]
    assert summary.total_before == 3 and summary.kept == 1 and summary.removed == 2
    assert summary.removed_by_criterion["reprojection_error"] == 1
    assert summary.removed_by_criterion["reconstruction_uncertainty"] == 1
    assert summary.removed_by_criterion["image_count"] == 1
    assert summary.removed_by_criterion["projection_accuracy"] == 1


# ---------------- 3. MMVII SfM & OriBundleAdj Builders + Fake MMVII Runner ----------------

def test_freeze_pattern_and_control_filter():
    # Default Metashape 2.3.2 checkboxes freeze K4, b1, b2
    assert sfm.freeze_pattern(sfm.OptimizeConfig()) == "(K4|b1|b2)"
    # All free -> empty
    all_free = sfm.OptimizeConfig(fit_k4=True, fit_b1=True, fit_b2=True)
    assert sfm.freeze_pattern(all_free) == ""
    # All frozen -> ".*"
    all_frozen = sfm.OptimizeConfig(**{attr: False for attr, _, _ in sfm.CALIB_PARAMS})
    assert sfm.freeze_pattern(all_frozen) == ".*"
    # Single frozen -> bare name
    only_f = sfm.OptimizeConfig(fit_f=False, fit_k4=True, fit_b1=True, fit_b2=True)
    assert sfm.freeze_pattern(only_f) == "F"

    assert sfm.control_gcp_filter(["GCP_1", "GCP.2"]) == r"^(GCP_1|GCP\.2)$"
    assert sfm.control_gcp_filter(["P1"]) == "^P1$"
    assert sfm.control_gcp_filter([]) == ""


def test_align_and_bundle_adj_command_builders():
    acfg = sfm.AlignConfig(
        image_pattern=r".*\.JPG$", tiep_dir="StudioTP",
        calib_out="Cal0", rel_out="Rel0", ori_out="Glob0",
        run_gcp_abs_ori=True, gcp2d_dir="Mes1", gcp3d_dir="Ctrl1",
    )
    steps = sfm.build_align_steps(acfg)
    cmds = [s.args[0] for s in steps]
    assert cmds == [
        "OriCreateCalib",
        "OriPoseSelecAllPAir",
        "OriPoseEstimRelAllPairs",
        "OriPoseEstimRelAllTriplets",
        "OriPoseEstimGlobHierarchical",
        "GCPAbsOri",
    ]
    assert "InMulTieP=StudioTP" in steps[1].args
    assert steps[-1].args == ("GCPAbsOri", r".*\.JPG$", "Glob0", "Mes1", "Ctrl1", "Glob0_GCP")

    ocfg = sfm.OptimizeConfig(
        image_pattern=r".*\.JPG$", in_ori="Glob0", out_ori="Opt0",
        tiep_dir="StudioTP", tiep_sigma=0.8, tiep_threshold=4.0,
        gcp3d_dir="Ctrl1", gcp3d_sigma=0.02, gcp2d_dir="Mes1", gcp2d_sigma=0.5,
        gcp_filter="^(G1|G2)$", create_rtl=True, rtl_name="RTL0", nb_iter=12, lvm=0.001,
    )
    osteps = sfm.build_optimize_steps(ocfg)
    assert [s.args[0] for s in osteps] == ["SysCoCreateRTL", "OriBundleAdj"]
    ba = osteps[1].args
    assert ba[:4] == ("OriBundleAdj", r".*\.JPG$", "Glob0", "Opt0")
    assert "TPDir=StudioTP" in ba
    assert "TiePWeight=[0.8,-1,4,1]" in ba
    assert "GCP3D=[Ctrl1,0.02]" in ba
    assert "GCP2D=[Mes1,0.5]" in ba
    assert "GCPFilter=^(G1|G2)$" in ba
    assert "PPFzCal=(K4|b1|b2)" in ba
    assert "NbIter=12" in ba and "LVM=0.001" in ba


def _make_fake_mmvii(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mmvii.py"
    script.write_text(
        f"""#!{sys.executable}
import json, sys
from pathlib import Path

args = sys.argv[1:]
log = Path.cwd() / "calls.jsonl"
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\\n")
print("FAKE_MMVII:", " ".join(args), flush=True)

# When OriPoseEstimGlobHierarchical or OriBundleAdj runs, write a valid MMVII Ori output
if args and args[0] in ("OriPoseEstimGlobHierarchical", "OriBundleAdj"):
    out_ori = args[4] if args[0] == "OriPoseEstimGlobHierarchical" else args[3]
    ori_dir = Path.cwd() / "MMVII-PhgrProj" / "Ori" / out_ori
    ori_dir.mkdir(parents=True, exist_ok=True)
    (ori_dir / "Calib-PerspCentral-Cal1.xml").write_text(
        '<?xml version="1.0"?><Root><Data><InternalCalibration>'
        '<Name>"Cal1"</Name><PixelFrame><NbPix>1000 800</NbPix></PixelFrame>'
        '<PerfectProj><F>800</F><PP>500 400</PP></PerfectProj>'
        '</InternalCalibration></Data></Root>', encoding="utf-8")
    (ori_dir / "Ori-PerspCentral-cam0.jpg.xml").write_text(
        '<?xml version="1.0"?><Root><Data><CameraPose>'
        '<NameImage>"cam0.jpg"</NameImage><NameInternalCalib>"Cal1"</NameInternalCalib>'
        '<Center>10 20 50</Center>'
        '<RotMatrix><AxeI>1 0 0</AxeI><AxeJ>0 -1 0</AxeJ><AxeK>0 0 -1</AxeK></RotMatrix>'
        '</CameraPose></Data></Root>', encoding="utf-8")
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


@pytest.mark.skipif(sys.platform == "win32",
                    reason="fake MMVII is a POSIX shebang script; Windows requires a real "
                           ".exe (non-.exe launchers are rejected by design)")
def test_run_align_and_optimize_with_fake_mmvii_and_cancellation(tmp_path):
    fake = _make_fake_mmvii(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()

    # 1. Full alignment run
    logs: list[str] = []
    res = sfm.run_align_pipeline(
        proj,
        sfm.AlignConfig(image_pattern=r".*\.jpg$", tiep_dir="TP1", ori_out="Glob1"),
        exe=str(fake),
        on_log=logs.append,
    )
    assert len(res.steps) == 5
    assert res.final_ori_name == "Glob1"
    assert res.orientation is not None and len(res.orientation.poses) == 1
    assert any("OriPoseEstimGlobHierarchical" in chunk for chunk in logs)

    # 2. Optimize Cameras run
    opt = sfm.run_optimize_cameras(
        proj,
        sfm.OptimizeConfig(image_pattern=r".*\.jpg$", in_ori="Glob1", out_ori="Opt1", tiep_dir="TP1"),
        exe=str(fake),
    )
    assert len(opt.steps) == 1
    assert opt.orientation is not None and opt.orientation.name == "Opt1"

    # 3. Pre-cancelled event aborts immediately without running MMVII
    ev = threading.Event()
    ev.set()
    with pytest.raises(mmvii.MMVIICancelled):
        sfm.run_optimize_cameras(
            proj,
            sfm.OptimizeConfig(in_ori="Glob1", out_ori="OptCancelled"),
            exe=str(fake),
            cancel=ev,
        )


# ---------------- 4. Headless Qt Dialogs & MainWindow Integration ----------------

def test_sfm_dialogs_and_main_window_wiring(app, tmp_path, monkeypatch):
    # Create synthetic project with 2 images, 1 MMVII orientation, 1 Studio tie-point set, 2 GCPs
    Image.new("RGB", (128, 128), (110, 130, 150)).save(tmp_path / "cam0.jpg")
    Image.new("RGB", (128, 128), (120, 140, 160)).save(tmp_path / "cam1.jpg")
    ori = _synthetic_nadir_orientation(tmp_path)
    mmvii_ori.write_orientation(ori.folder, ori)
    tp = tpmod.TiePointSet("TP1", tracks=[
        tpmod.TiePointTrack(1, [("cam0.jpg", 500.0, 400.0), ("cam1.jpg", 300.0, 400.0), ("cam2.jpg", 100.0, 400.0)])
    ])
    tpmod.save_tiepoints(tmp_path, tp)

    # 1. AnalyzeQualityDialog
    q_res, _ = qualmod.analyze_images(tmp_path, ["cam0.jpg", "cam1.jpg"])
    qd = AnalyzeQualityDialog(q_res)
    assert qd.table.rowCount() == 2
    assert qd.threshold() == pytest.approx(0.50)
    qd.close()

    # 2. CleanTiePointsDialog
    cd = CleanTiePointsDialog(tp, ori)
    assert "Preview:" in cd.preview_label.text()
    cd.close()

    # 3. NativeAlignDialog
    ad = NativeAlignDialog(tmp_path, r".*\.jpg$", ["TP_MMVII"], ["TP1"], ["Ctrl"], ["Mes1"])
    assert "OriPoseEstimGlobHierarchical" in ad.preview.toPlainText()
    assert "NbMinHom" not in ad.preview.toPlainText()
    ad.min_pair_points.setValue(14)
    assert ad.align_config().min_pair_points == 14
    assert ad.preview.toPlainText().count("NbMinTieP=14") == 1
    assert ad.preview.toPlainText().count("NbMinHom=14") == 1
    ad.min_pair_points.setValue(0)
    assert "NbMinHom" not in ad.preview.toPlainText()
    assert "NbMinTieP" not in ad.preview.toPlainText()
    ad.close()

    # 4. OptimizeCamerasDialog with Control vs Check markers
    od = OptimizeCamerasDialog(
        ["SynthOri"], ["TP_MMVII"], ["Ctrl"], ["Mes1"],
        active_ori="SynthOri", control_names=["G1", "G2"], check_names=["G3"],
    )
    cfg = od.optimize_config()
    assert cfg.gcp_filter == "^(G1|G2)$"
    assert "PPFzCal=(K4|b1|b2)" in od.preview.toPlainText()
    od.param_boxes["fit_k4"].setChecked(True)
    assert "PPFzCal=(b1|b2)" in od.preview.toPlainText()
    od.close()

    # 5. MainWindow integration
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(gui, "QSettings", lambda *a: store)
    win = gui.MainWindow()
    try:
        win.open_project(tmp_path)
        assert win.act_analyze_quality.isEnabled()
        assert win.act_native_align.isEnabled()
        assert win.act_import_tiepoints.isEnabled()
        assert win.act_clean_tiepoints.isEnabled()
        assert win.act_optimize_cameras.isEnabled()
        headers = [win.images_table.horizontalHeaderItem(c).text() for c in range(win.images_table.columnCount())]
        assert "Quality" in headers and "Enabled" in headers
    finally:
        win.close()
        app.processEvents()


def test_minimum_pair_points_and_subcommand_diagnostics():
    for invalid in (0, -1, True, 1.5, "14", 2**31):
        with pytest.raises(ValueError, match="min_pair_points"):
            sfm.build_align_steps(sfm.AlignConfig(min_pair_points=invalid))
    steps = sfm.build_align_steps(sfm.AlignConfig(min_pair_points=14))
    assert [s.stage for s in steps if "NbMinTieP=14" in s.args] == ["ori-select-pairs"]
    assert [s.stage for s in steps if "NbMinHom=14" in s.args] == ["ori-rel-pairs"]
    cmd = ["MMVII", "OriPoseEstimRelAllPairs", "Rel", "Init"]
    output = ("Unhandled error in Eigen operation\n"
              "Mes=[Syscall for [/path/MMVII OriPoseEstimRelPairsOf1Im img.JPG Rel Init]]")
    error = mmvii.MMVIIError(cmd, output, returncode=-6)
    assert "Failed subcommand: OriPoseEstimRelPairsOf1Im img.JPG" in str(error)
    assert error.output == output and error.returncode == -6 and error.cmd == cmd
    assert "Failed subcommand" not in str(mmvii.MMVIIError(cmd, "no detail"))


def test_vectorized_ratio_matcher_matches_bfmatcher_and_parallel_determinism(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import time

    # 1. Vectorized SGEMM squared-L2 ratio test matches BFMatcher.knnMatch(k=2) set exactly
    rng = np.random.default_rng(49)
    da = rng.uniform(0.0, 255.0, (800, 128)).astype(np.float32)
    db = rng.uniform(0.0, 255.0, (800, 128)).astype(np.float32)
    db[:220] = da[:220] + rng.normal(0.0, 4.0, (220, 128)).astype(np.float32)
    na = np.einsum("ij,ij->i", da, da)
    nb = np.einsum("ij,ij->i", db, db)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(da, db, k=2)
    bf_set = {(p[0].queryIdx, p[0].trainIdx) for p in raw if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
    qi, ti = tpmod._match_descriptors_ratio(da, na, db, nb, 0.75, 4000, 8)
    assert set(zip(qi.tolist(), ti.tolist())) == bf_set
    qi_c, ti_c = tpmod._match_descriptors_ratio(da, na, db, nb, 0.75, 4000, 8, chunk_rows=128)
    assert set(zip(qi_c.tolist(), ti_c.tolist())) == bf_set

    # 2. Serial (workers=1) and parallel (workers=2) runs produce identical pairs & tracks
    canvas = np.zeros((700, 1300), dtype=np.float32)
    for sc in (8, 24, 64):
        low = rng.normal(0.0, 45.0, (700 // sc, 1300 // sc)).astype(np.float32)
        canvas += cv2.resize(low, (1300, 700), interpolation=cv2.INTER_LINEAR)
    for _ in range(900):
        cv2.circle(
            canvas,
            (int(rng.integers(10, 1290)), int(rng.integers(10, 690))),
            int(rng.integers(3, 9)),
            float(rng.choice([-110.0, 110.0])),
            -1,
        )
    mosaic = np.clip(128.0 + canvas, 0.0, 255.0).astype(np.uint8)
    names = []
    for i in range(4):
        fn = f"cam_{i:02d}.jpg"
        cv2.imwrite(str(tmp_path / fn), mosaic[50:650, i * 140:i * 140 + 700])
        names.append(fn)

    serial = tpmod.match_photos_opencv(tmp_path, names, options=tpmod.MatchOptions(keypoint_limit=1500, workers=1))
    parallel_a = tpmod.match_photos_opencv(tmp_path, names, options=tpmod.MatchOptions(keypoint_limit=1500, workers=2))
    parallel_b = tpmod.match_photos_opencv(tmp_path, names, options=tpmod.MatchOptions(keypoint_limit=1500, workers=2))

    assert len(serial.tracks) > 30
    assert parallel_a.metadata["workers_used"] == 2
    assert serial.metadata["verified_pairs"] == parallel_a.metadata["verified_pairs"]
    assert [(t.track_id, t.obs) for t in serial.tracks] == [(t.track_id, t.obs) for t in parallel_a.tracks]
    assert [(t.track_id, t.obs) for t in parallel_a.tracks] == [(t.track_id, t.obs) for t in parallel_b.tracks]

    # Also verify JPEG downscale=2 reduced-scale decode keeps serial == parallel determinism
    ds_s = tpmod.match_photos_opencv(tmp_path, names, options=tpmod.MatchOptions(downscale=2, keypoint_limit=1200, workers=1))
    ds_p = tpmod.match_photos_opencv(tmp_path, names, options=tpmod.MatchOptions(downscale=2, keypoint_limit=1200, workers=2))
    assert len(ds_s.tracks) > 10
    assert [(t.track_id, t.obs) for t in ds_s.tracks] == [(t.track_id, t.obs) for t in ds_p.tracks]

    # 3. Cancellation stops the spawned pool promptly (<1 s after signal)
    ev = threading.Event()
    def _signal():
        time.sleep(0.1)
        ev.set()
    threading.Thread(target=_signal, daemon=True).start()
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="cancelled"):
        tpmod.match_photos_opencv(tmp_path, names, options=tpmod.MatchOptions(keypoint_limit=2000, workers=2), cancel=ev)
    assert time.perf_counter() - t0 - 0.1 < 1.0

