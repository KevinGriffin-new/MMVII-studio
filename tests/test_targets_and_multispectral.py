"""Tests for Phase 4: coded targets, scale bars, multispectral rigid rig, and native reflectance."""
from __future__ import annotations

import json
import math
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from mmvii_studio import lens as lensmod
from mmvii_studio import markers as markmod
from mmvii_studio import mmvii_ori
from mmvii_studio import mmvii_sfm
from mmvii_studio import reflectance as reflmod
from mmvii_studio import rig as rigmod
from mmvii_studio import targets as targmod
from mmvii_studio.exif import ImageInfo


# ---------------- Helpers ----------------

def _write_fake_mmvii(tmp_path: Path, body: str = "") -> Path:
    """Create a tiny executable Python script pretending to be MMVII and logging its argv."""
    exe = tmp_path / "fake_mmvii.py"
    log = tmp_path / "mmvii_calls.jsonl"
    code = f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

args = sys.argv[1:]
with open({str(log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\\n")
{body}
print("fake MMVII ok:", " ".join(args))
"""
    exe.write_text(code, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _write_micasense_tif(
    path: Path,
    arr_u16: np.ndarray,
    *,
    band: str = "NIR",
    black_level: float = 4800.0,
    vig_center: tuple[float, float] = (32.0, 24.0),
    vig_poly: tuple[float, ...] = (-1e-3, 1e-6),
    rad_cal: tuple[float, float, float] = (0.002, 0.0, 0.0),
    irradiance: float = 0.85,
    exposure_us: float = 1000.0,
    gain: float = 2.0,
) -> Path:
    xmp = f"""<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
          xmlns:Camera="http://pix4d.com/camera/1.0/"
          xmlns:DLS="http://micasense.com/DLS/1.0/"
          xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/">
  <rdf:Description
      Camera:BandName="{band}"
      Camera:CentralWavelength="840"
      DLS:SpectralIrradiance="{irradiance}"
      drone-dji:ExposureTime="{exposure_us}"
      drone-dji:SensorGain="{gain}">
   <Camera:VignettingCenter><rdf:Seq><rdf:li>{vig_center[0]}</rdf:li><rdf:li>{vig_center[1]}</rdf:li></rdf:Seq></Camera:VignettingCenter>
   <Camera:VignettingPolynomial><rdf:Seq>{''.join(f'<rdf:li>{c}</rdf:li>' for c in vig_poly)}</rdf:Seq></Camera:VignettingPolynomial>
   <Camera:RadiometricCalibration><rdf:Seq>{''.join(f'<rdf:li>{c}</rdf:li>' for c in rad_cal)}</rdf:Seq></Camera:RadiometricCalibration>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>""".encode("utf-8")
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[700] = xmp
    ifd[50714] = int(round(black_level))
    Image.fromarray(arr_u16).save(path, tiffinfo=ifd)
    return path


# ---------------- 1. Coded Targets ----------------

def test_coded_target_cli_builders_and_validation():
    enc = targmod.TargetEncodingConfig(
        target_type="IGNDroneSym", nb_bits=12, max_nb=40, prefix="CT_",
        out_encoding="Enc.xml", out_full_spec="Spec.xml", generate_images=True, white_bg=True,
    )
    c1 = targmod.build_generate_encoding_cmd(enc)
    assert c1[:3] == ["CodedTargetGenerateEncoding", "IGNDroneSym", "12"]
    assert "MaxNb=40" in c1
    assert "Out=Enc.xml" in c1
    assert "TargetNamePrefix=CT_" in c1

    c2 = targmod.build_generate_targets_cmd(enc)
    assert c2[:2] == ["CodedTargetGenerate", "Enc.xml"]
    assert "Out=Spec.xml" in c2
    assert "PatIm=.*" in c2
    assert "WhiteBG=true" in c2

    ext = targmod.TargetExtractConfig(
        image_pattern=r".*\.tif", spec_file="Spec.xml", out_mesim_set="Targets",
        diam_min=12.0, diam_max=180.0, out_multiep_set="TP_Targets",
    )
    c3 = targmod.build_extract_circ_targets_cmd(ext)
    assert c3[:3] == ["CodedTargetCircExtract", r".*\.tif", "Spec.xml"]
    assert "DiamMin=12" in c3 and "DiamMax=180" in c3
    assert "OutObjMesInstr=Targets" in c3
    assert "OutMulTieP=TP_Targets" in c3

    with pytest.raises(ValueError):
        targmod.build_generate_encoding_cmd(targmod.TargetEncodingConfig(target_type="Bogus"))
    with pytest.raises(ValueError):
        targmod.build_extract_circ_targets_cmd(targmod.TargetExtractConfig(diam_min=50, diam_max=10))


@pytest.mark.skipif(sys.platform == "win32",
                    reason="fake MMVII is a POSIX shebang script; Windows requires a real "
                           ".exe (non-.exe launchers are rejected by design)")
def test_coded_target_end_to_end_fake_mmvii(tmp_path):
    body = """
if args and args[0] == "CodedTargetCircExtract":
    out_dir = Path("MMVII-PhgrProj/PointsMeasure/Targets")
    out_dir.mkdir(parents=True, exist_ok=True)
    xml = '''<?xml version="1.0" ?>
<Root>
  <Data>
    <SetMesIm>
      <NameIm>"IMG_0001.tif"</NameIm>
      <Measures>
        <el><Name>"CT_01"</Name><Pt>123.5 234.25</Pt><Sigma2>1 0 1</Sigma2></el>
        <el><Name>"CT_02"</Name><Pt>456.0 312.75</Pt><Sigma2>1 0 1</Sigma2></el>
      </Measures>
    </SetMesIm>
  </Data>
</Root>
'''
    (out_dir / "MesIm-IMG_0001.tif.xml").write_text(xml, encoding="utf-8")
"""
    exe = _write_fake_mmvii(tmp_path, body=body)
    proj = tmp_path / "proj"
    proj.mkdir()

    r1, r2 = targmod.generate_mmvii_targets(proj, targmod.TargetEncodingConfig(), exe=str(exe))
    assert r1.returncode == 0 and r2.returncode == 0

    res, obs = targmod.extract_mmvii_targets(
        proj, targmod.TargetExtractConfig(image_pattern=r".*\.tif", spec_file="Spec.xml"), exe=str(exe),
    )
    assert res.returncode == 0
    assert len(obs) == 2
    by_name = {o.marker: o for o in obs}
    assert by_name["CT_01"].u == pytest.approx(123.5)
    assert by_name["CT_01"].v == pytest.approx(234.25)
    assert by_name["CT_02"].image == "IMG_0001.tif"

    calls = [json.loads(line) for line in (tmp_path / "mmvii_calls.jsonl").read_text().splitlines()]
    assert [c[0] for c in calls] == [
        "CodedTargetGenerateEncoding", "CodedTargetGenerate", "CodedTargetCircExtract",
    ]


# ---------------- 2. Scale Bars & MMVII COMP3D .obs ----------------

@pytest.mark.skipif(sys.platform == "win32",
                    reason="fake MMVII is a POSIX shebang script; Windows requires a real "
                           ".exe (non-.exe launchers are rejected by design)")
def test_scalebar_store_obs_roundtrip_and_import(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    store = targmod.ScaleBarStore()
    store.add(targmod.ScaleBar("M1", "M2", 1.2500, sigma_m=0.0005))
    store.add(targmod.ScaleBar("M2", "M3", 2.0000, sigma_m=0.001, enabled=False))
    store.save(proj)

    loaded = targmod.ScaleBarStore.load(proj)
    assert len(loaded.bars) == 2
    assert loaded.bars[0].label == "M1 — M2"
    assert loaded.bars[1].enabled is False

    # COMP3D .obs enforces .obs suffix and writes code 3 for enabled bars only
    with pytest.raises(ValueError):
        targmod.write_mmvii_obs(loaded.bars, proj / "bad.txt")

    obs_path = targmod.write_mmvii_obs(loaded.bars, proj / "Studio-ScaleBars" / "test.obs")
    txt = obs_path.read_text(encoding="utf-8")
    assert txt.startswith("*")
    assert "\n3 M1 M2 1.250000 0.000500\n" in txt
    assert "M3" not in txt

    parsed = targmod.read_mmvii_obs(obs_path)
    assert len(parsed) == 1
    assert parsed[0].point_a == "M1" and parsed[0].point_b == "M2"
    assert parsed[0].distance_m == pytest.approx(1.25)
    assert parsed[0].sigma_m == pytest.approx(0.0005)

    # End-to-end ImportOBS via fake MMVII
    exe = _write_fake_mmvii(tmp_path)
    res = targmod.import_scalebars_to_mmvii(proj, loaded.bars, topo_dir="Bars1", exe=str(exe))
    assert res.returncode == 0
    calls = [json.loads(line) for line in (tmp_path / "mmvii_calls.jsonl").read_text().splitlines()]
    assert calls[-1] == ["ImportOBS", "Studio-ScaleBars/Bars1.obs", "Bars1"]


def test_scalebar_3d_triangulation_error(tmp_path):
    rot = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    cal = lensmod.Calibration("MMVII", width=1000, height=800, f=800.0)
    poses = [
        mmvii_ori.MMVIICameraPose("cam0.jpg", "C1", (-5.0, 0.0, 20.0), rot),
        mmvii_ori.MMVIICameraPose("cam1.jpg", "C1", (5.0, 0.0, 20.0), rot),
        mmvii_ori.MMVIICameraPose("cam2.jpg", "C1", (0.0, 5.0, 20.0), rot),
    ]
    ori = mmvii_ori.MMVIIOrientation("Ori", tmp_path / "Ori", poses=poses, calibrations={"C1": cal})

    # True 3D markers separated by exactly 2.500 m
    pA = np.array([-1.25, 0.0, 0.0])
    pB = np.array([+1.25, 0.0, 0.0])
    ms_store = markmod.MarkerStore()
    for p in poses:
        for name, pt in (("A", pA), ("B", pB)):
            u, v = mmvii_ori.project_world_points(p, cal, pt)
            ms_store.set_obs(markmod.MarkerObs(name, p.image, float(u), float(v), "pinned"))

    bars = [targmod.ScaleBar("A", "B", distance_m=2.497, sigma_m=0.001)]  # 3 mm shorter than true 2.500 m
    evals = targmod.evaluate_scalebars(bars, ori, ms_store)
    assert len(evals) == 1
    assert evals[0].estimated_m == pytest.approx(2.500, abs=1e-6)
    assert evals[0].error_mm == pytest.approx(+3.0, abs=1e-3)


# ---------------- 3. Multispectral Rigid Rig (BlockInstr) ----------------

@pytest.mark.skipif(sys.platform == "win32",
                    reason="fake MMVII is a POSIX shebang script; Windows requires a real "
                           ".exe (non-.exe launchers are rejected by design)")
def test_rig_cli_builders_and_extrinsics_recovery(tmp_path):
    cfg = rigmod.RigBlockConfig(
        block_dir="RigInit", block_out_dir="RigCalib", name_bloc="RedEdge5",
        pat_disk=r"IMG_.*_\d+\.tif", pat_timestamp=r"(IMG_\d+)_\d+\.tif",
        pat_sel=r"IMG_.*_\d+\.tif", ori_in="InitGlob", master_index=0,
    )
    c1 = rigmod.build_block_edit_cmd(cfg)
    assert c1[0] == "BlockInstrEdit"
    assert c1[1] == "RigInit"
    assert "Master=0" in c1 and "NameBloc=RedEdge5" in c1 and "FromScratch=true" in c1

    c2 = rigmod.build_block_init_cmd(cfg)
    assert c2 == ["BlockInstrInitCam", cfg.pat_disk, "RigInit", "InitGlob", "RigCalib", "NameBloc=RedEdge5"]

    boi = rigmod.build_boi_arg("RedEdge5", rel_sig_tr=0.5, rel_sig_rot=0.25)
    assert boi == "BOI=[[RedEdge5,0.5,0.25,1,true],[0,0]]"

    # Verify OriBundleAdj receives TopoDirIn and InInstrBlock / OutInstrBlock / BOI
    opt = mmvii_sfm.OptimizeConfig(
        image_pattern=r".*\.tif", in_ori="InitGlob", out_ori="FinalBA",
        tiep_dir="TP", topo_dir="ScaleBars",
        block_in_dir="RigCalib", block_out_dir="RigBA", block_name="RedEdge5",
    )
    ba_cmd = mmvii_sfm.build_bundle_adj_cmd(opt)
    assert "TopoDirIn=ScaleBars" in ba_cmd
    assert "InInstrBlock=RigCalib" in ba_cmd
    assert "OutInstrBlock=RigBA" in ba_cmd
    assert any(a.startswith("BOI=[[RedEdge5,") for a in ba_cmd)

    # Pure-NumPy rigid lever-arm & boresight recovery across 5 captures with varying attitudes
    t_true = np.array([0.045, -0.020, 0.005])  # 45 mm, -20 mm, +5 mm in master camera frame
    R_bore_true = _rot_xyz(0.35, -0.25, 0.50)

    poses: list[mmvii_ori.MMVIICameraPose] = []
    captures: dict[str, dict[str, ImageInfo]] = {}
    for k in range(5):
        Rm = _rot_xyz(180.0 + k * 2.0, -3.0 + k, 15.0 * k)
        Cm = np.array([500_000.0 + k * 10.0, 5_455_000.0 - k * 4.0, 50.0 + 0.5 * k])
        Cs = Cm + Rm @ t_true
        Rs = Rm @ R_bore_true
        m_name = f"IMG_{k:04d}_1.tif"
        s_name = f"IMG_{k:04d}_5.tif"
        poses.append(mmvii_ori.MMVIICameraPose(m_name, "CalB", tuple(Cm), Rm))
        poses.append(mmvii_ori.MMVIICameraPose(s_name, "CalN", tuple(Cs), Rs))
        captures[f"IMG_{k:04d}"] = {
            "Blue": ImageInfo(path=m_name, band="Blue"),
            "NIR": ImageInfo(path=s_name, band="NIR"),
        }

    ori = mmvii_ori.MMVIIOrientation("Ori", tmp_path / "Ori", poses=poses, calibrations={})
    exts = rigmod.estimate_rig_extrinsics(captures, ori, "Blue")
    assert len(exts) == 1
    ex = exts[0]
    assert ex.slave_band == "NIR" and ex.n_captures == 5
    assert np.allclose(ex.lever_arm_m, t_true, atol=1e-9)
    assert max(ex.lever_arm_std_mm) < 1e-6
    assert ex.boresight_deg == pytest.approx((0.35, -0.25, 0.50), abs=1e-4)
    assert ex.boresight_std_deg < 1e-5

    # Fake MMVII run_rig_calibration
    exe = _write_fake_mmvii(tmp_path)
    r1, r2 = rigmod.run_rig_calibration(tmp_path, cfg, exe=str(exe))
    assert r1.returncode == 0 and r2.returncode == 0


# ---------------- 4. Native Reflectance Calibration & Safe Band Math ----------------

def test_reflectance_panel_and_dls_compensation(tmp_path):
    h, w = 48, 64
    black = 4800.0
    vig_center = (32.0, 24.0)
    vig_poly = (-2.0e-3, 1.0e-6)
    vig = reflmod.vignette_map(h, w, vig_center, vig_poly)
    # Vignette inverse: physical brightness * k(r) -> sensor DN = black + (true_signal / vig)
    # Panel has uniform albedo 0.50 at irradiance 1.0
    true_panel_sig = 20000.0
    panel_dn = np.clip(np.rint(black + true_panel_sig / vig), 0, 65535).astype(np.uint16)
    panel_path = _write_micasense_tif(
        tmp_path / "panel_nir.tif", panel_dn,
        band="NIR", black_level=black, vig_center=vig_center, vig_poly=vig_poly,
        irradiance=1.0, exposure_us=1000.0, gain=2.0,
    )

    meta = reflmod.read_radiometry_meta(panel_path)
    assert meta.band == "NIR"
    assert meta.black_level == pytest.approx(4800.0)
    assert meta.vignette_center == pytest.approx((32.0, 24.0))
    assert meta.irradiance == pytest.approx(1.0)
    assert meta.exposure_s == pytest.approx(0.001)
    assert meta.gain == pytest.approx(2.0)

    cal = reflmod.calibrate_panel_factor(panel_path, known_albedo=0.50, band="NIR")
    assert cal.known_albedo == pytest.approx(0.50)

    # Field image taken under 2.0x brighter sun (irradiance=2.0) of a 0.25-albedo target:
    # Since irradiance is 2x and albedo is 0.5x, raw radiance equals the panel's radiance,
    # so DLS compensation MUST divide by 2 and recover 0.25 reflectance everywhere (including corners!).
    field_dn = np.clip(np.rint(black + true_panel_sig / vig), 0, 65535).astype(np.uint16)
    _write_micasense_tif(
        tmp_path / "field_nir.tif", field_dn,
        band="NIR", black_level=black, vig_center=vig_center, vig_poly=vig_poly,
        irradiance=2.0, exposure_us=1000.0, gain=2.0,
    )

    out_dir = tmp_path / "Studio-Reflectance" / "NIR"
    written, errs = reflmod.calibrate_band_images(tmp_path, ["field_nir.tif"], cal, out_dir, use_sun_sensor=True)
    assert not errs and len(written) == 1
    assert (out_dir / "reflectance_calibration.json").is_file()

    out_arr = np.asarray(Image.open(written[0]), dtype=np.float32) / reflmod.REFLECTANCE_U16_SCALE
    # Flat-fielded and DLS-compensated reflectance should be ~0.25 across the entire frame
    assert float(np.mean(out_arr)) == pytest.approx(0.25, abs=0.005)
    assert float(np.std(out_arr)) < 0.002


def test_band_math_engine_and_security():
    nir = np.array([[0.8, 0.0], [0.6, 0.4]], dtype=np.float32)
    red = np.array([[0.2, 0.0], [0.2, 0.4]], dtype=np.float32)
    ndvi = reflmod.evaluate_band_math(reflmod.INDEX_PRESETS["NDVI"], {"NIR": nir, "Red": red})
    assert ndvi[0, 0] == pytest.approx(0.6)
    assert math.isnan(float(ndvi[0, 1]))  # 0/0 -> NaN cleanly
    assert ndvi[1, 0] == pytest.approx(0.5)
    assert ndvi[1, 1] == pytest.approx(0.0)

    # Case-insensitive band lookup & allowed safe functions
    clipped = reflmod.evaluate_band_math("clip(sqrt(nir) - red, 0.0, 1.0)", {"NIR": nir, "Red": red})
    assert clipped.shape == nir.shape

    # Disallow unsafe syntax / code injection
    for bad in ("__import__('os').system('echo pwn')", "open('/etc/passwd')", "NIR.__class__", "[x for x in NIR]"):
        with pytest.raises(ValueError):
            reflmod.evaluate_band_math(bad, {"NIR": nir, "Red": red})


# ---------------- 5. Headless Qt Dialogs & MainWindow Wiring ----------------

def test_phase4_dialogs_and_mainwindow_wiring(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mmvii_studio.gui.main_window import MainWindow
    from mmvii_studio.gui.sfm_dialogs import OptimizeCamerasDialog
    from mmvii_studio.gui.targets_ms_dialogs import (
        CalibrateReflectanceDialog, DetectTargetsDialog,
        PrintTargetsDialog, RigCalibrationDialog, ScaleBarsDialog,
    )

    app = QApplication.instance() or QApplication([])

    # Dialog instantiation & CLI preview checks
    d_det = DetectTargetsDialog(tmp_path, r".*\.tif")
    assert "CodedTargetCircExtract" in d_det.preview.toPlainText()
    d_det.close()

    d_prt = PrintTargetsDialog()
    assert "CodedTargetGenerateEncoding" in d_prt.preview.toPlainText()
    assert "CodedTargetGenerate" in d_prt.preview.toPlainText()
    d_prt.close()

    d_sb = ScaleBarsDialog([targmod.ScaleBar("M1", "M2", 1.5, 0.001)], ["M1", "M2", "M3"])
    assert d_sb.table.rowCount() == 1
    d_sb.cmb_a.setCurrentText("M2")
    d_sb.cmb_b.setCurrentText("M3")
    d_sb._add_bar()
    assert len(d_sb.bars) == 2 and d_sb.table.rowCount() == 2
    d_sb.close()

    d_rig = RigCalibrationDialog(["InitGlob"], ["Blue", "NIR"], {}, None)
    assert "BlockInstrEdit" in d_rig.preview.toPlainText()
    assert "BlockInstrInitCam" in d_rig.preview.toPlainText()
    d_rig.close()

    d_ref = CalibrateReflectanceDialog(tmp_path, ["Red", "NIR"])
    assert d_ref.expr_edit.text() == reflmod.INDEX_PRESETS["NDVI"]
    d_ref.close()

    d_opt = OptimizeCamerasDialog(
        ["InitGlob"], ["TP"], ["GCP3D"], ["GCP2D"],
        topo_dirs=["ScaleBars"], block_dirs=["RigCalib"],
    )
    d_opt.topo_combo.setCurrentText("ScaleBars")
    d_opt.block_combo.setCurrentText("RigCalib")
    assert "TopoDirIn=ScaleBars" in d_opt.preview.toPlainText()
    assert "InInstrBlock=RigCalib" in d_opt.preview.toPlainText()
    d_opt.close()

    # MainWindow wiring + ScaleBarStore populating ReferencePane
    proj = tmp_path / "studio_proj"
    proj.mkdir()
    targmod.ScaleBarStore([targmod.ScaleBar("P1", "P2", 3.1416, 0.001)]).save(proj)

    win = MainWindow()
    for attr in ("act_detect_targets", "act_print_targets", "act_scalebars",
                 "act_rig_calib", "act_calibrate_reflectance"):
        assert hasattr(win, attr)
    win.open_project(proj)
    assert win.reference_pane.scalebars_table.rowCount() == 1
    assert win.reference_pane.scalebars_table.item(0, 0).text() == "P1 — P2"
    win.close()
    app.processEvents()
