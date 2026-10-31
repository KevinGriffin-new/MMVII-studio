import ast
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from pyproj import CRS

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402

from mmvii_studio import compare as cmpmod
from mmvii_studio import metashape as ms

FAKE = [sys.executable, str(Path(__file__).with_name("fake_metashape.py"))]

# From MMVII-TestDir/Input/Saisies-MMV1/MMVII-PhgrProj/Ori/toto (micmac-V2/MMVII)
MMVII_ORI = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<Root>
   <Type>"MMVII_Serialization"</Type>
   <Version>"0.0.0"</Version>
   <Data>
      <CameraPose>
         <NameImage>"{name}"</NameImage>
         <NameInternalCalib>"Calib-PerspCentral-Foc-28000_Cam-PENTAX_K5"</NameInternalCalib>
         <Center>{x!r} {y!r} {z!r}</Center>
         <RotMatrix>
            <AxeI>-0.162381354909888 0.038317790121003 0.985983794257224</AxeI>
            <AxeJ>0.097033570441216 0.995022468273721 -0.022688627942267</AxeJ>
            <AxeK>-0.981945406723336 0.091989317807644 -0.165291208550926</AxeK>
         </RotMatrix>
      </CameraPose>
   </Data>
</Root>
"""


def test_align_settings_follow_the_book():
    j = ms.AlignSettings().to_job()
    assert j["downscale"] == 0  # Highest
    assert (j["keypoint_limit"], j["tiepoint_limit"]) == (40000, 4000)
    assert not j["generic_preselection"] and j["reference_preselection"]
    assert not j["guided_matching"] and not j["adaptive_fitting"]
    assert j["min_quality"] == 0.6 and j["optimize"]


def test_metashape_crs():
    assert ms.metashape_crs(CRS.from_epsg(6653)) == "EPSG::6653"
    assert ms.metashape_crs(CRS.from_proj4("+proj=tmerc +lon_0=-123 +ellps=GRS80")).startswith(("PROJCRS", "PROJCS"))


def test_align_runs_job_and_reads_cameras(tmp_path):
    lines = []
    res = ms.align(tmp_path, ["a/IMG_1.tif", "a/IMG_2.tif", "a/IMG_3.tif"], CRS.from_epsg(32610),
                   tmp_path / "out", exe=FAKE, on_log=lines.append)
    assert lines == ["fake Metashape, 3 images"]
    assert res.info["crs"] == "EPSG::32610" and res.info["settings"]["keypoint_limit"] == 40000
    assert [c.path for c in res.cameras] == ["a/IMG_1.tif", "a/IMG_2.tif", "a/IMG_3.tif"]
    c0, c1 = res.cameras[:2]
    assert not c0.aligned and c0.est is None and c0.gps_error is None
    assert c1.aligned and c1.est == (101.0, 200.0, 50.5) and c1.ypr == (1.0, 2.0, 3.0)
    assert c1.gps_error == pytest.approx(0.5)
    assert res.n_aligned == 2
    assert ms.has_result(tmp_path / "out")


def test_camera_rotation_read_and_old_results(tmp_path):
    """cameras.csv with the r11..r33 columns gives a rotation; older files without them give None."""
    row = ["IMG", "a/IMG.jpg", "1", "1", "0.8", "", "", "", "1.0", "2.0", "3.0", "", "", "",
           "0", "1", "0", "1", "0", "0", "0", "0", "-1"]
    (tmp_path / "cameras.csv").write_text(",".join(ms.CAMERA_COLUMNS) + "\n" + ",".join(row) + "\n")
    cam, = ms.read_cameras_csv(tmp_path / "cameras.csv")
    assert cam.rot == (0, 1, 0, 1, 0, 0, 0, 0, -1) and cam.est == (1.0, 2.0, 3.0)
    res = ms.align(tmp_path, ["a.jpg"], CRS.from_epsg(32610), tmp_path / "out", exe=FAKE)  # old columns
    assert all(c.rot is None for c in res.cameras)


def test_frusta_geometry():
    from mmvii_studio.gui.scene_view import SceneCamera, frusta, frustum_depth
    # camera at the origin looking down -z (nadir), image x = east, image y (down) = south
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    mesh = frusta([SceneCamera("a", (0, 0, 0), R), SceneCamera("b", (5, 0, 0), None)], (400, 300, 200), 2.0)
    pts = np.asarray(mesh.points)
    assert len(pts) == 6  # the camera without rotation draws no frustum
    assert np.allclose(pts[0], 0)
    assert np.allclose(pts[1], [-2, 1.5, -2]) and np.allclose(pts[3], [2, -1.5, -2])  # corners 2 m below
    assert np.allclose(pts[5], [0, 2.25, -2])  # top-edge mark is on the image's top side: north
    assert frustum_depth(np.array([[0, 0, 0], [4, 0, 0], [0, 6, 0]], float)) == pytest.approx(2.0)


def test_scale_bar_parse():
    assert ms.ScaleBar.parse("1 2 3.672") == ms.ScaleBar("target 1", "target 2", 3.672, 0.001)
    assert ms.ScaleBar.parse("target 1, target 3, 1.878, 0.002") == ms.ScaleBar("target 1", "target 3", 1.878, 0.002)
    with pytest.raises(ValueError):
        ms.ScaleBar.parse("1 2")


def test_align_with_targets_and_scale_bars(tmp_path):
    s = ms.AlignSettings(detect_targets="auto")
    bars = [ms.ScaleBar.parse("1 2 3.672"), ms.ScaleBar.parse("1 3 1.878")]
    res = ms.align(tmp_path, ["a.jpg", "b.jpg"], CRS.from_epsg(32610), tmp_path / "out", settings=s,
                   scalebars=bars, exe=FAKE)
    assert res.info["settings"]["detect_targets"] == "auto"
    assert [(m.label, m.n_projections, m.error_px) for m in res.markers] == [("target 1", 12, 0.31), ("target 2", 9, 0.42)]
    assert res.markers[1].position == (3.6725, 0.0, 0.0)
    assert [b.label for b in res.scalebars] == ["target 1_target 2", "target 1_target 3"]
    assert res.scalebars[0].error == pytest.approx(0.0005)


def test_scale_bars_need_targets(tmp_path):
    with pytest.raises(ValueError, match="detect_targets"):
        ms.align(tmp_path, ["a.jpg"], CRS.from_epsg(32610), tmp_path / "out",
                 scalebars=[ms.ScaleBar.parse("1 2 3.672")], exe=FAKE)


@pytest.mark.parametrize("mode, message", [("fail", "no licence"), ("crash", "without writing result.json")])
def test_align_failures_raise_with_log(tmp_path, mode, message):
    with pytest.raises(ms.MetashapeError, match=message) as e:
        ms.align(tmp_path, ["x.jpg"], CRS.from_epsg(32610), tmp_path / "out", label=mode, exe=FAKE)
    assert "fake Metashape" in e.value.log


def test_stale_result_is_not_reused(tmp_path):
    ms.align(tmp_path, ["x.jpg"], CRS.from_epsg(32610), tmp_path / "out", exe=FAKE)
    with pytest.raises(ms.MetashapeError):
        ms.align(tmp_path, ["x.jpg"], CRS.from_epsg(32610), tmp_path / "out", label="crash", exe=FAKE)


def test_script_that_never_starts_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "START_TIMEOUT", 1)
    with pytest.raises(ms.MetashapeError, match="did not start"):
        ms.align(tmp_path, ["x.jpg"], CRS.from_epsg(32610), tmp_path / "out", label="hang", exe=FAKE)


@pytest.mark.skipif(os.name != "nt", reason="MAX_PATH is a Windows limit")
def test_long_paths_are_refused(tmp_path):
    deep = tmp_path / ("d" * 120) / ("e" * 120)
    with pytest.raises(ms.MetashapeError, match="Path too long"):
        ms.align(deep, ["x.jpg"], CRS.from_epsg(32610), deep / "out", exe=FAKE)


def test_align_script_is_python39():
    """align.py runs in Metashape's bundled Python 3.9."""
    ast.parse((ms.JOBS / "align.py").read_text(encoding="utf-8"), feature_version=(3, 9))


def test_fit_similarity_recovers_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(10, 3)) * 50
    a = 0.3
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    dst = 1.7 * src @ R.T + [491000, 5455000, 30]
    s = cmpmod.fit_similarity(src, dst)
    assert s.scale == pytest.approx(1.7)
    assert np.allclose(s.R, R) and np.allclose(s.apply(src), dst)


def test_fit_similarity_rejects_collinear():
    with pytest.raises(ValueError, match="collinear"):
        cmpmod.fit_similarity([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0, 0], [2, 0, 0]])


def test_read_mmvii_ori_and_compare(tmp_path):
    ref = {"0000SET/IMG_0001_1.tif": (10.0, 0.0, 0.0), "0000SET/IMG_0002_1.tif": (0.0, 10.0, 0.0),
           "0000SET/IMG_0003_1.tif": (0.0, 0.0, 10.0), "0000SET/IMG_0004_1.tif": (5.0, 5.0, 5.0)}
    # MMVII: the same block at half scale in a shifted frame, one image missing, one extra
    for k, (name, (x, y, z)) in enumerate(list(ref.items())[:3]):
        (tmp_path / f"Ori-PerspCentral-{Path(name).name}.xml").write_text(
            MMVII_ORI.format(name=Path(name).name, x=x / 2 + 1, y=y / 2, z=z / 2 + (0.01 if k == 0 else 0)))
    (tmp_path / "Ori-PerspCentral-other.tif.xml").write_text(MMVII_ORI.format(name="other.tif", x=0.0, y=0.0, z=0.0))
    other = cmpmod.read_mmvii_ori(tmp_path)
    assert other["IMG_0001_1.tif"] == (6.0, 0.0, 0.01)
    c = cmpmod.compare_centers(ref, other, label="toto")
    assert [r.name for r in c.rows] == ["IMG_0001_1.tif", "IMG_0002_1.tif", "IMG_0003_1.tif"]
    assert c.only_ref == ["IMG_0004_1.tif"] and c.only_other == ["other.tif"]
    assert c.rows[0].raw == pytest.approx((-4.0, 0.0, 0.01))
    assert c.similarity.scale == pytest.approx(2.0, rel=1e-2)
    assert c.residual_rms < 0.02 < c.raw_rms
    assert "3 common cameras" in c.summary()


def test_textured_flight_truth(tmp_path):
    truth = synth.make_textured_flight(tmp_path, rows=2, cols=2, size=(160, 120), f_px=140.0)
    assert len(truth) == 4 and (tmp_path / "SYN_0003.JPG").is_file()
    rows = list(csv.DictReader(open(tmp_path / "truth.csv")))
    assert float(rows[1]["x"]) == truth[1][1]


@pytest.mark.skipif(not (ms.find_metashape() and os.environ.get("STUDIO_TEST_METASHAPE")),
                    reason="needs a licensed Metashape; set STUDIO_TEST_METASHAPE=1 (takes a seat, ~30 s)")
def test_real_metashape_aligns_synthetic_flight(tmp_path):
    truth = {n: (x, y, z) for n, x, y, z in synth.make_textured_flight(tmp_path)}
    res = ms.align(tmp_path, sorted(truth), CRS.from_epsg(32610), tmp_path / "ms", timeout=900)
    assert res.info["georeferenced"] and res.n_aligned == len(truth)
    assert {"cameras.xml", "reference.csv", "calibration-0.xml"} <= {p.name for p in (tmp_path / "ms").iterdir()}
    c = cmpmod.compare_centers({cam.path: cam.est for cam in res.cameras}, truth)
    assert c.raw_rms < 1.0, c.summary()
