import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from pyproj import CRS

from mmvii_studio import metashape as ms
from mmvii_studio import ppk

FAKE = [sys.executable, str(Path(__file__).with_name("fake_metashape.py"))]

# Lines as a DJI P1 writes them (Lab W8, Kitimat 2023-10-13): seq, GPS seconds of week, [week],
# antenna -> camera offsets (mm, N E V), real-time lat lon ellipsoidal height, sd N E V (m), flag
MRK = ("405\t512132.871484\t[2283]\t   328,N\t   455,E\t   267,V\t54.08087527,Lat\t-128.60773627,Lon\t"
       "122.523,Ellh\t1.096472, 0.803319, 2.068715\t16,Q\n"
       "406\t512133.852127\t[2283]\t   345,N\t   416,E\t   348,V\t54.08088064,Lat\t-128.60768259,Lon\t"
       "122.474,Ellh\t1.102802, 0.806467, 2.069354\t50,Q\n")


def test_read_mrk_and_gps_time(tmp_path):
    (tmp_path / "t.MRK").write_text(MRK)
    ev = ppk.read_mrk(tmp_path / "t.MRK")
    assert [e.seq for e in ev] == [405, 406] and ev[0].quality == "single" and ev[1].quality == "fix"
    assert (ev[0].dn, ev[0].de, ev[0].dv) == pytest.approx((0.328, 0.455, 0.267))
    assert (ev[0].lat, ev[0].lon, ev[0].h, ev[0].sv) == pytest.approx((54.08087527, -128.60773627, 122.523, 2.068715))
    # GPS week 2283, 512132.871484 s = 2023-10-13 22:15:32.871 GPS = 22:15:14.871 UTC (18 leap seconds)
    assert ppk.gps_to_utc(ev[0].t) == datetime(2023, 10, 13, 22, 15, 14, 871484, tzinfo=timezone.utc)
    assert ppk.utc_to_gps(ppk.gps_to_utc(ev[0].t)) == pytest.approx(ev[0].t)
    (tmp_path / "bad.MRK").write_text("not an MRK\n")
    with pytest.raises(ppk.PPKError):
        ppk.read_mrk(tmp_path / "bad.MRK")


def test_match_images_by_sequence_and_time(tmp_path):
    (tmp_path / "t.MRK").write_text(MRK)
    ev = ppk.read_mrk(tmp_path / "t.MRK")
    imgs = ["flight/DJI_20231013151514_0405.JPG", "flight/DJI_20231013151515_0406.JPG",
            "other/DJI_20230101120000_0405.JPG", "flight/notes.txt"]
    found, notes = ppk.match_images(ev, imgs)
    assert found == {405: imgs[0], 406: imgs[1]} and "UTC-7 h" in " ".join(notes)
    # a file whose name time is a minute off its exposure is another flight's: dropped
    found, notes = ppk.match_images(ev, ["f/DJI_20231013151514_0405.JPG", "f/DJI_20231013151615_0406.JPG"])
    assert list(found) == [405] and any("dropped" in n for n in notes)


def test_offset_moves_the_camera_below_and_beside_the_antenna():
    lat, lon, h = ppk.apply_offset(54.0, -128.0, 100.0, 1.0, 1.0, 0.3)
    assert (lat - 54.0) * 111_390 == pytest.approx(1.0, rel=0.01)  # one metre north
    assert (lon + 128.0) * 111_390 * np.cos(np.radians(54)) == pytest.approx(1.0, rel=0.01)
    assert h == pytest.approx(99.7)  # V is positive down


POS_HEADER = ("% program   : Emlid Studio\n"
              "%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns   sdn(m)   sde(m)   sdu(m)"
              "  sdne(m)  sdeu(m)  sdun(m) age(s)  ratio\n")


def _pos_line(t: datetime, lat, lon, h, q, sd=0.01):
    return (f"{t:%Y/%m/%d %H:%M:%S}.{t.microsecond // 1000:03d}   {lat:.9f}  {lon:.9f}  {h:9.4f}   {q}  20"
            f"  {sd:.4f}  {sd:.4f}  {2 * sd:.4f}   0.0000   0.0000   0.0000   0.00    999.9\n")


def test_read_pos_formats(tmp_path):
    t0 = datetime(2023, 10, 13, 22, 15, 32, 800000)  # GPST
    lines = [_pos_line(datetime(2023, 10, 13, 22, 15, 32 + k // 5, (k % 5) * 200000), 54.0 + k * 1e-6,
                       -128.6, 120.0, 1 if k < 8 else 2) for k in range(4, 14)]
    (tmp_path / "a.pos").write_text(POS_HEADER + "".join(lines))
    tr = ppk.read_pos(tmp_path / "a.pos")
    assert len(tr.t) == 10 and tr.counts() == {"fix": 4, "float": 6}
    assert tr.t[0] == pytest.approx((t0.replace(tzinfo=timezone.utc) - ppk.GPS_EPOCH).total_seconds())
    # UTC time, week/tow and ECEF variants
    (tmp_path / "u.pos").write_text(POS_HEADER.replace("GPST ", "UTC  ") + lines[0])
    assert ppk.read_pos(tmp_path / "u.pos").t[0] == pytest.approx(tr.t[0] + 18)
    (tmp_path / "w.pos").write_text("%  GPST          x-ecef(m)      y-ecef(m)      z-ecef(m)   Q  ns   sdx(m)   sdy(m)"
                                    "   sdz(m)\n2283 512132.800  -2339938.1072 -2930180.6875  5142174.8260   5  12"
                                    "  1.0  1.0  2.0\n")
    w = ppk.read_pos(tmp_path / "w.pos")
    assert w.t[0] == pytest.approx(ppk.gps_seconds(2283, 512132.8)) and w.counts() == {"single": 1}
    assert (w.lat[0], w.lon[0]) == pytest.approx((54.08, -128.61), abs=0.01)
    (tmp_path / "d.pos").write_text("%  GPST          latitude(d'\")   longitude(d'\")  height(m)   Q  ns   sdn(m)"
                                    "   sde(m)   sdu(m)\n2023/10/13 22:15:32.800   54 04 51.0000 -128 36 27.0000"
                                    "  120.0   1  20  0.01 0.01 0.02\n")
    d = ppk.read_pos(tmp_path / "d.pos")
    assert (d.lat[0], d.lon[0]) == pytest.approx((54 + 4 / 60 + 51 / 3600, -(128 + 36 / 60 + 27 / 3600)))


def test_geotag_on_a_trajectory(tmp_path):
    (tmp_path / "t.MRK").write_text(MRK)
    ev = ppk.read_mrk(tmp_path / "t.MRK")
    # a 5 Hz trajectory heading north at 1 m/s, fixed, around the first exposure only
    t0 = ev[0].t - 1.0
    ts = t0 + np.arange(8) * 0.2  # 1.4 s: ends before the second exposure
    lines = []
    for k, t in enumerate(ts):
        gpst = (ppk.GPS_EPOCH + timedelta(seconds=float(t))).replace(tzinfo=None)  # .pos times in GPST
        lines.append(_pos_line(gpst, 54.0 + k * 0.2 / 111_390, -128.6, 120.0, 1 if k != 5 else 2))
    (tmp_path / "a.pos").write_text(POS_HEADER + "".join(lines))
    tr = ppk.read_pos(tmp_path / "a.pos")
    images = {405: "DJI_20231013151514_0405.JPG", 406: "DJI_20231013151515_0406.JPG"}
    tags = ppk.geotag(ev, images, tr)
    g, outside = tags
    assert g.source == "PPK" and outside.source == "MRK (outside the trajectory)" and outside.quality == "fix"
    # 1.0 s after t0 is k = 5 exactly: lat 54 + 1 m north, then the camera offset 0.328 m north
    assert (g.lat - 54.0) * 111_390 == pytest.approx(1.0 + 0.328, abs=0.01)
    assert g.h == pytest.approx(120.0 - 0.267)
    assert g.quality in ("fix", "float")
    sx, sy, sz = g.sigma()
    assert sx >= 0.005 and sz >= 0.01
    assert ppk.summary(tags).startswith("2 images")
    ppk.write_geotags(tmp_path / "g.csv", tags)
    back = ppk.read_geotags(tmp_path / "g.csv")
    assert [b.image for b in back] == list(images.values()) and back[0].lat == pytest.approx(g.lat, abs=1e-9)


def test_sigma_floors_by_quality():
    g = ppk.Geotag("a", 1, 0.0, 0, 0, 0, 0.001, 0.001, 0.002, "float", "PPK")
    assert g.sigma() == ppk.DEFAULT_SIGMA["float"][:1] * 2 + ppk.DEFAULT_SIGMA["float"][1:]
    g.quality = "fix"
    assert g.sigma() == (0.005, 0.005, 0.01)
    g.sn = g.se = g.su = None
    assert g.sigma() == (0.02, 0.02, 0.04)


def test_align_job_carries_geotags(tmp_path):
    refs = {"a.jpg": [-128.6, 54.08, 122.3, 0.02, 0.02, 0.04]}
    ms.align(tmp_path, ["a.jpg"], CRS.from_epsg(32609), tmp_path / "out", exe=FAKE, references=refs,
             references_crs="EPSG::4617")
    job = json.loads((tmp_path / "out" / ms.JOB).read_text())
    assert job["references"] == refs and job["references_crs"] == "EPSG::4617"
