import os
import stat
import sys
from pathlib import Path

import pytest

from mmvii_studio import rtklib

FAKE = Path(__file__).with_name("fake_rnx2rtkp.py")


def _label(text: str, label: str) -> str:
    return f"{text:<60}{label}\n"


def rinex_obs(path: Path, systems: dict[str, str], xyz=(0.0, 0.0, 0.0), dh=0.0, marker=""):
    """A RINEX 3 observation header; systems: letter -> observation types."""
    lines = [_label("     3.04           OBSERVATION DATA    M: Mixed", "RINEX VERSION / TYPE")]
    if marker:
        lines.append(_label(marker, "MARKER NAME"))
    lines.append(_label("                    TRMR6-2         NONE", "ANT # / TYPE"))
    lines.append(_label("".join(f"{v:14.4f}" for v in xyz), "APPROX POSITION XYZ"))
    lines.append(_label(f"{dh:14.4f}{0:14.4f}{0:14.4f}", "ANTENNA: DELTA H/E/N"))
    for s, types in systems.items():
        t = types.split()
        lines.append(_label(f"{s}  {len(t):3d} " + " ".join(t), "SYS / # / OBS TYPES"))
    lines.append(_label("  2023    10    13    21    16   58.0000000     GPS", "TIME OF FIRST OBS"))
    lines.append(_label("", "END OF HEADER"))
    path.write_text("".join(lines))
    return path


def make_files(tmp_path):
    (tmp_path / "drone").mkdir()
    (tmp_path / "base").mkdir()
    rover = rinex_obs(tmp_path / "drone" / "X_PPKOBS.obs", {"G": "C1C L1C C2W L2W", "R": "C1C L1C C2P L2P",
                                                            "E": "C1C L1C C7Q L7Q", "C": "C2I L2I C7I L7I"})
    base = rinex_obs(tmp_path / "base" / "7142.23o", {"R": "C1C C2P L1C L2P", "G": "C1C C2W L1C L2W"},
                     xyz=(-2339830.2461, -2930358.9811, 5142110.7805), dh=1.775, marker="Mon02-01")
    for n in ("drone/X_PPKNAV.nav", "base/7142.23n", "base/7142.23g", "base/notes.txt"):
        (tmp_path / n).write_text("nav")
    return rover, base


def test_headers_options_and_config(tmp_path):
    rover, base = make_files(tmp_path)
    r, b = rtklib.read_header(rover), rtklib.read_header(base)
    assert r.systems == {"G", "R", "E", "C"} and b.systems == {"G", "R"} and b.second_frequency == {"G", "R"}
    assert b.marker == "Mon02-01" and b.antenna_type == "TRMR6-2 NONE" and b.antenna_height == 1.775
    lat, lon, h = b.approx_llh()
    assert (lat, lon) == pytest.approx((54.0814527, -128.6066321), abs=1e-6) and h == pytest.approx(53.35, abs=0.01)
    assert [p.name for p in rtklib.nav_files(rover, base)] == ["X_PPKNAV.nav", "7142.23g", "7142.23n"]
    opt = rtklib.options_for(r, b, rtklib.BaseStation(lat, lon, 53.08, 1.775), elevation_mask=15)
    assert opt.systems == {"G", "R"} and opt.dual_frequency
    conf = dict(line.split("=", 1) for line in rtklib.config_text(opt).splitlines())
    conf = {k.strip(): v for k, v in conf.items()}
    assert conf["pos1-navsys"] == "5" and conf["pos1-frequency"] == "l1+l2" and conf["pos2-gloarmode"] == "off"
    assert conf["ant2-pos3"] == "53.0800" and conf["ant2-antdelu"] == "1.7750"
    # an L1-only base: L1 only
    l1 = rinex_obs(tmp_path / "l1.23o", {"G": "C1C L1C"})
    assert not rtklib.options_for(r, rtklib.read_header(l1), opt.base).dual_frequency
    with pytest.raises(rtklib.RtklibError):
        rtklib.options_for(r, rtklib.read_header(rinex_obs(tmp_path / "j.23o", {"J": "C1C L1C"})), opt.base)
    (tmp_path / "bad.obs").write_text("hello\n")
    with pytest.raises(rtklib.RtklibError):
        rtklib.read_header(tmp_path / "bad.obs")


def test_parse_angle():
    assert rtklib.parse_angle('N54° 04\' 53.229907"') == pytest.approx(54.081452752, abs=1e-9)
    assert rtklib.parse_angle('W128° 36\' 23.875607"') == pytest.approx(-128.606632113, abs=1e-9)
    assert rtklib.parse_angle("-128 36 23.875607") == pytest.approx(-128.606632113, abs=1e-9)
    assert rtklib.parse_angle(" 54.5 ") == 54.5
    with pytest.raises(ValueError):
        rtklib.parse_angle("north")


@pytest.fixture
def fake_exe(tmp_path):
    exe = tmp_path / "rnx2rtkp"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


@pytest.mark.skipif(sys.platform == "win32", reason="shell wrapper")
def test_process_with_fake_rnx2rtkp(tmp_path, fake_exe, monkeypatch):
    rover, base = make_files(tmp_path)
    opt = rtklib.options_for(rtklib.read_header(rover), rtklib.read_header(base),
                             rtklib.BaseStation(54.08, -128.6, 53.08, 1.775))
    out = rtklib.output_path(tmp_path, rover)
    logs = []
    res = rtklib.process(rover, base, rtklib.nav_files(rover, base), out, opt, exe=fake_exe, on_log=logs.append)
    assert res.pos == out and out.with_suffix(".conf").is_file() and "Studio-PPK" in str(out)
    assert res.trajectory.counts() == {"fix": 4, "float": 1} and res.trajectory.h[0] == pytest.approx(113.08)
    assert logs[0].startswith("rnx2rtkp: GPS, GLONASS, L1+L2") and logs[-1].startswith("Solution: 5 epochs")
    monkeypatch.setenv("FAKE_RNX2RTKP_FAIL", "1")
    with pytest.raises(rtklib.RtklibError, match="no obs data"):
        rtklib.process(rover, base, rtklib.nav_files(rover, base), out, opt, exe=fake_exe)
    monkeypatch.delenv("FAKE_RNX2RTKP_FAIL")
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    monkeypatch.delenv("RNX2RTKP", raising=False)
    with pytest.raises(rtklib.RtklibError, match="not found"):
        rtklib.process(rover, base, [base], out, opt, exe=str(tmp_path / "missing"))
