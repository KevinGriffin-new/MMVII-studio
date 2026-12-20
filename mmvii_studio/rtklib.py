"""Post-processed kinematic (PPK) trajectory of a drone with RTKLIB's rnx2rtkp: the drone's RINEX
observations against a base station's, as Emlid Studio does for GEOM 3071 Lab W8.

The base station's position is given as latitude, longitude and ellipsoidal height of the mark,
plus the antenna height above it; the solution is in the frame of those coordinates. Satellite
systems and frequencies are those both receivers logged. The solution goes to a .pos file that
ppk.read_pos reads.

rnx2rtkp is found from the RNX2RTKP environment variable, a given path or PATH. It builds from
the rtklibexplorer demo5 sources (app/consapp/rnx2rtkp/gcc); on macOS add -D_DARWIN_C_SOURCE to
CFLAGS and drop -lgfortran from LDLIBS.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import ppk

OUT_DIR = "rtklib"  # under Studio-PPK
NAVSYS = {"G": 1, "S": 2, "R": 4, "E": 8, "J": 16, "C": 32, "I": 64}
SYSTEM_NAMES = {"G": "GPS", "R": "GLONASS", "E": "Galileo", "C": "BeiDou", "J": "QZSS", "S": "SBAS",
                "I": "NavIC"}
_NAV = re.compile(r"(\.nav|\.\d\d[nglcpqhf]|_[A-Z]N\.rnx)$", re.IGNORECASE)


class RtklibError(RuntimeError):
    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


def find_rnx2rtkp(hint: str | None = None) -> str | None:
    """The given path, then the RNX2RTKP env var, then Studio's bundled vendor binary, then PATH."""
    from . import env_discovery

    for c in (hint, os.environ.get("RNX2RTKP")):
        if c and Path(c).is_file():
            return c
    bundled = env_discovery.bundled_rtklib_path()
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return shutil.which("rnx2rtkp") or shutil.which("rnx2rtkp.exe")


# ---------------- RINEX headers ----------------

@dataclass
class RinexHeader:
    version: float
    systems: set[str]
    second_frequency: set[str]  # systems with a carrier phase other than L1
    approx_xyz: tuple[float, float, float] | None = None
    antenna_height: float = 0.0  # ANTENNA: DELTA H
    antenna_type: str = ""
    marker: str = ""
    first: str = ""  # TIME OF FIRST OBS, as written
    last: str = ""

    def approx_llh(self):
        return ppk._ecef_to_llh(*self.approx_xyz) if self.approx_xyz else None


def read_header(path: Path) -> RinexHeader:
    """The header of a RINEX 2 or 3 observation file."""
    h = RinexHeader(0.0, set(), set())
    types2: list[str] = []
    try:
        with open(path, errors="replace") as f:
            for n, line in enumerate(f):
                label = line[60:].strip()
                if n == 0:
                    if "RINEX VERSION" not in label or "OBS" not in line[20:40].upper():
                        raise RtklibError(f"{path}: not a RINEX observation file")
                    h.version = float(line[:9])
                    sys2 = line[40:41].strip() or "G"
                    if h.version < 3:
                        h.systems = {"G", "R"} if sys2 == "M" else {sys2}
                elif label == "SYS / # / OBS TYPES":
                    if line[0] != " ":
                        sysc, types = line[0], line[7:58].split()
                        h.systems.add(sysc)
                    else:  # continuation line of the previous system
                        types = line[7:58].split()
                    if any(t.startswith("L") and t[1] != "1" for t in types):
                        h.second_frequency.add(sysc)
                elif label.startswith("# / TYPES OF OBSERV"):
                    types2 += line[6:60].split()
                elif label == "APPROX POSITION XYZ":
                    xyz = tuple(float(v) for v in line[:42].split())
                    h.approx_xyz = xyz if any(xyz) else None
                elif label == "ANTENNA: DELTA H/E/N":
                    h.antenna_height = float(line[:14])
                elif label == "ANT # / TYPE":
                    h.antenna_type = " ".join(line[20:40].split())
                elif label == "MARKER NAME":
                    h.marker = line[:60].strip()
                elif label == "TIME OF FIRST OBS":
                    h.first = " ".join(line[:43].split())
                elif label == "TIME OF LAST OBS":
                    h.last = " ".join(line[:43].split())
                elif label == "END OF HEADER":
                    break
    except (OSError, ValueError) as e:
        raise RtklibError(f"{path}: {e}") from e
    if types2 and any(t.startswith("L") and t[1] != "1" for t in types2):
        h.second_frequency |= h.systems
    return h


def nav_files(*obs: Path) -> list[Path]:
    """Navigation files beside the observation files (.nav, .23n, .23g, ..._MN.rnx)."""
    out = []
    for folder in dict.fromkeys(Path(o).parent for o in obs):
        out += sorted(p for p in folder.iterdir() if p.is_file() and _NAV.search(p.name))
    return out


def parse_angle(text: str) -> float:
    """Decimal degrees or degrees minutes seconds, e.g. N54° 04' 53.229907" or -128 36 23.87;
    S, W or a minus sign make it negative."""
    s = text.strip()
    nums = [float(v) for v in re.findall(r"\d+(?:\.\d*)?|\.\d+", s)]
    if not nums or len(nums) > 3:
        raise ValueError(f"not an angle: {text!r}")
    value = sum(v / 60 ** k for k, v in enumerate(nums))
    neg = s.startswith("-") or bool(re.search(r"[SsWw]", s))
    return -value if neg else value


# ---------------- processing ----------------

@dataclass
class BaseStation:
    lat: float
    lon: float
    h: float  # ellipsoidal height of the mark
    antenna_height: float = 0.0  # mark to antenna reference point


@dataclass
class PPKOptions:
    base: BaseStation
    elevation_mask: float = 15.0
    combined: bool = True  # forward and backward
    glonass_ar: bool = False  # GLONASS ambiguities differ between receiver makes
    systems: set[str] = field(default_factory=lambda: {"G", "R", "E", "C"})
    dual_frequency: bool = True


def options_for(rover: RinexHeader, base: RinexHeader, station: BaseStation, **kw) -> PPKOptions:
    """Systems and frequencies logged by both receivers."""
    systems = rover.systems & base.systems & set(NAVSYS)
    if not systems:
        raise RtklibError("The rover and base have no satellite system in common")
    dual = bool(systems & rover.second_frequency & base.second_frequency)
    return PPKOptions(station, systems=systems, dual_frequency=dual, **kw)


def config_text(opt: PPKOptions) -> str:
    b = opt.base
    rows = {
        "pos1-posmode": "kinematic",
        "pos1-frequency": "l1+l2" if opt.dual_frequency else "l1",
        "pos1-soltype": "combined" if opt.combined else "forward",
        "pos1-elmask": f"{opt.elevation_mask:g}",
        "pos1-dynamics": "on",
        "pos1-ionoopt": "brdc",
        "pos1-tropopt": "saas",
        "pos1-sateph": "brdc",
        "pos1-navsys": str(sum(NAVSYS[s] for s in opt.systems)),
        "pos2-armode": "fix-and-hold",
        "pos2-gloarmode": "on" if opt.glonass_ar else "off",
        "pos2-arthres": "3",
        "pos2-arminfix": "20",
        "pos2-elmaskar": f"{opt.elevation_mask:g}",
        "pos2-elmaskhold": f"{opt.elevation_mask:g}",
        "out-solformat": "llh",
        "out-outhead": "on",
        "out-outopt": "on",
        "out-timesys": "gpst",
        "out-timeform": "hms",
        "out-timendec": "3",
        "out-degform": "deg",
        "out-height": "ellipsoidal",
        "ant2-postype": "llh",
        "ant2-pos1": f"{b.lat:.10f}",
        "ant2-pos2": f"{b.lon:.10f}",
        "ant2-pos3": f"{b.h:.4f}",
        "ant2-antdele": "0",
        "ant2-antdeln": "0",
        "ant2-antdelu": f"{b.antenna_height:.4f}",
    }
    return "".join(f"{k:<18} ={v}\n" for k, v in rows.items())


@dataclass
class RtklibResult:
    pos: Path
    trajectory: ppk.Trajectory
    command: list[str]


def output_path(root: Path, rover: Path) -> Path:
    return Path(root) / ppk.PPK_DIR / OUT_DIR / f"{Path(rover).stem}.pos"


def process(rover: Path, base: Path, navs: list[Path], out_pos: Path, options: PPKOptions,
            exe: str | None = None, on_log: Callable[[str], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> RtklibResult:
    """Run rnx2rtkp; out_pos gets the solution and, beside it, the .conf used."""
    exe = find_rnx2rtkp(exe)
    if not exe:
        raise RtklibError("rnx2rtkp not found: set its path, the RNX2RTKP environment variable, or put it on PATH")
    if not navs:
        raise RtklibError("No navigation (ephemeris) files")
    out_pos = Path(out_pos)
    out_pos.parent.mkdir(parents=True, exist_ok=True)
    conf = out_pos.with_suffix(".conf")
    conf.write_text(config_text(options))
    out_pos.unlink(missing_ok=True)
    cmd = [exe, "-k", str(conf), "-o", str(out_pos), str(rover), str(base), *(str(n) for n in navs)]
    log = on_log or (lambda s: None)
    names = ", ".join(SYSTEM_NAMES[s] for s in sorted(options.systems, key=list(NAVSYS).index))
    log(f"rnx2rtkp: {names}, {'L1+L2' if options.dual_frequency else 'L1'}, "
        f"{'forward+backward' if options.combined else 'forward'}, mask {options.elevation_mask:g}°")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    lines: list[str] = []
    progress = [""]

    def read_stderr():
        # progress comes as "processing : 2023/10/13 22:08:47 Q=2" with carriage returns
        buf = b""
        while chunk := proc.stderr.read1(4096):
            buf += chunk
            *done, buf = re.split(rb"[\r\n]", buf)
            for b in done:
                s = b.decode(errors="replace").strip()
                if s.startswith("processing"):
                    progress[0] = s
                elif s:
                    lines.append(s)
        if buf.strip():
            lines.append(buf.decode(errors="replace").strip())

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    last, shown = time.monotonic(), ""
    while proc.poll() is None:
        if cancelled and cancelled():
            proc.kill()
            proc.wait()
            raise RtklibError("rnx2rtkp cancelled", "\n".join(lines))
        if time.monotonic() - last > 1.0 and progress[0] != shown:
            shown, last = progress[0], time.monotonic()
            log(shown)
        time.sleep(0.1)
    reader.join(timeout=5)
    text = "\n".join(lines)
    if proc.returncode != 0 or not out_pos.is_file():
        raise RtklibError(f"rnx2rtkp failed (exit code {proc.returncode})" + (f": {lines[-1]}" if lines else ""),
                          text)
    try:
        traj = ppk.read_pos(out_pos)
    except ppk.PPKError as e:
        raise RtklibError(f"rnx2rtkp wrote no solution: check that the rover and base overlap in time "
                          f"and the base position ({e})", text) from e
    counts = ", ".join(f"{n} {q}" for q, n in sorted(traj.counts().items(), key=lambda kv: ppk.RANK.get(kv[0], 9)))
    log(f"Solution: {len(traj.t)} epochs ({counts}) → {out_pos}")
    return RtklibResult(out_pos, traj, cmd)
