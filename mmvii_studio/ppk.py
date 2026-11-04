"""PPK geotagging of DJI images (GEOM 3071 Lab W8): the shutter events of a DJI Timestamp.MRK
file, positioned on a post-processed trajectory (an RTKLIB or Emlid Studio .pos file).

The MRK file has one line per photo: its sequence number (the _0405 of DJI_..._0405.JPG), the GPS
time of the exposure (seconds of week, [week]), the offset from the GNSS antenna phase centre to
the camera sensor in mm (north, east, vertical; vertical positive down), the drone's own
real-time position (lat, lon, ellipsoidal height), its standard deviations (N, E, V in m) and a
quality flag (50 fixed, 34 float, 16 single). The camera position is antenna + offset.

Without a .pos file the MRK's real-time positions are used as they are. With one, the trajectory
is interpolated at each exposure; an image gets the worse quality of the two epochs around it.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

PPK_DIR = "Studio-PPK"
GEOTAGS = "geotags.csv"
SETTINGS = "settings.json"  # the MRK and .pos files used, and the geotags' CRS
GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)
WEEK = 604800.0
# GPS - UTC, from the start date of each value
LEAP_SECONDS = [(datetime(2017, 1, 1, tzinfo=timezone.utc), 18), (datetime(2015, 7, 1, tzinfo=timezone.utc), 17),
                (datetime(2012, 7, 1, tzinfo=timezone.utc), 16), (datetime(2009, 1, 1, tzinfo=timezone.utc), 15),
                (datetime(2006, 1, 1, tzinfo=timezone.utc), 14)]
MRK_QUALITY = {50: "fix", 34: "float", 16: "single"}
POS_QUALITY = {1: "fix", 2: "float", 3: "sbas", 4: "dgps", 5: "single", 6: "ppp"}
RANK = {"fix": 0, "float": 1, "ppp": 2, "dgps": 3, "sbas": 4, "single": 5, "none": 6}
# Default position accuracy for alignment when a solution gives none, by quality (m, horizontal / vertical)
DEFAULT_SIGMA = {"fix": (0.02, 0.04), "float": (0.3, 0.5), "ppp": (0.1, 0.2), "dgps": (0.5, 1.0),
                 "sbas": (1.0, 2.0), "single": (2.0, 4.0), "none": (10.0, 10.0)}
_A, _F = 6378137.0, 1 / 298.257223563  # WGS 84 / GRS 80 for the offsets (differences are negligible)
_E2 = _F * (2 - _F)


class PPKError(ValueError):
    pass


def leap_seconds(t: datetime) -> int:
    return next((n for start, n in LEAP_SECONDS if t >= start), 13)


def gps_seconds(week: int, tow: float) -> float:
    """Seconds since the GPS epoch."""
    return week * WEEK + tow


def gps_to_utc(t: float) -> datetime:
    g = GPS_EPOCH + timedelta(seconds=t)
    return g - timedelta(seconds=leap_seconds(g))


def utc_to_gps(t: datetime) -> float:
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (t - GPS_EPOCH).total_seconds() + leap_seconds(t)


# ---------------- MRK ----------------

@dataclass
class MrkEvent:
    seq: int  # photo sequence number
    t: float  # GPS seconds since the GPS epoch
    dn: float  # antenna -> camera offset (m), north, east, down
    de: float
    dv: float
    lat: float  # the drone's real-time antenna position
    lon: float
    h: float  # ellipsoidal
    sn: float | None
    se: float | None
    sv: float | None
    flag: int | None

    @property
    def quality(self) -> str:
        return MRK_QUALITY.get(self.flag, "none" if self.flag is None else f"flag {self.flag}")


def _num(s: str) -> float:
    return float(s.split(",")[0])


def read_mrk(path: Path) -> list[MrkEvent]:
    events = []
    for k, line in enumerate(Path(path).read_text(errors="replace").splitlines(), 1):
        f = [x.strip() for x in line.split("\t") if x.strip()]
        if len(f) < 9:
            continue
        try:
            seq, tow = int(f[0]), float(f[1])
            week = int(f[2].strip("[]"))
            by_tag = {}
            for x in f[3:]:
                m = re.fullmatch(r"(-?[\d.]+),\s*(\w+)", x)
                if m:
                    by_tag[m.group(2)] = float(m.group(1))
            sd = next((x for x in f[3:] if x.count(",") == 2), None)
            sn, se, sv = (float(v) for v in sd.split(",")) if sd else (None, None, None)
            events.append(MrkEvent(seq, gps_seconds(week, tow), by_tag["N"] / 1000, by_tag["E"] / 1000,
                                   by_tag["V"] / 1000, by_tag["Lat"], by_tag["Lon"], by_tag["Ellh"], sn, se, sv,
                                   int(by_tag["Q"]) if "Q" in by_tag else None))
        except (ValueError, KeyError) as e:
            raise PPKError(f"{path}, line {k}: not a DJI MRK line ({e})") from None
    if not events:
        raise PPKError(f"{path}: no MRK events")
    return events


# ---------------- RTKLIB / Emlid .pos ----------------

@dataclass
class Trajectory:
    t: np.ndarray  # GPS seconds
    lat: np.ndarray
    lon: np.ndarray
    h: np.ndarray  # ellipsoidal
    q: np.ndarray  # RTKLIB quality 1..6
    sdn: np.ndarray
    sde: np.ndarray
    sdu: np.ndarray
    header: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        names, n = np.unique(self.q, return_counts=True)
        return {POS_QUALITY.get(int(a), str(a)): int(b) for a, b in zip(names, n)}


def _ecef_to_llh(x, y, z):
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - _E2))
    for _ in range(6):
        n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
        h = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - _E2 * n / (n + h)))
    n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
    return math.degrees(lat), math.degrees(lon), p / math.cos(lat) - n


def read_pos(path: Path) -> Trajectory:
    """An RTKLIB / Emlid Studio solution file: time as 'yyyy/mm/dd hh:mm:ss.s' (GPST or UTC, as
    the header says) or 'week tow', position as degrees, d m s, or ECEF x y z."""
    header, rows = [], []
    utc = ecef = dms = False
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("%"):
            header.append(line)
            low = line.lower()
            if "gpst" in low or "utc" in low:
                utc = " utc" in low and "gpst" not in low
                ecef = "x-ecef" in low
                dms = "latitude(d'\"" in low or "latitude(dms)" in low
            continue
        f = line.split()
        if len(f) < 6:
            continue
        try:
            if "/" in f[0]:
                t = datetime.strptime(f"{f[0]} {f[1]}", "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                ts = utc_to_gps(t) if utc else (t - GPS_EPOCH).total_seconds()
            else:
                ts = gps_seconds(int(f[0]), float(f[1]))
            rest = f[2:]
            if dms:
                def angle(tok):
                    sign = -1 if tok[0].startswith("-") else 1
                    return sign * (abs(float(tok[0])) + float(tok[1]) / 60 + float(tok[2]) / 3600)
                lat, lon, h = angle(rest[0:3]), angle(rest[3:6]), float(rest[6])
                rest = rest[7:]
            elif ecef:
                lat, lon, h = _ecef_to_llh(*(float(v) for v in rest[:3]))
                rest = rest[3:]
            else:
                lat, lon, h = (float(v) for v in rest[:3])
                rest = rest[3:]
            q = int(rest[0])
            sd = [float(v) for v in rest[2:5]] if len(rest) >= 5 else [np.nan] * 3
        except (ValueError, IndexError):
            continue
        rows.append((ts, lat, lon, h, q, *sd))
    if not rows:
        raise PPKError(f"{path}: no solution epochs")
    a = np.array(sorted(rows))
    return Trajectory(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4].astype(int), a[:, 5], a[:, 6], a[:, 7], header)


# ---------------- geotagging ----------------

@dataclass
class Geotag:
    image: str  # path relative to the project root
    seq: int
    t: float  # GPS seconds
    lat: float  # camera centre (antenna + offset)
    lon: float
    h: float  # ellipsoidal
    sn: float | None  # m
    se: float | None
    su: float | None
    quality: str  # fix, float, single, ...
    source: str  # "PPK" (interpolated on the trajectory) or "MRK" (the drone's real-time position)

    @property
    def utc(self) -> datetime:
        return gps_to_utc(self.t)

    def sigma(self) -> tuple[float, float, float]:
        """Accuracy for the alignment: the solution's standard deviations, at least the
        default for its quality."""
        dh, dv = DEFAULT_SIGMA.get(self.quality, DEFAULT_SIGMA["none"])
        # a float solution's own standard deviations are optimistic: never below the default
        floor_h, floor_v = (0.005, 0.01) if self.quality == "fix" else (dh, dv)
        hs = [v for v in (self.sn, self.se) if v is not None and math.isfinite(v)]
        sh = max(max(hs) if hs else dh, floor_h)
        sv = max(self.su if self.su is not None and math.isfinite(self.su) else dv, floor_v)
        return sh, sh, sv


def apply_offset(lat: float, lon: float, h: float, dn: float, de: float, dv: float):
    """Move a position by a north/east/down offset in metres."""
    phi = math.radians(lat)
    s = math.sin(phi)
    w = math.sqrt(1 - _E2 * s * s)
    m = _A * (1 - _E2) / w ** 3  # meridian radius
    n = _A / w  # prime vertical radius
    return (lat + math.degrees(dn / (m + h)), lon + math.degrees(de / ((n + h) * math.cos(phi))), h - dv)


def interpolate(traj: Trajectory, t: float, max_gap: float | None = None):
    """(lat, lon, h, sn, se, su, quality) at time t, or None outside the trajectory or in a gap."""
    if len(traj.t) < 2 or t < traj.t[0] or t > traj.t[-1]:
        return None
    j = min(max(int(np.searchsorted(traj.t, t, side="right")), 1), len(traj.t) - 1)
    i = j - 1
    dt = traj.t[j] - traj.t[i]
    gap = max_gap if max_gap is not None else 3 * float(np.median(np.diff(traj.t)))
    if dt > gap:
        return None
    w = (t - traj.t[i]) / dt if dt > 0 else 0.0
    lerp = lambda a: float(a[i] + w * (a[j] - a[i]))  # noqa: E731
    q = max(int(traj.q[i]), int(traj.q[j]), key=lambda v: RANK.get(POS_QUALITY.get(v, "none"), 9))
    sd = [float(max(a[i], a[j])) for a in (traj.sdn, traj.sde, traj.sdu)]
    return lerp(traj.lat), lerp(traj.lon), lerp(traj.h), *sd, POS_QUALITY.get(q, "none")


_SEQ = re.compile(r"_(\d{4,})\.(jpe?g|tiff?|dng)$", re.IGNORECASE)
_STAMP = re.compile(r"DJI_(\d{14})_")


def sequence_number(name: str) -> int | None:
    m = _SEQ.search(name)
    return int(m.group(1)) if m else None


def match_images(events: list[MrkEvent], images: list[str]) -> tuple[dict[int, str], list[str]]:
    """{sequence number: image} for the events, and notes. Images are matched on the sequence
    number at the end of DJI file names; when several folders hold the same numbers, the folder
    with most matches wins, and the time in DJI_yyyymmddhhmmss_ names (local time) must sit a
    constant time-zone offset from the event times."""
    seqs = {e.seq: e for e in events}
    by_folder: dict[str, dict[int, str]] = {}
    for im in images:
        n = sequence_number(Path(im).name)
        if n is not None and n in seqs:
            by_folder.setdefault(str(Path(im).parent), {})[n] = im
    if not by_folder:
        return {}, ["No image file name ends in an MRK sequence number (…_0405.JPG)"]
    folder, found = max(by_folder.items(), key=lambda kv: len(kv[1]))
    notes = []
    others = [f for f in by_folder if f != folder]
    if others:
        notes.append(f"Images matched in {folder or '.'}; same numbers also in {', '.join(others[:3])}")
    # time check: file name stamps are local time; their offset from UTC must be constant
    offsets = {}
    for n, im in found.items():
        m = _STAMP.search(Path(im).name)
        if m:
            local = datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            offsets[n] = (local - gps_to_utc(seqs[n].t)).total_seconds()
    if offsets:
        zone = 900 * round(float(np.median(list(offsets.values()))) / 900)  # time zones are 15-minute multiples
        bad = [n for n, o in offsets.items() if abs(o - zone) > 3]
        for n in bad:
            del found[n]
        notes.append(f"File name times are UTC{zone / 3600:+g} h")
        if bad:
            notes.append(f"{len(bad)} image(s) dropped: file name time does not match the MRK event time")
    return found, notes


def geotag(events: list[MrkEvent], images: dict[int, str], traj: Trajectory | None = None) -> list[Geotag]:
    """Camera positions of the matched images: on the trajectory if given (else the MRK's own
    positions), with the antenna-to-camera offset applied."""
    out = []
    for e in events:
        if e.seq not in images:
            continue
        p = interpolate(traj, e.t) if traj is not None else None
        if p is not None:
            lat, lon, h, sn, se, su, q = p
            src = "PPK"
        else:
            lat, lon, h, sn, se, su, q = e.lat, e.lon, e.h, e.sn, e.se, e.sv, e.quality
            src = "MRK" if traj is None else "MRK (outside the trajectory)"
        lat, lon, h = apply_offset(lat, lon, h, e.dn, e.de, e.dv)
        out.append(Geotag(images[e.seq], e.seq, e.t, lat, lon, h, sn, se, su, q, src))
    return out


def summary(tags: list[Geotag]) -> str:
    if not tags:
        return "no geotags"
    counts: dict[str, int] = {}
    for g in tags:
        counts[g.quality] = counts.get(g.quality, 0) + 1
    order = sorted(counts, key=lambda q: RANK.get(q, 9))
    srcs = {g.source for g in tags}
    return (f"{len(tags)} images: " + ", ".join(f"{counts[q]} {q}" for q in order)
            + f" ({', '.join(sorted(srcs))})")


# ---------------- storage ----------------

def geotags_path(root: Path) -> Path:
    return Path(root) / PPK_DIR / GEOTAGS


def write_geotags(path: Path, tags: list[Geotag]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "seq", "gps_seconds", "utc", "lat", "lon", "h_ellipsoidal", "sd_n", "sd_e", "sd_u",
                    "quality", "source"])
        for g in tags:
            w.writerow([g.image, g.seq, f"{g.t:.4f}", g.utc.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                        f"{g.lat:.9f}", f"{g.lon:.9f}", f"{g.h:.4f}"]
                       + ["" if v is None or not math.isfinite(v) else f"{v:.4f}" for v in (g.sn, g.se, g.su)]
                       + [g.quality, g.source])


def read_geotags(path: Path) -> list[Geotag]:
    if not Path(path).is_file():
        return []
    num = lambda s: float(s) if s not in ("", None) else None  # noqa: E731
    with open(path, newline="") as f:
        return [Geotag(r["image"], int(r["seq"]), float(r["gps_seconds"]), float(r["lat"]), float(r["lon"]),
                       float(r["h_ellipsoidal"]), num(r["sd_n"]), num(r["sd_e"]), num(r["sd_u"]), r["quality"],
                       r["source"]) for r in csv.DictReader(f)]


def references(tags: list[Geotag]) -> dict[str, list[float]]:
    """For the Metashape job: image -> [lon, lat, h, sigma_x, sigma_y, sigma_z]."""
    return {g.image: [g.lon, g.lat, g.h, *g.sigma()] for g in tags}


def load_settings(root: Path) -> dict:
    import json
    f = Path(root) / PPK_DIR / SETTINGS
    try:
        return json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        return {}


def save(root: Path, tags: list[Geotag], settings: dict):
    """Write geotags.csv and settings.json into <root>/Studio-PPK."""
    import json
    write_geotags(geotags_path(root), tags)
    (Path(root) / PPK_DIR / SETTINGS).write_text(json.dumps(settings, indent=1))
