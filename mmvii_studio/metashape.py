"""Locate and run Agisoft Metashape Pro as the reference for MMVII.

Metashape's Python module only exists inside metashape.exe, so Studio cannot import it.
Instead it writes a job file, runs `metashape -r <script> <job.json>` and reads back what the
script wrote into the job's output folder:

  job.json       what to do (written by Studio)
  studio-job.log progress and messages (written by the script, read while it runs)
  result.json    written last by the script; its absence means the run failed
  cameras.csv    one row per image: GPS reference and Metashape's estimated pose
  markers.csv    detected coded targets and their reprojection errors (with detect_targets)
  scalebars.csv  given and estimated scale-bar lengths

Build products (point cloud, DEM, orthomosaic) reopens the alignment's project.psx and writes
into its Products/ subfolder, with its own job.json, log and result.json.

`-platform offscreen` does not run scripts on Windows (the run exits with no output), so
Metashape briefly shows its window. Each run takes a seat of a floating licence while it lasts.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .bands import band_sort_key

JOBS = Path(__file__).with_name("metashape_jobs")
OUT_DIR = "Metashape-Reference"  # under the project root; skipped by the image scan
RESULT, LOG, JOB, CAMERAS = "result.json", "studio-job.log", "job.json", "cameras.csv"
MARKERS, SCALEBARS = "markers.csv", "scalebars.csv"
START_TIMEOUT = 180  # seconds until the script must have written its log

_CANDIDATES = [
    r"C:\Program Files\Agisoft\Metashape Pro\metashape.exe",
    "/Applications/MetashapePro.app/Contents/MacOS/MetashapePro",
    "/opt/metashape-pro/metashape.sh",
]


def find_metashape() -> str | None:
    """METASHAPE_EXE env var, then PATH, then the default install locations."""
    env = os.environ.get("METASHAPE_EXE")
    if env and Path(env).is_file():
        return env
    for name in ("metashape", "metashape.sh"):
        on_path = shutil.which(name)
        if on_path:
            return on_path
    return next((c for c in _CANDIDATES if Path(c).is_file()), None)


class MetashapeError(RuntimeError):
    def __init__(self, message: str, log: str = ""):
        super().__init__(message)
        self.log = log


MULTISPECTRAL = "Multispectral"  # label and folder of an alignment of all bands as one camera rig
PRODUCTS = "Products"  # products subfolder of an alignment folder

# Accuracy names of the Align Photos dialog -> matchPhotos(downscale=...)
ACCURACY = {"Highest": 0, "High": 1, "Medium": 2, "Low": 4, "Lowest": 8}


@dataclass
class AlignSettings:
    """Align Photos settings. The defaults are the book's chapter 1.2 (Fig. 6)."""
    accuracy: str = "Highest"
    generic_preselection: bool = False
    reference_preselection: bool = True  # mode Source
    keypoint_limit: int = 40000
    tiepoint_limit: int = 4000
    guided_matching: bool = False
    adaptive_fitting: bool = False
    keypoint_limit_per_mpx: int = 1000  # Metashape's default
    min_quality: float = 0.6  # disable images below this Estimate Image Quality score; 0 = keep all
    optimize: bool = True  # Optimize Cameras with the default parameters
    # Detect Markers after alignment: "" = off, "auto" = try the circular coded types in turn,
    # or a Metashape.TargetType name such as "CircularTarget12bit".
    detect_targets: str = ""
    target_tolerance: int = 50

    def to_job(self) -> dict:
        d = asdict(self)
        d["downscale"] = ACCURACY[self.accuracy]
        return d


@dataclass
class ScaleBar:
    """A known distance between two markers (labels as Metashape names detected targets)."""
    a: str
    b: str
    distance: float  # metres
    accuracy: float = 0.001

    @classmethod
    def parse(cls, text: str) -> "ScaleBar":
        """'1 2 3.672' or 'target 1, target 2, 3.672[, 0.001]'; bare numbers become 'target N'."""
        parts = [p.strip() for p in (text.split(",") if "," in text else text.split())]
        if len(parts) not in (3, 4):
            raise ValueError(f"Scale bar needs: marker, marker, distance[, accuracy]: {text!r}")
        a, b = (f"target {p}" if p.isdigit() else p for p in parts[:2])
        return cls(a, b, float(parts[2]), float(parts[3]) if len(parts) == 4 else 0.001)


@dataclass
class MSMarker:
    label: str
    n_projections: int
    position: tuple[float, float, float] | None  # in the chunk frame (local metres once scaled)
    error_px: float | None  # RMS reprojection error over its projections


@dataclass
class MSScaleBar:
    label: str
    distance: float | None  # given
    estimated: float | None

    @property
    def error(self) -> float | None:
        return None if self.distance is None or self.estimated is None else self.estimated - self.distance


@dataclass
class MSCamera:
    """One image in Metashape's result. Coordinates are in the job's CRS, x = easting/longitude."""
    label: str
    path: str  # as given in the job (relative to the project root)
    enabled: bool
    aligned: bool
    quality: float | None = None
    ref: tuple[float, float, float] | None = None
    est: tuple[float, float, float] | None = None
    ypr: tuple[float, float, float] | None = None
    # Camera-to-world rotation, row-major. Columns: camera x (right), y (down), z (viewing
    # direction) in east/north/up, or in the local frame. None in results from before 2026-10.
    rot: tuple[float, ...] | None = None
    sensor: int | None = None  # index into result.json "sensors" (calibration-N.xml); None before 2026-11

    @property
    def gps_error(self) -> float | None:
        """Distance between the estimated centre and the GPS reference."""
        if self.ref is None or self.est is None:
            return None
        return sum((a - b) ** 2 for a, b in zip(self.est, self.ref)) ** 0.5


@dataclass
class AlignResult:
    out_dir: Path
    info: dict = field(default_factory=dict)  # result.json: version, settings, counts, timings
    cameras: list[MSCamera] = field(default_factory=list)
    markers: list[MSMarker] = field(default_factory=list)
    scalebars: list[MSScaleBar] = field(default_factory=list)

    @property
    def n_aligned(self) -> int:
        return sum(c.aligned for c in self.cameras)


def metashape_crs(crs) -> str:
    """A pyproj CRS as Metashape expects it: 'EPSG::6653', or WKT when there is no EPSG code."""
    code = crs.to_epsg()
    return f"EPSG::{code}" if code else crs.to_wkt()


def run_job(script: str | Path, job: dict, out_dir: Path, on_log: Callable[[str], None] | None = None,
            cancelled: Callable[[], bool] | None = None, timeout: float | None = None,
            exe: list[str] | None = None) -> dict:
    """Run a Metashape script on a job and return its result.json.

    on_log gets each new line of the script's log while it runs. cancelled() returning True
    kills Metashape. exe overrides the command that is given `-r script job.json`.
    """
    if exe is None:
        found = find_metashape()
        if found is None:
            raise FileNotFoundError("Metashape not found (set METASHAPE_EXE)")
        exe = [found]
    out_dir = Path(out_dir)
    # Metashape's Python is not long-path aware: past MAX_PATH the script silently never runs.
    longest = max([str((out_dir / "calibration-00.xml").resolve()), str(Path(script).resolve())]
                  + [str(Path(job.get("root", "."), p).resolve()) for p in job.get("images", [])], key=len)
    if os.name == "nt" and len(longest) >= 250:
        raise MetashapeError(f"Path too long for Metashape ({len(longest)} characters, Windows limit 260): "
                             f"{longest}. Move the project to a shorter folder.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (RESULT, LOG):
        (out_dir / name).unlink(missing_ok=True)
    job_path = out_dir / JOB
    job_path.write_text(json.dumps({**job, "out_dir": str(out_dir.resolve())}, indent=1))

    proc = subprocess.Popen([*exe, "-r", str(Path(script).resolve()), str(job_path.resolve())],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0, pos = time.monotonic(), 0
    log_path = out_dir / LOG
    while True:
        done = proc.poll() is not None
        pos = _tail(log_path, pos, on_log)
        if done:
            break
        elapsed = time.monotonic() - t0
        # A script that never starts leaves Metashape's window open, holding a licence seat.
        no_start = not log_path.is_file() and elapsed > START_TIMEOUT
        if (cancelled and cancelled()) or (timeout and elapsed > timeout) or no_start:
            proc.kill()
            proc.wait()
            raise MetashapeError(
                "Metashape run cancelled" if cancelled and cancelled() else
                f"The Metashape script did not start within {START_TIMEOUT} s" if no_start else
                f"Metashape timed out after {timeout:.0f} s", _read(log_path))
        time.sleep(0.3)

    result_path = out_dir / RESULT
    if not result_path.is_file():
        raise MetashapeError(f"Metashape exited (code {proc.returncode}) without writing {RESULT}",
                             _read(log_path))
    result = json.loads(result_path.read_text())
    if not result.get("ok"):
        raise MetashapeError(result.get("error", "Metashape script failed"), _read(log_path))
    return result


def _tail(path: Path, pos: int, on_log) -> int:
    if not path.is_file():
        return pos
    with open(path, "rb") as f:
        f.seek(pos)
        data = f.read()
    # only pass on complete lines
    end = data.rfind(b"\n") + 1
    if on_log:
        for line in data[:end].decode("utf-8", "replace").splitlines():
            on_log(line)
    return pos + end


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


# ---------------- Align Photos ----------------

def band_out_dir(root: Path, band: str) -> Path:
    return Path(root) / OUT_DIR / (band or "All")


def rig_bands(bands: list[str]) -> list[str]:
    """Bands that form a multispectral rig: all but RGB (DJI's RGB camera is a separate lens), if
    at least two are left. Ordered as bands.BAND_ORDER, which fixes B1..Bn in Metashape formulas."""
    rig = sorted((b for b in bands if b != "RGB"), key=band_sort_key)
    return rig if len(rig) >= 2 else []


def rig_images(captures, bands: list[str]) -> tuple[list[str], list[int], list[str]]:
    """Image paths of complete captures, one capture after the other with bands in order, the
    matching addPhotos filegroups, and the ids of the captures skipped for missing a band."""
    paths, skipped = [], []
    for cap, by_band in captures.items():
        if all(b in by_band for b in bands):
            paths += [by_band[b].path for b in bands]
        else:
            skipped.append(cap)
    return paths, [len(bands)] * (len(paths) // len(bands)), skipped


def align(root: Path, images: list[str], crs, out_dir: Path, settings: AlignSettings | None = None,
          label: str = "", scalebars: list[ScaleBar] | None = None, rig: list[str] | None = None,
          references: dict[str, list[float]] | None = None, references_crs: str | None = None,
          **kw) -> AlignResult:
    """Align images (paths relative to root) in Metashape and export their poses into out_dir.

    crs is the pyproj CRS the camera references are converted to before alignment and the
    estimated centres are written in (the book's "Convert reference"). Scale bars need markers,
    i.e. settings.detect_targets. With rig (band names), images come from rig_images and are
    added as one multi-camera system, so products carry every band. references (image ->
    lon, lat, h, sigma x, y, z; e.g. PPK geotags) replace the images' EXIF positions; they are in
    references_crs (Metashape form, e.g. "EPSG::4326", the default).
    """
    if not images:
        raise ValueError("No images to align")
    settings = settings or AlignSettings()
    if scalebars and not settings.detect_targets:
        raise ValueError("Scale bars need markers: set detect_targets")
    root = Path(root).resolve()
    job = {"task": "align", "label": label, "root": str(root), "images": list(images),
           "crs": metashape_crs(crs), "crs_name": crs.name, "settings": settings.to_job(),
           "scalebars": [asdict(s) for s in scalebars or []]}
    if references:
        job.update(references=references, references_crs=references_crs or "EPSG::4326")
    if rig:
        if len(images) % len(rig):
            raise ValueError("Rig images must come in complete captures")
        job.update(layout="multiplane", bands=list(rig), filegroups=[len(rig)] * (len(images) // len(rig)))
    run_job(JOBS / "align.py", job, out_dir, **kw)
    return read_result(out_dir)


def read_result(out_dir: Path) -> AlignResult:
    out_dir = Path(out_dir)
    info = json.loads((out_dir / RESULT).read_text())
    return AlignResult(out_dir, info, read_cameras_csv(out_dir / CAMERAS),
                       read_markers_csv(out_dir / MARKERS), read_scalebars_csv(out_dir / SCALEBARS))


def has_result(out_dir: Path) -> bool:
    return (Path(out_dir) / RESULT).is_file() and (Path(out_dir) / CAMERAS).is_file()


def _num(s):
    return float(s) if s not in ("", None) else None


def read_markers_csv(path: Path) -> list[MSMarker]:
    if not Path(path).is_file():
        return []
    with open(path, newline="") as f:
        return [MSMarker(r["label"], int(r["projections"]),
                         None if r["x"] == "" else (float(r["x"]), float(r["y"]), float(r["z"])),
                         _num(r["error_px"])) for r in csv.DictReader(f)]


def read_scalebars_csv(path: Path) -> list[MSScaleBar]:
    if not Path(path).is_file():
        return []
    with open(path, newline="") as f:
        return [MSScaleBar(r["label"], _num(r["distance"]), _num(r["estimated"])) for r in csv.DictReader(f)]


def read_cameras_csv(path: Path) -> list[MSCamera]:
    num = _num

    def triple(row, prefix, names="xyz"):
        vals = [num(row[f"{prefix}_{n}"]) for n in names]
        return None if any(v is None for v in vals) else tuple(vals)

    def rotation(row):
        vals = [num(row.get(f"r{i}{j}")) for i in (1, 2, 3) for j in (1, 2, 3)]
        return None if any(v is None for v in vals) else tuple(vals)

    cams = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            cams.append(MSCamera(label=row["label"], path=row["path"], enabled=row["enabled"] == "1",
                                 aligned=row["aligned"] == "1", quality=num(row["quality"]),
                                 ref=triple(row, "ref"), est=triple(row, "est"),
                                 ypr=triple(row, "est", ("yaw", "pitch", "roll")), rot=rotation(row),
                                 sensor=int(row["sensor"]) if row.get("sensor") not in (None, "") else None))
    return cams


CAMERA_COLUMNS = ["label", "path", "enabled", "aligned", "quality", "ref_x", "ref_y", "ref_z",
                  "est_x", "est_y", "est_z", "est_yaw", "est_pitch", "est_roll",
                  "r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33", "sensor"]


# ---------------- Products: point cloud, DEM, orthomosaic (the book's parts 2 and 3) ----------------

# Quality names of the Build Dense Cloud dialog -> buildDepthMaps(downscale=...)
QUALITY = {"Ultra high": 1, "High": 2, "Medium": 4, "Low": 8, "Lowest": 16}
FILTERING = {"Mild": "MildFiltering", "Moderate": "ModerateFiltering", "Aggressive": "AggressiveFiltering",
             "Disabled": "NoFiltering"}


@dataclass
class ProductSettings:
    """Build Dense Cloud, Build DEM, Classify Ground Points, Build Orthomosaic and the exports.
    The book (ch. 2.1-3.2) says: quality as high as the hardware allows, DEM from the dense cloud
    with interpolation, orthomosaic on the DEM with mosaic blending, exports to LAS and GeoTIFF."""
    quality: str = "High"
    filtering: str = "Mild"
    min_confidence: int = 0  # remove dense points seen in fewer depth maps; 0 = keep all
    dsm: bool = True
    dem_resolution: float = 0.0  # metres; 0 = Metashape's default
    dtm: bool = False  # Classify Ground Points, then a DEM of the Ground class
    ground_max_angle: float = 15.0
    ground_max_distance: float = 1.0
    ground_cell_size: float = 50.0
    orthomosaic: bool = True
    ortho_resolution: float = 0.0
    refine_seamlines: bool = False
    fill_holes: bool = True
    reflectance: bool = False  # multispectral: reflectance panels and sun sensor
    use_panels: bool = True
    use_sun_sensor: bool = False
    export_las: bool = True
    export_kmz: bool = False  # Google Earth layer of the orthomosaic (NDVI for multispectral)
    preview_size: int = 2048  # largest side of the preview rasters Studio displays

    def to_job(self) -> dict:
        d = asdict(self)
        d["downscale"] = QUALITY[self.quality]
        d["filter_mode"] = FILTERING[self.filtering]
        return d


@dataclass
class Product:
    """One output of a products run. Rasters have a small preview GeoTIFF for display."""
    name: str  # "DSM", "DTM", "Orthomosaic", "NDVI", "Point cloud"
    kind: str  # "dem", "ortho", "index", "cloud"
    files: dict[str, str]  # role ("tif", "preview", "las", "ply", "kmz") -> file name in the products folder
    info: dict = field(default_factory=dict)  # resolution, size, bands, points, ...

    def path(self, out_dir: Path, role: str) -> Path | None:
        name = self.files.get(role)
        return Path(out_dir) / name if name else None


@dataclass
class ProductsResult:
    out_dir: Path
    info: dict = field(default_factory=dict)
    products: list[Product] = field(default_factory=list)

    def get(self, name: str) -> Product | None:
        return next((p for p in self.products if p.name == name), None)


def products_dir(align_dir: Path) -> Path:
    return Path(align_dir) / PRODUCTS


def build_products(align_dir: Path, settings: ProductSettings | None = None, bands: list[str] | None = None,
                   **kw) -> ProductsResult:
    """Build products from the alignment saved in align_dir/project.psx, into align_dir/Products.

    bands: the rig's band order, for the NDVI formula (B1..Bn).
    """
    align_dir = Path(align_dir).resolve()
    project = align_dir / "project.psx"
    if not project.is_file():
        raise FileNotFoundError(f"No Metashape project in {align_dir}: align the photos first")
    settings = settings or ProductSettings()
    out = products_dir(align_dir)
    job = {"task": "products", "project": str(project), "settings": settings.to_job(), "bands": bands or []}
    run_job(JOBS / "products.py", job, out, **kw)
    return read_products(out)


def read_products(out_dir: Path) -> ProductsResult:
    info = json.loads((Path(out_dir) / RESULT).read_text())
    prods = [Product(p["name"], p["kind"], p.get("files", {}), p.get("info", {})) for p in info.get("products", [])]
    return ProductsResult(Path(out_dir), info, prods)


def has_products(out_dir: Path) -> bool:
    f = Path(out_dir) / RESULT
    try:
        return f.is_file() and json.loads(f.read_text()).get("ok", False)
    except ValueError:
        return False
