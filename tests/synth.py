"""Write small synthetic drone images with real EXIF/XMP, for tests and demos."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from PIL import Image
from PIL.TiffImagePlugin import IFDRational as R, ImageFileDirectory_v2

MICASENSE_XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                 '<rdf:Description xmlns:Camera="http://pix4d.com/camera/1.0/" Camera:BandName="{band}" '
                 'Camera:RigCameraIndex="{idx}" Camera:CentralWavelength="{wl}"/></rdf:RDF></x:xmpmeta>')
DJI_XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
           'drone-dji:AbsoluteAltitude="+{abs_alt:.3f}" drone-dji:RelativeAltitude="+{rel_alt:.3f}"/>'
           '</rdf:RDF></x:xmpmeta>')
REDEDGE = [(1, "Blue", 475), (2, "Green", 560), (3, "Red", 668), (4, "NIR", 840), (5, "Red edge", 717)]


def _dms(v: float):
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    sec = Fraction((v - d - m / 60) * 3600).limit_denominator(100000)
    return (R(d), R(m), R(sec.numerator, sec.denominator))


def _r(v: float) -> R:
    f = Fraction(v).limit_denominator(1000)
    return R(f.numerator, f.denominator)


def _tags(make, model, lat, lon, alt, focal, f35=None, xres_per_cm=None):
    """(base tags, Exif sub-IFD, GPS sub-IFD) as plain dicts."""
    base = {0x010F: make, 0x0110: model}
    sub = {0x9003: "2023:04:21 12:00:00", 0x920A: _r(focal)}
    if f35:
        sub[0xA405] = f35
    if xres_per_cm:
        sub[0xA20E] = sub[0xA20F] = _r(xres_per_cm)  # Metashape wants both X and Y
        sub[0xA210] = 3
    gps = {1: "N" if lat >= 0 else "S", 2: _dms(lat), 3: "E" if lon >= 0 else "W", 4: _dms(lon),
           5: b"\x00", 6: _r(alt)}
    return base, sub, gps


def _jpeg_exif(*args, **kw) -> Image.Exif:
    base, sub, gps = _tags(*args, **kw)
    ex = Image.Exif()
    ex.update(base)
    ex.get_ifd(0x8769).update(sub)
    ex.get_ifd(0x8825).update(gps)
    return ex


def _tiff_info(*args, xmp: bytes | None = None, **kw) -> ImageFileDirectory_v2:
    base, sub, gps = _tags(*args, **kw)
    info = ImageFileDirectory_v2()
    for k, v in base.items():
        info[k] = v
    info[0x8769] = sub
    info[0x8825] = gps
    if xmp:
        info[700] = xmp
    return info


def flight_positions(n: int, lat0=49.2500, lon0=-123.0000, step=0.0002):
    """A small serpentine grid of positions."""
    cols = max(2, int(n ** 0.5))
    out = []
    for k in range(n):
        r, c = divmod(k, cols)
        c = c if r % 2 == 0 else cols - 1 - c
        out.append((lat0 + r * step, lon0 + c * step))
    return out


def make_micasense(root: Path, n_captures=4, sub="0000SET/000"):
    folder = root / sub
    folder.mkdir(parents=True, exist_ok=True)
    for k, (lat, lon) in enumerate(flight_positions(n_captures)):
        for idx, band, wl in REDEDGE:
            img = Image.new("I;16", (64, 48), 1000 * idx)
            xmp = MICASENSE_XMP.format(band=band, idx=idx - 1, wl=wl).encode()
            info = _tiff_info("MicaSense", "RedEdge-M", lat, lon, 120.0 + k, 5.5, xres_per_cm=266.7, xmp=xmp)
            img.save(folder / f"IMG_{k:04d}_{idx}.tif", tiffinfo=info)
    return folder


def make_dji(root: Path, n=3):
    root.mkdir(parents=True, exist_ok=True)
    for k, (lat, lon) in enumerate(flight_positions(n, lat0=41.29, lon0=1.70)):
        ex = _jpeg_exif("DJI", "M3M", lat, lon, 250.0, 12.29, f35=24)
        xmp = DJI_XMP.format(abs_alt=262.5 + k, rel_alt=12.0)
        Image.new("RGB", (80, 60), (90, 120, 60)).save(
            root / f"DJI_20230421120000_{k + 1:04d}_D.JPG", exif=ex, xmp=xmp.encode())
        for tok in ("MS_G", "MS_NIR"):
            img = Image.new("I;16", (40, 30), 500)
            img.save(root / f"DJI_20230421120000_{k + 1:04d}_{tok}.TIF",
                     tiffinfo=_tiff_info("DJI", "M3M", lat, lon, 250.0, 4.34))
    return root


def _noise_texture(w: int, h: int, seed: int):
    """Multi-scale noise: enough texture at every scale for feature matching."""
    import numpy as np
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w))
    for s, wt in ((2, 0.6), (8, 1.0), (32, 1.0), (128, 0.8)):
        small = rng.random((h // s + 2, w // s + 2)).astype("float32")
        acc += wt * np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BICUBIC))
    acc -= acc.min()
    return (255 * acc / acc.max()).astype("uint8")


def terrain(x, y, e0=491000.0, n0=5455000.0, relief=6.0):
    """Smooth hills around (e0, n0). Relief lets self-calibration separate focal length from height."""
    import numpy as np
    dx, dy = x - e0, y - n0
    return relief * (np.sin(dx / 11.0) * np.cos(dy / 9.0) + 0.5 * np.sin((dx + 2 * dy) / 23.0))


def make_textured_flight(root: Path, rows=3, cols=5, height=50.0, spacing=(15.0, 12.0),
                         size=(800, 600), f_px=700.0, pixel_mm=0.004, seed=1,
                         e0=491000.0, n0=5455000.0, crs="EPSG:32610", return_texture=False):
    """Nadir images of a textured, hilly ground (see terrain()), with GPS EXIF. Metashape aligns them.
    Image x runs grid east and image y grid south.

    Writes truth.csv with the true camera centres (name, x, y, z) in crs, ellipsoidal heights.
    Returns the list of (name, x, y, z); with return_texture, also the ground texture (rows x
    cols x 3, row 0 north) and its (left, top, pixel size).
    """
    import numpy as np
    from pyproj import Transformer

    root.mkdir(parents=True, exist_ok=True)
    w, h = size
    gsd = 0.05  # texture metres per pixel
    half = (w / 2 * height / f_px + 5, h / 2 * height / f_px + 5)
    xmin, ymax = e0 - half[0], n0 + half[1]
    tex_w = int(((cols - 1) * spacing[0] + 2 * half[0]) / gsd)
    tex_h = int(((rows - 1) * spacing[1] + 2 * half[1]) / gsd)
    tex = np.stack([_noise_texture(tex_w, tex_h, seed + k) for k in range(3)], axis=-1)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    truth = []
    for r in range(rows):
        for c in range(cols) if r % 2 == 0 else reversed(range(cols)):
            k = len(truth)
            x, y, z = e0 + c * spacing[0], n0 - r * spacing[1], height + 0.7 * (k % 3)
            # camera x = east, image y = south; intersect each pixel's ray with the terrain
            gz = np.zeros_like(u)
            for _ in range(20):  # fixed point; converges since slopes << ray steepness
                gx = x + (u - w / 2) * (z - gz) / f_px
                gy = y - (v - h / 2) * (z - gz) / f_px
                gz = terrain(gx, gy, e0, n0)
            ti = np.clip(((gx - xmin) / gsd).astype(int), 0, tex_w - 1)
            tj = np.clip(((ymax - gy) / gsd).astype(int), 0, tex_h - 1)
            name = f"SYN_{k:04d}.JPG"
            lon, lat = to_ll.transform(x, y)
            f35 = round(f_px * 43.27 / (w ** 2 + h ** 2) ** 0.5)
            ex = _jpeg_exif("Studio", "SynthCam", lat, lon, z, f_px * pixel_mm, f35=f35,
                            xres_per_cm=10 / pixel_mm)
            Image.fromarray(tex[tj, ti]).save(root / name, exif=ex, quality=92)
            truth.append((name, x, y, z))
    (root / "truth.csv").write_text("name,x,y,z\n" + "".join(f"{n},{x!r},{y!r},{z!r}\n" for n, x, y, z in truth))
    return (truth, tex, (xmin, ymax, gsd)) if return_texture else truth


GCP_CSV = """Label,Easting,Northing,Elevation,Description
GCP 1,500010.250,5454600.120,12.345,corner
2,500040.000,5454630.500,13.000,
3,500070.125,5454610.875,12.800,fence
"""
