"""Native radiometric & reflectance calibration + safe vectorized band-math / raster transforms.

Supports MicaSense RedEdge / Altum and DJI Mavic 3M EXIF + XMP radiometry purely in
NumPy + Pillow (no Metashape licence required):
  1. Black-level subtraction (TIFF BlackLevel / XMP BlackCurrent)
  2. Radial vignette polynomial correction: ``V(r) = 1 / (1 + sum_k c_k r^(k+1))``
  3. Row-gradient exposure & gain normalization -> physical radiance ``L(x, y)``
  4. Calibrated reflectance panel ROI scaling + optional DLS sun-sensor irradiance ratio
  5. Safe AST-validated spectral index / raster transform evaluation (NDVI, NDRE, GNDVI,
     SAVI, OSAVI, EVI2, or custom formulas over named bands).
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from .exif import _ratio, _xmp_bytes, parse_xmp

# Standard MicaSense / Metashape 16-bit reflectance scale: 32768 = 100% (1.0) reflectance
REFLECTANCE_U16_SCALE = 32768.0

# Typical calibrated reflectance panel albedos (RP04/RP06 defaults — user-editable in UI)
DEFAULT_PANEL_ALBEDO: dict[str, float] = {
    "Blue": 0.49,
    "Green": 0.49,
    "Green1": 0.49,
    "Green2": 0.49,
    "Red": 0.49,
    "RedEdge": 0.49,
    "NIR": 0.49,
}

# Built-in Metashape-style Raster Transform index presets
INDEX_PRESETS: dict[str, str] = {
    "NDVI": "(NIR - Red) / (NIR + Red)",
    "NDRE": "(NIR - RedEdge) / (NIR + RedEdge)",
    "GNDVI": "(NIR - Green) / (NIR + Green)",
    "SAVI": "1.5 * (NIR - Red) / (NIR + Red + 0.5)",
    "OSAVI": "(NIR - Red) / (NIR + Red + 0.16)",
    "EVI2": "2.5 * (NIR - Red) / (NIR + 2.4 * Red + 1.0)",
    "CIrededge": "(NIR / RedEdge) - 1.0",
    "CIgreen": "(NIR / Green) - 1.0",
}

_TAG_EXPOSURE = 0x829A
_TAG_ISO = 0x8827
_TAG_BLACK_LEVEL = 50714  # DNG/MicaSense BlackLevel TIFF tag


@dataclass(frozen=True)
class RadiometryMeta:
    path: str
    width: int
    height: int
    band: str = ""
    wavelength_nm: float | None = None
    bit_depth: int = 16
    black_level: float = 0.0  # in raw DN units (0..65535 for 16-bit)
    vignette_center: tuple[float, float] | None = None  # (cx, cy) in pixels
    vignette_poly: tuple[float, ...] = ()  # radial polynomial coefficients
    rad_a1: float = 1.0  # MicaSense RadiometricCalibration [a1, a2, a3]
    rad_a2: float = 0.0
    rad_a3: float = 0.0
    exposure_s: float = 1.0
    gain: float = 1.0
    irradiance: float | None = None  # DLS / sun-sensor spectral irradiance

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PanelCalibration:
    band: str
    panel_image: str
    known_albedo: float
    mean_radiance: float
    scale_factor: float  # reflectance = radiance * scale_factor * (ref_irrad / img_irrad)
    ref_irradiance: float | None = None
    roi: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x0, y0, x1, y1)

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_float_list(raw: str | None) -> tuple[float, ...]:
    if not raw:
        return ()
    vals = []
    for tok in re.split(r"[\s,;]+", raw.strip()):
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    return tuple(vals)


def _xmp_seq_floats(xmp_text: str, tag_suffix: str) -> tuple[float, ...]:
    """Extract floats from either attribute form or <rdf:Seq><rdf:li>...</rdf:li></rdf:Seq>."""
    m = re.search(
        rf"<[\w-]+:{re.escape(tag_suffix)}[^>]*>(.*?)</[\w-]+:{re.escape(tag_suffix)}>",
        xmp_text,
        re.S,
    )
    if not m:
        return ()
    body = m.group(1)
    items = re.findall(r"<rdf:li[^>]*>([^<]+)</rdf:li>", body)
    if items:
        out = []
        for it in items:
            try:
                out.append(float(it.strip()))
            except ValueError:
                pass
        return tuple(out)
    return _parse_float_list(body)


def read_radiometry_meta(path: Path, rel_path: str = "") -> RadiometryMeta:
    """Read MicaSense / DJI radiometric EXIF + XMP tags needed for reflectance calibration."""
    path = Path(path)
    with Image.open(path) as img:
        w, h = img.size
        mode = img.mode
        exif = img.getexif()
        sub = exif.get_ifd(0x8769)
        tag_v2 = getattr(img, "tag_v2", None)
        xmp_raw = _xmp_bytes(img)

    bit_depth = 16 if (mode.startswith("I;16") or mode == "I") else 8
    xmp_text = (xmp_raw.decode("utf-8", errors="ignore") if isinstance(xmp_raw, bytes)
                else (xmp_raw or ""))
    xmp = parse_xmp(xmp_text)

    band = xmp.get("Camera:BandName", "")
    wl_s = xmp.get("Camera:CentralWavelength")
    wl = float(wl_s) if wl_s and re.fullmatch(r"[\d.+-]+", wl_s) else None

    # Black level: TIFF 50714 (MicaSense) or XMP BlackLevel
    black = 0.0
    if tag_v2 is not None and _TAG_BLACK_LEVEL in tag_v2:
        bl = tag_v2[_TAG_BLACK_LEVEL]
        if isinstance(bl, (tuple, list)):
            vals = [_ratio(v) for v in bl]
            vals = [v for v in vals if v is not None]
            if vals:
                black = float(sum(vals) / len(vals))
        else:
            v = _ratio(bl)
            if v is not None:
                black = float(v)
    elif "drone-dji:BlackLevel" in xmp:
        vals = _parse_float_list(xmp["drone-dji:BlackLevel"])
        if vals:
            black = float(sum(vals) / len(vals))

    # Vignette center & polynomial (MicaSense Camera:VignettingCenter/Polynomial or DJI VignettingData)
    vc = _parse_float_list(xmp.get("Camera:VignettingCenter")) or _xmp_seq_floats(xmp_text, "VignettingCenter")
    if len(vc) < 2 and "drone-dji:CalibratedOpticalCenterX" in xmp and "drone-dji:CalibratedOpticalCenterY" in xmp:
        try:
            vc = (float(xmp["drone-dji:CalibratedOpticalCenterX"]),
                  float(xmp["drone-dji:CalibratedOpticalCenterY"]))
        except ValueError:
            vc = ()
    vig_center = (vc[0], vc[1]) if len(vc) >= 2 else None

    vig_poly = (
        _parse_float_list(xmp.get("Camera:VignettingPolynomial"))
        or _xmp_seq_floats(xmp_text, "VignettingPolynomial")
        or _parse_float_list(xmp.get("drone-dji:VignettingData"))
    )

    # Radiometric calibration a1, a2, a3
    rad_cal = (
        _parse_float_list(xmp.get("Camera:RadiometricCalibration"))
        or _xmp_seq_floats(xmp_text, "RadiometricCalibration")
    )
    a1 = rad_cal[0] if len(rad_cal) >= 1 and rad_cal[0] > 0 else 1.0
    a2 = rad_cal[1] if len(rad_cal) >= 2 else 0.0
    a3 = rad_cal[2] if len(rad_cal) >= 3 else 0.0

    # Exposure time (s) and gain
    exp_s = _ratio(sub.get(_TAG_EXPOSURE))
    if not exp_s and "drone-dji:ExposureTime" in xmp:
        try:
            # DJI stores microseconds or seconds; values > 10 are microseconds
            v = float(xmp["drone-dji:ExposureTime"])
            exp_s = v * 1e-6 if v > 10.0 else v
        except ValueError:
            exp_s = None
    exp_s = float(exp_s) if exp_s and exp_s > 0 else 1.0

    iso = _ratio(sub.get(_TAG_ISO))
    gain = float(iso) / 100.0 if iso and iso > 0 else 1.0
    if "drone-dji:SensorGain" in xmp:
        try:
            g = float(xmp["drone-dji:SensorGain"])
            if g > 0:
                gain = g
        except ValueError:
            pass
    if "drone-dji:SensorGainAdjustment" in xmp:
        try:
            ga = float(xmp["drone-dji:SensorGainAdjustment"])
            if ga > 0:
                gain *= ga
        except ValueError:
            pass

    # Sun-sensor / DLS irradiance
    irrad = None
    for key in ("DLS:SpectralIrradiance", "Camera:Irradiance", "drone-dji:Irradiance"):
        if key in xmp:
            try:
                v = float(xmp[key])
                if v > 0:
                    irrad = v
                    break
            except ValueError:
                pass

    return RadiometryMeta(
        path=rel_path or path.name,
        width=w,
        height=h,
        band=band,
        wavelength_nm=wl,
        bit_depth=bit_depth,
        black_level=black,
        vignette_center=vig_center,
        vignette_poly=vig_poly,
        rad_a1=a1,
        rad_a2=a2,
        rad_a3=a3,
        exposure_s=exp_s,
        gain=gain,
        irradiance=irrad,
    )


import functools


@functools.lru_cache(maxsize=32)
def _vignette_map_cached(
    height: int,
    width: int,
    center: tuple[float, float] | None,
    poly_key: tuple[float, ...],
) -> np.ndarray:
    if not poly_key:
        arr = np.ones((height, width), dtype=np.float32)
        arr.setflags(write=False)
        return arr
    cx, cy = center if center is not None else (width * 0.5, height * 0.5)
    y = np.arange(height, dtype=np.float32) - np.float32(cy)
    x = np.arange(width, dtype=np.float32) - np.float32(cx)
    r = np.hypot(x[None, :], y[:, None])
    # Horner evaluation for 1 + r*(c0 + r*(c1 + ...))
    acc = np.zeros_like(r)
    for c in reversed(poly_key):
        acc += np.float32(c)
        acc *= r
    acc += np.float32(1.0)
    np.maximum(acc, np.float32(0.05), out=acc)
    np.divide(np.float32(1.0), acc, out=acc)
    acc.setflags(write=False)
    return acc


def vignette_map(height: int, width: int, center: tuple[float, float] | None,
                 poly: Sequence[float]) -> np.ndarray:
    """Compute multiplicative vignette correction factor ``1 / k(r)`` (float32, shape HxW).

    Uses MicaSense / DJI radial model: ``k(r) = 1 + c0*r + c1*r^2 + ... + c_{n-1}*r^n``,
    returning ``1 / k(r)`` (clipped safely so a bad polynomial never divides by zero).
    """
    c_key = (float(center[0]), float(center[1])) if center is not None else None
    p_key = tuple(float(c) for c in poly) if poly else ()
    return _vignette_map_cached(int(height), int(width), c_key, p_key)


def raw_to_radiance(raw: np.ndarray, meta: RadiometryMeta,
                    vig: np.ndarray | None = None) -> np.ndarray:
    """Convert raw single-band sensor DN array to physical radiance (float32).

    Implements the MicaSense radiometric calibration model:
      ``L = V(x,y) * (a1 / g) * ((DN - DN_black) / DN_max) / (t_e + a2*y - a3*t_e*y)``
    """
    arr = np.asarray(raw)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h, w = arr.shape
    out = np.array(arr, dtype=np.float32, copy=True)
    if meta.black_level != 0.0:
        out -= np.float32(meta.black_level)
    np.maximum(out, np.float32(0.0), out=out)

    if vig is None:
        vig = vignette_map(h, w, meta.vignette_center, meta.vignette_poly)

    dn_max = 65535.0 if meta.bit_depth >= 12 else 255.0
    base_scale = np.float32(meta.rad_a1 / (max(meta.gain, 1e-9) * dn_max))

    # Row-gradient rolling-shutter exposure term (1D column vector, fused with scalar gain)
    t_e = np.float32(max(meta.exposure_s, 1e-9))
    if meta.rad_a2 != 0.0 or meta.rad_a3 != 0.0:
        rows = np.arange(h, dtype=np.float32)[:, None]
        row_denom = np.maximum(
            t_e + np.float32(meta.rad_a2 - meta.rad_a3 * float(t_e)) * rows,
            np.float32(1e-9),
        )
        out *= (base_scale / row_denom)
    else:
        out *= (base_scale / t_e)

    out *= vig
    return out


def calibrate_panel_factor(
    panel_path: Path,
    known_albedo: float,
    *,
    band: str = "",
    roi: tuple[int, int, int, int] | None = None,
) -> PanelCalibration:
    """Measure a calibrated reflectance panel image and derive the radiance->reflectance factor.

    ``roi`` is ``(x0, y0, x1, y1)`` in pixels; when omitted, uses the central 20% box.
    """
    if not (0.0 < known_albedo <= 1.0):
        raise ValueError(f"Panel albedo must be in (0, 1], got {known_albedo}")
    panel_path = Path(panel_path)
    meta = read_radiometry_meta(panel_path)
    with Image.open(panel_path) as img:
        arr = np.asarray(img)
    rad = raw_to_radiance(arr, meta)
    h, w = rad.shape
    if roi is None:
        mx, my = max(1, int(w * 0.40)), max(1, int(h * 0.40))
        roi = (mx, my, max(mx + 1, w - mx), max(my + 1, h - my))
    x0, y0, x1, y1 = roi
    x0, y0 = max(0, min(w - 1, int(x0))), max(0, min(h - 1, int(y0)))
    x1, y1 = max(x0 + 1, min(w, int(x1))), max(y0 + 1, min(h, int(y1)))
    patch = rad[y0:y1, x0:x1]
    mean_rad = float(np.mean(patch))
    if mean_rad <= 0.0:
        raise ValueError(f"Panel ROI in {panel_path.name} has zero radiance")
    factor = known_albedo / mean_rad
    return PanelCalibration(
        band=band or meta.band or "Band",
        panel_image=panel_path.name,
        known_albedo=float(known_albedo),
        mean_radiance=mean_rad,
        scale_factor=factor,
        ref_irradiance=meta.irradiance,
        roi=(x0, y0, x1, y1),
    )


def radiance_to_reflectance(
    rad: np.ndarray,
    cal: PanelCalibration,
    *,
    img_irradiance: float | None = None,
    use_sun_sensor: bool = True,
) -> np.ndarray:
    """Scale radiance to reflectance in [0, 2.0] with optional DLS sun-sensor compensation."""
    factor = cal.scale_factor
    if use_sun_sensor and cal.ref_irradiance and img_irradiance and img_irradiance > 0:
        factor *= (cal.ref_irradiance / img_irradiance)
    return np.clip(rad * np.float32(factor), np.float32(0.0), np.float32(2.0))


def calibrate_band_images(
    root: Path,
    rel_paths: Sequence[str],
    cal: PanelCalibration,
    out_dir: Path,
    *,
    use_sun_sensor: bool = True,
    workers: int | None = None,
    progress: Callable[[int, int, str], bool] | None = None,
) -> tuple[list[Path], list[str]]:
    """Batch-calibrate single-band images into 16-bit reflectance TIFFs (32768 = 100%)."""
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vig_cache: dict[tuple, np.ndarray] = {}

    def _one(rel: str) -> tuple[Path | None, str | None]:
        try:
            src = root / rel
            meta = read_radiometry_meta(src, rel_path=rel)
            vkey = (meta.height, meta.width, meta.vignette_center, meta.vignette_poly)
            vig = vig_cache.get(vkey)
            if vig is None:
                vig = vignette_map(meta.height, meta.width, meta.vignette_center, meta.vignette_poly)
                vig_cache[vkey] = vig
            with Image.open(src) as img:
                arr = np.asarray(img)
            rad = raw_to_radiance(arr, meta, vig=vig)
            refl = radiance_to_reflectance(
                rad, cal, img_irradiance=meta.irradiance, use_sun_sensor=use_sun_sensor,
            )
            u16 = np.clip(np.rint(refl * REFLECTANCE_U16_SCALE), 0, 65535).astype(np.uint16)
            dest = out_dir / (Path(rel).stem + "_refl.tif")
            Image.fromarray(u16).save(dest)
            return dest, None
        except Exception as e:
            return None, f"{rel}: {e}"

    written: list[Path] = []
    errors: list[str] = []
    n = len(rel_paths)
    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if n_workers <= 1 or n <= 2:
        for i, rel in enumerate(rel_paths):
            if progress and progress(i, n, rel) is False:
                break
            dest, err = _one(rel)
            if err:
                errors.append(err)
            elif dest:
                written.append(dest)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_one, rel): rel for rel in rel_paths}
            for i, fut in enumerate(as_completed(futs)):
                rel = futs[fut]
                dest, err = fut.result()
                if err:
                    errors.append(err)
                elif dest:
                    written.append(dest)
                if progress and progress(i, n, rel) is False:
                    for p in futs:
                        p.cancel()
                    break

    # Persist calibration metadata next to outputs
    (out_dir / "reflectance_calibration.json").write_text(
        json.dumps({"version": 1, "calibration": cal.to_dict(), "use_sun_sensor": use_sun_sensor,
                    "scale_u16": REFLECTANCE_U16_SCALE, "count": len(written)}, indent=2) + "\n",
        encoding="utf-8",
    )
    return sorted(written), errors


# ---------------- Safe AST-Validated Spectral Index / Band-Math Engine ----------------

_SAFE_FUNCS: dict[str, Callable] = {
    "abs": np.abs,
    "sqrt": np.sqrt,
    "clip": np.clip,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "log": np.log,
}


def evaluate_band_math(expr: str, bands: Mapping[str, np.ndarray]) -> np.ndarray:
    """Safely evaluate a band-math expression (e.g. ``(NIR - Red) / (NIR + Red)``) on NumPy arrays.

    Uses Python's ``ast`` parser with a strict whitelist of arithmetic nodes and safe NumPy
    ufuncs (never ``eval()``). Division by zero yields ``NaN`` rather than raising.
    """
    expr = expr.strip()
    if not expr:
        raise ValueError("Empty band-math expression")
    tree = ast.parse(expr, mode="eval")
    env = {k: np.asarray(v, dtype=np.float32) for k, v in bands.items()}
    # Case-insensitive fallback lookup
    env_ci = {k.lower(): arr for k, arr in env.items()}

    def _eval(node: ast.AST):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return np.float32(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id.lower() in env_ci:
                return env_ci[node.id.lower()]
            raise ValueError(f"Unknown band name {node.id!r}; available: {sorted(env)}")
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            a, b = _eval(node.left), _eval(node.right)
            with np.errstate(divide="ignore", invalid="ignore"):
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.Div):
                    if np.ndim(a) == 0 and np.ndim(b) == 0:
                        return np.float32(a / b) if b != 0 else np.float32(np.nan)
                    shape = np.broadcast_shapes(np.shape(a), np.shape(b))
                    out_div = np.full(shape, np.float32(np.nan), dtype=np.float32)
                    return np.divide(a, b, out=out_div, where=(b != 0))
                if isinstance(node.op, ast.Pow):
                    return np.power(a, b)
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Function {node.func.id!r} is not permitted in band math")
            args = [_eval(a) for a in node.args]
            return fn(*args)
        raise ValueError(f"Disallowed expression syntax: {type(node).__name__}")

    out = np.asarray(_eval(tree), dtype=np.float32)
    return out
