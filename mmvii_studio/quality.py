"""Native image quality estimation (Metashape AnalyzeImages work-alike).

Computes a fast, deterministic sharpness score per image using pure NumPy + Pillow
so blurry frames can be spotted and disabled before tie-point matching and alignment.

Scores follow Metashape's intuitive scale:
  - >= 0.70 : sharp, well-textured frame
  - 0.50–0.70 : acceptable (Metashape's classic cutoff is 0.50)
  - < 0.50 : soft / motion-blurred / low-detail frame
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

DEFAULT_QUALITY_THRESHOLD = 0.50
_WORKING_MAX_SIDE = 1024


@dataclass(frozen=True)
class ImageQuality:
    path: str
    score: float  # Metashape-like sharpness score (0.0 .. ~1.0+)
    laplacian_std: float  # high-frequency second-derivative energy (0..1 normalized units)
    tenengrad_p95: float  # 95th-percentile Sobel gradient magnitude (0..1 normalized units)
    high_freq_ratio: float  # ratio of full-res to 2x-blurred gradient energy (blur invariant)
    clipped_frac: float  # fraction of near-black or near-saturated pixels
    width: int
    height: int

    def to_dict(self) -> dict:
        return asdict(self)


def _load_gray_float(path: Path, max_side: int = _WORKING_MAX_SIDE) -> tuple[np.ndarray, int, int]:
    """Load an 8-bit or 16-bit image as float32 luminance in [0, 1], preserving original size."""
    with Image.open(path) as img:
        w, h = img.size
        scale = min(1.0, max_side / max(w, h, 1))
        if scale < 1.0:
            tw = max(8, int(round(w * scale)))
            th = max(8, int(round(h * scale)))
            # Use libjpeg DCT-domain grayscale downscale when available (3-4x faster JPEG decode)
            if img.format == "JPEG" and img.mode in ("RGB", "L", "YCbCr"):
                img.draft("L", (tw, th))
            work = img.resize((tw, th), Image.Resampling.BILINEAR) if img.size != (tw, th) else img.copy()
        else:
            if img.format == "JPEG" and img.mode in ("RGB", "YCbCr"):
                img.draft("L", (w, h))
            work = img.copy()

    arr = np.asarray(work)
    if arr.ndim == 3:
        arr = arr[..., :3].astype(np.float32)
        gray = (
            np.float32(0.299) * arr[..., 0]
            + np.float32(0.587) * arr[..., 1]
            + np.float32(0.114) * arr[..., 2]
        )
        denom = np.float32(255.0) if np.asarray(work).dtype == np.uint8 else np.float32(max(float(gray.max()), 1.0))
        gray /= denom
        np.clip(gray, np.float32(0.0), np.float32(1.0), out=gray)
        return gray, w, h

    gray = arr.astype(np.float32)
    if arr.dtype == np.uint8:
        gray *= np.float32(1.0 / 255.0)
    elif arr.dtype == np.uint16 or work.mode.startswith("I;16"):
        peak = float(np.percentile(gray, 99.5)) if gray.size else 1.0
        denom = np.float32(65535.0 if peak > 4096.0 else max(peak, 1.0))
        gray /= denom
        np.clip(gray, np.float32(0.0), np.float32(1.0), out=gray)
    else:
        lo, hi = float(gray.min()), float(gray.max())
        gray = (gray - np.float32(lo)) / np.float32(hi - lo) if hi > lo else np.zeros_like(gray)
    return gray, w, h


def _sobel_mag(g: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude normalized by 4 so a unit step edge has magnitude ~1."""
    if g.shape[0] < 3 or g.shape[1] < 3:
        return np.zeros_like(g)
    two = np.float32(2.0)
    qtr = np.float32(0.25)
    gx = (
        (g[:-2, 2:] - g[:-2, :-2])
        + two * (g[1:-1, 2:] - g[1:-1, :-2])
        + (g[2:, 2:] - g[2:, :-2])
    )
    gx *= qtr
    gy = (
        (g[2:, :-2] - g[:-2, :-2])
        + two * (g[2:, 1:-1] - g[:-2, 1:-1])
        + (g[2:, 2:] - g[:-2, 2:])
    )
    gy *= qtr
    return np.hypot(gx, gy)


def _laplacian(g: np.ndarray) -> np.ndarray:
    if g.shape[0] < 3 or g.shape[1] < 3:
        return np.zeros_like(g)
    return (
        g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        - np.float32(4.0) * g[1:-1, 1:-1]
    )


def _box_blur_3x3(g: np.ndarray) -> np.ndarray:
    if g.shape[0] < 3 or g.shape[1] < 3:
        return g
    # Separable 1x3 then 3x1 box sum: 4 additions instead of 8
    h = g[:, :-2] + g[:, 1:-1] + g[:, 2:]
    out = h[:-2, :] + h[1:-1, :] + h[2:, :]
    out *= np.float32(1.0 / 9.0)
    return out


def estimate_image_quality(path: Path, rel_path: str = "") -> ImageQuality:
    """Compute a Metashape-style sharpness quality score for one image.

    Combines absolute edge sharpness (Sobel 95th percentile & Laplacian std) with the
    ratio of sharp-to-blurred gradient energy. Using both catches:
      - uniformly flat / featureless images (low absolute gradient)
      - out-of-focus / motion-blurred images of high-contrast scenes (low sharp/blurred ratio)
    """
    gray, w, h = _load_gray_float(path)
    if gray.size == 0 or gray.shape[0] < 6 or gray.shape[1] < 6:
        return ImageQuality(rel_path or path.name, 0.0, 0.0, 0.0, 0.0, 0.0, w, h)

    clipped = float(np.mean((gray <= 0.004) | (gray >= 0.996)))
    grad = _sobel_mag(gray)
    lap = _laplacian(gray)
    ten_p95 = float(np.percentile(grad, 95))
    lap_std = float(np.std(lap))

    # Compare original high-frequency gradient energy against a 3x3 smoothed version.
    # For a crisp image, smoothing drops the 95th-percentile gradient noticeably (ratio > 1.4);
    # for an already blurred image, one more 3x3 box blur barely changes it (ratio ~ 1.0).
    grad_blur = _sobel_mag(_box_blur_3x3(gray))
    ten_blur = float(np.percentile(grad_blur, 95)) if grad_blur.size else 0.0
    hf_ratio = (ten_p95 / max(ten_blur, 1e-6)) if ten_p95 > 1e-5 else 0.0

    # Map both components smoothly onto [0, 1.1] matching Metashape's 0.5 cutoff:
    # - texture_factor saturates toward 1 once ten_p95 >= ~0.06 and lap_std >= ~0.02
    # - focus_factor maps hf_ratio in [1.0, 1.8] onto [0.15, 1.0]
    texture_factor = 1.0 - math.exp(-(ten_p95 / 0.06 + lap_std / 0.03))
    focus_factor = max(0.0, min(1.05, 0.15 + 0.90 * (hf_ratio - 1.0) / 0.70))
    # Penalize heavily clipped frames (>25% clipped) mildly
    exposure_factor = max(0.5, 1.0 - max(0.0, clipped - 0.25))
    score = round(float(texture_factor * focus_factor * exposure_factor), 3)

    return ImageQuality(
        path=rel_path or path.name,
        score=score,
        laplacian_std=round(lap_std, 5),
        tenengrad_p95=round(ten_p95, 5),
        high_freq_ratio=round(hf_ratio, 4),
        clipped_frac=round(clipped, 4),
        width=w,
        height=h,
    )


def analyze_images(
    root: Path,
    rel_paths: list[str],
    progress: Callable[[int, int, str], bool] | None = None,
    *,
    workers: int | None = None,
) -> tuple[dict[str, ImageQuality], list[str]]:
    """Score a list of project-relative image paths. Returns ({path: ImageQuality}, errors).

    Pillow image decoding and NumPy Sobel/Laplacian kernels release the GIL, so a small
    thread pool scales cleanly across CPU cores without multiprocessing startup overhead.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    root = Path(root)
    results: dict[str, ImageQuality] = {}
    errors: list[str] = []
    n = len(rel_paths)
    if n == 0:
        return results, errors

    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if n_workers <= 1 or n <= 2:
        for i, rel in enumerate(rel_paths):
            if progress and progress(i, n, rel) is False:
                break
            try:
                results[rel] = estimate_image_quality(root / rel, rel_path=rel)
            except Exception as e:
                errors.append(f"{rel}: {e}")
        return results, errors

    def _one(rel: str) -> tuple[str, ImageQuality | None, str | None]:
        try:
            return rel, estimate_image_quality(root / rel, rel_path=rel), None
        except Exception as e:
            return rel, None, f"{rel}: {e}"

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_one, rel) for rel in rel_paths]
        for i, fut in enumerate(as_completed(futs)):
            rel, q, err = fut.result()
            if err is not None:
                errors.append(err)
            elif q is not None:
                results[rel] = q
            if progress and progress(i, n, rel) is False:
                for pending in futs:
                    pending.cancel()
                break
    return results, errors


def quality_report_path(root: Path) -> Path:
    return Path(root) / "Studio-Quality" / "quality.json"


def save_quality_report(root: Path, results: dict[str, ImageQuality]) -> Path:
    dest = quality_report_path(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "images": {k: v.to_dict() for k, v in sorted(results.items())}}
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def load_quality_report(root: Path) -> dict[str, ImageQuality]:
    path = quality_report_path(root)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, ImageQuality] = {}
    for k, d in data.get("images", {}).items():
        try:
            out[k] = ImageQuality(**d)
        except TypeError:
            continue
    return out
