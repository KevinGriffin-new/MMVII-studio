"""Per-image binary masks and automatic background-difference masking for turntable/close-range shoots.

Unlocks Agisoft Metashape's "Import Masks -> From Background" workflow (such as the
*Witcher* turntable sample dataset) where a blank studio background photo is diffed
against every turntable image so background features are ignored during tie-point
matching, alignment, and orthorectification.

Convention (matching Metashape & COLMAP):
  - Saved as 8-bit grayscale PNGs under ``<project_root>/Studio-Masks/<stem>_mask.png``.
  - ``255`` (``True``) = keep / valid foreground pixel.
  - ``0``   (``False``) = masked-out / ignored background pixel.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import dense as densemod
from . import tiepoints as tpmod

MASKS_DIR = "Studio-Masks"


@dataclass(frozen=True)
class BackgroundMaskConfig:
    """Parameters for automatic background-difference mask generation."""
    tolerance: float = 28.0          # RGB/Lab-like difference threshold (0..255 scale)
    shadow_tolerant: bool = True     # Downweight pure brightness/shadow changes vs color/chroma shifts
    chroma_weight: float = 1.6       # Emphasis on chromaticity difference when shadow_tolerant=True
    morph_open_px: int = 2           # Remove isolated background noise speckles
    morph_close_px: int = 4          # Fill small holes inside the foreground object
    erode_px: int = 0                # Optional final erosion to trim background halo fringes
    keep_largest_component: bool = False  # Keep only the largest foreground connected component
    invert: bool = False             # Invert mask (keep background instead of foreground)


@dataclass(frozen=True)
class MaskStats:
    image: str
    mask_path: str
    width: int
    height: int
    valid_pixels: int
    total_pixels: int

    @property
    def valid_pct(self) -> float:
        return 100.0 * self.valid_pixels / max(1, self.total_pixels)


def _morph_binary_box_sum(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(H*W) sum of True pixels in each edge-padded (2*radius+1)^2 window via int32 integral image."""
    r = int(radius)
    k = 2 * r + 1
    padded = np.pad(mask.astype(np.int32, copy=False), ((r, r), (r, r)), mode="edge")
    h_p, w_p = padded.shape
    ii = np.zeros((h_p + 1, w_p + 1), dtype=np.int32)
    np.cumsum(padded, axis=0, dtype=np.int32, out=ii[1:, 1:])
    np.cumsum(ii[1:, 1:], axis=1, dtype=np.int32, out=ii[1:, 1:])
    return ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]


def _morph_binary_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    k = 2 * int(radius) + 1
    return _morph_binary_box_sum(mask, radius) == (k * k)


def _morph_binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    return _morph_binary_box_sum(mask, radius) > 0


def _keep_largest_cc(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected True component in a 2D boolean mask (pure Python/NumPy)."""
    h, w = mask.shape
    if not mask.any():
        return mask.copy()
    # Downsample slightly only if huge? No, exact 4-connected BFS on a flat uint8 array is fast
    # when we only iterate over True pixels, and typical masks are <= few Mpx.
    visited = np.zeros((h, w), dtype=np.bool_)
    best_pixels: list[tuple[int, int]] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        comp: list[tuple[int, int]] = []
        q: deque[tuple[int, int]] = deque([(y0, x0)])
        visited[y0, x0] = True
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            if y > 0 and mask[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = True
                q.append((y - 1, x))
            if y + 1 < h and mask[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = True
                q.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = True
                q.append((y, x - 1))
            if x + 1 < w and mask[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = True
                q.append((y, x + 1))
        if len(comp) > len(best_pixels):
            best_pixels = comp
    out = np.zeros((h, w), dtype=np.bool_)
    if best_pixels:
        by, bx = zip(*best_pixels)
        out[np.asarray(by), np.asarray(bx)] = True
    return out


def _read_rgb_f32(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def compute_mask_from_background_arrays(
    img_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    cfg: BackgroundMaskConfig | None = None,
) -> np.ndarray:
    """Compute a 2D boolean foreground mask (True = keep, False = masked background) from RGB arrays."""
    c = cfg or BackgroundMaskConfig()
    a = np.asarray(img_rgb, dtype=np.float32)
    b = np.asarray(bg_rgb, dtype=np.float32)
    if a.shape[:2] != b.shape[:2]:
        pil_b = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8), "RGB").resize(
            (a.shape[1], a.shape[0]), Image.Resampling.BILINEAR
        )
        b = np.asarray(pil_b, dtype=np.float32)

    ar, ag, ab = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    br, bg, bb = b[:, :, 0], b[:, :, 1], b[:, :, 2]
    inv3 = np.float32(1.0 / 3.0)

    dr = ar - br
    dg = ag - bg
    db = ab - bb
    rgb_dist = np.sqrt((dr * dr + dg * dg + db * db) * inv3)

    if c.shadow_tolerant:
        # Project out pure multiplicative brightness scaling (shadows on a turntable backdrop)
        b_sq = br * br + bg * bg + bb * bb
        norm_b = np.sqrt(b_sq) + np.float32(1e-3)
        dot = ar * br + ag * bg + ab * bb
        scale = np.clip(dot / (norm_b * norm_b), np.float32(0.35), np.float32(1.35))
        cr = ar - br * scale
        cg = ag - bg * scale
        cb = ab - bb * scale
        chroma_dist = np.sqrt((cr * cr + cg * cg + cb * cb) * inv3)
        lum_dist = np.abs((dr + dg + db) * inv3)
        score = np.maximum(np.float32(c.chroma_weight) * chroma_dist, np.float32(0.55) * lum_dist)
        np.maximum(score, np.float32(0.65) * rgb_dist, out=score)
    else:
        score = rgb_dist

    fg = score >= np.float32(c.tolerance)
    if c.morph_open_px > 0:
        fg = _morph_binary_dilate(_morph_binary_erode(fg, c.morph_open_px), c.morph_open_px)
    if c.morph_close_px > 0:
        fg = _morph_binary_erode(_morph_binary_dilate(fg, c.morph_close_px), c.morph_close_px)
    if c.erode_px > 0:
        fg = _morph_binary_erode(fg, c.erode_px)
    if c.keep_largest_component:
        fg = _keep_largest_cc(fg)
    if c.invert:
        fg = ~fg
    return fg


def generate_mask_from_background(
    image_path: Path,
    background_path: Path,
    cfg: BackgroundMaskConfig | None = None,
) -> np.ndarray:
    """Compute a 2D boolean foreground mask comparing ``image_path`` against ``background_path``."""
    return compute_mask_from_background_arrays(_read_rgb_f32(Path(image_path)), _read_rgb_f32(Path(background_path)), cfg)


def mask_from_polygons(
    width: int,
    height: int,
    polygons: Sequence[Sequence[tuple[float, float]]],
    *,
    mode: str = "exclude",
) -> np.ndarray:
    """Create a 2D boolean mask from image-space pixel polygons.

    ``mode='exclude'`` masks OUT the polygon interiors (False inside, True outside);
    ``mode='include'`` keeps ONLY the polygon interiors (True inside, False outside).
    """
    m = mode.strip().lower()
    if m not in ("exclude", "include"):
        raise ValueError(f"Unsupported mask mode {mode!r}; expected 'exclude' or 'include'")
    canvas = Image.new("L", (int(width), int(height)), 255 if m == "exclude" else 0)
    draw = ImageDraw.Draw(canvas)
    fill = 0 if m == "exclude" else 255
    for poly in polygons:
        if len(poly) >= 3:
            draw.polygon([(float(x), float(y)) for x, y in poly], fill=fill)
    return np.asarray(canvas) > 127


def mask_from_border_margin(width: int, height: int, margin_px: int) -> np.ndarray:
    """Create a 2D boolean mask that masks out a ``margin_px`` border around the image frame."""
    m = max(0, int(margin_px))
    out = np.zeros((int(height), int(width)), dtype=np.bool_)
    if 2 * m < height and 2 * m < width:
        out[m:height - m, m:width - m] = True
    return out


class MaskStore:
    """Persistent per-image binary masks stored under ``<project_root>/Studio-Masks/``."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.folder = self.root / MASKS_DIR

    def mask_path_for(self, image_rel_or_name: str) -> Path:
        stem = Path(image_rel_or_name).stem
        return self.folder / f"{stem}_mask.png"

    def has_mask(self, image_rel_or_name: str) -> bool:
        return self.mask_path_for(image_rel_or_name).is_file()

    def save_mask(self, image_rel_or_name: str, mask: np.ndarray) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        dest = self.mask_path_for(image_rel_or_name)
        arr = (np.asarray(mask, dtype=np.bool_).astype(np.uint8)) * 255
        Image.fromarray(arr, mode="L").save(dest, optimize=True)
        return dest

    def get_mask(self, image_rel_or_name: str) -> np.ndarray | None:
        p = self.mask_path_for(image_rel_or_name)
        if not p.is_file():
            return None
        with Image.open(p) as im:
            return np.asarray(im.convert("L")) > 127

    def remove_mask(self, image_rel_or_name: str) -> bool:
        p = self.mask_path_for(image_rel_or_name)
        if p.is_file():
            p.unlink()
            return True
        return False

    def list_mask_files(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return sorted(self.folder.glob("*_mask.png"))


def generate_masks_from_background_batch(
    root: Path,
    image_paths: Sequence[str],
    background_path: Path,
    cfg: BackgroundMaskConfig | None = None,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    workers: int | None = None,
) -> list[MaskStats]:
    """Generate and persist background-difference masks for a batch of project images."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    root = Path(root).resolve()
    bg_path = Path(background_path).resolve()
    if not bg_path.is_file():
        raise FileNotFoundError(f"Background image not found: {bg_path}")
    bg_rgb = _read_rgb_f32(bg_path)
    store = MaskStore(root)

    work_items: list[tuple[str, Path]] = []
    for rel in image_paths:
        img_p = (root / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
        if img_p == bg_path or not img_p.is_file():
            continue
        work_items.append((rel, img_p))

    total = len(image_paths)
    if not work_items:
        return []

    def _process(item: tuple[str, Path]) -> MaskStats:
        rel, img_p = item
        mask = compute_mask_from_background_arrays(_read_rgb_f32(img_p), bg_rgb, cfg)
        mpath = store.save_mask(rel, mask)
        return MaskStats(
            image=rel,
            mask_path=str(mpath),
            width=int(mask.shape[1]),
            height=int(mask.shape[0]),
            valid_pixels=int(mask.sum()),
            total_pixels=int(mask.size),
        )

    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    stats: list[MaskStats] = []
    if n_workers <= 1 or len(work_items) <= 2:
        for idx, item in enumerate(work_items, 1):
            st = _process(item)
            stats.append(st)
            if on_progress is not None:
                on_progress(idx, total, st.image)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for idx, st in enumerate(pool.map(_process, work_items), 1):
                stats.append(st)
                if on_progress is not None:
                    on_progress(idx, total, st.image)
    return stats


def import_masks_folder(
    root: Path,
    masks_dir: Path,
    image_paths: Sequence[str],
    *,
    suffixes: Sequence[str] = ("_mask.png", ".png", "_mask.bmp", ".bmp", "_mask.tif", ".tif"),
) -> int:
    """Import pre-existing binary mask files from ``masks_dir`` into ``Studio-Masks/``."""
    root = Path(root).resolve()
    mdir = Path(masks_dir).resolve()
    if not mdir.is_dir():
        raise FileNotFoundError(f"Masks folder not found: {mdir}")
    store = MaskStore(root)
    imported = 0
    for rel in image_paths:
        stem = Path(rel).stem
        cand = next((mdir / f"{stem}{suf}" for suf in suffixes if (mdir / f"{stem}{suf}").is_file()), None)
        if cand is None:
            continue
        with Image.open(cand) as im:
            mask = np.asarray(im.convert("L")) > 127
        store.save_mask(rel, mask)
        imported += 1
    return imported


def filter_keypoints_with_mask(uv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return a boolean array of length ``N`` indicating which ``(u, v)`` pixel coordinates fall
    on valid (unmasked, ``True``) pixels of ``mask``."""
    pts = np.asarray(uv, dtype=np.float64)
    if pts.size == 0:
        return np.zeros(0, dtype=np.bool_)
    h, w = mask.shape
    ui = np.floor(pts[:, 0]).astype(np.int32)
    vi = np.floor(pts[:, 1]).astype(np.int32)
    in_bounds = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    keep = np.zeros(len(pts), dtype=np.bool_)
    keep[in_bounds] = mask[vi[in_bounds], ui[in_bounds]]
    return keep


def filter_tiepoints_with_masks(
    tp_set: tpmod.TiePointSet,
    root: Path,
    *,
    min_observations: int = 2,
    new_name: str | None = None,
) -> tuple[tpmod.TiePointSet, dict[str, int]]:
    """Remove tie-point observations that land on masked-out (``0``) pixels in ``Studio-Masks/``.

    Tracks with fewer than ``min_observations`` surviving views are dropped.
    """
    store = MaskStore(root)
    cache: dict[str, np.ndarray | None] = {}

    def _mask_for(img_name: str) -> np.ndarray | None:
        if img_name not in cache:
            cache[img_name] = store.get_mask(img_name)
        return cache[img_name]

    kept_tracks: list[tpmod.TiePointTrack] = []
    obs_before = 0
    obs_removed = 0
    tracks_dropped = 0
    for tr in tp_set.tracks:
        obs_before += len(tr.obs)
        surv: list[tuple[str, float, float]] = []
        for img_name, u, v in tr.obs:
            m = _mask_for(img_name)
            if m is None:
                surv.append((img_name, u, v))
                continue
            ui, vi = int(math.floor(u)), int(math.floor(v))
            if 0 <= vi < m.shape[0] and 0 <= ui < m.shape[1] and bool(m[vi, ui]):
                surv.append((img_name, u, v))
            else:
                obs_removed += 1
        if len(surv) >= min_observations:
            kept_tracks.append(tpmod.TiePointTrack(tr.track_id, surv))
        else:
            tracks_dropped += 1

    out_set = tpmod.TiePointSet(
        name=new_name or f"{tp_set.name}_masked",
        tracks=kept_tracks,
        provider=tp_set.provider,
    )
    stats = {
        "tracks_before": len(tp_set.tracks),
        "tracks_kept": len(kept_tracks),
        "tracks_dropped": tracks_dropped,
        "observations_before": obs_before,
        "observations_removed": obs_removed,
    }
    return out_set, stats
