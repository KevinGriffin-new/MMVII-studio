"""Dense stereo and map checks for a completed scripts/check_aerial.py block."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyproj import CRS

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mmvii_studio import dense, geodata, mmvii_ori, ortho
from mmvii_studio.local_frame import LocalFrame
from scripts.check_aerial import FRAMES, observations

EPSG = 32636
CELL = 0.5
PIXEL = CELL / 8


def default_stereo_workers() -> int:
    """Conservative default worker count for parallel SGBM stereo pairs."""
    return max(1, min(8, os.cpu_count() or 1))


def shard_count(n_pairs: int) -> int:
    """Choose enough X-cell shards so each shard stays compact even at 400+ pairs."""
    return max(16, min(64, max(1, int(n_pairs))))


def _can_spawn_pool() -> bool:
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(main_file and Path(main_file).is_file())


def grid_orientation(root):
    ori = mmvii_ori.read_orientation(root / "MMVII-PhgrProj/Ori/Constrained")
    frame = LocalFrame.load(root / "Constrained")
    report = json.loads((root / "report.json").read_text())
    origin = np.array(report["solutions"]["Constrained"]["origin_m"])
    poses = sorted(ori.poses, key=lambda p: p.image)
    expected = [f"2019_08_06_PUTI_SonyRX1_g201b20286_f001_{n:03d}.JPG" for n in FRAMES]
    if [p.image for p in poses] != expected or frame is None:
        raise ValueError("Expected the 32-photo constrained block and its saved local frame")
    return replace(ori, poses=[replace(p, center=tuple(frame.local(p.center) + origin),
                                       rot=frame.axes @ p.rot, wpk=None, ypr=None) for p in poses])


def stereo_pair(root, first, second, cal):
    """Quarter-scale SGBM for adjacent nadir images from this flight."""
    import cv2 as cv

    size = (cal.width // 4, cal.height // 4)
    k = np.array([[cal.f, 0, cal.width / 2 + cal.cx],
                  [0, cal.f, cal.height / 2 + cal.cy], [0, 0, 1.]])
    k[:2] /= 4
    # Fraser's first tangential coefficient acts along X, OpenCV's along Y.
    distortion = np.array([cal.k1, cal.k2, cal.p2, cal.p1, cal.k3])
    rotation = np.ascontiguousarray(second.rot.T @ first.rot, dtype=np.float64)
    translation = np.ascontiguousarray(
        second.rot.T @ (np.array(first.center, dtype=np.float64) - np.array(second.center, dtype=np.float64)),
        dtype=np.float64,
    ).reshape(3, 1)
    r1, r2, p1, p2, q, *_ = cv.stereoRectify(
        k, distortion, k, distortion, size, rotation, translation, flags=cv.CALIB_ZERO_DISPARITY, alpha=0)
    vertical = abs(p2[1, 3]) > abs(p2[0, 3])
    shift = p2[int(vertical), 3]

    def rectify(pose, rot, projection):
        image = cv.imread(str(root / pose.image), cv.IMREAD_REDUCED_COLOR_4 | cv.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[:2] != size[::-1]:
            raise ValueError(f"Missing or incorrectly sized photo {pose.image}")
        maps = cv.initUndistortRectifyMap(k, distortion, rot, projection, size, cv.CV_16SC2)
        colour = cv.remap(image, *maps, cv.INTER_LINEAR)
        gray = cv.cvtColor(colour, cv.COLOR_BGR2GRAY)
        if vertical:
            gray = gray.T
        return colour, np.ascontiguousarray(gray[:, ::-1] if shift > 0 else gray)

    rgb, left = rectify(first, r1, p1)
    _, right = rectify(second, r2, p2)
    # The sample flight is roughly 165 m above ground. Search depths 115–205 m.
    minimum = int(abs(shift) / 205)
    count = 16 * int(np.ceil((abs(shift) / 115 - minimum) / 16))
    if count <= 0 or minimum + count >= left.shape[1]:
        raise ValueError("Unsupported stereo baseline")
    matcher = cv.StereoSGBM_create(minimum, count, 5, P1=200, P2=800, disp12MaxDiff=1,
                                  uniquenessRatio=14, speckleWindowSize=150, speckleRange=2,
                                  mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = matcher.compute(left, right).astype(np.float32) / 16
    if shift > 0:
        disparity = -disparity[:, ::-1]
    if vertical:
        disparity = disparity.T
    points = cv.reprojectImageTo3D(disparity, q)[::2, ::2]
    valid = (np.abs(disparity[::2, ::2]) >= minimum) & (points[:, :, 2] >= 115) & (points[:, :, 2] <= 205)
    xyz = points[valid] @ r1 @ first.rot.T + first.center
    return xyz, rgb[::2, ::2, ::-1][valid]


def median_cells(xyz, colours, *, allow_empty: bool = False):
    """Keep the median observed surface sample in each supported DSM cell."""
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Empty or invalid stereo point set")
    cells = np.floor(xyz[:, :2] / CELL).astype(np.int64)
    cells -= cells.min(axis=0)
    key = cells[:, 0] * (cells[:, 1].max() + 1) + cells[:, 1]
    order = np.lexsort((xyz[:, 2], key))
    _, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    selected = order[(starts + counts // 2)[counts >= 3]]
    if not len(selected):
        if allow_empty:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8)
        raise ValueError("No supported stereo cells")
    return xyz[selected], colours[selected]


def _write_shard_chunk(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    n = len(xyz)
    xyz_c = np.ascontiguousarray(xyz, dtype="<f8")
    rgb_c = np.ascontiguousarray(rgb, dtype="u1")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(memoryview(xyz_c))
        f.write(memoryview(rgb_c))


def _read_shard_chunk(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    (n,) = struct.unpack_from("<Q", raw, 0)
    xyz_end = 8 + n * 24
    xyz = np.frombuffer(raw, dtype="<f8", count=n * 3, offset=8).reshape(n, 3).astype(np.float64, copy=True)
    rgb = np.frombuffer(raw, dtype="u1", count=n * 3, offset=xyz_end).reshape(n, 3).copy()
    return xyz, rgb


def shard_pair_points(
    pair_idx: int,
    xyz: np.ndarray,
    rgb: np.ndarray,
    shard_dir: Path,
    n_shards: int,
) -> int:
    """Partition one stereo pair's points into cell-X shards preserving intra-pair order."""
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Empty or invalid stereo point set")
    cx = np.floor(xyz[:, 0] / CELL).astype(np.int64)
    shard_ids = np.mod(cx, n_shards)
    # Stable sort preserves original pixel scan order within each (pair, shard) chunk.
    order = np.argsort(shard_ids, kind="stable")
    s_sorted = shard_ids[order]
    uniq, starts, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for sid, st, cnt in zip(uniq, starts, counts):
        idx = order[st:st + cnt]
        _write_shard_chunk(shard_dir / f"s{int(sid):03d}_p{pair_idx:05d}.bin", xyz[idx], rgb[idx])
    return len(xyz)


def _init_stereo_worker() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENCV_NUM_THREADS", "1")
    import cv2 as cv
    cv.setNumThreads(1)


def _stereo_pair_worker(task) -> tuple[int, int]:
    pair_idx, root, first, second, cal, shard_dir, n_shards = task
    xyz, rgb = stereo_pair(Path(root), first, second, cal)
    count = shard_pair_points(pair_idx, xyz, rgb, Path(shard_dir), n_shards)
    return pair_idx, count


def reduce_sharded_median_cells(
    shard_dir: Path,
    n_shards: int,
    n_pairs: int,
    *,
    delete_shards: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream-reduce cell-X shards in pair order, reproducing monolithic median_cells bit-for-bit."""
    reduced_xyz: list[np.ndarray] = []
    reduced_rgb: list[np.ndarray] = []
    for sid in range(n_shards):
        chunks_xyz: list[np.ndarray] = []
        chunks_rgb: list[np.ndarray] = []
        total = 0
        for pair_idx in range(n_pairs):
            p = shard_dir / f"s{sid:03d}_p{pair_idx:05d}.bin"
            if not p.is_file():
                continue
            xyz_c, rgb_c = _read_shard_chunk(p)
            if delete_shards:
                p.unlink()
            chunks_xyz.append(xyz_c)
            chunks_rgb.append(rgb_c)
            total += len(xyz_c)
        if total < 3:
            continue
        s_xyz = chunks_xyz[0] if len(chunks_xyz) == 1 else np.vstack(chunks_xyz)
        s_rgb = chunks_rgb[0] if len(chunks_rgb) == 1 else np.vstack(chunks_rgb)
        del chunks_xyz, chunks_rgb
        r_xyz, r_rgb = median_cells(s_xyz, s_rgb, allow_empty=True)
        del s_xyz, s_rgb
        if len(r_xyz):
            reduced_xyz.append(r_xyz)
            reduced_rgb.append(r_rgb)
    if not reduced_xyz:
        raise ValueError("No supported stereo cells")
    out_xyz = np.vstack(reduced_xyz)
    out_rgb = np.vstack(reduced_rgb)
    cells = np.floor(out_xyz[:, :2] / CELL).astype(np.int64)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    return out_xyz[order], out_rgb[order]


def _parse_binary_ply_header(path: Path) -> tuple[int, int, list[tuple[str, str]], np.dtype]:
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, elements, cur = None, [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: PLY header has no end_header")
            words = line.decode("ascii", "replace").split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                cur = (words[1], int(words[2]), [])
                elements.append(cur)
            elif words[0] == "property":
                if words[1] == "list":
                    raise ValueError(f"{path}: list properties in vertices are not supported")
                cur[2].append((words[2], geodata._PLY_TYPES[words[1]]))
            elif words[0] == "end_header":
                break
        offset = f.tell()
    if fmt != "binary_little_endian" or not elements or elements[0][0] != "vertex":
        raise ValueError(f"{path}: expected binary_little_endian vertex PLY")
    _, n, props = elements[0]
    dtype = np.dtype([(name, "<" + t) for name, t in props])
    expected_size = offset + n * dtype.itemsize
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"{path}: unexpected PLY byte size {actual_size} != {expected_size}")
    return offset, n, props, dtype


def verify_ply_streaming(
    path: Path,
    xyz: np.ndarray,
    colours: np.ndarray,
    *,
    chunk_size: int = 131_072,
) -> None:
    """Verify binary PLY contents in bounded chunks without reading a full duplicate cloud."""
    offset, n, props, dtype = _parse_binary_ply_header(path)
    if n != len(xyz):
        raise ValueError(f"{path}: vertex count {n} != {len(xyz)}")
    expected_props = [("x", "f8"), ("y", "f8"), ("z", "f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if props != expected_props:
        raise ValueError(f"{path}: unexpected PLY properties {props}")
    if n == 0:
        return
    mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n,))
    try:
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            chunk = mm[start:stop]
            np.testing.assert_array_equal(chunk["x"], xyz[start:stop, 0])
            np.testing.assert_array_equal(chunk["y"], xyz[start:stop, 1])
            np.testing.assert_array_equal(chunk["z"], xyz[start:stop, 2])
            np.testing.assert_array_equal(chunk["red"], colours[start:stop, 0])
            np.testing.assert_array_equal(chunk["green"], colours[start:stop, 1])
            np.testing.assert_array_equal(chunk["blue"], colours[start:stop, 2])
    finally:
        del mm


def _iter_ply_xyz(path: Path, *, chunk_size: int = 131_072):
    offset, n, _, dtype = _parse_binary_ply_header(path)
    if n == 0:
        return 0, ()

    def _chunks():
        mm = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n,))
        try:
            for start in range(0, n, chunk_size):
                stop = min(start + chunk_size, n)
                c = mm[start:stop]
                yield np.column_stack([
                    np.asarray(c["x"], dtype=np.float64),
                    np.asarray(c["y"], dtype=np.float64),
                    np.asarray(c["z"], dtype=np.float64),
                ])
        finally:
            del mm

    return n, _chunks()


def build(root, out, *, workers: int = 0):
    import cv2 as cv

    ori = grid_orientation(root)
    pair_specs = [
        (a, b, ori.calibration_for(a))
        for i, (a, b) in enumerate(zip(ori.poses, ori.poses[1:]))
        if FRAMES[i + 1] == FRAMES[i] + 1
    ]
    n_pairs = len(pair_specs)
    n_shards = shard_count(n_pairs)
    eff_workers = default_stereo_workers() if workers <= 0 else int(workers)

    with tempfile.TemporaryDirectory(prefix="mmvii-stereo-shards-") as tmp:
        shard_dir = Path(tmp)
        if eff_workers > 1 and n_pairs >= 2 and _can_spawn_pool():
            tasks = [
                (pair_idx, str(root), a, b, cal, str(shard_dir), n_shards)
                for pair_idx, (a, b, cal) in enumerate(pair_specs)
            ]
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(eff_workers, n_pairs), initializer=_init_stereo_worker) as pool:
                for _ in pool.imap_unordered(_stereo_pair_worker, tasks):
                    pass
        else:
            cv.setNumThreads(4 if eff_workers <= 1 else 1)
            for pair_idx, (a, b, cal) in enumerate(pair_specs):
                xyz_p, rgb_p = stereo_pair(root, a, b, cal)
                shard_pair_points(pair_idx, xyz_p, rgb_p, shard_dir, n_shards)
                del xyz_p, rgb_p
        xyz, colours = reduce_sharded_median_cells(shard_dir, n_shards, n_pairs, delete_shards=True)

    print(f"{n_pairs} pairs, {len(xyz)} surface points", flush=True)
    ply = out / "dense.ply"
    geodata.write_ply(ply, xyz, dict(zip(("red", "green", "blue"), colours.T)))
    verify_ply_streaming(ply, xyz, colours)
    cloud = geodata.PointCloud(
        xyz,
        {"red": colours[:, 0], "green": colours[:, 1], "blue": colours[:, 2]},
        len(xyz),
    )
    crs = CRS.from_epsg(EPSG)
    dense.build_dem_from_cloud(cloud, out, crs, dense.DemConfig(resolution=CELL, max_fill_passes=2))
    del cloud, xyz, colours
    mmvii_ori.write_orientation(out / "Grid", ori)
    settings = ortho.OrthoSettings(dem=out / "dsm.tif", dem_label="DSM", resolution=PIXEL,
                                   resampling="Bilinear", workers=workers)
    ortho.orthorectify_mmvii(out / "Grid", root, crs, settings, on_log=print)


def target_offset(root, ori, mosaic, track, reference):
    """Locate a manually pinned feature in the exported RGB image by patch correlation."""
    import cv2 as cv

    x, y, _ = reference
    poses = ori.pose_by_image()
    # Pick the most nearly nadir pinned view, independently of the mosaic seam.
    name, u, v = min(track.obs, key=lambda obs: np.linalg.norm(
        np.array(poses[obs[0]].center[:2]) - reference[:2]))
    pose = poses[name]
    cal = ori.calibration_for(pose)
    photo = cv.imread(str(root / name), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
    # Use only relative projected offsets. Anchor the template on the manual pin.
    radius, search = 12, 24
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
    grid = np.tile(reference, (dx.size, 1))
    grid[:, 0] += dx.ravel() * PIXEL
    grid[:, 1] -= dy.ravel() * PIXEL
    pu, pv = mmvii_ori.project_world_points(pose, cal, grid)

    def anchored(values, pin):
        a = values.reshape(dx.shape)
        return (a - a[radius, radius] + pin).astype(np.float32)

    template = cv.remap(photo, anchored(pu, u), anchored(pv, v), cv.INTER_LINEAR)
    pad = radius + search
    if isinstance(mosaic, (str, Path)):
        import tifffile
        mosaic_path = Path(mosaic)
        with tifffile.TiffFile(mosaic_path) as tif:
            page = tif.pages[0]
            scale, tie, _, _ = geodata._georef(page)
            left = tie[3] - tie[0] * scale[0]
            top = tie[4] + tie[1] * scale[1]
            rows, cols = page.imagelength, page.imagewidth
        col = int(np.floor((x - left) / PIXEL))
        row = int(np.floor((top - y) / PIXEL))
        if row - pad < 0 or row + pad + 1 > rows or col - pad < 0 or col + pad + 1 > cols:
            raise ValueError(f"Missing ortho coverage at target {track.track_id}")
        win = geodata.read_window(
            mosaic_path,
            left + (col - pad + 0.1) * PIXEL,
            left + (col + pad + 0.9) * PIXEL,
            top - (row + pad + 0.9) * PIXEL,
            top - (row - pad + 0.1) * PIXEL,
        )
        if win is None:
            raise ValueError(f"Missing ortho coverage at target {track.track_id}")
        window = win.data
    else:
        left, _, _, top = mosaic.extent
        col = int(np.floor((x - left) / PIXEL))
        row = int(np.floor((top - y) / PIXEL))
        if row - pad < 0 or col - pad < 0:
            raise ValueError(f"Missing ortho coverage at target {track.track_id}")
        window = mosaic.data[row-pad:row+pad+1, col-pad:col+pad+1]
    if window.shape != (2 * pad + 1, 2 * pad + 1, 3) or not np.isfinite(window).all():
        raise ValueError(f"Missing ortho coverage at target {track.track_id}")
    gray = cv.cvtColor(window.astype(np.uint8), cv.COLOR_RGB2GRAY)
    scores = cv.matchTemplate(gray, template, cv.TM_CCOEFF_NORMED)
    _, score, _, (i, j) = cv.minMaxLoc(scores)
    if template.std() < 2 or score < 0.6 or max(abs(i - search), abs(j - search)) == search:
        raise ValueError(f"Unreliable match at target {track.track_id}, NCC {score:.3f}")
    east = left + (col + i - search + 0.5) * PIXEL
    north = top - (row + j - search + 0.5) * PIXEL
    return dict(photo=name, ncc=score, east_error_m=east-x, north_error_m=north-y,
                horizontal_error_m=np.hypot(east-x, north-y))


def check_grid(raster, resolution, extent):
    if (raster.epsg != EPSG or raster.extent != extent or
            (raster.resolution, raster.resolution_y) != (resolution, resolution)):
        raise ValueError("Inconsistent CRS, extent or grid spacing")
    valid = np.isfinite(raster.data).all(axis=2)
    if not valid.any():
        raise ValueError("Empty raster")
    return valid


def _check_tiff_header(page, resolution: float, expected_extent: tuple[float, float, float, float]):
    scale, tie, epsg, alpha = geodata._georef(page)
    rows, cols = page.imagelength, page.imagewidth
    left, top = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]
    extent = (left, left + cols * scale[0], top - rows * scale[1], top)
    if epsg != EPSG or extent != expected_extent or (scale[0], scale[1]) != (resolution, resolution):
        raise ValueError("Inconsistent CRS, extent or grid spacing")
    return rows, cols, alpha


def _verify_ortho_and_source_streaming(
    ortho_path: Path,
    source_path: Path,
    expected_extent: tuple[float, float, float, float],
    max_camera_id: int,
) -> tuple[float, int]:
    """Verify ortho alpha and source camera IDs tile-by-tile without full float32 allocations."""
    import tifffile

    with tifffile.TiffFile(ortho_path) as otif, tifffile.TiffFile(source_path) as stif:
        opage = otif.pages[0]
        spage = stif.pages[0]
        rows, cols, o_alpha = _check_tiff_header(opage, PIXEL, expected_extent)
        s_rows, s_cols, s_alpha = _check_tiff_header(spage, PIXEL, expected_extent)
        if (s_rows, s_cols) != (rows, cols) or s_alpha != 0:
            raise ValueError("Inconsistent CRS, extent or grid spacing")

        seen = np.zeros(max_camera_id + 1, dtype=bool)
        covered_pixels = 0
        total_pixels = rows * cols

        def _check_block(o_blk: np.ndarray, s_blk: np.ndarray) -> None:
            nonlocal covered_pixels
            if o_blk.ndim == 2:
                o_blk = o_blk[:, :, None]
            if s_blk.ndim == 3:
                s_blk = s_blk[:, :, 0]
            if o_alpha:
                cov = o_blk[:, :, -1] > 0
                if np.issubdtype(o_blk.dtype, np.floating):
                    cov = cov & np.isfinite(o_blk[:, :, :-o_alpha]).all(axis=2)
            elif np.issubdtype(o_blk.dtype, np.floating):
                cov = np.isfinite(o_blk).all(axis=2)
            else:
                cov = np.ones(o_blk.shape[:2], dtype=bool)
            if np.issubdtype(s_blk.dtype, np.floating) and not np.isfinite(s_blk).all():
                raise ValueError("Source camera IDs disagree with ortho alpha")
            if not np.array_equal(cov, s_blk > 0) or (s_blk.size and int(s_blk.max()) > max_camera_id):
                raise ValueError("Source camera IDs disagree with ortho alpha")
            if cov.any():
                covered_pixels += int(cov.sum())
                seen[s_blk[cov].astype(np.intp, copy=False)] = True

        can_tile = (
            opage.is_tiled
            and spage.is_tiled
            and opage.planarconfig != tifffile.PLANARCONFIG.SEPARATE
            and spage.planarconfig != tifffile.PLANARCONFIG.SEPARATE
            and (opage.tilelength, opage.tilewidth) == (spage.tilelength, spage.tilewidth)
        )
        if can_tile:
            tl, tw = opage.tilelength, opage.tilewidth
            o_spp, s_spp = opage.samplesperpixel, spage.samplesperpixel
            across = (cols + tw - 1) // tw
            down = (rows + tl - 1) // tl
            ofh, sfh = otif.filehandle, stif.filehandle
            for tr in range(down):
                h_eff = min(tl, rows - tr * tl)
                for tc in range(across):
                    w_eff = min(tw, cols - tc * tw)
                    k = tr * across + tc
                    if opage.databytecounts[k]:
                        ofh.seek(opage.dataoffsets[k])
                        o_seg = opage.decode(ofh.read(opage.databytecounts[k]), k, jpegtables=opage.jpegtables)[0]
                        o_seg = o_seg.reshape(tl, tw, o_spp)[:h_eff, :w_eff]
                    else:
                        o_seg = np.zeros((h_eff, w_eff, o_spp), dtype=opage.dtype)
                    if spage.databytecounts[k]:
                        sfh.seek(spage.dataoffsets[k])
                        s_seg = spage.decode(sfh.read(spage.databytecounts[k]), k, jpegtables=spage.jpegtables)[0]
                        s_seg = s_seg.reshape(tl, tw, s_spp)[:h_eff, :w_eff]
                    else:
                        s_seg = np.zeros((h_eff, w_eff, s_spp), dtype=spage.dtype)
                    _check_block(o_seg, s_seg)
        else:
            o_arr = opage.asarray()
            if o_arr.ndim == 3 and opage.planarconfig == tifffile.PLANARCONFIG.SEPARATE:
                o_arr = np.moveaxis(o_arr, 0, -1)
            s_arr = spage.asarray()
            if s_arr.ndim == 3 and spage.planarconfig == tifffile.PLANARCONFIG.SEPARATE:
                s_arr = np.moveaxis(s_arr, 0, -1)
            _check_block(o_arr, s_arr)

        if covered_pixels == 0:
            raise ValueError("Empty raster")
        return float(covered_pixels / total_pixels), int(seen[1:].sum())


def verify(data, root, out):
    import tifffile

    dsm_path = out / "dsm.tif"
    with tifffile.TiffFile(dsm_path) as tif:
        if float(tif.pages[0].tags[42113].value) != geodata.DEM_NODATA:
            raise ValueError("Missing or incorrect DSM nodata metadata")
    dsm = geodata.read_geotiff(dsm_path, geodata.DEM_NODATA)
    supported = check_grid(dsm, CELL, dsm.extent)
    ori = mmvii_ori.read_orientation(out / "Grid")
    folder = out / "Grid" / ortho.OUT_DIR
    ortho_path = folder / "ortho_dsm.tif"
    source_path = folder / "source_dsm.tif"
    ortho_coverage, cameras_used = _verify_ortho_and_source_streaming(
        ortho_path, source_path, dsm.extent, len(ori.poses),
    )

    checks = np.loadtxt(root / "Constrained/checks.csv", skiprows=1, delimiter=",")
    survey = {int(row[0]): row[4:7] for row in checks}
    tracks = list(observations(data, ori.pose_by_image()))
    near_z_by_track: dict[int, list[np.ndarray]] = {t.track_id: [] for t in tracks}

    cloud_points, xyz_chunks = _iter_ply_xyz(out / "dense.ply")
    for chunk in xyz_chunks:
        sampled = dsm.value_at(chunk[:, 0], chunk[:, 1])
        if not np.isfinite(sampled).all():
            raise ValueError("Dense samples fall outside DSM coverage")
        np.testing.assert_allclose(sampled, chunk[:, 2], rtol=0, atol=1e-5)
        for track in tracks:
            ref = survey[track.track_id]
            near = np.linalg.norm(chunk[:, :2] - ref[:2], axis=1) <= 1
            if near.any():
                near_z_by_track[track.track_id].append(chunk[near, 2].copy())

    targets = {}
    for track in tracks:
        ref = survey[track.track_id]
        x, y, z = ref
        near_parts = near_z_by_track[track.track_id]
        height = dsm.value_at(x, y)
        if not near_parts or not np.isfinite(height):
            raise ValueError(f"No surface near target {track.track_id}")
        near_z = np.concatenate(near_parts)
        targets[track.track_id] = dict(
            points=int(len(near_z)),
            cloud_dz_m=float(np.median(near_z) - z),
            dsm_dz_m=float(height - z),
            ortho=target_offset(root, ori, ortho_path, track, ref),
        )
    return dict(stereo="OpenCV StereoSGBM", orientation="MMVII Constrained",
                cameras_used=cameras_used,
                epsg=EPSG, vertical="ellipsoidal metres", cloud_points=int(cloud_points),
                dsm_cell_m=CELL, ortho_pixel_m=PIXEL, extent_left_right_bottom_top=dsm.extent,
                dsm_coverage=float(supported.mean()), ortho_coverage=ortho_coverage,
                targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Original GeoScan sample")
    parser.add_argument("project", type=Path, help="Completed check_aerial.py project")
    parser.add_argument("output", type=Path, help="New products directory")
    parser.add_argument("--verify-only", action="store_true", help="Recheck existing products without writing")
    parser.add_argument("--max-error-m", type=float, help="Limit on absolute height and horizontal errors")
    parser.add_argument("--workers", type=int, default=0,
                        help="Worker processes for stereo and ortho (0 = auto, 1 = serial)")
    args = parser.parse_args()
    root, out = args.project.resolve(), args.output.resolve()
    if not args.verify_only:
        out.mkdir(parents=True, exist_ok=False)
        build(root, out, workers=args.workers)
    report = verify(args.data, root, out)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if not args.verify_only:
        (out / "products-check.json").write_text(text + "\n")
    worst = max(max(abs(t["cloud_dz_m"]), abs(t["dsm_dz_m"]), t["ortho"]["horizontal_error_m"])
                for t in report["targets"].values())
    if args.max_error_m is not None and not worst <= args.max_error_m:
        raise SystemExit(f"Product error {worst:.4f} m exceeds the requested limit")


if __name__ == "__main__":
    main()
