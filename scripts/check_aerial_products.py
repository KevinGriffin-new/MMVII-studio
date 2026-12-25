"""Dense stereo and map checks for a completed scripts/check_aerial.py block."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyproj import CRS

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmvii_studio import dense, geodata, mmvii_ori, ortho
from mmvii_studio.local_frame import LocalFrame
from scripts.check_aerial import FRAMES, observations

EPSG = 32636
CELL = 0.5
PIXEL = CELL / 8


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
    translation = np.ascontiguousarray(second.rot.T @ (np.array(first.center) - second.center), dtype=np.float64).reshape(3, 1)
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


def median_cells(xyz, colours):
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
        raise ValueError("No supported stereo cells")
    return xyz[selected], colours[selected]


def build(root, out):
    import cv2 as cv

    cv.setNumThreads(4)
    ori = grid_orientation(root)
    pairs = []
    for i, (a, b) in enumerate(zip(ori.poses, ori.poses[1:])):
        if FRAMES[i + 1] == FRAMES[i] + 1:
            pairs.append(stereo_pair(root, a, b, ori.calibration_for(a)))
    xyz, colours = median_cells(np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs]))
    print(f"{len(pairs)} pairs, {len(xyz)} surface points", flush=True)
    del pairs
    ply = out / "dense.ply"
    geodata.write_ply(ply, xyz, dict(zip(("red", "green", "blue"), colours.T)))
    cloud = geodata.read_ply(ply)
    np.testing.assert_array_equal(cloud.xyz, xyz)
    np.testing.assert_array_equal(np.column_stack([cloud.props[c] for c in ("red", "green", "blue")]), colours)
    crs = CRS.from_epsg(EPSG)
    dense.build_dem_from_cloud(cloud, out, crs, dense.DemConfig(resolution=CELL, max_fill_passes=2))
    mmvii_ori.write_orientation(out / "Grid", ori)
    settings = ortho.OrthoSettings(dem=out / "dsm.tif", dem_label="DSM", resolution=PIXEL,
                                   resampling="Bilinear")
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
    left, _, _, top = mosaic.extent
    col = int(np.floor((x - left) / PIXEL))
    row = int(np.floor((top - y) / PIXEL))
    pad = radius + search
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


def verify(data, root, out):
    import tifffile

    cloud = geodata.read_ply(out / "dense.ply")
    dsm_path = out / "dsm.tif"
    with tifffile.TiffFile(dsm_path) as tif:
        if float(tif.pages[0].tags[42113].value) != geodata.DEM_NODATA:
            raise ValueError("Missing or incorrect DSM nodata metadata")
    dsm = geodata.read_geotiff(dsm_path, geodata.DEM_NODATA)
    supported = check_grid(dsm, CELL, dsm.extent)
    ori = mmvii_ori.read_orientation(out / "Grid")
    folder = out / "Grid" / ortho.OUT_DIR
    mosaic = geodata.read_geotiff(folder / "ortho_dsm.tif")
    source = geodata.read_geotiff(folder / "source_dsm.tif")
    covered = check_grid(mosaic, PIXEL, dsm.extent)
    check_grid(source, PIXEL, dsm.extent)
    if not np.array_equal(covered, source.data[:, :, 0] > 0) or source.data.max() > len(ori.poses):
        raise ValueError("Source camera IDs disagree with ortho alpha")
    if not np.isfinite(dsm.value_at(cloud.xyz[:, 0], cloud.xyz[:, 1])).all():
        raise ValueError("Dense samples fall outside DSM coverage")
    np.testing.assert_allclose(dsm.value_at(cloud.xyz[:, 0], cloud.xyz[:, 1]), cloud.xyz[:, 2],
                               rtol=0, atol=1e-5)
    checks = np.loadtxt(root / "Constrained/checks.csv", skiprows=1, delimiter=",")
    survey = {int(row[0]): row[4:7] for row in checks}
    targets = {}
    for track in observations(data, ori.pose_by_image()):
        ref = survey[track.track_id]
        x, y, z = ref
        near = np.linalg.norm(cloud.xyz[:, :2] - ref[:2], axis=1) <= 1
        height = dsm.value_at(x, y)
        if not near.any() or not np.isfinite(height):
            raise ValueError(f"No surface near target {track.track_id}")
        targets[track.track_id] = dict(points=int(near.sum()),
            cloud_dz_m=float(np.median(cloud.xyz[near, 2]) - z), dsm_dz_m=float(height - z),
            ortho=target_offset(root, ori, mosaic, track, ref))
    return dict(stereo="OpenCV StereoSGBM", orientation="MMVII Constrained",
                cameras_used=int(np.unique(source.data[covered]).size),
                epsg=EPSG, vertical="ellipsoidal metres", cloud_points=len(cloud.xyz),
                dsm_cell_m=CELL, ortho_pixel_m=PIXEL, extent_left_right_bottom_top=dsm.extent,
                dsm_coverage=float(supported.mean()), ortho_coverage=float(covered.mean()),
                targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Original GeoScan sample")
    parser.add_argument("project", type=Path, help="Completed check_aerial.py project")
    parser.add_argument("output", type=Path, help="New products directory")
    parser.add_argument("--verify-only", action="store_true", help="Recheck existing products without writing")
    parser.add_argument("--max-error-m", type=float, help="Limit on absolute height and horizontal errors")
    args = parser.parse_args()
    root, out = args.project.resolve(), args.output.resolve()
    if not args.verify_only:
        out.mkdir(parents=True, exist_ok=False)
        build(root, out)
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
