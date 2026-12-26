"""Compare native and OpenCV rectification with the same StereoSGBM matcher on frames 54–55."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmvii_studio import dense, geodata, mmvii, mmvii_ori
from mmvii_studio.local_frame import LocalFrame
from scripts.check_aerial_products import grid_orientation, stereo_pair


def native_points(folder, frame, origin):
    """Intersect matched rectified rays, accounting for unequal image widths and principal points."""
    import cv2 as cv

    poses = sorted(mmvii_ori.read_orientation(folder).poses, key=lambda p: p.image)
    if len(poses) != 2:
        raise ValueError("Expected exactly one MMVII rectified pair")
    a, b = poses
    ca, cb = [mmvii_ori.read_mmvii_calibration(folder / (p.calib_name + ".xml"))[1] for p in poses]
    baseline = a.rot.T @ (np.array(b.center) - a.center) * frame.scale
    if (not np.allclose(a.rot, b.rot) or not np.allclose(baseline[1:], 0, atol=1e-6)
            or baseline[0] <= 0 or ca.f != cb.f or ca.height != cb.height or ca.cy != cb.cy):
        raise ValueError("Expected parallel, horizontally rectified cameras")
    w, h = min(ca.width, cb.width) // 4, ca.height // 4
    f = ca.f / 4
    cx = (ca.width / 2 + ca.cx) / 4
    cy = (ca.height / 2 + ca.cy) / 4
    offset = cx - (cb.width / 2 + cb.cx) / 4

    def image(name, mask=False):
        path = folder / (("mask_" if mask else "") + name)
        pixels = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if pixels is None:
            raise ValueError(f"Cannot read {path.name}")
        return cv.resize(pixels[:h*4, :w*4], (w, h), interpolation=cv.INTER_AREA)

    lo = int(np.floor(f * baseline[0] / 205 + offset))
    n = 16 * int(np.ceil((f * baseline[0] / 115 + offset - lo) / 16))
    matcher = cv.StereoSGBM_create(lo, n, 5, P1=200, P2=800, disp12MaxDiff=1,
                                  uniquenessRatio=14, speckleWindowSize=150, speckleRange=2,
                                  mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = matcher.compute(image(a.image), image(b.image))[::2, ::2] / 16.
    y, x = np.mgrid[0:h:2, 0:w:2]
    u = np.rint(x - disparity).astype(int)
    ok = (disparity >= lo) & (u >= 0) & (u < w) & (image(a.image, True)[y, x] == 255)
    ok &= image(b.image, True)[y, u.clip(0, w-1)] == 255
    z = f * baseline[0] / (disparity[ok] - offset)
    rays = np.column_stack(((x[ok] - cx) / f, (y[ok] - cy) / f, np.ones(len(z))))
    pts = (rays * z[:, None]) @ a.rot.T @ frame.axes.T + frame.local(a.center) + origin
    return pts[(z >= 115) & (z <= 205)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path, help="New native pair folder inside the project")
    args = parser.parse_args()
    root = args.project.resolve()
    folder = args.output.resolve()
    if folder.parent != root or folder.exists():
        raise ValueError("Choose a new direct subdirectory of the project")
    ori = grid_orientation(root)
    a, b = ori.poses[5:7]
    frame = LocalFrame.load(root / "Constrained")
    origin = np.array(json.loads((root / "report.json").read_text())["solutions"]["Constrained"]["origin_m"])
    heights = geodata.read_ply(root / "Constrained/model.ply").xyz[:, 2]
    command = dense.build_mmvii_epip_rect_cmd(a.image, b.image, "Constrained", out_dir=folder.name,
                                               z_interval=(heights.min() - 1, heights.max() + 1))
    start = time.perf_counter()
    mmvii.run(command, cwd=root)
    native = native_points(folder, frame, origin)
    split = time.perf_counter()
    opencv, _ = stereo_pair(root, a, b, ori.calibration_for(a))
    end = time.perf_counter()
    rows = np.loadtxt(root / "Constrained/checks.csv", skiprows=1, delimiter=",")
    ref = rows[rows[:, 0] == 7, 4:7][0]
    results = {}
    for label, xyz, seconds in (("MMVII", native, split-start), ("OpenCV", opencv, end-split)):
        near = np.linalg.norm(xyz[:, :2] - ref[:2], axis=1) <= 1
        if not near.any():
            raise ValueError(f"No {label} samples within one metre of target 7")
        results[label] = dict(seconds=seconds, samples=int(near.sum()),
                              target7_dz_m=float(np.median(xyz[near, 2]) - ref[2]))
    text = json.dumps(dict(matcher="OpenCV StereoSGBM", rectification=results), indent=2, allow_nan=False)
    (folder / "comparison.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
