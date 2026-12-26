"""Audit the GeoScan flight manifest or reconstruct all 444 cameras and score unused targets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmvii_studio import camera_ref, compare, tiepoints
from scripts import check_aerial as aerial

# Chosen before fitting. 2 and 15 are disabled in the supplied project, 7 and 11
# are the checkpoints from the small block. 12 has no pinned image observations.
CHECKS = (2, 7, 11, 15)
CONTROLS = (1, 3, 4, 5, 6, 8, 9, 13, 14, 16, 17, 19)


def inventory(data):
    chunk = next((data / "Metashape").glob("*.files/0"))
    with ZipFile(chunk / "chunk.zip") as archive:
        doc = ET.fromstring(archive.read("doc.xml"))
    names = [c.get("label", "") + ".JPG" for c in doc.findall(".//cameras/camera")]
    expected = {f"2019_08_06_PUTI_SonyRX1_g201b20286_f001_{n:03d}.JPG" for n in range(2, 446)}
    if len(names) != 444 or set(names) != expected:
        raise ValueError("Unexpected GeoScan camera manifest")
    refs, _ = camera_ref.read_camera_csv(data / "Metadata/Cameras_WGS84.txt")
    matched = [r.name for r in refs if r.name in expected]
    if len(matched) != 444 or set(matched) != expected:
        raise ValueError("Missing or duplicate camera reference")
    project = Transformer.from_crs(4326, 32636, always_xy=True).transform
    survey = {}
    for line in (data / "Metadata/GCPs_WGS84.txt").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            number, lat, lon, height = line.split()[:4]
            if int(number) in survey:
                raise ValueError("Duplicate survey label")
            survey[int(number)] = project(float(lon), float(lat), float(height))
    if set(survey) != set(CONTROLS + CHECKS + (12,)):
        raise ValueError("Unexpected GeoScan survey labels")
    tracks = aerial.pinned_tracks(data, expected, survey)
    counts = {i: len({obs[0] for obs in t.obs}) for i, t in tracks.items()}
    if any(counts.get(i, 0) < 3 for i in CONTROLS + CHECKS) or counts.get(12, 0):
        raise ValueError("Unexpected pinned observations. Review the control split.")
    missing = sorted(name for name in expected if not (data / "Images" / name).is_file())
    return dict(cameras=len(names), references=len(refs), missing=missing,
                pinned_views=counts, controls=CONTROLS, checkpoints=CHECKS,
                excluded={12: "no pinned observations"}), tracks, survey


def score(points, survey):
    """Estimate one 7-parameter similarity from controls, then evaluate checkpoints."""
    fit = compare.fit_similarity(np.array([points[i] for i in CONTROLS]),
                                 np.array([survey[i] for i in CONTROLS]))
    residuals = {i: fit.apply(np.array(points[i])) - survey[i] for i in CHECKS}
    delta = np.array(list(residuals.values()))
    return dict(residuals_ENH_m={i: d.tolist() for i, d in residuals.items()},
                rmse_horizontal_m=float(np.sqrt(np.mean(np.sum(delta[:, :2] ** 2, axis=1)))),
                rmse_height_m=float(np.sqrt(np.mean(delta[:, 2] ** 2))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--reconstruct", type=Path, help="New output directory for full sparse adjustment")
    parser.add_argument("--link-images", action="store_true",
                        help="Use symbolic links in the project. Keep the original sample in place.")
    args = parser.parse_args()
    manifest, tracks, survey = inventory(args.data)
    print(json.dumps(manifest, indent=2), flush=True)
    if not args.reconstruct:
        return
    if manifest["missing"]:
        raise SystemExit(f"Missing {len(manifest['missing'])} of 444 photos. No reconstruction attempted.")
    root = args.reconstruct.resolve()
    gps = aerial.prepare(args.data, root, frames=range(2, 446), link_images=args.link_images)
    free, constrained, _ = aerial.reconstruct(root, gps, step_timeout=3600)
    results = {}
    for ori in (free, constrained):
        points = {}
        for i in CONTROLS + CHECKS:
            point = tiepoints.triangulate_track(tracks[i], ori)
            if not point.triangulated or not np.isfinite(point.xyz).all():
                raise ValueError(f"{ori.name} could not triangulate target {i}")
            points[i] = point.xyz
        results[ori.name] = score(points, survey)
    report = json.dumps(dict(manifest=manifest, solutions=results), indent=2, allow_nan=False)
    (root / "block-check.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
