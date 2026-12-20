"""Rebuild the GeoScan aerial test block and check exported coordinates against withheld targets."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmvii_studio import camera_ref, compare, geodata, mmvii, mmvii_sfm as sfm, tiepoints, wizard
from mmvii_studio.local_frame import LocalFrame

FRAMES = (*range(49, 59), *range(78, 89), *range(116, 127))
PATTERN = r".*\.JPG"


def prepare(data, root, *, frames=FRAMES, link_images=False):
    photos = [data / "Images" / f"2019_08_06_PUTI_SonyRX1_g201b20286_f001_{n:03d}.JPG"
              for n in frames]
    for photo in photos:
        if not photo.is_file():
            raise FileNotFoundError(photo)
    root.mkdir(parents=True, exist_ok=False)
    for photo in photos:
        if link_images:
            (root / photo.name).symlink_to(photo.resolve())
        else:
            shutil.copyfile(photo, root / photo.name)
    meta = data / "Metadata"
    table = root / "Cameras_WGS84.txt"
    shutil.copyfile(meta / table.name, table)
    rec = wizard.classify_project_folder(root, max_scan=len(photos))
    if (rec.workflow_id, rec.recommended_crs, rec.scan.reference_count) != (
            "aerial_mapping", "EPSG:32636", len(photos)):
        raise ValueError("Wizard failed to identify the WGS84 flight and UTM zone 36N")
    project = wizard.apply_wizard_setup(root, rec, scan_images=True)
    offsets = dict(line.split("=", 1) for line in (meta / "GNSS_offset.txt").read_text().splitlines()
                   if line.strip())
    lever = camera_ref.GnssOffset(*(float(offsets[k]) for k in "XYZ"))
    refs, _ = camera_ref.read_camera_csv(table)
    result = camera_ref.apply_camera_refs_to_project(project, refs, gnss_offset=lever)
    if result.matched != len(photos):
        raise ValueError("Missing photo references")
    project_xyz = Transformer.from_crs(4326, project.crs, always_xy=True).transform
    return {i.path: project_xyz(i.lon, i.lat, i.alt) for i in project.images}


def reconstruct(root, gps, *, step_timeout=600):
    import cv2
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    options = tiepoints.MatchOptions(downscale=2, keypoint_limit=3500, reference_preselection=True,
                                     max_pair_distance_m=155, min_track_len=3)
    tracks = tiepoints.match_photos_opencv(
        root, sorted(gps), name="Studio", options=options,
        positions_xy={k: v[:2] for k, v in gps.items()})
    tiepoints.save_tiepoints(root, tracks)
    print(f"Matched {len(tracks.tracks)} tracks", flush=True)
    mmvii.register_camera(root, "DSC-RX1R", (6., 6.), (36., 24.), (6000, 4000), overwrite=True)
    nixy = Path("Studio-TiePoints/Studio/tracks.nixy")
    mmvii.run(tiepoints.build_import_tiep_cmd(nixy, "Studio"), cwd=root)
    sfm.run_align_pipeline(root, sfm.AlignConfig(image_pattern=PATTERN), step_timeout=step_timeout)

    def adjust(**kwargs):
        cfg = sfm.OptimizeConfig(image_pattern=PATTERN, tiep_dir="Studio", tiep_attenuation=3, **kwargs)
        ori = sfm.run_optimize_cameras(root, cfg, step_timeout=step_timeout).orientation
        if not ori or not ori.calibrations or {p.image for p in ori.poses} != set(gps):
            raise ValueError(f"Incomplete native orientation in {cfg.out_ori}")
        return ori

    initial = adjust(nb_iter=12)
    frame, origin = fit_frame(initial, gps)
    # Keep the native camera rotation and calibration serialization intact.
    dest = initial.folder.parent / "GNSS"
    dest.mkdir()
    for path in initial.folder.glob("Calib*.xml"):
        shutil.copyfile(path, dest / path.name)
    for pose in initial.poses:
        tree = ET.parse(pose.file_path)
        tree.find(".//Center").text = " ".join(map(str, frame.source(gps[pose.image] - origin)))
        tree.write(dest / pose.file_path.name, encoding="utf-8", xml_declaration=True)
    common = dict(in_ori=initial.name, nb_iter=25)
    free = adjust(out_ori="Free", **common)
    # RefOri expects the position sigma in the arbitrary model units.
    constrained = adjust(out_ori="Constrained", ref_ori="GNSS", ref_sigma_tr=0.046 / frame.scale, **common)
    return free, constrained, tiepoints.read_nixy(root / nixy).tracks


def fit_frame(ori, gps):
    model = np.array([p.center for p in ori.poses])
    grid = np.array([gps[p.image] for p in ori.poses])
    fit = compare.fit_similarity(model, grid)
    origin = np.floor(grid.mean(axis=0) / 100) * 100
    origin[2] = 0
    axes = origin + np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0]])
    return LocalFrame((axes - fit.t) @ fit.R / fit.scale, 100), origin


def pinned_tracks(data, names, labels_to_use):
    """Read only pinned image measurements and identifiers from the sample project."""
    chunk = next((data / "Metashape").glob("*.files/0"))

    def xml(path):
        with ZipFile(chunk / path) as archive:
            return ET.fromstring(archive.read("doc.xml"))

    doc = xml("chunk.zip")
    cameras = {c.get("id"): c.get("label", "") + ".JPG" for c in doc.findall(".//camera")}
    labels = {m.get("id"): m.get("label") for m in doc.findall(".//marker")}
    tracks = {}
    for marker in xml("0/frame.zip").findall(".//marker"):
        label = labels.get(marker.get("marker_id"))
        if not label or not label.isdecimal() or int(label) not in labels_to_use:
            continue
        obs = []
        for loc in marker.findall(".//location"):
            name = cameras.get(loc.get("camera_id"))
            if name in names and loc.get("pinned") == "true":
                obs.append((name, float(loc.get("x")), float(loc.get("y"))))
        tracks[int(label)] = tiepoints.TiePointTrack(int(label), obs)
    return tracks


def observations(data, names):
    tracks = pinned_tracks(data, names, (7, 11))
    if {i: len(t.obs) for i, t in tracks.items()} != {7: 7, 11: 4}:
        raise ValueError("Expected seven pinned observations of target 7 and four of target 11")
    return [tracks[7], tracks[11]]


def evaluate(root, ori, gps, tracks, targets, survey):
    out = root / ori.name
    out.mkdir()
    frame, origin = fit_frame(ori, gps)
    frame.save(out)
    frame = LocalFrame.load(out)
    metrics = [tiepoints.triangulate_track(track, ori) for track in tracks]
    good = [m.xyz for m in metrics if m.triangulated and m.image_count >= 3 and m.reprojection_error_px <= 2]
    checks = [tiepoints.triangulate_track(track, ori) for track in targets]
    if not good or not all(m.triangulated for m in checks):
        raise ValueError("Missing sparse points or checkpoint triangulation")
    xyz = np.asarray(good + [m.xyz for m in checks])
    ids = np.zeros(len(xyz), dtype=np.int32)
    ids[-2:] = [7, 11]
    geodata.write_ply(out / "model.ply", xyz, {"target": ids})
    frame.export_cloud(out / "model.ply", out / "local.ply")
    cloud = geodata.read_ply(out / "local.ply")
    np.testing.assert_array_equal(cloud.props["target"], ids)
    np.testing.assert_allclose(cloud.xyz, frame.local(xyz), rtol=0, atol=1e-8)
    measured = cloud.xyz[ids > 0] + origin
    errors = measured - survey
    np.savetxt(out / "checks.csv", np.column_stack(([7, 11], measured, survey, errors)),
               delimiter=",", fmt=["%d"] + ["%.6f"] * 9, comments="",
               header="target,E,N,H,refE,refN,refH,dE,dN,dH")
    return dict(origin_m=origin.tolist(), sparse_points=len(good),
                horizontal_errors_m=np.linalg.norm(errors[:, :2], axis=1).tolist(),
                height_errors_m=errors[:, 2].tolist(),
                baseline_m=float(np.linalg.norm(measured[1] - measured[0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Folder containing Images, Metadata and Metashape")
    parser.add_argument("output", type=Path, help="New project directory")
    parser.add_argument("--max-error-m", type=float, help="Limit for each 3D error and absolute baseline error")
    args = parser.parse_args()
    root = args.output.resolve()
    gps = prepare(args.data, root)
    free, constrained, tracks = reconstruct(root, gps)
    targets = observations(args.data, gps)
    transform = Transformer.from_crs(4326, 32636, always_xy=True).transform
    survey = {}
    for line in (args.data / "Metadata/GCPs_WGS84.txt").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in ("7", "11"):
            lat, lon, height = map(float, fields[1:4])
            survey[fields[0]] = transform(lon, lat, height)
    reference = np.array([survey["7"], survey["11"]])
    baseline = float(np.linalg.norm(reference[1] - reference[0]))
    results = {ori.name: evaluate(root, ori, gps, tracks, targets, reference)
               for ori in (free, constrained)}
    report = json.dumps(dict(cameras=len(gps), tracks=len(tracks), survey_baseline_m=baseline,
                             solutions=results), indent=2, allow_nan=False)
    (root / "report.json").write_text(report + "\n")
    print(report)
    solution = results[constrained.name]
    errors = np.hypot(solution["horizontal_errors_m"], solution["height_errors_m"])
    worst = max(*errors, abs(solution["baseline_m"] - baseline))
    if args.max_error_m is not None and not worst <= args.max_error_m:
        raise SystemExit(f"Constrained error {worst:.4f} m exceeds the requested limit")


if __name__ == "__main__":
    main()
