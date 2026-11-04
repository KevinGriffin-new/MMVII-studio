"""Align Photos in Metashape and export the camera poses. Run by Studio as

    metashape -r align.py <out_dir>/job.json

Follows the book's chapter 1.2: Estimate Image Quality, convert the camera reference to the
project CRS, Align Photos, Optimize Cameras. With "layout": "multiplane" the images are added
as one multi-camera system (one sensor per band, "filegroups" images per capture), so later
products carry every band; cameras.csv then lists the master (first band) cameras. Writes into the job's out_dir:
cameras.csv, cameras.xml, calibration-<sensor>.xml, reference.csv, report.pdf, project.psx,
and result.json last (see mmvii_studio/metashape.py).

Runs in Metashape's Python 3.9. API names checked against Metashape Pro 2.2.1.
"""

import csv
import json
import os
import sys
import time
import traceback

import Metashape

CAMERA_COLUMNS = ["label", "path", "enabled", "aligned", "quality", "ref_x", "ref_y", "ref_z",
                  "est_x", "est_y", "est_z", "est_yaw", "est_pitch", "est_roll",
                  "r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33", "sensor"]


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def write(self, text):
        for line in str(text).rstrip().splitlines():
            self.f.write(line + "\n")
        self.f.flush()

    def progress(self, stage):
        """A Metashape progress callback that logs every 10 %."""
        last = [-1]

        def cb(p):
            step = int(p) // 10
            if step != last[0]:
                last[0] = step
                self.write("%s %d%%" % (stage, step * 10))
        return cb


def norm(path):
    return os.path.normcase(os.path.abspath(path))


def stage(result, log, name, fn):
    log.write(name + "…")
    t0 = time.time()
    value = fn(log.progress(name))
    result["timings_s"][name] = round(time.time() - t0, 2)
    return value


def fmt(v):
    return "" if v is None else repr(float(v))


def rows(R):
    return [R[i, j] for i in range(3) for j in range(3)]


def estimated_pose(chunk, cam):
    """Centre in chunk.crs (or the local frame if not georeferenced), (yaw, pitch, roll) in
    degrees (georeferenced only), and the camera-to-world rotation as 9 row-major values: its
    columns are the camera's x (right), y (down) and z (viewing) axes in east/north/up axes,
    or in the local frame's axes."""
    if cam.transform is None:
        return None, None, None
    T = chunk.transform.matrix
    if T is None or chunk.crs is None:  # local frame (no references); metric once scale bars are set
        c = to_world(chunk, cam.center)
        R = (T * cam.transform).rotation() if T is not None else cam.transform.rotation()
        return (c.x, c.y, c.z), None, rows(R)
    c = T.mulp(cam.center)
    p = chunk.crs.project(c)
    m = chunk.crs.localframe(c)
    Rc = (m * T * cam.transform).rotation()
    R = (m * T * cam.transform * Metashape.Matrix().Diag([1, -1, -1, 1])).rotation()
    ypr = Metashape.utils.mat2ypr(R)
    return (p.x, p.y, p.z), (ypr.x, ypr.y, ypr.z), rows(Rc)


CIRCULAR = ["CircularTarget12bit", "CircularTarget14bit", "CircularTarget16bit", "CircularTarget20bit"]


def detect_targets(chunk, s, result, log):
    """Tools > Markers > Detect Markers. 'auto' tries the circular coded types in turn."""
    kinds = CIRCULAR if s["detect_targets"] == "auto" else [s["detect_targets"]]
    for kind in kinds:
        t0 = time.time()
        log.write("Detect markers (%s)…" % kind)
        chunk.detectMarkers(target_type=getattr(Metashape.TargetType, kind),
                            tolerance=s.get("target_tolerance", 50), progress=log.progress("Detect markers"))
        result["timings_s"]["Detect markers " + kind] = round(time.time() - t0, 2)
        if chunk.markers:
            break
    result["target_type"] = kind if chunk.markers else None
    log.write("Detected %d markers: %s" % (len(chunk.markers), ", ".join(m.label for m in chunk.markers)))


def add_scalebars(chunk, bars, result, log):
    by_label = {m.label: m for m in chunk.markers}
    for b in bars:
        m1, m2 = by_label.get(b["a"]), by_label.get(b["b"])
        if m1 is None or m2 is None:
            missing = [x for x, m in ((b["a"], m1), (b["b"], m2)) if m is None]
            result["warnings"].append("scale bar %s-%s: marker %s not detected" % (b["a"], b["b"], ", ".join(missing)))
            log.write(result["warnings"][-1])
            continue
        sb = chunk.addScalebar(m1, m2)
        sb.reference.distance = b["distance"]
        sb.reference.accuracy = b.get("accuracy", 0.001)
        sb.reference.enabled = True
        log.write("Scale bar %s: %.4f m" % (sb.label, b["distance"]))


def masters(chunk):
    """The cameras that carry a pose: all of them, or the master plane of each rig capture."""
    return [c for c in chunk.cameras if getattr(c, "master", None) is None or c.master.key == c.key]


def sensor_bands(sensor):
    try:
        return [str(b) for b in sensor.bands]
    except Exception:
        return []


def to_world(chunk, p):
    T = chunk.transform.matrix
    return T.mulp(p) if T is not None else p


def write_markers(chunk, out, result, log):
    """markers.csv (RMS reprojection error per marker) and scalebars.csv (given vs estimated)."""
    rows, all_err = [], []
    for m in chunk.markers:
        errs = []
        if m.position is not None:
            for cam, proj in m.projections.items():
                if cam.transform is not None and proj.valid:
                    q = cam.project(m.position)
                    if q is not None:  # proj.coord is a 3-vector in 2.x; compare x, y only
                        c = proj.coord
                        errs.append(((q.x - c.x) ** 2 + (q.y - c.y) ** 2) ** 0.5)
        all_err += errs
        pos = to_world(chunk, m.position) if m.position is not None else None
        if pos is not None and chunk.crs is not None and chunk.transform.matrix is not None:
            pos = chunk.crs.project(pos)  # geocentric -> project CRS, like the cameras
        rms = (sum(e * e for e in errs) / len(errs)) ** 0.5 if errs else None
        rows.append([m.label, len(m.projections.keys()), *(fmt(v) for v in (pos or (None,) * 3)), fmt(rms)])
    with open(os.path.join(out, "markers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "projections", "x", "y", "z", "error_px"])
        w.writerows(rows)

    bars, sq = [], []
    with open(os.path.join(out, "scalebars.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "distance", "estimated", "error"])
        for sb in chunk.scalebars:
            p0, p1 = sb.point0.position, sb.point1.position
            est = (to_world(chunk, p0) - to_world(chunk, p1)).norm() if p0 is not None and p1 is not None else None
            d = sb.reference.distance
            err = est - d if est is not None and d is not None else None
            if err is not None:
                sq.append(err * err)
            w.writerow([sb.label, fmt(d), fmt(est), fmt(err)])
            bars.append({"label": sb.label, "distance": d, "estimated": est, "error": err})
    result["markers"] = len(chunk.markers)
    result["marker_error_px"] = (sum(e * e for e in all_err) / len(all_err)) ** 0.5 if all_err else None
    result["scalebars"] = bars
    result["scalebar_rms_m"] = (sum(sq) / len(sq)) ** 0.5 if sq else None
    result["scale"] = chunk.transform.scale
    for b in bars:
        log.write("Scale bar %s: given %s, estimated %s" % (b["label"], b["distance"], b["estimated"]))


def run(job, out, log, result):
    if not Metashape.app.activated:
        raise RuntimeError("Metashape is not activated: no licence seat. Check the VPN and the "
                           "licence server (server.*.lic in the Metashape folder).")
    s = job["settings"]
    result.update({"metashape_version": Metashape.app.version, "label": job.get("label", ""),
                   "crs": job["crs"], "crs_name": job.get("crs_name", ""), "settings": s,
                   "timings_s": {}, "warnings": []})
    log.write("Metashape %s, %d images, CRS %s" % (Metashape.app.version, len(job["images"]),
                                                  job.get("crs_name") or job["crs"]))

    doc = Metashape.Document()
    chunk = doc.addChunk()
    chunk.label = job.get("label") or "Studio"
    root = job["root"]
    rel_of = {norm(os.path.join(root, p)): p for p in job["images"]}
    paths = [os.path.join(root, p) for p in job["images"]]
    if job.get("layout") == "multiplane":
        log.write("Multi-camera system: %s" % ", ".join(job.get("bands", [])))
        stage(result, log, "Add photos", lambda cb: chunk.addPhotos(
            paths, filegroups=job["filegroups"], layout=Metashape.MultiplaneLayout, progress=cb))
        result["bands"] = job.get("bands", [])
    else:
        stage(result, log, "Add photos", lambda cb: chunk.addPhotos(paths, progress=cb))

    # Convert reference: GPS positions come in as WGS 84; express them in the project CRS.
    # PPK geotags from Studio ("references": image -> lon, lat, h, sx, sy, sz) replace them.
    src, dst = chunk.crs, Metashape.CoordinateSystem(job["crs"])
    refs = job.get("references") or {}
    ref_src = Metashape.CoordinateSystem(job["references_crs"]) if job.get("references_crs") else src
    has_ref = False
    n_ppk = 0
    for cam in chunk.cameras:
        rel = rel_of.get(norm(cam.photo.path)) if cam.photo else None
        r = refs.get(rel)
        if r is not None:
            loc = Metashape.CoordinateSystem.transform(Metashape.Vector(r[:3]), ref_src, dst)
            cam.reference.location = loc
            cam.reference.location_accuracy = Metashape.Vector(r[3:6])
            cam.reference.location_enabled = True
            n_ppk += 1
            has_ref = True
            continue
        loc = cam.reference.location
        if loc is not None:
            cam.reference.location = Metashape.CoordinateSystem.transform(loc, src, dst)
            has_ref = True
    if refs:
        result["geotagged"] = n_ppk
        log.write("Camera positions from Studio geotags: %d of %d images" % (n_ppk, len(chunk.cameras)))
    # Without camera positions (e.g. close-range photos) keep Metashape's local frame.
    chunk.crs = dst if has_ref else None
    result["local_frame"] = not has_ref
    if not has_ref:
        log.write("No camera positions: working in a local frame")

    quality = {}
    if s["min_quality"] > 0:
        stage(result, log, "Estimate image quality",
              lambda cb: chunk.analyzeImages(chunk.cameras, progress=cb))
        for cam in chunk.cameras:
            q = cam.meta["Image/Quality"]
            if q is not None:
                quality[cam.key] = float(q)
                if float(q) < s["min_quality"]:
                    cam.enabled = False
        result["disabled_low_quality"] = sum(not c.enabled for c in chunk.cameras)

    stage(result, log, "Match photos", lambda cb: chunk.matchPhotos(
        downscale=s["downscale"], generic_preselection=s["generic_preselection"],
        reference_preselection=s["reference_preselection"],
        reference_preselection_mode=Metashape.ReferencePreselectionSource,
        keypoint_limit=s["keypoint_limit"], keypoint_limit_per_mpx=s.get("keypoint_limit_per_mpx", 1000),
        tiepoint_limit=s["tiepoint_limit"],
        guided_matching=s["guided_matching"], reset_matches=True, progress=cb))
    stage(result, log, "Align cameras",
          lambda cb: chunk.alignCameras(adaptive_fitting=s["adaptive_fitting"], progress=cb))
    n_aligned = sum(c.transform is not None for c in masters(chunk))

    if s.get("detect_targets"):
        detect_targets(chunk, s, result, log)
        add_scalebars(chunk, job.get("scalebars", []), result, log)
        chunk.updateTransform()
    if s["optimize"] and n_aligned >= 2:
        stage(result, log, "Optimize cameras", lambda cb: chunk.optimizeCameras(progress=cb))
    chunk.updateTransform()

    def export(name, fn):
        try:
            fn(os.path.join(out, name))
        except Exception as e:  # keep going: the processing is done, keep what can be written
            result["warnings"].append("%s: %s" % (name, e))
            log.write("Could not write %s: %s" % (name, e))
            log.write(traceback.format_exc())

    # Save first: the alignment can take an hour, and a bug in a report below must not lose it.
    export("project.psx", doc.save)
    export("markers.csv", lambda p: write_markers(chunk, out, result, log))

    result.update({"images": len(masters(chunk)), "enabled": sum(c.enabled for c in masters(chunk)),
                   "aligned": n_aligned, "georeferenced": has_ref and chunk.transform.matrix is not None,
                   "tie_points": len(chunk.tie_points.points) if chunk.tie_points else 0})
    log.write("Aligned %d of %d images" % (n_aligned, len(masters(chunk))))

    sensor_index = {sn.key: i for i, sn in enumerate(chunk.sensors)}  # i of calibration-i.xml
    with open(os.path.join(out, "cameras.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CAMERA_COLUMNS)
        for cam in masters(chunk):
            ref = cam.reference.location
            est, ypr, rot = estimated_pose(chunk, cam)
            path = rel_of.get(norm(cam.photo.path), cam.photo.path) if cam.photo else ""
            w.writerow([cam.label, path, int(cam.enabled), int(cam.transform is not None),
                        fmt(quality.get(cam.key))]
                       + [fmt(v) for v in (ref if ref is not None else (None,) * 3)]
                       + [fmt(v) for v in (est or (None,) * 3)]
                       + [fmt(v) for v in (ypr or (None,) * 3)]
                       + [fmt(v) for v in (rot or (None,) * 9)]
                       + [str(sensor_index.get(cam.sensor.key, "")) if cam.sensor else ""])

    export("cameras.xml", lambda p: chunk.exportCameras(p, format=Metashape.CamerasFormatXML))
    for i, sensor in enumerate(chunk.sensors):
        export("calibration-%d.xml" % i,
               lambda p, sensor=sensor: sensor.calibration.save(p, format=Metashape.CalibrationFormatXML))
    result["sensors"] = [{"label": sn.label, "width": sn.width, "height": sn.height,
                          "focal_length_mm": sn.focal_length, "pixel_size_mm": [sn.pixel_width, sn.pixel_height],
                          "f_px": sn.calibration.f if sn.calibration else None, "bands": sensor_bands(sn)}
                         for sn in chunk.sensors]
    export("reference.csv", lambda p: chunk.exportReference(
        p, format=Metashape.ReferenceFormatCSV, items=Metashape.ReferenceItemsCameras,
        columns="noxyzuvwUVWdef", delimiter=","))
    export("project.psx", doc.save)  # again, now with everything
    export("report.pdf", lambda p: chunk.exportReport(p, title="MMVII Studio reference: %s" % chunk.label))


def main(job_path):
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    out = job["out_dir"]
    log = Log(os.path.join(out, "studio-job.log"))
    result = {"ok": False, "task": "align"}
    t0 = time.time()
    try:
        run(job, out, log, result)
        result["ok"] = True
    except Exception as e:
        result["error"] = "%s: %s" % (type(e).__name__, e)
        log.write(traceback.format_exc())
    result["total_s"] = round(time.time() - t0, 2)
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    log.write("Done" if result["ok"] else "Failed: " + result["error"])
    log.f.close()


try:
    main(sys.argv[1])
finally:
    Metashape.app.quit()
