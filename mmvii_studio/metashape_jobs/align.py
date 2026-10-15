"""Align Photos in Metashape and export the camera poses. Run by Studio as

    metashape -r align.py <out_dir>/job.json

Follows the book's chapter 1.2: Estimate Image Quality, convert the camera reference to the
project CRS, Align Photos, Optimize Cameras. Writes into the job's out_dir:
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
                  "est_x", "est_y", "est_z", "est_yaw", "est_pitch", "est_roll"]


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


def estimated_pose(chunk, cam):
    """(x, y, z) in chunk.crs and (yaw, pitch, roll) in degrees, or local coordinates if the
    chunk is not georeferenced."""
    if cam.transform is None:
        return None, None
    T = chunk.transform.matrix
    if T is None or chunk.crs is None:
        c = cam.center
        return (c.x, c.y, c.z), None
    c = T.mulp(cam.center)
    p = chunk.crs.project(c)
    m = chunk.crs.localframe(c)
    R = (m * T * cam.transform * Metashape.Matrix().Diag([1, -1, -1, 1])).rotation()
    ypr = Metashape.utils.mat2ypr(R)
    return (p.x, p.y, p.z), (ypr.x, ypr.y, ypr.z)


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
    stage(result, log, "Add photos",
          lambda cb: chunk.addPhotos([os.path.join(root, p) for p in job["images"]], progress=cb))

    # Convert reference: GPS positions come in as WGS 84; express them in the project CRS.
    src, dst = chunk.crs, Metashape.CoordinateSystem(job["crs"])
    for cam in chunk.cameras:
        loc = cam.reference.location
        if loc is not None:
            cam.reference.location = Metashape.CoordinateSystem.transform(loc, src, dst)
    chunk.crs = dst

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
        keypoint_limit=s["keypoint_limit"], tiepoint_limit=s["tiepoint_limit"],
        guided_matching=s["guided_matching"], reset_matches=True, progress=cb))
    stage(result, log, "Align cameras",
          lambda cb: chunk.alignCameras(adaptive_fitting=s["adaptive_fitting"], progress=cb))
    n_aligned = sum(c.transform is not None for c in chunk.cameras)
    if s["optimize"] and n_aligned >= 2:
        stage(result, log, "Optimize cameras", lambda cb: chunk.optimizeCameras(progress=cb))
    chunk.updateTransform()

    result.update({"images": len(chunk.cameras), "enabled": sum(c.enabled for c in chunk.cameras),
                   "aligned": n_aligned, "georeferenced": chunk.transform.matrix is not None,
                   "tie_points": len(chunk.tie_points.points) if chunk.tie_points else 0})
    log.write("Aligned %d of %d images" % (n_aligned, len(chunk.cameras)))

    with open(os.path.join(out, "cameras.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CAMERA_COLUMNS)
        for cam in chunk.cameras:
            ref = cam.reference.location
            est, ypr = estimated_pose(chunk, cam)
            path = rel_of.get(norm(cam.photo.path), cam.photo.path) if cam.photo else ""
            w.writerow([cam.label, path, int(cam.enabled), int(cam.transform is not None),
                        fmt(quality.get(cam.key))]
                       + [fmt(v) for v in (ref if ref is not None else (None,) * 3)]
                       + [fmt(v) for v in (est or (None,) * 3)]
                       + [fmt(v) for v in (ypr or (None,) * 3)])

    def export(name, fn):
        try:
            fn(os.path.join(out, name))
        except Exception as e:  # keep going: cameras.csv is the main output
            result["warnings"].append("%s: %s" % (name, e))
            log.write("Could not write %s: %s" % (name, e))

    export("cameras.xml", lambda p: chunk.exportCameras(p, format=Metashape.CamerasFormatXML))
    for i, sensor in enumerate(chunk.sensors):
        export("calibration-%d.xml" % i,
               lambda p, sensor=sensor: sensor.calibration.save(p, format=Metashape.CalibrationFormatXML))
    result["sensors"] = [{"label": sn.label, "width": sn.width, "height": sn.height,
                          "focal_length_mm": sn.focal_length, "pixel_size_mm": [sn.pixel_width, sn.pixel_height],
                          "f_px": sn.calibration.f if sn.calibration else None}
                         for sn in chunk.sensors]
    export("reference.csv", lambda p: chunk.exportReference(
        p, format=Metashape.ReferenceFormatCSV, items=Metashape.ReferenceItemsCameras,
        columns="noxyzuvwUVWdef", delimiter=","))
    export("project.psx", doc.save)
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
