"""Stands in for `metashape -r <script> <job.json>` in tests: follows the runner's file protocol.

The job's label picks the behaviour: "ok" (default), "fail" (result with ok=false),
"crash" (no result.json at all). A products job writes a small DSM, orthomosaic and PLY cloud.
"""

import csv
import json
import sys
from pathlib import Path

assert sys.argv[1] == "-r"
job = json.loads(Path(sys.argv[3]).read_text())
out = Path(job["out_dir"])
mode = job.get("label") or "ok"
if job["task"] == "products":
    sys.path.insert(0, str(Path(__file__).parents[1]))
    import numpy as np
    import tifffile
    from mmvii_studio.geodata import write_ply

    def geotiff(name, data, rgb=False):
        """Like Metashape: bands as extra samples (unspecified), then an alpha sample."""
        tags = [(33550, 12, 3, (0.5, 0.5, 0.0), False), (33922, 12, 6, (0, 0, 0, 491000.0, 5455010.0, 0.0), False)]
        n = 1 if data.ndim == 2 else data.shape[2]
        extra = None if n == 1 else ["unspecified"] * (n - (3 if rgb else 1) - 1) + ["unassalpha"]
        tifffile.imwrite(out / name, data, extratags=tags, compression="zlib", extrasamples=extra,
                         photometric="rgb" if rgb else "minisblack", planarconfig="contig" if n > 1 else None)

    (out / "studio-job.log").write_text("fake Metashape products\n")
    bands = job["bands"] or ["RGB"]
    yy, xx = np.mgrid[0:20, 0:30]
    dem = (50 + 0.1 * xx + 0.05 * yy).astype(np.float32)
    dem[0, 0] = -32767
    geotiff("dsm_preview.tif", dem)
    n = 3 if bands == ["RGB"] else len(bands)
    ortho = np.dstack([np.full((20, 30), 1000 * (k + 1), np.uint16) for k in range(n)]
                      + [np.where(xx > 0, 65535, 0).astype(np.uint16)])
    geotiff("orthomosaic_preview.tif", ortho, rgb=bands == ["RGB"])
    xyz = np.column_stack([491000 + np.arange(100.0), 5455000 + np.zeros(100), 50 + np.zeros(100)])
    # Like Metashape: a band is named red, green or blue if it is called that, else "color"
    names = ["red", "green", "blue"] if bands == ["RGB"] else bands
    write_ply(out / "cloud.ply", xyz, [(b.lower() if b.lower() in ("red", "green", "blue") else "color",
                                        np.full(100, 1000 * (k + 1), np.uint16)) for k, b in enumerate(names)])
    raster = {"resolution": 0.5, "width": 30, "height": 20}
    products = [{"name": "Point cloud", "kind": "cloud", "files": {"ply": "cloud.ply"}, "info": {"points": 100, "bands": job["bands"]}},
                {"name": "DSM", "kind": "dem", "files": {"preview": "dsm_preview.tif"}, "info": {**raster, "min": 50.0, "max": 54.0}},
                {"name": "Orthomosaic", "kind": "ortho", "files": {"preview": "orthomosaic_preview.tif"},
                 "info": {**raster, "bands": job["bands"]}}]
    (out / "result.json").write_text(json.dumps({"ok": True, "task": "products", "metashape_version": "fake",
                                                 "settings": job["settings"], "products": products, "warnings": []}))
    sys.exit(0)
if mode == "hang":  # the script never starts: no log, Metashape stays open
    import time
    time.sleep(60)
with open(out / "studio-job.log", "w") as log:
    log.write(f"fake Metashape, {len(job['images'])} images\n")
    if mode == "crash":
        log.write("Traceback: boom\n")
        sys.exit(3)
if mode == "fail":
    (out / "result.json").write_text(json.dumps({"ok": False, "error": "RuntimeError: no licence"}))
    sys.exit(0)

cols = ["label", "path", "enabled", "aligned", "quality", "ref_x", "ref_y", "ref_z",
        "est_x", "est_y", "est_z", "est_yaw", "est_pitch", "est_roll"]
with open(out / "cameras.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for k, p in enumerate(job["images"]):
        aligned = k > 0  # the first image fails to align
        est = [100.0 + k, 200.0, 50.5] if aligned else ["", "", ""]
        ypr = [1.0, 2.0, 3.0] if aligned else ["", "", ""]
        w.writerow([Path(p).stem, p, 1, int(aligned), 0.8, 100.0 + k, 200.0, 50.0, *est, *ypr])
if job["settings"].get("detect_targets"):
    (out / "markers.csv").write_text("label,projections,x,y,z,error_px\n"
                                     "target 1,12,0.0,0.0,0.0,0.31\ntarget 2,9,3.6725,0.0,0.0,0.42\n")
    rows = "".join(f"{b['a']}_{b['b']},{b['distance']},{b['distance'] + 0.0005},0.0005\n" for b in job["scalebars"])
    (out / "scalebars.csv").write_text("label,distance,estimated,error\n" + rows)
(out / "result.json").write_text(json.dumps({"ok": True, "metashape_version": "fake", "aligned": len(job["images"]) - 1,
                                             "settings": job["settings"], "crs": job["crs"],
                                             "bands": job.get("bands", []), "filegroups": job.get("filegroups")}))
(out / "project.psx").write_text("fake")
