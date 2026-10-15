"""Stands in for `metashape -r <script> <job.json>` in tests: follows the runner's file protocol.

The job's label picks the behaviour: "ok" (default), "fail" (result with ok=false),
"crash" (no result.json at all).
"""

import csv
import json
import sys
from pathlib import Path

assert sys.argv[1] == "-r"
job = json.loads(Path(sys.argv[3]).read_text())
out = Path(job["out_dir"])
mode = job.get("label") or "ok"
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
                                             "settings": job["settings"], "crs": job["crs"]}))
