"""Offline subprocess fixture; deliberately does not accept --version."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

args = sys.argv[1:]
mode = args[0] if args else "inventory"
if mode == "inventory":
    print("\x1b[32mImportGCP\x1b[0m => Import GCPs")
    print("OriPoseEstimRelGlob => Native orientation (requires tracks)")
    print("OriBundleAdj: Bundle adjustment")
    print("DenseMatchEpipGen => Stereo driver")
elif mode == "echo":
    print("stdout", flush=True)
    print("stderr", file=sys.stderr, flush=True)
    print(json.dumps(args[1:]))
elif mode == "fail":
    print("diagnostic before failure", flush=True)
    sys.exit(7)
elif mode == "sleep":
    print("ready", flush=True)
    time.sleep(60)
elif mode == "flood":
    os.write(1, b"x" * (3 * 1024 * 1024))
    os.write(2, b"stderr-end")
elif mode == "utf8":
    os.write(1, b"\xe2")
    time.sleep(0.05)
    os.write(1, b"\x82\xac\xff\rprogress")
elif mode == "environment":
    print(os.environ.get("PROJ_NETWORK", "unset"))
elif mode == "write":
    Path(args[1]).write_text(args[2], encoding="utf-8")
elif mode in ("descendants", "orphan"):
    subprocess.Popen([sys.executable, __file__, "child", args[1], args[2]])
    deadline = time.monotonic() + 5
    while not Path(args[2]).exists():
        if time.monotonic() > deadline:
            sys.exit(8)
        time.sleep(0.01)
    print("ready", flush=True)
    if mode != "orphan":
        time.sleep(60)
elif mode == "child":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(args[1]).write_text(str(os.getpid()))
    subprocess.Popen([sys.executable, __file__, "grandchild", args[2]])
    time.sleep(60)
elif mode == "grandchild":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(args[1]).write_text(str(os.getpid()))
    time.sleep(60)
elif mode == "ImportGCP":
    if os.environ.get("FAKE_MMVII_GCP_FAIL"):
        sys.exit(0)  # success exit with missing/unchanged output must not be accepted
    src, fmt, name = args[1:4]
    folder = Path("MMVII-PhgrProj/ObjCoordWorld") / name
    folder.mkdir(parents=True, exist_ok=True)
    root = ET.Element("MMVII_Serialization")
    measures = ET.SubElement(ET.SubElement(root, "SetGCP"), "Measures")
    for line in Path(src).read_text().splitlines():
        if line.startswith("#"):
            continue
        n, x, y, z, *_ = line.split()
        el = ET.SubElement(measures, "el")
        ET.SubElement(el, "Name").text = "wrong" if os.environ.get("FAKE_MMVII_BAD") == "name" else n
        ET.SubElement(el, "Pt").text = "nan 2 3" if os.environ.get("FAKE_MMVII_BAD") == "nan" else f"{x} {y} {z}"
    output = folder / f"MesGCP-{name}.xml"
    ET.ElementTree(root).write(output)
    if os.environ.get("FAKE_MMVII_BAD") == "xml":
        output.write_text("<unfinished")
    print("Imported", flush=True)
else:
    print("unsupported command", file=sys.stderr)
    sys.exit(9)
