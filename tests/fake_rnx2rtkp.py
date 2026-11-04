"""Stands in for RTKLIB's rnx2rtkp: reads -k conf -o out, writes a short fixed solution at the base's
position, with progress on stderr as rnx2rtkp does. FAKE_RNX2RTKP_FAIL=1 makes it fail."""

import os
import sys

args = sys.argv[1:]
conf = args[args.index("-k") + 1]
out = args[args.index("-o") + 1]
opts = dict(line.split("=", 1) for line in open(conf) if "=" in line)
opts = {k.strip(): v.strip() for k, v in opts.items()}
if os.environ.get("FAKE_RNX2RTKP_FAIL"):
    sys.stderr.write("error : no obs data\n")
    sys.exit(1)
lat, lon, h = (float(opts[f"ant2-pos{k}"]) for k in (1, 2, 3))
with open(out, "w") as f:
    f.write(f"% program   : fake rnx2rtkp\n% inp file  : {' '.join(args[4:])}\n"
            "%  GPST                  latitude(deg) longitude(deg)  height(m)   Q  ns   sdn(m)   sde(m)   sdu(m)\n")
    for k in range(5):
        sys.stderr.write(f"\rprocessing : 2023/10/13 22:15:3{k} Q=1")
        f.write(f"2023/10/13 22:15:3{k}.000   {lat:.9f}  {lon:.9f}  {h + 60:9.4f}   {1 if k < 4 else 2}  8"
                f"  0.0050  0.0050  0.0100\n")
sys.stderr.write("\n")
