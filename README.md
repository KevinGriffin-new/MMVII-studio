# MMVII Studio

A desktop front end for MMVII, aimed at working through drone-mapping tutorials such as
E. Saczuk, *Processing Multi-spectral Imagery with Agisoft MetaShape Pro* (BCIT), with MMVII
doing the photogrammetry. Studio runs the `MMVII` binary and displays what it writes in
`MMVII-PhgrProj/`.

## Phase 1 (this version)

| Book step | Studio |
|---|---|
| Import photos | *Project ▸ Open folder* and *Import ▸ Scan images* read EXIF and XMP: GPS, camera, focal length, pixel size, band |
| Show only one band | The **Show** box filters by band. MicaSense `IMG_xxxx_N.tif` and DJI Mavic 3M `_MS_*.TIF` / `_D.JPG` files are grouped into captures |
| Camera centres (Fig. 2) | **Map** tab: camera centres and GCPs in the project CRS. Click a point to select its image |
| Reference pane | **Images** and **Ground control points** docks |
| Convert reference / set CRS (EPSG:6653) | *Project ▸ Coordinate system…* (empty = UTM zone of the GPS positions) |
| Import Reference (CSV, start at row 2) | *Import ▸ Ground control points…*: column roles, header rows, GCP CRS, accuracy. Runs `MMVII ImportGCP` and converts to the project CRS when needed |
| Geoids (ch. 1.1) | The **3D** tab warns when PROJ is missing the geoid grid needed for heights |
| Camera calibration info | **Cameras** tab: one row per camera model, band and image size |

Not yet available: marker placement in images, alignment and bundle adjustment, camera
calibration estimation, dense cloud, DEM, orthomosaic.

## Metashape reference

Agisoft Metashape Pro is the reference that MMVII's results are checked against. With a
licensed Metashape installed:

| Book step | Studio |
|---|---|
| Estimate Image Quality, Convert reference, Align Photos (Fig. 6), Optimize Cameras | *Metashape ▸ Align photos (reference)…*: one band at a time, the book's settings by default |
| Reference pane, estimated values | **Metashape** tab: estimated position and yaw/pitch/roll of each image, and its distance to the GPS position |
| Detect Markers, scale bars, Update / Optimize (close-range labs) | Same dialog: *Coded targets* (circular 12–20 bit, or Auto) and *Scale bars*, one per line as `1 2 3.672` (target 1 to target 2, metres). Marker reprojection errors and given vs estimated scale-bar lengths show in the **Metashape** tab and go to `markers.csv` / `scalebars.csv`. Photos without GPS stay in Metashape's local frame, metric once scaled |
| Show Cameras / Show Markers (Model view) | **3D** tab: *Show* check boxes for GPS positions, aligned cameras (drawn as frusta: image rectangle, top edge marked), coded targets and GCPs. The image selected in the table is highlighted |
| — | *Metashape ▸ Compare with MMVII orientation…*: per-image centre differences against an `MMVII-PhgrProj/Ori/<name>` folder, raw and after a best-fit similarity transform |

Studio writes a job file, runs `metashape -r mmvii_studio/metashape_jobs/align.py job.json`,
and reads back what the script writes into `Metashape-Reference/<band>/` in the project:
`cameras.csv` (Studio's table), `cameras.xml` and `calibration-N.xml` (Metashape XML),
`reference.csv`, `report.pdf`, `project.psx` and `result.json` (version, settings, counts,
timings).

- Studio looks for Metashape in `$METASHAPE_EXE`, then on `PATH`, then in the default install
  folders.
- Metashape's window opens while it runs (`-platform offscreen` does not run scripts on
  Windows). A floating licence seat is taken for the duration of the run.
- On Windows keep the project path short: Metashape's Python does not handle paths over 260
  characters, and Studio refuses to start a run that would hit that limit.

## Run

Needs a built MMVII (https://github.com/micmac-V2/MMVII). From this folder (the repo root
of MMVII-studio, or `studio/` inside an MMVII checkout):

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python -m mmvii_studio [project-folder]
```

Studio looks for MMVII in `$MMVII_BIN`, then on `PATH`, then in `../bin/MMVII` (when
`studio/` sits inside an MMVII checkout).

The project folder is the folder holding the images (subfolders such as MicaSense
`0000SET/000/` are scanned too). Studio writes `studio.json` and, through MMVII,
`MMVII-PhgrProj/` there.

## Notes

- **Axis order.** MMVII reads coordinates in the CRS's official axis order, which is
  latitude first for EPSG:4326. Studio keeps x = easting/longitude and y = northing/latitude,
  and swaps them when writing files for MMVII.
- **GCP files.** MMVII splits fields on spaces and commas, so empty CSV fields would shift
  columns. Studio writes a clean `GCP-<set>.txt` file and imports that instead.

## Installer

A Windows installer (`.msi`) is built with [Briefcase](https://briefcase.readthedocs.io),
configured under `[tool.briefcase]` in `pyproject.toml`. It bundles its own Python 3.12, so
the target machine needs nothing else; MMVII and Metashape are not included and are found as
described above. From the repo root:

```bash
uv tool run --python 3.12 --from briefcase briefcase create windows --no-input
uv tool run --python 3.12 --from briefcase briefcase build windows
uv tool run --python 3.12 --from briefcase briefcase run windows        # try the built app
uv tool run --python 3.12 --from briefcase briefcase package windows --adhoc-sign
```

The MSI lands in `dist/` (about 160 MB; the app is about 640 MB installed, under
`Program Files\Kevin Griffin\MMVII Studio`). It is unsigned, so Windows SmartScreen warns on
first install.

If `package` stops at "Unable to unpack WiX MSI file" even though the hash was verified,
msiexec could not read Briefcase's cache folder. Copy `wix-cli-x64.msi` from
`%LOCALAPPDATA%\BeeWare\briefcase\Cache\tools` to a plain folder, run
`msiexec /a wix-cli-x64.msi /qn TARGETDIR=<that folder>\out`, and copy `out` back as
`tools\wix`.
After changing Studio's code, `briefcase update windows` (or `build -u`) refreshes the app
before packaging. The same configuration also builds a macOS `.dmg` or a Linux package with
`briefcase package macOS` / `linux` on those systems.

## Tests

```bash
.venv/bin/python -m pytest tests
.venv/bin/python tests/make_demo.py /tmp/demo   # synthetic RedEdge-M flight + Boundary.csv
STUDIO_TEST_METASHAPE=1 .venv/bin/python -m pytest tests -k real   # aligns a rendered flight in Metashape
```

`synth.make_textured_flight` renders nadir images of textured hills with GPS EXIF and a
`truth.csv` of the true camera centres. Metashape aligns them, so the flight can serve as a
small end-to-end test of the Metashape and, later, the MMVII pipeline.

## Sample data

- MicaSense RedEdge raw captures (about 8 MB each): https://sample.micasense.com
- ICAERUS DJI Mavic 3M and Mavic 3 datasets: https://github.com/ICAERUS-EU/Zenodo_Datasets
  (for example https://zenodo.org/records/15114347, 342 RGB images, 6.1 GB)

## Licence

CeCILL-B, the same licence as MMVII. See [LICENSE.md](LICENSE.md).
