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
| Camera calibration info | **Cameras & lenses** tab: one row per camera model, band and image size. For the selected row: sensor size, focal length, field of view, ground sampling distance and image footprint at a flying height (from DJI's relative altitude or the GPS altitudes, editable), the spectral band (XMP, or the book's RedEdge-M table), and the nominal (EXIF), factory (MicaSense / DJI XMP) and Metashape calibrations side by side with their radial distortion curves |

Not yet available with MMVII (Metashape does them, see below): marker placement in images, alignment and bundle adjustment, camera
calibration estimation, dense cloud, DEM, orthomosaic.

## Metashape reference

Agisoft Metashape Pro is the reference that MMVII's results are checked against. With a
licensed Metashape installed:

| Book step | Studio |
|---|---|
| Estimate Image Quality, Convert reference, Align Photos (Fig. 6), Optimize Cameras | *Metashape ▸ Align photos (reference)…*: one band at a time, the book's settings by default |
| Reference pane, estimated values | **Metashape** tab: estimated position and yaw/pitch/roll of each image, and its distance to the GPS position |
| Detect Markers, scale bars, Update / Optimize (close-range labs) | Same dialog: *Coded targets* (circular 12–20 bit, or Auto) and *Scale bars*, one per line as `1 2 3.672` (target 1 to target 2, metres). Marker reprojection errors and given vs estimated scale-bar lengths show in the **Metashape** tab and go to `markers.csv` / `scalebars.csv`. Photos without GPS stay in Metashape's local frame, metric once scaled |
| Show Cameras / Show Markers (Model view) | **3D** tab: *Show* check boxes for GPS positions, aligned cameras (drawn as frusta: image rectangle, top edge marked), coded targets, GCPs and the dense cloud. The image selected in the table is highlighted |
| Each band in its own chunk, or all bands at once | The Align dialog's *Images* list has each band, and **Multispectral** when there are two or more non-RGB bands: complete captures are added as one multi-camera system (`MultiplaneLayout`, bands in the order Blue, Green, Red, RedEdge, NIR), so the cloud and orthomosaic carry every band. Its result shows under *All bands* |
| Build Dense Cloud, Filter (ch. 2.1), Build DEM, Classify Ground Points (2.2), Build Orthomosaic (2.3), Export Dense Cloud to LAS (3.1), Export Orthomosaic to GeoTIFF and Google Earth (3.2) | *Metashape ▸ Build products…* on the shown alignment: depth-map quality and filtering, a confidence filter, DSM, DTM (ground class), orthomosaic on the DSM; for a multispectral rig also reflectance calibration (panels, sun sensor) and NDVI. Writes into `Metashape-Reference/<band>/Products/` |
| Ortho view of the DEM and orthomosaic | **Products** tab: DSM / DTM with hillshade, the orthomosaic in natural colour, colour infrared, NDVI or one band, and the NDVI raster, from preview GeoTIFFs. The **3D** tab draws up to 1.5 M points of the dense cloud: natural colour, or NDVI for a multispectral rig |
| — | *Metashape ▸ Compare with MMVII orientation…*: per-image centre differences against an `MMVII-PhgrProj/Ori/<name>` folder, raw and after a best-fit similarity transform |

Studio writes a job file, runs `metashape -r mmvii_studio/metashape_jobs/align.py job.json`,
and reads back what the script writes into `Metashape-Reference/<band>/` in the project:
`cameras.csv` (Studio's table), `cameras.xml` and `calibration-N.xml` (Metashape XML),
`reference.csv`, `report.pdf`, `project.psx` and `result.json` (version, settings, counts,
timings).

*Build products* runs `products.py` on that `project.psx` and saves the products into it. Its
`Products/` folder holds `cloud.las`, `cloud.ply` (all bands, for Studio), `dsm.tif`, `dtm.tif`,
`orthomosaic.tif`, `ndvi.tif` (Deflate, tiled BigTIFF with overviews), a `*_preview.tif` of each
(at most 2048 pixels a side), `orthomosaic.kmz`, `report.pdf` and its own `result.json`. DEMs
use -32767 for no data. NDVI is `(NIR - Red) / (NIR + Red)` over B1..Bn in the rig's band order;
without reflectance calibration it is computed from raw values. On the Mac's demo licence,
depth maps and the dense cloud build but DEMs and every export need a licence.

- Studio looks for Metashape in `$METASHAPE_EXE`, then on `PATH`, then in the default install
  folders.
- Metashape's window opens while it runs (`-platform offscreen` does not run scripts on
  Windows). A floating licence seat is taken for the duration of the run.
- On Windows keep the project path short: Metashape's Python does not handle paths over 260
  characters, and Studio refuses to start a run that would hit that limit.

## Orthorectification (Studio's own)

*Ortho ▸ Orthorectify…* makes an ortho without Metashape's Build Orthomosaic, by differential
rectification (GEOM 3071 week 9). It uses the poses and calibrations of the Metashape alignment
shown and an elevation model, which can be Metashape's DSM or DTM, any GeoTIFF in the project
CRS (e.g. LidarBC), or a level plane. For each output cell:

1. The cell's height comes from the DEM.
2. The ground point goes through geocentric coordinates into each camera's east/north/up frame,
   since Metashape's rotations are relative to true north, not grid north.
3. The point is projected with Metashape's frame lens model.
4. Seamlines are nearest nadir: the cell comes from the image whose centre is closest.
5. That image is resampled by nearest neighbour, bilinear or cubic convolution.

A DTM gives a standard ortho. A DSM also corrects buildings and trees, but nothing tests for
occlusion, so it is not a full true ortho. A level plane leaves the relief displacement, which
shows as breaks at the seamlines. Cameras and DEM must use the same heights: *Add to DEM heights*
takes the geoid undulation for an orthometric DEM.

The output goes to `Metashape-Reference/<band>/Studio-Ortho/`:
- `ortho_<dem>.tif`: a GeoTIFF with an alpha band, plus a preview
- `source_<dem>.tif`: the image used for each cell (0 = none)
- `seams_<dem>.csv`: the seamline mismatch measured at up to 150 points where two images meet.
  At each point the same ground patch is rendered from both images and cross-correlated; the
  shift between them is the mismatch.
- `result.json`

The Products tab shows these orthos next to Metashape's, with *Seamlines* and *Source image per
cell* views. Not yet supported: colour balancing, occlusion handling, MMVII orientations, and the
slave bands of a multispectral rig (only the master band is used).

## PPK geotags (DJI MRK + .pos)

*Import ▸ PPK geotags* gives DJI images camera positions from the drone's `Timestamp.MRK` file
and, optionally, a post-processed trajectory (GEOM 3071 Lab W8). The trajectory is an Emlid
Studio or RTKLIB `.pos` file, with times in GPST or UTC and positions in degrees, d m s or ECEF.

- Each image is matched to its MRK line by the sequence number that ends its file name
  (`DJI_…_0405.JPG`).
- The time in the file name (local time) must be a constant time-zone offset from the event's
  GPS time, which rejects images from another flight.
- With a trajectory, each exposure is interpolated between the two epochs around it and gets the
  worse of their qualities. Without one, the drone's real-time MRK position is used.
- The MRK's antenna-to-camera offset (north, east, down in mm) is then added.

The map draws the geotags as rings coloured by quality: fix, float or single. The result is
saved in `Studio-PPK/geotags.csv`.

In *Metashape ▸ Align photos*, *Camera positions from PPK geotags* replaces the images' EXIF GPS
with these positions and their accuracies. A fix with no standard deviations gets 2 cm
horizontal and 4 cm vertical. Float and single solutions get at least 0.3 m and 2 m
horizontally, since their own standard deviations are optimistic. A PPK solution is in the frame
of the base station's coordinates; choose it in the dialog (for example NAD83(CSRS)). Heights
are ellipsoidal.

### Processing the trajectory with RTKLIB

*Process with RTKLIB…* in the same dialog makes the `.pos` file itself, in place of Emlid Studio.
It runs RTKLIB's `rnx2rtkp` (rtklibexplorer demo5) on the drone's RINEX observations (DJI:
`…_PPKOBS.obs`, found beside the MRK) against a base station's.

- Base position: latitude and longitude (decimal or d m s, e.g. `N54° 04' 53.229907"`), the
  mark's **ellipsoidal** height and the antenna height above the mark. A CGVD2013 height needs
  the geoid added first (Lab W8's Mon02-01: 62.540 m + N −9.46 m = 53.08 m). *From base RINEX
  header* fills in the receiver's approximate position, which is only good to metres.
- Satellite systems and frequencies are those both receivers logged. Navigation files are taken
  from both observation folders.
- Settings: kinematic, forward and backward combined, 15° elevation mask, fix-and-hold, GLONASS
  ambiguities left float.
- The solution and the `.conf` used go to `Studio-PPK/rtklib/`.

On W8 (GPS + GLONASS, L1+L2, a 200 m baseline), 86% of the 6288 epochs fix and 412 of the 520
images get a fixed position. The float ones are at the ends of the flight lines.

Studio finds `rnx2rtkp` from the path in the dialog, the `RNX2RTKP` environment variable, or
`PATH`. To build it on macOS from `app/consapp/rnx2rtkp/gcc`, add `-D_DARWIN_C_SOURCE` to
`CFLAGS` and run `make LDLIBS=-lm`.

## Accuracy and QC (ASPRS 2024)

The **QC** tab tests an ortho and a DEM against surveyed check points, following the ASPRS
Positional Accuracy Standards for Digital Geospatial Data, Edition 2, Version 2 (2024):

1. Add check points with *Use project GCPs*, or with *Load check points…* from a text file of
   name, easting, northing and height in the project CRS. Set each point's role: Check
   (independent), Control (used in the adjustment, reported separately) or Ignore.
2. Choose the ortho and the DEM: Metashape's products, Studio's orthos, or any GeoTIFF in the
   project CRS.
3. Click each check point in the full-resolution ortho chip. *Heights from DEM* reads the DEM
   pixel that contains each surveyed position (section C.11).

The report gives, for each axis, n, mean, median, sample standard deviation, min, max and RMSE.
Then:
- RMSE_H1 and RMSE_V1, the product's fit to the check points
- RMSE_H and RMSE_V, which combine that fit with the survey's own accuracy (RMSE_H2, RMSE_V2)
- RMSE_3D
- pass or fail against the target classes
- blunders: any error over 3 × the target
- bias: a mean error over 25 % of the target
- the reporting statements of section 7.16.1, worded for fewer than 30 check points when that
  applies
- what the targets require of the aerial triangulation and the ground control

For the ortho it also reports NoData holes inside the coverage. For Studio's orthos it adds the
seamline mismatch, checked against 2 × RMSE_H.

*Export report…* writes the report, a residuals CSV and the error-vector plot. Points, roles,
measurements and settings are saved in `Studio-QC/qc.json`. Not yet supported: re-running the
adjustment with different control/check splits (cross-validation).

## Run

### Quick start (photogrammetry users)

From this folder, launch Studio with one command — first run creates `.venv` automatically:

- **macOS / Linux:**
  ```bash
  ./start.sh [project-folder]
  ```
- **Windows:** double-click `start.bat` or run:
  ```bat
  start.bat [project-folder]
  ```

To check whether MMVII, RTKLIB, Metashape, and PROJ are detected without opening the GUI:
```bash
./start.sh --doctor
```

### Automatic MMVII discovery & bundling

Studio looks for `MMVII` in this order:
1. Explicit job path or `--mmvii <path>`
2. `$MMVII_BIN`
3. Saved preference (**Tools ▸ MMVII ▸ Executable…**, stored in `QSettings("MMVII", "Studio")`)
4. **Bundled MMVII** inside `mmvii_studio/vendor/mmvii/bin/`
5. `PATH`
6. Repository-relative `../bin/MMVII`
7. Common local build/install folders (`../MMVII/bin`, `~/code/MMVII/bin`, `~/MMVII/bin`, `/opt/homebrew/bin`, `/Applications/MMVII`, `C:\Program Files\MMVII\bin`, etc.)

Invalid explicit/`MMVII_BIN`/saved paths still fail closed instead of silently falling back.
To copy a local MMVII build (binary, shared libraries, `MMVII-RessourceDir/`, and
`MMVII-LocalParameters/`) directly into Studio so it works offline and ships inside installers:

```bash
python scripts/bundle_mmvii.py --auto              # finds ~/code/MMVII or PATH
# or point to a specific build:
python scripts/bundle_mmvii.py /path/to/MMVII
# or via the GUI: Tools -> MMVII -> Executable... -> "Copy MMVII into Studio bundle..."
```

### Developer setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python -m mmvii_studio [project-folder]
```

**Tools ▸ MMVII ▸ Diagnostics (offline)…** reads the binary's command inventory without running
photogrammetry or requesting a licence (`--version` is not used). **Tools ▸ Environment &
Setup Check…** summarizes MMVII (including `MMVII-RessourceDir` layout health), RTKLIB,
Metashape, and PROJ. See [docs/MMVII-native.md](docs/MMVII-native.md) for limits and job API.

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

A standalone installer (Windows `.msi`, macOS `.dmg`, or Linux package) is built with
[Briefcase](https://briefcase.readthedocs.io), configured under `[tool.briefcase]` in
`pyproject.toml`. It bundles its own Python 3.12 so the target machine needs no Python setup.

To include MMVII inside the installer, stage your built MMVII first (it is git-ignored under
`mmvii_studio/vendor/mmvii/` and automatically picked up by Briefcase `sources = ["mmvii_studio"]`):

```bash
python scripts/bundle_mmvii.py /path/to/MMVII
uv tool run --python 3.12 --from briefcase briefcase create windows --no-input
uv tool run --python 3.12 --from briefcase briefcase build windows
uv tool run --python 3.12 --from briefcase briefcase run windows        # try the built app
uv tool run --python 3.12 --from briefcase briefcase package windows --adhoc-sign
```

The MSI lands in `dist/` (about 160 MB without MMVII; unsigned, so Windows SmartScreen warns on
first install).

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
