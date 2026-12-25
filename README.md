# MMVII Studio

A desktop front end for MMVII, aimed at working through drone-mapping tutorials such as
E. Saczuk, *Processing Multi-spectral Imagery with Agisoft MetaShape Pro* (BCIT), with MMVII
doing the photogrammetry. Studio runs the `MMVII` binary and displays what it writes in
`MMVII-PhgrProj/`.

## Local frames for a turntable or walk-around model

After alignment, use **Model ▸ Define local frame…**. The Import Wizard includes this step
for walk-around, turntable and metrology projects. No geoid or GPS is required.

1. Enter source XYZ, select a control or target, or choose **Pick** and right-click a cloud point
   or mesh vertex. For precise picking, select **Full** in the 3D toolbar.
2. Pick the origin, then a point along positive X. On a park bench these could be the two
   ends of the front edge of the seat. On a turntable use the spindle centre and a rim point.
3. Pick a third point on the positive Y side of the XY plane. On the bench pick a point
   towards the back of the seat. Check the up direction before saving.
4. Enter the measured distance from the origin to the X point in metres if known.
   Leaving it blank retains the original units. Verify a second distance independently.

**Show local coordinates** toggles the view. Studio reloads the saved definition from
`Studio-LocalFrame.json` when opening the project. Recheck the definition if a new
alignment changes the source coordinates. Camera poses, source files, the clipping box,
the project CRS and downstream DEM processing retain their original coordinate system.

**Model ▸ Export cloud in local frame…** writes a separate binary PLY with all vertices,
even in Fast display mode. Use a point cloud in the same source frame. This is a point
export, so mesh faces and textures are excluded. Record the scale with the file since PLY
does not encode a project CRS.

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

## Native MMVII SfM (Image Quality, Alignment, Clean Tie Points & Optimize Cameras)

- **Image Quality (`Workflow ▸ Analyze Image Quality…`):** estimates per-image sharpness (Tenengrad + Laplacian high-frequency ratio on 8-bit and 16-bit images), populates the **Quality** column in the **Reference** pane, and lets you disable blurry frames below a threshold (default `0.50`).
- **Tie Points (`Tools ▸ Tie Points ▸ Import NIXY Tie Points…` / explicit matchers):** reads pre-computed `NIXY` track files (`<id> <image> <x> <y>`) or runs an explicit local provider (such as OpenCV SIFT + RANSAC when `opencv-python` is installed — never a silent fallback), then imports into MMVII via `MMVII ImportTiePMul`.
- **Native Alignment (`Workflow ▸ Align Photos (Native MMVII)…`):** executes the verified MMVII hierarchical SfM pipeline step-by-step through `mmvii.run_job()` (`OriCreateCalib` → `OriPoseSelecAllPAir` → `OriPoseEstimRelAllPairs` → `OriPoseEstimRelAllTriplets` → `OriPoseEstimGlobHierarchical`, plus optional `GCPAbsOri`) with live Console streaming, `Jobs` dock tracking, and cancellation.
- **Clean Tie Points (`Tools ▸ Tie Points ▸ Clean Tie Points…`):** triangulates multi-view tracks against the active MMVII orientation and filters by Metashape 2.3.2's four criteria (**Reprojection Error**, **Reconstruction Uncertainty**, **Image Count**, **Projection Accuracy**) with live affected-track counts and optional re-import via `ImportTiePMul`.
- **Optimize Cameras (`Tools ▸ Optimize Cameras (MMVII OriBundleAdj)…` or Reference pane `Optimize…`):** maps Metashape's 11 intrinsic checkboxes (`f, cx, cy, k1..k4, p1, p2, b1, b2`) directly to MMVII's `PPFzCal` regex (`F, PPx, PPy, K1..K4, p1, p2, b1, b2`), respects Reference pane **Control vs. Check** checkboxes via `GCPFilter`, supports optional `SysCoCreateRTL`, scale-bar topometry (`TopoDirIn`), and rigid rig constraints (`InInstrBlock`/`OutInstrBlock`/`BOI`), and auto-loads the optimized orientation into the 3D, Reference, Lenses, and Photo views.

## Coded Targets, Scale Bars, Multispectral Rig & Reflectance

- **Coded Targets (`Tools ▸ Markers ▸ Print / Generate Markers…` & `Detect Markers…`):** generates MMVII circular target encodings and printable sheets (`CodedTargetGenerateEncoding` + `CodedTargetGenerate` for `IGNIndoor`, `IGNDroneSym`, `IGNDroneTop`, `CERN`), extracts subpixel target centres via `MMVII CodedTargetCircExtract` (with optional OpenCV AprilTag/ArUco when `opencv-contrib-python` is installed), and imports observations directly into `MarkerStore`.
- **Scale Bars (`Tools ▸ Markers ▸ Scale Bars…` & Workspace `Add Scale Bar`):** manages persistent marker-pair distances (`Studio-ScaleBars/scalebars.json`), triangulates 3D endpoint distances and millimetre residuals in the **Reference** pane, writes COMP3D `.obs` distance files (code `3`), runs `MMVII ImportOBS`, and feeds `TopoDirIn=<TopoDir>` into `Optimize Cameras (OriBundleAdj)`.
- **Multispectral Rigid Rig (`Tools ▸ Camera ▸ Multispectral Rigid Rig (MMVII BlockInstr)…`):** computes master-to-slave lever arms (mm) and boresight angles (deg) directly from the active MMVII orientation via SVD chordal rotation averaging, configures `MMVII BlockInstrEdit` + `BlockInstrInitCam` (with MicaSense, DJI Mavic 3M, and Split Bayer presets), and binds the calibrated block into `OriBundleAdj` (`InInstrBlock` / `OutInstrBlock` / `BOI`).
- **Native Radiometric & Reflectance Calibration (`Tools ▸ Calibrate Reflectance…`):** converts single-band MicaSense and DJI multispectral imagery to 16-bit reflectance TIFFs (`32768 = 100%`) purely in NumPy + Pillow (black-level subtraction, radial vignette polynomial, row-gradient exposure/gain, calibrated reflectance panel ROI scaling, and DLS sun-sensor irradiance compensation) and includes a safe AST-validated spectral index / band-math engine (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `OSAVI`, `EVI2`, `CIrededge`, `CIgreen`, or custom formulas).

## Dense Cloud, Ground Classification, DSM/DTM, Contours & True-Ortho

- **Explicit Dense MVS Provider (`Workflow ▸ Build Point Cloud…`):** exports MMVII orientations directly to COLMAP `OPENCV` models (`cameras.txt`, `images.txt`, `points3D.txt`), drives explicit companion dense MVS pipelines (**OpenMVS** `InterfaceCOLMAP` + `DensifyPointCloud`, **COLMAP** PatchMatch Stereo + Fusion, or verified **MMVII** `EpipRectification` + `DenseMatchEpipGen`), or loads existing binary/ASCII PLY clouds straight into the 3D scene.
- **3D Region Box, Cloud Modes & Predefined Views (`Model (3D)` tab):** auto-fits a wireframe 3D Region Box for clipping (`RegionBox`), switches dense point cloud rendering between **Colors**, **Elevation**, **Classes** (ASPRS palette), and **Confidence**, and adds one-click **Top / Front / Side / Reset** predefined camera views.
- **Ground Point Classification (`Tools ▸ Point Cloud ▸ Classify Ground Points…`):** classifies bare-earth ground points (ASPRS class `2`) vs. structures/vegetation via **PDAL** `filters.smrf` when available or a zero-dependency vectorized NumPy progressive morphological filter, matching Metashape 2.3.2 parameters (`Max angle`, `Max distance`, `Cell size`, `Max terrain slope`).
- **DSM / DTM Gridding & Contours (`Workflow ▸ Build DEM…`, `Tools ▸ Generate Contours…`):** grids full point clouds into **DSM** GeoTIFFs (max Z) or ground-class-filtered clouds into **DTM** GeoTIFFs (mean Z with hole interpolation) saved under `Studio-Products/`, extracts elevation contours to **GeoJSON** or **AutoCAD DXF** (`gdal_contour` or native `contourpy` marching squares), and adds **Slope (deg)**, **Aspect (deg)**, and **Contours** overlay toggles in the **Ortho / Products** tab.
- **True-Ortho & Interactive Seamline Editing (`Workflow ▸ Build Orthomosaic…`, `Ortho` tab `Draw Patch`):** extends Studio's differential orthorectifier (for both MMVII and Metashape orientations) with vectorized DEM line-of-sight **occlusion visibility checks**, regularized log-space per-camera **radiometric color balancing** across seamlines, and interactive polygon **Draw Patch** source-image overrides applied in-place.

## Mesh & Texture, Shapes/Volumes, Batch Process, Scripting & PDF Reports

- **3D Mesh & Texturing (`Workflow ▸ Build Model (Mesh & Texture)…`):** drives explicit **OpenMVS** `ReconstructMesh` → `RefineMesh` → `TextureMesh` pipelines when OpenMVS is installed, or triangulates any Studio/Metashape DSM/DTM GeoTIFF directly into a UV-textured Wavefront `.obj` + `.mtl` 2.5D surface mesh displayed in the **3D** tab's **Mesh** layer.
- **2D/3D Shapes, Elevation Profile & Stockpile Volume (`Tools ▸ Shapes, Elevation Profile & Volume…`):** persistent per-project vector shapes (`Studio-Shapes/shapes.json`) with **GeoJSON** import/export and **DXF R12** export, live DEM **Elevation Profile** sampling + CSV export, and **Stockpile Cut/Fill Volume** measurement against a best-fit boundary plane, mean boundary elevation, or custom base level.
- **Batch Process Runner (`Workflow ▸ Batch Process…`):** chains repeatable processing stages (`scan_images`, `analyze_quality`, `classify_ground`, `build_dem`, `build_contours`, `build_mesh`, `build_ortho`, `generate_report`, `run_mmvii`) into JSON-serializable plans with cancellation and Jobs dock progress.
- **Python Scripting API, Console & `-r script.py` (`View ▸ Panes ▸ Python Console`, `Tools ▸ Run Script…`):** embeds a live Python REPL pre-bound to `Studio` (`mmvii_studio.studio_api`), `doc`, `chunk`, `window`, and `np`, and supports headless CLI automation via `mmvii-studio -r pipeline.py [project_folder]` (mirroring `MetashapePro -r`).
- **Full PDF Processing Report (`File ▸ Export ▸ Generate Report (PDF)…`):** generates multi-page vector PDF reports (survey summary & 2D camera/GCP/shape map, camera calibration table & radial distortion plots, GCP/Check & scale-bar tables, and DEM hillshade/histogram, orthomosaic preview, and shape/volume measurements).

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

The Products tab shows these orthos next to Metashape's, with *Seamlines*, *Source image per
cell*, and interactive *Draw Patch* views. Supports both MMVII and Metashape orientations,
optional DEM occlusion checks (true-ortho), per-camera radiometric colour balancing, and **full
multi-band multispectral rig orthomosaics** (projecting all slave bands onto shared master
seamlines using solved poses or rigid lever-arm/boresight extrinsics, optional calibrated 16-bit
reflectance substitution from `Studio-Reflectance/`, and automatic `NDVI`, `NDRE`, `GNDVI`, `SAVI`,
or custom band-math index GeoTIFFs).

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
uv venv .venv && uv pip install --python .venv/bin/python -e '.[test,raw]'
.venv/bin/python -m mmvii_studio [project-folder]
```

The `raw` extra pulls in LibRaw (through `rawpy`) and is needed only to split camera raw
files into per-channel colour bands; everything else (including reading raw EXIF and
Blackmagic RAW IMU tracks) works without it.

**Tools ▸ MMVII ▸ Diagnostics (offline)…** reads the binary's command inventory without running
photogrammetry or requesting a licence (`--version` is not used). **Tools ▸ Environment &
Setup Check…** summarizes MMVII (including `MMVII-RessourceDir` layout health), RTKLIB,
Metashape, and PROJ. See [docs/MMVII-native.md](docs/MMVII-native.md) for limits and job API.

The project folder is the folder holding the images (subfolders such as MicaSense
`0000SET/000/` are scanned too). Studio writes `studio.json` and, through MMVII,
`MMVII-PhgrProj/` there.

## Camera raw and colour depth

MMVII computes on single-channel images: `cIm2D` with `eTN_U_INT2` (16-bit) or
`eTN_REAL4`. Its `cRGBImage` is three 8-bit planes and is marked in
`include/MMVII_Image2D.h` as "made for visu, not for intensive computation", so colour
is not something MMVII can match on. A raw file handed to MMVII directly is read as the
**8-bit JPEG preview** inside it, which throws away the sensor's full depth: a Canon EOS
M CR2 holds about 13 000 distinct levels per channel against 256 in that preview.

So Studio does not demosaic. *File ▸ Import ▸ Extract raw colour bands…* splits the colour
filter array into one single-channel plane per filter — `IMG_1753_R.tif`, `_G1`, `_G2`,
`_B` — each half width and half height, 16-bit, which MMVII reads as `U_INT2`. The four
planes of one shot become the bands of one capture, exactly as a MicaSense rig's five
files do, and the raw file stays in the capture as the band `Raw`. Nothing is
interpolated: demosaicing invents detail that is correlated between channels and can
bias tie points, while a split mosaic keeps every value a real measurement. The two
greens are kept apart rather than averaged.

Each plane is written with the camera, the focal length and **half** the sensor's
focal-plane resolution, since its pixels cover two sensor pixels. Studio and exiftool
read that back; MMVII does not, because it reads no EXIF from TIFF files at all (a
synthetic TIFF whose EXIF exiftool reads fine still shows "No Exif metadata" in
`MMVII ImageMetadata`). MMVII therefore gets the geometry two other ways, both written
by *Extract raw colour bands…* into the project and not into the shared MMVII
installation:

- a camera in `MMVII-PhgrProj/MetaData/Std/CameraDataBase.xml` (the `LocalFolder`
  database, which MMVII loads last and so overrides `MMVII-RessourceDir/`)
- `ModelCam` and `Focalmm` rules in `MMVII-PhgrProj/MetaData/Std/CalcMTD.xml`, matched
  against the plane filenames

After that, `MMVII OriCreateCalib "IMG_...._G1.tif" CalibG1` succeeds, with the focal
length in pixels halved against the full frame (22 mm / 8.7606 µm = 2511 px for the
EOS M and its EF-M 22 mm).

## Blackmagic RAW camera motion

A Blackmagic Pocket Cinema Camera (firmware 7.9 and later) records a 6-DOF IMU into the
`.braw` file: a gyroscope in rad/s and an accelerometer in m/s². Neither needs Blackmagic's
SDK to read — a `.braw` is an ISO-BMFF container, the clip metadata is a QuickTime
`keys`/`ilst` table in `moov/meta`, and the IMU lives in two timed-metadata tracks whose
samples are 20-byte boxes (`mogy` for gyroscope, `moac` for accelerometer, three
little-endian float32 each).

*File ▸ Import ▸ BRAW camera motion…* reads every `.braw` in the project and writes, next to each
clip, a `<clip>_attitude.csv` (per frame: roll, pitch, yaw and a quaternion) and a
`<clip>.ori` for `MMVII ImportOri`:

```bash
MMVII ImportOri A004_01010039_C042.ori NXYZWPK Calib InitIMU AngU=degree
```

Two things it gives you that the pictures alone do not:

- **Attitude per frame.** The accelerometer sees gravity, so roll and pitch do not drift.
  Yaw is *not* observable from a gyroscope and accelerometer alone: it starts at zero and
  drifts, and fixing heading needs a magnetometer, GNSS motion, or the photogrammetry.
- **Rolling-shutter timing.** `sensor_line_time` × the captured rows gives the readout
  time — 7.83 ms for the Pocket 4K's 1920×1080 crop, 16.22 ms at 4096×2160. On a moving
  CMOS camera that is a systematic geometric error in every frame.

Per-frame `bmdf` boxes also carry focal length (`"14mm"`), aperture, ISO, shutter angle,
focus distance and white balance. Focal length matters most: on a zoom it can change
during a clip. The sensor *size* is not in the file, so `KNOWN_SENSORS` in
[braw.py](mmvii_studio/braw.py) holds published figures (Pocket 4K: 18.96 mm across 4096
native pixels) to turn mm into pixels — 14 mm / 4.6289 µm = 3024 px. Verify those against
your own body before trusting a calibration built on them.

### Things found the hard way

- **Firmware 7.9.1 lies about the IMU sample rate.** The metadata tracks always declare a
  timescale of 999 with a sample delta of 1, i.e. 999 Hz, whatever the real rate is.
  Measured against the video duration on one Pocket 4K: 999 Hz at 24.000 fps, but 395.6 Hz
  at 23.976 fps, 664.1 Hz at 29.97 fps and 1030.9 Hz at 60 fps. Firmware 8.1 clips were
  correct. Believing the declared rate on a 23.976 fps clip stretches IMU time by 2.5× and
  ruins the integration, so `read_imu` derives the rate from the video duration whenever
  the two disagree by more than 2%, and says so in the log.
- **OIS does not have to be off.** Clips recorded with `ois_enable = 1` still carried a
  full set of IMU samples, contrary to a widely repeated forum claim.
- **The accelerometer reads about 2.4% high.** Gravity came out at 10.01–10.07 m/s² across
  clips instead of 9.807, consistently, which is a scale error rather than noise. It does
  not affect the gravity *direction*, so attitude is unharmed, but do not use the
  magnitudes without calibrating.
- **The positions in the .ori file are zeros.** An IMU gives attitude, not position;
  integrating its accelerometer twice drifts hopelessly. MMVII's format demands X, Y and Z,
  so they are placeholders to be replaced from GNSS or resection, or left for the bundle
  adjustment. The angles likewise need a boresight rotation between IMU and lens before
  they are camera angles — on the clips tested, gravity lies along the IMU's Y axis, which
  shows up as a constant ~90° roll if you ask for `reference="gravity"`.

Decoding pictures out of a `.braw` still needs Blackmagic's SDK, so the Bayer-plane
splitting described above does not apply to BRAW.

## Notes

- **Axis order.** MMVII reads coordinates in the CRS's official axis order, which is
  latitude first for EPSG:4326. Studio keeps x = easting/longitude and y = northing/latitude,
  and swaps them when writing files for MMVII.
- **GCP files.** MMVII splits fields on spaces and commas, so empty CSV fields would shift
  columns. Studio writes a clean `GCP-<set>.txt` file and imports that instead.
- **Windows.** The MMVII executable must be a real `MMVII.exe`. Batch and command wrappers
  (`.bat`/`.cmd`) are deliberately rejected: they re-enter through a command interpreter and
  would escape Studio's process-ownership cleanup. Tests that fake MMVII with POSIX shebang
  scripts, and the macOS dylib/release-script checks, skip on Windows; the rest of the suite
  runs on `windows-latest` CI exactly as on Linux.

## Installer & Homebrew Releases

### Homebrew (macOS Apple Silicon & Linux x86_64)

Tagged releases (`v*`) and manual runs of `.github/workflows/release.yml` build:
- A standalone macOS `MMVII Studio.app` `.dmg` (`MMVII-Studio-<ver>-macos-arm64.dmg`), signed with
  your Apple Developer ID certificate + Hardened Runtime and notarized/stapled via `xcrun notarytool`
  when Apple secrets are configured (falling back to ad-hoc signing for dry-runs), paired with a
  **Homebrew Cask** (`Casks/mmvii-studio.rb`).
- Self-contained offline wheelhouse tarballs (`mmvii-studio-<ver>-macos-arm64.tar.gz`,
  `mmvii-studio-<ver>-linux-x86_64.tar.gz`) paired with a **Homebrew Formula**
  (`Formula/mmvii-studio.rb`), live smoke-tested with `brew install` + `brew test` on `macos-latest`.

Once a release tag (e.g. `v0.1.0`) is published:

```bash
brew tap KevinGriffin-new/mmvii-studio https://github.com/KevinGriffin-new/MMVII-studio

# macOS Desktop App (/Applications/MMVII Studio.app, signed & notarized):
brew install --cask mmvii-studio

# CLI / Formula (macOS Apple Silicon & Linux x86_64):
brew install mmvii-studio
mmvii-studio --doctor
mmvii-studio [project-folder]
```

#### Apple Developer ID Signing & Notarization Secrets (GitHub Actions)

Add these 5 secrets under **Repository Settings ▸ Secrets and variables ▸ Actions** (same names
used in `music-chop`). Tagged releases (`v*`) fail fast if signing or notarization secrets are
missing so an unsigned build is never published; manual dry-runs (`publish_release: false`)
fall back to ad-hoc signing until secrets are added.

| Secret | Required for | How to obtain |
|---|---|---|
| `MACOS_CERT_P12` | Developer ID signing | Export *Developer ID Application* cert + private key from Keychain Access as `.p12`, then `base64 -i cert.p12 \| pbcopy` |
| `MACOS_CERT_PASSWORD` | Developer ID signing | Password chosen when exporting the `.p12` |
| `APPLE_ID` | Notarization | Apple Developer account email |
| `APPLE_APP_PASSWORD` | Notarization | App-specific password (`appleid.apple.com` ▸ Sign-In & Security) |
| `APPLE_TEAM_ID` | Notarization | 10-character Apple Developer Team ID |
| `APPLE_API_KEY_P8_BASE64` / `_ID` / `_ISSUER_ID` | Optional alternative | App Store Connect API key (used if `APPLE_ID` is unset) |

Local macOS signing & notarization also works directly against your existing keychain profile:
```bash
DEVELOPER_ID="Developer ID Application: ..." NOTARY_PROFILE=your-notary-profile \
  scripts/sign_and_notarize_macos.sh "build/mmvii-studio/macos/app/MMVII Studio.app" dist/MMVII-Studio.dmg
```

To build a dry-run Homebrew release bundle without publishing a GitHub Release, trigger
*Actions ▸ Release & Homebrew Formula ▸ Run workflow* (leaving `publish_release` unchecked)
and download `homebrew-release-v<ver>`. You can also optionally set repository secrets
`HOMEBREW_TAP_REPO` (e.g. `KevinGriffin-new/homebrew-tap`) and `HOMEBREW_TAP_TOKEN` so tagged
releases automatically push `Formula/mmvii-studio.rb` and `Casks/mmvii-studio.rb` to a dedicated tap.

### Standalone native installer (Briefcase)

Tagged releases and workflow_dispatch dry-runs of `.github/workflows/release.yml`
build the Windows artifacts automatically: `MMVII-Studio-<ver>-windows-x64.msi`
(ad-hoc signed until a code-signing certificate is configured) and the offline
wheelhouse `mmvii-studio-<ver>-windows-x86_64.tar.gz`, each with a SHA-256
sidecar. The job smoke-tests the packaged app (`--doctor`) before uploading.
The local commands below remain for development builds on your own machine.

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

## MCP Server (AI / Agent Integration)

MMVII Studio includes a zero-dependency headless **Model Context Protocol (MCP)** stdio server
(`mmvii-studio --mcp` or `mmvii-studio-mcp`) so AI assistants (Antigravity, Claude Desktop,
Claude Code, Cursor, etc.) can drive photogrammetry workflows directly without launching Qt:

- **Tools:** `studio_doctor`, `project_inspect`, `analyze_image_quality`, `inspect_orientation`,
  `compare_orientations`, `clean_tiepoints`, `evaluate_scalebars`, `estimate_rig_extrinsics`,
  `calibrate_reflectance`, `evaluate_band_math`, `start_mmvii_job` (sync or async with
  `job_status` / `job_cancel`), and `run_benchmarks`.
- **Resources & prompts:** `mmvii-studio://doctor`, `mmvii-studio://spectral-indices`,
  `mmvii-studio://rig-presets`, `mmvii-studio://benchmarks/presets`, plus `photogrammetry_qc_audit`
  and `multispectral_reflectance_pipeline` prompt templates.

Add it to your MCP client config (using the Homebrew-installed binary or your `.venv`):

```json
{
  "mcpServers": {
    "mmvii-studio": {
      "command": "mmvii-studio",
      "args": ["--mcp"]
    }
  }
}
```

## Tests & Performance Benchmarks

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests
.venv/bin/python scripts/bench_studio.py --preset ci --check-budgets
.venv/bin/python scripts/bench_studio.py --preset medium --json-out bench.json
.venv/bin/python tests/make_demo.py /tmp/demo   # synthetic RedEdge-M flight + Boundary.csv
STUDIO_TEST_METASHAPE=1 .venv/bin/python -m pytest tests -k real   # aligns a rendered flight in Metashape
```

GitHub Actions (`.github/workflows/ci.yml`) runs both the headless pytest suite and the
timed benchmark suite (`--preset ci --check-budgets`) on every push and pull request,
posting the benchmark table to the Actions Job Summary and archiving `bench-report.json`.
You can also trigger a `medium` load test manually via *Actions ▸ CI & Performance Benchmarks ▸ Run workflow*.

`synth.make_textured_flight` renders nadir images of textured hills with GPS EXIF and a
`truth.csv` of the true camera centres. Metashape aligns them, so the flight can serve as a
small end-to-end test of the Metashape and, later, the MMVII pipeline.

## Sample data

- MicaSense RedEdge raw captures (about 8 MB each): https://sample.micasense.com
- ICAERUS DJI Mavic 3M and Mavic 3 datasets: https://github.com/ICAERUS-EU/Zenodo_Datasets
  (for example https://zenodo.org/records/15114347, 342 RGB images, 6.1 GB)

## Licence

CeCILL-B, the same licence as MMVII. See [LICENSE.md](LICENSE.md).
