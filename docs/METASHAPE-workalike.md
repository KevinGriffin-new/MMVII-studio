# MMVII Studio — Agisoft Metashape Pro 2.3.2 Work-Alike Blueprint

> **Grounded in live Metashape Pro 2.3.2 (build 22956):** This specification is derived from a live Qt UI & Python API introspection dump of Metashape Pro 2.3.2 (`9` menus, `9` toolbars, `8` docks, `89` `Metashape.Tasks`, `176` `Chunk` methods, `141` formats), cross-referenced against the current `MMVII Studio` codebase (through commit `8c1d908`, PR #1) and `KevinGriffin-new/MMVII` (`include/MMVII_DeclareAllCmd.h`).
>
> See also [MMVII-native.md](MMVII-native.md) (offline MMVII executable settings, cancellable job foundation, and verified command boundaries) and [HANDOFF-windows.md](HANDOFF-windows.md) (Metashape reference pipeline notes).

---

## 1. Repository & Commit Workflow

- **Canonical Studio repository:** `KevinGriffin-new/MMVII-studio` (`main`). All Studio UI, workflow, backend adapter, test, and documentation changes land on `main` via feature branches (`feat/<topic>`, `docs/<topic>`, `fix/<topic>`) and Pull Requests.
- **MMVII engine repository:** `KevinGriffin-new/MMVII` (`upstream` = `micmac-V2/MMVII`) is kept strictly for inspecting MMVII C++ command schemas or proposing C++ patches—separate from Studio commits.
- **Verification baseline:** Every PR should pass the headless suite from the repo root:
  ```bash
  QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
  ```

---

## 2. Existing Baseline: What MMVII Studio Already Has

| Capability Already Built | Codebase Location | Gap vs. Metashape Pro 2.3.2 |
|---|---|---|
| Offline MMVII discovery, diagnostics, process-group cancellation, `manifest.json` logs | [`mmvii.py`](../mmvii_studio/mmvii.py), [`_process_tree.py`](../mmvii_studio/_process_tree.py), [`mmvii_dialog.py`](../mmvii_studio/gui/mmvii_dialog.py) | Single active worker today; needs multi-step **Jobs** queue dock & Batch Process |
| Project folder, EXIF/XMP scan, MicaSense / DJI Mavic 3M capture & band grouping | [`project.py`](../mmvii_studio/project.py), [`exif.py`](../mmvii_studio/exif.py), [`bands.py`](../mmvii_studio/bands.py) | Single project root (`studio.json`); no multi-chunk tree, no native image quality scoring |
| CRS picker + missing PROJ geoid grid warning (e.g. CGVD2013) | [`crs_widget.py`](../mmvii_studio/gui/crs_widget.py), [`project.py`](../mmvii_studio/project.py) | Needs `Tools ▸ Geoids...` download/embed manager |
| GCP CSV/TXT parser, axis-order swap, cancellable `MMVII ImportGCP` | [`gcp.py`](../mmvii_studio/gcp.py), [`gcp_dialog.py`](../mmvii_studio/gui/gcp_dialog.py) | No interactive 2D marker pinning (`ImportMesImGCP`) or Control/Check toggle in Reference pane |
| DJI `Timestamp.MRK` + `.pos` PPK geotagging + native RTKLIB (`rnx2rtkp`) | [`ppk.py`](../mmvii_studio/ppk.py), [`rtklib.py`](../mmvii_studio/rtklib.py), [`ppk_dialog.py`](../mmvii_studio/gui/ppk_dialog.py) | **Beyond Metashape** (replaces Emlid Studio); wire into native MMVII orientations |
| 2D Map view + 3D PyVista scene (GPS, frusta, coded targets, GCPs, 1.5M-pt cloud) | [`map_view.py`](../mmvii_studio/gui/map_view.py), [`scene_view.py`](../mmvii_studio/gui/scene_view.py) | Read-only today; needs selection tools, region box, tie-point/class/confidence modes, predefined views |
| Cameras & lenses inspector (FOV, GSD, footprint, EXIF vs XMP vs Metashape radial curves) | [`lens.py`](../mmvii_studio/lens.py), [`lens_view.py`](../mmvii_studio/gui/lens_view.py) | Needs MMVII calibration reader/writer, editable Initial/Adjusted locks, rig slave offsets |
| Metashape headless reference runner (Align, Targets, Scale Bars, Cloud, DEM, Ortho, NDVI) | [`metashape.py`](../mmvii_studio/metashape.py), [`metashape_dialog.py`](../mmvii_studio/gui/metashape_dialog.py) | Keep as optional **Reference / Validation** engine while replacing each stage with native/open backends |
| Differential orthorectifier (nearest-nadir seamlines + cross-correlation seam QC) | [`ortho.py`](../mmvii_studio/ortho.py), [`ortho_dialog.py`](../mmvii_studio/gui/ortho_dialog.py) | Needs MMVII pose support, occlusion check, color balancing, multispectral slave bands, patch editing |
| Products viewer (DEM hillshade, RGB/CIR/NDVI, seamlines, source-image map) | [`products_view.py`](../mmvii_studio/gui/products_view.py) | Matplotlib preview; needs tiled GeoTIFF pan/zoom, Slope/Aspect, `Draw Patch`, contours, basemap |
| ASPRS 2024 Accuracy & QC tab + MMVII vs Metashape Helmert comparison | [`qc.py`](../mmvii_studio/qc.py), [`qc_view.py`](../mmvii_studio/gui/qc_view.py), [`compare.py`](../mmvii_studio/compare.py) | **Beyond Metashape**; integrate into PDF Processing Report |

---

## 3. Exact Metashape Pro 2.3.2 UI Shell & Design Elements

### 3.1 Window Layout & 8 Dock Panes (Exact 2.3.2 Configuration)

Metashape Pro 2.3.2 exposes **5 visible-by-default docks** (`Workspace`, `Reference`, `Photos`, `Console`, `Jobs`) and **3 hidden-by-default docks** (`Properties`, `Animation`, `Timeline`):

```text
+---------------------------------------------------------------------------------------------------+
| Menu (9): File | Edit | View | Workflow | Model | Photo | Ortho | Tools | Help                    |
+---------------------------------------------------------------------------------------------------+
| Main Toolbar: [New][Open][Save] | [Undo][Redo] | [Nav][Select▼][Region▼][Draw▼][Ruler][Profile]   |
|               | [Del][Crop] | [Zoom+][Zoom-][Reset 0] | [Tie][Cloud][Mesh][DEM][Ortho] | [Show▼]  |
+-------------------------+-------------------------------------------------------+-----------------+
| LEFT DOCK (Tabbed)      | CENTRAL VIEWPORT TABS                                 | RIGHT DOCK      |
| [Workspace] [Reference] |  [Model] [Ortho] [Photo: IMG_0405] [Map] [Lenses] [QC]| [Properties]*   |
|                         |                                                       |  (hidden by     |
| Workspace mini-toolbar: |   +-----------------------------------------------+   |   default;      |
|  +Chunk +Photos +Marker |   | Active Viewport                               |   |   key/value     |
|  +ScaleBar | En/Dis/Del |   | • Model (3D PyVista + Basemap + Region Box)   |   |   attributes)   |
|                         |   | • Ortho (Tiled 2D GeoTIFF + Seamlines/Patch)  |   |                 |
| Reference mini-toolbar: |   | • Photo (Zoomable Marker Pin + Mask Editor)   |   |                 |
|  Import/Export/EXIF |   |   | • Cameras & Lenses / ASPRS QC (Studio extras) |   |                 |
|  Convert/Optimize/Upd | |   +-----------------------------------------------+   |                 |
|  [Src|Err|Est|Var] ⚙    |                                                       |                 |
+-------------------------+-------------------------------------------------------+-----------------+
| BOTTOM DOCK (Tabbed):  [Photos (mini-tb: En/Dis/Del | RotL/R | ResetFilter Masks Depth View▼)]   |
|                        [Console (Save/Clear/Run Script)]   [Jobs (Pause/Resume/Cancel/Clear/Pri)] |
+---------------------------------------------------------------------------------------------------+
| Status Bar: CRS (EPSG:6653) | Cursor X, Y, Z | Selection count | Active Job Progress              |
+---------------------------------------------------------------------------------------------------+
```

### 3.2 Exact Dock Mini-Toolbars to Replicate

| Dock (Default State) | Exact Metashape 2.3.2 Toolbar Actions | Priority |
|---|---|---|
| **Workspace** (visible) | `Add Chunk`, `Add Photos...`, `Add Marker`, `Add Scale Bar` \| `Enable Items`, `Disable Items`, `Remove Items` | **P0** |
| **Reference** (visible) | `Import Reference...`, `Export Reference...`, `Import Reference from EXIF` \| `Convert`, `Optimize Cameras...`, `Update Transform` \| `View Source`, `View Errors`, `View Estimated`, `View Variance` \| `Settings` | **P0** |
| **Photos** (visible) | `Enable Images`, `Disable Images`, `Remove Images` \| `Rotate Right`, `Rotate Left` \| `Reset Filter`, `Show Masks`, `Show Depth Maps`, `[Change View]` | **P0** |
| **Console** (visible) | `Save Log`, `Clear Log` \| `Run Script...` *(plus Studio's exact `MMVII` CLI echo)* | **P0** |
| **Jobs** (visible) | `Pause Selected Job`, `Resume Selected Job`, `Cancel`, `Clear History` \| `Move Selected Job Top`, `Move Selected Job Bottom` | **P1** |
| **Properties** (hidden) | `Add Attribute`, `Remove Attribute` (metadata inspector for selected chunk/camera/shape) | **P2** |
| **Animation** / **Timeline** (hidden) | Camera fly-through tracks / 4D multi-frame sequences | **P2** (defer) |

### 3.3 Exact 9-Menu Structure & Shortcuts (Scoped by Priority)

1. **`File`**: `New (Ctrl+N)`, `Open (Ctrl+O)`, `Append`, `Save (Ctrl+S)`, `Save As (Ctrl+Shift+S)`, `Import ▸` (Cameras, Markers, Reference, Masks, Shapes, Trajectory, Point Cloud, Model, DEM, Orthomosaic, Video), `Export ▸` (Point Cloud, Model, Tiled Model, Orthomosaic, DEM, Generate Report, Cameras, Markers, Reference, Masks, Shapes, Orthophotos, Convert Images), Recent Projects, `Exit (Ctrl+Q)`. *(Skip Cloud upload/download.)*
2. **`Edit`**: `Undo (Ctrl+Z)`, `Redo (Ctrl+Shift+Z)`, `Snap Type ▸` (`Axis`, `Vertex`, `Edge`, `2D`), `Invert / Grow / Shrink / Reset Selection`, `Delete Selection`, `Crop Selection`.
3. **`View`**: `Zoom In (Ctrl++)`, `Zoom Out (Ctrl+-)`, `Reset View (0)`, `Capture View`, `Full Screen (F11)`, `Panes ▸` (all 8 docks + Toolbar).
4. **`Workflow`** *(sequential pipeline)*:
   - `Add Photos...` / `Add Folder...`
   - `Align Photos...` *(P0)* | `Align Laser Scans...` *(P2)*
   - `Build Point Cloud...` *(P0)* | `Build DEM...` *(P0)* | `Build Orthomosaic...` *(P0)*
   - `Build Model...` *(P1)* | `Build Texture...` *(P1)* | `Build Tiled Model...` *(P2)* | `Build Panorama...` *(P2)*
   - `Align Chunks...` / `Merge Chunks...` *(P1)* | `Batch Process...` *(P1)*
5. **`Model`** *(3D Viewport tools & display modes)*:
   - Tools: `Navigation`, `Rectangle / Circle / Free-Form / Visible Selection`, `Draw Point / Polyline / Polygon`, `Ruler`, `Measure Profile`.
   - Transforms: `Transform Object` (`Move`, `Scale`, `Rotate`, `Reset`, `Update`), `Transform Region` (`Move`, `Resize`, `Rotate`, `Rotate to View`, `Rotate to Local Frame`, `Reset`).
   - `Show/Hide Items`: `Show Basemap` (`Satellite`, `Map`, `Customize...`), `Show Cameras`, `Show Slave Cameras`, `Show Thumbnails`, `Show Trajectory`, `Show Shapes`, `Show Markers`, `Show Matching Graph`, `Show Labels`, `Show Images (In Front / Behind / Lock)`, `Show Region`, `Show Trackball`, `Show Info`, `Show Grid`, `Show Aligned Chunks`.
   - `View Mode`: `Perspective/Orthographic (5)`, `Stereo Mode (9)`, `Single-Sided Rendering`;
     - **Tie Points**: `Colors`, `Elevation`, `Image Count`, `Variance`
     - **Point Cloud**: `Solid`, `Colors`, `Classes`, `Intensity`, `Elevation`, `Height Above Ground`, `Confidence` *(plus LiDAR: Return, Scan Angle, Source ID, Time)*
     - **Model**: `Textured`, `Shaded`, `Solid`, `Wireframe`, `Elevation`, `Confidence`, `Assigned Image`
     - **DEM** / **Orthomosaic**
   - `Predefined Views`: `Top (7)`, `Bottom (Ctrl+7)`, `Left (Ctrl+3)`, `Right (3)`, `Front (1)`, `Back (Ctrl+1)`, `Rotate Up/Down/Left/Right (8/2/4/6)`, `Flip View`.
   - `Navigation Mode`: `Object Mode` vs. `Terrain Mode`.
6. **`Photo`** *(2D Photo Viewer — critical for native MMVII GCP pinning & masking)*:
   - Tools: `Navigation (V)`, `Rectangle / Circle / Free-Form Selection`, `Draw Point / Polyline / Polygon`, `Ruler`.
   - Masking: `Rectangle Mask (M)`, `Intelligent Scissors (L)`, `Intelligent Paint (P)`, `Magic Wand (W)`.
   - Fast stepping: `Open Next Photo (PgDown)`, `Open Previous Photo (PgUp)`, `Go to Next Marker (Tab)`, `Go to Previous Marker (Shift+Tab)`.
   - `Show/Hide Items`: `Show Masks`, `Show Depth Maps`, `Show Intensity`, `Show Shapes`, `Show Markers`, `Show Marker Residuals`, `Show Labels`, `Show Points`, `Show Point Residuals`.
7. **`Ortho`** *(2D GIS / Orthomosaic / DEM Viewport)*:
   - Tools: `Navigation`, `Rectangle / Circle / Free-Form Selection`, `Draw Point / Polyline / Polygon`, **`Draw Patch`** *(seamline patching)*, `Draw Rectangle`, `Ruler`.
   - `Show/Hide Items`: `Show Basemap`, `Show Seamlines`, `Show Cameras`, `Show Markers`, `Show Shapes`, `Show Labels`.
   - `View Mode`: `DEM - Elevation`, `DEM - Slope`, `DEM - Aspect`, `Orthomosaic`, `Hillshading` toggle.
8. **`Tools`**:
   - `Markers`: `Detect Markers...`, `Detect Fiducials...`, `Print Markers...`, `Track Markers...`, `Attach Markers`, `Refine Markers`.
   - `Tie Points` *(replaces legacy Gradual Selection in 2.2/2.3)*: `Build Tie Points...`, `Thin Tie Points...`, **`Clean Tie Points...`**, `View Matches...`, `Filter by Images / Image Count / Group Count / Duration / Selection`, `Reset Filter`.
   - `Point Cloud`: `Filter Point Cloud...`, `Smooth Point Cloud...`, `Clean Point Cloud...`, `Colorize Point Cloud...`, `Classify Ground Points...`, `Classify Overlap Points...`, `Classify Points...`, `Assign Class... (Ctrl+Shift+C)`, `Select Points by Masks / Color / Shapes / Height...`, `Filter by Class / Confidence / Selection`.
   - `Model`: `Refine`, `Decimate`, `Smooth`, `Clean`, `Close Holes`, `Colorize Vertices`, `Measure Area and Volume...`, `View Model Statistics...`.
   - `DEM`: `Update DEM`, `Transform DEM...`.
   - `Orthomosaic`: `Update Orthomosaic`, `Reset Orthomosaic`, `Generate Seamlines...`, `Pansharpen Orthomosaic...`, `Generate Prescription Map...`.
   - `Camera`: `Calibrate Camera...`, `Show Chessboard...`.
   - Core dialogs: `Camera Calibration...`, `Optimize Cameras...`, `Calibrate Reflectance...`, `Calibrate Colors...`, `Set Primary Channel...`, `Set Brightness...`, `Set Raster Transform...`, `Generate Masks...`, `Generate Contours...`, `Survey Statistics...`, `Run Script... (Ctrl+R)`, `Geoids...`, `Preferences...`.
   - **Studio Extensions** *(under `Tools` / `MMVII` / `Metashape`)*: `MMVII Executable & Diagnostics`, `PPK Geotags / RTKLIB...`, `Metashape Reference Runner...`, `Compare MMVII vs. Metashape...`, `ASPRS 2024 QC...`.
9. **`Help`**: Documentation, MMVII Command Reference, About.

---

## 4. Feature & Task Parameter Parity Matrix (Metashape 2.3.2 → MMVII / Open Stack)

Every parameter default below comes from Metashape 2.3.2's `Metashape.Tasks` introspection, paired with its exact MMVII command (from `include/MMVII_DeclareAllCmd.h`) or companion engine. Per [MMVII-native.md](MMVII-native.md), every native MMVII workflow must be schema-verified against a real binary and fixture before being exposed as supported.

### 4.1 Priority P0 — Core Aerial & Close-Range Photogrammetry

| Metashape 2.3.2 Task / Feature | Exact 2.3.2 Parameters & Defaults | Status in Studio | Target Open Backend (MMVII + Companions) |
|---|---|---|---|
| `AddPhotos` / `AnalyzeImages` | Multi-camera rigs (`MultiplaneLayout`), image quality threshold | **Built** (EXIF) / **MS-Ref** (quality) | Native EXIF/XMP + Python Laplacian/Tenengrad sharpness score |
| `MatchPhotos` | `downscale=1`, `generic_preselection=True`, `reference_preselection=True (Source)`, `keypoint_limit=40000`, `keypoint_limit_per_mpx=1000`, `tiepoint_limit=4000`, `guided_matching=False`, `filter_stationary_points=True`, `mask_tiepoints=True` | **MS-Ref** | **Gap in MMVII** (see [MMVII-native.md](MMVII-native.md)): explicit external/companion provider (`pycolmap`/COLMAP SIFT, MicMac v1 `mm3d Tapioca`, or OpenCV SIFT) → `MMVII ImportTiePMul` / `TiePConv` |
| `AlignCameras` | `adaptive_fitting=False`, `min_image=2`, `reset_alignment=False` | **MS-Ref** | `MMVII EditCalcMTDI` + `OriCreateCalib` → `OriRelAllPairs`/`OriRelAllTriplets` → `MMVII HierarchSfm` + `PseudoIntersect` |
| `CleanTiePoints` *(replaces Gradual Selection)* | `criterion` (`ReprojectionError`, `ReconstructionUncertainty`, `ImageCount`, `ProjectionAccuracy`), `threshold` | **Gap** | Python tie-point metrics over `MMVII-PhgrProj/TiePMul/` + `MMVII TiePReport`; rewrite filtered tie-point set |
| `ImportReference` / `ExportReference` / Markers | Control vs. Check toggle, per-axis σ, `View Source / Estimated / Errors / Variance`, `Update Transform` | **Built** (GCP import) | `MMVII ImportGCP`, `GCPSplit`, `GCPAbsOri`, `TransformPoses`, `GCPReport`; Photo Viewer → `MMVII ImportMesImGCP` |
| `OptimizeCameras` | `fit_f, cx, cy, k1, k2, k3, p1, p2 = True`; `fit_k4, b1, b2, corrections, adaptive_fitting, tiepoint_covariance = False` | **MS-Ref** | `MMVII OriBundleAdj` in RTL (`CreateRTL`) with `PatParamFroz`, `GCP3D`/`GCP2D`, `Bloc`, `TopoDirIn` |
| `DetectMarkers` + Scale Bars | `target_type=CircularTarget12bit`, `tolerance=50`, `inverted=False`, `noparity=False`, `maximum_residual=5.0` | **MS-Ref** | `MMVII CodedTargetGenerateEncoding` + `CodedTargetCircExtract` (+ OpenCV AprilTag); Scale bars via `MMVII ImportOBS` (`3 PtA PtB dist sigma`) |
| `BuildDepthMaps` + `BuildPointCloud` | Depth: `downscale=4`, `filter_mode=MildFiltering`, `max_neighbors=16`. Cloud: `point_colors=True`, `point_confidence=False`, `uniform_sampling=True`, `points_spacing=0.1` | **MS-Ref** | Explicit dense provider: **OpenMVS / COLMAP PatchMatch** (or verified `MMVII EpipRectification` + `EpipGenDenseMatch` / `MatchMultipleOrtho`) → LAS/LAZ/PLY |
| `ClassifyGroundPoints` | `max_angle=10.0°`, `max_distance=1.0 m`, `cell_size=50.0 m`, `max_terrain_slope=10.0°`, `erosion_radius=0.0` | **MS-Ref** | **PDAL** (`filters.csf` / `filters.smrf`) writing ASPRS class 2 (Ground) to LAS/LAZ |
| `BuildDem` | `source_data=PointCloudData`, `interpolation=EnabledInterpolation`, `classes=[]`, `resolution=0.0` | **MS-Ref** | **PDAL** `writers.gdal` / **GDAL** `gdal_grid` → tiled Deflate BigTIFF + overviews (`-32767` NoData) |
| `BuildOrthomosaic` + `BuildSeamlines` | `blending_mode=MosaicBlending`, `fill_holes=True`, `refine_seamlines=False`, `ghosting_filter=False`, `use_occlusion_texture=False`; seamline `epsilon=1.5` | **Built** (differential) | Upgrade [`ortho.py`](../mmvii_studio/ortho.py) for MMVII orientations, Z-buffer occlusion, color/gain blending, graph-cut seamlines, and `Draw Patch` editing |

### 4.2 Priority P1 — Multispectral, GIS, Meshing, Automation & Exports

| Metashape 2.3.2 Task / Feature | Exact 2.3.2 Details | Status | Target Open Backend |
|---|---|---|---|
| `CalibrateReflectance` + `CalibrateColors` | `use_reflectance_panels=True`, `use_sun_sensor=False`; `white_balance=False` | **MS-Ref** | Native Python MicaSense/DJI XMP radiometry (vignette, black level, exposure, DLS irradiance, QR panel ROI) + `MMVII RadiomCreateModel` |
| Multispectral Multi-Camera Rig | Master band + rigid slave extrinsics, `Set Primary Channel`, `Set Raster Transform` (NDVI/NDRE/CIR) | **Built** (grouping/NDVI) | `MMVII EditBlockInstr` + `BlockInstrInitCam` + `OriBundleAdj` rigid block constraint; general band-math expression engine |
| `BuildContours` | `min_value`, `max_value`, `interval=1.0`, `prevent_intersections=True`, `source_data=ElevationData` | **Gap** | `gdal_contour` → GeoPackage / DXF / Shapefile |
| `BuildModel` + `BuildTexture` + `Decimate/Smooth/CloseHoles` | `surface_type=Arbitrary/HeightField`, `face_count=High/200k`, `texture_size=8192`, `blending_mode=NaturalBlending` | **Gap** | **OpenMVS** (`ReconstructMesh`, `RefineMesh`, `TextureMesh`) + `MMVII MeshCheck` / `ProMeshImage` |
| Shapes, Profiles & Volumes | `Draw Point/Polyline/Polygon`, `Ruler`, `Measure Profile`, `Measure Area and Volume` | **Gap** | GeoJSON/GPKG vector layer in Ortho & 3D views; DEM elevation cross-section & cut/fill stockpile volume |
| `AlignChunks` / `MergeChunks` / `Batch Process` | Multi-chunk alignment & declarative job queue + `RunScript` | **Gap** | Chunk-based `studio.json` + `Jobs` queue worker (on top of `mmvii.run_job`) + `studio_api` Python console / `-r script.py` |
| Core Exports (subset of 141 formats) | LAS/LAZ/COPC/PLY/E57, GeoTIFF/COG/KMZ/MBTiles/GeoPackage, OBJ/glTF/PLY, DXF/SHP/GeoJSON, Cameras (XML/COLMAP/Bundler/OPK), PDF Report | **Partial** | Unified `File ▸ Export` dialog writing standard open formats directly + combined MMVII/ASPRS PDF Report |

### 4.3 Priority P2 — Specialized / Defer Initially
- Aerial/Terrestrial LiDAR boresight calibration & fusion (`MMVII ImportTLS` / `InitTLS` exist when needed)
- Tiled Models (Cesium 3D Tiles / SLPK / OSGB / Potree), Mission Planning (`PlanMission`), Powerline Detection, Prescription Maps, Pansharpening, 4D Timeline/Animation, Agisoft Cloud.

---

## 5. Core End-to-End Workflows

### 5.1 Aerial Drone Mapping (RGB / PPK + GCPs)

```mermaid
flowchart LR
    A["1. Add Photos & Quality\n(EXIF/XMP + Sharpness)"] --> B["2. CRS, Geoid & PPK\n(EPSG + RTKLIB MRK/.pos)"]
    B --> C["3. Match & Align\n(TieP -> OriCreateCalib -> HierarchSfm)"]
    C --> D["4. Import GCPs & Pin\n(Reference Pane + Photo Viewer\n-> ImportMesImGCP)"]
    D --> E["5. Clean Tie Points &\nOptimize Cameras (OriBundleAdj)"]
    E --> F["6. Dense Cloud & Ground\n(MVS + PDAL CSF)"]
    F --> G["7. Build DSM / DTM\n& Contours"]
    G --> H["8. Orthomosaic &\nDraw Patch Seamlines"]
    H --> I["9. ASPRS 2024 QC\n& Export Report/GIS"]
```

### 5.2 Multispectral Rig (MicaSense RedEdge-M / DJI Mavic 3M)

```mermaid
flowchart TD
    A["Scan Captures & Group Rigs\n(Blue, Green, Red, RedEdge, NIR)"] --> B{"Single-band Chunks\nor Multi-camera Rig?"}
    B -- "Per-band Chunks" --> C["Align & Optimize Each Band\n(BCIT Saczuk Book Workflow)"]
    B -- "Rigid Multi-Camera Rig" --> D["Master Band + Slave Offsets\n(MMVII BlockInstrInitCam\n+ OriBundleAdj Bloc)"]
    C --> E["Calibrate Reflectance\n(QR Panel ROI + DLS Sun Sensor + Vignette)"]
    D --> E
    E --> F["Multi-band Dense Cloud, DSM\n& Co-registered Orthomosaic"]
    F --> G["Set Raster Transform\n(NDVI / NDRE / CIR) & Export"]
```

### 5.3 Close-Range Metrology (Coded Targets & Scale Bars)

```mermaid
flowchart LR
    A["Add Photos\n(Local Frame)"] --> B["Detect Markers\n(MMVII CodedTargetCircExtract\nor AprilTag)"]
    B --> C["Add Scale Bars\n(Marker A <-> B, dist, sigma\n-> MMVII ImportOBS)"]
    C --> D["Align & Optimize\n(OriBundleAdj + TopoDirIn)"]
    D --> E["Check Target px Residuals\n& Scale Bar mm Errors"]
    E --> F["Dense Cloud / Mesh\n& Ruler/Volume Measurements"]
```

---

## 6. Architecture & Critical Bridges

```mermaid
flowchart TB
    UI["PySide6 + PyVista GUI\n(9 Menus, 5 Default Docks, Model / Ortho / Photo / Lenses / QC Viewports)"]
    CORE["Studio Core & Scripting API\n(Project, Chunk, Camera, Marker, ScaleBar, Calibration, JobQueue on mmvii.run_job)"]
    UI <--> CORE

    CORE --> E1["MMVII Native Engine\nEditCalcMTDI, OriCreateCalib, HierarchSfm, OriBundleAdj,\nCodedTarget*, ImportGCP/OBS/MesImGCP, BlockInstr*, CreateRTL"]
    CORE --> E2["Explicit Companion Providers\n• Tie Points: pycolmap / Tapioca / OpenCV SIFT -> ImportTiePMul\n• Dense MVS & Mesh: OpenMVS / COLMAP / verified MMVII Epip\n• Ground Class & DEM/Contours: PDAL + GDAL\n• PPK: RTKLIB (built)   • Ortho: Studio ortho.py (built)"]
    CORE --> E3["Metashape Reference Engine (Optional)\nExisting metashape.py + metashape_jobs/ for side-by-side parity validation"]
```

### Four Core Bridges to Unlock Native MMVII Parity
1. **MMVII Orientation I/O (`mmvii_ori.py`)**: Full read/write of `MMVII-PhgrProj/Ori/<name>/Ori-PerspCentral-*.xml` (center + 3×3 rotation + calibration reference) so [`scene_view.py`](../mmvii_studio/gui/scene_view.py), [`ortho.py`](../mmvii_studio/ortho.py), and the Photo Viewer consume MMVII and Metashape poses identically.
2. **Bidirectional Calibration Translator (`lens.py`)**: Exact conversion between Metashape XML (`f, cx, cy` from image center, `k1..k4, p1, p2, b1, b2`) and MMVII `Calib-PerspCentral-*.xml` (Fraser / RadialBasic / RadialExtended, principal point from top-left).
3. **Explicit Tie-Point Provider Adapter**: Feed `MMVII ImportTiePMul` from a declared, user-configured feature matcher (`pycolmap`/COLMAP, MicMac v1 `mm3d Tapioca`, or pure-Python OpenCV SIFT). Never silently fall back to undeclared binaries.
4. **RTL Frame Discipline**: Run `MMVII OriBundleAdj` in a local tangent frame (`MMVII CreateRTL`) to avoid large-coordinate precision loss, transforming cleanly to/from project CRS (`EPSG:6653`, UTM, etc.) at the boundary.

---

## 7. Phased Implementation Roadmap (Feature-Branch PRs into `main`)

| Phase | Suggested PR Branch | Key Deliverables |
|---|---|---|
| **Phase 2** | `feat/mmvii-ori-calib` | `mmvii_ori.py` full pose reader/writer; bidirectional MMVII ↔ Metashape calibration converter in `lens.py`; consume MMVII orientations directly in `scene_view.py`, `lens_view.py`, and `ortho.py`; schema-validated orientation & BA fixtures |
| **Phase 3a** | `feat/metashape-ui-shell` | 9-menu bar + 5 default docks (`Workspace` chunks tree, unified `Reference` pane with Source/Errors/Estimated/Variance & Control/Check toggles, `Photos` thumbnail dock with filters, `Jobs` queue backed by `mmvii.run_job`) |
| **Phase 3b** | `feat/photo-viewer-markers` | Zoomable **Photo Viewer** (`PgUp/PgDown`, `Tab/Shift+Tab`, green/blue/gray flags → `MMVII ImportMesImGCP`, mask tools); `Clean Tie Points` dialog |
| **Phase 4** | `feat/targets-and-multispectral` | Native coded targets (`CodedTargetCircExtract` + AprilTags) & scale bars (`ImportOBS` + `TopoDirIn`); multispectral rig extrinsics (`BlockInstrInitCam`); native reflectance calibration (panel + DLS + vignette) |
| **Phase 5** | `feat/dense-dem-true-ortho` | Explicit Dense MVS provider; 3D region box, point selection & confidence/class views; PDAL ground classification (DSM/DTM) + `gdal_contour`; upgrade `ortho.py` with occlusion, color balancing, tiled GeoTIFF 2D viewer, Slope/Aspect, and `Draw Patch` seamline editing |
| **Phase 6** | `feat/mesh-batch-scripting` | OpenMVS mesh + texture; 2D/3D shapes, elevation profile & stockpile volume; `Batch Process` pipeline runner; `studio_api` Python console & `-r script.py`; full PDF Processing Report |
