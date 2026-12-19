# Tutorial 1 — Drone Multispectral Mapping (GPS/GCPs → Reflectance → Multi-Band Ortho → NDVI & Stockpile Volume)

This walkthrough takes you from raw 5-band MicaSense RedEdge drone imagery to a georeferenced **DSM**, bare-earth **DTM**, **Contours**, calibrated **5-band Multi-Spectral Orthomosaic** (`Blue, Green, Red, RedEdge, NIR`), **NDVI / NDRE / GNDVI** rasters, **Stockpile Cut/Fill Volume**, and a **4-page PDF Processing Report** — completely offline with zero external license required.

---

## 1. Generate the Ready-to-Open Demo Project

```bash
python scripts/create_demo_dataset.py --preset drone-multispectral --out ./demo-drone
```

Open `./demo-drone` in **MMVII Studio** (`File ▸ Open folder…` or `mmvii-studio ./demo-drone`).

Inside the folder you will see:
- `IMG_0001_1.tif` .. `IMG_0004_5.tif` — 4 synchronized 5-band MicaSense captures (`EPSG:32610`, UTM 10N)
- `Studio-Reflectance/<Band>/*_refl.tif` — calibrated 16-bit surface reflectance TIFFs (`32768 = 100%`)
- `gcps_utm10n.csv` & `MMVII-PhgrProj/ObjCoord/SurveyGCP/` — 4 Control GCPs + 1 independent Check Point
- `MMVII-PhgrProj/Ori/InitGlob/` — solved MMVII camera poses & lens calibration
- `dense.ply` — dense point cloud containing gentle terrain, a `+10 m` building, and a `+4.5 m` gravel stockpile
- `Studio-Shapes/shapes.json` — a pre-drawn **Gravel Stockpile** polygon and **Site Transect** polyline
- `batch_plan.json` — one-click Batch Process recipe for the entire workflow

---

## 2. Inspect Cameras, Calibration & 3D Scene

1. **Map tab:** Verify the 4 capture locations and 5 surveyed GCPs in `WGS 84 / UTM zone 10N`.
2. **Cameras & lenses tab:** Inspect sensor size, focal length, GSD, and radial distortion curve for `MicaSense_RedEdge`.
3. **3D tab:** Toggle **MMVII cameras** and **GCPs**, then use **Top / Front / Side / Reset** predefined views.
4. Load the dense cloud via **Workflow ▸ Build Point Cloud (Dense MVS)…** → choose **Import / Load existing PLY Point Cloud** → select `dense.ply`.

---

## 3. Classify Ground Points & Build DSM / DTM + Contours

1. **Tools ▸ Point Cloud ▸ Classify Ground Points…**
   - Select `dense.ply`, keep **Auto (PDAL SMRF if available, else Native NumPy)**, set **Cell size = 24 m**, and click **Classify Ground**.
   - The **3D** tab automatically switches to **Classes** mode: ground turns brown (ASPRS class `2`) while the building roof & stockpile remain unclassified (`1`).
2. **Workflow ▸ Build DEM (DSM / DTM)…**
   - Run once with **DSM (All points — max elevation)** at `1.0 m` → writes `Studio-Products/dsm.tif`.
   - Run a second time with **DTM (Ground class 2 only — mean elevation)** at `1.0 m` → writes `Studio-Products/dtm.tif` (cleanly stripping the building).
3. **Tools ▸ Generate Contours (GeoJSON / DXF)…**
   - Pick `DSM`, interval `1.0 m`, format **GeoJSON (.geojson)** → contours automatically overlay in the **Ortho / Products** tab (toggle with the **Contours** checkbox, and switch the DEM mode to **Slope (deg)** or **Aspect (deg)**).

---

## 4. Build the Full 5-Band Multispectral True-Ortho & Vegetation Indices

1. **Workflow ▸ Build Orthomosaic…** (or **Ortho ▸ Orthorectify…**)
2. Select **DSM** as the elevation model, set pixel size `0.5 m`, and enable:
   - **True-ortho occlusion check**
   - **Multispectral rig — orthorectify all 5 bands (Blue, Green, Red, RedEdge, NIR) on shared seamlines**
   - **Use calibrated reflectance TIFFs (`Studio-Reflectance/`)**
   - **Spectral indices:** `NDVI, NDRE, GNDVI`
3. Click **OK**. In the **Ortho / Products** tab, inspect:
   - `Studio multispectral ortho on DSM` in **Natural colour (R, G, B)**, **Colour infrared (NIR, R, G)**, **NDVI**, **NDRE**, **GNDVI**, **Seamlines**, and individual bands.
   - `NDVI on DSM`, `NDRE on DSM`, and `GNDVI on DSM` (`float32` GeoTIFFs saved in `MMVII-PhgrProj/Ori/InitGlob/Studio-Ortho/`).

---

## 5. Measure Stockpile Volume, Elevation Profile & Generate PDF Report

1. **Tools ▸ Shapes, Elevation Profile & Volume…**
   - Select **Gravel Stockpile**, pick **DSM**, choose **Best-Fit Boundary Plane**, and click **Compute Stockpile Volume** (reports cut, fill, net volume in `m³`, 2D planar area, and 3D surface area).
   - Select **Site Transect** and click **Sample Elevation Profile** to plot elevation vs distance (exportable to CSV).
2. **File ▸ Export ▸ Generate Report (PDF)…**
   - Generates a multi-page vector PDF containing the survey map, calibration table & distortion curve, GCP table, DEM hillshade + histogram, orthomosaic preview, and your measured stockpile volume.

---

## 6. Run the Entire Pipeline Headlessly (Batch or `-r script.py`)

- **GUI Batch:** **Workflow ▸ Batch Process…** → **Load Plan…** → open `batch_plan.json` → **Run Batch**.
- **CLI Automation:**
  ```bash
  mmvii-studio -r - ./demo-drone <<'PY'
  res = chunk.run_batch("batch_plan.json", on_log=print)
  assert res.ok
  PY
  ```
