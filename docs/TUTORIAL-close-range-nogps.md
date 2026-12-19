# Tutorial 2 — Close-Range / No-GPS Photogrammetry (GCPs & Scale Bars in Local Metric Frame)

MMVII Studio does **not** require GPS geotags in your photos. Handheld cameras, indoor studios, archaeological/heritage artifacts, engineering structures, and terrestrial surveys without GNSS all work natively in a **Local metric (`X, Y, Z` in metres)** frame — or in any projected CRS once you import surveyed GCPs.

---

## 1. Generate the No-GPS Close-Range Demo Project

```bash
python scripts/create_demo_dataset.py --preset close-range-nogps --out ./demo-close-range
```

Open `./demo-close-range` in **MMVII Studio** (`File ▸ Open folder…` or `mmvii-studio ./demo-close-range`).

What's inside:
- `DSC_0001.jpg` .. `DSC_0006.jpg` — 6 handheld RGB photos with **zero GPS EXIF**
- `gcps_local.csv` & `MMVII-PhgrProj/ObjCoord/LocalGCP/` — 5 local metric control targets (`T1..T5`, metres)
- `Studio-Markers/markers.json` — pinned 2D target observations across all 6 photos
- `Studio-ScaleBars/scalebars.json` — two known metric scale bars (`T1–T2 = 1.600 m`, `T2–T3 = 1.600 m`)
- `MMVII-PhgrProj/Ori/CloseRange/` — solved local-metric MMVII camera poses & calibration
- `artifact.ply` — local-metric dense point cloud of a 2 m × 2 m relief dome

---

## 2. Coordinate System Without GPS

1. Open **File ▸ Coordinate system…**
   - Notice the **Use Local metric (m, no GPS / close-range)** button (sets `LOCAL`).
   - If you leave the project CRS empty on a brand-new folder with no GPS photos, Studio automatically adopts the CRS of any imported GCP set, or falls back cleanly to **Local metric (m)** rather than geographic degrees.
2. Check the **Map** tab: even with `0` GPS photos, Studio automatically plots your **MMVII aligned camera positions** alongside the local GCP targets (`T1..T5`) in metres!
3. Check the **Photo** tab (`PgUp` / `PgDown`, `Tab` / `Shift+Tab`): inspect the green pinned marker flags (`T1..T5`) on each photo.

---

## 3. Scale Bars, Coded Targets & Bundle Adjustment (When Starting From Scratch)

When running on your own un-geotagged photos with a local MMVII binary configured:
1. **Workflow ▸ Analyze Image Quality…** — disable blurry frames.
2. **Tools ▸ Markers ▸ Detect Markers…** (if using IGN/CERN coded targets or AprilTags) or pin manual GCPs in the **Photo** tab (`File ▸ Export ▸ Marker observations (MMVII ImportMesImGCP)…`).
3. **Tools ▸ Markers ▸ Scale Bars (MMVII ImportOBS)…** — enter known target-to-target distances (`T1–T2 = 1.600 m`) and export the COMP3D `.obs` file.
4. **Workflow ▸ Align Photos (Native MMVII)…** — runs `OriCreateCalib` → `OriPoseSelecAllPAir` → `OriPoseEstimRelAllPairs` → `OriPoseEstimRelAllTriplets` → `OriPoseEstimGlobHierarchical` (plus `GCPAbsOri` if local/surveyed GCPs are imported).
5. **Tools ▸ Optimize Cameras (MMVII OriBundleAdj)…** — check **Include Scale Bars (`TopoDirIn`)** to lock true metric scale and refine lens distortion (`f, cx, cy, k1..k3, p1, p2`).

---

## 4. Build Local Metric DEM, 3D Surface Mesh, Orthophoto & Volume

1. Load `artifact.ply` via **Workflow ▸ Build Point Cloud…** → **Import / Load existing PLY Point Cloud**.
2. **Workflow ▸ Build DEM (DSM / DTM)…** → set resolution `0.02 m` (`2 cm`) → produces `Studio-Products/dsm.tif` in Local metric (m).
3. **Workflow ▸ Build Model (Mesh & Texture)…** → choose **Native 2.5D Heightfield Mesh**, select `DSM`, stride `1` → builds `Studio-Products/surface_mesh.obj` and renders it in the **3D** tab's **Mesh** layer.
4. **Workflow ▸ Build Orthomosaic…** → select `DSM`, resolution `0.01 m` → produces a true-to-scale orthographic elevation/plan view of the artifact.
5. **Tools ▸ Shapes, Elevation Profile & Volume…** → select **Artifact Dome** → **Compute Stockpile Volume** (`Best-Fit Boundary Plane`) to measure the exact volume of the raised relief dome in `m³`!
6. **File ▸ Export ▸ Generate Report (PDF)…** → exports a full multi-page PDF report with camera ring map, calibration curve, GCPs & scale bars, and DEM/mesh summary.
