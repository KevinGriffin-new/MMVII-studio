# MMVII Studio MCP Server (Tier 1 + Tier 2)

MMVII Studio ships a zero-extra-dependency headless **Model Context Protocol (MCP)** stdio server (`JSON-RPC 2.0`, protocol versions `2024-11-05`, `2025-03-26`, `2025-06-18`) so AI coding and GIS agents (Antigravity, Claude Desktop, Claude Code, Cursor, etc.) can inspect, QC, process, measure, and report on photogrammetry projects without launching the Qt GUI.

## Launch

```bash
mmvii-studio --mcp
# or:
mmvii-studio-mcp
# or from a virtualenv:
python -m mmvii_studio --mcp
```

### Example MCP Client Config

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

## Available Tools (25)

### Tier 1 — Diagnostics, Inspection, QC, Reflectance & MMVII Jobs
| Tool | Purpose |
|---|---|
| `studio_doctor` | Detect MMVII binary/resources, RTKLIB, Metashape, PROJ, and Python health |
| `project_inspect` | Inspect project CRS, images, captures, bands, GCPs, orientations, tie points, markers, scale bars, and rigs |
| `analyze_image_quality` | Compute native sharpness scores (Tenengrad + Laplacian) and optionally disable blurry images |
| `inspect_orientation` | Read an MMVII orientation folder (poses, camera bbox, Fraser lens calibration) |
| `compare_orientations` | Compare two MMVII orientations (raw RMS and 7-param similarity residual RMS) |
| `clean_tiepoints` | Filter Studio tie points by reprojection error, reconstruction uncertainty, image count, and projection accuracy |
| `evaluate_scalebars` | Evaluate/add persistent scale bars and export COMP3D `.obs` files |
| `estimate_rig_extrinsics` | Estimate multispectral rigid rig lever arms (mm) and boresight angles (deg) |
| `calibrate_reflectance` | Run MicaSense/DJI radiometric & reflectance calibration with panel ROI and DLS |
| `evaluate_band_math` | Safely evaluate spectral index presets (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `OSAVI`, `EVI2`) or custom formulas |
| `start_mmvii_job` | Launch async or sync native MMVII jobs (`align_photos`, `optimize_cameras`, `generate_coded_targets`, `detect_coded_targets`, `import_scalebars`, `calibrate_rig`) |
| `job_status` | Poll status, elapsed time, results, and log tail for background jobs |
| `job_cancel` | Cleanly cancel a running background job |
| `run_benchmarks` | Run timed MMVII Studio performance benchmarks (`small`, `ci`, `medium`) |

### Tier 2 — Production, GIS Measurements, Batch & Reporting
| Tool | Purpose |
|---|---|
| `classify_ground_points` | Classify ground (ASPRS class 2) vs non-ground points in a PLY cloud (PDAL SMRF or native NumPy) |
| `build_dem` | Rasterize a PLY point cloud into a GeoTIFF DSM or bare-earth DTM (`classes=[2]`) |
| `generate_contours` | Extract elevation contours from a DEM GeoTIFF into GeoJSON or DXF |
| `build_mesh` | Build a 2.5D Wavefront OBJ (+ optional draped orthomosaic MTL/PNG texture) mesh from a DEM |
| `build_ortho` | Build RGB/single-band True-Ortho (`occlusion_check`, `color_balance`) or multi-band multispectral rig orthomosaic (`multispectral`, `use_reflectance`, `spectral_indices`) |
| `measure_elevation_profile` | Sample 2D/3D length, min/max elevation, and gain/loss along inline coordinates or a saved polyline shape |
| `measure_stockpile_volume` | Compute cut/fill/net volume and 2D/3D area inside an inline polygon or saved polygon shape |
| `manage_shapes` | List, add, remove, or export (`export_geojson`, `export_dxf`) persistent project shapes |
| `run_batch_plan` | Run a multi-step `BatchPlan` from a saved JSON file or inline step list |
| `generate_pdf_report` | Generate a multi-page Metashape-style PDF Processing Report |
| `suggest_workflow` | Inspect photo metadata & companion files to classify the dataset and suggest CRS, steps, and a tailored `BatchPlan` |
| `inspect_tls_scans` | Inspect ASTM E57 (`.e57`) terrestrial laser scans or PLY/PTS/XYZ clouds for station poses, bounds, sensor metadata, and `MMVII ImportTLS` args |
| `align_tls_clouds` | Co-register TLS/SfM clouds with 6-DoF rigid or 7-DoF Sim3 trimmed ICP and export aligned PLY, Studio Sim3 or rigid MMVII pose |

### TLS registration outputs

Use `out_ply` for a transformed cloud with double-precision XYZ. With `allow_scale=true`, use
`out_sim3` for the full source-to-reference matrix (a comment followed by four rows).
The aligned PLY already includes scale. Do not transform it twice.
For a rigid fit with the scanner as source, `out_mat4x4` writes the **reference-to-scanner**
matrix for MMVII `InitTLS PoseMat4x4=...`. Leave `InvMat4x4` at its default of false.
The JSON `matrix_4x4` maps source to reference, so it is the inverse of the pose file.
Use the same scanner axes as the imported scan. If you changed axes or verticalized the scan
during import, express the source in that frame before alignment. InitTLS applies its own
camera-axis conversion and cannot preserve similarity scale.

Earlier Studio builds wrote the forward ICP matrix to the rigid pose file. Regenerate those
files or use `InvMat4x4=true` only for an old forward rigid matrix.

Without output paths, inspect `converged` and `inlier_count` before using the transform.
With zero inliers, `rms_after` and `median_error` are null. Unconverged fits cannot
export files. Convergence alone does not establish survey accuracy. Check independent control.

## Resources & Prompts
- **Resources:** `mmvii-studio://doctor`, `mmvii-studio://spectral-indices`, `mmvii-studio://rig-presets`, `mmvii-studio://benchmarks/presets`, `mmvii-studio://batch-tasks`
- **Prompts:** `photogrammetry_qc_audit`, `multispectral_reflectance_pipeline`, `full_mapping_and_volume_pipeline`
