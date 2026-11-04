"""Build the book's map products in Metashape from an alignment Studio ran. Run by Studio as

    metashape -r products.py <align_dir>/Products/job.json

Follows the book's parts 2 and 3: Build Dense Cloud (2.1), Build DEM as a DSM and, after
Classify Ground Points, a DTM (2.2), Build Orthomosaic on the DSM (2.3), export the dense cloud
to LAS (3.1) and the orthomosaic to GeoTIFF and Google Earth KMZ (3.2). For a multispectral rig
it can calibrate reflectance first, and exports an NDVI raster.

Opens the job's project.psx, saves the products into it, and writes into the job's out_dir:
dsm.tif, dtm.tif, orthomosaic.tif, ndvi.tif (full resolution, tiled with overviews), a
*_preview.tif of each (at most preview_size pixels a side, for Studio), cloud.las, cloud.ply,
orthomosaic.kmz, report.pdf, and result.json last (see mmvii_studio/metashape.py).

Runs in Metashape's Python 3.9. API names checked against Metashape Pro 2.3.2.
"""

import json
import os
import sys
import time
import traceback

import Metashape

NODATA = -32767.0


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def write(self, text):
        for line in str(text).rstrip().splitlines():
            self.f.write(line + "\n")
        self.f.flush()

    def progress(self, stage):
        """A Metashape progress callback that logs every 10 %."""
        last = [-1]

        def cb(p):
            step = int(p) // 10
            if step != last[0]:
                last[0] = step
                self.write("%s %d%%" % (stage, step * 10))
        return cb


def stage(result, log, name, fn):
    log.write(name + "…")
    t0 = time.time()
    value = fn(log.progress(name))
    result["timings_s"][name] = round(time.time() - t0, 2)
    return value


def compression(full):
    """Deflate GeoTIFF; full-resolution files are tiled BigTIFF with overviews for GIS."""
    c = Metashape.ImageCompression()
    c.tiff_compression = Metashape.ImageCompression.TiffCompressionDeflate
    c.tiff_big = full
    c.tiff_tiled = full
    c.tiff_overviews = full
    return c


def preview_resolution(raster, size):
    """Pixel size giving at most `size` pixels on the raster's longer side."""
    return raster.resolution * max(1.0, max(raster.width, raster.height) / float(size))


def raster_info(raster):
    return {"resolution": raster.resolution, "width": raster.width, "height": raster.height,
            "left": raster.left, "right": raster.right, "bottom": raster.bottom, "top": raster.top}


def band_names(raster):
    try:
        return [str(b) for b in raster.bands]
    except Exception:
        return []


def ndvi_formula(bands):
    """NDVI as a Metashape raster-calculator formula over B1..Bn, or None without Red and NIR."""
    if "Red" in bands and "NIR" in bands:
        r, n = bands.index("Red") + 1, bands.index("NIR") + 1
        return "(B%d-B%d)/(B%d+B%d)" % (n, r, n, r)
    return None


def set_default_elevation(chunk, dem):
    """Make dem the chunk's default DEM (the one Build Orthomosaic uses)."""
    if dem is not None and chunk.elevation is not None and chunk.elevation.key != dem.key:
        chunk.elevation = dem


def run(job, out, log, result):
    if not Metashape.app.activated:
        raise RuntimeError("Metashape is not activated: no licence seat. Check the VPN and the "
                           "licence server (server.*.lic in the Metashape folder).")
    s = job["settings"]
    result.update({"metashape_version": Metashape.app.version, "project": job["project"], "settings": s,
                   "timings_s": {}, "warnings": [], "products": []})
    doc = Metashape.Document()
    doc.open(job["project"], read_only=False, ignore_lock=True)
    chunk = doc.chunk
    if chunk is None or not any(c.transform is not None for c in chunk.cameras):
        raise RuntimeError("The project has no aligned cameras")
    bands = job.get("bands") or []
    log.write("Metashape %s, chunk %s, %d cameras%s" % (Metashape.app.version, chunk.label, len(chunk.cameras),
                                                       (", bands " + ", ".join(bands)) if bands else ""))
    result["crs_name"] = chunk.crs.name if chunk.crs else ""
    products = result["products"]

    def export(name, fn):
        try:
            fn(os.path.join(out, name))
            return name
        except Exception as e:  # keep going: the processing is done, keep what can be written
            result["warnings"].append("%s: %s" % (name, e))
            log.write("Could not write %s: %s" % (name, e))
            log.write(traceback.format_exc())
            return None

    if s.get("reflectance") and bands:
        if s.get("use_panels"):
            stage(result, log, "Locate reflectance panels", lambda cb: chunk.locateReflectancePanels(progress=cb))
        stage(result, log, "Calibrate reflectance", lambda cb: chunk.calibrateReflectance(
            use_reflectance_panels=s.get("use_panels", True), use_sun_sensor=s.get("use_sun_sensor", False),
            progress=cb))

    # 2.1 Dense point cloud
    stage(result, log, "Build depth maps", lambda cb: chunk.buildDepthMaps(
        downscale=s["downscale"], filter_mode=getattr(Metashape, s["filter_mode"]), progress=cb))
    stage(result, log, "Build point cloud", lambda cb: chunk.buildPointCloud(
        source_data=Metashape.DepthMapsData, point_colors=True, point_confidence=True, progress=cb))
    pc = chunk.point_cloud
    if s.get("min_confidence", 0) > 1:
        n0 = pc.point_count
        pc.setConfidenceFilter(0, s["min_confidence"] - 1)
        pc.removePoints(list(range(128)))
        pc.resetFilters()
        log.write("Removed %d points with confidence below %d" % (n0 - pc.point_count, s["min_confidence"]))
    doc.save()
    log.write("Point cloud: %d points" % pc.point_count)
    cloud = {"name": "Point cloud", "kind": "cloud", "files": {},
             "info": {"points": pc.point_count, "bands": bands, "metashape_bands": band_names(pc)}}
    crs_kw = {"crs": chunk.crs} if chunk.crs else {}
    if s.get("export_las"):
        f = export("cloud.las", lambda p: chunk.exportPointCloud(
            p, format=Metashape.PointCloudFormatLAS, save_point_confidence=True, **crs_kw))
        if f:
            cloud["files"]["las"] = f
    # For Studio's 3D view: binary PLY with every band's colour as stored (not 8-bit RGB), one
    # property per band in band order, named red/green/blue or else "color" (geodata.read_ply)
    f = export("cloud.ply", lambda p: chunk.exportPointCloud(
        p, format=Metashape.PointCloudFormatPLY, binary=True, save_point_normal=False, save_point_intensity=False,
        save_point_classification=False, save_point_confidence=False, colors_rgb_8bit=False, **crs_kw))
    if f:
        cloud["files"]["ply"] = f
    products.append(cloud)

    if chunk.crs is None:
        result["warnings"].append("Not georeferenced: no DEM or orthomosaic (they need a projected CRS)")
        log.write(result["warnings"][-1])
        return doc

    def export_raster(name, title, kind, raster, source, extra=None, **kw):
        files = {}
        f = export(name + ".tif", lambda p: chunk.exportRaster(
            p, source_data=source, image_compression=compression(True), **kw))
        if f:
            files["tif"] = f
        f = export(name + "_preview.tif", lambda p: chunk.exportRaster(
            p, source_data=source, image_compression=compression(False),
            resolution=preview_resolution(raster, s.get("preview_size", 2048)), **kw))
        if f:
            files["preview"] = f
        info = raster_info(raster)
        info.update(extra or {})
        products.append({"name": title, "kind": kind, "files": files, "info": info})
        return files

    # 2.2 DSM: all points, interpolation enabled
    dsm = None
    if s.get("dsm") or s.get("orthomosaic"):
        stage(result, log, "Build DSM", lambda cb: chunk.buildDem(
            source_data=Metashape.PointCloudData, interpolation=Metashape.EnabledInterpolation,
            resolution=s.get("dem_resolution", 0), progress=cb))
        dsm = chunk.elevation
        dsm.label = "DSM"
        if s.get("dsm"):
            export_raster("dsm", "DSM", "dem", dsm, Metashape.ElevationData, asset=dsm.key, nodata_value=NODATA,
                          extra={"min": dsm.min, "max": dsm.max})
        doc.save()

    # 2.3 Orthomosaic on the DSM
    if s.get("orthomosaic"):
        set_default_elevation(chunk, dsm)
        stage(result, log, "Build orthomosaic", lambda cb: chunk.buildOrthomosaic(
            surface_data=Metashape.ElevationData, blending_mode=Metashape.MosaicBlending,
            fill_holes=s.get("fill_holes", True), refine_seamlines=s.get("refine_seamlines", False),
            resolution=s.get("ortho_resolution", 0), progress=cb))
        ortho = chunk.orthomosaic
        names = band_names(ortho) or bands
        export_raster("orthomosaic", "Orthomosaic", "ortho", ortho, Metashape.OrthomosaicData, save_alpha=True,
                      extra={"bands": bands or names, "metashape_bands": names})
        formula = ndvi_formula(bands)
        if formula:
            chunk.raster_transform.formula = [formula]
            chunk.raster_transform.calibrateRange()
            chunk.raster_transform.enabled = True
            log.write("NDVI = " + formula)
            export_raster("ndvi", "NDVI", "index", ortho, Metashape.OrthomosaicData,
                          raster_transform=Metashape.RasterTransformValue, extra={"formula": formula})
        if s.get("export_kmz"):
            kw = {"raster_transform": Metashape.RasterTransformPalette} if formula else {}
            f = export("orthomosaic.kmz", lambda p: chunk.exportRaster(
                p, format=Metashape.RasterFormatKMZ, source_data=Metashape.OrthomosaicData, **kw))
            if f:
                next(p for p in products if p["kind"] == "ortho")["files"]["kmz"] = f
        doc.save()

    # 2.2 DTM: Classify Ground Points, then a DEM of the Ground class
    if s.get("dtm"):
        stage(result, log, "Classify ground points", lambda cb: pc.classifyGroundPoints(
            max_angle=s["ground_max_angle"], max_distance=s["ground_max_distance"],
            cell_size=s["ground_cell_size"], progress=cb))
        try:
            ground = int(pc.point_count_by_class[int(Metashape.PointClass.Ground)])
        except Exception:
            ground = None
        log.write("Ground points: %s" % ground)
        stage(result, log, "Build DTM", lambda cb: chunk.buildDem(
            source_data=Metashape.PointCloudData, interpolation=Metashape.EnabledInterpolation,
            classes=[Metashape.PointClass.Ground], resolution=s.get("dem_resolution", 0), progress=cb))
        dtm = chunk.elevation
        dtm.label = "DTM"
        export_raster("dtm", "DTM", "dem", dtm, Metashape.ElevationData, asset=dtm.key, nodata_value=NODATA,
                      extra={"min": dtm.min, "max": dtm.max, "ground_points": ground})
        set_default_elevation(chunk, dsm)
        doc.save()
    return doc


def main(job_path):
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    out = job["out_dir"]
    log = Log(os.path.join(out, "studio-job.log"))
    result = {"ok": False, "task": "products"}
    t0 = time.time()
    try:
        doc = run(job, out, log, result)
        doc.save()
        try:
            doc.chunk.exportReport(os.path.join(out, "report.pdf"), title="MMVII Studio products: %s" % doc.chunk.label)
        except Exception as e:
            result["warnings"].append("report.pdf: %s" % e)
        result["ok"] = True
    except Exception as e:
        result["error"] = "%s: %s" % (type(e).__name__, e)
        log.write(traceback.format_exc())
    result["total_s"] = round(time.time() - t0, 2)
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=str)
    log.write("Done" if result["ok"] else "Failed: " + result["error"])
    log.f.close()


try:
    main(sys.argv[1])
finally:
    Metashape.app.quit()
