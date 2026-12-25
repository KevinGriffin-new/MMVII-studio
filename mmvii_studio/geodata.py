"""Read the products Metashape exports for display: preview GeoTIFFs (DEM, orthomosaic, NDVI)
and binary PLY point clouds, with the few raster operations the views need."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEM_NODATA = -32767.0  # what products.py asks Metashape to write
_GEO_PIXEL_SCALE, _GEO_TIEPOINT, _GEO_KEYS = 33550, 33922, 34735
_PROJECTED_CS, _GEOGRAPHIC_CS, _VERTICAL_CS = 3072, 2048, 4096


@dataclass
class Raster:
    data: np.ndarray  # rows x cols x bands, float32, NaN where there is no data
    extent: tuple[float, float, float, float]  # left, right, bottom, top in the CRS units
    epsg: int | None = None  # projected or geographic CRS from the GeoKeys, if given

    @property
    def resolution(self) -> float:
        return (self.extent[1] - self.extent[0]) / self.data.shape[1]

    @property
    def resolution_y(self) -> float:
        return (self.extent[3] - self.extent[2]) / self.data.shape[0]

    def value_at(self, x: np.ndarray, y: np.ndarray, band: int = 0) -> np.ndarray:
        """Value of the pixel containing each point (ASPRS C.11 extraction); NaN outside."""
        g = self.data[:, :, band]
        c = np.floor((np.asarray(x, float) - self.extent[0]) / self.resolution).astype(int)
        r = np.floor((self.extent[3] - np.asarray(y, float)) / self.resolution_y).astype(int)
        inside = (c >= 0) & (c < g.shape[1]) & (r >= 0) & (r < g.shape[0])
        return np.where(inside, g[np.clip(r, 0, g.shape[0] - 1), np.clip(c, 0, g.shape[1] - 1)], np.nan)

    def sample(self, x: np.ndarray, y: np.ndarray, band: int = 0) -> np.ndarray:
        """Bilinear value at map coordinates; NaN outside or next to no data."""
        g = self.data[:, :, band]
        rows, cols = g.shape
        fx = (np.asarray(x) - self.extent[0]) / self.resolution - 0.5
        fy = (self.extent[3] - np.asarray(y)) / self.resolution_y - 0.5
        inside = (fx >= -0.5) & (fx <= cols - 0.5) & (fy >= -0.5) & (fy <= rows - 0.5)
        fx, fy = np.clip(fx, 0, cols - 1), np.clip(fy, 0, rows - 1)
        x0 = np.minimum(fx.astype(int), max(cols - 2, 0))
        y0 = np.minimum(fy.astype(int), max(rows - 2, 0))
        x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
        ax, ay = fx - x0, fy - y0
        v = ((g[y0, x0] * (1 - ax) + g[y0, x1] * ax) * (1 - ay) + (g[y1, x0] * (1 - ax) + g[y1, x1] * ax) * ay)
        return np.where(inside, v, np.nan)


def _geokey(keys, key: int) -> int | None:
    if not keys or len(keys) < 4:
        return None
    for k in range(4, 4 + 4 * keys[3], 4):
        if keys[k] == key and keys[k + 1] == 0:
            return int(keys[k + 3])
    return None


def _georef(page):
    """(scale, tiepoint, EPSG, number of trailing alpha samples) of a GeoTIFF page."""
    tags = page.tags
    scale = tags[_GEO_PIXEL_SCALE].value if _GEO_PIXEL_SCALE in tags else (1.0, 1.0, 0.0)
    tie = tags[_GEO_TIEPOINT].value if _GEO_TIEPOINT in tags else (0, 0, 0, 0.0, 0.0, 0.0)
    keys = tags[_GEO_KEYS].value if _GEO_KEYS in tags else None
    epsg = _geokey(keys, _PROJECTED_CS) or _geokey(keys, _GEOGRAPHIC_CS)
    if epsg == 32767:  # user-defined
        epsg = None
    # Extra samples are spectral bands (unspecified) or alpha (associated / unassociated)
    kinds = list(page.extrasamples or ())
    alpha = 0
    while kinds and int(kinds[-1]) in (1, 2):
        kinds.pop()
        alpha += 1
    return scale, tie, epsg, alpha


def _finish(data: np.ndarray, alpha: int, nodata: float | None) -> np.ndarray:
    """rows x cols x bands float32, NaN where alpha is 0 or the value is nodata."""
    if data.ndim == 2:
        data = data[:, :, None]
    out = data.astype(np.float32)
    if alpha:
        mask = out[:, :, -1] == 0
        out = out[:, :, :-alpha]
        out[mask] = np.nan
    if nodata is not None:
        out[out == nodata] = np.nan
    return out


def read_geotiff(path: Path, nodata: float | None = None, max_pixels: int | None = None) -> Raster:
    """A GeoTIFF as float32 with NaN for no data: nodata values, and pixels whose alpha band
    (the last extra sample, after the colour or spectral bands) is 0. With max_pixels, the
    largest overview (pyramid level) that has at most that many pixels, if the file has one."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        scale, tie, epsg, alpha = _georef(page)
        planar = page.planarconfig == tifffile.PLANARCONFIG.SEPARATE
        series = tif.series[0]
        level = series
        if max_pixels is not None:
            for lv in series.levels:
                level = lv
                if lv.pages[0].imagewidth * lv.pages[0].imagelength <= max_pixels:
                    break
        data = level.asarray()
        factor = page.imagewidth / level.pages[0].imagewidth
    if data.ndim == 3 and planar:
        data = np.moveaxis(data, 0, -1)
    out = _finish(data, alpha, nodata)
    rows, cols = out.shape[:2]
    sx, sy = scale[0] * factor, scale[1] * factor
    left, top = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]
    return Raster(out, (left, left + cols * sx, top - rows * sy, top), epsg)


def read_window(path: Path, xmin: float, xmax: float, ymin: float, ymax: float,
                nodata: float | None = None) -> Raster | None:
    """The part of a GeoTIFF inside a map window, at full resolution, decoding only the tiles
    it touches (so a chip of a multi-gigabyte orthomosaic is cheap). None outside the raster."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        scale, tie, epsg, alpha = _georef(page)
        left, top = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]
        rows, cols = page.imagelength, page.imagewidth
        c0 = max(int(np.floor((xmin - left) / scale[0])), 0)
        c1 = min(int(np.ceil((xmax - left) / scale[0])), cols)
        r0 = max(int(np.floor((top - ymax) / scale[1])), 0)
        r1 = min(int(np.ceil((top - ymin) / scale[1])), rows)
        if c0 >= c1 or r0 >= r1:
            return None
        spp = page.samplesperpixel
        if page.is_tiled and page.planarconfig != tifffile.PLANARCONFIG.SEPARATE:
            tw, tl = page.tilewidth, page.tilelength
            across = (cols + tw - 1) // tw
            out = np.zeros((r1 - r0, c1 - c0, spp), page.dtype)
            fh = tif.filehandle
            for tr in range(r0 // tl, (r1 - 1) // tl + 1):
                for tc in range(c0 // tw, (c1 - 1) // tw + 1):
                    k = tr * across + tc
                    if not page.databytecounts[k]:
                        continue  # empty tile
                    fh.seek(page.dataoffsets[k])
                    seg = page.decode(fh.read(page.databytecounts[k]), k, jpegtables=page.jpegtables)[0]
                    seg = seg.reshape(tl, tw, spp)
                    ar0, ac0 = tr * tl, tc * tw
                    a, b = max(r0, ar0), min(r1, ar0 + tl)
                    c, d = max(c0, ac0), min(c1, ac0 + tw)
                    out[a - r0:b - r0, c - c0:d - c0] = seg[a - ar0:b - ar0, c - ac0:d - ac0]
        else:
            out = page.asarray()
            if out.ndim == 3 and page.planarconfig == tifffile.PLANARCONFIG.SEPARATE:
                out = np.moveaxis(out, 0, -1)
            out = out[r0:r1, c0:c1]
    x0, y0 = left + c0 * scale[0], top - r0 * scale[1]
    return Raster(_finish(out, alpha, nodata), (x0, left + c1 * scale[0], top - r1 * scale[1], y0), epsg)


def write_geotiff(path: Path, data: np.ndarray, extent: tuple[float, float, float, float],
                  epsg: int | None = None, vertical_epsg: int | None = None, alpha: np.ndarray | None = None,
                  geographic: bool = False, tile: int | None = 256, nodata: float | None = None):
    """data: rows x cols x bands. Bands are written as Metashape does (extra samples after the
    first, RGB when there are 3 uint8 bands), then an unassociated alpha band where alpha is given."""
    import tifffile
    if data.ndim == 2:
        data = data[:, :, None]
    rows, cols, n = data.shape
    rgb = n == 3 and data.dtype == np.uint8
    if alpha is not None:
        top_value = np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 1
        rgba = np.empty((rows, cols, n + 1), dtype=data.dtype)
        rgba[:, :, :n] = data
        rgba[:, :, n] = 0
        rgba[:, :, n][np.asarray(alpha, dtype=bool)] = top_value
        data = rgba
    left, right, bottom, top = extent
    keys = [1, 1, 0, 0]
    entries = [(1024, 0, 1, 2 if geographic else 1), (1025, 0, 1, 1)]  # model type, PixelIsArea
    if epsg:
        entries.append((_GEOGRAPHIC_CS if geographic else _PROJECTED_CS, 0, 1, epsg))
    if vertical_epsg:
        entries.append((_VERTICAL_CS, 0, 1, vertical_epsg))
    for e in entries:
        keys += list(e)
    keys[3] = len(entries)
    tags = [(_GEO_PIXEL_SCALE, 12, 3, ((right - left) / cols, (top - bottom) / rows, 0.0), False),
            (_GEO_TIEPOINT, 12, 6, (0, 0, 0, left, top, 0.0), False),
            (_GEO_KEYS, 3, len(keys), tuple(keys), False)]
    if nodata is not None:
        tags.append((42113, "s", 0, str(nodata), False))  # GDAL_NODATA
    nb = data.shape[2]
    extra = None
    if nb > (3 if rgb else 1):
        extra = ["unspecified"] * (nb - (3 if rgb else 1) - (alpha is not None)) + (
            ["unassalpha"] if alpha is not None else [])
    kw = {"tile": (tile, tile)} if tile and rows >= tile and cols >= tile else {}
    tifffile.imwrite(path, data if nb > 1 else data[:, :, 0], extratags=tags, compression="zlib",
                     extrasamples=extra, photometric="rgb" if rgb else "minisblack",
                     planarconfig="contig" if nb > 1 else None, bigtiff=data.nbytes > 2 ** 31, **kw)


def stretch(band: np.ndarray, lo: float = 2, hi: float = 98) -> np.ndarray:
    """Percentile stretch to 0..1, NaN kept."""
    v = band[np.isfinite(band)]
    if v.size == 0:
        return band
    a, b = np.percentile(v, [lo, hi])
    return np.clip((band - a) / (b - a if b > a else 1.0), 0, 1)


def composite(r: Raster, idx: tuple[int, int, int]) -> np.ndarray:
    """RGBA image of three bands, each stretched; transparent where any is missing."""
    rgb = np.dstack([stretch(r.data[:, :, i]) for i in idx])
    alpha = np.all(np.isfinite(rgb), axis=2).astype(np.float32)
    return np.dstack([np.nan_to_num(rgb), alpha])


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (nir - red) / (nir + red)
    v[~np.isfinite(v)] = np.nan
    return v


def hillshade(dem: np.ndarray, resolution: float, azimuth: float = 315, altitude: float = 45) -> np.ndarray:
    """0..1 shading of an elevation grid (row 0 north), lit from azimuth (degrees clockwise from
    north) and altitude: the cosine between the surface normal and the sun direction."""
    gy, gx = np.gradient(dem, resolution)
    dzdx, dzdy = gx, -gy  # rows run south
    az, alt = np.radians(azimuth), np.radians(altitude)
    lit = np.sin(alt) - (dzdx * np.sin(az) + dzdy * np.cos(az)) * np.cos(alt)
    return np.clip(lit / np.sqrt(1 + dzdx ** 2 + dzdy ** 2), 0, 1)


def slope_deg(dem: np.ndarray, resolution: float) -> np.ndarray:
    """Terrain slope in degrees [0..90] from an elevation grid (NaN preserved)."""
    gy, gx = np.gradient(dem.astype(np.float64, copy=False), resolution)
    s = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    s[~np.isfinite(dem)] = np.nan
    return s


def aspect_deg(dem: np.ndarray, resolution: float, flat_slope_deg: float = 0.05) -> np.ndarray:
    """Terrain aspect in degrees clockwise from North [0..360); flat areas and NaNs are NaN."""
    gy, gx = np.gradient(dem.astype(np.float64, copy=False), resolution)
    dzdx, dzdy = gx, -gy  # positive dy is north; downhill direction is (-dzdx, -dzdy)
    # Clockwise from North: atan2(east_down, north_down) = atan2(-dzdx, -dzdy)
    ang = (np.degrees(np.arctan2(-dzdx, -dzdy)) + 360.0) % 360.0
    out = ang.astype(np.float32)
    flat = np.degrees(np.arctan(np.hypot(dzdx, dzdy))) < flat_slope_deg
    out[flat | ~np.isfinite(dem)] = np.nan
    return out


# ---------------- PLY ----------------

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "half": "f2", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}
NOT_COLOUR = {"x", "y", "z", "nx", "ny", "nz", "alpha", "confidence", "class", "classification",
              "intensity", "scalar_confidence", "scalar_classification"}


@dataclass
class PointCloud:
    xyz: np.ndarray  # n x 3, float64
    props: dict[str, np.ndarray]  # every other vertex property, in file order
    total: int  # points in the file (xyz may be a subsample)

    def colour_props(self) -> list[str]:
        """Properties that hold colour or band values, in file order."""
        return [k for k in self.props if k.lower() not in NOT_COLOUR]

    def rgb(self, bands: list[str] | None = None) -> np.ndarray:
        """Return Nx3 float32 RGB colors in [0, 1] via :func:`cloud_colours`."""
        cols, _ = cloud_colours(self, bands or [])
        return np.asarray(cols, dtype=np.float32)


def read_ply(path: Path, max_points: int | None = None, seed: int = 0) -> PointCloud:
    """Vertices of a binary little-endian or ASCII PLY. With max_points, a random subsample.
    A repeated property name gets a suffix (color, color_2, ...): Metashape names every band
    but red, green and blue "color"."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, elements, cur = None, [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: PLY header has no end_header")
            words = line.decode("ascii", "replace").split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                cur = (words[1], int(words[2]), [])
                elements.append(cur)
            elif words[0] == "property":
                if words[1] == "list":
                    cur[2].append((words[-1], None))
                else:
                    name, k = words[2], 2
                    while any(name == n for n, _ in cur[2]):
                        name, k = f"{words[2]}_{k}", k + 1
                    cur[2].append((name, _PLY_TYPES[words[1]]))
            elif words[0] == "end_header":
                break
        offset = f.tell()
    if not elements or elements[0][0] != "vertex":
        raise ValueError(f"{path}: the first PLY element is not 'vertex'")
    _, n, props = elements[0]
    if any(t is None for _, t in props):
        raise ValueError(f"{path}: list properties in vertices are not supported")
    if fmt == "binary_little_endian":
        dtype = np.dtype([(name, "<" + t) for name, t in props])
        v = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n,))
    elif fmt == "ascii":
        dtype = np.dtype([(name, t) for name, t in props])
        v = np.loadtxt(path, dtype=dtype, skiprows=_header_lines(path), max_rows=n, ndmin=1)
    else:
        raise ValueError(f"{path}: PLY format {fmt} not supported")
    if max_points is not None and n > max_points:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))
        v = v[idx]
    xyz = np.column_stack([np.asarray(v[c], dtype=np.float64) for c in ("x", "y", "z")])
    rest = {name: np.asarray(v[name]) for name, _ in props if name not in ("x", "y", "z")}
    return PointCloud(xyz, rest, n)


def _header_lines(path: Path) -> int:
    with open(path, "rb") as f:
        for k, line in enumerate(f, 1):
            if line.strip() == b"end_header":
                return k
    return 0


def write_ply(path: Path, xyz: np.ndarray, props=None):
    """Binary little-endian PLY of vertices (used by tests and the fake Metashape). props: a dict
    or (name, values) pairs, which may repeat a name as Metashape does."""
    props = list(props.items()) if isinstance(props, dict) else list(props or [])
    cols = [("x", xyz[:, 0]), ("y", xyz[:, 1]), ("z", xyz[:, 2])] + [(k, np.asarray(a)) for k, a in props]
    rev = {v: k for k, v in _PLY_TYPES.items() if k in ("char", "uchar", "short", "ushort", "int", "uint",
                                                          "float", "double")}
    types = ["f8"] * 3 + [a.dtype.str[1:] for _, a in props]
    n = len(xyz)
    rec_dtype = np.dtype([(f"c{i}", "<" + t) for i, t in enumerate(types)])
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    head += [f"property {rev[t]} {k}" for (k, _), t in zip(cols, types)] + ["end_header"]
    chunk_size = 262_144
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            v = np.empty(stop - start, dtype=rec_dtype)
            for i, (_, a) in enumerate(cols):
                v[f"c{i}"] = a[start:stop]
            f.write(memoryview(v))


def cloud_colours(pc: PointCloud, bands: list[str]) -> tuple[np.ndarray, str]:
    """n x 3 colours (0..1) for drawing a cloud, and what they show. Colour properties are read
    as the run's bands in order when their numbers match: NDVI where there are NIR and Red,
    natural colour where there are Red, Green and Blue, else the first band in grey.

    Metashape 2.3 writes one property per band in the cloud's band order, named red, green or
    blue when the band's name is that (ignoring case) and "color" otherwise, so only the order
    identifies NIR or red edge (read from its PLY exporter)."""
    from matplotlib import colormaps
    names = pc.colour_props()
    by_band = dict(zip(bands, names)) if bands and len(names) == len(bands) else {}
    lower = {k.lower(): k for k in names}
    if not by_band and {"red", "green", "blue"} <= set(lower):
        by_band = {"Red": lower["red"], "Green": lower["green"], "Blue": lower["blue"]}
    val = lambda b: pc.props[by_band[b]].astype(np.float32)  # noqa: E731
    if "NIR" in by_band and "Red" in by_band:
        v = np.nan_to_num(ndvi(val("NIR"), val("Red")), nan=0.0)
        return colormaps["RdYlGn"]((v + 1) / 2)[:, :3], "coloured by NDVI (−1 red to +1 green, from point colours)"
    if {"Red", "Green", "Blue"} <= set(by_band):
        rgb = np.column_stack([val(b) for b in ("Red", "Green", "Blue")])
        top = 255.0 if rgb.max(initial=0) <= 255 else float(np.percentile(rgb, 99.5)) or 1.0
        return np.clip(rgb / top, 0, 1), "natural colour"
    if names:
        g = np.nan_to_num(stretch(pc.props[names[0]].astype(np.float32)))
        return np.column_stack([g, g, g]), f"grey: {names[0]}"
    return np.full((len(pc.xyz), 3), 0.6), "no point colours"
