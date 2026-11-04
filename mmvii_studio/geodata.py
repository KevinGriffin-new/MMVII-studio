"""Read the products Metashape exports for display: preview GeoTIFFs (DEM, orthomosaic, NDVI)
and binary PLY point clouds, with the few raster operations the views need."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEM_NODATA = -32767.0  # what products.py asks Metashape to write
_GEO_PIXEL_SCALE, _GEO_TIEPOINT = 33550, 33922


@dataclass
class Raster:
    data: np.ndarray  # rows x cols x bands, float32, NaN where there is no data
    extent: tuple[float, float, float, float]  # left, right, bottom, top in the CRS units

    @property
    def resolution(self) -> float:
        return (self.extent[1] - self.extent[0]) / self.data.shape[1]


def read_geotiff(path: Path, nodata: float | None = None) -> Raster:
    """A GeoTIFF as float32 with NaN for no data: nodata values, and pixels whose alpha band
    (the last extra sample, after the colour or spectral bands) is 0."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        data = page.asarray()
        tags = page.tags
        scale = tags[_GEO_PIXEL_SCALE].value if _GEO_PIXEL_SCALE in tags else (1.0, 1.0, 0.0)
        tie = tags[_GEO_TIEPOINT].value if _GEO_TIEPOINT in tags else (0, 0, 0, 0.0, 0.0, 0.0)
        # Extra samples are spectral bands (unspecified) or alpha (associated / unassociated)
        kinds = list(page.extrasamples or ())
        alpha = 0
        while kinds and int(kinds[-1]) in (1, 2):
            kinds.pop()
            alpha += 1
        planar = page.planarconfig == tifffile.PLANARCONFIG.SEPARATE
    if data.ndim == 2:
        data = data[:, :, None]
    elif planar:
        data = np.moveaxis(data, 0, -1)
    out = data.astype(np.float32)
    if alpha:
        mask = out[:, :, -1] == 0
        out = out[:, :, :-alpha]
        out[mask] = np.nan
    if nodata is not None:
        out[out == nodata] = np.nan
    rows, cols = out.shape[:2]
    left, top = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1]
    return Raster(out, (left, left + cols * scale[0], top - rows * scale[1], top))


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
    v = np.zeros(len(xyz), dtype=np.dtype([(f"c{i}", "<" + t) for i, t in enumerate(types)]))
    for i, (_, a) in enumerate(cols):
        v[f"c{i}"] = a
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}"]
    head += [f"property {rev[t]} {k}" for (k, _), t in zip(cols, types)] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode())
        f.write(v.tobytes())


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
