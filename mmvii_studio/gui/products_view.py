"""Products tab: the DSM, DTM, orthomosaic and NDVI of a Metashape products run (the book's
ch. 2.2-2.3 Ortho view), drawn from the preview GeoTIFFs, and the files written for GIS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .. import geodata
from .. import metashape as ms

EMPTY = ("No products for this result. Metashape ▸ Build products makes the dense point cloud, "
         "DSM/DTM and orthomosaic from the alignment.")


SEAMLINES, SOURCES = "Seamlines", "Source image per cell"


def display_modes(product: ms.Product) -> list[str]:
    """How a raster can be drawn: composites first, then each band (and, for Studio's orthos,
    where each image was used)."""
    modes = _modes(product)
    if product.files.get("source_preview"):
        modes += [SEAMLINES, SOURCES]
    return modes


def _modes(product: ms.Product) -> list[str]:
    if product.kind == "dem":
        return ["Elevation with hillshade", "Hillshade"]
    if product.kind == "index":
        return ["NDVI"]
    bands = product.info.get("bands") or []
    modes = []
    if not bands or bands == ["RGB"]:
        return ["Colour"]
    if {"Red", "Green", "Blue"} <= set(bands):
        modes.append("Natural colour (R, G, B)")
    if {"NIR", "Red", "Green"} <= set(bands):
        modes.append("Colour infrared (NIR, R, G)")
    if {"NIR", "Red"} <= set(bands):
        modes.append("NDVI (from preview)")
    return modes + bands


class ProductsView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.result: ms.ProductsResult | None = None
        self._cache: dict[Path, geodata.Raster] = {}
        self.layer = QComboBox()
        self.mode = QComboBox()
        self.layer.currentIndexChanged.connect(self._layer_changed)
        self.mode.currentIndexChanged.connect(self.draw)
        self.summary = QLabel(EMPTY)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.figure = Figure(figsize=(6, 5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Layer"))
        bar.addWidget(self.layer)
        bar.addWidget(QLabel("Display"))
        bar.addWidget(self.mode)
        bar.addStretch(1)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.summary)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)

    def set_result(self, result: ms.ProductsResult | None, units: str = "m"):
        if result is not None and self.result is not None and result.out_dir == self.result.out_dir \
                and result.info == self.result.info and result.products == self.result.products:
            return
        self.result, self.units = result, units
        self._cache.clear()
        cur = self.layer.currentText()
        self.layer.blockSignals(True)
        self.layer.clear()
        rasters = [p for p in (result.products if result else []) if p.files.get("preview")]
        self.layer.addItems([p.name for p in rasters])
        if cur in [p.name for p in rasters]:
            self.layer.setCurrentText(cur)
        self.layer.blockSignals(False)
        self.summary.setText(self._summary() if result else EMPTY)
        self._layer_changed()

    def _summary(self) -> str:
        r = self.result
        i = r.info
        if i.get("studio"):
            lines = [f"Studio orthorectification, {i.get('crs_name')}."]
        else:
            lines = [f"Metashape {i.get('metashape_version')}, {i.get('crs_name') or 'local frame'}, "
                     f"{i.get('total_s')} s. Settings: quality {i.get('settings', {}).get('quality')}, "
                     f"depth filtering {i.get('settings', {}).get('filtering')}."]
        for p in r.products:
            info = p.info
            if p.kind == "cloud":
                desc = f"{info.get('points', 0):,} points"
                if info.get("bands"):
                    desc += f", bands {', '.join(info['bands'])}"
            else:
                desc = f"{info.get('width')} × {info.get('height')} px at {_cm(info.get('resolution'))}"
                if p.kind == "dem" and info.get("min") is not None:
                    desc += f", {info['min']:.2f} to {info['max']:.2f} {self.units}"
                if info.get("formula"):
                    desc += f", {info['formula']}"
                if info.get("resampling"):
                    desc += (f", {info['resampling'].lower()}, {info.get('images_used')} images, "
                             f"{100 * info.get('coverage', 0):.0f}% covered")
            files = ", ".join(Path(f).name for role, f in p.files.items() if not role.endswith("preview"))
            lines.append(f"{p.name}: {desc}" + (f" — {files}" if files else ""))
        lines += [f"warning: {w}" for w in i.get("warnings", [])]
        lines.append(str(r.out_dir))
        return "\n".join(lines)

    def _product(self) -> ms.Product | None:
        return self.result.get(self.layer.currentText()) if self.result else None

    def _layer_changed(self):
        p = self._product()
        self.mode.blockSignals(True)
        self.mode.clear()
        if p is not None:
            self.mode.addItems(display_modes(p))
        self.mode.blockSignals(False)
        self.draw()

    def _raster(self, p: ms.Product) -> geodata.Raster:
        path = p.path(self.result.out_dir, "preview")
        if path not in self._cache:
            self._cache[path] = geodata.read_geotiff(path, geodata.DEM_NODATA if p.kind == "dem" else None)
        return self._cache[path]

    def draw(self):
        self.figure.clear()
        p = self._product()
        if p is None:
            self.canvas.draw_idle()
            return
        ax = self.figure.add_subplot()
        try:
            r = self._raster(p)
        except Exception as e:  # missing or unreadable preview
            ax.set_title(f"Cannot read {p.files.get('preview')}: {e}", fontsize=9)
            self.canvas.draw_idle()
            return
        mode = self.mode.currentText()
        kw = {"extent": r.extent, "origin": "upper", "interpolation": "nearest"}
        bands = p.info.get("bands") or []
        band = lambda name: r.data[:, :, bands.index(name)]  # noqa: E731
        if mode in (SEAMLINES, SOURCES):
            self._draw_sources(ax, p, r, mode, kw)
        elif p.kind == "dem":
            dem = r.data[:, :, 0]
            shade = geodata.hillshade(np.nan_to_num(dem, nan=np.nanmin(dem) if np.isfinite(dem).any() else 0),
                                      r.resolution)
            shade[~np.isfinite(dem)] = np.nan
            if mode == "Hillshade":
                ax.imshow(shade, cmap="gray", vmin=0, vmax=1, **kw)
            else:
                im = ax.imshow(dem, cmap="terrain", **kw)
                ax.imshow(shade, cmap="gray", alpha=0.35, vmin=0, vmax=1, **kw)
                self.figure.colorbar(im, ax=ax, label=f"Elevation ({self.units})", shrink=0.8)
        elif p.kind == "index" or mode.startswith("NDVI"):
            v = r.data[:, :, 0] if p.kind == "index" else geodata.ndvi(band("NIR"), band("Red"))
            im = ax.imshow(v, cmap="RdYlGn", vmin=-1, vmax=1, **kw)
            self.figure.colorbar(im, ax=ax, label="NDVI", shrink=0.8)
        elif mode == "Colour":
            n = r.data.shape[2]
            ax.imshow(geodata.composite(r, (0, 1, 2)) if n >= 3 else geodata.stretch(r.data[:, :, 0]),
                      cmap="gray", **kw)
        elif mode.startswith("Natural"):
            ax.imshow(geodata.composite(r, tuple(bands.index(b) for b in ("Red", "Green", "Blue"))), **kw)
        elif mode.startswith("Colour infrared"):
            ax.imshow(geodata.composite(r, tuple(bands.index(b) for b in ("NIR", "Red", "Green"))), **kw)
        elif mode in bands:
            im = ax.imshow(band(mode), cmap="gray", **kw)
            self.figure.colorbar(im, ax=ax, label=f"{mode} (raw value)", shrink=0.8)
        ax.set_title(f"{p.name} — {mode} (preview, {_cm(r.resolution)} pixels)", fontsize=10)
        ax.set_aspect("equal")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=8)
        self.canvas.draw_idle()


    def _draw_sources(self, ax, p: ms.Product, r: geodata.Raster, mode: str, kw: dict):
        """The ortho in grey with the seamlines (where the source image changes) in red, or each
        cell coloured by its source image."""
        path = p.path(self.result.out_dir, "source_preview")
        if path not in self._cache:
            self._cache[path] = geodata.read_geotiff(path)
        src = self._cache[path].data[:, :, 0]
        if mode == SOURCES:
            shown = np.where(src > 0, (src - 1) % 20, np.nan)
            ax.imshow(shown, cmap="tab20", vmin=0, vmax=19, **kw)
            return
        grey = np.dstack([geodata.stretch(r.data[:, :, k]) for k in range(min(3, r.data.shape[2]))]).mean(axis=2)
        ax.imshow(grey, cmap="gray", vmin=0, vmax=1, **kw)
        edge = np.zeros(src.shape, bool)  # between two images, not at the edge of the coverage
        h = (src[:, 1:] != src[:, :-1]) & (src[:, 1:] > 0) & (src[:, :-1] > 0)
        v = (src[1:, :] != src[:-1, :]) & (src[1:, :] > 0) & (src[:-1, :] > 0)
        edge[:, 1:] |= h
        edge[:, :-1] |= h  # two pixels wide, to stay visible when the preview is drawn smaller
        edge[1:, :] |= v
        edge[:-1, :] |= v
        ax.imshow(np.ma.masked_where(~edge, edge), cmap=ListedColormap(["red"]), **kw)


def _cm(res) -> str:
    if res is None:
        return "?"
    return f"{res * 100:.1f} cm" if res < 1 else f"{res:.2f} m"

