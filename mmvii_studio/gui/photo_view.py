"""Interactive Photo Viewer with Metashape-style marker pinning (green/blue/gray flags).

Supports:
- Pan & cursor-centered zoom up to 1600% (8-bit RGB/gray and 16-bit TIFF auto-stretch)
- Marker flags: green = pinned, blue = detected, gray = projected estimate from 3D GCP
- Residual tails (10x magnified) between predicted and pinned coordinates
- Keyboard stepping: PgUp/PgDown (wired from MainWindow), Tab / Shift+Tab between markers
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRunnable, Qt, QThreadPool, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGraphicsItem, QGraphicsLineItem,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

COLOR_PINNED = QColor("#16a34a")     # Green flag: manually placed / refined
COLOR_DETECTED = QColor("#2563eb")   # Blue flag: auto-detected / confirmed
COLOR_PROJECTED = QColor("#9ca3af")  # Gray flag: reprojected 3D estimate (unpinned)
COLOR_RESIDUAL = QColor("#ef4444")   # Red residual vector
COLOR_ACTIVE = QColor("#f59e0b")     # Amber ring on currently active marker


@dataclass
class MarkerOverlay:
    name: str
    pinned: tuple[float, float] | None = None
    state: str = "pinned"  # "pinned" | "detected"
    projected: tuple[float, float] | None = None

    @property
    def display_uv(self) -> tuple[float, float] | None:
        return self.pinned if self.pinned is not None else self.projected


def _decode_image(path: Path, stretch: bool = True) -> QImage:
    """Load an image (including 16-bit MicaSense/DJI TIFFs) into an owned, thread-safe QImage."""
    if not path.is_file():
        return QImage()
    if path.suffix.lower() not in (".tif", ".tiff"):
        img = QImage(str(path))
        if not img.isNull():
            return img
    # TIFF or PIL fallback (handles 16-bit single-band and multi-band imagery)
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            import tifffile
            arr = tifffile.imread(path)
            if arr.ndim == 3 and arr.shape[0] < 8 and arr.shape[2] > 8:
                arr = np.moveaxis(arr, 0, -1)
        else:
            from PIL import Image
            with Image.open(path) as im:
                arr = np.asarray(im)
        if arr.ndim == 2:
            if arr.dtype != np.uint8 or stretch:
                lo = float(np.percentile(arr, 1)) if stretch else float(arr.min())
                hi = float(np.percentile(arr, 99)) if stretch else float(arr.max())
                span = max(hi - lo, 1e-6)
                arr8 = np.clip((arr.astype(np.float32) - lo) / span * 255.0, 0, 255).astype(np.uint8)
            else:
                arr8 = arr
            h, w = arr8.shape
            qimg = QImage(arr8.tobytes(), w, h, w, QImage.Format.Format_Grayscale8).copy()
            return qimg
        rgb = np.ascontiguousarray(arr[:, :, :3])
        if rgb.dtype != np.uint8:
            lo = float(np.percentile(rgb, 1)) if stretch else float(rgb.min())
            hi = float(np.percentile(rgb, 99)) if stretch else float(rgb.max())
            span = max(hi - lo, 1e-6)
            rgb = np.clip((rgb.astype(np.float32) - lo) / span * 255.0, 0, 255).astype(np.uint8)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        return qimg
    except Exception:
        return QImage()


def _image_key(path, stretch):
    try:
        stat = path.stat()
        return path, stretch, stat.st_mtime_ns, stat.st_size
    except OSError:
        return path, stretch, None, None


class _Decoded(QObject):
    ready = Signal(object, QImage)


class _Decode(QRunnable):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.result = _Decoded()

    def run(self):
        image = _decode_image(*self.key[:2])
        self.result.ready.emit(self.key, image)


class _PhotoCanvas(QGraphicsView):
    pixelClicked = Signal(float, float)
    pixelHovered = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self._pin_mode = False
        self._img_w = 0
        self._img_h = 0
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._overlay_items: list[QGraphicsItem] = []

    def set_pin_mode(self, on: bool):
        self._pin_mode = on
        self.setDragMode(
            QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag
        )
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.OpenHandCursor)

    def set_pixmap(self, pm: QPixmap, w: int, h: int, fit: bool = True):
        self._scene.clear()
        self._overlay_items = []
        self._img_w, self._img_h = w, h
        if pm.isNull():
            self._pixmap_item = None
            return
        self._pixmap_item = self._scene.addPixmap(pm)
        self._scene.setSceneRect(0, 0, w, h)
        if fit:
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def clear_overlays(self):
        for it in self._overlay_items:
            self._scene.removeItem(it)
        self._overlay_items = []

    def draw_overlays(self, overlays: list[MarkerOverlay], active_name: str,
                      *, show_markers: bool, show_labels: bool, show_residuals: bool):
        self.clear_overlays()
        if not show_markers or self._pixmap_item is None:
            return
        for ov in overlays:
            uv = ov.display_uv
            if uv is None:
                continue
            u, v = uv
            if ov.pinned is not None:
                color = COLOR_DETECTED if ov.state == "detected" else COLOR_PINNED
            else:
                color = COLOR_PROJECTED
            is_active = ov.name == active_name
            r = 8.0 if is_active else 6.0

            # Residual tail (10x magnified) when both projected and pinned exist
            if show_residuals and ov.pinned is not None and ov.projected is not None:
                pu, pv = ov.projected
                du, dv = ov.pinned[0] - pu, ov.pinned[1] - pv
                res_pen = QPen(COLOR_RESIDUAL, 1.8)
                res_pen.setCosmetic(True)
                line = QGraphicsLineItem(ov.pinned[0], ov.pinned[1], ov.pinned[0] + du * 10.0, ov.pinned[1] + dv * 10.0)
                line.setPen(res_pen)
                self._scene.addItem(line)
                self._overlay_items.append(line)
                # Also draw gray ghost cross at projected position
                gpen = QPen(COLOR_PROJECTED, 1.2, Qt.PenStyle.DashLine)
                gpen.setCosmetic(True)
                gh = QGraphicsLineItem(pu - 5, pv, pu + 5, pv)
                gv = QGraphicsLineItem(pu, pv - 5, pu, pv + 5)
                for g in (gh, gv):
                    g.setPen(gpen)
                    self._scene.addItem(g)
                    self._overlay_items.append(g)

            # Crosshair + flag mast
            pen = QPen(color, 2.0)
            pen.setCosmetic(True)
            for x1, y1, x2, y2 in ((u - r, v, u + r, v), (u, v - r, u, v + r)):
                ln = QGraphicsLineItem(x1, y1, x2, y2)
                ln.setPen(pen)
                self._scene.addItem(ln)
                self._overlay_items.append(ln)

            # Small flag pennant above the point (Metashape signature cue)
            flag_pen = QPen(COLOR_ACTIVE if is_active else color, 2.0)
            flag_pen.setCosmetic(True)
            mast = QGraphicsLineItem(u, v, u, v - 14.0)
            mast.setPen(flag_pen)
            self._scene.addItem(mast)
            self._overlay_items.append(mast)
            pennant = self._scene.addRect(u, v - 14.0, 10.0, 6.0, flag_pen, QBrush(color))
            self._overlay_items.append(pennant)

            if show_labels:
                txt = QGraphicsSimpleTextItem(ov.name)
                txt.setBrush(QBrush(COLOR_ACTIVE if is_active else color))
                txt.setPos(u + 12.0, v - 18.0)
                txt.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                self._scene.addItem(txt)
                self._overlay_items.append(txt)

    def zoom_to(self, u: float, v: float, scale: float = 4.0):
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(QPointF(u, v))

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mouseMoveEvent(self, event):
        pt = self.mapToScene(event.position().toPoint())
        if 0 <= pt.x() < self._img_w and 0 <= pt.y() < self._img_h:
            self.pixelHovered.emit(pt.x(), pt.y())
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and (
            self._pin_mode or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            pt = self.mapToScene(event.position().toPoint())
            if 0 <= pt.x() < self._img_w and 0 <= pt.y() < self._img_h:
                self.pixelClicked.emit(pt.x(), pt.y())
                event.accept()
                return
        super().mousePressEvent(event)


class PhotoView(QWidget):
    """Central Photo Viewer tab with interactive GCP/marker pinning."""

    markerPinned = Signal(str, str, float, float)  # image_path, marker_name, u, v
    markerRemoved = Signal(str, str)               # image_path, marker_name
    exportMMVIIRequested = Signal()
    writeMesImRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cache = OrderedDict()
        self._running = set()
        self._wanted = None
        self._queue = []
        self._neighbors = ()
        self._focus_pending = False
        self.image_path: str | None = None
        self.image_full: Path | None = None
        self._overlays: list[MarkerOverlay] = []

        self.title_label = QLabel("No photo open (double-click a photo in Workspace, Reference, or Photos).")
        self.marker_combo = QComboBox()
        self.marker_combo.setMinimumWidth(140)
        self.marker_combo.currentTextChanged.connect(self._redraw_overlays)

        self.pin_mode = QCheckBox("Pin marker (click)")
        self.pin_mode.setChecked(True)
        self.pin_mode.toggled.connect(self._on_mode_toggled)

        self.cb_markers = QCheckBox("Markers")
        self.cb_markers.setChecked(True)
        self.cb_labels = QCheckBox("Labels")
        self.cb_labels.setChecked(True)
        self.cb_residuals = QCheckBox("Residuals (10×)")
        self.cb_residuals.setChecked(True)
        for cb in (self.cb_markers, self.cb_labels, self.cb_residuals):
            cb.toggled.connect(self._redraw_overlays)

        self.cb_stretch = QCheckBox("Auto-stretch")
        self.cb_stretch.setChecked(True)
        self.cb_stretch.toggled.connect(self._reload_image)

        b_fit = QPushButton("Fit")
        b_fit.clicked.connect(self.fit_view)
        b_zoom_m = QPushButton("Zoom to marker")
        b_zoom_m.clicked.connect(self.zoom_to_active_marker)
        b_remove = QPushButton("Remove pin")
        b_remove.clicked.connect(self.remove_active_pin)
        b_export = QPushButton("Write MMVII MesIm…")
        b_export.clicked.connect(self.writeMesImRequested.emit)

        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        bar.addWidget(QLabel("Marker:"))
        bar.addWidget(self.marker_combo)
        bar.addWidget(self.pin_mode)
        bar.addWidget(self.cb_markers)
        bar.addWidget(self.cb_labels)
        bar.addWidget(self.cb_residuals)
        bar.addWidget(self.cb_stretch)
        bar.addWidget(b_fit)
        bar.addWidget(b_zoom_m)
        bar.addWidget(b_remove)
        bar.addWidget(b_export)
        bar.addStretch(1)

        self.canvas = _PhotoCanvas(self)
        self.canvas.set_pin_mode(True)
        self.canvas.pixelClicked.connect(self._on_pixel_clicked)
        self.canvas.pixelHovered.connect(self._on_pixel_hovered)

        self.info_label = QLabel("Green flag: pinned  |  Blue: detected  |  Gray: projected estimate (click to pin)")
        self.coord_label = QLabel("")
        foot = QHBoxLayout()
        foot.setContentsMargins(4, 0, 4, 2)
        foot.addWidget(self.info_label, 1)
        foot.addWidget(self.coord_label)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addWidget(self.title_label)
        lay.addLayout(bar)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(foot)

    def _on_mode_toggled(self, on: bool):
        self.canvas.set_pin_mode(on)

    def set_markers_list(self, names: list[str], active: str | None = None):
        cur = active or self.marker_combo.currentText()
        self.marker_combo.blockSignals(True)
        self.marker_combo.clear()
        self.marker_combo.addItems(names)
        if cur in names:
            self.marker_combo.setCurrentText(cur)
        self.marker_combo.blockSignals(False)
        self._redraw_overlays()

    def reset_photos(self):
        self._cache.clear()
        self._queue.clear()
        self._neighbors = ()
        self._wanted = self.image_path = self.image_full = None
        self._overlays = []
        self.canvas.set_pixmap(QPixmap(), 0, 0)
        self.title_label.setText("No photo open")

    def set_photo(self, rel_path: str, full_path: Path, overlays: list[MarkerOverlay],
                  *, focus_marker: str | None = None, neighbors=()):
        self.image_path = rel_path
        self.image_full = Path(full_path)
        self._neighbors = tuple(neighbors)[:2]
        self._overlays = list(overlays)
        if focus_marker:
            idx = self.marker_combo.findText(focus_marker)
            if idx >= 0:
                self.marker_combo.setCurrentIndex(idx)
        self._focus_pending = bool(focus_marker)
        self._reload_image()

    def update_overlays(self, overlays: list[MarkerOverlay]):
        self._overlays = list(overlays)
        self._redraw_overlays()

    def _reload_image(self):
        if self.image_full is None:
            return
        stretch = self.cb_stretch.isChecked()
        key = _image_key(self.image_full, stretch)
        if key != self._wanted:
            self._fit_pending = self._wanted is None or key[0] != self._wanted[0]
            self._wanted = key
        self._queue = list(dict.fromkeys([key, *(_image_key(p, stretch) for p in self._neighbors)]))
        if key in self._cache:
            self._cache.move_to_end(key)
            self._display(self._cache[key])
        else:
            # Never accept a pin against the previous frame during a cache miss.
            self.canvas.set_pixmap(QPixmap(), 0, 0)
            self.title_label.setText(f"Loading {self.image_full.name}…")
        self._schedule()

    def _schedule(self):
        # Keep the latest navigation request only, with at most two decodes in flight.
        while self._queue and len(self._running) < 2:
            key = self._queue.pop(0)
            if key in self._cache or key in self._running:
                continue
            job = _Decode(key)
            job.result.ready.connect(self._decoded, Qt.ConnectionType.QueuedConnection)
            self._running.add(key)
            QThreadPool.globalInstance().start(job)

    @Slot(object, QImage)
    def _decoded(self, key, image):
        self._running.discard(key)
        if self._wanted is not None and (key == self._wanted or
                (key[0] in self._neighbors and key[1] == self._wanted[1])):
            if key != _image_key(*key[:2]):
                if key == self._wanted:
                    self._reload_image()
            else:
                pm = QPixmap.fromImage(image)
                if not pm.isNull():
                    self._cache[key] = pm
                    while len(self._cache) > 4:
                        self._cache.popitem(last=False)
                if key == self._wanted:
                    self._display(pm)
        self._schedule()

    def _display(self, pm):
        w, h = pm.width(), pm.height()
        self.canvas.set_pixmap(pm, w, h, fit=self._fit_pending)
        self._fit_pending = False
        if pm.isNull():
            self.title_label.setText(f"Cannot load image: {self.image_full}")
        else:
            self.title_label.setText(f"{self.image_full.name}  ({w} × {h} px) — {self.image_full}")
        self._redraw_overlays()
        if self._focus_pending:
            self.zoom_to_active_marker()
            self._focus_pending = False

    def _redraw_overlays(self):
        self.canvas.draw_overlays(
            self._overlays,
            self.marker_combo.currentText(),
            show_markers=self.cb_markers.isChecked(),
            show_labels=self.cb_labels.isChecked(),
            show_residuals=self.cb_residuals.isChecked(),
        )

    def fit_view(self):
        if self.canvas._pixmap_item is not None:
            self.canvas.fitInView(self.canvas._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def active_marker(self) -> str:
        return self.marker_combo.currentText()

    def step_marker(self, delta: int):
        n = self.marker_combo.count()
        if n <= 0:
            return
        nxt = (self.marker_combo.currentIndex() + delta) % n
        self.marker_combo.setCurrentIndex(nxt)
        self.zoom_to_active_marker()

    def zoom_to_active_marker(self):
        name = self.active_marker()
        for ov in self._overlays:
            if ov.name == name and ov.display_uv is not None:
                self.canvas.zoom_to(ov.display_uv[0], ov.display_uv[1], scale=4.0)
                return

    def remove_active_pin(self):
        name = self.active_marker()
        if self.image_path and name:
            self.markerRemoved.emit(self.image_path, name)

    def _on_pixel_clicked(self, u: float, v: float):
        name = self.active_marker()
        if self.image_path and name:
            self.markerPinned.emit(self.image_path, name, u, v)

    def _on_pixel_hovered(self, u: float, v: float):
        self.coord_label.setText(f"u = {u:.2f} px, v = {v:.2f} px")
