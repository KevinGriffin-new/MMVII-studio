"""Photos thumbnail dock modeled on Metashape Pro 2.3.2's Photos pane."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QListView, QListWidget, QListWidgetItem,
                               QToolBar, QVBoxLayout, QWidget)

THUMB_SIZE = QSize(96, 72)


def _load_thumbnail(path: Path) -> QPixmap:
    """Fast downscaled preview pixmap (supports 8-bit & 16-bit TIFF via PIL fallback)."""
    if not path.is_file():
        return QPixmap()
    img = QImage(str(path))
    if not img.isNull():
        return QPixmap.fromImage(
            img.scaled(THUMB_SIZE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
        )
    try:
        import numpy as np
        from PIL import Image
        with Image.open(path) as pim:
            pim.thumbnail((THUMB_SIZE.width(), THUMB_SIZE.height()))
            arr = np.asarray(pim)
        if arr.ndim == 2:
            if arr.dtype != np.uint8:
                lo, hi = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
                span = max(hi - lo, 1e-6)
                arr = np.clip((arr.astype(np.float32) - lo) / span * 255.0, 0, 255).astype(np.uint8)
            h, w = arr.shape
            qimg = QImage(arr.tobytes(), w, h, w, QImage.Format.Format_Grayscale8)
        else:
            arr = arr[:, :, :3]
            if arr.dtype != np.uint8:
                lo, hi = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
                span = max(hi - lo, 1e-6)
                arr = np.clip((arr.astype(np.float32) - lo) / span * 255.0, 0, 255).astype(np.uint8)
            h, w, _ = arr.shape
            qimg = QImage(arr.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)
    except Exception:
        return QPixmap()


class PhotosPane(QWidget):
    """Bottom-dock thumbnail filmstrip/grid with marker filtering and badges."""

    imageSelected = Signal(str)
    imageActivated = Signal(str)
    resetFilterRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._root: Path | None = None
        self._all_items: list[dict] = []
        self._filter_paths: set[str] | None = None
        self._filter_label: str = ""
        self._thumb_cache: dict[str, QIcon] = {}
        self._thumb_mode = True

        self.toolbar = QToolBar("Photos", self)
        self.toolbar.setMovable(False)
        self.act_reset_filter = self._btn("Reset Filter", self.clear_filter)
        self.act_reset_filter.setEnabled(False)
        self.toolbar.addSeparator()
        self.act_toggle_view = self._btn("List / Icons", self.toggle_view_mode)

        self.filter_label = QLabel("All photos (0)")
        self.filter_label.setContentsMargins(6, 0, 6, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(self.toolbar)
        bar.addWidget(self.filter_label, 1)

        self.list = QListWidget(self)
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setIconSize(THUMB_SIZE)
        self.list.setGridSize(QSize(116, 102))
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setUniformItemSizes(True)
        self.list.itemClicked.connect(self._on_clicked)
        self.list.itemDoubleClicked.connect(self._on_double_clicked)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addLayout(bar)
        lay.addWidget(self.list, 1)

    def _btn(self, text: str, slot) -> QAction:
        a = QAction(text, self)
        a.triggered.connect(slot)
        self.toolbar.addAction(a)
        return a

    def toggle_view_mode(self):
        self._thumb_mode = not self._thumb_mode
        if self._thumb_mode:
            self.list.setViewMode(QListView.ViewMode.IconMode)
            self.list.setGridSize(QSize(116, 102))
        else:
            self.list.setViewMode(QListView.ViewMode.ListMode)
            self.list.setGridSize(QSize())

    def set_photos(self, root: Path | None, items: list[dict]):
        """items: list of dicts with keys path, band, aligned (bool), markers (int)."""
        if root != self._root:
            self._thumb_cache.clear()
        self._root = root
        self._all_items = list(items)
        self._rebuild()

    def set_filter(self, paths: set[str] | None, label: str = ""):
        self._filter_paths = set(paths) if paths is not None else None
        self._filter_label = label
        self.act_reset_filter.setEnabled(self._filter_paths is not None)
        self._rebuild()

    def clear_filter(self):
        self._filter_paths = None
        self._filter_label = ""
        self.act_reset_filter.setEnabled(False)
        self._rebuild()
        self.resetFilterRequested.emit()

    def visible_paths(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def select_image(self, path: str | None):
        if not path:
            return
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == path:
                self.list.setCurrentItem(it)
                self.list.scrollToItem(it)
                return

    def _rebuild(self):
        selected = self.list.currentItem().data(Qt.ItemDataRole.UserRole) if self.list.currentItem() else None
        self.list.clear()
        shown = [
            it for it in self._all_items
            if self._filter_paths is None or it["path"] in self._filter_paths
        ]
        # Avoid decoding hundreds of thumbnails synchronously on huge sets; cap eager icons at 80
        eager_thumbs = len(shown) <= 80
        for it in shown:
            path_str = it["path"]
            name = Path(path_str).name
            badges = []
            if it.get("aligned"):
                badges.append("✓")
            if it.get("markers"):
                badges.append(f"⚑{it['markers']}")
            caption = f"{name}\n{' '.join(badges)}" if badges else name
            item = QListWidgetItem(caption)
            item.setData(Qt.ItemDataRole.UserRole, path_str)
            item.setToolTip(f"{path_str} ({it.get('band') or 'RGB'})")
            if eager_thumbs and self._root is not None:
                if path_str not in self._thumb_cache:
                    full = Path(path_str) if Path(path_str).is_absolute() else self._root / path_str
                    pm = _load_thumbnail(full)
                    self._thumb_cache[path_str] = QIcon(pm) if not pm.isNull() else QIcon()
                if not self._thumb_cache[path_str].isNull():
                    item.setIcon(self._thumb_cache[path_str])
            self.list.addItem(item)
        if self._filter_paths is not None:
            self.filter_label.setText(f"Filter ({self._filter_label}): {len(shown)} / {len(self._all_items)} photos")
        else:
            self.filter_label.setText(f"All photos ({len(shown)})")
        if selected:
            self.select_image(selected)

    def _on_clicked(self, item: QListWidgetItem):
        p = item.data(Qt.ItemDataRole.UserRole)
        if p:
            self.imageSelected.emit(p)

    def _on_double_clicked(self, item: QListWidgetItem):
        p = item.data(Qt.ItemDataRole.UserRole)
        if p:
            self.imageActivated.emit(p)
