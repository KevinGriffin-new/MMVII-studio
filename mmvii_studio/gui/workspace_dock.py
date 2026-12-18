"""Workspace dock: Metashape 2.3.2 chunk tree (Cameras, Markers, Scale Bars, Orientations, Products)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget


class WorkspacePane(QWidget):
    """Hierarchical chunk & asset browser modeled on Metashape's Workspace pane."""

    addChunkRequested = Signal()
    addPhotosRequested = Signal()
    addMarkerRequested = Signal()
    addScaleBarRequested = Signal()
    imageSelected = Signal(str)
    imageActivated = Signal(str)
    markerSelected = Signal(str)
    mmviiOriActivated = Signal(object)  # Path
    productActivated = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.toolbar = QToolBar("Workspace", self)
        self.toolbar.setMovable(False)
        self.act_add_chunk = self._btn("Add Chunk", self.addChunkRequested.emit)
        self.act_add_photos = self._btn("Add Photos…", self.addPhotosRequested.emit)
        self.act_add_marker = self._btn("Add Marker", self.addMarkerRequested.emit)
        self.act_add_scalebar = self._btn("Add Scale Bar", self.addScaleBarRequested.emit)
        self.toolbar.addSeparator()
        self.act_enable = self._btn("Enable", lambda: self._set_selected_enabled(True))
        self.act_disable = self._btn("Disable", lambda: self._set_selected_enabled(False))

        self.tree = QTreeWidget(self)
        self.tree.setHeaderHidden(True)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.itemDoubleClicked.connect(self._double_clicked)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.tree, 1)

        self._chunks: list[str] = ["Chunk 1"]
        self._active_chunk = 0

    def _btn(self, text: str, slot) -> QAction:
        a = QAction(text, self)
        a.triggered.connect(slot)
        self.toolbar.addAction(a)
        return a

    def add_chunk(self, name: str | None = None):
        self._chunks.append(name or f"Chunk {len(self._chunks) + 1}")
        self._active_chunk = len(self._chunks) - 1

    def _set_selected_enabled(self, on: bool):
        for it in self.tree.selectedItems():
            if it.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                it.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def set_data(
        self,
        project_name: str,
        *,
        images: list,
        aligned_keys: set[str],
        markers: list[tuple[str, bool, int]],  # (name, is_control, n_projections)
        scalebars: list[tuple[str, float]],
        mmvii_oris: list[Path],
        active_mmvii_ori: Path | None,
        products: list,
        georeferenced: bool = False,
    ):
        self.tree.clear()
        if not project_name:
            return
        root = QTreeWidgetItem([project_name])
        bold = QFont()
        bold.setBold(True)
        root.setFont(0, bold)
        self.tree.addTopLevelItem(root)

        tag = " [R]" if georeferenced else ""
        chunk_label = f"{self._chunks[self._active_chunk]}{tag} ({len(images)} cameras)"
        chunk = QTreeWidgetItem([chunk_label])
        chunk.setFont(0, bold)
        root.addChild(chunk)

        # Cameras grouped by band
        n_aligned = sum(1 for im in images if Path(im.path).name in aligned_keys or im.path in aligned_keys)
        cams_node = QTreeWidgetItem([f"Cameras ({n_aligned}/{len(images)} aligned)"])
        chunk.addChild(cams_node)
        by_band: dict[str, list] = {}
        for im in images:
            by_band.setdefault(im.band or "RGB", []).append(im)
        for band, group in by_band.items():
            parent = cams_node
            if len(by_band) > 1:
                parent = QTreeWidgetItem([f"{band} ({len(group)})"])
                cams_node.addChild(parent)
            for im in group:
                key = Path(im.path).name
                badge = " ✓" if (key in aligned_keys or im.path in aligned_keys) else ""
                item = QTreeWidgetItem([f"{key}{badge}"])
                item.setData(0, Qt.ItemDataRole.UserRole, ("image", im.path))
                parent.addChild(item)

        # Markers
        m_node = QTreeWidgetItem([f"Markers ({len(markers)})"])
        chunk.addChild(m_node)
        for name, is_ctrl, n_proj in markers:
            role = "Control" if is_ctrl else "Check"
            proj_txt = f", {n_proj} proj" if n_proj else ""
            item = QTreeWidgetItem([f"{name} [{role}{proj_txt}]"])
            item.setData(0, Qt.ItemDataRole.UserRole, ("marker", name))
            m_node.addChild(item)

        # Scale Bars
        if scalebars:
            sb_node = QTreeWidgetItem([f"Scale Bars ({len(scalebars)})"])
            chunk.addChild(sb_node)
            for label, dist in scalebars:
                sb_node.addChild(QTreeWidgetItem([f"{label} ({dist:.4f} m)"]))

        # MMVII Orientations
        ori_node = QTreeWidgetItem([f"MMVII Orientations ({len(mmvii_oris)})"])
        chunk.addChild(ori_node)
        for ori_path in mmvii_oris:
            is_active = active_mmvii_ori is not None and ori_path.resolve() == active_mmvii_ori.resolve()
            item = QTreeWidgetItem([f"{ori_path.name}{' (active)' if is_active else ''}"])
            if is_active:
                item.setFont(0, bold)
            item.setData(0, Qt.ItemDataRole.UserRole, ("mmvii_ori", ori_path))
            ori_node.addChild(item)

        # Products (DEMs & Orthomosaics)
        if products:
            prod_node = QTreeWidgetItem([f"Products ({len(products)})"])
            chunk.addChild(prod_node)
            for p in products:
                item = QTreeWidgetItem([f"{p.name} ({p.kind})"])
                item.setData(0, Qt.ItemDataRole.UserRole, ("product", p.name))
                prod_node.addChild(item)

        # Extra empty user-added chunks
        for idx, cname in enumerate(self._chunks):
            if idx != self._active_chunk:
                root.addChild(QTreeWidgetItem([f"{cname} (0 cameras)"]))

        root.setExpanded(True)
        chunk.setExpanded(True)
        ori_node.setExpanded(bool(mmvii_oris))
        m_node.setExpanded(bool(markers))

    def _clicked(self, item: QTreeWidgetItem, _col: int):
        payload = item.data(0, Qt.ItemDataRole.UserRole)
        if not payload:
            return
        kind, val = payload
        if kind == "image":
            self.imageSelected.emit(val)
        elif kind == "marker":
            self.markerSelected.emit(val)

    def _double_clicked(self, item: QTreeWidgetItem, _col: int):
        payload = item.data(0, Qt.ItemDataRole.UserRole)
        if not payload:
            return
        kind, val = payload
        if kind == "image":
            self.imageActivated.emit(val)
        elif kind == "mmvii_ori":
            self.mmviiOriActivated.emit(val)
        elif kind == "product":
            self.productActivated.emit(val)
