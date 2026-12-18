"""Unified Reference pane modeled on Metashape Pro 2.3.2.

Combines Cameras, Markers (with Control vs Check checkboxes), and Scale Bars tables,
plus the Metashape 2.3.2 mini-toolbar: Import/Export/Convert/Optimize/Update and
View Source / View Errors / View Estimated / View Variance mode toggles.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel, QSplitter,
                               QTableWidget, QTableWidgetItem, QToolBar, QVBoxLayout, QWidget)


def _fmt(v, nd=3):
    return "" if v is None else f"{v:.{nd}f}"


def _make_table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
    t.setSortingEnabled(True)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return t


@dataclass
class CameraRefRow:
    path: str
    name: str
    band: str
    lon: float | None = None
    lat: float | None = None
    alt: float | None = None
    src_x: float | None = None
    src_y: float | None = None
    focal_mm: float | None = None
    datetime: str = ""
    est_xyz: tuple[float, float, float] | None = None
    ypr: tuple[float, float, float] | None = None
    err_m: float | None = None
    quality: float | None = None
    enabled: bool = True
    aligned: bool = False
    source_tag: str = ""  # "MMVII", "Metashape", or ""


@dataclass
class MarkerRefRow:
    set_name: str
    name: str
    x: float
    y: float
    z: float
    sigma: float | None = None
    nd: int = 3
    is_control: bool = True
    projections: int = 0
    error_px: float | None = None


@dataclass
class ScaleBarRefRow:
    label: str
    distance: float
    estimated: float | None = None
    error_mm: float | None = None


VIEW_MODES = ("source", "estimated", "errors", "variance")


class ReferencePane(QWidget):
    """Metashape 2.3.2 Reference dock widget."""

    importReferenceRequested = Signal()
    importPPKRequested = Signal()
    convertCRSRequested = Signal()
    optimizeRequested = Signal()
    imageSelected = Signal(str)
    imageActivated = Signal(str)
    markerSelected = Signal(str)
    markerRoleChanged = Signal(str, bool)  # marker_name, is_control
    filterPhotosByMarkerRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view_mode = "source"
        self._camera_rows: list[CameraRefRow] = []
        self._marker_rows: list[MarkerRefRow] = []
        self._scalebar_rows: list[ScaleBarRefRow] = []
        self._marker_roles: dict[str, bool] = {}  # marker name -> True=Control, False=Check
        self._updating_markers = False

        # Mini-toolbar matching Metashape 2.3.2 Reference dock
        self.toolbar = QToolBar("Reference", self)
        self.toolbar.setMovable(False)
        self.act_import = self._btn("Import GCP…", self.importReferenceRequested.emit)
        self.act_ppk = self._btn("PPK…", self.importPPKRequested.emit)
        self.toolbar.addSeparator()
        self.act_convert = self._btn("Convert CRS", self.convertCRSRequested.emit)
        self.act_optimize = self._btn("Optimize…", self.optimizeRequested.emit)
        self.toolbar.addSeparator()

        self._mode_group = QActionGroup(self)
        self._mode_group.setExclusive(True)
        self.mode_actions: dict[str, QAction] = {}
        for key, label in (("source", "Source"), ("estimated", "Estimated"),
                           ("errors", "Errors"), ("variance", "Variance")):
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(key == "source")
            a.triggered.connect(lambda _checked=False, k=key: self.set_view_mode(k))
            self._mode_group.addAction(a)
            self.toolbar.addAction(a)
            self.mode_actions[key] = a

        # Band filter row (kept compatible with MainWindow.band_filter)
        self.band_filter = QComboBox()
        band_row = QHBoxLayout()
        band_row.setContentsMargins(4, 0, 4, 0)
        band_row.addWidget(QLabel("Show"))
        band_row.addWidget(self.band_filter, 1)

        # Cameras table (exposed as images_table for compatibility)
        self.images_table = _make_table(
            ["Image", "Band", "Enabled", "Quality", "Lon", "Lat", "Alt (m)", "X", "Y", "Focal (mm)", "Time"]
        )
        self.images_table.itemSelectionChanged.connect(self._on_cam_selected)
        self.images_table.cellDoubleClicked.connect(self._on_cam_double_clicked)

        # Markers / GCPs table (exposed as gcp_table for compatibility)
        self.gcp_table = _make_table(["Control", "Set", "Name", "E / Lon", "N / Lat", "Z", "σ", "Proj", "Err (px)"])
        self.gcp_table.itemChanged.connect(self._on_marker_item_changed)
        self.gcp_table.itemSelectionChanged.connect(self._on_marker_selected)
        self.gcp_table.cellDoubleClicked.connect(self._on_marker_double_clicked)

        # Scale Bars table
        self.scalebars_table = _make_table(["Scale Bar", "Distance (m)", "Estimated (m)", "Error (mm)"])

        split = QSplitter(Qt.Orientation.Vertical)
        cam_box = QWidget()
        cl = QVBoxLayout(cam_box)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(2)
        cl.addLayout(band_row)
        cl.addWidget(self.images_table, 1)

        m_box = QWidget()
        ml = QVBoxLayout(m_box)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(2)
        ml.addWidget(QLabel("Markers (checked = Control point, unchecked = Check point; double-click filters Photos)"))
        ml.addWidget(self.gcp_table, 1)

        sb_box = QWidget()
        sbl = QVBoxLayout(sb_box)
        sbl.setContentsMargins(0, 0, 0, 0)
        sbl.setSpacing(2)
        sbl.addWidget(QLabel("Scale Bars"))
        sbl.addWidget(self.scalebars_table, 1)

        split.addWidget(cam_box)
        split.addWidget(m_box)
        split.addWidget(sb_box)
        split.setSizes([320, 200, 90])

        self.summary_label = QLabel("Cameras: 0  |  Control: 0  |  Check: 0")
        self.summary_label.setContentsMargins(4, 2, 4, 2)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addWidget(self.toolbar)
        lay.addWidget(split, 1)
        lay.addWidget(self.summary_label)

    def _btn(self, text: str, slot) -> QAction:
        a = QAction(text, self)
        a.triggered.connect(slot)
        self.toolbar.addAction(a)
        return a

    def marker_is_control(self, name: str) -> bool:
        return self._marker_roles.get(name, True)

    def control_marker_names(self) -> list[str]:
        return [m.name for m in self._marker_rows if self.marker_is_control(m.name)]

    def check_marker_names(self) -> list[str]:
        return [m.name for m in self._marker_rows if not self.marker_is_control(m.name)]

    def set_marker_role(self, name: str, is_control: bool):
        self._marker_roles[name] = bool(is_control)
        self._render_markers()

    def set_view_mode(self, mode: str):
        if mode not in VIEW_MODES:
            return
        self.view_mode = mode
        if mode in self.mode_actions:
            self.mode_actions[mode].setChecked(True)
        self._render_cameras()

    def set_cameras(self, rows: list[CameraRefRow]):
        self._camera_rows = list(rows)
        self._render_cameras()
        self._update_summary()

    def set_markers(self, rows: list[MarkerRefRow]):
        for r in rows:
            if r.name not in self._marker_roles:
                self._marker_roles[r.name] = r.is_control
            else:
                r.is_control = self._marker_roles[r.name]
        self._marker_rows = list(rows)
        self._render_markers()
        self._update_summary()

    def set_scalebars(self, rows: list[ScaleBarRefRow]):
        self._scalebar_rows = list(rows)
        t = self.scalebars_table
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for r, sb in enumerate(rows):
            vals = [sb.label, _fmt(sb.distance, 4), _fmt(sb.estimated, 4),
                    "" if sb.error_mm is None else f"{sb.error_mm:+.2f}"]
            for c, val in enumerate(vals):
                t.setItem(r, c, QTableWidgetItem(val))
        t.setSortingEnabled(True)

    def _render_cameras(self):
        t = self.images_table
        selected_path = self.selected_image_path()
        t.blockSignals(True)
        t.setSortingEnabled(False)
        if self.view_mode == "source":
            headers = ["Image", "Band", "Enabled", "Quality", "Lon", "Lat", "Alt (m)", "X", "Y", "Focal (mm)", "Time"]
        elif self.view_mode == "estimated":
            headers = ["Image", "Band", "Source", "Est X", "Est Y", "Est Z", "Yaw", "Pitch", "Roll"]
        elif self.view_mode == "errors":
            headers = ["Image", "Band", "Aligned", "Δ GPS (m)", "Quality"]
        else:  # variance
            headers = ["Image", "Band", "Aligned", "Source", "Quality", "Focal (mm)"]
        t.setColumnCount(len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.setRowCount(len(self._camera_rows))
        for r, c in enumerate(self._camera_rows):
            if self.view_mode == "source":
                vals = [c.name, c.band, "yes" if c.enabled else "no", _fmt(c.quality),
                        _fmt(c.lon, 7), _fmt(c.lat, 7), _fmt(c.alt),
                        _fmt(c.src_x), _fmt(c.src_y), c.focal_mm, c.datetime]
            elif self.view_mode == "estimated":
                est = c.est_xyz or (None, None, None)
                ypr = c.ypr or (None, None, None)
                vals = [c.name, c.band, c.source_tag or "—", *(_fmt(v) for v in est), *(_fmt(v, 2) for v in ypr)]
            elif self.view_mode == "errors":
                vals = [c.name, c.band, "yes" if c.aligned else "no", _fmt(c.err_m), _fmt(c.quality)]
            else:
                vals = [c.name, c.band, "yes" if c.aligned else "no", c.source_tag or "—",
                        _fmt(c.quality), c.focal_mm]
            for col, val in enumerate(vals):
                item = QTableWidgetItem()
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    item.setData(Qt.ItemDataRole.DisplayRole, val)
                else:
                    item.setText("" if val is None else str(val))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, c.path)
                t.setItem(r, col, item)
        t.setSortingEnabled(True)
        t.blockSignals(False)
        if selected_path:
            self.select_image(selected_path)

    def _render_markers(self):
        t = self.gcp_table
        self._updating_markers = True
        t.setSortingEnabled(False)
        t.setRowCount(len(self._marker_rows))
        for r, m in enumerate(self._marker_rows):
            chk = QTableWidgetItem("Control" if m.is_control else "Check")
            chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            chk.setCheckState(Qt.CheckState.Checked if m.is_control else Qt.CheckState.Unchecked)
            chk.setData(Qt.ItemDataRole.UserRole, m.name)
            t.setItem(r, 0, chk)
            vals = [m.set_name, m.name, _fmt(m.x, m.nd), _fmt(m.y, m.nd), _fmt(m.z),
                    _fmt(m.sigma, 4), str(m.projections) if m.projections else "0", _fmt(m.error_px, 2)]
            for idx, val in enumerate(vals, start=1):
                item = QTableWidgetItem(val)
                item.setData(Qt.ItemDataRole.UserRole, m.name)
                t.setItem(r, idx, item)
        t.setSortingEnabled(True)
        self._updating_markers = False
        self._update_summary()

    def _update_summary(self):
        n_ctrl = sum(1 for m in self._marker_rows if self._marker_roles.get(m.name, m.is_control))
        n_chk = len(self._marker_rows) - n_ctrl
        n_aligned = sum(1 for c in self._camera_rows if c.aligned)
        self.summary_label.setText(
            f"Cameras: {len(self._camera_rows)} ({n_aligned} aligned)  |  "
            f"Control: {n_ctrl}  |  Check: {n_chk}"
        )

    def selected_image_path(self) -> str | None:
        items = self.images_table.selectedItems()
        if not items:
            return None
        first = self.images_table.item(items[0].row(), 0)
        return first.data(Qt.ItemDataRole.UserRole) if first else None

    def select_image(self, path: str | None):
        if not path:
            return
        for r in range(self.images_table.rowCount()):
            it = self.images_table.item(r, 0)
            if it and it.data(Qt.ItemDataRole.UserRole) == path:
                self.images_table.selectRow(r)
                self.images_table.scrollToItem(it)
                return

    def _on_cam_selected(self):
        p = self.selected_image_path()
        if p:
            self.imageSelected.emit(p)

    def _on_cam_double_clicked(self, row: int, _col: int):
        it = self.images_table.item(row, 0)
        if it:
            p = it.data(Qt.ItemDataRole.UserRole)
            if p:
                self.imageActivated.emit(p)

    def _on_marker_item_changed(self, item: QTableWidgetItem):
        if self._updating_markers or item.column() != 0:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        if not name:
            return
        is_ctrl = item.checkState() == Qt.CheckState.Checked
        self._marker_roles[name] = is_ctrl
        self._updating_markers = True
        item.setText("Control" if is_ctrl else "Check")
        self._updating_markers = False
        self._update_summary()
        self.markerRoleChanged.emit(name, is_ctrl)

    def _on_marker_selected(self):
        items = self.gcp_table.selectedItems()
        if not items:
            return
        name = self.gcp_table.item(items[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        if name:
            self.markerSelected.emit(name)

    def _on_marker_double_clicked(self, row: int, _col: int):
        it = self.gcp_table.item(row, 0)
        if it and it.data(Qt.ItemDataRole.UserRole):
            self.filterPhotosByMarkerRequested.emit(it.data(Qt.ItemDataRole.UserRole))
