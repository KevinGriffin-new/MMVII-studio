"""QC tab: accuracy of an ortho and a DEM against surveyed check points (ASPRS 2024, GEOM 3071
week 9). Click each check point in a full-resolution chip of the ortho to measure it; heights
come from the DEM pixel at the surveyed position. The report lists the ASPRS statistics,
blunders, bias, the reporting statements, and the ortho's holes and seamline mismatch."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView,
                               QLabel, QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import gcp as gcpmod
from .. import geodata
from .. import metashape as ms
from .. import qc

COLUMNS = ["Name", "Role", "E", "N", "Z", "Measured E", "Measured N", "DEM Z", "dX", "dY", "dZ"]
NONE = "None"
OTHER = "Other GeoTIFF…"


def _f(v, nd=3):
    return "" if v is None else f"{v:.{nd}f}"


class QCView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.root: Path | None = None
        self.points: list[qc.CheckPoint] = []
        self.products: ms.ProductsResult | None = None
        self.gcps: list[tuple[str, float, float, float]] = []
        self.cm_per_unit, self.units = 100.0, "m"
        self._loading = False

        self.ortho = QComboBox()
        self.dem = QComboBox()
        for c in (self.ortho, self.dem):
            c.currentIndexChanged.connect(self._settings_changed)
            c.activated.connect(lambda _, c=c: self._other_chosen(c))

        def cm_spin(value, tip):
            w = QDoubleSpinBox(minimum=0, maximum=10000, decimals=2, singleStep=0.5, value=value, suffix=" cm")
            w.setToolTip(tip)
            w.valueChanged.connect(self._settings_changed)
            return w

        self.h2 = cm_spin(0.0, "RMSE_H2: horizontal accuracy of the surveyed points, as the surveyor reports it")
        self.v2 = cm_spin(0.0, "RMSE_V2: vertical accuracy of the surveyed points")
        self.target_h = cm_spin(0.0, "Horizontal accuracy class to test (RMSE_H); 0 = none")
        self.target_v = cm_spin(0.0, "Vertical accuracy class to test (RMSE_V, NVA); 0 = none")
        self.offset = QDoubleSpinBox(minimum=-1000, maximum=1000, decimals=3, suffix=" m")
        self.offset.setToolTip("Added to DEM heights, e.g. a geoid undulation when the DEM and survey heights differ")
        self.offset.valueChanged.connect(self._settings_changed)
        self.chip = QDoubleSpinBox(minimum=0.1, maximum=100, decimals=1, value=2.0, suffix=" m")
        self.chip.setToolTip("Half-width of the ortho chip around the surveyed position")
        self.chip.valueChanged.connect(self._draw_chip)

        form = QFormLayout()
        form.addRow("Ortho (horizontal)", self.ortho)
        form.addRow("DEM (vertical)", self.dem)
        form.addRow("Add to DEM heights", self.offset)
        acc = QHBoxLayout()
        for label, w in (("Survey RMSE_H2", self.h2), ("RMSE_V2", self.v2), ("Target RMSE_H", self.target_h),
                         ("RMSE_V", self.target_v)):
            acc.addWidget(QLabel(label))
            acc.addWidget(w)
        acc.addStretch(1)
        form.addRow("Accuracy", acc)

        b_gcps = QPushButton("Use project GCPs")
        b_gcps.clicked.connect(self.use_project_gcps)
        b_load = QPushButton("Load check points…")
        b_load.setToolTip("A text file: name, easting, northing, height in the project CRS")
        b_load.clicked.connect(self.load_points)
        b_dem = QPushButton("Heights from DEM")
        b_dem.clicked.connect(self.measure_heights)
        b_export = QPushButton("Export report…")
        b_export.clicked.connect(self.export)
        buttons = QHBoxLayout()
        for b in (b_gcps, b_load, b_dem, b_export):
            buttons.addWidget(b)
        buttons.addStretch(1)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._draw_chip)

        self.report = QPlainTextEdit(readOnly=True)
        self.report.setFont(QFont("Menlo, Consolas, monospace"))
        self.report.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)

        self.chip_fig = Figure(figsize=(4, 4), layout="constrained")
        self.chip_canvas = FigureCanvasQTAgg(self.chip_fig)
        self.chip_canvas.mpl_connect("button_press_event", self._clicked)
        b_clear = QPushButton("Not visible / clear")
        b_clear.clicked.connect(self.clear_measurement)
        b_next = QPushButton("Next point")
        b_next.clicked.connect(self.next_point)
        chip_bar = QHBoxLayout()
        chip_bar.addWidget(QLabel("Chip ±"))
        chip_bar.addWidget(self.chip)
        chip_bar.addWidget(b_clear)
        chip_bar.addWidget(b_next)
        chip_bar.addStretch(1)
        measure = QWidget()
        ml = QVBoxLayout(measure)
        ml.addWidget(QLabel("Click the centre of the target. Red +: surveyed position; cyan ×: measured."))
        ml.addLayout(chip_bar)
        ml.addWidget(self.chip_canvas, 1)

        self.vec_fig = Figure(figsize=(4, 4), layout="constrained")
        self.vec_canvas = FigureCanvasQTAgg(self.vec_fig)
        self.right = QTabWidget()
        self.right.addTab(measure, "Measure")
        self.right.addTab(self.vec_canvas, "Error vectors")

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.table)
        left.addWidget(self.report)
        left.setSizes([300, 300])
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.right)
        split.setSizes([700, 450])
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addLayout(buttons)
        lay.addWidget(split, 1)
        self._chip_cache: tuple | None = None

    # ---------- context ----------
    def set_context(self, root: Path | None, products: ms.ProductsResult | None,
                    gcps: list[tuple[str, float, float, float]], units: str):
        """gcps: the project's GCPs (name, x, y, z) in the project CRS."""
        new_root = root != self.root
        self.root, self.products, self.gcps = root, products, gcps
        self.units = units
        self.cm_per_unit = {"m": 100.0, "ft": 30.48, "ftUS": 30.48006096}.get(units, 100.0)
        self._loading = True
        cur_o, cur_d = self.ortho.currentData(), self.dem.currentData()
        state = qc.load(root) if root and new_root else {}
        self.ortho.clear()
        self.dem.clear()
        self.ortho.addItem(NONE, None)
        self.dem.addItem(NONE, None)
        for p in products.products if products else []:
            path = p.path(products.out_dir, "tif")
            if path is None or not path.is_file():
                continue
            if p.kind == "ortho":
                self.ortho.addItem(p.name, str(path))
            elif p.kind == "dem":
                self.dem.addItem(p.name, str(path))
        if new_root:
            self.points = qc.points_from_state(state) if root else []
            for w, key in ((self.h2, "rmse_h2"), (self.v2, "rmse_v2"), (self.target_h, "target_h"),
                           (self.target_v, "target_v")):
                w.setValue((state.get(key) or 0.0) * self.cm_per_unit)
            self.offset.setValue(state.get("dem_offset") or 0.0)
            cur_o, cur_d = state.get("ortho"), state.get("dem")
        for combo, cur in ((self.ortho, cur_o), (self.dem, cur_d)):
            if cur and combo.findData(cur) < 0 and Path(cur).is_file():  # a file chosen with Other GeoTIFF…
                combo.addItem(Path(cur).name, cur)
            combo.addItem(OTHER, OTHER)
            k = combo.findData(cur) if cur else -1
            combo.setCurrentIndex(k if k >= 0 else (1 if combo.count() > 2 else 0))  # else the first product
        self._loading = False
        self._chip_cache = None
        self._refresh()

    def _other_chosen(self, combo: QComboBox):
        if combo.currentData() != OTHER:
            return
        start = str(self.root) if self.root else ""
        f, _ = QFileDialog.getOpenFileName(self, "GeoTIFF in the project CRS", start, "GeoTIFF (*.tif *.tiff)")
        if f:
            self.add_file(combo, Path(f))
        else:
            combo.setCurrentIndex(0)

    def add_file(self, combo: QComboBox, path: Path):
        """Offer a GeoTIFF that is not one of the products, and select it."""
        k = combo.findData(str(path))
        if k < 0:
            combo.insertItem(combo.count() - 1, path.name, str(path))
            k = combo.findData(str(path))
        combo.setCurrentIndex(k)

    def _path(self, combo: QComboBox) -> str | None:
        d = combo.currentData()
        return None if d in (None, OTHER) else d

    def _state(self) -> dict:
        return {"points": qc.points_to_state(self.points), "ortho": self._path(self.ortho),
                "dem": self._path(self.dem), "dem_offset": self.offset.value(),
                "rmse_h2": self.h2.value() / self.cm_per_unit, "rmse_v2": self.v2.value() / self.cm_per_unit,
                "target_h": self.target_h.value() / self.cm_per_unit or None,
                "target_v": self.target_v.value() / self.cm_per_unit or None}

    def _save(self):
        if self.root is not None and not self._loading:
            qc.save(self.root, self._state())

    def _settings_changed(self):
        if self._loading:
            return
        self._chip_cache = None
        self._save()
        self._refresh()

    # ---------- points ----------
    def use_project_gcps(self):
        if not self.gcps:
            QMessageBox.information(self, "QC", "The project has no GCPs (Import ▸ Ground control points).")
            return
        self._merge([qc.CheckPoint(n, x, y, z) for n, x, y, z in self.gcps])

    def load_points(self):
        start = str(self.root) if self.root else ""
        f, _ = QFileDialog.getOpenFileName(self, "Check points (name, E, N, H in the project CRS)", start,
                                           "Text (*.csv *.txt *.xyz);;All files (*)")
        if not f:
            return
        text = Path(f).read_text(errors="replace")
        try:
            pts, warnings = gcpmod.parse_points(text, gcpmod.guess_spec(text))
        except ValueError as e:
            QMessageBox.warning(self, "Check points", str(e))
            return
        self._merge([qc.CheckPoint(g.name, g.x, g.y, g.z) for g in pts])
        if warnings:
            QMessageBox.information(self, "Check points", "\n".join(warnings[:20]))

    def _merge(self, new: list[qc.CheckPoint]):
        """Add or update surveyed coordinates by name, keeping roles and measurements."""
        by_name = {p.name: p for p in self.points}
        for p in new:
            if p.name in by_name:
                old = by_name[p.name]
                old.x, old.y, old.z = p.x, p.y, p.z
            else:
                self.points.append(p)
        self._save()
        self._refresh()

    def measure_heights(self):
        path = self._path(self.dem)
        if not path or not self.points:
            QMessageBox.information(self, "QC", "Choose a DEM and add check points first.")
            return
        dem = geodata.read_geotiff(Path(path), geodata.DEM_NODATA)
        qc.dem_heights(self.points, dem, self.offset.value())
        self._save()
        self._refresh()

    def _selected(self) -> qc.CheckPoint | None:
        r = self.table.currentRow()
        return self.points[r] if 0 <= r < len(self.points) else None

    def clear_measurement(self):
        p = self._selected()
        if p:
            p.mx = p.my = None
            self._save()
            self._refresh(keep_row=True)

    def next_point(self):
        r = self.table.currentRow()
        order = list(range(r + 1, len(self.points))) + list(range(0, r + 1))
        nxt = next((k for k in order if self.points[k].role != "Ignore" and self.points[k].mx is None), None)
        if nxt is None:
            nxt = (r + 1) % max(len(self.points), 1)
        self.table.selectRow(nxt)

    def _role_changed(self, row: int, role: str):
        self.points[row].role = role
        self._save()
        self._refresh(keep_row=True)

    # ---------- display ----------
    def _refresh(self, keep_row: bool = False):
        row = self.table.currentRow()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.points))
        for r, p in enumerate(self.points):
            vals = [p.name, None, _f(p.x), _f(p.y), _f(p.z), _f(p.mx), _f(p.my), _f(p.mz), _f(p.dx), _f(p.dy),
                    _f(p.dz)]
            for c, v in enumerate(vals):
                if c == 1:
                    combo = self.table.cellWidget(r, 1)  # reused: replacing it leaves the old one on screen
                    if combo is None:
                        combo = QComboBox()
                        combo.addItems(qc.ROLES)
                        combo.currentTextChanged.connect(lambda role, r=r: self._role_changed(r, role))
                        self.table.setCellWidget(r, 1, combo)
                    combo.blockSignals(True)
                    combo.setCurrentText(p.role)
                    combo.blockSignals(False)
                    continue
                item = QTableWidgetItem(v)
                if c >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)
        if self.points:
            self.table.selectRow(min(row, len(self.points) - 1) if keep_row and row >= 0 else max(row, 0))
        self._report()
        self._draw_vectors()
        self._draw_chip()

    def assessments(self):
        st = self._state()
        kw = dict(rmse_h2=st["rmse_h2"], rmse_v2=st["rmse_v2"], target_h=st["target_h"], target_v=st["target_v"])
        return qc.assess(self.points, "Check", **kw), qc.assess(self.points, "Control", **kw)

    def _ortho_product(self) -> ms.Product | None:
        if not self.products:
            return None
        path = self._path(self.ortho)
        return next((p for p in self.products.products
                     if p.kind == "ortho" and str(p.path(self.products.out_dir, "tif")) == path), None)

    def _ortho_lines(self, check: qc.Assessment) -> list[str]:
        p = self._ortho_product()
        if p is None:
            return []
        lines = [f"Ortho QC: {p.name}"]
        prev = p.path(self.products.out_dir, "preview")
        if prev and prev.is_file():
            r = geodata.read_geotiff(prev)
            valid = np.isfinite(r.data[:, :, 0])
            n, px = qc.nodata_holes(valid)
            area = px * r.resolution * r.resolution_y
            lines.append(f"  NoData holes inside the coverage: {n} ({area:.1f} {self.units}² at preview resolution)")
        sm = p.info.get("seam_mismatch")
        if sm and sm.get("points"):
            limit = 2 * check.rmse_h if check.rmse_h else (2 * check.target_h if check.target_h else None)
            verdict = ""
            if limit:
                verdict = f" — {'within' if sm['p95'] <= limit else 'OVER'} 2 × RMSE_H = {limit:.3f}"
            lines.append(f"  Seamline mismatch at {sm['points']} points: median {sm['median']:.3f}, 95 % "
                         f"{sm['p95']:.3f}, max {sm['max']:.3f} {self.units}{verdict}")
        elif p.files.get("source"):
            lines.append("  Seamline mismatch: not measured (orthorectify again to measure it)")
        else:
            lines.append("  Seamline mismatch: not available for Metashape's orthomosaic")
        return lines

    def _report(self):
        check, control = self.assessments()
        extra = self._ortho_lines(check)
        req = qc.requirements(check.target_h, check.target_v, with_elevation=self._path(self.dem) is not None)
        if req:
            extra += ["", "What the standard asks of the inputs for these targets (7.9, 7.10, 7.13):"] + \
                     [f"  {r}" for r in req]
        if not self.points:
            self.report.setPlainText("Add check points: Use project GCPs, or Load check points… Then click each one "
                                     "in the ortho chip, and take heights from the DEM.")
            return
        self.report.setPlainText(qc.report_text(self.ortho.currentText(), self.dem.currentText(), check, control,
                                                extra, self.units, self.cm_per_unit))

    def _draw_vectors(self):
        self.vec_fig.clear()
        ax = self.vec_fig.add_subplot()
        pts = [p for p in self.points if p.role != "Ignore"]
        h = [p for p in pts if p.dx is not None and p.dy is not None]
        if pts:
            ax.scatter([p.x for p in pts], [p.y for p in pts], s=12, c="0.6", zorder=1)
        if h:
            dz = [p.dz if p.dz is not None else 0.0 for p in h]
            lim = max(max(abs(v) for v in dz), 1e-9)
            span = max(max(p.x for p in pts) - min(p.x for p in pts), max(p.y for p in pts) - min(p.y for p in pts), 1)
            sizes = [math.hypot(p.dx, p.dy) for p in h]
            big = max(sizes)
            scale = 0.12 * span / (float(np.percentile(sizes, 90)) or 1)  # a blunder may run off the plot
            q = ax.quiver([p.x for p in h], [p.y for p in h], [p.dx * scale for p in h], [p.dy * scale for p in h],
                          dz, cmap="coolwarm", clim=(-lim, lim), angles="xy", scale_units="xy", scale=1, zorder=2)
            self.vec_fig.colorbar(q, ax=ax, label=f"dZ ({self.units})", shrink=0.8)
            ax.set_title(f"Horizontal errors, arrows × {scale:.0f} (largest {big:.3f} {self.units})", fontsize=9)
            for p in h:
                ax.annotate(p.name, (p.x, p.y), fontsize=7, xytext=(3, 3), textcoords="offset points",
                            color="tab:red" if p.role == "Control" else "black")
        else:
            ax.set_title("No horizontal measurements yet", fontsize=9)
        ax.set_aspect("equal")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=7)
        self.vec_canvas.draw_idle()

    def _draw_chip(self):
        self.chip_fig.clear()
        ax = self.chip_fig.add_subplot()
        p, path = self._selected(), self._path(self.ortho)
        if p is None or not path:
            ax.set_title("Choose an ortho and a check point", fontsize=9)
            ax.set_axis_off()
            self.chip_canvas.draw_idle()
            return
        hw = self.chip.value()
        key = (path, p.name, p.x, p.y, hw)
        if self._chip_cache is None or self._chip_cache[0] != key:
            try:
                r = geodata.read_window(Path(path), p.x - hw, p.x + hw, p.y - hw, p.y + hw)
            except Exception as e:
                ax.set_title(f"Cannot read the ortho: {e}", fontsize=8)
                self.chip_canvas.draw_idle()
                return
            self._chip_cache = (key, r)
        r = self._chip_cache[1]
        if r is None:
            ax.set_title(f"{p.name} is outside the ortho", fontsize=9)
        else:
            n = r.data.shape[2]
            img = geodata.composite(r, (0, 1, 2)) if n >= 3 else geodata.stretch(r.data[:, :, 0])
            ax.imshow(img, extent=r.extent, origin="upper", interpolation="nearest", cmap="gray")
            ax.set_title(f"{p.name} ({p.role}) — {r.resolution * 100:.1f} cm pixels", fontsize=9)
        ax.plot([p.x], [p.y], "r+", ms=18, mew=1.2)
        if p.mx is not None:
            ax.plot([p.mx], [p.my], "cx", ms=12, mew=1.5)
        ax.set_xlim(p.x - hw, p.x + hw)
        ax.set_ylim(p.y - hw, p.y + hw)
        ax.set_aspect("equal")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(labelsize=7)
        self.chip_canvas.draw_idle()

    def _clicked(self, event):
        p = self._selected()
        if p is None or event.inaxes is None or event.xdata is None or event.button != 1:
            return
        if self.chip_canvas.toolbar is not None and self.chip_canvas.toolbar.mode:
            return
        p.mx, p.my = float(event.xdata), float(event.ydata)
        self._save()
        self._refresh(keep_row=True)

    # ---------- export ----------
    def export(self):
        if self.root is None or not self.points:
            return
        out = self.root / qc.QC_DIR
        out.mkdir(exist_ok=True)
        f, _ = QFileDialog.getSaveFileName(self, "Accuracy report", str(out / "accuracy_report.txt"), "Text (*.txt)")
        if not f:
            return
        f = Path(f)
        f.write_text(self.report.toPlainText() + "\n")
        qc.write_residuals(f.with_name(f.stem + "_residuals.csv"), self.points)
        self.vec_fig.savefig(f.with_name(f.stem + "_vectors.png"), dpi=150)
        QMessageBox.information(self, "QC", f"Wrote {f.name}, {f.stem}_residuals.csv and {f.stem}_vectors.png "
                                            f"in {f.parent}")
