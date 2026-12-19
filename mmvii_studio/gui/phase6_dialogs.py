"""Phase 6 Metashape-style GUI dialogs:
  - BuildMeshDialog       (Workflow -> Build Model (Mesh & Texture)...)
  - ShapesMeasureDialog   (Tools -> Shapes, Elevation Profile & Stockpile Volume...)
  - BatchProcessDialog    (Workflow -> Batch Process...)
  - GenerateReportDialog  (File -> Export -> Generate Report (PDF)...)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
                               QPushButton, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from .. import batch as batchmod
from .. import dense as densemod
from .. import mesh as meshmod
from .. import report as reportmod
from .. import shapes as shapesmod


# ---------------- 1. Build Model (Mesh & Texture) ----------------

class BuildMeshDialog(QDialog):
    """Configure OpenMVS ReconstructMesh/TextureMesh or Native 2.5D DEM Heightfield Mesh."""

    def __init__(
        self,
        project_root: Path,
        dems: Sequence[tuple[str, Path]],
        orthos: Sequence[tuple[str, Path]] = (),
        has_region: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Build Model (Mesh & Texture)")
        self.resize(620, 440)
        self.project_root = Path(project_root)

        self.providers = meshmod.available_mesh_providers()
        self.provider_combo = QComboBox()
        for p in self.providers:
            tag = "" if p.available else " [not found on PATH]"
            self.provider_combo.addItem(f"{p.label}{tag}", p.id)
        # Default to native 2.5D DEM heightfield if OpenMVS is unavailable
        if not self.providers[0].available:
            self.provider_combo.setCurrentIndex(1)

        self.dem_combo = QComboBox()
        for lbl, path in dems:
            self.dem_combo.addItem(f"{lbl} ({path.name})", str(path))
        self.dem_edit = QLineEdit(str(dems[0][1]) if dems else "")
        self.dem_combo.currentIndexChanged.connect(lambda: self.dem_edit.setText(str(self.dem_combo.currentData() or "")))
        btn_dem = QPushButton("Browse…")
        btn_dem.clicked.connect(lambda: self._browse_into(self.dem_edit, "GeoTIFF (*.tif *.tiff);;All files (*)"))
        dem_row = QHBoxLayout()
        dem_row.addWidget(self.dem_edit, 1)
        dem_row.addWidget(btn_dem)

        self.ortho_combo = QComboBox()
        self.ortho_combo.addItem("(None — untextured geometry)", "")
        for lbl, path in orthos:
            self.ortho_combo.addItem(f"{lbl} ({path.name})", str(path))

        self.spin_stride = QSpinBox(minimum=1, maximum=32, value=2)
        self.mvs_edit = QLineEdit(str(self.project_root / "Studio-Dense" / "openmvs" / "scene_dense.mvs"))
        self.spin_decimate = QDoubleSpinBox(minimum=0.05, maximum=1.0, decimals=2, singleStep=0.1, value=0.5)
        self.cb_refine = QCheckBox("Run OpenMVS RefineMesh")
        self.cb_texture = QCheckBox("Run OpenMVS TextureMesh")
        self.cb_texture.setChecked(True)
        self.cb_region = QCheckBox("Clip to active 3D Region Box")
        self.cb_region.setChecked(has_region)
        self.cb_region.setEnabled(has_region)

        self.out_edit = QLineEdit(str(self.project_root / densemod.STUDIO_PRODUCTS_DIR / "surface_mesh.obj"))

        form = QFormLayout()
        form.addRow("Mesh provider:", self.provider_combo)
        if dems:
            form.addRow("Project DEM:", self.dem_combo)
        form.addRow("DEM GeoTIFF:", dem_row)
        form.addRow("UV Texture (Ortho):", self.ortho_combo)
        form.addRow("Heightfield stride (px):", self.spin_stride)
        form.addRow("OpenMVS dense .mvs:", self.mvs_edit)
        form.addRow("OpenMVS decimate:", self.spin_decimate)
        form.addRow(self.cb_refine)
        form.addRow(self.cb_texture)
        form.addRow(self.cb_region)
        form.addRow("Output mesh (.obj):", self.out_edit)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(85)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Build Mesh")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("Command / plan preview:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        for w in (self.provider_combo, self.spin_stride, self.spin_decimate, self.cb_refine, self.cb_texture):
            if hasattr(w, "currentIndexChanged"):
                w.currentIndexChanged.connect(self._update_preview)
            elif hasattr(w, "valueChanged"):
                w.valueChanged.connect(self._update_preview)
            elif hasattr(w, "toggled"):
                w.toggled.connect(self._update_preview)
        self._update_preview()

    def _browse_into(self, edit: QLineEdit, filt: str):
        p, _ = QFileDialog.getOpenFileName(self, "Select file", str(self.project_root), filt)
        if p:
            edit.setText(p)

    def provider_id(self) -> str:
        return str(self.provider_combo.currentData())

    def _update_preview(self):
        is_mvs = self.provider_id() == "openmvs_mesh"
        self.mvs_edit.setEnabled(is_mvs)
        self.spin_decimate.setEnabled(is_mvs)
        self.cb_refine.setEnabled(is_mvs)
        self.cb_texture.setEnabled(is_mvs)
        self.dem_edit.setEnabled(not is_mvs)
        self.spin_stride.setEnabled(not is_mvs)
        self.ortho_combo.setEnabled(not is_mvs)

        if is_mvs:
            cmds = meshmod.build_openmvs_mesh_commands(
                Path(self.mvs_edit.text().strip() or "scene_dense.mvs"),
                Path(self.out_edit.text().strip() or "Studio-Products").parent,
                decimate=self.spin_decimate.value(),
                refine=self.cb_refine.isChecked(),
                texture=self.cb_texture.isChecked(),
            )
            self.preview.setPlainText("\n".join(" ".join(c) for c in cmds))
        else:
            tex = self.ortho_combo.currentData() or "(none)"
            self.preview.setPlainText(
                f"# Native 2.5D triangulation: DEM={self.dem_edit.text().strip() or '(choose DEM)'} "
                f"stride={self.spin_stride.value()} texture={tex} -> {self.out_edit.text().strip()}"
            )


# ---------------- 2. Shapes, Elevation Profile & Stockpile Volume ----------------

class ShapesMeasureDialog(QDialog):
    """Manage 2D/3D shapes (GeoJSON/DXF), plot Elevation Profiles, and compute Stockpile Volumes."""

    def __init__(
        self,
        project_root: Path,
        store: shapesmod.ShapeStore,
        dems: Sequence[tuple[str, Path]],
        epsg: int | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Shapes, Elevation Profile & Stockpile Volume")
        self.resize(840, 560)
        self.project_root = Path(project_root)
        self.store = store
        self.epsg = epsg
        self.last_volume: tuple[str, shapesmod.VolumeReport] | None = None
        self.last_profile: tuple[str, shapesmod.ElevationProfile] | None = None

        # Left side: Shape list + import/export + quick add
        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._on_select)

        self.name_edit = QLineEdit("Stockpile 1")
        self.kind_combo = QComboBox()
        self.kind_combo.addItems(["polygon", "polyline", "point"])
        self.coords_edit = QPlainTextEdit()
        self.coords_edit.setPlaceholderText("One vertex per line: x, y [, z]\nExample:\n0, 0\n10, 0\n10, 10\n0, 10")
        self.coords_edit.setMaximumHeight(95)

        btn_add = QPushButton("Add Shape")
        btn_add.clicked.connect(self._add_shape)
        btn_del = QPushButton("Delete Selected")
        btn_del.clicked.connect(self._delete_shape)
        btn_imp = QPushButton("Import GeoJSON…")
        btn_imp.clicked.connect(self._import_geojson)
        btn_exp_gj = QPushButton("Export GeoJSON…")
        btn_exp_gj.clicked.connect(self._export_geojson)
        btn_exp_dxf = QPushButton("Export DXF…")
        btn_exp_dxf.clicked.connect(self._export_dxf)

        left_box = QWidget()
        ll = QVBoxLayout(left_box)
        ll.addWidget(QLabel("Project Shapes (Studio-Shapes/shapes.json):"))
        ll.addWidget(self.list_widget, 1)
        add_form = QFormLayout()
        add_form.addRow("Name:", self.name_edit)
        add_form.addRow("Kind:", self.kind_combo)
        add_form.addRow("Vertices:", self.coords_edit)
        ll.addLayout(add_form)
        r1 = QHBoxLayout()
        r1.addWidget(btn_add)
        r1.addWidget(btn_del)
        ll.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(btn_imp)
        r2.addWidget(btn_exp_gj)
        r2.addWidget(btn_exp_dxf)
        ll.addLayout(r2)

        # Right side: DEM selector + Volume & Elevation Profile tabs
        self.dem_combo = QComboBox()
        for lbl, path in dems:
            self.dem_combo.addItem(f"{lbl} ({path.name})", str(path))
        self.dem_edit = QLineEdit(str(dems[0][1]) if dems else "")
        self.dem_combo.currentIndexChanged.connect(lambda: self.dem_edit.setText(str(self.dem_combo.currentData() or "")))

        self.base_combo = QComboBox()
        self.base_combo.addItem("Best-Fit Boundary Plane", "best_fit_plane")
        self.base_combo.addItem("Mean Boundary Level", "mean_boundary")
        self.base_combo.addItem("Custom Level", "custom_level")
        self.spin_custom_z = QDoubleSpinBox(minimum=-10000.0, maximum=100000.0, decimals=3, value=0.0, suffix=" m")
        self.spin_custom_z.setEnabled(False)
        self.base_combo.currentIndexChanged.connect(
            lambda: self.spin_custom_z.setEnabled(self.base_combo.currentData() == "custom_level")
        )

        btn_vol = QPushButton("Compute Stockpile Volume")
        btn_vol.clicked.connect(self._compute_volume)
        btn_prof = QPushButton("Sample Elevation Profile")
        btn_prof.clicked.connect(self._compute_profile)
        btn_csv = QPushButton("Export Profile CSV…")
        btn_csv.clicked.connect(self._export_profile_csv)

        self.result_text = QPlainTextEdit()
        self.result_text.setReadOnly(True)

        # Matplotlib profile plot
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(4.5, 2.4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)

        right_box = QWidget()
        rl = QVBoxLayout(right_box)
        dform = QFormLayout()
        if dems:
            dform.addRow("Project DEM:", self.dem_combo)
        dform.addRow("DEM GeoTIFF:", self.dem_edit)
        dform.addRow("Volume base plane:", self.base_combo)
        dform.addRow("Custom base Z:", self.spin_custom_z)
        rl.addLayout(dform)
        mr = QHBoxLayout()
        mr.addWidget(btn_vol)
        mr.addWidget(btn_prof)
        mr.addWidget(btn_csv)
        rl.addLayout(mr)
        rl.addWidget(self.result_text, 1)
        rl.addWidget(self.canvas, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left_box)
        split.addWidget(right_box)
        split.setSizes([340, 480])

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.accept)

        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addWidget(bb)
        self._refresh_list()

    def _refresh_list(self):
        self.list_widget.clear()
        for s in self.store.shapes:
            item = QListWidgetItem(f"{s.name} [{s.kind}, {len(s.coords)} pts]")
            item.setData(Qt.ItemDataRole.UserRole, s.id)
            self.list_widget.addItem(item)

    def _selected_shape(self) -> shapesmod.Shape | None:
        item = self.list_widget.currentItem()
        if item is None:
            return None
        return self.store.get(str(item.data(Qt.ItemDataRole.UserRole)))

    def _on_select(self, _row: int):
        sh = self._selected_shape()
        if sh is None:
            return
        self.name_edit.setText(sh.name)
        self.kind_combo.setCurrentText(sh.kind)
        lines = [
            f"{p[0]}, {p[1]}" if p[2] is None else f"{p[0]}, {p[1]}, {p[2]}"
            for p in sh.coords
        ]
        self.coords_edit.setPlainText("\n".join(lines))

    def _add_shape(self):
        pts: list[tuple[float, ...]] = []
        for raw in self.coords_edit.toPlainText().splitlines():
            line = raw.strip()
            if not line:
                continue
            toks = [t.strip() for t in line.replace(";", ",").split(",") if t.strip()]
            if len(toks) < 2:
                toks = line.split()
            if len(toks) >= 2:
                pts.append(tuple(float(v) for v in toks[:3]))
        kind = self.kind_combo.currentText()
        min_pts = {"point": 1, "polyline": 2, "polygon": 3}[kind]
        if len(pts) < min_pts:
            QMessageBox.information(self, "Add Shape", f"A {kind} requires at least {min_pts} vertices.")
            return
        self.store.add(self.name_edit.text().strip(), kind, pts)
        self.store.save()
        self._refresh_list()
        self.list_widget.setCurrentRow(self.list_widget.count() - 1)

    def _delete_shape(self):
        sh = self._selected_shape()
        if sh is None:
            return
        self.store.remove(sh.id)
        self.store.save()
        self._refresh_list()

    def _import_geojson(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import GeoJSON Shapes", str(self.project_root), "GeoJSON (*.geojson *.json)")
        if not p:
            return
        try:
            self.store.import_geojson(Path(p))
            self.store.save()
            self._refresh_list()
        except Exception as e:
            QMessageBox.critical(self, "Import GeoJSON", str(e))

    def _export_geojson(self):
        p, _ = QFileDialog.getSaveFileName(self, "Export GeoJSON Shapes", str(self.project_root / "shapes.geojson"), "GeoJSON (*.geojson)")
        if p:
            self.store.export_geojson(Path(p), epsg=self.epsg)

    def _export_dxf(self):
        p, _ = QFileDialog.getSaveFileName(self, "Export DXF Shapes", str(self.project_root / "shapes.dxf"), "AutoCAD DXF (*.dxf)")
        if p:
            self.store.export_dxf(Path(p))

    def _compute_volume(self):
        sh = self._selected_shape()
        dem_p = Path(self.dem_edit.text().strip())
        if sh is None or sh.kind != "polygon":
            QMessageBox.information(self, "Stockpile Volume", "Select a polygon shape first.")
            return
        if not dem_p.is_file():
            QMessageBox.information(self, "Stockpile Volume", "Choose an existing DEM GeoTIFF.")
            return
        try:
            vr = shapesmod.compute_stockpile_volume(
                dem_p, sh.xy,
                base_mode=str(self.base_combo.currentData()),
                custom_level=self.spin_custom_z.value(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Stockpile Volume", str(e))
            return
        self.last_volume = (sh.name, vr)
        self.result_text.setPlainText(
            f"Stockpile Volume — {sh.name} ({vr.base_mode})\n"
            f"  Cut (above base):  {vr.cut_volume:,.3f} m³\n"
            f"  Fill (below base): {vr.fill_volume:,.3f} m³\n"
            f"  Net volume:        {vr.net_volume:+,.3f} m³\n"
            f"  Planar area (2D):  {vr.area_2d:,.3f} m²\n"
            f"  Surface area (3D): {vr.area_3d:,.3f} m²\n"
            f"  Perimeter:         {vr.perimeter:,.3f} m\n"
            f"  Elevation range:   {vr.min_z:.3f} .. {vr.max_z:.3f} m (mean {vr.mean_z:.3f} m)\n"
            f"  DEM pixels:        {vr.pixel_count:,} @ {vr.pixel_resolution:.4g} m/px"
        )

    def _compute_profile(self):
        sh = self._selected_shape()
        dem_p = Path(self.dem_edit.text().strip())
        if sh is None or sh.kind not in ("polyline", "polygon"):
            QMessageBox.information(self, "Elevation Profile", "Select a polyline or polygon shape first.")
            return
        if not dem_p.is_file():
            QMessageBox.information(self, "Elevation Profile", "Choose an existing DEM GeoTIFF.")
            return
        coords = sh.xy + ([sh.xy[0]] if sh.kind == "polygon" else [])
        try:
            pr = shapesmod.sample_elevation_profile(dem_p, coords)
        except Exception as e:
            QMessageBox.critical(self, "Elevation Profile", str(e))
            return
        self.last_profile = (sh.name, pr)
        self.result_text.setPlainText(
            f"Elevation Profile — {sh.name}\n"
            f"  2D length:       {pr.length_2d:,.3f} m\n"
            f"  3D length:       {pr.length_3d:,.3f} m\n"
            f"  Elevation range: {pr.min_z:.3f} .. {pr.max_z:.3f} m\n"
            f"  Total gain:      +{pr.elevation_gain:.3f} m\n"
            f"  Total loss:      -{pr.elevation_loss:.3f} m"
        )
        self.ax.clear()
        self.ax.plot(pr.distances, pr.elevations, color="#1f77b4", lw=1.6)
        self.ax.fill_between(pr.distances, pr.elevations, pr.min_z or 0.0, alpha=0.15, color="#1f77b4")
        self.ax.set_title(f"Elevation Profile — {sh.name}", fontsize=9)
        self.ax.set_xlabel("Distance (m)", fontsize=8)
        self.ax.set_ylabel("Elevation (m)", fontsize=8)
        self.ax.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw()

    def _export_profile_csv(self):
        if self.last_profile is None:
            QMessageBox.information(self, "Export Profile CSV", "Sample an elevation profile first.")
            return
        name, pr = self.last_profile
        p, _ = QFileDialog.getSaveFileName(self, "Save Profile CSV", str(self.project_root / f"{name}_profile.csv"), "CSV (*.csv)")
        if p:
            pr.write_csv(Path(p))


# ---------------- 3. Batch Process Pipeline Runner ----------------

class BatchProcessDialog(QDialog):
    """Metashape 2.3.2 Workflow -> Batch Process dialog with JSON save/load."""

    def __init__(self, project_root: Path, initial_plan: batchmod.BatchPlan | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Batch Process")
        self.resize(680, 480)
        self.project_root = Path(project_root)
        self.plan = initial_plan or batchmod.BatchPlan(steps=[])

        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._load_selected_params)

        self.task_combo = QComboBox()
        for tid, lbl in batchmod.SUPPORTED_TASKS:
            self.task_combo.addItem(lbl, tid)

        self.params_edit = QPlainTextEdit()
        self.params_edit.setPlaceholderText('JSON parameters for selected step, e.g. {"interval": 1.0}')
        self.params_edit.setMaximumHeight(110)

        btn_add = QPushButton("Add Step")
        btn_add.clicked.connect(self._add_step)
        btn_apply = QPushButton("Update Params")
        btn_apply.clicked.connect(self._apply_params)
        btn_up = QPushButton("Move Up")
        btn_up.clicked.connect(lambda: self._move(-1))
        btn_dn = QPushButton("Move Down")
        btn_dn.clicked.connect(lambda: self._move(1))
        btn_rm = QPushButton("Remove")
        btn_rm.clicked.connect(self._remove)
        btn_load = QPushButton("Load Plan…")
        btn_load.clicked.connect(self._load_plan)
        btn_save = QPushButton("Save Plan…")
        btn_save.clicked.connect(self._save_plan)

        self.cb_stop = QCheckBox("Stop batch on first error")
        self.cb_stop.setChecked(self.plan.stop_on_error)

        top_bar = QHBoxLayout()
        top_bar.addWidget(self.task_combo, 1)
        top_bar.addWidget(btn_add)

        ctrl = QHBoxLayout()
        for b in (btn_up, btn_dn, btn_rm, btn_load, btn_save):
            ctrl.addWidget(b)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Run Batch")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(top_bar)
        lay.addWidget(self.list_widget, 1)
        lay.addLayout(ctrl)
        lay.addWidget(QLabel("Selected step parameters (JSON):"))
        lay.addWidget(self.params_edit)
        p_row = QHBoxLayout()
        p_row.addWidget(self.cb_stop, 1)
        p_row.addWidget(btn_apply)
        lay.addLayout(p_row)
        lay.addWidget(bb)
        self._refresh()

    def _refresh(self):
        self.list_widget.clear()
        for i, st in enumerate(self.plan.steps):
            item = QListWidgetItem(f"{i + 1}. {st.display_name()}  {json.dumps(st.params)}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if st.enabled else Qt.CheckState.Unchecked)
            self.list_widget.addItem(item)

    def _sync_checks(self):
        for i, st in enumerate(self.plan.steps):
            if i < self.list_widget.count():
                st.enabled = self.list_widget.item(i).checkState() == Qt.CheckState.Checked
        self.plan.stop_on_error = self.cb_stop.isChecked()

    def _add_step(self):
        self._sync_checks()
        tid = str(self.task_combo.currentData())
        defaults = {
            "analyze_quality": {"threshold": 0.5, "disable_below": False},
            "classify_ground": {"ply_in": "dense.ply", "provider": "auto"},
            "build_dem": {"ply_in": "Studio-Products/dense_classified.ply", "label": "DSM", "aggregation": "max"},
            "build_contours": {"dem_path": "Studio-Products/dsm.tif", "interval": 1.0},
            "build_mesh": {"dem_path": "Studio-Products/dsm.tif", "stride": 2},
            "build_ortho": {"dem_path": "Studio-Products/dsm.tif", "occlusion_check": True, "color_balance": True},
            "generate_report": {"out_pdf": "Studio-Products/processing_report.pdf"},
            "run_mmvii": {"args": ["Help"]},
        }
        self.plan.steps.append(batchmod.BatchStep(task=tid, params=defaults.get(tid, {})))
        self._refresh()
        self.list_widget.setCurrentRow(len(self.plan.steps) - 1)

    def _load_selected_params(self, row: int):
        if 0 <= row < len(self.plan.steps):
            self.params_edit.setPlainText(json.dumps(self.plan.steps[row].params, indent=2))

    def _apply_params(self):
        row = self.list_widget.currentRow()
        if not (0 <= row < len(self.plan.steps)):
            return
        try:
            parsed = json.loads(self.params_edit.toPlainText().strip() or "{}")
            if not isinstance(parsed, dict):
                raise ValueError("Parameters must be a JSON object")
        except Exception as e:
            QMessageBox.warning(self, "Invalid JSON", str(e))
            return
        self._sync_checks()
        self.plan.steps[row].params = parsed
        self._refresh()
        self.list_widget.setCurrentRow(row)

    def _move(self, delta: int):
        self._sync_checks()
        row = self.list_widget.currentRow()
        nxt = row + delta
        if 0 <= row < len(self.plan.steps) and 0 <= nxt < len(self.plan.steps):
            self.plan.steps[row], self.plan.steps[nxt] = self.plan.steps[nxt], self.plan.steps[row]
            self._refresh()
            self.list_widget.setCurrentRow(nxt)

    def _remove(self):
        self._sync_checks()
        row = self.list_widget.currentRow()
        if 0 <= row < len(self.plan.steps):
            self.plan.steps.pop(row)
            self._refresh()

    def _save_plan(self):
        self._sync_checks()
        p, _ = QFileDialog.getSaveFileName(self, "Save Batch Plan", str(self.project_root / "batch_plan.json"), "JSON (*.json)")
        if p:
            self.plan.save(Path(p))

    def _load_plan(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load Batch Plan", str(self.project_root), "JSON (*.json)")
        if p:
            self.plan = batchmod.BatchPlan.load(Path(p))
            self.cb_stop.setChecked(self.plan.stop_on_error)
            self._refresh()

    def batch_plan(self) -> batchmod.BatchPlan:
        self._sync_checks()
        return self.plan


# ---------------- 4. Generate Processing Report (PDF) ----------------

class GenerateReportDialog(QDialog):
    """Metashape-style File -> Export -> Generate Report (PDF) dialog."""

    def __init__(self, project_root: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generate Processing Report (PDF)")
        self.resize(520, 310)
        self.project_root = Path(project_root)

        self.title_edit = QLineEdit(f"MMVII Studio Processing Report — {self.project_root.name}")
        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("Optional site / mission description…")
        self.out_edit = QLineEdit(str(self.project_root / densemod.STUDIO_PRODUCTS_DIR / "processing_report.pdf"))
        btn_out = QPushButton("Browse…")
        btn_out.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.out_edit, 1)
        row.addWidget(btn_out)

        self.cb_map = QCheckBox("Survey overview & 2D camera/GCP/shape map")
        self.cb_cal = QCheckBox("Camera calibration table & radial distortion plot")
        self.cb_gcp = QCheckBox("Ground Control Points & Scale Bars table")
        self.cb_prod = QCheckBox("DEM hillshade, elevation histogram & orthomosaic preview")
        for cb in (self.cb_map, self.cb_cal, self.cb_gcp, self.cb_prod):
            cb.setChecked(True)

        form = QFormLayout()
        form.addRow("Report title:", self.title_edit)
        form.addRow("Description:", self.desc_edit)
        form.addRow("Output PDF:", row)
        form.addRow(self.cb_map)
        form.addRow(self.cb_cal)
        form.addRow(self.cb_gcp)
        form.addRow(self.cb_prod)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Generate PDF")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    def _browse(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save PDF Report", self.out_edit.text().strip(), "PDF (*.pdf)")
        if p:
            self.out_edit.setText(p)

    def options(self) -> reportmod.ReportOptions:
        return reportmod.ReportOptions(
            title=self.title_edit.text().strip() or "MMVII Studio Processing Report",
            description=self.desc_edit.text().strip(),
            include_map=self.cb_map.isChecked(),
            include_calibration=self.cb_cal.isChecked(),
            include_gcps=self.cb_gcp.isChecked(),
            include_products=self.cb_prod.isChecked(),
        )

    def output_path(self) -> Path:
        return Path(self.out_edit.text().strip() or (self.project_root / densemod.STUDIO_PRODUCTS_DIR / "processing_report.pdf"))
