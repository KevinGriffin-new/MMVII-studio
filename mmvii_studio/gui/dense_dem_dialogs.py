"""Metashape 2.3.2-style dialogs for Phase 5:
  - BuildDenseCloudDialog (Workflow -> Build Point Cloud...)
  - ClassifyGroundDialog  (Tools -> Point Cloud -> Classify Ground Points...)
  - BuildDemDialog        (Workflow -> Build DEM...)
  - BuildContoursDialog   (Tools -> Generate Contours...)
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QVBoxLayout)

from .. import dense as densemod


# ---------------- 1. Build Point Cloud (Explicit MVS Provider) ----------------

class BuildDenseCloudDialog(QDialog):
    """Configure an explicit Dense MVS provider (OpenMVS, COLMAP, MMVII Epip, or Import PLY)."""

    def __init__(self, project_root: Path, ori_names: Sequence[str], active_ori: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Build Point Cloud (Dense MVS)")
        self.resize(620, 440)
        self.project_root = Path(project_root)

        self.providers = densemod.available_dense_providers()
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Import / Load existing PLY Point Cloud", "import_ply")
        self.provider_combo.addItem("Export MMVII Orientation to COLMAP / OpenMVS Workspace", "export_colmap")
        for pid in ("openmvs", "colmap", "mmvii_epip"):
            st = next((p for p in self.providers if p.id == pid), None)
            if st:
                tag = "" if st.available else " [not found on PATH]"
                self.provider_combo.addItem(f"{st.label}{tag}", pid)

        self.ori_combo = QComboBox()
        self.ori_combo.addItems(list(ori_names) or ["InitGlob"])
        if active_ori and active_ori in ori_names:
            self.ori_combo.setCurrentText(active_ori)

        self.downscale_combo = QComboBox()
        for label, val in (("Ultra High (1x)", 1), ("High (2x)", 2), ("Medium (4x)", 4), ("Low (8x)", 8)):
            self.downscale_combo.addItem(label, val)
        self.downscale_combo.setCurrentIndex(2)  # Medium (4x) — Metashape default

        self.ply_edit = QLineEdit()
        btn_ply = QPushButton("Browse…")
        btn_ply.clicked.connect(self._browse_ply)
        ply_row = QHBoxLayout()
        ply_row.addWidget(self.ply_edit, 1)
        ply_row.addWidget(btn_ply)

        self.out_dir = QLineEdit("Studio-Dense")

        info_lbl = QLabel("\n".join(
            f"• {p.label}: {'available' if p.available else 'unavailable'} — {p.detail}"
            for p in self.providers[:3]
        ))
        info_lbl.setWordWrap(True)
        info_lbl.setStyleSheet("color: gray; font-size: 11px;")

        form = QFormLayout()
        form.addRow("Dense provider:", self.provider_combo)
        form.addRow("MMVII Orientation:", self.ori_combo)
        form.addRow("Quality / downscale:", self.downscale_combo)
        form.addRow("PLY file (for import):", ply_row)
        form.addRow("Output workspace folder:", self.out_dir)
        form.addRow(info_lbl)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(95)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("Planned commands:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        self.provider_combo.currentIndexChanged.connect(self._update_preview)
        self.ori_combo.currentTextChanged.connect(self._update_preview)
        self.downscale_combo.currentIndexChanged.connect(self._update_preview)
        self.out_dir.textChanged.connect(self._update_preview)
        self._update_preview()

    def _browse_ply(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select Dense Point Cloud (PLY)", str(self.project_root), "PLY point cloud (*.ply);;All files (*)",
        )
        if p:
            self.ply_edit.setText(p)

    def provider_id(self) -> str:
        return str(self.provider_combo.currentData())

    def downscale(self) -> int:
        return int(self.downscale_combo.currentData())

    def _update_preview(self):
        pid = self.provider_id()
        self.ply_edit.setEnabled(pid == "import_ply")
        ws = self.project_root / (self.out_dir.text().strip() or "Studio-Dense")
        if pid == "import_ply":
            self.preview.setPlainText("# Loads the selected PLY into the 3D scene and Studio-Products/")
        elif pid == "export_colmap":
            self.preview.setPlainText(f"# Exports MMVII Ori '{self.ori_combo.currentText()}' -> {ws / 'sparse'} (cameras.txt, images.txt)")
        elif pid == "colmap":
            cmds = densemod.build_colmap_mvs_commands(self.project_root, ws / "sparse", ws / "colmap", self.downscale())
            self.preview.setPlainText("\n".join(" ".join(c) for c in cmds))
        elif pid == "openmvs":
            cmds = densemod.build_openmvs_commands(self.project_root, ws / "colmap", ws / "openmvs", max(0, self.downscale() // 2))
            self.preview.setPlainText("\n".join(" ".join(c) for c in cmds))
        elif pid == "mmvii_epip":
            c1 = densemod.build_mmvii_epip_rect_cmd("Im1.tif", "Im2.tif", self.ori_combo.currentText())
            c2 = densemod.build_mmvii_dense_match_cmd("Epip", "Epip_Im1.tif", "Epip_Im2.tif")
            self.preview.setPlainText("MMVII " + " ".join(c1) + "\nMMVII " + " ".join(c2))


# ---------------- 2. Classify Ground Points ----------------

class ClassifyGroundDialog(QDialog):
    """Metashape 2.3.2 Classify Ground Points dialog backed by PDAL SMRF or native NumPy filter."""

    def __init__(self, project_root: Path, default_ply: Path | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Classify Ground Points (ASPRS Class 2)")
        self.resize(540, 320)
        self.project_root = Path(project_root)

        self.ply_edit = QLineEdit(str(default_ply) if default_ply else "")
        btn_ply = QPushButton("Browse…")
        btn_ply.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.ply_edit, 1)
        row.addWidget(btn_ply)

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Auto (PDAL SMRF if available, else Native NumPy)", "auto")
        self.provider_combo.addItem("Native NumPy Progressive Morphological Filter", "native")
        self.provider_combo.addItem("PDAL filters.smrf", "pdal")

        d = densemod.GroundClassConfig()
        self.spin_angle = QDoubleSpinBox(minimum=0.5, maximum=60.0, decimals=1, value=d.max_angle_deg, suffix=" °")
        self.spin_dist = QDoubleSpinBox(minimum=0.05, maximum=50.0, decimals=2, value=d.max_distance_m, suffix=" m")
        self.spin_cell = QDoubleSpinBox(minimum=2.0, maximum=500.0, decimals=1, value=d.cell_size_m, suffix=" m")
        self.spin_slope = QDoubleSpinBox(minimum=0.5, maximum=60.0, decimals=1, value=d.max_terrain_slope_deg, suffix=" °")

        form = QFormLayout()
        form.addRow("Input PLY cloud:", row)
        form.addRow("Backend:", self.provider_combo)
        form.addRow("Max angle:", self.spin_angle)
        form.addRow("Max distance:", self.spin_dist)
        form.addRow("Cell size:", self.spin_cell)
        form.addRow("Max terrain slope:", self.spin_slope)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Classify Ground")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select Point Cloud (PLY)", str(self.project_root), "PLY point cloud (*.ply);;All files (*)",
        )
        if p:
            self.ply_edit.setText(p)

    def config(self) -> densemod.GroundClassConfig:
        return densemod.GroundClassConfig(
            max_angle_deg=self.spin_angle.value(),
            max_distance_m=self.spin_dist.value(),
            cell_size_m=self.spin_cell.value(),
            max_terrain_slope_deg=self.spin_slope.value(),
        )


# ---------------- 3. Build DEM (DSM / DTM) ----------------

class BuildDemDialog(QDialog):
    """Build a GeoTIFF DSM or DTM directly from a point cloud PLY."""

    def __init__(self, project_root: Path, default_ply: Path | None = None, has_region: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Build DEM (DSM / DTM)")
        self.resize(540, 320)
        self.project_root = Path(project_root)

        self.ply_edit = QLineEdit(str(default_ply) if default_ply else "")
        btn_ply = QPushButton("Browse…")
        btn_ply.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.ply_edit, 1)
        row.addWidget(btn_ply)

        self.kind_combo = QComboBox()
        self.kind_combo.addItem("DSM (All points — max elevation)", ("DSM", (), "max"))
        self.kind_combo.addItem("DTM (Ground class 2 only — mean elevation)", ("DTM", (2,), "mean"))
        self.kind_combo.addItem("DSM (All points — mean elevation)", ("DSM_mean", (), "mean"))

        self.label_edit = QLineEdit("DSM")
        self.kind_combo.currentIndexChanged.connect(self._kind_changed)

        self.spin_res = QDoubleSpinBox(minimum=0.0, maximum=100.0, decimals=3, singleStep=0.05, value=0.0, suffix=" m")
        self.spin_res.setSpecialValueText("automatic (from point spacing)")

        self.cb_interp = QCheckBox("Interpolate small NoData holes")
        self.cb_interp.setChecked(True)
        self.cb_region = QCheckBox("Clip to active 3D Region Box")
        self.cb_region.setChecked(has_region)
        self.cb_region.setEnabled(has_region)

        form = QFormLayout()
        form.addRow("Source point cloud (PLY):", row)
        form.addRow("Surface type:", self.kind_combo)
        form.addRow("Output layer label:", self.label_edit)
        form.addRow("Pixel resolution:", self.spin_res)
        form.addRow(self.cb_interp)
        form.addRow(self.cb_region)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Build DEM")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    def _kind_changed(self):
        lbl, _, _ = self.kind_combo.currentData()
        self.label_edit.setText(lbl)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select Point Cloud (PLY)", str(self.project_root), "PLY point cloud (*.ply);;All files (*)",
        )
        if p:
            self.ply_edit.setText(p)

    def dem_config(self, region: densemod.RegionBox | None = None) -> densemod.DemConfig:
        _, classes, agg = self.kind_combo.currentData()
        return densemod.DemConfig(
            label=self.label_edit.text().strip() or "DSM",
            resolution=self.spin_res.value(),
            classes=tuple(classes),
            aggregation=agg,
            interpolate=self.cb_interp.isChecked(),
            region=region if self.cb_region.isChecked() else None,
        )


# ---------------- 4. Generate Contours ----------------

class BuildContoursDialog(QDialog):
    """Generate GeoJSON / DXF elevation contours from a DEM GeoTIFF."""

    def __init__(self, project_root: Path, dems: Sequence[tuple[str, Path]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generate Contours")
        self.resize(520, 270)
        self.project_root = Path(project_root)

        self.dem_combo = QComboBox()
        for label, path in dems:
            self.dem_combo.addItem(f"{label} ({path.name})", str(path))
        self.dem_edit = QLineEdit(str(dems[0][1]) if dems else "")
        self.dem_combo.currentIndexChanged.connect(
            lambda: self.dem_edit.setText(str(self.dem_combo.currentData() or ""))
        )
        btn_dem = QPushButton("Browse…")
        btn_dem.clicked.connect(self._browse_dem)
        drow = QHBoxLayout()
        drow.addWidget(self.dem_edit, 1)
        drow.addWidget(btn_dem)

        self.spin_interval = QDoubleSpinBox(minimum=0.05, maximum=1000.0, decimals=2, value=1.0, suffix=" m")
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItem("GeoJSON (.geojson — overlays in Ortho tab)", ".geojson")
        self.fmt_combo.addItem("AutoCAD DXF (.dxf)", ".dxf")

        self.out_name = QLineEdit("contours")

        form = QFormLayout()
        if dems:
            form.addRow("Project DEM:", self.dem_combo)
        form.addRow("DEM GeoTIFF:", drow)
        form.addRow("Contour interval:", self.spin_interval)
        form.addRow("Output format:", self.fmt_combo)
        form.addRow("Output filename stem:", self.out_name)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Generate Contours")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bb)

    def _browse_dem(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select DEM GeoTIFF", str(self.project_root), "GeoTIFF (*.tif *.tiff);;All files (*)",
        )
        if p:
            self.dem_edit.setText(p)

    def contour_config(self) -> densemod.ContourConfig:
        return densemod.ContourConfig(interval=self.spin_interval.value())

    def output_path(self) -> Path:
        stem = self.out_name.text().strip() or "contours"
        ext = str(self.fmt_combo.currentData())
        return self.project_root / densemod.STUDIO_PRODUCTS_DIR / f"{stem}{ext}"
