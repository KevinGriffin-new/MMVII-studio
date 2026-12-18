"""Metashape 2.3.2-style dialogs for Phase 4:
  - DetectTargetsDialog      (Tools -> Markers -> Detect Markers...)
  - PrintTargetsDialog       (Tools -> Markers -> Print / Generate Markers...)
  - ScaleBarsDialog          (Tools -> Markers -> Scale Bars... / Workspace -> Add Scale Bar)
  - RigCalibrationDialog     (Tools -> Camera -> Multispectral Rig (BlockInstr)...)
  - CalibrateReflectanceDialog (Tools -> Calibrate Reflectance...)
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from .. import mmvii_ori
from .. import reflectance as reflmod
from .. import rig as rigmod
from .. import targets as targmod
from ..exif import ImageInfo


# ---------------- 1. Detect Coded Targets ----------------

class DetectTargetsDialog(QDialog):
    """Detect circular MMVII coded targets (CodedTargetCircExtract) or OpenCV AprilTags."""

    def __init__(self, project_root: Path, image_pattern: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Detect Coded Targets")
        self.resize(600, 440)
        self.project_root = Path(project_root)

        self.providers = targmod.available_target_detectors()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("MMVII Circular Coded Targets (CodedTargetCircExtract)", "mmvii_circ")
        apr = next((p for p in self.providers if p.id == "opencv_apriltag"), None)
        if apr and apr.available:
            self.mode_combo.addItem("OpenCV AprilTag / ArUco (Python)", "opencv_apriltag")

        self.pat_edit = QLineEdit(image_pattern)
        self.spec_edit = QLineEdit("TargetEncoding_FullSpecif.xml")
        btn_spec = QPushButton("Browse…")
        btn_spec.clicked.connect(self._browse_spec)
        spec_row = QHBoxLayout()
        spec_row.addWidget(self.spec_edit, 1)
        spec_row.addWidget(btn_spec)

        self.spin_dmin = QDoubleSpinBox()
        self.spin_dmin.setRange(3.0, 1000.0)
        self.spin_dmin.setValue(15.0)
        self.spin_dmax = QDoubleSpinBox()
        self.spin_dmax.setRange(5.0, 4000.0)
        self.spin_dmax.setValue(200.0)
        diam_row = QHBoxLayout()
        diam_row.addWidget(QLabel("Min:"))
        diam_row.addWidget(self.spin_dmin)
        diam_row.addWidget(QLabel("Max:"))
        diam_row.addWidget(self.spin_dmax)

        self.out_set = QLineEdit("Targets")
        self.cb_load_store = QCheckBox("Import detected target observations into Studio MarkerStore")
        self.cb_load_store.setChecked(True)

        self.april_dict = QComboBox()
        self.april_dict.addItems(["DICT_APRILTAG_36h11", "DICT_APRILTAG_25h9", "DICT_4X4_100", "DICT_6X6_250"])

        prov_info = QLabel("\n".join(
            f"• {p.label}: {'available' if p.available else 'unavailable'} — {p.detail}"
            for p in self.providers
        ))
        prov_info.setWordWrap(True)
        prov_info.setStyleSheet("color: gray; font-size: 11px;")

        form = QFormLayout()
        form.addRow("Detector:", self.mode_combo)
        form.addRow("Image pattern:", self.pat_edit)
        form.addRow("MMVII FullSpecif XML:", spec_row)
        form.addRow("Ellipse diameter (px):", diam_row)
        form.addRow("Output MesIm set:", self.out_set)
        form.addRow("AprilTag / ArUco dict:", self.april_dict)
        form.addRow(self.cb_load_store)
        form.addRow(prov_info)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(85)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Detect Markers")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("Command preview:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        for w in (self.mode_combo, self.april_dict):
            w.currentTextChanged.connect(self._update_preview)
        for w in (self.pat_edit, self.spec_edit, self.out_set):
            w.textChanged.connect(self._update_preview)
        for w in (self.spin_dmin, self.spin_dmax):
            w.valueChanged.connect(self._update_preview)
        self._update_preview()

    def _browse_spec(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select MMVII FullSpecif XML", str(self.project_root),
            "XML / JSON (*.xml *.json);;All files (*)",
        )
        if p:
            try:
                rel = Path(p).resolve().relative_to(self.project_root.resolve()).as_posix()
                self.spec_edit.setText(rel)
            except ValueError:
                self.spec_edit.setText(p)

    def detector_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def extract_config(self) -> targmod.TargetExtractConfig:
        return targmod.TargetExtractConfig(
            image_pattern=self.pat_edit.text().strip() or r".*",
            spec_file=self.spec_edit.text().strip() or "TargetEncoding_FullSpecif.xml",
            out_mesim_set=self.out_set.text().strip() or "Targets",
            diam_min=self.spin_dmin.value(),
            diam_max=self.spin_dmax.value(),
        )

    def _update_preview(self):
        is_mmvii = self.detector_mode() == "mmvii_circ"
        for w in (self.spec_edit, self.spin_dmin, self.spin_dmax):
            w.setEnabled(is_mmvii)
        self.april_dict.setEnabled(not is_mmvii)
        if is_mmvii:
            try:
                cmd = targmod.build_extract_circ_targets_cmd(self.extract_config())
                self.preview.setPlainText("MMVII " + " ".join(cmd))
            except ValueError as e:
                self.preview.setPlainText(f"# {e}")
        else:
            self.preview.setPlainText(f"# OpenCV cv2.aruco ({self.april_dict.currentText()}) -> MarkerStore")


# ---------------- 2. Generate / Print Coded Targets ----------------

class PrintTargetsDialog(QDialog):
    """Generate MMVII coded target encodings and printable PNG/TIF target sheets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generate / Print Coded Targets (MMVII)")
        self.resize(560, 380)

        self.type_combo = QComboBox()
        self.type_combo.addItems(list(targmod.MMVII_TARGET_TYPES))
        self.spin_bits = QSpinBox()
        self.spin_bits.setRange(8, 24)
        self.spin_bits.setValue(12)
        self.spin_max = QSpinBox()
        self.spin_max.setRange(1, 500)
        self.spin_max.setValue(50)
        self.prefix_edit = QLineEdit("T_")
        self.out_enc = QLineEdit("TargetEncoding.xml")
        self.out_spec = QLineEdit("TargetEncoding_FullSpecif.xml")
        self.cb_images = QCheckBox("Render printable target images (PatIm=.*)")
        self.cb_images.setChecked(True)
        self.cb_white = QCheckBox("White background (WhiteBG=true)")
        self.cb_white.setChecked(True)

        form = QFormLayout()
        form.addRow("MMVII Target Type:", self.type_combo)
        form.addRow("Code bits:", self.spin_bits)
        form.addRow("Max targets:", self.spin_max)
        form.addRow("Target name prefix:", self.prefix_edit)
        form.addRow("Encoding XML:", self.out_enc)
        form.addRow("FullSpecif XML:", self.out_spec)
        form.addRow(self.cb_images)
        form.addRow(self.cb_white)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(95)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Generate Targets")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("MMVII CLI commands:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        for w in (self.type_combo,):
            w.currentTextChanged.connect(self._update_preview)
        for w in (self.spin_bits, self.spin_max):
            w.valueChanged.connect(self._update_preview)
        for w in (self.prefix_edit, self.out_enc, self.out_spec):
            w.textChanged.connect(self._update_preview)
        for cb in (self.cb_images, self.cb_white):
            cb.toggled.connect(self._update_preview)
        self._update_preview()

    def encoding_config(self) -> targmod.TargetEncodingConfig:
        return targmod.TargetEncodingConfig(
            target_type=self.type_combo.currentText(),
            nb_bits=self.spin_bits.value(),
            max_nb=self.spin_max.value(),
            prefix=self.prefix_edit.text().strip(),
            out_encoding=self.out_enc.text().strip() or "TargetEncoding.xml",
            out_full_spec=self.out_spec.text().strip() or "TargetEncoding_FullSpecif.xml",
            generate_images=self.cb_images.isChecked(),
            white_bg=self.cb_white.isChecked(),
        )

    def _update_preview(self):
        cfg = self.encoding_config()
        c1 = "MMVII " + " ".join(targmod.build_generate_encoding_cmd(cfg))
        c2 = "MMVII " + " ".join(targmod.build_generate_targets_cmd(cfg))
        self.preview.setPlainText(c1 + "\n" + c2)


# ---------------- 3. Scale Bars Editor & MMVII ImportOBS ----------------

class ScaleBarsDialog(QDialog):
    """Add/remove marker-pair scale bars and export MMVII COMP3D .obs / ImportOBS."""

    def __init__(
        self,
        bars: Sequence[targmod.ScaleBar],
        marker_names: Sequence[str],
        evals: Sequence[targmod.ScaleBarEval] = (),
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Scale Bars (MMVII Topometry / ImportOBS)")
        self.resize(680, 440)
        self.bars: list[targmod.ScaleBar] = [targmod.ScaleBar(**b.to_dict()) for b in bars]
        self._eval_by_label = {e.scale_bar.label: e for e in evals}
        self.export_to_mmvii = False

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Point A", "Point B", "Distance (m)", "σ (mm)", "Estimated (m)", "Error (mm)"
        ])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

        # Add bar controls
        add_box = QGroupBox("Add Scale Bar")
        add_row = QHBoxLayout(add_box)
        self.cmb_a = QComboBox()
        self.cmb_a.setEditable(True)
        self.cmb_a.addItems(list(marker_names))
        self.cmb_b = QComboBox()
        self.cmb_b.setEditable(True)
        self.cmb_b.addItems(list(marker_names))
        if len(marker_names) > 1:
            self.cmb_b.setCurrentIndex(1)

        self.spin_dist = QDoubleSpinBox()
        self.spin_dist.setRange(0.0001, 100000.0)
        self.spin_dist.setDecimals(4)
        self.spin_dist.setValue(1.0000)
        self.spin_sigma_mm = QDoubleSpinBox()
        self.spin_sigma_mm.setRange(0.01, 1000.0)
        self.spin_sigma_mm.setDecimals(2)
        self.spin_sigma_mm.setValue(1.0)

        btn_add = QPushButton("Add")
        btn_add.clicked.connect(self._add_bar)
        btn_rem = QPushButton("Remove Selected")
        btn_rem.clicked.connect(self._remove_selected)

        add_row.addWidget(QLabel("A:"))
        add_row.addWidget(self.cmb_a, 1)
        add_row.addWidget(QLabel("B:"))
        add_row.addWidget(self.cmb_b, 1)
        add_row.addWidget(QLabel("Dist (m):"))
        add_row.addWidget(self.spin_dist)
        add_row.addWidget(QLabel("σ (mm):"))
        add_row.addWidget(self.spin_sigma_mm)
        add_row.addWidget(btn_add)
        add_row.addWidget(btn_rem)

        exp_row = QHBoxLayout()
        self.cb_import_mmvii = QCheckBox("Export .obs and run MMVII ImportOBS into Topo folder:")
        self.cb_import_mmvii.setChecked(False)
        self.topo_dir_edit = QLineEdit("ScaleBars")
        exp_row.addWidget(self.cb_import_mmvii)
        exp_row.addWidget(self.topo_dir_edit, 1)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(self.table, 1)
        lay.addWidget(add_box)
        lay.addLayout(exp_row)
        lay.addWidget(bb)

        self._render()

    def _render(self):
        self.table.setRowCount(len(self.bars))
        for r, b in enumerate(self.bars):
            ev = self._eval_by_label.get(b.label)
            est_s = f"{ev.estimated_m:.4f}" if (ev and ev.estimated_m is not None) else ""
            err_s = f"{ev.error_mm:+.2f}" if (ev and ev.error_mm is not None) else ""
            vals = [b.point_a, b.point_b, f"{b.distance_m:.4f}", f"{b.sigma_m * 1000.0:.2f}", est_s, err_s]
            for c, val in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(val))

    def _add_bar(self):
        pa = self.cmb_a.currentText().strip()
        pb = self.cmb_b.currentText().strip()
        if not pa or not pb or pa == pb:
            return
        self.bars.append(targmod.ScaleBar(
            point_a=pa,
            point_b=pb,
            distance_m=self.spin_dist.value(),
            sigma_m=self.spin_sigma_mm.value() / 1000.0,
        ))
        self._render()

    def _remove_selected(self):
        rows = sorted({it.row() for it in self.table.selectedItems()}, reverse=True)
        for r in rows:
            if 0 <= r < len(self.bars):
                self.bars.pop(r)
        self._render()

    def _accept(self):
        self.export_to_mmvii = self.cb_import_mmvii.isChecked()
        self.accept()

    def topo_dir_name(self) -> str:
        return self.topo_dir_edit.text().strip() or "ScaleBars"


# ---------------- 4. Multispectral Rigid Rig (BlockInstr) ----------------

class RigCalibrationDialog(QDialog):
    """Inspect rigid master-to-slave lever arms and run MMVII BlockInstrEdit + BlockInstrInitCam."""

    def __init__(
        self,
        ori_names: Sequence[str],
        bands: Sequence[str],
        captures: Mapping[str, Mapping[str, ImageInfo]],
        active_ori: mmvii_ori.MMVIIOrientation | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Multispectral Rigid Rig (MMVII BlockInstr)")
        self.resize(680, 560)
        self.captures = captures
        self.active_ori = active_ori

        # ---- 1. Pure-NumPy Lever-Arm & Boresight Inspection ----
        est_box = QGroupBox("Estimated Master-to-Slave Extrinsics (from active MMVII orientation)")
        est_lay = QVBoxLayout(est_box)
        master_row = QHBoxLayout()
        master_row.addWidget(QLabel("Master band:"))
        self.master_combo = QComboBox()
        self.master_combo.addItems(list(bands) or ["Blue"])
        master_row.addWidget(self.master_combo, 1)
        est_lay.addLayout(master_row)

        self.ext_table = QTableWidget(0, 6)
        self.ext_table.setHorizontalHeaderLabels([
            "Slave Band", "Captures", "ΔX / ΔY / ΔZ (mm)", "σ XYZ (mm)", "Boresight R/P/Y (°)", "σ Angle (°)"
        ])
        self.ext_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ext_table.verticalHeader().setVisible(False)
        self.ext_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        est_lay.addWidget(self.ext_table)

        # ---- 2. MMVII BlockInstrEdit + BlockInstrInitCam ----
        blk_box = QGroupBox("MMVII Rigid Camera Block Calibration")
        form = QFormLayout(blk_box)
        self.preset_combo = QComboBox()
        for pr in rigmod.RIG_PRESETS:
            self.preset_combo.addItem(pr.label, pr)
        self.pat_disk = QLineEdit(rigmod.RIG_PRESETS[0].pat_disk)
        self.pat_ts = QLineEdit(rigmod.RIG_PRESETS[0].pat_timestamp)
        self.ori_combo = QComboBox()
        self.ori_combo.addItems(list(ori_names) or ["InitGlob"])
        if active_ori and active_ori.name in ori_names:
            self.ori_combo.setCurrentText(active_ori.name)
        self.block_dir = QLineEdit("RigInit")
        self.block_out = QLineEdit("RigCalib")
        self.block_name = QLineEdit("MultispectralRig")

        form.addRow("Camera preset:", self.preset_combo)
        form.addRow("Disk pattern:", self.pat_disk)
        form.addRow("Timestamp/capture regex:", self.pat_ts)
        form.addRow("Input Orientation:", self.ori_combo)
        form.addRow("Init / Calib Block dirs:", self._pair(self.block_dir, self.block_out))
        form.addRow("Block name:", self.block_name)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(95)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Calibrate Rig Block")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(est_box, 1)
        lay.addWidget(blk_box)
        lay.addWidget(QLabel("MMVII CLI commands:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        self.master_combo.currentTextChanged.connect(self._update_extrinsics)
        self.preset_combo.currentIndexChanged.connect(self._apply_preset)
        for w in (self.pat_disk, self.pat_ts, self.block_dir, self.block_out, self.block_name):
            w.textChanged.connect(self._update_preview)
        self.ori_combo.currentTextChanged.connect(self._update_preview)
        self._update_extrinsics()
        self._update_preview()

    @staticmethod
    def _pair(a, b):
        row = QHBoxLayout()
        row.addWidget(a, 1)
        row.addWidget(b, 1)
        return row

    def _apply_preset(self):
        pr: rigmod.RigPatternPreset = self.preset_combo.currentData()
        if pr:
            self.pat_disk.setText(pr.pat_disk)
            self.pat_ts.setText(pr.pat_timestamp)

    def _update_extrinsics(self):
        if self.active_ori is None:
            self.ext_table.setRowCount(0)
            return
        exts = rigmod.estimate_rig_extrinsics(self.captures, self.active_ori, self.master_combo.currentText())
        self.ext_table.setRowCount(len(exts))
        for r, ex in enumerate(exts):
            lx, ly, lz = (v * 1000.0 for v in ex.lever_arm_m)
            sx, sy, sz = ex.lever_arm_std_mm
            br, bp, by = ex.boresight_deg
            vals = [
                ex.slave_band, str(ex.n_captures),
                f"{lx:+.1f} / {ly:+.1f} / {lz:+.1f}",
                f"{sx:.2f} / {sy:.2f} / {sz:.2f}",
                f"{br:+.3f} / {bp:+.3f} / {by:+.3f}",
                f"{ex.boresight_std_deg:.4f}",
            ]
            for c, val in enumerate(vals):
                self.ext_table.setItem(r, c, QTableWidgetItem(val))

    def rig_config(self) -> rigmod.RigBlockConfig:
        return rigmod.RigBlockConfig(
            block_dir=self.block_dir.text().strip() or "RigInit",
            block_out_dir=self.block_out.text().strip() or "RigCalib",
            name_bloc=self.block_name.text().strip() or "MultispectralRig",
            pat_disk=self.pat_disk.text().strip() or r".*\.tif",
            pat_timestamp=self.pat_ts.text().strip() or r"(.*)\.tif",
            pat_sel=self.pat_disk.text().strip() or r".*\.tif",
            ori_in=self.ori_combo.currentText().strip() or "InitGlob",
            master_index=max(0, self.master_combo.currentIndex()),
        )

    def _update_preview(self):
        cfg = self.rig_config()
        c1 = "MMVII " + " ".join(rigmod.build_block_edit_cmd(cfg))
        c2 = "MMVII " + " ".join(rigmod.build_block_init_cmd(cfg))
        self.preview.setPlainText(c1 + "\n" + c2)


# ---------------- 5. Native Reflectance Calibration & Band Math ----------------

class CalibrateReflectanceDialog(QDialog):
    """Calibrate single-band images to reflectance using panel ROI + DLS + vignette."""

    def __init__(self, project_root: Path, bands: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibrate Reflectance (Native Radiometry)")
        self.resize(620, 420)
        self.project_root = Path(project_root)

        form = QFormLayout()
        self.band_combo = QComboBox()
        self.band_combo.addItems(list(bands) or ["NIR"])

        self.panel_edit = QLineEdit()
        btn_panel = QPushButton("Browse…")
        btn_panel.clicked.connect(self._browse_panel)
        prow = QHBoxLayout()
        prow.addWidget(self.panel_edit, 1)
        prow.addWidget(btn_panel)

        self.spin_albedo = QDoubleSpinBox()
        self.spin_albedo.setRange(0.01, 1.00)
        self.spin_albedo.setDecimals(4)
        self.spin_albedo.setSingleStep(0.01)
        self.spin_albedo.setValue(0.49)

        self.cb_dls = QCheckBox("Compensate illumination with DLS / sun-sensor irradiance")
        self.cb_dls.setChecked(True)

        self.out_dir_edit = QLineEdit("Studio-Reflectance")

        form.addRow("Target band:", self.band_combo)
        form.addRow("Reflectance panel image:", prow)
        form.addRow("Panel known albedo (0..1):", self.spin_albedo)
        form.addRow(self.cb_dls)
        form.addRow("Output root folder:", self.out_dir_edit)

        # Safe band-math / raster transform inspector
        bm_box = QGroupBox("Spectral Index Presets (Safe Raster Transform)")
        bm_form = QFormLayout(bm_box)
        self.preset_combo = QComboBox()
        for k, expr in reflmod.INDEX_PRESETS.items():
            self.preset_combo.addItem(f"{k}:  {expr}", expr)
        self.expr_edit = QLineEdit(reflmod.INDEX_PRESETS["NDVI"])
        self.preset_combo.currentIndexChanged.connect(
            lambda: self.expr_edit.setText(str(self.preset_combo.currentData() or ""))
        )
        bm_form.addRow("Index preset:", self.preset_combo)
        bm_form.addRow("Formula:", self.expr_edit)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Calibrate Band")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(bm_box)
        lay.addWidget(bb)

        self.band_combo.currentTextChanged.connect(self._update_albedo)
        self._update_albedo()

    def _update_albedo(self):
        b = self.band_combo.currentText()
        if b in reflmod.DEFAULT_PANEL_ALBEDO:
            self.spin_albedo.setValue(reflmod.DEFAULT_PANEL_ALBEDO[b])

    def _browse_panel(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select calibration panel image", str(self.project_root),
            "Images (*.tif *.tiff *.png *.jpg *.jpeg);;All files (*)",
        )
        if p:
            self.panel_edit.setText(p)
