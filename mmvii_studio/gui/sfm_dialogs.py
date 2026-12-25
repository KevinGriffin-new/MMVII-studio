"""Metashape 2.3.2-style dialogs for native MMVII SfM:
  - AnalyzeQualityDialog   (Tools -> Analyze Image Quality...)
  - NativeAlignDialog      (Workflow -> Align Photos (Native MMVII)...)
  - CleanTiePointsDialog   (Tools -> Tie Points -> Clean Tie Points...)
  - OptimizeCamerasDialog  (Tools -> Optimize Cameras (MMVII OriBundleAdj)...)
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
                               QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from .. import mmvii_ori
from .. import mmvii_sfm as sfm
from .. import quality as qualmod
from .. import tiepoints as tpmod


# ---------------- 1. Analyze Image Quality ----------------

class AnalyzeQualityDialog(QDialog):
    """Show native sharpness scores and optionally disable blurry frames below threshold."""

    def __init__(self, results: dict[str, qualmod.ImageQuality], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Image Quality Analysis")
        self.resize(700, 480)
        self.results = results
        self.disable_below_threshold = False

        scores = [r.score for r in results.values()]
        med = float(np.median(scores)) if scores else 0.0
        lo = min(scores) if scores else 0.0
        hi = max(scores) if scores else 0.0
        self.summary_label = QLabel(
            f"Analyzed {len(results)} images — min {lo:.3f}, median {med:.3f}, max {hi:.3f}."
        )

        self.table = QTableWidget(len(results), 5)
        self.table.setHorizontalHeaderLabels(["Image", "Quality", "Laplacian σ", "Tenengrad p95", "Clipped %"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for row, (path, q) in enumerate(sorted(results.items(), key=lambda kv: kv[1].score)):
            vals = [Path(path).name, q.score, q.laplacian_std, q.tenengrad_p95, round(q.clipped_frac * 100, 1)]
            for col, val in enumerate(vals):
                it = QTableWidgetItem()
                if isinstance(val, (int, float)):
                    it.setData(Qt.ItemDataRole.DisplayRole, val)
                else:
                    it.setText(str(val))
                self.table.setItem(row, col, it)
        self.table.setSortingEnabled(True)

        self.cb_disable = QCheckBox("Disable photos with quality below:")
        self.cb_disable.setChecked(True)
        self.spin_thr = QDoubleSpinBox()
        self.spin_thr.setRange(0.0, 2.0)
        self.spin_thr.setSingleStep(0.05)
        self.spin_thr.setDecimals(2)
        self.spin_thr.setValue(qualmod.DEFAULT_QUALITY_THRESHOLD)
        self.lbl_count = QLabel()
        self.spin_thr.valueChanged.connect(self._update_count)
        self.cb_disable.toggled.connect(self._update_count)
        self._update_count()

        row_thr = QHBoxLayout()
        row_thr.addWidget(self.cb_disable)
        row_thr.addWidget(self.spin_thr)
        row_thr.addWidget(self.lbl_count, 1)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(self.summary_label)
        lay.addWidget(self.table, 1)
        lay.addLayout(row_thr)
        lay.addWidget(bb)

    def _update_count(self):
        thr = self.spin_thr.value()
        below = sum(1 for r in self.results.values() if r.score < thr)
        self.lbl_count.setText(f"({below} of {len(self.results)} photo(s) below {thr:.2f})")

    def _accept(self):
        self.disable_below_threshold = self.cb_disable.isChecked()
        self.accept()

    def threshold(self) -> float:
        return self.spin_thr.value()


# ---------------- 2. Native MMVII Align Photos ----------------

class NativeAlignDialog(QDialog):
    """Configure tie-point source/matching + native MMVII hierarchical SfM alignment."""

    def __init__(
        self,
        project_root: Path,
        image_pattern: str,
        mmvii_tiep_dirs: Sequence[str],
        studio_tiep_sets: Sequence[str],
        gcp3d_sets: Sequence[str],
        gcp2d_sets: Sequence[str],
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Align Photos (Native MMVII)")
        self.resize(680, 620)
        self.project_root = Path(project_root)

        # ---- 1. Tie-Point Provider ----
        tp_box = QGroupBox("1. Tie Points (Explicit Provider — No Silent Fallback)")
        tp_form = QFormLayout(tp_box)

        self.providers = tpmod.available_providers()
        self.mode_combo = QComboBox()
        if mmvii_tiep_dirs:
            self.mode_combo.addItem("Use existing MMVII MulTieP folder", "existing_mmvii")
        if studio_tiep_sets:
            self.mode_combo.addItem("Import existing Studio tie-point set", "existing_studio")
        self.mode_combo.addItem("Import NIXY track file…", "import_nixy")
        cv2_info = next((p for p in self.providers if p.id == "opencv_sift"), None)
        if cv2_info and cv2_info.available:
            self.mode_combo.addItem("Match photos with OpenCV SIFT + RANSAC", "opencv_sift")

        self.existing_mmvii = QComboBox()
        self.existing_mmvii.addItems(list(mmvii_tiep_dirs) or ["Studio"])
        self.existing_mmvii.setEditable(True)

        self.existing_studio = QComboBox()
        self.existing_studio.addItems(list(studio_tiep_sets))

        self.nixy_edit = QLineEdit()
        btn_nixy = QPushButton("Browse…")
        btn_nixy.clicked.connect(self._browse_nixy)
        nixy_row = QHBoxLayout()
        nixy_row.addWidget(self.nixy_edit, 1)
        nixy_row.addWidget(btn_nixy)

        self.tiep_out_edit = QLineEdit(mmvii_tiep_dirs[0] if mmvii_tiep_dirs else "Studio")

        # OpenCV SIFT options
        self.spin_downscale = QComboBox()
        self.spin_downscale.addItems(["1 (High / Full)", "2 (Medium / Half)", "4 (Low / Quarter)"])
        self.spin_kp = QSpinBox()
        self.spin_kp.setRange(500, 100000)
        self.spin_kp.setValue(8000)
        self.spin_tp = QSpinBox()
        self.spin_tp.setRange(100, 40000)
        self.spin_tp.setValue(4000)
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(0, 64)
        self.spin_workers.setValue(0)
        self.spin_workers.setSpecialValueText(f"Auto ({tpmod.default_match_workers()})")
        self.spin_workers.setToolTip(
            "Worker processes for parallel SIFT detection and pair verification "
            "(0 uses a conservative CPU-based default; 1 runs serially)."
        )

        prov_lines = [f"• {p.label}: {'available' if p.available else 'unavailable'} — {p.detail}"
                      for p in self.providers]
        self.prov_status = QLabel("\n".join(prov_lines))
        self.prov_status.setWordWrap(True)
        self.prov_status.setStyleSheet("color: gray; font-size: 11px;")

        tp_form.addRow("Source:", self.mode_combo)
        tp_form.addRow("Existing MMVII MulTieP:", self.existing_mmvii)
        tp_form.addRow("Existing Studio set:", self.existing_studio)
        tp_form.addRow("NIXY file:", nixy_row)
        tp_form.addRow("Target MMVII MulTieP name:", self.tiep_out_edit)
        tp_form.addRow("SIFT downscale:", self.spin_downscale)
        tp_form.addRow("Keypoint / tiepoint limit:", self._pair(self.spin_kp, self.spin_tp))
        tp_form.addRow("Matcher workers:", self.spin_workers)
        tp_form.addRow(self.prov_status)

        # ---- 2. MMVII SfM Pipeline ----
        sfm_box = QGroupBox("2. MMVII Calibration & Hierarchical Alignment")
        sfm_form = QFormLayout(sfm_box)

        self.pat_edit = QLineEdit(image_pattern)
        self.cb_calib = QCheckBox("Create initial calibration (OriCreateCalib)")
        self.cb_calib.setChecked(True)
        self.calib_edit = QLineEdit("CalibInit")
        self.rel_edit = QLineEdit("RelInit")
        self.min_pair_points = QSpinBox()
        self.min_pair_points.setRange(0, 2147483647)
        self.min_pair_points.setSpecialValueText("MMVII default")
        self.min_pair_points.setToolTip(
            "Skip pairs below this limit during selection and orientation. Raising it can disconnect images. "
            "Return to zero to use the installed MMVII default.")
        self.ori_edit = QLineEdit("InitGlob")

        self.cb_abs = QCheckBox("Run GCPAbsOri after alignment")
        self.cb_abs.setChecked(False)
        self.cb_abs.setEnabled(bool(gcp3d_sets and gcp2d_sets))
        self.gcp3d_combo = QComboBox()
        self.gcp3d_combo.addItems(list(gcp3d_sets))
        self.gcp2d_combo = QComboBox()
        self.gcp2d_combo.addItems(list(gcp2d_sets))

        sfm_form.addRow("Image pattern:", self.pat_edit)
        sfm_form.addRow(self.cb_calib)
        sfm_form.addRow("Calibration Ori dir:", self.calib_edit)
        sfm_form.addRow("Relative Ori dir:", self.rel_edit)
        sfm_form.addRow("Minimum shared points per pair", self.min_pair_points)
        sfm_form.addRow("Output Global Ori dir:", self.ori_edit)
        sfm_form.addRow(self.cb_abs)
        sfm_form.addRow("GCP 3D / 2D sets:", self._pair(self.gcp3d_combo, self.gcp2d_combo))

        # ---- 3. Live Command Preview ----
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(120)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Run Alignment")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(tp_box)
        lay.addWidget(sfm_box)
        lay.addWidget(QLabel("MMVII CLI commands to execute:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        for w in (self.mode_combo, self.existing_mmvii, self.existing_studio, self.nixy_edit,
                  self.tiep_out_edit, self.pat_edit, self.calib_edit, self.rel_edit, self.ori_edit,
                  self.gcp3d_combo, self.gcp2d_combo):
            if isinstance(w, QComboBox):
                w.currentTextChanged.connect(self._refresh_state)
            else:
                w.textChanged.connect(self._refresh_state)
        self.min_pair_points.valueChanged.connect(self._refresh_state)
        for cb in (self.cb_calib, self.cb_abs):
            cb.toggled.connect(self._refresh_state)
        self._refresh_state()

    @staticmethod
    def _pair(a, b):
        w = QHBoxLayout()
        w.addWidget(a, 1)
        w.addWidget(b, 1)
        return w

    def _browse_nixy(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select NIXY tie-point file", str(self.project_root),
            "Tie-point files (*.nixy *.txt *.mes *.csv);;All files (*)",
        )
        if p:
            self.nixy_edit.setText(p)

    def _refresh_state(self):
        mode = self.mode_combo.currentData()
        self.existing_mmvii.setEnabled(mode == "existing_mmvii")
        self.existing_studio.setEnabled(mode == "existing_studio")
        self.nixy_edit.setEnabled(mode == "import_nixy")
        self.spin_downscale.setEnabled(mode == "opencv_sift")
        self.spin_kp.setEnabled(mode == "opencv_sift")
        self.spin_tp.setEnabled(mode == "opencv_sift")
        self.spin_workers.setEnabled(mode == "opencv_sift")
        self.gcp3d_combo.setEnabled(self.cb_abs.isChecked())
        self.gcp2d_combo.setEnabled(self.cb_abs.isChecked())

        try:
            cfg = self.align_config()
            lines = []
            if mode == "opencv_sift":
                lines.append("# 0a. Match photos with OpenCV SIFT -> Studio-TiePoints/<name>/tracks.nixy")
                lines.append(f"MMVII ImportTiePMul Studio-TiePoints/{cfg.tiep_dir}/tracks.nixy NIXY {cfg.tiep_dir}")
            elif mode in ("import_nixy", "existing_studio"):
                lines.append(f"MMVII ImportTiePMul Studio-TiePoints/{cfg.tiep_dir}/tracks.nixy NIXY {cfg.tiep_dir}")
            for step in sfm.build_align_steps(cfg):
                lines.append("MMVII " + " ".join(step.args))
            self.preview.setPlainText("\n".join(lines))
        except ValueError as e:
            self.preview.setPlainText(f"# {e}")

    def source_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def match_options(self) -> tpmod.MatchOptions:
        downscale = [1, 2, 4][self.spin_downscale.currentIndex()]
        return tpmod.MatchOptions(
            downscale=downscale,
            keypoint_limit=self.spin_kp.value(),
            tiepoint_limit=self.spin_tp.value(),
            workers=self.spin_workers.value(),
        )

    def align_config(self) -> sfm.AlignConfig:
        mode = self.source_mode()
        tiep_dir = (self.existing_mmvii.currentText().strip() if mode == "existing_mmvii"
                    else self.tiep_out_edit.text().strip() or "Studio")
        return sfm.AlignConfig(
            image_pattern=self.pat_edit.text().strip() or r".*",
            tiep_dir=tiep_dir,
            min_pair_points=self.min_pair_points.value() or None,
            calib_out=self.calib_edit.text().strip() or "CalibInit",
            rel_out=self.rel_edit.text().strip() or "RelInit",
            ori_out=self.ori_edit.text().strip() or "InitGlob",
            create_calib=self.cb_calib.isChecked(),
            run_gcp_abs_ori=self.cb_abs.isChecked(),
            gcp3d_dir=self.gcp3d_combo.currentText().strip(),
            gcp2d_dir=self.gcp2d_combo.currentText().strip(),
        )


# ---------------- 3. Clean Tie Points (Gradual Selection) ----------------

class CleanTiePointsDialog(QDialog):
    """Metashape 2.3.2 Tools -> Tie Points -> Clean Tie Points dialog."""

    def __init__(
        self,
        tp_set: tpmod.TiePointSet,
        ori: mmvii_ori.MMVIIOrientation,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Clean Tie Points — {tp_set.name} ({ori.name})")
        self.resize(540, 420)
        self.tp_set = tp_set
        self.ori = ori
        self.metrics = tpmod.compute_tiepoint_metrics(tp_set, ori)

        tri = [m for m in self.metrics if m.triangulated]
        errs = [m.reprojection_error_px for m in tri]
        uncs = [m.reconstruction_uncertainty for m in tri]
        med_e = float(np.median(errs)) if errs else float("nan")
        p95_e = float(np.percentile(errs, 95)) if errs else float("nan")
        med_u = float(np.median(uncs)) if uncs else float("nan")
        self.stats_label = QLabel(
            f"Tracks: {len(tp_set.tracks)} total, {len(tri)} triangulated against {ori.name}.\n"
            f"Reprojection error: median {med_e:.2f} px, p95 {p95_e:.2f} px  |  "
            f"Uncertainty median: {med_u:.1f}"
        )
        self.stats_label.setWordWrap(True)

        box = QGroupBox("Selection / Removal Criteria (Metashape 2.3.2)")
        grid = QGridLayout(box)

        self.cb_reproj = QCheckBox("Reprojection error > (px):")
        self.cb_reproj.setChecked(True)
        self.spin_reproj = QDoubleSpinBox()
        self.spin_reproj.setRange(0.05, 100.0)
        self.spin_reproj.setDecimals(2)
        self.spin_reproj.setSingleStep(0.1)
        self.spin_reproj.setValue(1.0)

        self.cb_unc = QCheckBox("Reconstruction uncertainty >:")
        self.cb_unc.setChecked(False)
        self.spin_unc = QDoubleSpinBox()
        self.spin_unc.setRange(1.0, 1000.0)
        self.spin_unc.setDecimals(1)
        self.spin_unc.setValue(25.0)

        self.cb_cnt = QCheckBox("Image count <:")
        self.cb_cnt.setChecked(False)
        self.spin_cnt = QSpinBox()
        self.spin_cnt.setRange(2, 50)
        self.spin_cnt.setValue(3)

        self.cb_pacc = QCheckBox("Projection accuracy >:")
        self.cb_pacc.setChecked(False)
        self.spin_pacc = QDoubleSpinBox()
        self.spin_pacc.setRange(1.0, 500.0)
        self.spin_pacc.setDecimals(1)
        self.spin_pacc.setValue(10.0)

        for r, (cb, sp) in enumerate((
            (self.cb_reproj, self.spin_reproj),
            (self.cb_unc, self.spin_unc),
            (self.cb_cnt, self.spin_cnt),
            (self.cb_pacc, self.spin_pacc),
        )):
            grid.addWidget(cb, r, 0)
            grid.addWidget(sp, r, 1)
            cb.toggled.connect(self._update_preview)
            sp.valueChanged.connect(self._update_preview)

        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)

        out_form = QFormLayout()
        self.out_name = QLineEdit(f"{tp_set.name}_clean")
        self.cb_import_mmvii = QCheckBox("Import cleaned tracks into MMVII (ImportTiePMul)")
        self.cb_import_mmvii.setChecked(True)
        out_form.addRow("Output tie-point set:", self.out_name)
        out_form.addRow(self.cb_import_mmvii)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Clean Tie Points")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(self.stats_label)
        lay.addWidget(box)
        lay.addWidget(self.preview_label)
        lay.addLayout(out_form)
        lay.addWidget(bb)

        self._update_preview()

    def filter_kwargs(self) -> dict:
        return {
            "max_reprojection_error_px": self.spin_reproj.value() if self.cb_reproj.isChecked() else None,
            "max_reconstruction_uncertainty": self.spin_unc.value() if self.cb_unc.isChecked() else None,
            "min_image_count": self.spin_cnt.value() if self.cb_cnt.isChecked() else None,
            "max_projection_accuracy": self.spin_pacc.value() if self.cb_pacc.isChecked() else None,
            "new_name": self.out_name.text().strip() or f"{self.tp_set.name}_clean",
        }

    def _update_preview(self):
        cleaned, summary = tpmod.filter_tiepoints(self.tp_set, self.metrics, **self.filter_kwargs())
        pct = (100.0 * summary.removed / summary.total_before) if summary.total_before else 0.0
        self.preview_label.setText(
            f"Preview: keep <b>{summary.kept}</b> / {summary.total_before} tracks "
            f"(remove <b>{summary.removed}</b>, {pct:.1f}%)."
        )
        self._last_cleaned = cleaned
        self._last_summary = summary

    def cleaned_result(self) -> tuple[tpmod.TiePointSet, tpmod.CleanSummary]:
        return self._last_cleaned, self._last_summary


# ---------------- 4. Optimize Cameras (MMVII OriBundleAdj) ----------------

class OptimizeCamerasDialog(QDialog):
    """Metashape 2.3.2 Optimize Cameras dialog mapped directly to MMVII OriBundleAdj."""

    def __init__(
        self,
        ori_names: Sequence[str],
        tiep_dirs: Sequence[str],
        gcp3d_sets: Sequence[str],
        gcp2d_sets: Sequence[str],
        *,
        topo_dirs: Sequence[str] = (),
        block_dirs: Sequence[str] = (),
        image_pattern: str = r".*\.(jpg|jpeg|tif|tiff|png)$",
        active_ori: str = "",
        control_names: Sequence[str] = (),
        check_names: Sequence[str] = (),
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Optimize Cameras (MMVII OriBundleAdj)")
        self.resize(680, 680)
        self.control_names = list(control_names)
        self.check_names = list(check_names)

        # ---- Orientations & Tie Points ----
        top_form = QFormLayout()
        self.pat_edit = QLineEdit(image_pattern)
        self.in_ori = QComboBox()
        self.in_ori.addItems(list(ori_names))
        if active_ori and active_ori in ori_names:
            self.in_ori.setCurrentText(active_ori)
        self.out_ori = QLineEdit(f"{self.in_ori.currentText() or 'Ori'}_BA")

        self.tiep_combo = QComboBox()
        self.tiep_combo.addItem("(none)", "")
        for d in tiep_dirs:
            self.tiep_combo.addItem(d, d)
        if tiep_dirs:
            self.tiep_combo.setCurrentIndex(1)

        self.spin_tp_sigma = QDoubleSpinBox()
        self.spin_tp_sigma.setRange(0.05, 50.0)
        self.spin_tp_sigma.setDecimals(2)
        self.spin_tp_sigma.setValue(1.0)
        self.spin_tp_thr = QDoubleSpinBox()
        self.spin_tp_thr.setRange(-1.0, 100.0)
        self.spin_tp_thr.setDecimals(2)
        self.spin_tp_thr.setSpecialValueText("off (-1)")
        self.spin_tp_thr.setValue(-1.0)

        top_form.addRow("Image pattern:", self.pat_edit)
        top_form.addRow("Input Orientation:", self.in_ori)
        top_form.addRow("Output Orientation:", self.out_ori)
        top_form.addRow("Tie Points (TPDir):", self.tiep_combo)
        tp_w_row = QHBoxLayout()
        tp_w_row.addWidget(QLabel("σ (px):"))
        tp_w_row.addWidget(self.spin_tp_sigma)
        tp_w_row.addWidget(QLabel("Threshold (px):"))
        tp_w_row.addWidget(self.spin_tp_thr)
        top_form.addRow("Tie-point weighting:", tp_w_row)

        # ---- Metashape 2.3.2 Intrinsic Parameter Checkboxes ----
        param_box = QGroupBox("Camera Calibration Parameters (checked = free, unchecked = frozen in PPFzCal)")
        pgrid = QGridLayout(param_box)
        defaults = sfm.OptimizeConfig()
        self.param_boxes: dict[str, QCheckBox] = {}
        for idx, (attr, mmvii_name, label) in enumerate(sfm.CALIB_PARAMS):
            cb = QCheckBox(f"{label} ({mmvii_name})")
            cb.setChecked(bool(getattr(defaults, attr)))
            cb.toggled.connect(self._update_preview)
            self.param_boxes[attr] = cb
            pgrid.addWidget(cb, idx // 4, idx % 4)
        self.lbl_freeze = QLabel()
        self.lbl_freeze.setStyleSheet("color: gray;")
        pgrid.addWidget(self.lbl_freeze, 3, 0, 1, 4)

        # ---- GCPs, Scale Bars, Rigid Rig & Solver ----
        gcp_box = QGroupBox("Ground Control, Scale Bars, Rigid Rig & Solver")
        gform = QFormLayout(gcp_box)
        self.cb_gcp = QCheckBox("Include GCPs in bundle adjustment")
        self.cb_gcp.setChecked(bool(gcp3d_sets and gcp2d_sets))
        self.cb_gcp.setEnabled(bool(gcp3d_sets and gcp2d_sets))
        self.gcp3d_combo = QComboBox()
        self.gcp3d_combo.addItems(list(gcp3d_sets))
        self.gcp2d_combo = QComboBox()
        self.gcp2d_combo.addItems(list(gcp2d_sets))
        self.spin_gcp3d = QDoubleSpinBox()
        self.spin_gcp3d.setRange(0.0, 10.0)
        self.spin_gcp3d.setDecimals(4)
        self.spin_gcp3d.setValue(0.02)
        self.spin_gcp2d = QDoubleSpinBox()
        self.spin_gcp2d.setRange(0.05, 20.0)
        self.spin_gcp2d.setDecimals(2)
        self.spin_gcp2d.setValue(0.5)

        self.cb_ctrl_only = QCheckBox(
            f"Use Control markers only ({len(self.control_names)} Control, "
            f"exclude {len(self.check_names)} Check)"
        )
        self.cb_ctrl_only.setChecked(bool(self.control_names and self.check_names))
        self.cb_ctrl_only.setEnabled(bool(self.control_names))

        self.topo_combo = QComboBox()
        self.topo_combo.addItem("(none)", "")
        for d in topo_dirs:
            self.topo_combo.addItem(d, d)

        self.block_combo = QComboBox()
        self.block_combo.addItem("(none)", "")
        for d in block_dirs:
            self.block_combo.addItem(d, d)

        self.cb_rtl = QCheckBox("Create RTL local tangent frame before BA (SysCoCreateRTL)")
        self.cb_rtl.setChecked(False)
        self.spin_iter = QSpinBox()
        self.spin_iter.setRange(1, 100)
        self.spin_iter.setValue(10)
        self.spin_lvm = QDoubleSpinBox()
        self.spin_lvm.setRange(0.0, 10.0)
        self.spin_lvm.setDecimals(6)
        self.spin_lvm.setValue(0.0001)

        gform.addRow(self.cb_gcp)
        r3 = QHBoxLayout()
        r3.addWidget(self.gcp3d_combo, 1)
        r3.addWidget(QLabel("σ 3D (m):"))
        r3.addWidget(self.spin_gcp3d)
        r2 = QHBoxLayout()
        r2.addWidget(self.gcp2d_combo, 1)
        r2.addWidget(QLabel("σ 2D (px):"))
        r2.addWidget(self.spin_gcp2d)
        gform.addRow("GCP 3D set:", r3)
        gform.addRow("GCP 2D (MesIm):", r2)
        gform.addRow(self.cb_ctrl_only)
        gform.addRow("Scale Bars (TopoDirIn):", self.topo_combo)
        gform.addRow("Rigid Rig (InInstrBlock):", self.block_combo)
        gform.addRow(self.cb_rtl)
        rs = QHBoxLayout()
        rs.addWidget(QLabel("Iterations:"))
        rs.addWidget(self.spin_iter)
        rs.addWidget(QLabel("LVM:"))
        rs.addWidget(self.spin_lvm)
        gform.addRow("Solver:", rs)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(95)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Optimize Cameras")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(top_form)
        lay.addWidget(param_box)
        lay.addWidget(gcp_box)
        lay.addWidget(QLabel("MMVII CLI command:"))
        lay.addWidget(self.preview)
        lay.addWidget(bb)

        for w in (self.pat_edit, self.out_ori):
            w.textChanged.connect(self._update_preview)
        for w in (self.in_ori, self.tiep_combo, self.gcp3d_combo, self.gcp2d_combo,
                  self.topo_combo, self.block_combo):
            w.currentTextChanged.connect(self._update_preview)
        for w in (self.spin_tp_sigma, self.spin_tp_thr, self.spin_gcp3d, self.spin_gcp2d,
                  self.spin_iter, self.spin_lvm):
            w.valueChanged.connect(self._update_preview)
        for cb in (self.cb_gcp, self.cb_ctrl_only, self.cb_rtl):
            cb.toggled.connect(self._update_preview)
        self._update_preview()

    def optimize_config(self) -> sfm.OptimizeConfig:
        use_gcp = self.cb_gcp.isChecked()
        gcp_filter = ""
        if use_gcp and self.cb_ctrl_only.isChecked() and self.control_names:
            gcp_filter = sfm.control_gcp_filter(self.control_names)
        kw = {attr: cb.isChecked() for attr, cb in self.param_boxes.items()}
        blk = str(self.block_combo.currentData() or "")
        return sfm.OptimizeConfig(
            image_pattern=self.pat_edit.text().strip() or r".*",
            in_ori=self.in_ori.currentText().strip(),
            out_ori=self.out_ori.text().strip() or "BA_Opt",
            tiep_dir=str(self.tiep_combo.currentData() or ""),
            tiep_sigma=self.spin_tp_sigma.value(),
            tiep_threshold=self.spin_tp_thr.value(),
            gcp3d_dir=self.gcp3d_combo.currentText().strip() if use_gcp else "",
            gcp3d_sigma=self.spin_gcp3d.value(),
            gcp2d_dir=self.gcp2d_combo.currentText().strip() if use_gcp else "",
            gcp2d_sigma=self.spin_gcp2d.value(),
            gcp_filter=gcp_filter,
            topo_dir=str(self.topo_combo.currentData() or ""),
            block_in_dir=blk,
            block_out_dir=f"{blk}_BA" if blk else "",
            create_rtl=self.cb_rtl.isChecked(),
            nb_iter=self.spin_iter.value(),
            lvm=self.spin_lvm.value(),
            **kw,
        )

    def _update_preview(self):
        use_gcp = self.cb_gcp.isChecked()
        for w in (self.gcp3d_combo, self.gcp2d_combo, self.spin_gcp3d, self.spin_gcp2d):
            w.setEnabled(use_gcp)
        self.cb_ctrl_only.setEnabled(use_gcp and bool(self.control_names))
        try:
            cfg = self.optimize_config()
            froz = sfm.freeze_pattern(cfg)
            self.lbl_freeze.setText(
                f"MMVII freeze regex: PPFzCal={froz}" if froz else "MMVII freeze regex: (none — all intrinsics free)"
            )
            lines = ["MMVII " + " ".join(s.args) for s in sfm.build_optimize_steps(cfg)]
            self.preview.setPlainText("\n".join(lines))
        except ValueError as e:
            self.preview.setPlainText(f"# {e}")
