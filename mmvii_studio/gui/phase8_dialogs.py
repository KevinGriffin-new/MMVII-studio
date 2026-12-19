"""Dialogs for Phase 8A: Camera Reference CSV + GNSS antenna offset & Background Image Masks."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
    QVBoxLayout,
)

from .. import camera_ref as camrefmod
from .. import masks as masksmod
from .crs_widget import CRSEdit


class ImportCameraRefDialog(QDialog):
    """Import external Camera Reference CSV/TXT with optional GNSS antenna lever-arm offset."""

    def __init__(self, root: Path, default_crs: str = "EPSG:4326", parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self.setWindowTitle("Import Camera Reference CSV (with GNSS Offset)")
        self.resize(540, 0)

        self.csv_edit = QLineEdit()
        self.csv_edit.setPlaceholderText("Select CSV / TXT file with camera coordinates (name, x/lon, y/lat, z/alt, ...)")
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse_csv)
        csv_row = QHBoxLayout()
        csv_row.addWidget(self.csv_edit, 1)
        csv_row.addWidget(btn_browse)

        self.crs_edit = CRSEdit(default_crs, placeholder="e.g. EPSG:4326, EPSG:32610, or LOCAL")

        # GNSS antenna lever-arm offset (camera optical center -> GNSS antenna, body Right/Forward/Up)
        self.dx_spin = self._meter_spin(0.0)
        self.dy_spin = self._meter_spin(0.0)
        self.dz_spin = self._meter_spin(0.0)
        off_row = QHBoxLayout()
        off_row.addWidget(QLabel("Right dX (m):"))
        off_row.addWidget(self.dx_spin)
        off_row.addWidget(QLabel("Fwd dY (m):"))
        off_row.addWidget(self.dy_spin)
        off_row.addWidget(QLabel("Up dZ (m):"))
        off_row.addWidget(self.dz_spin)

        self.preview_lbl = QLabel("Pick a CSV file to preview detected columns.")
        self.preview_lbl.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Camera CSV", csv_row)
        form.addRow("Coordinate system", self.crs_edit)
        form.addRow("GNSS antenna offset", off_row)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Imports camera positions (and optional Yaw/Pitch/Roll and accuracies) from a separate "
            "CSV/TXT file into project images, subtracting the rotated GNSS lever-arm offset."
        ))
        lay.addLayout(form)
        lay.addWidget(self.preview_lbl)
        lay.addWidget(bb)

    @staticmethod
    def _meter_spin(val: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(-25.0, 25.0)
        s.setDecimals(4)
        s.setSingleStep(0.01)
        s.setValue(val)
        return s

    def _browse_csv(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select Camera Reference CSV", str(self.root),
            "Text / CSV files (*.csv *.txt *.tsv);;All files (*)",
        )
        if p:
            self.csv_edit.setText(p)
            self._update_preview(Path(p))

    def _update_preview(self, path: Path):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            spec = camrefmod.guess_camera_csv_spec(text)
            refs, warns = camrefmod.parse_camera_csv(text, spec=spec)
            cols = ", ".join(f"{k}=col {v + 1}" for k, v in spec.columns.items())
            self.preview_lbl.setText(
                f"Detected {len(refs)} camera row(s) ({cols})"
                + (f" — {len(warns)} skipped" if warns else ".")
            )
        except Exception as e:
            self.preview_lbl.setText(f"Could not parse CSV: {e}")

    def csv_path(self) -> Path | None:
        raw = self.csv_edit.text().strip()
        return Path(raw) if raw else None

    def src_crs(self) -> str:
        return self.crs_edit.text().strip() or "EPSG:4326"

    def gnss_offset(self) -> camrefmod.GnssOffset:
        return camrefmod.GnssOffset(
            dx_m=float(self.dx_spin.value()),
            dy_m=float(self.dy_spin.value()),
            dz_m=float(self.dz_spin.value()),
        )


class GenerateMasksDialog(QDialog):
    """Generate per-image binary foreground masks from a blank background photo (turntable workflow)."""

    def __init__(self, root: Path, parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self.setWindowTitle("Generate Masks from Background Image")
        self.resize(520, 0)

        self.bg_edit = QLineEdit()
        self.bg_edit.setPlaceholderText("Select blank background photo (e.g. empty turntable shot)")
        btn_bg = QPushButton("Browse…")
        btn_bg.clicked.connect(self._browse_bg)
        bg_row = QHBoxLayout()
        bg_row.addWidget(self.bg_edit, 1)
        bg_row.addWidget(btn_bg)

        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setRange(1.0, 200.0)
        self.tol_spin.setDecimals(1)
        self.tol_spin.setValue(28.0)

        self.shadow_cb = QCheckBox("Shadow-tolerant chromaticity mode (recommended for studio turntables)")
        self.shadow_cb.setChecked(True)

        self.open_spin = QSpinBox()
        self.open_spin.setRange(0, 32)
        self.open_spin.setValue(2)

        self.close_spin = QSpinBox()
        self.close_spin.setRange(0, 32)
        self.close_spin.setValue(4)

        self.largest_cb = QCheckBox("Keep largest foreground component only (drops background dust)")
        self.largest_cb.setChecked(False)

        form = QFormLayout()
        form.addRow("Background photo", bg_row)
        form.addRow("Difference tolerance (0–255)", self.tol_spin)
        form.addRow("Morphological open (px)", self.open_spin)
        form.addRow("Morphological close (px)", self.close_spin)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Diffs every project photo against a blank background shot and saves binary masks "
            "to Studio-Masks/<stem>_mask.png (255 = foreground, 0 = masked background)."
        ))
        lay.addLayout(form)
        lay.addWidget(self.shadow_cb)
        lay.addWidget(self.largest_cb)
        lay.addWidget(bb)

    def _browse_bg(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select Blank Background Photo", str(self.root),
            "Images (*.jpg *.jpeg *.png *.tif *.tiff);;All files (*)",
        )
        if p:
            self.bg_edit.setText(p)

    def background_path(self) -> Path | None:
        raw = self.bg_edit.text().strip()
        return Path(raw) if raw else None

    def config(self) -> masksmod.BackgroundMaskConfig:
        return masksmod.BackgroundMaskConfig(
            tolerance=float(self.tol_spin.value()),
            shadow_tolerant=bool(self.shadow_cb.isChecked()),
            morph_open_px=int(self.open_spin.value()),
            morph_close_px=int(self.close_spin.value()),
            keep_largest_component=bool(self.largest_cb.isChecked()),
        )
