"""Ortho ▸ Orthorectify: Studio's own differential rectification of the aligned images on a DEM
(GEOM 3071 week 9), as opposed to Metashape's Build Orthomosaic."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QLabel, QLineEdit, QVBoxLayout)

from .. import ortho

OTHER = "Other GeoTIFF…"
PLANE = "Level plane (no DEM: rectification only)"


class OrthoDialog(QDialog):
    def __init__(self, label: str, dems: list[tuple[str, Path]], units: str, start_dir: Path, parent=None,
                 *, bands: list[str] | None = None, has_reflectance: bool = False):
        """dems: (name, GeoTIFF) of the elevation models at hand, e.g. Studio / Metashape DSM and DTM."""
        super().__init__(parent)
        self.setWindowTitle("Ortho ▸ Orthorectify")
        self.dems = dict(dems)
        self.start_dir = start_dir
        self.other: Path | None = None
        ms_bands = [b for b in (bands or []) if b != "RGB"]
        self._has_ms = len(ms_bands) >= 2
        d = ortho.OrthoSettings()
        self.dem = QComboBox()
        self.dem.addItems(list(self.dems) + [OTHER, PLANE])
        self.dem.activated.connect(self._dem_chosen)
        self.dem_note = QLabel()
        self.dem_note.setWordWrap(True)
        self.offset = QDoubleSpinBox(minimum=-1000, maximum=1000, decimals=3, value=d.height_offset, suffix=f" {units}")
        self.height = QDoubleSpinBox(minimum=-1000, maximum=10000, decimals=2, value=d.height, suffix=f" {units}")
        self.resolution = QDoubleSpinBox(minimum=0, maximum=100, decimals=3, singleStep=0.01, value=d.resolution,
                                         suffix=f" {units}")
        self.resolution.setSpecialValueText("images' median GSD")
        self.resampling = QComboBox()
        self.resampling.addItems(ortho.RESAMPLING)
        self.resampling.setCurrentText(d.resampling)
        self.cb_occlusion = QCheckBox("True-ortho occlusion check (reject DEM-occluded rays)")
        self.cb_occlusion.setChecked(d.occlusion_check)
        self.cb_color_balance = QCheckBox("Color balancing across seamlines (per-camera gain)")
        self.cb_color_balance.setChecked(d.color_balance)

        self.cb_multispectral = QCheckBox(
            f"Multispectral rig — orthorectify all {len(ms_bands)} bands ({', '.join(ms_bands)}) on shared seamlines"
            if self._has_ms else "Multispectral rig (requires ≥2 spectral bands)"
        )
        self.cb_multispectral.setChecked(self._has_ms)
        self.cb_multispectral.setEnabled(self._has_ms)
        self.cb_multispectral.toggled.connect(self._update)

        self.cb_use_reflectance = QCheckBox("Use calibrated reflectance TIFFs (Studio-Reflectance/)")
        self.cb_use_reflectance.setChecked(self._has_ms and has_reflectance)
        self.cb_use_reflectance.setEnabled(self._has_ms)

        default_indices: list[str] = []
        if {"NIR", "Red"} <= set(ms_bands):
            default_indices.append("NDVI")
        if {"NIR", "RedEdge"} <= set(ms_bands):
            default_indices.append("NDRE")
        if {"NIR", "Green"} <= set(ms_bands):
            default_indices.append("GNDVI")
        self.indices_edit = QLineEdit(", ".join(default_indices))
        self.indices_edit.setPlaceholderText("e.g. NDVI, NDRE, GNDVI, SAVI, or Custom=(NIR-Red)/(NIR+Red)")

        self.plane_combo = QComboBox()
        for key, title in ortho.PLANAR_PRESETS:
            self.plane_combo.addItem(title, key)
        self.plane_combo.currentIndexChanged.connect(self._update)

        form = QFormLayout()
        form.addRow("Projection plane", self.plane_combo)
        form.addRow("Elevation model", self.dem)
        form.addRow("", self.dem_note)
        form.addRow("Add to DEM heights", self.offset)
        form.addRow("Plane height", self.height)
        form.addRow("Pixel size", self.resolution)
        form.addRow("Resampling", self.resampling)
        form.addRow("True-Ortho", self.cb_occlusion)
        form.addRow("Radiometry", self.cb_color_balance)
        if self._has_ms:
            form.addRow("Multispectral", self.cb_multispectral)
            form.addRow("Reflectance", self.cb_use_reflectance)
            form.addRow("Spectral indices", self.indices_edit)
        form.addRow("Seamlines", QLabel("Nearest nadir (editable afterward via Products ▸ Draw Patch)"))
        about = QLabel(
            f"Projects every ground cell of the elevation model (or a vertical/angled facade plane) into the {label} "
            "images with their poses and calibration, and resamples the nearest-nadir visible image there. Enable "
            "True-ortho occlusion check on a DSM to avoid double-mapped walls and trees; enable Color balancing to "
            "equalize exposure differences across flight lines.")
        about.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(about)
        lay.addWidget(buttons)
        self._update()

    def _dem_chosen(self):
        if self.dem.currentText() == OTHER:
            f, _ = QFileDialog.getOpenFileName(self, "Elevation model (GeoTIFF in the project CRS)",
                                               str(self.start_dir), "GeoTIFF (*.tif *.tiff)")
            if f:
                self.other = Path(f)
            elif not self.other:
                self.dem.setCurrentIndex(0)
        self._update()

    def _update(self):
        plane_key = str(self.plane_combo.currentData() or "top_xy")
        is_facade = plane_key != "top_xy"
        choice = self.dem.currentText()
        plane = (choice == PLANE) or is_facade
        self.dem.setEnabled(not is_facade)
        self.height.setEnabled(plane)
        self.offset.setEnabled(not plane)
        self.cb_occlusion.setEnabled(not plane)
        ms_on = (not is_facade) and self._has_ms and self.cb_multispectral.isChecked()
        self.cb_multispectral.setEnabled(self._has_ms and not is_facade)
        self.cb_use_reflectance.setEnabled(ms_on)
        self.indices_edit.setEnabled(ms_on)
        path = self._dem_path()
        if is_facade:
            self.dem_note.setText(f"Planar facade projection ({self.plane_combo.currentText()}); relief depth auto-built if a dense PLY is loaded.")
        else:
            self.dem_note.setText(str(path) if path else ("Relief displacement is not corrected"
                                                          if plane else "Choose a GeoTIFF"))

    def accept(self):
        plane_key = str(self.plane_combo.currentData() or "top_xy")
        if plane_key == "top_xy" and self.dem.currentText() != PLANE and self._dem_path() is None:
            self._dem_chosen()
            return
        super().accept()

    def _dem_path(self) -> Path | None:
        choice = self.dem.currentText()
        if choice == OTHER:
            return self.other
        return self.dems.get(choice)

    def settings(self) -> ortho.OrthoSettings:
        plane_key = str(self.plane_combo.currentData() or "top_xy")
        is_facade = plane_key != "top_xy"
        choice = self.dem.currentText()
        plane = (choice == PLANE) or is_facade
        if is_facade:
            label = f"planar_{plane_key}"
        else:
            label = "plane" if plane else (self.other.stem if choice == OTHER and self.other else choice)
        ms_on = (not is_facade) and self._has_ms and self.cb_multispectral.isChecked()
        idxs = tuple(t.strip() for t in self.indices_edit.text().split(",") if t.strip()) if ms_on else ()
        return ortho.OrthoSettings(
            dem=None if plane else self._dem_path(),
            dem_label=label,
            height=self.height.value(),
            height_offset=0.0 if plane else self.offset.value(),
            resolution=self.resolution.value(),
            resampling=self.resampling.currentText(),
            occlusion_check=(not plane) and self.cb_occlusion.isChecked(),
            color_balance=self.cb_color_balance.isChecked(),
            multispectral=ms_on,
            use_reflectance=ms_on and self.cb_use_reflectance.isChecked(),
            spectral_indices=idxs,
            projection_plane=plane_key,
        )
