"""Ortho ▸ Orthorectify: Studio's own differential rectification of the aligned images on a DEM
(GEOM 3071 week 9), as opposed to Metashape's Build Orthomosaic."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QLabel, QVBoxLayout)

from .. import ortho

OTHER = "Other GeoTIFF…"
PLANE = "Level plane (no DEM: rectification only)"


class OrthoDialog(QDialog):
    def __init__(self, label: str, dems: list[tuple[str, Path]], units: str, start_dir: Path, parent=None):
        """dems: (name, GeoTIFF) of the elevation models at hand, e.g. Metashape's DSM and DTM."""
        super().__init__(parent)
        self.setWindowTitle("Ortho ▸ Orthorectify")
        self.dems = dict(dems)
        self.start_dir = start_dir
        self.other: Path | None = None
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

        form = QFormLayout()
        form.addRow("Elevation model", self.dem)
        form.addRow("", self.dem_note)
        form.addRow("Add to DEM heights", self.offset)
        form.addRow("Plane height", self.height)
        form.addRow("Pixel size", self.resolution)
        form.addRow("Resampling", self.resampling)
        form.addRow("Seamlines", QLabel("Nearest nadir: each cell from the image whose centre is closest"))
        about = QLabel(
            f"Projects every ground cell of the elevation model into the {label} images with their Metashape "
            "poses and calibration, and resamples the nearest-nadir image there. A DTM gives a standard ortho; "
            "a DSM corrects buildings and trees too, but hidden ground is not detected (no occlusion test), "
            "so a true ortho shows duplicated edges where the DSM is steep. Cameras and DEM must use the same "
            "heights: for an orthometric DEM (e.g. LidarBC) and ellipsoidal cameras, add the geoid undulation.")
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
        choice = self.dem.currentText()
        plane = choice == PLANE
        self.height.setEnabled(plane)
        self.offset.setEnabled(not plane)
        path = self._dem_path()
        self.dem_note.setText(str(path) if path else ("Relief displacement is not corrected"
                                                      if plane else "Choose a GeoTIFF"))

    def accept(self):
        if self.dem.currentText() != PLANE and self._dem_path() is None:
            self._dem_chosen()
            return
        super().accept()

    def _dem_path(self) -> Path | None:
        choice = self.dem.currentText()
        if choice == OTHER:
            return self.other
        return self.dems.get(choice)

    def settings(self) -> ortho.OrthoSettings:
        choice = self.dem.currentText()
        plane = choice == PLANE
        label = "plane" if plane else (self.other.stem if choice == OTHER and self.other else choice)
        return ortho.OrthoSettings(dem=None if plane else self._dem_path(), dem_label=label,
                                   height=self.height.value(), height_offset=0.0 if plane else self.offset.value(),
                                   resolution=self.resolution.value(), resampling=self.resampling.currentText())
