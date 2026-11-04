"""Align Photos (the book's Fig. 6) and Build Products (ch. 2.1-3.2) dialogs, and the worker that
runs a Metashape job."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QGroupBox, QLabel, QMessageBox, QPlainTextEdit, QSpinBox,
                               QVBoxLayout)

from .. import metashape as ms

# Detect Markers choice -> AlignSettings.detect_targets
TARGETS = {"Off": "", "Auto (circular 12/14/16/20 bit)": "auto", "Circular 12 bit": "CircularTarget12bit",
           "Circular 14 bit": "CircularTarget14bit", "Circular 16 bit": "CircularTarget16bit",
           "Circular 20 bit": "CircularTarget20bit"}


class AlignDialog(QDialog):
    def __init__(self, bands: list[str], current_band: str, root: Path, crs_name: str, parent=None,
                 rig: list[str] | None = None, geotags: str = ""):
        """rig: bands that can be aligned together as one multispectral camera system. geotags:
        a summary of the project's PPK geotags, if any."""
        super().__init__(parent)
        self.setWindowTitle("Metashape ▸ Align Photos (reference)")
        self.root = root
        d = ms.AlignSettings()
        self.band = QComboBox()
        self.band.addItems(bands)
        if rig:
            self.band.addItem(ms.MULTISPECTRAL)
            self.band.setItemData(self.band.count() - 1, f"All of {', '.join(rig)} as one multi-camera system: "
                                  "products carry every band", Qt.ItemDataRole.ToolTipRole)
        if current_band in bands or (rig and current_band == ms.MULTISPECTRAL):
            self.band.setCurrentText(current_band)
        self.accuracy = QComboBox()
        self.accuracy.addItems(list(ms.ACCURACY))
        self.accuracy.setCurrentText(d.accuracy)
        self.generic = QCheckBox("Generic preselection")
        self.generic.setChecked(d.generic_preselection)
        self.reference = QCheckBox("Reference preselection (Source)")
        self.reference.setChecked(d.reference_preselection)
        self.keypoints = QSpinBox(maximum=1_000_000, singleStep=1000, value=d.keypoint_limit)
        self.keypoints_mpx = QSpinBox(maximum=1_000_000, singleStep=1000, value=d.keypoint_limit_per_mpx)
        self.tiepoints = QSpinBox(maximum=1_000_000, singleStep=1000, value=d.tiepoint_limit)
        self.guided = QCheckBox("Guided image matching")
        self.guided.setChecked(d.guided_matching)
        self.adaptive = QCheckBox("Adaptive camera model fitting")
        self.adaptive.setChecked(d.adaptive_fitting)
        self.quality = QDoubleSpinBox(minimum=0, maximum=1, singleStep=0.05, value=d.min_quality)
        self.quality.setSpecialValueText("off")
        self.optimize = QCheckBox("Optimize Cameras afterwards (default parameters)")
        self.optimize.setChecked(d.optimize)
        self.targets = QComboBox()
        self.targets.addItems(list(TARGETS))
        self.scalebars = QPlainTextEdit()
        self.scalebars.setPlaceholderText("One per line: marker marker distance [accuracy]\n"
                                          "e.g.  1 2 3.672   (= target 1 to target 2, metres)")
        self.scalebars.setMaximumHeight(70)
        self.targets.currentTextChanged.connect(lambda t: self.scalebars.setEnabled(TARGETS[t] != ""))
        self.scalebars.setEnabled(False)
        self.geotags = QCheckBox(f"Camera positions from PPK geotags ({geotags})" if geotags
                                 else "Camera positions from PPK geotags (none: Import ▸ PPK geotags)")
        self.geotags.setChecked(bool(geotags))
        self.geotags.setEnabled(bool(geotags))
        self.geotags.setToolTip("Replace the images' EXIF GPS with Studio-PPK/geotags.csv, with their accuracies")
        self.out_label = QLabel()
        self.band.currentTextChanged.connect(self._update_out)
        self._update_out()

        form = QFormLayout()
        form.addRow("Images (band)", self.band)
        form.addRow("", self.geotags)
        form.addRow("Accuracy", self.accuracy)
        form.addRow("", self.generic)
        form.addRow("", self.reference)
        form.addRow("Key point limit", self.keypoints)
        form.addRow("Key point limit per Mpx", self.keypoints_mpx)
        form.addRow("Tie point limit", self.tiepoints)
        form.addRow("", self.guided)
        form.addRow("", self.adaptive)
        form.addRow("Disable images with quality below", self.quality)
        form.addRow("Coded targets (Detect Markers)", self.targets)
        form.addRow("Scale bars", self.scalebars)
        form.addRow("", self.optimize)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Run Metashape")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"Defaults follow the book (ch. 1.2). Camera positions are converted to "
                             f"{crs_name} first.\nMetashape opens its window while it runs and uses a "
                             "licence seat."))
        lay.addLayout(form)
        lay.addWidget(self.out_label)
        lay.addWidget(bb)

    def _update_out(self):
        self.out_label.setText(f"Output: {ms.band_out_dir(self.root, self.band.currentText())}")

    def settings(self) -> ms.AlignSettings:
        return ms.AlignSettings(
            accuracy=self.accuracy.currentText(), generic_preselection=self.generic.isChecked(),
            reference_preselection=self.reference.isChecked(), keypoint_limit=self.keypoints.value(),
            keypoint_limit_per_mpx=self.keypoints_mpx.value(),
            tiepoint_limit=self.tiepoints.value(), guided_matching=self.guided.isChecked(),
            adaptive_fitting=self.adaptive.isChecked(), min_quality=self.quality.value(),
            optimize=self.optimize.isChecked(), detect_targets=TARGETS[self.targets.currentText()])

    def scale_bars(self) -> list[ms.ScaleBar]:
        """Raises ValueError on a malformed line."""
        if not self.scalebars.isEnabled():
            return []
        return [ms.ScaleBar.parse(ln) for ln in self.scalebars.toPlainText().splitlines() if ln.strip()]

    def accept(self):
        try:
            self.scale_bars()
        except ValueError as e:
            QMessageBox.warning(self, "Scale bars", str(e))
            return
        super().accept()


class ProductsDialog(QDialog):
    """Build Dense Cloud, Build DEM (DSM, DTM), Build Orthomosaic and exports, in one run."""

    def __init__(self, label: str, align_dir: Path, multispectral: bool, georeferenced: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Metashape ▸ Build products")
        d = ms.ProductSettings()
        self.quality = QComboBox()
        self.quality.addItems(list(ms.QUALITY))
        self.quality.setCurrentText(d.quality)
        self.filtering = QComboBox()
        self.filtering.addItems(list(ms.FILTERING))
        self.filtering.setCurrentText(d.filtering)
        self.confidence = QSpinBox(minimum=0, maximum=50, value=d.min_confidence)
        self.confidence.setSpecialValueText("keep all")
        self.dsm = QCheckBox("DSM: all points, interpolation enabled")
        self.dsm.setChecked(d.dsm)
        self.dem_res = QDoubleSpinBox(minimum=0, maximum=100, decimals=3, singleStep=0.01, value=d.dem_resolution,
                                      suffix=" m")
        self.dem_res.setSpecialValueText("default")
        self.dtm = QCheckBox("DTM: Classify Ground Points, then a DEM of the ground class")
        self.dtm.setChecked(d.dtm)
        self.angle = QDoubleSpinBox(minimum=0, maximum=90, value=d.ground_max_angle, suffix=" °")
        self.distance = QDoubleSpinBox(minimum=0, maximum=100, decimals=2, value=d.ground_max_distance, suffix=" m")
        self.cell = QDoubleSpinBox(minimum=0.1, maximum=1000, value=d.ground_cell_size, suffix=" m")
        for w in (self.angle, self.distance, self.cell):
            w.setEnabled(d.dtm)
            self.dtm.toggled.connect(w.setEnabled)
        self.ortho = QCheckBox("Orthomosaic on the DSM, mosaic blending")
        self.ortho.setChecked(d.orthomosaic)
        self.ortho_res = QDoubleSpinBox(minimum=0, maximum=100, decimals=3, singleStep=0.01,
                                        value=d.ortho_resolution, suffix=" m")
        self.ortho_res.setSpecialValueText("default")
        self.seamlines = QCheckBox("Refine seamlines")
        self.seamlines.setChecked(d.refine_seamlines)
        self.holes = QCheckBox("Enable hole filling")
        self.holes.setChecked(d.fill_holes)
        self.reflectance = QCheckBox("Calibrate reflectance")
        self.reflectance.setChecked(multispectral)
        self.panels = QCheckBox("Reflectance panels (QR-coded, located automatically)")
        self.panels.setChecked(d.use_panels)
        self.sun = QCheckBox("Sun sensor (irradiance in the image metadata)")
        self.sun.setChecked(multispectral)
        for w in (self.panels, self.sun):
            w.setEnabled(multispectral)
            self.reflectance.toggled.connect(w.setEnabled)
        self.reflectance.setEnabled(multispectral)
        self.las = QCheckBox("Dense cloud to LAS (ch. 3.1)")
        self.las.setChecked(d.export_las)
        self.kmz = QCheckBox("Orthomosaic to Google Earth KMZ" + (" (NDVI palette)" if multispectral else ""))
        self.kmz.setChecked(d.export_kmz)
        if not georeferenced:
            for w in (self.dsm, self.dtm, self.ortho, self.kmz):
                w.setChecked(False)
                w.setEnabled(False)

        cloud = QFormLayout()
        cloud.addRow("Quality", self.quality)
        cloud.addRow("Depth filtering", self.filtering)
        cloud.addRow("Remove points with confidence below", self.confidence)
        dem = QFormLayout()
        dem.addRow(self.dsm)
        dem.addRow(self.dtm)
        dem.addRow("   Max angle", self.angle)
        dem.addRow("   Max distance", self.distance)
        dem.addRow("   Cell size", self.cell)
        dem.addRow("Resolution", self.dem_res)
        ortho = QFormLayout()
        ortho.addRow(self.ortho)
        ortho.addRow("Pixel size", self.ortho_res)
        ortho.addRow(self.seamlines)
        ortho.addRow(self.holes)
        ms_form = QFormLayout()
        ms_form.addRow(self.reflectance)
        ms_form.addRow(self.panels)
        ms_form.addRow(self.sun)
        exp = QFormLayout()
        exp.addRow(self.las)
        exp.addRow(self.kmz)
        exp.addRow(QLabel("GeoTIFFs of the DEMs, orthomosaic" + (" and NDVI" if multispectral else "")
                          + " are always written."))

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Run Metashape")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"From the {label} alignment. The book (ch. 2.1) says to set the quality as high "
                             "as the hardware allows;\nUltra high on hundreds of images can take many hours."
                             + ("" if georeferenced else "\nNot georeferenced: point cloud only.")))
        for title, form in (("Dense point cloud (ch. 2.1)", cloud), ("Digital elevation models (ch. 2.2)", dem),
                            ("Orthomosaic (ch. 2.3)", ortho), ("Multispectral", ms_form), ("Export (part 3)", exp)):
            box = QGroupBox(title)
            box.setLayout(form)
            lay.addWidget(box)
        lay.addWidget(QLabel(f"Output: {ms.products_dir(align_dir)}"))
        lay.addWidget(bb)

    def settings(self) -> ms.ProductSettings:
        return ms.ProductSettings(
            quality=self.quality.currentText(), filtering=self.filtering.currentText(),
            min_confidence=self.confidence.value(), dsm=self.dsm.isChecked(), dem_resolution=self.dem_res.value(),
            dtm=self.dtm.isChecked(), ground_max_angle=self.angle.value(),
            ground_max_distance=self.distance.value(), ground_cell_size=self.cell.value(),
            orthomosaic=self.ortho.isChecked(), ortho_resolution=self.ortho_res.value(),
            refine_seamlines=self.seamlines.isChecked(), fill_holes=self.holes.isChecked(),
            reflectance=self.reflectance.isChecked() and self.reflectance.isEnabled(),
            use_panels=self.panels.isChecked(), use_sun_sensor=self.sun.isChecked(),
            export_las=self.las.isChecked(), export_kmz=self.kmz.isChecked())


class AlignWorker(QObject):
    """Runs a Metashape job (ms.align by default, or ms.build_products) in a thread; log lines and
    the outcome come back as signals."""
    log = Signal(str)
    finished = Signal(object)  # AlignResult or ProductsResult
    failed = Signal(str, str)  # message, log

    def __init__(self, fn=None, **kwargs):
        super().__init__()
        self.fn = fn or ms.align
        self.kwargs = kwargs
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            res = self.fn(**self.kwargs, on_log=self.log.emit, cancelled=lambda: self._cancel)
        except ms.MetashapeError as e:
            self.failed.emit(str(e), e.log)
        except Exception as e:  # missing binary, bad CRS, ...
            self.failed.emit(f"{type(e).__name__}: {e}", getattr(e, "log", ""))
        else:
            self.finished.emit(res)


def start_worker(worker: AlignWorker, parent: QObject) -> QThread:
    th = QThread(parent)
    worker.moveToThread(th)
    th.started.connect(worker.run)
    worker.finished.connect(th.quit)
    worker.failed.connect(th.quit)
    th.finished.connect(th.deleteLater)
    th.start()
    return th
