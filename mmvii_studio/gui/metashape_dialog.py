"""Align Photos dialog (the book's Workflow ▸ Align Photos, Fig. 6) and the worker that runs it."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QLabel, QMessageBox, QPlainTextEdit, QSpinBox, QVBoxLayout)

from .. import metashape as ms

# Detect Markers choice -> AlignSettings.detect_targets
TARGETS = {"Off": "", "Auto (circular 12/14/16/20 bit)": "auto", "Circular 12 bit": "CircularTarget12bit",
           "Circular 14 bit": "CircularTarget14bit", "Circular 16 bit": "CircularTarget16bit",
           "Circular 20 bit": "CircularTarget20bit"}


class AlignDialog(QDialog):
    def __init__(self, bands: list[str], current_band: str, root: Path, crs_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Metashape ▸ Align Photos (reference)")
        self.root = root
        d = ms.AlignSettings()
        self.band = QComboBox()
        self.band.addItems(bands)
        if current_band in bands:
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
        self.out_label = QLabel()
        self.band.currentTextChanged.connect(self._update_out)
        self._update_out()

        form = QFormLayout()
        form.addRow("Images", self.band)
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


class AlignWorker(QObject):
    """Runs ms.align in a thread; log lines and the outcome come back as signals."""
    log = Signal(str)
    finished = Signal(object)  # AlignResult
    failed = Signal(str, str)  # message, log

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            res = ms.align(**self.kwargs, on_log=self.log.emit, cancelled=lambda: self._cancel)
        except ms.MetashapeError as e:
            self.failed.emit(str(e), e.log)
        except Exception as e:  # missing binary, bad CRS, ...
            self.failed.emit(f"{type(e).__name__}: {e}", "")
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
