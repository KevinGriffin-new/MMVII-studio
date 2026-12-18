"""Cameras & lenses tab: one row per camera model / band, and for the selected row its sensor,
field of view, ground sampling distance, spectral band, and the factory (XMP) and Metashape
calibrations side by side with their radial distortion curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import lens as lensmod

COLUMNS = ["Make", "Model", "Band", "Width", "Height", "Focal (mm)", "35 mm equiv.", "Pixel (µm)", "Images"]


def _fmt(v, nd=2, unit=""):
    return "—" if v is None else f"{v:.{nd}f}{unit}"


class LensView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.root: Path | None = None
        self.rows: list[dict] = []
        self.sensors: list[tuple[dict, Path]] = []  # Metashape calibrations of the loaded result
        self.ms_label = ""
        self.mmvii_label = ""
        self.mmvii_calibs: dict[str, lensmod.Calibration] = {}
        self.info: lensmod.LensInfo | None = None

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._selected)

        self.height_m = QDoubleSpinBox(minimum=0, maximum=10000, decimals=1, singleStep=5, suffix=" m")
        self.height_m.setSpecialValueText("enter")
        self.height_m.valueChanged.connect(self._update_coverage)
        self.height_note = QLabel()
        self.labels = {k: QLabel() for k in ("sensor", "focal", "fov", "gsd", "footprint", "band", "notes")}
        for lab in self.labels.values():
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lab.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Sensor", self.labels["sensor"])
        form.addRow("Focal length", self.labels["focal"])
        form.addRow("Field of view (H × V, diag.)", self.labels["fov"])
        h = QHBoxLayout()
        h.addWidget(self.height_m)
        h.addWidget(self.height_note, 1)
        form.addRow("Flying height above ground", h)
        form.addRow("Ground sampling distance", self.labels["gsd"])
        form.addRow("Image footprint", self.labels["footprint"])
        form.addRow("Spectral band", self.labels["band"])
        form.addRow("", self.labels["notes"])

        self.params = QTableWidget(0, 1)
        self.params.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.params.verticalHeader().setVisible(False)
        self.params.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.figure = Figure(figsize=(4, 3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)

        details = QWidget()
        dl = QHBoxLayout(details)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(QLabel("Calibration (pixels; cx, cy from the image centre; Metashape's frame model)"))
        left.addWidget(self.params, 1)
        dl.addLayout(left, 1)
        dl.addWidget(self.canvas, 1)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(details)
        split.setSizes([180, 500])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    def set_cameras(self, root: Path, rows: list[dict]):
        """rows: Project.cameras_summary()."""
        cur = self.table.currentRow()
        self.root, self.rows = root, rows
        self.table.setRowCount(len(rows))
        for r, c in enumerate(rows):
            vals = [c["make"], c["model"], c["band"], c["width"], c["height"], c["focal_mm"], c["focal_35mm"],
                    round(c["pixel_size_mm"] * 1000, 2) if c["pixel_size_mm"] else None, c["count"]]
            for k, v in enumerate(vals):
                # "—" = not in the image metadata (e.g. early MicaSense firmware writes no Make/Model)
                self.table.setItem(r, k, QTableWidgetItem("—" if v in (None, "") else str(v)))
        if rows:
            self.table.selectRow(min(max(cur, 0), len(rows) - 1))
        else:
            self._show(None)

    def set_metashape(self, label: str, sensors: list[tuple[dict, Path]]):
        """Calibrations of the Metashape result shown in the Metashape tab."""
        self.ms_label, self.sensors = label, sensors
        self._selected()

    def set_mmvii(self, label: str, calibs: dict[str, lensmod.Calibration]):
        """Calibrations of the active MMVII orientation folder."""
        self.mmvii_label = label
        self.mmvii_calibs = dict(calibs)
        self._selected()

    def _selected(self):
        r = self.table.currentRow()
        if not (0 <= r < len(self.rows)) or self.root is None:
            self._show(None)
            return
        c = self.rows[r]
        try:
            info = lensmod.read_lens(self.root / c["example"], c["focal_mm"], c["pixel_size_mm"], c["focal_35mm"],
                                     c["band"], c.get("band_index"))
        except OSError as e:
            info = lensmod.LensInfo(c["width"] or 0, c["height"] or 0, c["focal_mm"], c["pixel_size_mm"],
                                    c["focal_35mm"], c["band"], notes=[f"Cannot read {c['example']}: {e}"])
        self._show(info, c)

    def _show(self, info: lensmod.LensInfo | None, row: dict | None = None):
        self.info = info
        if info is None:
            for lab in self.labels.values():
                lab.setText("")
            self.params.setRowCount(0)
            self.figure.clear()
            self.canvas.draw_idle()
            return
        sensor = info.sensor_mm
        self.labels["sensor"].setText(f"{info.width} × {info.height} px" + (
            f", {sensor[0]:.2f} × {sensor[1]:.2f} mm ({info.pixel_mm * 1000:.2f} µm pixels)" if sensor else
            ", pixel size unknown"))
        f = info.focal_px
        self.labels["focal"].setText(", ".join(x for x in (
            _fmt(info.focal_mm, 2, " mm") if info.focal_mm else "", _fmt(f, 1, " px") if f else "",
            f"{info.focal_35mm:g} mm (35 mm equiv.)" if info.focal_35mm else "") if x) or "unknown")
        fov = info.fov_deg()
        self.labels["fov"].setText(f"{fov[0]:.1f}° × {fov[1]:.1f}°, {fov[2]:.1f}°" if fov else "—")
        if info.wavelength_nm:
            self.labels["band"].setText(f"{info.band or '?'}: {info.wavelength_nm:g} nm" +
                                        (f" ± {info.fwhm_nm / 2:g} nm (FWHM {info.fwhm_nm:g} nm)" if info.fwhm_nm else "")
                                        + f" — {info.wavelength_source}")
        else:
            self.labels["band"].setText(info.band or "—")

        # default flying height: DJI relative altitude, else the span of GPS altitudes
        height, note = (row or {}).get("rel_alt"), "DJI relative altitude (median)"
        if not height and row and row.get("alt_span") and row["alt_span"] > 5:
            height, note = row["alt_span"], "estimate: median minus lowest GPS altitude"
        self.height_m.blockSignals(True)
        self.height_m.setValue(round(height, 1) if height else 0)
        self.height_m.blockSignals(False)
        self.height_note.setText(note if height else "no altitude above ground in the metadata")
        self._update_coverage()

        cals = [c for c in (self._nominal(info), info.factory, self._mmvii(info),
                            self._metashape(info, row)) if c is not None]
        self.params.setColumnCount(1 + len(cals))
        self.params.setHorizontalHeaderLabels(["Parameter"] + [c.source for c in cals])
        rows = lensmod.param_rows(cals)
        self.params.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for k, v in enumerate(vals):
                text = v if k == 0 else (f"{v:.2f}" if vals[0] in ("f", "cx", "cy") else f"{v:.6g}")
                self.params.setItem(r, k, QTableWidgetItem(text))
        notes = list(info.notes)
        if self.ms_label and not any(c.source.startswith("Metashape") for c in cals):
            notes.append(f"No Metashape calibration of this camera in the {self.ms_label} result.")
        elif not self.ms_label and not self.mmvii_label:
            notes.append("Load an MMVII orientation or run Metashape ▸ Align photos to compare calibrations.")
        self.labels["notes"].setText("\n".join(notes))
        self._plot(cals)

    def _nominal(self, info: lensmod.LensInfo):
        f = info.focal_px
        return lensmod.Calibration("Nominal (EXIF)", info.width, info.height, f) if f else None

    def _mmvii(self, info: lensmod.LensInfo):
        if not self.mmvii_calibs:
            return None
        c = lensmod.match_mmvii_calibration(self.mmvii_calibs, info.band, info.width, info.height)
        if c is None:
            return None
        copy = lensmod.Calibration(
            f"MMVII ({self.mmvii_label})" if self.mmvii_label else c.source,
            c.width, c.height, c.f, c.cx, c.cy, c.k1, c.k2, c.k3, c.k4, c.p1, c.p2, c.b1, c.b2,
        )
        return copy

    def _metashape(self, info: lensmod.LensInfo, row: dict | None):
        path = lensmod.match_sensor(self.sensors, info.band, info.width, info.height)
        if path is None:
            return None
        try:
            c = lensmod.read_metashape_calibration(path)
        except (OSError, ValueError) as e:
            self.labels["notes"].setText(f"Cannot read {path}: {e}")
            return None
        c.source = f"Metashape ({self.ms_label})"
        return c

    def _update_coverage(self):
        info, h = self.info, self.height_m.value()
        g = info.gsd_m(h) if info else None
        fp = info.footprint_m(h) if info else None
        self.labels["gsd"].setText(f"{g * 100:.2f} cm/px" if g else "—")
        self.labels["footprint"].setText(f"{fp[0]:.1f} × {fp[1]:.1f} m" if fp else "—")

    def _plot(self, cals: list[lensmod.Calibration]):
        self.figure.clear()
        ax = self.figure.add_subplot()
        drawn = False
        for c in cals:
            if not any((c.k1, c.k2, c.k3, c.k4)):
                continue
            r = np.linspace(0, c.corner_radius, 200)
            ax.plot(r, c.radial_px(r), label=c.source)
            drawn = True
        if cals:
            ax.axvline(cals[0].width / 2, color="0.6", lw=0.8, ls=":")
            ax.axvline(cals[0].corner_radius, color="0.6", lw=0.8, ls="--")
            ax.set_xlim(0, cals[0].corner_radius * 1.02)
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_xlabel("Radius from principal point (px)  ⋯ image edge, -- corner")
        ax.set_ylabel("Radial distortion (px)")
        ax.set_title("Radial distortion" if drawn else "No distortion coefficients known")
        if drawn:
            ax.legend(fontsize=8)
        self.canvas.draw_idle()
