"""PPK geotags ▸ Process with RTKLIB: the drone's trajectory from its RINEX observations and a base
station's, with rnx2rtkp (in place of Emlid Studio)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from .. import rtklib
from .metashape_dialog import AlignWorker, start_worker


def guess_rover(mrk: str) -> str:
    """The drone's observation file beside its Timestamp.MRK (DJI: ..._PPKOBS.obs)."""
    if not mrk or not Path(mrk).parent.is_dir():
        return ""
    folder = Path(mrk).parent
    found = sorted(folder.glob("*PPKOBS.obs")) or sorted(folder.glob("*.obs")) or sorted(folder.glob("*.[0-9][0-9][oO]"))
    return str(found[0]) if found else ""


class RtklibDialog(QDialog):
    def __init__(self, root: Path, settings: dict | None = None, mrk: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("PPK ▸ Process with RTKLIB (rnx2rtkp)")
        self.root = Path(root)
        self.result: rtklib.RtklibResult | None = None
        self.thread = self.worker = None
        s = settings or {}
        self.exe = QLineEdit(s.get("exe", ""))
        self.exe.setPlaceholderText(rtklib.find_rnx2rtkp() or "rnx2rtkp not found on PATH")
        self.rover = QLineEdit(s.get("rover") or guess_rover(mrk))
        self.base = QLineEdit(s.get("base", ""))
        self.lat, self.lon = QLineEdit(s.get("lat", "")), QLineEdit(s.get("lon", ""))
        self.lat.setPlaceholderText('e.g. N54° 04\' 53.229907" or 54.0814528')
        self.lon.setPlaceholderText('e.g. W128° 36\' 23.875607" or -128.6066321')
        self.height = self._spin(s.get("h", 0.0), -500, 9000)
        self.antenna = self._spin(s.get("antenna_height", 0.0), 0, 100)
        self.mask = self._spin(s.get("elevation_mask", 15.0), 0, 60, 1, " °")
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        for e in (self.rover, self.base):
            e.editingFinished.connect(self._inspect)
        from_header = QPushButton("From base RINEX header")
        from_header.setToolTip("The receiver's approximate position (metres off) and its antenna height")
        from_header.clicked.connect(self._from_header)

        form = QFormLayout()
        form.addRow("rnx2rtkp", self._row(self.exe, "rnx2rtkp executable", "All files (*)"))
        form.addRow("Drone observations", self._row(self.rover, "Drone RINEX observations",
                                                    "RINEX (*.obs *.??o *.rnx);;All files (*)"))
        form.addRow("Base observations", self._row(self.base, "Base RINEX observations",
                                                   "RINEX (*.obs *.??o *.rnx);;All files (*)"))
        form.addRow("Base latitude", self.lat)
        form.addRow("Base longitude", self.lon)
        form.addRow("Base ellipsoidal height", self.height)
        form.addRow("Base antenna height", self.antenna)
        form.addRow("", from_header)
        form.addRow("Elevation mask", self.mask)
        about = QLabel("The base coordinates are those of the mark: ellipsoidal height, not orthometric (CGVD2013 "
                       "H + geoid N, e.g. from NRCan GPS·H). The antenna height is from the mark to the antenna "
                       "reference point. The trajectory is in the base coordinates' frame. Navigation files are "
                       "taken from the two observation folders.")
        about.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.run_btn = self.buttons.addButton("Process", QDialogButtonBox.ButtonRole.ActionRole)
        self.run_btn.clicked.connect(self.run)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(about)
        lay.addWidget(self.info)
        lay.addWidget(self.log, 1)
        lay.addWidget(self.buttons)
        self.resize(720, 560)
        self._inspect()

    @staticmethod
    def _spin(value, lo, hi, decimals=4, suffix=" m"):
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSuffix(suffix)
        sp.setValue(float(value))
        return sp

    def _row(self, edit, title, filt):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = QPushButton("Browse…")
        b.clicked.connect(lambda: self._browse(edit, title, filt))
        h.addWidget(b)
        return w

    def _browse(self, edit, title, filt):
        f, _ = QFileDialog.getOpenFileName(self, title, edit.text() or str(self.root), filt)
        if f:
            edit.setText(f)
            self._inspect()

    def _headers(self):
        rov, base = self.rover.text().strip(), self.base.text().strip()
        return (rtklib.read_header(Path(rov)) if rov else None), (rtklib.read_header(Path(base)) if base else None)

    def _inspect(self):
        """Show what the two files hold and what will be processed."""
        try:
            rov, base = self._headers()
        except rtklib.RtklibError as e:
            self.info.setText(f"<b>Cannot read:</b> {e}")
            return
        lines = []
        for name, h in (("Drone", rov), ("Base", base)):
            if h:
                systems = ", ".join(rtklib.SYSTEM_NAMES.get(s, s) for s in sorted(h.systems))
                lines.append(f"{name}: RINEX {h.version:g}, {systems}; {h.first} to {h.last}"
                             + (f"; {h.marker}, {h.antenna_type}" if name == "Base" and h.marker else ""))
        if rov and base:
            try:
                opt = rtklib.options_for(rov, base, rtklib.BaseStation(0, 0, 0))
                lines.append("Processed: " + ", ".join(rtklib.SYSTEM_NAMES[s] for s in sorted(opt.systems))
                             + (", L1+L2" if opt.dual_frequency else ", L1 only"))
            except rtklib.RtklibError as e:
                lines.append(f"<b>{e}</b>")
            navs = rtklib.nav_files(Path(self.rover.text()), Path(self.base.text()))
            lines.append("Navigation: " + (", ".join(n.name for n in navs) or "<b>none found</b>"))
        self.info.setText("<br>".join(lines))

    def _from_header(self):
        try:
            _, base = self._headers()
        except rtklib.RtklibError as e:
            self.info.setText(f"<b>Cannot read:</b> {e}")
            return
        llh = base.approx_llh() if base else None
        if not llh:
            self.info.setText("The base RINEX header has no approximate position.")
            return
        self.lat.setText(f"{llh[0]:.9f}")
        self.lon.setText(f"{llh[1]:.9f}")
        self.height.setValue(llh[2])
        self.antenna.setValue(base.antenna_height)
        self.log.appendPlainText("Base position from the RINEX header: approximate (often metres off). "
                                 "Replace it with the surveyed coordinates for an absolute solution.")

    def settings(self) -> dict:
        return {"exe": self.exe.text().strip(), "rover": self.rover.text().strip(), "base": self.base.text().strip(),
                "lat": self.lat.text().strip(), "lon": self.lon.text().strip(), "h": self.height.value(),
                "antenna_height": self.antenna.value(), "elevation_mask": self.mask.value()}

    def run(self):
        try:
            rov, base = self._headers()
            if not (rov and base):
                raise rtklib.RtklibError("Choose the drone and base observation files")
            station = rtklib.BaseStation(rtklib.parse_angle(self.lat.text()), rtklib.parse_angle(self.lon.text()),
                                         self.height.value(), self.antenna.value())
            opt = rtklib.options_for(rov, base, station, elevation_mask=self.mask.value())
        except (rtklib.RtklibError, ValueError) as e:
            self.log.appendPlainText(f"Error: {e}")
            return
        rover_path, base_path = Path(self.rover.text().strip()), Path(self.base.text().strip())
        self.worker = AlignWorker(rtklib.process, rover=rover_path, base=base_path,
                                  navs=rtklib.nav_files(rover_path, base_path),
                                  out_pos=rtklib.output_path(self.root, rover_path), options=opt,
                                  exe=self.exe.text().strip() or None)
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.finished.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.run_btn.setEnabled(False)
        self.thread = start_worker(self.worker, self)

    def _done(self, res: rtklib.RtklibResult):
        self.result = res
        self.run_btn.setEnabled(True)
        self.accept()

    def _failed(self, message: str, log: str):
        self.run_btn.setEnabled(True)
        self.log.appendPlainText(f"Error: {message}")
        if log:
            self.log.appendPlainText(log[-3000:])

    def reject(self):
        if self.worker is not None and self.run_btn.isEnabled() is False:
            self.worker.cancel()
        super().reject()
