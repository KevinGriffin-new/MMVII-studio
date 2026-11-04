"""Import ▸ PPK geotags: camera positions of DJI images from the drone's Timestamp.MRK file and,
optionally, a post-processed trajectory (Emlid Studio or RTKLIB .pos, or one processed here with
rnx2rtkp), as in GEOM 3071 Lab W8."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget)

from .. import ppk
from .rtklib_dialog import RtklibDialog

# Geographic CRSs a PPK solution is commonly in: that of the base station's coordinates
FRAMES = {"WGS 84 (EPSG:4326)": "EPSG::4326", "NAD83(CSRS) (EPSG:4617)": "EPSG::4617",
          "ITRF2014 (EPSG:7912)": "EPSG::7912", "ETRS89 (EPSG:4937)": "EPSG::4937"}


class PPKDialog(QDialog):
    def __init__(self, root: Path, images: list[str], settings: dict | None = None, parent=None):
        """images: the project's image paths, relative to root."""
        super().__init__(parent)
        self.setWindowTitle("Import ▸ PPK geotags (DJI MRK + .pos)")
        self.root, self.images = root, images
        self.tags: list[ppk.Geotag] = []
        settings = settings or {}
        self.rtklib = settings.get("rtklib", {})
        self.mrk = QLineEdit(settings.get("mrk", ""))
        self.pos = QLineEdit(settings.get("pos", ""))
        self.pos.setPlaceholderText("optional: without it the drone's real-time positions are used")
        self.frame = QComboBox()
        self.frame.addItems(list(FRAMES))
        k = list(FRAMES.values()).index(settings["crs"]) if settings.get("crs") in FRAMES.values() else 0
        self.frame.setCurrentIndex(k)
        self.result = QLabel()
        self.result.setWordWrap(True)
        for e in (self.mrk, self.pos):
            e.editingFinished.connect(self._preview)

        def row(edit, title, filt, *extra):
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(edit, 1)
            b = QPushButton("Browse…")
            b.clicked.connect(lambda: self._browse(edit, title, filt))
            h.addWidget(b)
            for e in extra:
                h.addWidget(e)
            return w

        process = QPushButton("Process with RTKLIB…")
        process.setToolTip("Make the trajectory from the drone's and a base station's RINEX files with rnx2rtkp")
        process.clicked.connect(self._process)

        form = QFormLayout()
        form.addRow("Timestamp.MRK", row(self.mrk, "DJI timestamp file", "MRK (*.MRK *.mrk);;All files (*)"))
        form.addRow("Trajectory (.pos)", row(self.pos, "Emlid Studio / RTKLIB solution",
                                             "Solutions (*.pos *.txt);;All files (*)", process))
        form.addRow("Positions are in", self.frame)
        about = QLabel("Each photo is matched to its MRK line by the sequence number ending its file name, and "
                       "placed on the trajectory at its exposure time, plus the antenna-to-camera offset. A PPK "
                       "solution is in the frame of the base station's coordinates (e.g. NAD83(CSRS) for a "
                       "CSRS-PPP base); heights are ellipsoidal.")
        about.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Write geotags")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(about)
        lay.addWidget(self.result)
        lay.addWidget(self.buttons)
        self.resize(640, 0)
        self._preview()

    def _browse(self, edit: QLineEdit, title: str, filt: str):
        start = edit.text() or str(self.root)
        f, _ = QFileDialog.getOpenFileName(self, title, start, filt)
        if f:
            edit.setText(f)
            self._preview()

    def _preview(self):
        self.tags = []
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        mrk, pos = self.mrk.text().strip(), self.pos.text().strip()
        if not mrk:
            self.result.setText("Choose the drone's Timestamp.MRK file.")
            ok.setEnabled(False)
            return
        try:
            events = ppk.read_mrk(Path(mrk))
            traj = ppk.read_pos(Path(pos)) if pos else None
        except (OSError, ppk.PPKError) as e:
            self.result.setText(f"<b>Cannot read:</b> {e}")
            ok.setEnabled(False)
            return
        found, notes = ppk.match_images(events, self.images)
        self.tags = ppk.geotag(events, found, traj)
        lines = [f"MRK: {len(events)} exposures, {ppk.gps_to_utc(events[0].t):%Y-%m-%d %H:%M:%S} to "
                 f"{ppk.gps_to_utc(events[-1].t):%H:%M:%S} UTC; matched {len(found)} project images."]
        if traj is not None:
            counts = ", ".join(f"{n} {q}" for q, n in sorted(traj.counts().items(), key=lambda kv: ppk.RANK.get(
                kv[0], 9)))
            lines.append(f"Trajectory: {len(traj.t)} epochs ({counts}), {ppk.gps_to_utc(traj.t[0]):%H:%M:%S} to "
                         f"{ppk.gps_to_utc(traj.t[-1]):%H:%M:%S} UTC.")
        lines += notes
        lines.append(f"<b>Geotags: {ppk.summary(self.tags)}</b>")
        self.result.setText("<br>".join(lines))
        ok.setEnabled(bool(self.tags))

    def _process(self):
        dlg = RtklibDialog(self.root, self.rtklib, self.mrk.text().strip(), self)
        done = dlg.exec()
        self.rtklib = dlg.settings()
        if done and dlg.result:
            self.pos.setText(str(dlg.result.pos))
            self._preview()

    def settings(self) -> dict:
        return {"mrk": self.mrk.text().strip(), "pos": self.pos.text().strip(),
                "crs": FRAMES[self.frame.currentText()], "rtklib": self.rtklib}
