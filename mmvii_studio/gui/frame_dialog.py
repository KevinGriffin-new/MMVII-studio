"""Non-modal frame editor so the operator can still navigate the scene."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QGridLayout,
                               QLabel, QLineEdit, QPushButton, QVBoxLayout)

from ..local_frame import LocalFrame


class FrameDialog(QDialog):
    applied = Signal(object)

    def __init__(self, scene, root, existing=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Define local engineering frame")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.scene, self.root = scene, root
        self._pick_id = None
        self._row = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Enter source coordinates or select a control point. For a 3D pick, click Pick,\n"
                                "then right-click a visible cloud point or mesh vertex. Use Full for fine work."))
        grid = QGridLayout()
        layout.addLayout(grid)
        self.fields = []
        self.controls = []
        for col, label in enumerate(("Definition", "X", "Y", "Z", "Control / target")):
            grid.addWidget(QLabel(label), 0, col)
        for row, title in enumerate(("Origin O", "Positive X", "XY plane (+Y)")):
            grid.addWidget(QLabel(title), row + 1, 0)
            self.fields.append([QLineEdit() for _ in range(3)])
            for col, edit in enumerate(self.fields[row], 1):
                edit.setMaximumWidth(145)
                edit.textChanged.connect(self.validate)
                grid.addWidget(edit, row + 1, col)
            combo = QComboBox()
            combo.addItem("Select…")
            if scene._pending:
                for name, *xyz in list(scene._pending[0][1]) + list(scene._pending[1]["targets"]):
                    combo.addItem(name, xyz)
            combo.activated.connect(lambda i, r=row, c=combo: self.fill(r, c.itemData(i)) if i else None)
            self.controls.append(combo)
            grid.addWidget(combo, row + 1, 4)
            button = QPushButton("Pick")
            button.setEnabled(scene.plotter is not None)
            button.clicked.connect(lambda _, r=row: self.start_pick(r))
            grid.addWidget(button, row + 1, 5)
        layout.addWidget(QLabel("Measured distance from O to the X point in metres (optional)"))
        self.distance = QLineEdit()
        self.distance.setPlaceholderText("Leave blank to keep source units")
        self.distance.textChanged.connect(self.validate)
        layout.addWidget(self.distance)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)
        layout.addWidget(QLabel("Z follows the right-hand rule. Check an independent distance before measurement.\n"
                                "Applies to the 3D view and local PLY export only. Original coordinates are preserved."))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.finished.connect(self.stop_pick)
        if existing:
            for row, pt in enumerate(existing.points):
                self.fill(row, pt)
            if existing.distance_m is not None:
                self.distance.setText(str(existing.distance_m))
        self.validate()

    def fill(self, row, point):
        self.stop_pick()
        for edit, value in zip(self.fields[row], point):
            edit.setText(format(value, ".17g"))
        self.controls[row].setCurrentIndex(0)
        self.validate()

    def validate(self):
        try:
            pts = [[float(edit.text()) for edit in row] for row in self.fields]
            distance = self.distance.text().strip()
            length = float(distance) if distance else None
        except ValueError:
            self.preview.setText("Enter numeric coordinates and an optional distance.")
            self.frame = None
            self.save_button.setEnabled(False)
            return
        try:
            self.frame = LocalFrame(pts, length)
        except ValueError as error:
            self.frame = None
            self.preview.setText(str(error))
        else:
            f = self.frame
            local = f.local(f.points)
            self.preview.setText(f"Scale × {f.scale:.10g} · {f.units}\n"
                                 f"X baseline {local[1, 0]:.8g}   |   Plane point ({local[2, 0]:.8g}, {local[2, 1]:.8g}, 0)\n"
                                 f"Up in source axes {np.array2string(f.axes[2], precision=5)}")
        self.save_button.setEnabled(self.frame is not None)

    def stop_pick(self):
        if self._pick_id is not None:
            self.scene.plotter.iren.remove_observer(self._pick_id)
            self._pick_id = None

    def start_pick(self, row):
        self.stop_pick()
        self._row = row
        self._pick_id = self.scene.plotter.iren.add_observer("RightButtonPressEvent", self._pick)
        self.preview.setText("Right-click a point in 3D. Orbit with the left mouse button.")

    def _pick(self, interactor, event):
        from vtkmodules.vtkRenderingCore import vtkPointPicker
        picker = vtkPointPicker()
        picker.PickFromListOn()
        picker.SetTolerance(.005)
        for layer in ("Dense cloud", "Mesh"):
            for actor in self.scene._actors[layer]:
                if actor.GetVisibility():
                    picker.AddPickList(actor)
        x, y = interactor.GetEventPosition()
        if picker.Pick(x, y, 0, self.scene.plotter.renderer) and picker.GetPointId() >= 0:
            self.fill(self._row, self.scene.source_xyz(picker.GetPickPosition()))
        else:
            self.preview.setText("No vertex found. Zoom in and right-click a visible cloud or mesh.")

    def save(self):
        if self.frame is None:
            return
        try:
            self.frame.save(self.root)
        except OSError as error:
            self.preview.setText(str(error))
            return
        self.stop_pick()
        self.applied.emit(self.frame)
        self.accept()
