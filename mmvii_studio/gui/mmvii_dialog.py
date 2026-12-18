"""MMVII executable preference, auto-discovery/bundle helper, and offline Qt job worker."""
from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout)

from .. import env_discovery
from .. import mmvii


class ExecutableDialog(QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("MMVII executable & bundle setup")

        self.detected = QComboBox()
        self._refresh_detected()
        use_detected = QPushButton("Use detected")
        use_detected.clicked.connect(self._use_detected)
        det_row = QHBoxLayout()
        det_row.addWidget(QLabel("Detected:"))
        det_row.addWidget(self.detected, 1)
        det_row.addWidget(use_detected)

        self.path = QLineEdit(mmvii.configured_executable(settings))
        self.path.setPlaceholderText("Empty = automatic discovery (bundled → PATH → ~/code/MMVII)")
        self.path.textChanged.connect(self._update_health)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        clear = QPushButton("Use automatic discovery")
        clear.clicked.connect(self.path.clear)
        bundle_btn = QPushButton("Copy MMVII into Studio bundle…")
        bundle_btn.setToolTip(
            "Copies the MMVII binary, shared libraries, MMVII-RessourceDir, and MMVII-LocalParameters "
            f"into {env_discovery.BUNDLED_DIR}"
        )
        bundle_btn.clicked.connect(self.bundle_into_studio)

        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        act_row = QHBoxLayout()
        act_row.addWidget(clear)
        act_row.addWidget(bundle_btn)
        act_row.addStretch(1)

        self.health_label = QLabel()
        self.health_label.setWordWrap(True)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Select a locally installed MMVII executable or copy it into Studio's bundle folder.\n"
            "Precedence: explicit job path, MMVII_BIN, saved path, bundled MMVII, PATH, common install folders.\n"
            "An invalid configured path stops the job; it never silently falls back."
        ))
        layout.addLayout(det_row)
        layout.addLayout(row)
        layout.addLayout(act_row)
        layout.addWidget(self.health_label)
        layout.addWidget(buttons)
        self.resize(680, 0)
        self._update_health()

    def _refresh_detected(self):
        self.detected.clear()
        found = env_discovery.discover_all_mmvii()
        if not found:
            self.detected.addItem("None detected automatically", "")
            self.detected.setEnabled(False)
            return
        self.detected.setEnabled(True)
        for p, src, h in found:
            tag = "complete" if h.complete else "missing MMVII-RessourceDir"
            self.detected.addItem(f"{p}  [{src}, {tag}]", str(p))

    def _use_detected(self):
        val = self.detected.currentData()
        if val:
            self.path.setText(val)

    def _update_health(self):
        txt = self.path.text().strip()
        target = Path(txt) if txt else None
        if target is None:
            exe = mmvii.find_mmvii()
            if exe:
                h = env_discovery.mmvii_install_health(Path(exe))
                status = "ready" if h.complete else "; ".join(h.warnings)
                self.health_label.setText(f"Auto-discovery currently resolves to: {exe} ({status})")
            else:
                self.health_label.setText("Auto-discovery: no MMVII binary found yet.")
            return
        if not target.is_file():
            self.health_label.setText(f"Path not found: {target}")
            return
        h = env_discovery.mmvii_install_health(target)
        if h.complete:
            self.health_label.setText(f"Layout OK: found MMVII-RessourceDir in {h.top_dir}.")
        else:
            self.health_label.setText("Layout warning: " + " ".join(h.warnings))

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "MMVII executable", self.path.text())
        if path:
            self.path.setText(path)

    def bundle_into_studio(self):
        start = self.path.text().strip() or str(Path.home())
        src = QFileDialog.getExistingDirectory(self, "Select MMVII folder (contains bin/MMVII)", start)
        if not src:
            return
        try:
            staged, health = env_discovery.stage_mmvii_bundle(Path(src))
        except (FileNotFoundError, ValueError, OSError) as e:
            QMessageBox.warning(self, "Bundle MMVII", str(e))
            return
        self.path.clear()  # use auto-discovery so bundled copy is picked up automatically
        self._refresh_detected()
        self._update_health()
        msg = f"Copied MMVII into Studio bundle:\n{staged}"
        if health.warnings:
            msg += "\n\nWarnings:\n" + "\n".join(health.warnings)
        QMessageBox.information(self, "Bundle MMVII", msg)

    def accept(self):
        try:
            mmvii.set_executable(self.path.text(), self.settings)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "MMVII executable", str(e))
            return
        super().accept()


class MMVIIWorker(QThread):
    """Only signals touch widgets. Event cancellation also works while run() is busy."""
    log = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn, *, parent=None, **kwargs):
        super().__init__(parent)
        self.fn, self.kwargs = fn, kwargs
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        try:
            result = self.fn(**self.kwargs, cancel=self.cancel_event, on_log=self.log.emit)
        except mmvii.MMVIICancelled:
            self.cancelled.emit()
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")
        else:
            # A cancel arriving during final validation must not become success.
            if self.cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.succeeded.emit(result)
