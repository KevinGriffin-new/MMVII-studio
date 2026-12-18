"""MMVII executable preference and a Qt worker for the offline job backend."""
from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout)

from .. import mmvii


class ExecutableDialog(QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("MMVII executable")
        self.path = QLineEdit(mmvii.configured_executable(settings))
        self.path.setPlaceholderText("Empty = automatic discovery")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        clear = QPushButton("Use automatic discovery")
        clear.clicked.connect(self.path.clear)
        row = QHBoxLayout()
        row.addWidget(self.path)
        row.addWidget(browse)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select a locally installed MMVII executable. No licence server required.\n"
                                "Precedence: explicit job path, MMVII_BIN, saved path, PATH, repository bin.\n"
                                "An invalid configured path stops the job; it never silently falls back."))
        layout.addLayout(row)
        layout.addWidget(clear)
        layout.addWidget(buttons)
        self.resize(650, 0)

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "MMVII executable", self.path.text())
        if path:
            self.path.setText(path)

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
