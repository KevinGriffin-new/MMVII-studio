"""Jobs dock modeled on Metashape Pro 2.3.2's Jobs pane."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import time

from PySide6.QtCore import Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem, QToolBar, QVBoxLayout, QWidget


@dataclass
class JobEntry:
    job_id: int
    name: str
    engine: str  # "MMVII", "Metashape", "Ortho"
    status: str  # "Running", "Succeeded", "Failed", "Cancelled"
    started_utc: str
    t0: float
    elapsed_s: float = 0.0
    detail: str = ""


class JobsPane(QWidget):
    """Live background job tracker & history panel."""

    cancelRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._entries: list[JobEntry] = []
        self._next_id = 1

        self.toolbar = QToolBar("Jobs", self)
        self.toolbar.setMovable(False)
        self.act_cancel = QAction("Cancel Active", self)
        self.act_cancel.setEnabled(False)
        self.act_cancel.triggered.connect(self.cancelRequested.emit)
        self.toolbar.addAction(self.act_cancel)
        self.act_clear = QAction("Clear History", self)
        self.act_clear.triggered.connect(self.clear_history)
        self.toolbar.addAction(self.act_clear)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["#", "Job", "Engine", "Status", "Elapsed (s)", "Details"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.table, 1)

    def start_job(self, name: str, engine: str) -> int:
        jid = self._next_id
        self._next_id += 1
        entry = JobEntry(
            job_id=jid,
            name=name,
            engine=engine,
            status="Running",
            started_utc=datetime.now(timezone.utc).strftime("%H:%M:%S"),
            t0=time.monotonic(),
        )
        self._entries.append(entry)
        self._refresh()
        return jid

    def finish_job(self, job_id: int | None, status: str, detail: str = ""):
        if job_id is None:
            return
        for e in self._entries:
            if e.job_id == job_id:
                e.status = status
                e.elapsed_s = round(time.monotonic() - e.t0, 2)
                e.detail = detail
                break
        self._refresh()

    def clear_history(self):
        self._entries = [e for e in self._entries if e.status == "Running"]
        self._refresh()

    def _refresh(self):
        has_running = any(e.status == "Running" for e in self._entries)
        self.act_cancel.setEnabled(has_running)
        self.table.setRowCount(len(self._entries))
        for r, e in enumerate(reversed(self._entries)):
            elapsed = f"{e.elapsed_s:.2f}" if e.status != "Running" else "…"
            vals = [str(e.job_id), e.name, e.engine, e.status, elapsed, e.detail or e.started_utc]
            for c, val in enumerate(vals):
                self.table.setItem(r, c, QTableWidgetItem(val))
