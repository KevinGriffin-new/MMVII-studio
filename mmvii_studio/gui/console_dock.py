"""Interactive Python Console dock for MMVII Studio (Metashape Console equivalent).

Exposes ``Studio`` (:mod:`mmvii_studio.studio_api`), ``doc`` (:class:`studio_api.Document`),
``chunk`` (active :class:`studio_api.Chunk`), ``window`` (MainWindow), and ``np`` (NumPy)
with command history (Up/Down), stdout/stderr capture, and one-click script execution.
"""
from __future__ import annotations

import contextlib
import io
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QVBoxLayout, QWidget)

from .. import studio_api


class _HistoryLineEdit(QLineEdit):
    """Single-line Python prompt with Up/Down command history."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._history: list[str] = []
        self._idx: int = 0

    def push_history(self, cmd: str):
        if cmd and (not self._history or self._history[-1] != cmd):
            self._history.append(cmd)
        self._idx = len(self._history)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Up and self._history:
            self._idx = max(0, self._idx - 1)
            self.setText(self._history[self._idx])
            return
        if event.key() == Qt.Key.Key_Down and self._history:
            self._idx = min(len(self._history), self._idx + 1)
            self.setText(self._history[self._idx] if self._idx < len(self._history) else "")
            return
        super().keyPressEvent(event)


class PythonConsoleDock(QWidget):
    """Embedded Python REPL bound to the active MMVII Studio project."""

    def __init__(self, main_window=None, parent=None):
        super().__init__(parent)
        self._window = main_window
        self._project_root: Path | None = None
        self.namespace: dict[str, object] = {
            "Studio": studio_api,
            "doc": studio_api.app.document,
            "chunk": studio_api.app.document.chunk,
            "window": main_window,
            "np": np,
        }

        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        font = QFont("Menlo, Consolas, monospace")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(10)
        self.output.setFont(font)
        self.output.setPlainText(
            "MMVII Studio Python Console — pre-bound: Studio, doc, chunk, window, np\n"
            "Example: chunk.scan_images() | chunk.generate_report()\n"
        )

        self.input = _HistoryLineEdit()
        self.input.setFont(font)
        self.input.setPlaceholderText(">>> Enter Python expression or statement (Up/Down for history)…")
        self.input.returnPressed.connect(self.run_current_input)

        btn_run = QPushButton("Run")
        btn_run.clicked.connect(self.run_current_input)
        btn_file = QPushButton("Run Script…")
        btn_file.clicked.connect(self.run_script_file_dialog)
        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self.output.clear)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(QLabel(">>>"))
        bar.addWidget(self.input, 1)
        bar.addWidget(btn_run)
        bar.addWidget(btn_file)
        bar.addWidget(btn_clear)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.output, 1)
        lay.addLayout(bar)

    def bind_project(self, root: Path | None):
        """Re-bind ``doc`` and ``chunk`` when the user opens or switches projects."""
        self._project_root = Path(root) if root else None
        if self._project_root is not None:
            doc = studio_api.open_project(self._project_root)
        else:
            doc = studio_api.Document()
            studio_api.app.document = doc
        self.namespace["doc"] = doc
        self.namespace["chunk"] = doc.chunk

    def execute_code(self, code: str) -> str:
        """Execute a Python line or snippet inside ``self.namespace`` and return captured output."""
        src = code.strip()
        if not src:
            return ""
        self.output.appendPlainText(f">>> {src}")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                try:
                    val = eval(compile(src, "<studio-console>", "eval"), self.namespace)
                    if val is not None:
                        print(repr(val))
                except SyntaxError:
                    exec(compile(src, "<studio-console>", "exec"), self.namespace)
            except Exception:
                traceback.print_exc()
        text = buf.getvalue().rstrip("\n")
        if text:
            self.output.appendPlainText(text)
        return text

    def run_current_input(self):
        cmd = self.input.text().strip()
        if not cmd:
            return
        self.input.push_history(cmd)
        self.input.clear()
        self.execute_code(cmd)

    def run_script_path(self, script_path: Path) -> str:
        """Execute a ``.py`` script file against the active project and display its stdout/stderr."""
        self.output.appendPlainText(f"--- Running script: {script_path} ---")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                studio_api.run_script(script_path, project_root=self._project_root)
                print(f"[done] {script_path.name}")
            except Exception:
                traceback.print_exc()
        text = buf.getvalue().rstrip("\n")
        if text:
            self.output.appendPlainText(text)
        return text

    def run_script_file_dialog(self):
        start = str(self._project_root) if self._project_root else ""
        p, _ = QFileDialog.getOpenFileName(self, "Run Python Script", start, "Python scripts (*.py);;All files (*)")
        if p:
            self.run_script_path(Path(p))
