"""GUI Import & Workflow Wizard dialog (File ▸ Import Workflow Wizard…)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPushButton, QTextEdit, QVBoxLayout,
)

from .. import wizard as wizmod


class ImportWorkflowWizardDialog(QDialog):
    """Inspect a photo/LiDAR folder, guess the best photogrammetry workflow, and configure the project."""

    def __init__(self, initial_folder: Path | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import & Workflow Wizard")
        self.resize(700, 620)
        self._scan: wizmod.FolderScanSummary | None = None
        self._rec: wizmod.WorkflowRecommendation | None = None

        # Folder selector
        self.folder_edit = QLineEdit(str(initial_folder) if initial_folder else "")
        self.folder_edit.setPlaceholderText("Choose a folder containing photos, CSVs, PPK logs, or LiDAR scans…")
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse)
        btn_scan = QPushButton("Analyze")
        btn_scan.clicked.connect(self.analyze_current)
        top_row = QHBoxLayout()
        top_row.addWidget(self.folder_edit, 1)
        top_row.addWidget(btn_browse)
        top_row.addWidget(btn_scan)

        # Detected workflow + override dropdown
        self.badge_lbl = QLabel("Pick a folder and click Analyze to inspect metadata and suggest a workflow.")
        self.badge_lbl.setWordWrap(True)

        self.workflow_combo = QComboBox()
        for wf_id, (wf_title, _) in wizmod.WORKFLOW_CATALOG.items():
            self.workflow_combo.addItem(wf_title, wf_id)
        self.workflow_combo.currentIndexChanged.connect(self._on_workflow_override)

        self.crs_lbl = QLabel("—")
        self.summary_lbl = QLabel("")
        self.summary_lbl.setWordWrap(True)

        rec_box = QGroupBox("Recommended Workflow")
        rec_form = QFormLayout(rec_box)
        rec_form.addRow("Detection", self.badge_lbl)
        rec_form.addRow("Workflow profile", self.workflow_combo)
        rec_form.addRow("Recommended CRS", self.crs_lbl)
        rec_form.addRow("Description", self.summary_lbl)

        # Observed metadata signals
        sig_box = QGroupBox("Observed Metadata & Companion Files")
        self.signals_text = QTextEdit()
        self.signals_text.setReadOnly(True)
        self.signals_text.setMaximumHeight(130)
        sig_lay = QVBoxLayout(sig_box)
        sig_lay.addWidget(self.signals_text)

        # Step-by-step action checklist
        steps_box = QGroupBox("Suggested Pipeline Steps")
        self.steps_list = QListWidget()
        steps_lay = QVBoxLayout(steps_box)
        steps_lay.addWidget(self.steps_list)

        # Apply options
        self.cb_apply_crs = QCheckBox("Apply recommended CRS to studio.json")
        self.cb_apply_crs.setChecked(True)
        self.cb_save_batch = QCheckBox("Save tailored batch_plan.json into project folder (if none exists or overwrite)")
        self.cb_save_batch.setChecked(False)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setText("Open && Apply Setup")
        ok_btn.setEnabled(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(top_row)
        lay.addWidget(rec_box)
        lay.addWidget(sig_box)
        lay.addWidget(steps_box, 1)
        lay.addWidget(self.cb_apply_crs)
        lay.addWidget(self.cb_save_batch)
        lay.addWidget(self.buttons)

        if initial_folder and Path(initial_folder).is_dir():
            self.analyze_current()

    def _browse(self):
        start = self.folder_edit.text().strip() or str(Path.home())
        d = QFileDialog.getExistingDirectory(self, "Select Photogrammetry Project Folder", start)
        if d:
            self.folder_edit.setText(d)
            self.analyze_current()

    def analyze_current(self):
        raw = self.folder_edit.text().strip()
        if not raw:
            return
        folder = Path(raw).expanduser()
        if not folder.is_dir():
            self.badge_lbl.setText(f"Folder does not exist: {folder}")
            self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
            return
        rec = wizmod.classify_project_folder(folder)
        self._scan = rec.scan
        self._rec = rec
        self.workflow_combo.blockSignals(True)
        idx = self.workflow_combo.findData(rec.workflow_id)
        if idx >= 0:
            self.workflow_combo.setCurrentIndex(idx)
        self.workflow_combo.blockSignals(False)
        self._render_recommendation(rec, overridden=False)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)

    def _on_workflow_override(self):
        if self._scan is None:
            return
        wf_id = str(self.workflow_combo.currentData() or "")
        if not wf_id:
            return
        sigs = self._rec.signals if self._rec else []
        self._rec = wizmod.build_recommendation_for_workflow(
            wf_id, self._scan, confidence="user-selected", signals=sigs,
        )
        self._render_recommendation(self._rec, overridden=True)

    def _render_recommendation(self, rec: wizmod.WorkflowRecommendation, *, overridden: bool):
        tag = "User override" if overridden else f"Auto-detected (confidence: {rec.confidence})"
        self.badge_lbl.setText(f"<b>{rec.title}</b> — {tag}")
        self.crs_lbl.setText(rec.recommended_crs)
        description = rec.summary
        if rec.scale_guidance:
            description += f"\nScale — {rec.scale_guidance}"
        self.summary_lbl.setText(description)

        sig_lines = [f"• {s}" for s in rec.signals]
        if rec.notes:
            sig_lines.append("")
            sig_lines += [f"Note: {n}" for n in rec.notes]
        self.signals_text.setPlainText("\n".join(sig_lines) if sig_lines else "No images or companion files detected yet.")

        self.steps_list.clear()
        for i, st in enumerate(rec.steps, 1):
            badge = "[Ready]" if st.available_now else "[Roadmap]"
            item = QListWidgetItem(f"{i}. {badge} {st.title} — {st.menu_or_tool}\n    {st.detail}")
            self.steps_list.addItem(item)

    def folder_path(self) -> Path | None:
        raw = self.folder_edit.text().strip()
        return Path(raw).expanduser().resolve() if raw else None

    def recommendation(self) -> wizmod.WorkflowRecommendation | None:
        return self._rec
