"""Phase 8C GUI Dialog — Import & Co-Register Terrestrial LiDAR (E57 / TLS)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .. import lidar as lidarmod


class TerrestrialLidarDialog(QDialog):
    """Inspect ASTM E57 / PLY / PTS / XYZ terrestrial laser scans, build MMVII ImportTLS args, or ICP co-register."""

    def __init__(self, project_root: Path | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Terrestrial LiDAR (E57 / TLS) — Import & Co-Register")
        self.resize(720, 560)
        self._project_root = Path(project_root) if project_root else None
        self._e57_summary: lidarmod.E57FileSummary | None = None
        self._cloud: lidarmod.TLSCloud | None = None

        lay = QVBoxLayout(self)

        # ── Source TLS file picker ───────────────────────────────────────────
        row = QHBoxLayout()
        row.addWidget(QLabel("TLS / E57 File:"))
        self.ed_path = QLineEdit()
        self.ed_path.setPlaceholderText("Select an .e57, .ply, .pts, or .xyz laser scan…")
        row.addWidget(self.ed_path, 1)
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse_source)
        row.addWidget(btn_browse)
        btn_inspect = QPushButton("Inspect")
        btn_inspect.clicked.connect(self.inspect_current)
        row.addWidget(btn_inspect)
        lay.addLayout(row)

        self.lbl_summary = QLabel("Select a terrestrial laser scan to inspect station metadata, poses, and point counts.")
        self.lbl_summary.setWordWrap(True)
        lay.addWidget(self.lbl_summary)

        # ── Station / Scan metadata table ────────────────────────────────────
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Scan / Station", "Points", "Grid", "Sensor", "Pose (X, Y, Z)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        lay.addWidget(self.table, 1)

        # ── Operation mode ───────────────────────────────────────────────────
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Action:"))
        self.cb_mode = QComboBox()
        self.cb_mode.addItem("Run MMVII ImportTLS (import into MMVII-PhgrProj)", "import_tls")
        self.cb_mode.addItem("Co-Register TLS ↔ Reference Cloud (Studio ICP / Sim3)", "icp_align")
        self.cb_mode.addItem("Export 360° Equirectangular Intensity/Depth Preview", "preview_only")
        self.cb_mode.currentIndexChanged.connect(self._sync_mode)
        mode_row.addWidget(self.cb_mode, 1)
        lay.addLayout(mode_row)

        # ── MMVII ImportTLS options ──────────────────────────────────────────
        self.grp_mmvii = QGroupBox("MMVII ImportTLS Options")
        fm = QFormLayout(self.grp_mmvii)
        self.ed_station = QLineEdit("Station1")
        self.ed_scan = QLineEdit("Scan1")
        self.cb_structured = QCheckBox("Structured scan (ordered columns)")
        self.cb_verticalize = QCheckBox("Verticalize scan columns (Vert=true)")
        self.sp_sigma = QDoubleSpinBox()
        self.sp_sigma.setRange(0.0001, 1.0)
        self.sp_sigma.setDecimals(4)
        self.sp_sigma.setSingleStep(0.001)
        self.sp_sigma.setValue(0.002)
        self.sp_decim = QSpinBox()
        self.sp_decim.setRange(1, 32)
        self.sp_decim.setValue(1)
        self.lbl_cmd = QLabel("")
        self.lbl_cmd.setWordWrap(True)
        self.lbl_cmd.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        fm.addRow("Station Name:", self.ed_station)
        fm.addRow("Scan Name:", self.ed_scan)
        fm.addRow("", self.cb_structured)
        fm.addRow("", self.cb_verticalize)
        fm.addRow("Measurement Sigma (m):", self.sp_sigma)
        fm.addRow("Decimation Step (XY):", self.sp_decim)
        fm.addRow("Command Preview:", self.lbl_cmd)
        lay.addWidget(self.grp_mmvii)

        # ── ICP / Sim3 Co-Registration options ───────────────────────────────
        self.grp_icp = QGroupBox("ICP / Sim3 Co-Registration Options")
        fi = QFormLayout(self.grp_icp)
        ref_row = QHBoxLayout()
        self.ed_ref = QLineEdit()
        self.ed_ref.setPlaceholderText("Reference point cloud (.ply / .xyz / .pts) to align onto…")
        ref_row.addWidget(self.ed_ref, 1)
        btn_ref = QPushButton("Browse…")
        btn_ref.clicked.connect(self._browse_ref)
        ref_row.addWidget(btn_ref)
        fi.addRow("Reference Cloud:", ref_row)

        self.cb_scale = QCheckBox("Allow uniform scale (7-DoF Sim3 — use for unscaled No-GPS photos)")
        fi.addRow("", self.cb_scale)

        self.sp_trim = QDoubleSpinBox()
        self.sp_trim.setRange(0.25, 1.0)
        self.sp_trim.setSingleStep(0.05)
        self.sp_trim.setValue(0.85)
        fi.addRow("Inlier Trim Fraction:", self.sp_trim)
        lay.addWidget(self.grp_icp)

        # Connect live command preview updates
        for w in (self.ed_path, self.ed_station, self.ed_scan):
            w.textChanged.connect(self._update_cmd_preview)
        self.cb_structured.toggled.connect(self._update_cmd_preview)
        self.cb_verticalize.toggled.connect(self._update_cmd_preview)
        self.sp_sigma.valueChanged.connect(self._update_cmd_preview)
        self.sp_decim.valueChanged.connect(self._update_cmd_preview)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

        self._sync_mode()
        if self._project_root is not None:
            found = lidarmod.discover_tls_files(self._project_root)
            if found:
                self.ed_path.setText(str(found[0]))
                self.inspect_current()

    def _browse_source(self):
        start = str(self._project_root) if self._project_root else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Terrestrial LiDAR Scan",
            start,
            "LiDAR / Point Clouds (*.e57 *.ply *.pts *.xyz *.csv *.txt);;All Files (*)",
        )
        if path:
            self.ed_path.setText(path)
            self.inspect_current()

    def _browse_ref(self):
        start = str(self._project_root) if self._project_root else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Point Cloud",
            start,
            "Point Clouds (*.ply *.pts *.xyz *.csv *.txt);;All Files (*)",
        )
        if path:
            self.ed_ref.setText(path)

    def _sync_mode(self):
        mode = self.cb_mode.currentData()
        self.grp_mmvii.setVisible(mode == "import_tls")
        self.grp_icp.setVisible(mode == "icp_align")
        self._update_cmd_preview()

    def _update_cmd_preview(self):
        p = self.ed_path.text().strip() or "<scan.e57>"
        args = self.import_tls_args(p)
        self.lbl_cmd.setText("MMVII " + " ".join(args))

    def source_path(self) -> Path | None:
        txt = self.ed_path.text().strip()
        return Path(txt) if txt else None

    def reference_path(self) -> Path | None:
        txt = self.ed_ref.text().strip()
        return Path(txt) if txt else None

    def action_mode(self) -> str:
        return str(self.cb_mode.currentData() or "import_tls")

    def import_tls_args(self, path_override: str | None = None) -> list[str]:
        p = path_override if path_override is not None else self.ed_path.text().strip()
        dec = int(self.sp_decim.value())
        return lidarmod.build_import_tls_args(
            p,
            self.ed_station.text().strip() or "Station1",
            self.ed_scan.text().strip() or "Scan1",
            structured=self.cb_structured.isChecked(),
            verticalize=self.cb_verticalize.isChecked(),
            sigma=float(self.sp_sigma.value()),
            decim_xy=(dec, dec) if dec > 1 else None,
        )

    def inspect_current(self) -> None:
        p = self.source_path()
        self._e57_summary = None
        self._cloud = None
        self.table.setRowCount(0)
        if p is None or not p.is_file():
            self.lbl_summary.setText("Select an existing .e57, .ply, .pts, or .xyz file.")
            return

        ext = p.suffix.lower()
        try:
            if ext == ".e57":
                summary = lidarmod.inspect_e57(p)
                self._e57_summary = summary
                self.lbl_summary.setText(
                    f"ASTM E57 v{summary.major_version}.{summary.minor_version} — "
                    f"{len(summary.scans)} scan station(s), {summary.total_points:,} total points"
                )
                self.table.setRowCount(len(summary.scans))
                for r, s in enumerate(summary.scans):
                    grid = f"{s.rows}×{s.cols}" if s.is_structured else "unstructured"
                    sensor = " ".join(x for x in (s.sensor_vendor, s.sensor_model) if x) or "—"
                    tx, ty, tz = s.pose_translation
                    vals = [s.name, f"{s.point_count:,}", grid, sensor, f"({tx:.3f}, {ty:.3f}, {tz:.3f})"]
                    for c, v in enumerate(vals):
                        self.table.setItem(r, c, QTableWidgetItem(v))
                if summary.scans:
                    self.ed_scan.setText(summary.scans[0].name)
                    self.cb_structured.setChecked(summary.scans[0].is_structured)
            else:
                cloud = lidarmod.load_tls_cloud(p, max_points=50000)
                self._cloud = cloud
                lo, hi = cloud.bounds()
                self.lbl_summary.setText(
                    f"{p.name}: {cloud.count:,} points loaded "
                    f"(X [{lo[0]:.2f}, {hi[0]:.2f}], Y [{lo[1]:.2f}, {hi[1]:.2f}], Z [{lo[2]:.2f}, {hi[2]:.2f}])"
                )
                self.table.setRowCount(1)
                vals = [cloud.station_name, f"{cloud.count:,}", "cloud", ext.lstrip(".").upper(), "(0.000, 0.000, 0.000)"]
                for c, v in enumerate(vals):
                    self.table.setItem(0, c, QTableWidgetItem(v))
                self.ed_scan.setText(cloud.station_name)
        except Exception as exc:
            self.lbl_summary.setText(f"Could not inspect {p.name}: {exc}")
        self._update_cmd_preview()
