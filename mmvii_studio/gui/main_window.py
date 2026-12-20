"""Main window: project folder, image table, GCP table, map and 3D tabs, MMVII log."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
                               QFileDialog, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressDialog,
                               QTableWidget, QTableWidgetItem, QTabWidget, QToolBar, QVBoxLayout, QWidget)

from .. import batch as batchmod
from .. import braw as brawmod
from .. import compare as cmpmod
from .. import dense as densemod
from .. import env_discovery
from .. import gcp as gcpmod
from .. import geodata
from .. import lens as lensmod
from ..local_frame import LocalFrame
from .. import markers
from .. import mesh as meshmod
from .. import metashape as ms
from .. import mmvii
from .. import mmvii_ori
from .. import mmvii_sfm
from .. import ortho as orthomod
from .. import ppk
from .. import quality as qualmod
from .. import reflectance as reflmod
from .. import report as reportmod
from .. import rig as rigmod
from .. import shapes as shapesmod
from .. import targets as targmod
from .. import tiepoints as tpmod
from ..project import Project, horizontal, missing_grids, reproject_xy, to_map_xy
from ..raw import bayer_camera, extract_bayer_planes, read_raw_info
from .console_dock import PythonConsoleDock
from .crs_widget import CRSEdit
from .dense_dem_dialogs import (BuildContoursDialog, BuildDemDialog,
                                BuildDenseCloudDialog, ClassifyGroundDialog)
from .frame_dialog import FrameDialog
from .gcp_dialog import GCPImportDialog
from .jobs_dock import JobsPane
from .lens_view import LensView
from .map_view import MapCamera, MapGCP, MapView
from .metashape_dialog import AlignDialog, AlignWorker, ProductsDialog, start_worker
from .mmvii_dialog import ExecutableDialog, MMVIIWorker
from .ortho_dialog import OrthoDialog
from .phase6_dialogs import (BatchProcessDialog, BuildMeshDialog,
                             GenerateReportDialog, ShapesMeasureDialog)
from .phase8_dialogs import GenerateMasksDialog, ImportCameraRefDialog
from .photo_view import MarkerOverlay, PhotoView
from .photos_dock import PhotosPane
from .ppk_dialog import PPKDialog
from .products_view import ProductsView
from .qc_view import QCView
from .reference_dock import CameraRefRow, MarkerRefRow, ReferencePane, ScaleBarRefRow
from .scene_view import SceneCamera, SceneView
from .sfm_dialogs import (AnalyzeQualityDialog, CleanTiePointsDialog,
                          NativeAlignDialog, OptimizeCamerasDialog)
from .targets_ms_dialogs import (CalibrateReflectanceDialog, DetectTargetsDialog,
                                 PrintTargetsDialog, RigCalibrationDialog, ScaleBarsDialog)
from .lidar_dialog import TerrestrialLidarDialog
from .wizard_dialog import ImportWorkflowWizardDialog
from .workspace_dock import WorkspacePane

ALL_BANDS = "All bands"  # shows the Multispectral (all bands as one rig) Metashape result


def _fmt(v, nd=3):
    return "" if v is None else f"{v:.{nd}f}"


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)
    t.setSortingEnabled(True)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return t


def _fill(table: QTableWidget, rows: list[list], keys: list[str] | None = None):
    table.setSortingEnabled(False)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            item = QTableWidgetItem()
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                item.setData(Qt.ItemDataRole.DisplayRole, val)
            else:
                item.setText("" if val is None else str(val))
            if keys and c == 0:
                item.setData(Qt.ItemDataRole.UserRole, keys[r])
            table.setItem(r, c, item)
    table.setSortingEnabled(True)


class CRSDialog(QDialog):
    def __init__(self, current: str, auto_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Project coordinate system")
        self.edit = CRSEdit(current, placeholder=f"empty = automatic ({auto_name})")
        from PySide6.QtWidgets import QPushButton
        btn_local = QPushButton("Use Local metric (m, no GPS / close-range)")
        btn_local.clicked.connect(lambda: self.edit.edit.setText("LOCAL"))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Coordinate system for the map, GCPs and later MMVII outputs.\n"
                             "Leave empty to auto-detect from image GPS, imported GCPs, or Local metric (m)."))
        lay.addWidget(self.edit)
        lay.addWidget(btn_local)
        lay.addWidget(bb)
        self.resize(480, 0)
        self.edit.changed.connect(lambda: bb.button(QDialogButtonBox.StandardButton.Ok)
                                  .setEnabled(not self.edit.text() or self.edit.is_valid()))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MMVII Studio")
        self.resize(1400, 900)
        self.project: Project | None = None
        self.settings = QSettings("MMVII", "Studio")

        # central tabs
        self.tabs = QTabWidget()
        self.map_view = MapView()
        self.map_view.imageClicked.connect(self.select_image)
        self.local_frame = None
        self.frame_dialog = None
        self.scene_view = SceneView()
        self.lens_view = LensView()
        self.tabs.addTab(self.map_view, "Map")
        self.tabs.addTab(self.scene_view, "3D")
        self.tabs.addTab(self.lens_view, "Cameras && lenses")
        # Metashape reference: estimated poses, and their differences to GPS and to MMVII
        self.ms_summary = QLabel("No Metashape result for this band. Metashape ▸ Align photos runs one.")
        self.ms_summary.setWordWrap(True)
        self.ms_table = _table(["Image", "Enabled", "Aligned", "Quality", "X", "Y", "Z", "Yaw", "Pitch",
                                "Roll", "Δ GPS (m)", "Δ MMVII raw", "Δ MMVII fitted"])
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(self.ms_summary)
        lay.addWidget(self.ms_table)
        self.ms_tab = w
        self.tabs.addTab(w, "Metashape")
        self.products_view = ProductsView()
        self.tabs.addTab(self.products_view, "Products")
        self.photo_view = PhotoView()
        self.photo_view.markerPinned.connect(self._on_marker_pinned)
        self.photo_view.markerRemoved.connect(self._on_marker_removed)
        self.photo_view.writeMesImRequested.connect(self.write_mesim_xml)
        self.tabs.addTab(self.photo_view, "Photo")
        self.qc_view = QCView()
        self.tabs.addTab(self.qc_view, "QC")
        self._project_gcps: list[tuple[str, float, float, float]] = []
        self.marker_store = markers.MarkerStore()
        self.scalebar_store = targmod.ScaleBarStore()
        self.shape_store: shapesmod.ShapeStore | None = None
        self._studio_cloud_path: Path | None = None
        self._studio_mesh_path: Path | None = None
        self._mesh_cache: tuple | None = None  # (path, mtime, MeshData)
        self._last_volumes: list[tuple[str, shapesmod.VolumeReport]] = []
        self._last_profiles: list[tuple[str, shapesmod.ElevationProfile]] = []
        self.ms_products: ms.ProductsResult | None = None
        self._cloud_cache: tuple | None = None  # (path, mtime, budget, PointCloud)
        self.ms_result: ms.AlignResult | None = None
        self.ms_comparison: cmpmod.Comparison | None = None
        self.ms_worker: AlignWorker | None = None
        self.ms_running = False
        self.native_worker: MMVIIWorker | None = None
        self.native_purpose = ""
        self._native_job_id: int | None = None
        self._ms_job_id: int | None = None
        self.mmvii_ori: mmvii_ori.MMVIIOrientation | None = None
        self._merged_products: ms.ProductsResult | None = None
        self.ms_tag = "Metashape"  # what the running worker is, for its log lines and errors
        self.products_view.patchRequested.connect(self._on_ortho_patch_requested)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.setCentralWidget(self.tabs)

        # Left docks (tabified): Workspace + Reference (Metashape Pro 2.3.2 layout)
        self.workspace_pane = WorkspacePane(self)
        self.workspace_pane.addChunkRequested.connect(self._add_chunk)
        self.workspace_pane.addPhotosRequested.connect(self.scan_images)
        self.workspace_pane.addMarkerRequested.connect(self.import_gcps)
        self.workspace_pane.addScaleBarRequested.connect(self.manage_scalebars)
        self.workspace_pane.imageSelected.connect(self.select_image)
        self.workspace_pane.imageActivated.connect(self.open_photo)
        self.workspace_pane.mmviiOriActivated.connect(self.set_mmvii_orientation)
        self.workspace_pane.productActivated.connect(self._open_product)
        self.workspace_dock = self._dock("Workspace", self.workspace_pane, Qt.DockWidgetArea.LeftDockWidgetArea)

        self.reference_pane = ReferencePane(self)
        self.reference_pane.importReferenceRequested.connect(self.import_gcps)
        self.reference_pane.importPPKRequested.connect(self.import_ppk)
        self.reference_pane.convertCRSRequested.connect(self.choose_crs)
        self.reference_pane.optimizeRequested.connect(self.optimize_cameras)
        self.reference_pane.imageSelected.connect(self._on_ref_image_selected)
        self.reference_pane.imageActivated.connect(self.open_photo)
        self.reference_pane.markerRoleChanged.connect(self._on_marker_role_changed)
        self.reference_pane.filterPhotosByMarkerRequested.connect(self._filter_photos_by_marker)
        self.reference_dock = self._dock("Reference", self.reference_pane, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.tabifyDockWidget(self.workspace_dock, self.reference_dock)
        self.reference_dock.raise_()

        # Backward-compatible aliases onto ReferencePane widgets
        self.band_filter = self.reference_pane.band_filter
        self.band_filter.currentIndexChanged.connect(self.refresh_views)
        self.images_table = self.reference_pane.images_table
        self.gcp_table = self.reference_pane.gcp_table
        self.images_dock = self.reference_dock
        self.gcp_dock = self.reference_dock

        # Bottom docks (tabified): Photos + Console (MMVII log) + Jobs
        self.photos_pane = PhotosPane(self)
        self.photos_pane.imageSelected.connect(self.select_image)
        self.photos_pane.imageActivated.connect(self.open_photo)
        self.photos_dock = self._dock("Photos", self.photos_pane, Qt.DockWidgetArea.BottomDockWidgetArea)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log_dock = self._dock("Console", self.log, Qt.DockWidgetArea.BottomDockWidgetArea)

        self.py_console = PythonConsoleDock(self, self)
        self.py_console_dock = self._dock("Python Console", self.py_console, Qt.DockWidgetArea.BottomDockWidgetArea)

        self.jobs_pane = JobsPane(self)
        self.jobs_pane.cancelRequested.connect(self._cancel_active_job)
        self.jobs_dock = self._dock("Jobs", self.jobs_pane, Qt.DockWidgetArea.BottomDockWidgetArea)

        self.tabifyDockWidget(self.photos_dock, self.log_dock)
        self.tabifyDockWidget(self.log_dock, self.py_console_dock)
        self.tabifyDockWidget(self.py_console_dock, self.jobs_dock)
        self.log_dock.raise_()

        self._make_menus()
        self._make_toolbar()
        self.status_label = QLabel()
        self.statusBar().addPermanentWidget(self.status_label)
        self._update_actions()
        self._log_startup_environment()

    def _log_startup_environment(self):
        try:
            exe, src = mmvii.resolve_executable()
            health = env_discovery.mmvii_install_health(Path(exe))
            self.append_log(f"MMVII binary: {exe} ({src})")
            for w in health.warnings:
                self.append_log(f"  warning: {w}")
        except FileNotFoundError:
            self.append_log("MMVII binary not found: choose Tools ▸ MMVII ▸ Executable… or run scripts/bundle_mmvii.py.")
        exe = ms.find_metashape()
        self.append_log(f"Metashape: {exe}" if exe else "Metashape not found (optional): set METASHAPE_EXE.")

    # ---------------- UI construction ----------------
    def _dock(self, title, widget, area):
        d = QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        self.addDockWidget(area, d)
        return d

    def _make_menus(self):
        # 1. File
        m = self.menuBar().addMenu("&File")
        self.act_open = self._action(m, "&Open folder…", self.choose_folder, QKeySequence.StandardKey.Open)
        self.act_wizard = self._action(m, "Import &Workflow Wizard…", self.open_workflow_wizard, "Ctrl+Shift+N")
        self.recent_menu = m.addMenu("Open &recent")
        self._fill_recent()
        m.addSeparator()
        imp = m.addMenu("&Import")
        self.act_scan = self._action(imp, "&Scan images", self.scan_images, "Ctrl+I")
        self.act_gcp = self._action(imp, "&Ground control points…", self.import_gcps, "Ctrl+G")
        self.act_cam_ref = self._action(imp, "&Camera reference CSV (with GNSS offset)…", self.import_camera_reference)
        self.act_ppk = self._action(imp, "&PPK geotags (DJI MRK + .pos)…", self.import_ppk)
        self.act_gen_masks = self._action(imp, "Generate &Masks from background…", self.generate_background_masks)
        imp.addSeparator()
        self.act_raw = self._action(imp, "Extract raw colour &bands…", self.extract_raw_bands)
        self.act_braw = self._action(imp, "BRAW camera &motion…", self.import_braw_motion)
        exp = m.addMenu("&Export")
        self.act_native_export_calib = self._action(exp, "MMVII &calibration (Metashape XML)…",
                                                    self.export_mmvii_calibration)
        self.act_write_mesim = self._action(exp, "Marker observations (MMVII &MesIm XML)…", self.write_mesim_xml)
        self.act_export_mesim_mmvii = self._action(exp, "Marker observations (MMVII &ImportMesImGCP)…",
                                                   self.export_mesim_mmvii)
        exp.addSeparator()
        self.act_generate_report = self._action(exp, "Generate &Report (PDF)…", self.generate_pdf_report)
        m.addSeparator()
        self.act_crs = self._action(m, "Coordinate &system…", self.choose_crs)
        m.addSeparator()
        self._action(m, "E&xit", self.close, QKeySequence.StandardKey.Quit)

        # 2. Edit
        m = self.menuBar().addMenu("&Edit")
        self._action(m, "Clear Photo Filter", self.photos_pane.clear_filter)

        # 3. View
        m = self.menuBar().addMenu("&View")
        panes = m.addMenu("&Panes")
        for d in (self.workspace_dock, self.reference_dock, self.photos_dock,
                  self.log_dock, self.py_console_dock, self.jobs_dock):
            panes.addAction(d.toggleViewAction())

        # 4. Workflow
        m = self.menuBar().addMenu("&Workflow")
        self._action(m, "Add / &Scan Folder…", self.scan_images)
        self.act_analyze_quality = self._action(m, "Analyze Image &Quality…", self.analyze_image_quality)
        m.addSeparator()
        self.act_native_align = self._action(m, "Align Photos (&Native MMVII)…", self.native_align_photos)
        self.act_ms_align = self._action(m, "&Align Photos (Metashape reference)…", self.metashape_align)
        m.addSeparator()
        self.act_build_cloud = self._action(m, "Build Point &Cloud (Dense MVS)…", self.build_dense_cloud)
        self.act_build_mesh = self._action(m, "Build &Model (Mesh && Texture)…", self.build_mesh)
        self.act_build_dem = self._action(m, "Build &DEM (DSM / DTM)…", self.build_dem)
        self.act_ms_products = self._action(m, "Build &Products (Metashape reference)…",
                                            self.metashape_products)
        self.act_ortho = self._action(m, "Build &Orthomosaic (Studio differential / True-Ortho)…", self.orthorectify)
        self.act_import_tls = self._action(m, "Import Terrestrial &LiDAR (E57 / TLS)…", self.open_terrestrial_lidar)
        m.addSeparator()
        self.act_batch_process = self._action(m, "&Batch Process…", self.run_batch_process)
        m.addSeparator()
        self.act_native_cancel = self._action(m, "&Cancel MMVII job", self.cancel_mmvii)
        self.act_ms_cancel = self._action(m, "Cancel &Metashape / Ortho run", self.metashape_cancel)

        # 5. Model
        m = self.menuBar().addMenu("&Model")
        self.act_frame = self._action(m, "Define local &frame…", self.define_frame)
        self.act_use_frame = m.addAction("Show local coordinates")
        self.act_use_frame.setCheckable(True)
        self.act_use_frame.toggled.connect(self._toggle_frame)
        self.act_export_frame = self._action(m, "Export cloud in local frame…", self.export_frame)
        m.addSeparator()
        show_menu = m.addMenu("Show/Hide &Items")
        for name, cb in self.scene_view.boxes.items():
            a = QAction(name, self)
            a.setCheckable(True)
            a.setChecked(cb.isChecked())
            a.toggled.connect(cb.setChecked)
            cb.toggled.connect(a.setChecked)
            show_menu.addAction(a)

        # 6. Photo
        self.photo_menu = self.menuBar().addMenu("&Photo")
        self.act_next_photo = self._action(self.photo_menu, "Open &Next Photo", self._step_photo_next, "PgDown")
        self.act_prev_photo = self._action(self.photo_menu, "Open &Previous Photo", self._step_photo_prev, "PgUp")
        self.act_next_marker = self._action(self.photo_menu, "Go to Next &Marker",
                                            lambda: self.photo_view.step_marker(1), "Tab")
        self.act_prev_marker = self._action(self.photo_menu, "Go to Previous Marker",
                                            lambda: self.photo_view.step_marker(-1), "Shift+Tab")
        self.photo_menu.addSeparator()
        p_show = self.photo_menu.addMenu("Show/Hide &Items")
        for label, cb in (("Show Markers", self.photo_view.cb_markers),
                          ("Show Labels", self.photo_view.cb_labels),
                          ("Show Marker Residuals", self.photo_view.cb_residuals)):
            a = QAction(label, self)
            a.setCheckable(True)
            a.setChecked(cb.isChecked())
            a.toggled.connect(cb.setChecked)
            cb.toggled.connect(a.setChecked)
            p_show.addAction(a)

        # 7. Ortho
        m = self.menuBar().addMenu("&Ortho")
        self._action(m, "&Orthorectify aligned images on a DEM…", self.orthorectify)

        # 8. Tools (MMVII native + Metashape reference + Calibration)
        m = self.menuBar().addMenu("&Tools")
        markers_menu = m.addMenu("&Markers")
        self.act_detect_targets = self._action(markers_menu, "&Detect Markers (Coded Targets / AprilTag)…",
                                               self.detect_coded_targets)
        self.act_print_targets = self._action(markers_menu, "&Print / Generate Coded Targets…",
                                              self.print_coded_targets)
        markers_menu.addSeparator()
        self.act_scalebars = self._action(markers_menu, "&Scale Bars (MMVII ImportOBS)…",
                                          self.manage_scalebars)

        tp_menu = m.addMenu("&Tie Points")
        self.act_import_tiepoints = self._action(tp_menu, "&Import NIXY Tie Points…", self.import_nixy_tiepoints)
        self.act_clean_tiepoints = self._action(tp_menu, "&Clean Tie Points…", self.clean_tiepoints)

        pc_menu = m.addMenu("&Point Cloud")
        self.act_classify_ground = self._action(pc_menu, "&Classify Ground Points (PDAL / Native)…",
                                                self.classify_ground_points)
        pc_menu.addAction(self.act_build_dem)

        cam_menu = m.addMenu("&Camera")
        self.act_rig_calib = self._action(cam_menu, "&Multispectral Rigid Rig (MMVII BlockInstr)…",
                                          self.calibrate_rig)
        self._action(cam_menu, "Camera &Calibration (Cameras & lenses tab)",
                     lambda: self.tabs.setCurrentWidget(self.lens_view))

        self.act_optimize_cameras = self._action(m, "&Optimize Cameras (MMVII OriBundleAdj)…", self.optimize_cameras)
        self.act_calibrate_reflectance = self._action(m, "Calibrate &Reflectance (Panel / DLS)…",
                                                      self.calibrate_reflectance)
        self.act_contours = self._action(m, "Generate &Contours (GeoJSON / DXF)…", self.generate_contours)
        self.act_shapes = self._action(m, "&Shapes, Elevation Profile && Volume…", self.manage_shapes_and_volumes)
        m.addAction(self.act_analyze_quality)
        m.addSeparator()
        self.act_run_script = self._action(m, "Run Python &Script…", self.run_python_script)
        m.addSeparator()

        mmvii_menu = m.addMenu("&MMVII")
        self.act_native_exe = self._action(mmvii_menu, "&Executable…", self.choose_mmvii)
        self.act_native_probe = self._action(mmvii_menu, "&Diagnostics (offline)…", self.diagnose_mmvii)
        mmvii_menu.addSeparator()
        mmvii_menu.addAction(self.act_native_align)
        mmvii_menu.addAction(self.act_optimize_cameras)
        self.act_native_load_ori = self._action(mmvii_menu, "&Load orientation…", self.load_mmvii_orientation)
        mmvii_menu.addAction(self.act_native_export_calib)
        mmvii_menu.addAction(self.act_write_mesim)
        mmvii_menu.addAction(self.act_export_mesim_mmvii)
        mmvii_menu.addSeparator()
        mmvii_menu.addAction(self.act_native_cancel)

        ms_menu = m.addMenu("&Metashape (Reference)")
        ms_menu.addAction(self.act_ms_align)
        ms_menu.addAction(self.act_ms_products)
        ms_menu.addAction(self.act_ms_cancel)
        ms_menu.addSeparator()
        self.act_ms_compare = self._action(ms_menu, "Compare with &MMVII orientation…", self.metashape_compare)

        m.addSeparator()
        self.act_env_check = self._action(m, "&Environment && Setup Check…", self.show_environment_check)
        self._action(m, "Camera &Calibration (Cameras & lenses tab)", lambda: self.tabs.setCurrentWidget(self.lens_view))
        self._action(m, "&PPK Geotags / RTKLIB…", self.import_ppk)
        self._action(m, "ASPRS 2024 &QC tab", lambda: self.tabs.setCurrentWidget(self.qc_view))

        # 9. Help
        m = self.menuBar().addMenu("&Help")
        self._action(m, "&About MMVII Studio…", self._about)

    def show_environment_check(self):
        rep = env_discovery.check_environment()
        text = rep.summary()
        self.append_log(text)
        QMessageBox.information(self, "Environment & Setup Check", text)

    def _make_toolbar(self):
        tb = QToolBar("Toolbar", self)
        tb.setObjectName("Toolbar")
        self.addToolBar(tb)
        tb.addAction(self.act_open)
        tb.addAction(self.act_scan)
        tb.addAction(self.act_crs)
        tb.addSeparator()
        tb.addAction(self.act_gcp)
        tb.addAction(self.act_native_load_ori)
        tb.addAction(self.act_ortho)
        tb.addSeparator()
        for label, widget in (("Map", self.map_view), ("Model (3D)", self.scene_view),
                              ("Photo", self.photo_view), ("Ortho / Products", self.products_view),
                              ("Lenses", self.lens_view), ("QC", self.qc_view)):
            a = QAction(label, self)
            a.triggered.connect(lambda _checked=False, w=widget: self.tabs.setCurrentWidget(w))
            tb.addAction(a)
        self.main_toolbar = tb

    def _about(self):
        QMessageBox.information(
            self, "About MMVII Studio",
            "MMVII Studio — desktop photogrammetry front end for IGN MMVII.\n"
            "Licence: CeCILL-B.",
        )

    def _action(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _fill_recent(self):
        self.recent_menu.clear()
        for p in self.settings.value("recent", [], type=list):
            self.recent_menu.addAction(p, lambda p=p: self.open_project(Path(p)))
        self.recent_menu.setEnabled(not self.recent_menu.isEmpty())

    def _update_actions(self):
        has = self.project is not None
        native = self.native_worker is not None
        for a in (self.act_crs, self.act_scan, self.act_gcp, self.act_cam_ref, self.act_ppk,
                  self.act_gen_masks, self.act_native_load_ori,
                  self.act_analyze_quality, self.act_import_tiepoints, self.act_native_align,
                  self.act_detect_targets, self.act_print_targets, self.act_scalebars,
                  self.act_rig_calib, self.act_calibrate_reflectance,
                  self.act_build_cloud, self.act_build_mesh, self.act_build_dem,
                  self.act_classify_ground, self.act_contours,
                  self.act_shapes, self.act_batch_process, self.act_generate_report):
            a.setEnabled(has and not native)
        self.act_frame.setEnabled(has and not native)
        self.act_use_frame.setEnabled(has and self.local_frame is not None)
        self.act_export_frame.setEnabled(has and self.local_frame is not None and not native)
        self.act_run_script.setEnabled(not native)
        self.act_raw.setEnabled(has and not native and any(im.is_raw for im in self.project.images))
        self.act_braw.setEnabled(has and not native)
        has_tp_sets = has and bool(tpmod.list_tiepoint_sets(self.project.root))
        self.act_clean_tiepoints.setEnabled(has_tp_sets and self.mmvii_ori is not None and not native)
        has_oris = has and bool(mmvii_ori.list_orientations(self.project.root))
        self.act_optimize_cameras.setEnabled((has_oris or self.mmvii_ori is not None) and not native)
        self.act_open.setEnabled(not native)
        self.recent_menu.setEnabled(not native and not self.recent_menu.isEmpty())
        self.act_native_exe.setEnabled(not native)
        self.act_native_probe.setEnabled(not native)
        self.act_native_cancel.setEnabled(native)
        self.act_native_export_calib.setEnabled(
            self.mmvii_ori is not None and bool(self.mmvii_ori.calibrations) and not native
        )
        has_obs = has and bool(self.marker_store.all_observations())
        self.act_write_mesim.setEnabled(has_obs and not native)
        self.act_export_mesim_mmvii.setEnabled(has_obs and not native)
        running = self.ms_running or native
        self.act_ms_align.setEnabled(has and not running and ms.find_metashape() is not None)
        self.act_ms_cancel.setEnabled(self.ms_running)
        self.act_ms_compare.setEnabled(self.ms_result is not None)
        self.act_ms_products.setEnabled(self.ms_result is not None and not running
                                        and (self.ms_result.out_dir / "project.psx").is_file())
        georef = self.ms_result is not None and self.ms_result.info.get("georeferenced", True) \
            and not self.ms_result.info.get("local_frame")
        has_mmvii_ortho = (self.mmvii_ori is not None and bool(self.mmvii_ori.poses)
                           and bool(self.mmvii_ori.calibrations))
        self.act_ortho.setEnabled((georef or has_mmvii_ortho) and not running)

    def append_log(self, text: str):
        self.log.appendPlainText(text.rstrip())

    # ---------------- project ----------------
    def choose_folder(self):
        start = self.project.root if self.project else str(Path.home())
        d = QFileDialog.getExistingDirectory(self, "Project folder (contains the images)", str(start))
        if d:
            self.open_project(Path(d))

    def open_project(self, root: Path):
        if not root.is_dir():
            QMessageBox.warning(self, "Open project", f"{root} is not a folder.")
            return
        if self.frame_dialog is not None:
            self.frame_dialog.reject()
        self.project = Project.open(root)
        try:
            self.local_frame = LocalFrame.load(root)
        except (ValueError, TypeError, OSError, OverflowError) as error:
            self.local_frame = None
            self.append_log(f"Ignoring invalid local frame: {error}")
        self.scene_view.frame = self.local_frame
        self.act_use_frame.blockSignals(True)
        self.act_use_frame.setChecked(self.local_frame is not None)
        self.act_use_frame.blockSignals(False)
        self.photo_view.reset_photos()
        self.scene_view.set_region(None)
        self.mmvii_ori = None
        self._studio_cloud_path = None
        self._studio_mesh_path = None
        self._cloud_cache = None
        self._mesh_cache = None
        self._last_volumes = []
        self._last_profiles = []
        self.products_view.set_contours(None)
        self.marker_store = markers.MarkerStore.load(self.project.root)
        self.scalebar_store = targmod.ScaleBarStore.load(self.project.root)
        self.shape_store = shapesmod.ShapeStore.load(self.project.root)
        self.py_console.bind_project(self.project.root)
        recent = [str(root)] + [p for p in self.settings.value("recent", [], type=list) if p != str(root)]
        self.settings.setValue("recent", recent[:10])
        self._fill_recent()
        self.setWindowTitle(f"MMVII Studio — {root.name}")
        self.append_log(f"Opened project {root}")
        self._update_actions()
        if not self.project.images:
            self.scan_images()
        else:
            self.refresh_all()

    def define_frame(self):
        if self.project is None:
            return
        self.tabs.setCurrentWidget(self.scene_view)
        if self.frame_dialog is None:
            dlg = FrameDialog(self.scene_view, self.project.root, self.local_frame, self)
            dlg.applied.connect(self._apply_frame)
            dlg.finished.connect(lambda _: setattr(self, "frame_dialog", None))
            self.frame_dialog = dlg
        self.frame_dialog.show()
        self.frame_dialog.raise_()

    def _apply_frame(self, frame):
        self.local_frame = frame
        self._update_actions()
        if self.act_use_frame.isChecked():
            self._toggle_frame(True)
        else:
            self.act_use_frame.setChecked(True)

    def _toggle_frame(self, enabled):
        view = self.scene_view
        view.frame = self.local_frame if enabled else None
        if view._pending:
            view.set_data(*view._pending[0], **view._pending[1])

    def export_frame(self):
        if not self.project or not self.local_frame:
            return
        src = self._default_cloud_ply()
        if src is None:
            filename, _ = QFileDialog.getOpenFileName(self, "Source point cloud in the original frame",
                                                      str(self.project.root), "Point cloud (*.ply)")
            if not filename:
                return
            src = Path(filename)
        filename, _ = QFileDialog.getSaveFileName(
            self, f"Export {src.name} · {self.local_frame.units}",
            str(src.with_name(f"{src.stem}_local.ply")), "Point cloud (*.ply)")
        if filename:
            try:
                self.local_frame.export_cloud(src, Path(filename))
                self.append_log(f"Exported full local cloud ({self.local_frame.units}) to {filename}")
            except (ValueError, OSError, MemoryError) as error:
                QMessageBox.warning(self, "Local cloud export", str(error))

    def choose_crs(self):
        p = self.project
        auto = Project(root=p.root, images=p.images).effective_crs().name
        dlg = CRSDialog(p.crs, auto, self)
        if dlg.exec():
            p.crs = dlg.edit.text()
            p.save()
            self.append_log(f"Project coordinate system: {p.crs or 'automatic'} ({p.effective_crs().name})")
            self.refresh_all()

    def scan_images(self):
        p = self.project
        dlg = QProgressDialog("Reading image metadata…", "Cancel", 0, 0, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)

        def progress(i, n, name):
            dlg.setMaximum(n)
            dlg.setValue(i)
            dlg.setLabelText(f"Reading {name} ({i + 1}/{n})")
            QApplication.processEvents()
            return not dlg.wasCanceled()

        p.scan_images(progress)
        dlg.close()
        p.save()
        n_gps = sum(im.has_gps for im in p.images)
        self.append_log(f"Scanned {len(p.images)} images in {len(p.captures)} captures, "
                        f"{n_gps} with GPS; bands: {', '.join(p.bands) or '-'}")
        for e in p.scan_errors[:20]:
            self.append_log(f"  skipped {e}")
        self.refresh_all()

    def extract_raw_bands(self):
        """Split each raw file's colour filter array into one 16-bit image per channel.

        MMVII computes on single-channel images, so a raw file handed to it straight
        arrives as the 8-bit preview inside it. Splitting the mosaic instead gives one
        full-depth plane per colour, which Studio then treats as the bands of a capture.
        """
        p = self.project
        raws = [im for im in p.images if im.is_raw]
        if not raws:
            QMessageBox.information(self, "Extract raw colour bands",
                                    "No raw images in this project. Run File ▸ Import ▸ Scan images first.")
            return

        first = raws[0]
        if not first.pixel_size_mm or not first.focal_mm:
            QMessageBox.warning(
                self, "Extract raw colour bands",
                f"{first.path} has no focal length or focal-plane resolution in its EXIF, so "
                "MMVII cannot be given a camera geometry. Extraction would produce images "
                "MMVII could not calibrate.")
            return

        n = len(raws)
        if QMessageBox.question(
                self, "Extract raw colour bands",
                f"Split {n} raw image{'s' if n != 1 else ''} into one 16-bit image per colour "
                f"channel?\n\nEach shot becomes a capture with {len(first.cfa_pattern) or 4} bands "
                "at half width and half height, and a camera is registered with MMVII for them."
        ) != QMessageBox.StandardButton.Yes:
            return

        dlg = QProgressDialog("Extracting colour bands…", "Cancel", 0, n, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)

        written = 0
        failed: list[str] = []
        for i, im in enumerate(raws):
            dlg.setValue(i)
            dlg.setLabelText(f"Extracting {im.path} ({i + 1}/{n})")
            QApplication.processEvents()
            if dlg.wasCanceled():
                break
            src = Path(p.root) / im.path
            try:
                written += len(extract_bayer_planes(src, src.parent))
            except ImportError:
                dlg.close()
                QMessageBox.critical(
                    self, "Extract raw colour bands",
                    "Reading raw files needs LibRaw, through the rawpy package.\n\n"
                    "Install it with:  pip install rawpy")
                return
            except Exception as e:  # one bad file should not lose the whole run
                failed.append(f"{im.path}: {e}")
        dlg.close()

        self.append_log(f"Extracted {written} band images from {n} raw files")
        for f in failed[:20]:
            self.append_log(f"  failed {f}")

        # Give MMVII a camera for the extracted planes: they carry no EXIF of their own.
        try:
            ri = read_raw_info(Path(p.root) / first.path)
            cam = bayer_camera(ri, first.pixel_size_mm, first.model or "Unknown camera",
                               focal_mm=first.focal_mm)
            mmvii.register_plane_camera(Path(p.root), cam, overwrite=True)
            self.append_log(
                f"Registered camera {cam.name!r} with MMVII: "
                f"{cam.image_size_px[0]}x{cam.image_size_px[1]} px, "
                f"{cam.pixel_size_micron[0]:.4f} micron pixels, "
                f"focal {cam.focal_mm} mm = {cam.focal_px:.1f} px")
        except Exception as e:
            self.append_log(f"Could not register the plane camera with MMVII: {e}")

        self.scan_images()

    def import_braw_motion(self):
        """Read the IMU of the Blackmagic RAW clips in the project and write attitude.

        A Pocket Cinema Camera records a gyroscope and an accelerometer into the .braw
        container. That gives an orientation per video frame, which MMVII can take as an
        initial attitude, and the rolling-shutter readout time, which is a systematic
        geometric error on every frame of a moving camera.
        """
        p = self.project
        root = Path(p.root)
        clips = sorted(q for q in root.rglob("*") if brawmod.is_braw(q))
        if not clips:
            QMessageBox.information(
                self, "BRAW camera motion",
                "No .braw clips in this project folder.\n\n"
                "Blackmagic records its IMU only into .braw, never into ProRes.")
            return

        n = len(clips)
        dlg = QProgressDialog("Reading camera motion…", "Cancel", 0, n, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)

        done = 0
        for i, clip_path in enumerate(clips):
            dlg.setValue(i)
            dlg.setLabelText(f"{clip_path.name} ({i + 1}/{n})")
            QApplication.processEvents()
            if dlg.wasCanceled():
                break
            try:
                imu = brawmod.read_imu(clip_path)
            except Exception as e:
                self.append_log(f"  {clip_path.name}: could not read ({e})")
                continue

            clip = imu.clip
            readout = clip.readout_time_ms
            self.append_log(
                f"{clip_path.name}: {clip.camera_type or 'unknown camera'} "
                f"fw {clip.firmware_version or '?'}, {clip.width}x{clip.height} @ "
                f"{clip.frame_rate and round(clip.frame_rate, 3)} fps, "
                f"rolling-shutter readout {readout and round(readout, 2)} ms")
            for w in imu.warnings:
                self.append_log(f"  ! {w}")

            if not imu.has_imu:
                self.append_log("  no IMU data in this clip")
                continue

            grav = imu.gravity_check()
            if grav:
                err = 100.0 * (grav - brawmod.STANDARD_GRAVITY) / brawmod.STANDARD_GRAVITY
                self.append_log(f"  accelerometer reads |g| = {grav:.3f} m/s^2 "
                                f"({err:+.2f}% vs standard gravity)")

            try:
                att = brawmod.frame_attitude(imu)
            except Exception as e:
                self.append_log(f"  could not integrate attitude: {e}")
                continue

            stem = clip_path.with_suffix("")
            csv = brawmod.write_attitude_csv(att, stem.with_name(stem.name + "_attitude.csv"),
                                             clip=clip)
            ori = brawmod.write_mmvii_ori(att, stem.with_name(stem.name + ".ori"),
                                          name_template=f"{clip_path.stem}_%06d.tif",
                                          clip=clip)
            focal = None
            try:
                focal = brawmod.focal_length_mm(clip_path)
            except Exception:
                pass
            pitch = brawmod.pixel_size_mm(clip)
            fpx = brawmod.focal_length_px(clip, focal)
            if focal:
                self.append_log(
                    f"  lens reported {focal:g} mm"
                    + (f", pixel pitch {pitch * 1000:.4f} micron -> focal {fpx:.1f} px"
                       if fpx else " (sensor size for this camera is unknown)"))
            self.append_log(f"  gravity tracking residual {att.gravity_residual_deg:.2f} deg; "
                            f"wrote {csv.name} and {ori.name}")
            done += 1

        dlg.close()
        self.append_log(
            f"Camera motion read for {done} of {n} clip(s). The .ori files hold attitude "
            "only: their positions are zeros, and the angles need a boresight rotation "
            "between the IMU and the lens before they are camera angles.")

    def import_ppk(self):
        p = self.project
        if not p.images:
            QMessageBox.information(self, "PPK geotags", "Scan the images first.")
            return
        dlg = PPKDialog(p.root, [im.path for im in p.images], ppk.load_settings(p.root), self)
        if not dlg.exec() or not dlg.tags:
            return
        ppk.save(p.root, dlg.tags, dlg.settings())
        self.append_log(f"PPK geotags: {ppk.summary(dlg.tags)} → {ppk.geotags_path(p.root)}")
        self.refresh_views()
        self.tabs.setCurrentWidget(self.map_view)

    def import_gcps(self):
        p = self.project
        sets = [s.name for s in p.gcp_sets()]
        last = self.settings.value("lastGCPFile", "", type=str)
        dlg = GCPImportDialog(p.crs, sets, self, path=last)
        if not dlg.exec():
            return
        self.settings.setValue("lastGCPFile", dlg.path_edit.text())
        set_name = dlg.set_name.text().strip()
        for w in dlg.warnings:
            self.append_log(f"  {w}")
        self._start_mmvii("GCP import", gcpmod.import_with_mmvii, root=p.root,
                          set_name=set_name, points=dlg.points, crs=dlg.crs_edit.text(),
                          project_crs=p.crs or None, sigma=dlg.sigma.value())

    # ---------------- offline MMVII ----------------
    def choose_mmvii(self):
        if ExecutableDialog(self.settings, self).exec():
            try:
                path, source = mmvii.resolve_executable()
                self.append_log(f"MMVII binary: {path} ({source})")
            except FileNotFoundError as e:
                self.append_log(str(e))

    def diagnose_mmvii(self):
        self._start_mmvii("Diagnostics", mmvii.probe)

    def _start_mmvii(self, purpose, fn, **kwargs):
        if self.native_worker is not None:
            return
        worker = MMVIIWorker(fn, parent=self, **kwargs)
        self.native_worker, self.native_purpose = worker, purpose
        self._native_job_id = self.jobs_pane.start_job(purpose, "MMVII")
        worker.log.connect(self._mmvii_log)
        worker.succeeded.connect(self._mmvii_done)
        worker.failed.connect(self._mmvii_failed)
        worker.cancelled.connect(self._mmvii_cancelled)
        worker.finished.connect(self._mmvii_finished)
        self._update_actions()
        worker.start()

    def _mmvii_log(self, text):
        # on_log supplies chunks, which may split a line. Insert rather than append.
        cursor = self.log.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        # maxBlockCount alone does not bound one huge unterminated progress line.
        excess = self.log.document().characterCount() - 2 * 1024 * 1024
        if excess > 0:
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(cursor.MoveOperation.Right, cursor.MoveMode.KeepAnchor, excess)
            cursor.removeSelectedText()
            cursor.movePosition(cursor.MoveOperation.End)
        self.log.setTextCursor(cursor)
        self.log.ensureCursorVisible()

    def _mmvii_done(self, result):
        self.jobs_pane.finish_job(self._native_job_id, "Succeeded")
        self._native_job_id = None
        if isinstance(result, mmvii.CapabilityReport):
            self.append_log(result.summary())
            QMessageBox.information(self, "MMVII diagnostics", result.summary())
        elif isinstance(result, mmvii_sfm.PipelineResult):
            self.append_log(f"MMVII {self.native_purpose} succeeded ({len(result.steps)} step(s)). "
                            "Timings and logs: Studio-MMVII/jobs/")
            if result.orientation is not None:
                self.mmvii_ori = result.orientation
                self.append_log(f"Loaded MMVII orientation {result.orientation.name}: "
                                f"{len(result.orientation.poses)} poses, "
                                f"{len(result.orientation.calibrations)} calibration(s)")
            self.refresh_all()
        elif (isinstance(result, tuple) and len(result) == 4
              and result[0] == "target_extract"):
            _, _res, obs, load_into_store = result
            self.append_log(
                f"MMVII {self.native_purpose} succeeded: detected {len(obs)} target observation(s). "
                "Timings and logs: Studio-MMVII/jobs/"
            )
            if load_into_store and obs and self.project is not None:
                for o in obs:
                    self.marker_store.set_obs(o)
                self.marker_store.save(self.project.root)
                self.append_log(f"Imported {len(obs)} target observation(s) into Studio MarkerStore.")
            self.refresh_all()
        else:
            self.append_log(f"MMVII {self.native_purpose} succeeded. Timings and logs: Studio-MMVII/jobs/")
            self.refresh_all()

    def _default_image_pattern(self) -> str:
        p = self.project
        if not p or not p.images:
            return r".*\.(jpg|jpeg|tif|tiff|png)$"
        band = self.band_filter.currentText()
        imgs = [im for im in p.images if im.enabled and (band in (ALL_BANDS, "") or im.band == band)]
        if not imgs:
            imgs = p.images
        suffixes = sorted({Path(im.path).suffix.lstrip(".") for im in imgs if Path(im.path).suffix})
        if len(suffixes) == 1:
            return rf".*\.{suffixes[0]}$"
        return r".*\.(" + "|".join(suffixes) + ")$" if suffixes else r".*"

    def analyze_image_quality(self):
        p = self.project
        if not p or not p.images:
            QMessageBox.information(self, "Analyze Image Quality", "Scan the images first.")
            return
        band = self.band_filter.currentText()
        targets = [im for im in p.images if band in (ALL_BANDS, "") or im.band == band]
        dlg = QProgressDialog("Analyzing image sharpness…", "Cancel", 0, len(targets), self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(200)

        def progress(i, n, name):
            dlg.setMaximum(n)
            dlg.setValue(i)
            dlg.setLabelText(f"Analyzing {name} ({i + 1}/{n})")
            QApplication.processEvents()
            return not dlg.wasCanceled()

        results, errors = qualmod.analyze_images(p.root, [im.path for im in targets], progress)
        dlg.close()
        for e in errors[:20]:
            self.append_log(f"  quality error: {e}")
        if not results:
            return

        for im in p.images:
            if im.path in results:
                im.quality = results[im.path].score
        qualmod.save_quality_report(p.root, results)

        qdlg = AnalyzeQualityDialog(results, self)
        if qdlg.exec() and qdlg.disable_below_threshold:
            thr = qdlg.threshold()
            disabled = 0
            for im in targets:
                if im.quality is not None and im.quality < thr:
                    im.enabled = False
                    disabled += 1
            self.append_log(f"Image quality analyzed ({len(results)} images); disabled {disabled} photo(s) < {thr:.2f}")
        else:
            self.append_log(f"Image quality analyzed for {len(results)} images.")
        p.save()
        self.refresh_views()

    def import_nixy_tiepoints(self):
        p = self.project
        if not p:
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Import NIXY tie-point file", str(p.root),
            "Tie-point files (*.nixy *.txt *.mes *.csv);;All files (*)",
        )
        if not path_str:
            return
        src = Path(path_str)
        name, ok = QInputDialog.getText(self, "Tie-point set name",
                                        "Name for this tie-point set:", text=src.stem)
        if not ok or not name.strip():
            return
        try:
            tp_set = tpmod.read_nixy(src, name=name.strip())
            tpmod.save_tiepoints(p.root, tp_set)
        except Exception as e:
            QMessageBox.critical(self, "Import Tie Points", str(e))
            return
        self.append_log(f"Imported {len(tp_set.tracks)} tie-point tracks ({tp_set.observation_count} obs) "
                        f"into Studio-TiePoints/{tp_set.name}")
        self._update_actions()
        if mmvii.find_mmvii() is not None and QMessageBox.question(
            self, "Import into MMVII",
            f"Run MMVII ImportTiePMul now to write MMVII-PhgrProj/MulTieP/{tp_set.name}?",
        ) == QMessageBox.StandardButton.Yes:
            self._start_mmvii("ImportTiePMul", tpmod.import_to_mmvii,
                              project_dir=p.root, tp_set=tp_set, out_set=tp_set.name)

    def clean_tiepoints(self):
        p = self.project
        if not p or self.mmvii_ori is None:
            QMessageBox.information(self, "Clean Tie Points",
                                    "Load an MMVII orientation and have a Studio tie-point set first.")
            return
        sets = tpmod.list_tiepoint_sets(p.root)
        if not sets:
            QMessageBox.information(self, "Clean Tie Points",
                                    "No Studio tie-point sets found. Import or match tie points first.")
            return
        chosen = sets[0]
        if len(sets) > 1:
            chosen, ok = QInputDialog.getItem(self, "Clean Tie Points", "Choose tie-point set:", sets, 0, False)
            if not ok:
                return
        tp_set = tpmod.load_tiepoints(p.root, chosen)
        dlg = CleanTiePointsDialog(tp_set, self.mmvii_ori, self)
        if not dlg.exec():
            return
        cleaned, summary = dlg.cleaned_result()
        tpmod.save_tiepoints(p.root, cleaned)
        self.append_log(
            f"Cleaned tie points '{tp_set.name}' -> '{cleaned.name}': "
            f"kept {summary.kept} / {summary.total_before} (removed {summary.removed}: "
            f"{summary.removed_by_criterion})"
        )
        self._update_actions()
        if dlg.cb_import_mmvii.isChecked() and mmvii.find_mmvii() is not None and cleaned.tracks:
            self._start_mmvii("ImportTiePMul", tpmod.import_to_mmvii,
                              project_dir=p.root, tp_set=cleaned, out_set=cleaned.name)

    def native_align_photos(self):
        p = self.project
        if not p:
            return
        mmvii_tp = tpmod.list_mmvii_tiepoint_dirs(p.root)
        studio_tp = tpmod.list_tiepoint_sets(p.root)
        gcp3d = [s.name for s in p.gcp_sets()]
        gcp2d = markers.list_mmvii_mesim_sets(p.root)
        dlg = NativeAlignDialog(
            p.root, self._default_image_pattern(), mmvii_tp, studio_tp, gcp3d, gcp2d, self
        )
        if not dlg.exec():
            return

        cfg = dlg.align_config()
        mode = dlg.source_mode()
        band = self.band_filter.currentText()
        enabled_imgs = [im.path for im in p.images
                        if im.enabled and (band in (ALL_BANDS, "") or im.band == band)]

        def _pipeline(cancel=None, on_log=None):
            if mode == "opencv_sift":
                if on_log:
                    on_log(f"Matching {len(enabled_imgs)} enabled images with OpenCV SIFT…\n")
                tp_set = tpmod.match_photos_opencv(
                    p.root, enabled_imgs, name=cfg.tiep_dir, options=dlg.match_options(),
                    cancel=cancel,
                    progress=lambda i, n, msg: on_log(f"  [{i}/{n}] {msg}\n") if on_log else None,
                )
                tpmod.import_to_mmvii(p.root, tp_set, out_set=cfg.tiep_dir, cancel=cancel, on_log=on_log)
            elif mode == "import_nixy":
                nixy_text = dlg.nixy_edit.text().strip()
                if not nixy_text:
                    raise ValueError("Choose a NIXY track file to import.")
                tp_set = tpmod.read_nixy(Path(nixy_text), name=cfg.tiep_dir)
                tpmod.import_to_mmvii(p.root, tp_set, out_set=cfg.tiep_dir, cancel=cancel, on_log=on_log)
            elif mode == "existing_studio":
                tp_set = tpmod.load_tiepoints(p.root, dlg.existing_studio.currentText())
                tpmod.import_to_mmvii(p.root, tp_set, out_set=cfg.tiep_dir, cancel=cancel, on_log=on_log)
            return mmvii_sfm.run_align_pipeline(p.root, cfg, cancel=cancel, on_log=on_log)

        self._start_mmvii(f"Align Photos ({cfg.ori_out})", _pipeline)

    def optimize_cameras(self):
        p = self.project
        if not p:
            return
        oris = [d.name for d in mmvii_ori.list_orientations(p.root)]
        if not oris and self.mmvii_ori is not None:
            oris = [self.mmvii_ori.name]
        if not oris:
            # No MMVII orientation yet: if Metashape is available, offer Align Photos
            if ms.find_metashape() is not None:
                self.metashape_align()
                return
            QMessageBox.information(
                self, "Optimize Cameras",
                "No MMVII orientation found in MMVII-PhgrProj/Ori/. Run Workflow ▸ Align Photos first.",
            )
            return
        tiep_dirs = tpmod.list_mmvii_tiepoint_dirs(p.root)
        gcp3d = [s.name for s in p.gcp_sets()]
        gcp2d = markers.list_mmvii_mesim_sets(p.root)
        dlg = OptimizeCamerasDialog(
            oris, tiep_dirs, gcp3d, gcp2d,
            topo_dirs=targmod.list_mmvii_topo_dirs(p.root),
            block_dirs=rigmod.list_mmvii_blocks(p.root),
            image_pattern=self._default_image_pattern(),
            active_ori=self.mmvii_ori.name if self.mmvii_ori else oris[0],
            control_names=self.reference_pane.control_marker_names(),
            check_names=self.reference_pane.check_marker_names(),
            parent=self,
        )
        if not dlg.exec():
            return
        cfg = dlg.optimize_config()
        self._start_mmvii(f"Optimize Cameras ({cfg.out_ori})",
                          mmvii_sfm.run_optimize_cameras, project_dir=p.root, cfg=cfg)

    # ---------------- Phase 4: coded targets, scale bars, rig & reflectance ----------------
    def detect_coded_targets(self):
        p = self.project
        if not p:
            return
        dlg = DetectTargetsDialog(p.root, self._default_image_pattern(), self)
        if not dlg.exec():
            return
        mode = dlg.detector_mode()
        load_into_store = dlg.cb_load_store.isChecked()
        if mode == "mmvii_circ":
            cfg = dlg.extract_config()

            def _run_extract(cancel=None, on_log=None):
                res, obs = targmod.extract_mmvii_targets(p.root, cfg, cancel=cancel, on_log=on_log)
                return ("target_extract", res, obs, load_into_store)

            self._start_mmvii(f"Detect Coded Targets ({cfg.out_mesim_set})", _run_extract)
            return

        # Optional OpenCV AprilTag / ArUco detector
        band = self.band_filter.currentText()
        imgs = [im.path for im in p.images
                if im.enabled and (band in (ALL_BANDS, "") or im.band == band)]
        if not imgs:
            QMessageBox.information(self, "Detect Coded Targets", "No enabled images to scan.")
            return
        try:
            obs = targmod.detect_apriltags_opencv(
                p.root, imgs, dictionary=dlg.april_dict.currentText(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Detect Coded Targets", str(e))
            return
        self.append_log(f"OpenCV AprilTag/ArUco detected {len(obs)} observation(s) across {len(imgs)} image(s).")
        if load_into_store and obs:
            for o in obs:
                self.marker_store.set_obs(o)
            self.marker_store.save(p.root)
            self.refresh_views()

    def print_coded_targets(self):
        p = self.project
        if not p:
            return
        dlg = PrintTargetsDialog(self)
        if not dlg.exec():
            return
        cfg = dlg.encoding_config()
        self._start_mmvii(
            f"Generate Coded Targets ({cfg.target_type})",
            targmod.generate_mmvii_targets, project_dir=p.root, cfg=cfg,
        )

    def manage_scalebars(self):
        p = self.project
        if not p:
            return
        marker_names = sorted({n for n, *_ in self._project_gcps} | set(self.marker_store.markers()))
        gcp_map = {n: (x, y, z) for n, x, y, z in self._project_gcps}
        evals = targmod.evaluate_scalebars(
            self.scalebar_store.bars, self.mmvii_ori, self.marker_store, gcp_coords=gcp_map,
        )
        dlg = ScaleBarsDialog(self.scalebar_store.bars, marker_names, evals, self)
        if not dlg.exec():
            return
        self.scalebar_store.bars = dlg.bars
        self.scalebar_store.save(p.root)
        self.append_log(f"Saved {len(self.scalebar_store.bars)} scale bar(s) to Studio-ScaleBars/scalebars.json")
        if dlg.export_to_mmvii and any(b.enabled for b in self.scalebar_store.bars):
            topo_dir = dlg.topo_dir_name()
            self._start_mmvii(
                f"ImportOBS ({topo_dir})",
                targmod.import_scalebars_to_mmvii,
                project_dir=p.root, bars=list(self.scalebar_store.bars), topo_dir=topo_dir,
            )
        self.refresh_views()

    def calibrate_rig(self):
        p = self.project
        if not p:
            return
        oris = [d.name for d in mmvii_ori.list_orientations(p.root)]
        if not oris and self.mmvii_ori is not None:
            oris = [self.mmvii_ori.name]
        dlg = RigCalibrationDialog(oris, p.bands, p.captures, self.mmvii_ori, self)
        if not dlg.exec():
            return
        cfg = dlg.rig_config()
        self._start_mmvii(
            f"Calibrate Rig ({cfg.block_out_dir})",
            rigmod.run_rig_calibration, project_dir=p.root, cfg=cfg,
        )

    def calibrate_reflectance(self):
        p = self.project
        if not p or not p.images:
            QMessageBox.information(self, "Calibrate Reflectance", "Scan the images first.")
            return
        dlg = CalibrateReflectanceDialog(p.root, p.bands, self)
        if not dlg.exec():
            return
        panel_str = dlg.panel_edit.text().strip()
        if not panel_str:
            QMessageBox.information(self, "Calibrate Reflectance", "Choose a reflectance panel image first.")
            return
        band = dlg.band_combo.currentText()
        albedo = dlg.spin_albedo.value()
        use_dls = dlg.cb_dls.isChecked()
        out_root = dlg.out_dir_edit.text().strip() or "Studio-Reflectance"
        targets = [im.path for im in p.images if im.enabled and (not p.bands or im.band == band)]
        if not targets:
            QMessageBox.information(self, "Calibrate Reflectance", f"No enabled images found for band {band!r}.")
            return
        try:
            cal = reflmod.calibrate_panel_factor(Path(panel_str), albedo, band=band)
        except Exception as e:
            QMessageBox.critical(self, "Calibrate Reflectance", str(e))
            return

        out_dir = p.root / out_root / band
        pdlg = QProgressDialog(f"Calibrating {band} reflectance…", "Cancel", 0, len(targets), self)
        pdlg.setWindowModality(Qt.WindowModality.WindowModal)
        pdlg.setMinimumDuration(200)

        def progress(i, n, name):
            pdlg.setMaximum(n)
            pdlg.setValue(i)
            pdlg.setLabelText(f"Calibrating {name} ({i + 1}/{n})")
            QApplication.processEvents()
            return not pdlg.wasCanceled()

        written, errors = reflmod.calibrate_band_images(
            p.root, targets, cal, out_dir, use_sun_sensor=use_dls, progress=progress,
        )
        pdlg.close()
        for e in errors[:20]:
            self.append_log(f"  reflectance error: {e}")
        self.append_log(
            f"Calibrated {len(written)} {band} image(s) -> {out_dir} "
            f"(albedo={cal.known_albedo:.4f}, factor={cal.scale_factor:.5g}, DLS={'on' if use_dls else 'off'})"
        )

    # ---------------- Phase 5: dense cloud, ground class, DSM/DTM, contours & Draw Patch ----------------
    def _default_cloud_ply(self) -> Path | None:
        if self._studio_cloud_path and self._studio_cloud_path.is_file():
            return self._studio_cloud_path
        if self.ms_products is not None:
            p = self.ms_products.get("Point cloud")
            if p is not None:
                cand = p.path(self.ms_products.out_dir, "ply")
                if cand and cand.is_file():
                    return cand
        return None

    def _available_dems(self) -> list[tuple[str, Path]]:
        dems: list[tuple[str, Path]] = []
        seen: set[Path] = set()
        for src_label, prods in (("Studio", self._merged_products), ("Metashape", self.ms_products)):
            if prods is None:
                continue
            for pr in prods.products:
                if pr.kind != "dem":
                    continue
                path = pr.path(prods.out_dir, "tif") or pr.path(prods.out_dir, "preview")
                if path and path.is_file() and path.resolve() not in seen:
                    seen.add(path.resolve())
                    name = pr.name if src_label == "Studio" else f"Metashape {pr.name}"
                    dems.append((name, path))
        return dems

    def build_dense_cloud(self):
        p = self.project
        if not p:
            return
        oris = [d.name for d in mmvii_ori.list_orientations(p.root)]
        if not oris and self.mmvii_ori is not None:
            oris = [self.mmvii_ori.name]
        dlg = BuildDenseCloudDialog(
            p.root, oris, active_ori=self.mmvii_ori.name if self.mmvii_ori else "", parent=self,
        )
        if not dlg.exec():
            return
        pid = dlg.provider_id()
        out_ws = p.root / (dlg.out_dir.text().strip() or "Studio-Dense")
        if pid == "import_ply":
            ply_str = dlg.ply_edit.text().strip()
            if not ply_str or not Path(ply_str).is_file():
                QMessageBox.information(self, "Build Point Cloud", "Choose a valid PLY point cloud file.")
                return
            self._studio_cloud_path = Path(ply_str)
            self._cloud_cache = None
            self.append_log(f"Loaded dense point cloud: {self._studio_cloud_path}")
            self.refresh_views()
            self.tabs.setCurrentWidget(self.scene_view)
            return

        ori_name = dlg.ori_combo.currentText().strip()
        ori_dir = p.root / "MMVII-PhgrProj" / "Ori" / ori_name
        if not ori_dir.is_dir():
            QMessageBox.information(self, "Build Point Cloud", f"MMVII orientation '{ori_name}' not found.")
            return
        ori = mmvii_ori.read_orientation(ori_dir)
        sparse_dir = densemod.export_mmvii_to_colmap(ori, out_ws / "sparse")
        self.append_log(f"Exported MMVII orientation '{ori.name}' -> COLMAP model in {sparse_dir}")
        if pid == "export_colmap":
            return

        import subprocess
        if pid == "colmap":
            cmds = densemod.build_colmap_mvs_commands(p.root, sparse_dir, out_ws / "colmap", dlg.downscale())
        elif pid == "openmvs":
            cmds = densemod.build_openmvs_commands(p.root, out_ws / "colmap", out_ws / "openmvs", max(0, dlg.downscale() // 2))
        else:
            QMessageBox.information(
                self, "MMVII Epipolar Dense Matching",
                "Exported sparse workspace. Run MMVII EpipRectification + DenseMatchEpipGen per stereo pair.",
            )
            return

        def _run_external(cancel=None, on_log=None):
            for cmd in cmds:
                if cancel and cancel.is_set():
                    raise RuntimeError("Dense MVS cancelled")
                if on_log:
                    on_log(f"=== {' '.join(cmd)} ===\n")
                proc = subprocess.run(cmd, cwd=p.root, capture_output=True, text=True)
                if on_log and proc.stdout:
                    on_log(proc.stdout)
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr or f"{cmd[0]} exited with code {proc.returncode}")
            fused = out_ws / "colmap" / "fused.ply"
            if fused.is_file():
                self._studio_cloud_path = fused
            return {"provider": pid, "workspace": str(out_ws)}

        self._start_mmvii(f"Dense MVS ({pid})", _run_external)

    def classify_ground_points(self):
        p = self.project
        if not p:
            return
        dlg = ClassifyGroundDialog(p.root, self._default_cloud_ply(), self)
        if not dlg.exec():
            return
        ply_in = Path(dlg.ply_edit.text().strip())
        if not ply_in.is_file():
            QMessageBox.information(self, "Classify Ground Points", "Choose an existing PLY point cloud.")
            return
        ply_out = p.root / densemod.STUDIO_PRODUCTS_DIR / f"{ply_in.stem}_classified.ply"
        try:
            res = densemod.classify_ground_points(
                ply_in, ply_out, dlg.config(), provider=str(dlg.provider_combo.currentData()),
            )
        except Exception as e:
            QMessageBox.critical(self, "Classify Ground Points", str(e))
            return
        self._studio_cloud_path = ply_out
        self._cloud_cache = None
        self.scene_view.cloud_mode.setCurrentText("Classes")
        self.append_log(
            f"Ground classification ({res['provider']}): {res['ground_points']:,} / {res['total_points']:,} "
            f"ground points ({res['ground_pct']}%) → {ply_out}"
        )
        self.refresh_views()
        self.tabs.setCurrentWidget(self.scene_view)

    def build_dem(self):
        p = self.project
        if not p:
            return
        region = self.scene_view.current_region()
        dlg = BuildDemDialog(p.root, self._default_cloud_ply(), has_region=region is not None, parent=self)
        if not dlg.exec():
            return
        ply_in = Path(dlg.ply_edit.text().strip())
        if not ply_in.is_file():
            QMessageBox.information(self, "Build DEM", "Choose an existing PLY point cloud.")
            return
        cfg = dlg.dem_config(region=region)
        try:
            out_dir = p.root / densemod.STUDIO_PRODUCTS_DIR
            densemod.build_dem_from_cloud(ply_in, out_dir, p.effective_crs(), cfg)
        except Exception as e:
            QMessageBox.critical(self, "Build DEM", str(e))
            return
        self.append_log(f"Built {cfg.label} from {ply_in.name} → {p.root / densemod.STUDIO_PRODUCTS_DIR}")
        self.refresh_views()
        self.tabs.setCurrentWidget(self.products_view)

    def generate_contours(self):
        p = self.project
        if not p:
            return
        dlg = BuildContoursDialog(p.root, self._available_dems(), self)
        if not dlg.exec():
            return
        dem_in = Path(dlg.dem_edit.text().strip())
        if not dem_in.is_file():
            QMessageBox.information(self, "Generate Contours", "Choose an existing DEM GeoTIFF.")
            return
        out_path = dlg.output_path()
        try:
            res = densemod.generate_contours(dem_in, out_path, dlg.contour_config())
        except Exception as e:
            QMessageBox.critical(self, "Generate Contours", str(e))
            return
        self.append_log(
            f"Generated contours ({res['provider']}, interval={res['interval']} m) → {out_path}"
        )
        if out_path.suffix.lower() in (".geojson", ".json"):
            self.products_view.set_contours(out_path)
            self.tabs.setCurrentWidget(self.products_view)

    def _on_ortho_patch_requested(self, product_name: str, polygon: list):
        p = self.project
        if not p or len(polygon) < 3:
            return
        # Resolve aligned cameras & Studio-Ortho parent folder (MMVII preferred if ortho came from MMVII)
        parent_dir: Path | None = None
        cams: list[orthomod.PosedCamera] = []
        if self.mmvii_ori is not None:
            cand = orthomod.read_studio(self.mmvii_ori.folder)
            if cand and cand.get(product_name) is not None:
                parent_dir = self.mmvii_ori.folder
                cams, _ = orthomod.cameras_from_mmvii(self.mmvii_ori, p.root, [im.path for im in p.images])
        if parent_dir is None and self.ms_result is not None:
            cand = orthomod.read_studio(self.ms_result.out_dir)
            if cand and cand.get(product_name) is not None:
                parent_dir = self.ms_result.out_dir
                cams, _ = orthomod.cameras_from_metashape(self.ms_result, p.root)
        if parent_dir is None or not cams:
            QMessageBox.information(self, "Draw Patch", "Could not locate aligned cameras for this Studio ortho.")
            return
        cam_names = [c.name for c in cams]
        chosen, ok = QInputDialog.getItem(
            self, "Draw Patch — Choose Source Image",
            f"Force pixels inside the drawn {len(polygon)}-vertex polygon to use image:",
            cam_names, 0, False,
        )
        if not ok or not chosen:
            return
        patch = orthomod.OrthoPatch(polygon=tuple((float(x), float(y)) for x, y in polygon), camera_name=chosen)
        try:
            orthomod.apply_ortho_patch(parent_dir, product_name, patch, cams, p.effective_crs())
        except Exception as e:
            QMessageBox.critical(self, "Draw Patch", str(e))
            return
        self.append_log(f"Applied Draw Patch on '{product_name}' using source image {chosen}")
        self.refresh_views()
        self.products_view.set_result(self._merged_products, self._units(), force=True)

    # ---------------- Phase 6: mesh/texture, shapes/volumes, batch, scripting & PDF report ----------------
    def _available_orthos(self) -> list[tuple[str, Path]]:
        orthos: list[tuple[str, Path]] = []
        seen: set[Path] = set()
        for prods in (self._merged_products, self.ms_products):
            if prods is None:
                continue
            for pr in prods.products:
                if pr.kind != "ortho":
                    continue
                path = pr.path(prods.out_dir, "tif") or pr.path(prods.out_dir, "preview")
                if path and path.is_file() and path.resolve() not in seen:
                    seen.add(path.resolve())
                    orthos.append((pr.name, path))
        return orthos

    def build_mesh(self):
        p = self.project
        if not p:
            return
        region = self.scene_view.current_region()
        dlg = BuildMeshDialog(
            p.root, self._available_dems(), self._available_orthos(),
            has_region=region is not None, parent=self,
        )
        if not dlg.exec():
            return
        pid = dlg.provider_id()
        if pid == "openmvs_mesh":
            import subprocess
            mvs_in = Path(dlg.mvs_edit.text().strip())
            if not mvs_in.is_file():
                QMessageBox.information(self, "Build Model", f"OpenMVS dense scene not found: {mvs_in}")
                return
            out_dir = Path(dlg.out_edit.text().strip() or (p.root / densemod.STUDIO_PRODUCTS_DIR / "surface_mesh.obj")).parent
            cmds = meshmod.build_openmvs_mesh_commands(
                mvs_in, out_dir,
                decimate=dlg.spin_decimate.value(),
                refine=dlg.cb_refine.isChecked(),
                texture=dlg.cb_texture.isChecked(),
            )

            def _run_mvs(cancel=None, on_log=None):
                for cmd in cmds:
                    if cancel and cancel.is_set():
                        raise RuntimeError("OpenMVS mesh cancelled")
                    if on_log:
                        on_log(f"=== {' '.join(cmd)} ===\n")
                    proc = subprocess.run(cmd, cwd=p.root, capture_output=True, text=True)
                    if on_log and proc.stdout:
                        on_log(proc.stdout)
                    if proc.returncode != 0:
                        raise RuntimeError(proc.stderr or f"{cmd[0]} exited with code {proc.returncode}")
                cand_obj = out_dir / "scene_mesh_textured.obj"
                if cand_obj.is_file():
                    self._studio_mesh_path = cand_obj
                    self._mesh_cache = None
                return {"provider": "openmvs_mesh", "out_dir": str(out_dir)}

            self._start_mmvii("OpenMVS Mesh & Texture", _run_mvs)
            return

        dem_p = Path(dlg.dem_edit.text().strip())
        if not dem_p.is_file():
            QMessageBox.information(self, "Build Model", "Choose an existing DEM GeoTIFF first.")
            return
        out_obj = Path(dlg.out_edit.text().strip() or (p.root / densemod.STUDIO_PRODUCTS_DIR / "surface_mesh.obj"))
        tex_raw = str(dlg.ortho_combo.currentData() or "")
        tex_p = Path(tex_raw) if tex_raw else None
        try:
            res = meshmod.build_mesh_from_dem(
                dem_p, out_obj,
                stride=dlg.spin_stride.value(),
                ortho_texture=tex_p,
                region=region if dlg.cb_region.isChecked() else None,
            )
        except Exception as e:
            QMessageBox.critical(self, "Build Model", str(e))
            return
        self._studio_mesh_path = out_obj
        self._mesh_cache = None
        self.append_log(
            f"Built 2.5D mesh: {res['vertices']:,} vertices, {res['faces']:,} faces, "
            f"area {res['surface_area_m2']:,.1f} m² → {out_obj}"
        )
        self.refresh_views()
        self.tabs.setCurrentWidget(self.scene_view)

    def manage_shapes_and_volumes(self):
        p = self.project
        if not p:
            return
        if self.shape_store is None:
            self.shape_store = shapesmod.ShapeStore.load(p.root)
        epsg = horizontal(p.effective_crs()).to_epsg()
        dlg = ShapesMeasureDialog(p.root, self.shape_store, self._available_dems(), epsg=epsg, parent=self)
        dlg.exec()
        if dlg.last_volume is not None:
            self._last_volumes = [v for v in self._last_volumes if v[0] != dlg.last_volume[0]] + [dlg.last_volume]
            name, vr = dlg.last_volume
            self.append_log(
                f"Stockpile Volume ({name}): cut {vr.cut_volume:.2f}, fill {vr.fill_volume:.2f}, "
                f"net {vr.net_volume:+.2f} m³ (area {vr.area_2d:.1f} m²)"
            )
        if dlg.last_profile is not None:
            self._last_profiles = [v for v in self._last_profiles if v[0] != dlg.last_profile[0]] + [dlg.last_profile]
            name, pr = dlg.last_profile
            self.append_log(f"Elevation Profile ({name}): 2D {pr.length_2d:.1f} m, 3D {pr.length_3d:.1f} m")

    def run_batch_process(self):
        p = self.project
        if not p:
            return
        dlg = BatchProcessDialog(p.root, parent=self)
        if not dlg.exec():
            return
        plan = dlg.batch_plan()
        if not plan.steps:
            return

        def _worker(cancel=None, on_log=None):
            res = batchmod.run_batch(p.root, plan, on_log=on_log, cancelled=cancel)
            if not res.ok:
                failed = [f"{s.label}: {s.error}" for s in res.steps if s.status == "failed"]
                raise RuntimeError("Batch failed: " + "; ".join(failed))
            return res.to_dict()

        self._start_mmvii(f"Batch ({len(plan.steps)} steps)", _worker)

    def generate_pdf_report(self):
        p = self.project
        if not p:
            return
        dlg = GenerateReportDialog(p.root, self)
        if not dlg.exec():
            return
        out_pdf = dlg.output_path()
        try:
            res = reportmod.generate_pdf_report(
                p.root, out_pdf, dlg.options(),
                ori=self.mmvii_ori,
                products=self._merged_products,
                volume_reports=self._last_volumes,
                profile_reports=self._last_profiles,
            )
        except Exception as e:
            QMessageBox.critical(self, "Generate Report", str(e))
            return
        self.append_log(f"Generated PDF Processing Report ({res['pages']} pages, {res['size_bytes']:,} bytes) → {out_pdf}")
        QMessageBox.information(self, "Generate Report", f"Saved {res['pages']}-page PDF report:\n{out_pdf}")

    def run_python_script(self):
        self.py_console_dock.show()
        self.py_console_dock.raise_()
        self.py_console.run_script_file_dialog()
        if self.project is not None:
            self.refresh_views()

    def _mmvii_failed(self, message):
        self.jobs_pane.finish_job(self._native_job_id, "Failed", message)
        self._native_job_id = None
        self.append_log(f"MMVII {self.native_purpose} failed: {message}")
        detail = "See the MMVII log."
        if self.native_purpose == "GCP import":
            detail += " Started jobs also have logs in Studio-MMVII/jobs/."
        QMessageBox.critical(self, "MMVII", message + "\n" + detail)

    def _mmvii_cancelled(self):
        self.jobs_pane.finish_job(self._native_job_id, "Cancelled")
        self._native_job_id = None
        self.append_log(f"MMVII {self.native_purpose} cancelled; partial outputs may remain.")

    def _mmvii_finished(self):
        self.native_worker.deleteLater()
        self.native_worker = None
        self._update_actions()

    def cancel_mmvii(self):
        if self.native_worker is not None:
            self.native_worker.cancel()

    def _cancel_active_job(self):
        if self.native_worker is not None:
            self.cancel_mmvii()
        elif self.ms_running:
            self.metashape_cancel()

    def closeEvent(self, event):
        # Do not destroy a QThread or abandon its process tree while it is running.
        if self.native_worker is not None:
            self.cancel_mmvii()
            self.append_log("Cancelling MMVII; close again after the job has stopped.")
            event.ignore()
            return
        if self.frame_dialog is not None:
            self.frame_dialog.reject()
        super().closeEvent(event)

    # ---------------- Metashape reference ----------------
    def metashape_align(self):
        p = self.project
        if not p.bands:
            QMessageBox.information(self, "Metashape", "Scan the images first.")
            return
        crs = p.effective_crs()
        rig = ms.rig_bands(p.bands)
        current = ms.MULTISPECTRAL if self.band_filter.currentText() == ALL_BANDS else self.band_filter.currentText()
        tags = ppk.read_geotags(ppk.geotags_path(p.root))
        dlg = AlignDialog(p.bands, current, p.root, crs.name, self, rig=rig,
                          geotags=ppk.summary(tags) if tags else "")
        if not dlg.exec():
            return
        band = dlg.band.currentText()
        extra = {}
        if tags and dlg.geotags.isChecked():
            extra["references"] = ppk.references(tags)
            extra["references_crs"] = ppk.load_settings(p.root).get("crs", "EPSG::4326")
        if band == ms.MULTISPECTRAL:
            images, _, skipped = ms.rig_images(p.captures, rig)
            extra["rig"] = rig
            self.append_log(f"Metashape: aligning {len(images) // len(rig)} captures of {', '.join(rig)} "
                            "as one multi-camera system…")
            if skipped:
                self.append_log(f"  skipped {len(skipped)} incomplete captures: {', '.join(skipped[:10])}"
                                + (" …" if len(skipped) > 10 else ""))
        else:
            images = [im.path for im in p.images if im.band == band]
            self.append_log(f"Metashape: aligning {len(images)} {band} images…")
        self._start_metashape(AlignWorker(root=p.root, images=images, crs=crs, label=band,
                                          out_dir=ms.band_out_dir(p.root, band), settings=dlg.settings(),
                                          scalebars=dlg.scale_bars(), **extra), self._metashape_done)

    def _start_metashape(self, worker: AlignWorker, done, tag: str = "Metashape"):
        # Keep the worker referenced after it finishes: its thread may still be unwinding.
        self.ms_worker, self.ms_tag = worker, tag
        self._ms_job_id = self.jobs_pane.start_job(tag, tag)
        worker.log.connect(self._metashape_log)
        worker.finished.connect(done)  # bound slots run in the GUI thread
        worker.failed.connect(self._metashape_failed)
        self.ms_running = True
        start_worker(worker, self)
        self._update_actions()

    def metashape_products(self):
        res = self.ms_result
        i = res.info
        label = i.get("label") or res.out_dir.name
        dlg = ProductsDialog(label, res.out_dir, bool(i.get("bands")),
                             i.get("georeferenced", not i.get("local_frame", False)), self)
        if not dlg.exec():
            return
        self.append_log(f"Metashape: building products from the {label} alignment…")
        self._start_metashape(AlignWorker(ms.build_products, align_dir=res.out_dir, settings=dlg.settings(),
                                          bands=i.get("bands") or []), self._products_done)

    def _products_done(self, res: ms.ProductsResult):
        self.ms_running = False
        self.jobs_pane.finish_job(self._ms_job_id, "Succeeded", str(res.out_dir))
        self._ms_job_id = None
        i = res.info
        self.append_log(f"Metashape {i.get('metashape_version')}: products in {i.get('total_s')} s → {res.out_dir}")
        for p in res.products:
            self.append_log(f"  {p.name}: {', '.join(p.files.values()) or 'no files'}")
        for w in i.get("warnings", []):
            self.append_log(f"  warning: {w}")
        self.statusBar().clearMessage()
        self.refresh_views()
        self.tabs.setCurrentWidget(self.products_view)
        self._update_actions()

    def load_mmvii_orientation(self, folder: Path | None = None):
        if self.project is None:
            return
        if folder is None:
            oris = mmvii_ori.list_orientations(self.project.root)
            if oris:
                names = [o.name for o in oris] + ["Other folder…"]
                name, ok = QInputDialog.getItem(self, "Load MMVII orientation", "MMVII orientation", names, 0, False)
                if not ok:
                    return
                folder = next((o for o in oris if o.name == name), None)
            if folder is None:
                d = QFileDialog.getExistingDirectory(self, "MMVII orientation folder (Ori-PerspCentral-*.xml)",
                                                     str(self.project.root))
                if not d:
                    return
                folder = Path(d)
        self.set_mmvii_orientation(Path(folder))

    def set_mmvii_orientation(self, folder: Path | None):
        if folder is None:
            self.mmvii_ori = None
            self.refresh_views()
            return
        try:
            ori = mmvii_ori.read_orientation(Path(folder))
        except (OSError, ValueError, KeyError) as e:
            self.append_log(f"Cannot read MMVII orientation in {folder}: {e}")
            QMessageBox.warning(self, "MMVII orientation", f"Cannot read {folder}:\n{e}")
            return
        if not ori.poses:
            QMessageBox.warning(self, "MMVII orientation", f"No Ori-PerspCentral-*.xml in {folder}.")
            return
        self.mmvii_ori = ori
        self.append_log(f"Loaded MMVII orientation {ori.name}: {len(ori.poses)} poses, "
                        f"{len(ori.calibrations)} calibration(s) ({ori.folder})")
        self.refresh_views()

    def export_mmvii_calibration(self):
        if self.mmvii_ori is None or not self.mmvii_ori.calibrations:
            return
        names = sorted(self.mmvii_ori.calibrations)
        name = names[0]
        if len(names) > 1:
            name, ok = QInputDialog.getItem(self, "Export MMVII calibration", "Calibration", names, 0, False)
            if not ok:
                return
        default = str(self.project.root / f"{name}.xml") if self.project else f"{name}.xml"
        dest, _ = QFileDialog.getSaveFileName(self, "Export Metashape calibration XML", default, "XML (*.xml)")
        if not dest:
            return
        lensmod.write_metashape_calibration(Path(dest), self.mmvii_ori.calibrations[name])
        self.append_log(f"Exported MMVII calibration '{name}' → {dest}")

    def orthorectify(self):
        use_ms = (self.ms_result is not None and self.ms_result.info.get("georeferenced", True)
                  and not self.ms_result.info.get("local_frame"))
        use_mmvii = (self.mmvii_ori is not None and bool(self.mmvii_ori.poses)
                     and bool(self.mmvii_ori.calibrations))
        if use_ms and use_mmvii:
            choice, ok = QInputDialog.getItem(
                self, "Orthorectify source", "Alignment to orthorectify",
                [f"MMVII ({self.mmvii_ori.name})", f"Metashape ({self.ms_result.info.get('label') or self.ms_result.out_dir.name})"],
                0, False,
            )
            if not ok:
                return
            use_ms = choice.startswith("Metashape")
        dems = self._available_dems()
        if use_ms:
            res = self.ms_result
            label = res.info.get("label") or res.out_dir.name
            dlg = OrthoDialog(label, dems, self._units(), self.project.root, self)
            if not dlg.exec():
                return
            s = dlg.settings()
            self.append_log(f"Ortho: orthorectifying the {label} images on {s.dem_label}…")
            self._start_metashape(AlignWorker(orthomod.orthorectify, align_dir=res.out_dir, root=self.project.root,
                                              crs=self.project.effective_crs(), settings=s), self._ortho_done, "Ortho")
        elif use_mmvii:
            ori = self.mmvii_ori
            label = f"MMVII {ori.name}"
            proj_bands = sorted({im.band for im in self.project.images if im.band}) if self.project else []
            has_refl = (self.project.root / "Studio-Reflectance").is_dir() if self.project else False
            dlg = OrthoDialog(
                label, dems, self._units(), self.project.root, self,
                bands=proj_bands, has_reflectance=has_refl,
            )
            if not dlg.exec():
                return
            s = dlg.settings()
            self.append_log(f"Ortho: orthorectifying {label} images on {s.dem_label}…")
            imgs = [im.path for im in self.project.images] if self.project else []
            img_infos = list(self.project.images) if self.project else []
            self._start_metashape(
                AlignWorker(orthomod.orthorectify_mmvii, ori_dir=ori.folder, root=self.project.root,
                            crs=self.project.effective_crs(), settings=s, image_paths=imgs, images=img_infos),
                self._ortho_done, "Ortho",
            )

    def _ortho_done(self, res: ms.ProductsResult):
        self.ms_running = False
        self.jobs_pane.finish_job(self._ms_job_id, "Succeeded", str(res.out_dir))
        self._ms_job_id = None
        self.statusBar().clearMessage()
        self.refresh_views()
        self.tabs.setCurrentWidget(self.products_view)
        self._update_actions()

    def _units(self) -> str:
        hcrs = horizontal(self.project.effective_crs())
        unit = hcrs.axis_info[0].unit_name if hcrs.axis_info else "metre"
        return {"metre": "m", "US survey foot": "ftUS", "foot": "ft"}.get(unit, unit)

    def _metashape_log(self, line: str):
        # progress lines come every 10 %; keep the log readable
        if not line.endswith("%") or line.endswith(" 0%") or line.endswith("100%"):
            self.append_log(f"  [{self.ms_tag}] {line}")
        self.statusBar().showMessage(f"{self.ms_tag}: {line}")

    def metashape_cancel(self):
        if self.ms_running:
            self.ms_worker.cancel()

    def _metashape_done(self, res: ms.AlignResult):
        self.ms_running = False
        self.jobs_pane.finish_job(self._ms_job_id, "Succeeded", str(res.out_dir))
        self._ms_job_id = None
        band = res.info.get("label", "")
        i = res.info
        self.append_log(f"Metashape {i.get('metashape_version')}: aligned {i.get('aligned')} of "
                        f"{i.get('images')} images in {i.get('total_s')} s → {res.out_dir}")
        for w in i.get("warnings", []):
            self.append_log(f"  warning: {w}")
        self.statusBar().clearMessage()
        shown = ALL_BANDS if band == ms.MULTISPECTRAL else band
        if self.band_filter.currentText() != shown:
            self.band_filter.setCurrentText(shown)  # refresh_views loads the result
        else:
            self.refresh_views()  # table, and cameras in the 3D view
        self.tabs.setCurrentWidget(self.ms_tab)
        self._update_actions()

    def _metashape_failed(self, message: str, log: str):
        self.ms_running = False
        self.jobs_pane.finish_job(self._ms_job_id, "Failed", message)
        self._ms_job_id = None
        self.statusBar().clearMessage()
        if log:
            self.append_log(log)
        self.append_log(f"{self.ms_tag} failed: {message}")
        QMessageBox.critical(self, self.ms_tag, f"{message}\n\nSee the log for details.")
        self._update_actions()

    def metashape_compare(self):
        oris = cmpmod.list_mmvii_oris(self.project.root)
        if oris:
            names = [o.name for o in oris] + ["Other folder…"]
            name, ok = QInputDialog.getItem(self, "Compare with MMVII", "MMVII orientation", names, 0, False)
            if not ok:
                return
            folder = next((o for o in oris if o.name == name), None)
        else:
            folder = None
        if folder is None:
            d = QFileDialog.getExistingDirectory(self, "MMVII orientation folder (Ori-PerspCentral-*.xml)",
                                                 str(self.project.root))
            if not d:
                return
            folder = Path(d)
        other = cmpmod.read_mmvii_ori(folder)
        if not other:
            QMessageBox.warning(self, "Compare", f"No Ori-PerspCentral-*.xml in {folder}.")
            return
        ref = {c.path: c.est for c in self.ms_result.cameras if c.est is not None}
        self.ms_comparison = cmpmod.compare_centers(ref, other, label=folder.name)
        self.append_log(f"Metashape vs MMVII {folder.name}: {self.ms_comparison.summary()}")
        self._fill_metashape()

    def _load_metashape(self, band: str):
        if band == ALL_BANDS:
            band = ms.MULTISPECTRAL
        out = ms.band_out_dir(self.project.root, band) if band else None
        prev = self.ms_result.out_dir if self.ms_result else None
        try:
            self.ms_result = ms.read_result(out) if out and ms.has_result(out) else None
        except (OSError, ValueError, KeyError) as e:
            self.append_log(f"Cannot read Metashape result in {out}: {e}")
            self.ms_result = None
        if (self.ms_result.out_dir if self.ms_result else None) != prev:
            self.ms_comparison = None
        self.ms_products = None
        if self.ms_result is not None and ms.has_products(ms.products_dir(out)):
            try:
                self.ms_products = ms.read_products(ms.products_dir(out))
            except (OSError, ValueError, KeyError) as e:
                self.append_log(f"Cannot read Metashape products in {ms.products_dir(out)}: {e}")
        # Auto-discover an MMVII orientation when none is loaded yet for this project
        if self.mmvii_ori is not None and not self.mmvii_ori.folder.is_dir():
            self.mmvii_ori = None
        if self.mmvii_ori is None and self.project is not None:
            oris = mmvii_ori.list_orientations(self.project.root)
            if oris:
                try:
                    self.mmvii_ori = mmvii_ori.read_orientation(oris[0])
                except (OSError, ValueError, KeyError) as e:
                    self.append_log(f"Cannot read MMVII orientation in {oris[0]}: {e}")
        studio = None
        if self.ms_result is not None:
            try:
                studio = orthomod.read_studio(out)
            except (OSError, ValueError, KeyError) as e:
                self.append_log(f"Cannot read Studio orthos in {orthomod.studio_dir(out)}: {e}")
        mmvii_studio = None
        if self.mmvii_ori is not None:
            try:
                mmvii_studio = orthomod.read_studio(self.mmvii_ori.folder)
            except (OSError, ValueError, KeyError) as e:
                self.append_log(f"Cannot read Studio orthos in {orthomod.studio_dir(self.mmvii_ori.folder)}: {e}")
        studio_prods = None
        sp_dir = self.project.root / densemod.STUDIO_PRODUCTS_DIR
        if ms.has_products(sp_dir):
            try:
                studio_prods = ms.read_products(sp_dir)
            except (OSError, ValueError, KeyError) as e:
                self.append_log(f"Cannot read Studio products in {sp_dir}: {e}")
        merged = orthomod.merge_products(self.ms_products, studio)
        merged = orthomod.merge_products(merged, mmvii_studio)
        merged = orthomod.merge_products(merged, studio_prods)
        self._merged_products = merged
        self.products_view.set_result(merged, self._units())
        self.qc_view.set_context(self.project.root, merged, self._project_gcps, self._units())
        sensors = (self.ms_result.info.get("sensors") or []) if self.ms_result else []
        self.lens_view.set_mmvii(self.mmvii_ori.name if self.mmvii_ori else "",
                                 self.mmvii_ori.calibrations if self.mmvii_ori else {})
        self.lens_view.set_metashape(band if self.ms_result else "",
                                     lensmod.calibration_files(out, sensors) if self.ms_result else [])
        self._fill_metashape()
        self._update_actions()

    def _fill_metashape(self):
        res = self.ms_result
        if res is None:
            self.ms_summary.setText("No Metashape result for this band. Workflow ▸ Align Photos runs one"
                                    + (f" ({ms.MULTISPECTRAL} for {ALL_BANDS})." if self.band_filter.currentText()
                                       == ALL_BANDS else "."))
            _fill(self.ms_table, [])
            return
        i = res.info
        errs = sorted(c.gps_error for c in res.cameras if c.gps_error is not None)
        unit = "captures" if i.get("bands") else "images"
        text = (f"Metashape {i.get('metashape_version')}, {i.get('crs_name')}: {res.n_aligned} of "
                f"{len(res.cameras)} {unit} aligned, {i.get('tie_points', 0)} tie points, "
                f"{i.get('total_s')} s.")
        if i.get("bands"):
            text += f" Multi-camera system: {', '.join(i['bands'])}."
        if errs:
            text += f" Estimated vs GPS position: median {errs[len(errs) // 2]:.2f}, max {errs[-1]:.2f}."
        if i.get("local_frame"):
            text += " No camera positions: local frame" + (", scaled by scale bars." if res.scalebars else ".")
        if res.markers:
            text += "\nMarkers: " + "; ".join(
                f"{m.label} ({m.n_projections} images, {_fmt(m.error_px, 2) or '–'} px)" for m in res.markers)
        if res.scalebars:
            text += "\nScale bars (given → estimated, error): " + "; ".join(
                f"{b.label} {_fmt(b.distance, 4)} → {_fmt(b.estimated, 4)} m, "
                f"{'–' if b.error is None else f'{b.error * 1000:+.1f} mm'}" for b in res.scalebars)
        diffs = {}
        if self.ms_comparison is not None:
            text += f"\nMMVII {self.ms_comparison.label}: {self.ms_comparison.summary()}."
            diffs = {r.name: r for r in self.ms_comparison.rows}
        text += f"\n{res.out_dir}"
        self.ms_summary.setText(text)
        rows = []
        for c in res.cameras:
            est, ypr = c.est or (None,) * 3, c.ypr or (None,) * 3
            d = diffs.get(cmpmod.image_key(c.path))
            rows.append([Path(c.path).name, "yes" if c.enabled else "no", "yes" if c.aligned else "no",
                         _fmt(c.quality), *(_fmt(v) for v in est), *(_fmt(v, 2) for v in ypr),
                         _fmt(c.gps_error), _fmt(d.raw_dist) if d else "",
                         _fmt(d.residual_dist) if d else ""])
        _fill(self.ms_table, rows)

    # ---------------- views ----------------
    def refresh_all(self):
        p = self.project
        cur = self.band_filter.currentText()
        self.band_filter.blockSignals(True)
        self.band_filter.clear()
        bands = p.bands if p else []
        self.band_filter.addItems(([ALL_BANDS] if len(bands) > 1 else []) + bands)
        # Default to one band: the book processes each band separately, starting with Blue.
        default = cur if cur in bands or cur == ALL_BANDS else (bands[0] if bands else "")
        self.band_filter.setCurrentText(default)
        self.band_filter.blockSignals(False)
        self.lens_view.set_cameras(p.root if p else None, p.cameras_summary() if p else [])
        self.refresh_views()

    def refresh_views(self):
        p = self.project
        if p is None:
            return
        crs = p.effective_crs()
        hcrs = horizontal(crs)
        units = hcrs.axis_info[0].unit_name if hcrs.axis_info else ""
        band = self.band_filter.currentText()
        imgs = [im for im in p.images if band in (ALL_BANDS, "") or im.band == band]
        gps = [im for im in imgs if im.has_gps]
        xy = to_map_xy([(im.lon, im.lat) for im in gps], crs) if gps else []
        pos = {im.path: (x, y) for im, (x, y) in zip(gps, xy)}

        gcp_rows, map_gcps, scene_gcps = [], [], []
        for s in p.gcp_sets():
            scrs = crs
            try:
                scrs = CRS.from_user_input(s.crs) if s.crs else crs
                gxy = reproject_xy([(g.x, g.y) for g in s.points], scrs, crs)
            except Exception as e:
                self.append_log(f"GCP set {s.name}: cannot convert from '{s.crs}': {e}")
                gxy = [(g.x, g.y) for g in s.points]
            nd = 8 if scrs.is_geographic else 3
            for g, (x, y) in zip(s.points, gxy):
                gcp_rows.append(MarkerRefRow(
                    set_name=s.name, name=g.name, x=g.x, y=g.y, z=g.z, sigma=g.sigma, nd=nd,
                    is_control=self.reference_pane.marker_is_control(g.name),
                ))
                map_gcps.append(MapGCP(g.name, x, y))
                scene_gcps.append((g.name, x, y, g.z))
        self._project_gcps = list(scene_gcps)
        self._load_metashape(band)

        cams = [MapCamera(im.path, im.band, *pos[im.path]) for im in gps]
        if not cams and self.mmvii_ori is not None and self.mmvii_ori.poses:
            by_name = {Path(im.path).name: im for im in imgs}
            for pose in self.mmvii_ori.poses:
                im = by_name.get(pose.image_key)
                cams.append(MapCamera(
                    im.path if im else pose.image,
                    (im.band if im and im.band else "MMVII"),
                    pose.center[0], pose.center[1],
                ))
        shown = {im.path for im in imgs}
        tags = [g for g in ppk.read_geotags(ppk.geotags_path(p.root)) if g.image in shown]
        txy = to_map_xy([(g.lon, g.lat) for g in tags], crs) if tags else []
        self.map_view.set_data(cams, map_gcps, crs.name, f"({units})" if units else "",
                               geotags=[(x, y, g.quality) for g, (x, y) in zip(tags, txy)])
        self._update_scene(gps, pos, crs, scene_gcps)

        # Populate unified Reference, Workspace, and Photos docks
        ms_by_key = {}
        if self.ms_result is not None:
            ms_by_key = {cmpmod.image_key(c.path): c for c in self.ms_result.cameras}
        mmvii_by_key = self.mmvii_ori.pose_by_image() if self.mmvii_ori is not None else {}

        cam_ref_rows: list[CameraRefRow] = []
        aligned_keys: set[str] = set()
        photo_items: list[dict] = []
        for im in imgs:
            key = Path(im.path).name
            m_pose = mmvii_by_key.get(key)
            ms_cam = ms_by_key.get(key)
            est_xyz, ypr, err_m, qual, aligned, stag = None, None, None, im.quality, False, ""
            if m_pose is not None:
                est_xyz, ypr, aligned, stag = m_pose.center, m_pose.ypr, True, "MMVII"
                aligned_keys.add(key)
            elif ms_cam is not None and ms_cam.aligned:
                est_xyz, ypr, err_m, aligned, stag = (
                    ms_cam.est, ms_cam.ypr, ms_cam.gps_error, True, "Metashape"
                )
                if qual is None:
                    qual = ms_cam.quality
                aligned_keys.add(key)
            elif ms_cam is not None and qual is None:
                qual = ms_cam.quality
            cam_ref_rows.append(CameraRefRow(
                path=im.path, name=key, band=im.band, lon=im.lon, lat=im.lat, alt=im.alt,
                src_x=pos.get(im.path, (None, None))[0], src_y=pos.get(im.path, (None, None))[1],
                focal_mm=im.focal_mm, datetime=im.datetime or "", est_xyz=est_xyz, ypr=ypr,
                err_m=err_m, quality=qual, enabled=im.enabled, aligned=aligned, source_tag=stag,
            ))
            photo_items.append({"path": im.path, "band": im.band, "aligned": aligned,
                                "markers": self._marker_count_for_image(im.path)})

        # Attach marker projection counts from Metashape (or native markers in subclasses)
        ms_markers = {m.label: m for m in (self.ms_result.markers if self.ms_result else [])}
        for mr in gcp_rows:
            cnt = self._projection_count_for_marker(mr.name)
            if cnt:
                mr.projections = cnt
            elif mr.name in ms_markers:
                mr.projections = ms_markers[mr.name].n_projections
                mr.error_px = ms_markers[mr.name].error_px
        self.reference_pane.set_cameras(cam_ref_rows)
        self.reference_pane.set_markers(gcp_rows)
        gcp_xyz = {n: (x, y, z) for n, x, y, z in self._project_gcps}
        sb_evals = targmod.evaluate_scalebars(
            self.scalebar_store.bars, self.mmvii_ori, self.marker_store, gcp_coords=gcp_xyz,
        )
        sb_rows = [
            ScaleBarRefRow(ev.scale_bar.label, ev.scale_bar.distance_m, ev.estimated_m, ev.error_mm)
            for ev in sb_evals
        ]
        seen_sb = {r.label for r in sb_rows}
        for b in (self.ms_result.scalebars if self.ms_result else []):
            if b.label not in seen_sb:
                sb_rows.append(ScaleBarRefRow(
                    b.label, b.distance, b.estimated,
                    None if b.error is None else b.error * 1000.0,
                ))
        self.reference_pane.set_scalebars(sb_rows)
        self.photos_pane.set_photos(p.root, photo_items)
        self.workspace_pane.set_data(
            p.root.name,
            images=p.images,
            aligned_keys=aligned_keys,
            markers=[(m.name, self.reference_pane.marker_is_control(m.name), m.projections) for m in gcp_rows],
            scalebars=[(s.label, s.distance) for s in sb_rows],
            mmvii_oris=mmvii_ori.list_orientations(p.root),
            active_mmvii_ori=self.mmvii_ori.folder if self.mmvii_ori else None,
            products=self._merged_products.products if self._merged_products else [],
            georeferenced=bool(gps or scene_gcps),
        )

        # Sync marker list & open photo overlays
        marker_names = sorted({n for n, *_ in self._project_gcps} | set(self.marker_store.markers()))
        self.photo_view.set_markers_list(marker_names)
        if self.photo_view.image_path:
            self.photo_view.update_overlays(self._overlays_for_photo(self.photo_view.image_path))

        n_gcp = len(map_gcps)
        ori_tag = f"  |  MMVII Ori: {self.mmvii_ori.name} ({len(self.mmvii_ori.poses)})" if self.mmvii_ori else ""
        self.status_label.setText(f"{p.root}  |  {crs.name}  |  {len(p.images)} images, "
                                  f"{len(p.captures)} captures  |  {n_gcp} GCPs{ori_tag}")

    def _marker_count_for_image(self, image_path: str) -> int:
        return self.marker_store.count_for_image(image_path)

    def _projection_count_for_marker(self, marker_name: str) -> int:
        return self.marker_store.count_for_marker(marker_name)

    def _overlays_for_photo(self, rel_path: str) -> list[MarkerOverlay]:
        """Combine saved 2D marker pins with predicted 3D->2D reprojections for rel_path."""
        saved = self.marker_store.for_image(rel_path)
        projected: dict[str, tuple[float, float]] = {}
        key = Path(rel_path).name
        if self.mmvii_ori is not None and self._project_gcps:
            pose = self.mmvii_ori.pose_by_image().get(key)
            cal = self.mmvii_ori.calibration_for(pose) if pose is not None else None
            if pose is not None and cal is not None:
                for name, x, y, z in self._project_gcps:
                    u, v = mmvii_ori.project_world_points(pose, cal, np.array([x, y, z], dtype=float))
                    if np.isfinite(u) and np.isfinite(v) and -cal.width * 0.25 <= u <= cal.width * 1.25 \
                            and -cal.height * 0.25 <= v <= cal.height * 1.25:
                        projected[name] = (u, v)
        names = sorted(set(saved) | set(projected))
        overlays = []
        for name in names:
            obs = saved.get(name)
            overlays.append(MarkerOverlay(
                name=name,
                pinned=(obs.u, obs.v) if obs is not None else None,
                state=obs.state if obs is not None else "pinned",
                projected=projected.get(name),
            ))
        return overlays

    def open_photo(self, rel_path: str, focus_marker: str | None = None):
        if self.project is None or not rel_path:
            return
        full = Path(rel_path) if Path(rel_path).is_absolute() else self.project.root / rel_path
        overlays = self._overlays_for_photo(rel_path)
        paths = self.photos_pane.visible_paths()
        neighbors = []
        if len(paths) > 1 and rel_path in paths:
            i = paths.index(rel_path)
            neighbors = [self.project.root / paths[(i + step) % len(paths)] for step in (1, -1)]
        self.photo_view.set_photo(rel_path, full, overlays, focus_marker=focus_marker, neighbors=neighbors)
        self.tabs.setCurrentWidget(self.photo_view)
        self.select_image(rel_path)

    def _on_marker_pinned(self, rel_path: str, marker_name: str, u: float, v: float):
        if self.project is None:
            return
        self.marker_store.set_obs(markers.MarkerObs(marker=marker_name, image=rel_path, u=u, v=v, state="pinned"))
        self.marker_store.save(self.project.root)
        self.append_log(f"Pinned marker {marker_name} on {Path(rel_path).name} at ({u:.2f}, {v:.2f}) px")
        self.refresh_views()

    def _on_marker_removed(self, rel_path: str, marker_name: str):
        if self.project is None:
            return
        if self.marker_store.remove(rel_path, marker_name):
            self.marker_store.save(self.project.root)
            self.append_log(f"Removed marker {marker_name} pin from {Path(rel_path).name}")
            self.refresh_views()

    def write_mesim_xml(self, set_name: str | None = None):
        if self.project is None or not self.marker_store.all_observations():
            return
        if not set_name:
            set_name, ok = QInputDialog.getText(self, "Write MMVII MesIm XML", "Measure set name", text="StudioMarkers")
            if not ok or not set_name.strip():
                return
            set_name = set_name.strip()
        folder = self.project.root / "MMVII-PhgrProj" / "PointsMeasure" / set_name
        written = markers.write_mesim_xml(folder, self.marker_store)
        self.append_log(f"Wrote {len(written)} MMVII MesIm XML file(s) → {folder}")

    def export_mesim_mmvii(self, set_name: str | None = None):
        if self.project is None or not self.marker_store.all_observations():
            return
        if not set_name:
            set_name, ok = QInputDialog.getText(self, "Export via MMVII ImportMesImGCP", "Measure set name",
                                                text="StudioMarkers")
            if not ok or not set_name.strip():
                return
            set_name = set_name.strip()
        self._start_mmvii("Marker export", markers.export_with_mmvii,
                          root=self.project.root, out_set=set_name, store=self.marker_store)

    def _add_chunk(self):
        self.workspace_pane.add_chunk()
        self.refresh_views()

    def _open_product(self, name: str):
        idx = self.products_view.layer.findText(name)
        if idx >= 0:
            self.products_view.layer.setCurrentIndex(idx)
        self.tabs.setCurrentWidget(self.products_view)

    def _on_marker_role_changed(self, name: str, is_control: bool):
        role = "Control" if is_control else "Check"
        self.append_log(f"Marker {name} → {role} point")
        self.refresh_views()

    def _filter_photos_by_marker(self, marker_name: str):
        """Filter the Photos dock to images that see marker_name (using MMVII or Metashape poses)."""
        if self.project is None:
            return
        pt = next(((x, y, z) for n, x, y, z in self._project_gcps if n == marker_name), None)
        if pt is None:
            return
        matching: set[str] = set()
        if self.mmvii_ori is not None:
            by_name = {Path(im.path).name: im.path for im in self.project.images}
            xyz = np.array(pt, dtype=float)
            for pose in self.mmvii_ori.poses:
                cal = self.mmvii_ori.calibration_for(pose)
                if cal is None:
                    continue
                u, v = mmvii_ori.project_world_points(pose, cal, xyz)
                if np.isfinite(u) and np.isfinite(v) and 0 <= u < cal.width and 0 <= v < cal.height:
                    matching.add(by_name.get(pose.image_key, pose.image))
        for obs in self.marker_store.for_marker(marker_name):
            matching.add(obs.image)
        if matching:
            self.photos_pane.set_filter(matching, f"Marker {marker_name}")
            self.photos_dock.raise_()
            idx = self.photo_view.marker_combo.findText(marker_name)
            if idx >= 0:
                self.photo_view.marker_combo.setCurrentIndex(idx)
        else:
            self.append_log(f"Filter Photos by Marker '{marker_name}': no aligned cameras project this marker.")

    def _step_photo_next(self):
        self._step_photo(1)

    def _step_photo_prev(self):
        self._step_photo(-1)

    def _step_photo(self, delta: int):
        paths = self.photos_pane.visible_paths()
        if not paths:
            return
        cur = self.photo_view.image_path if self.tabs.currentWidget() is self.photo_view \
            else self.reference_pane.selected_image_path()
        idx = paths.index(cur) if cur in paths else -1
        nxt = paths[(idx + delta) % len(paths)]
        if self.tabs.currentWidget() is self.photo_view:
            self.open_photo(nxt, focus_marker=self.photo_view.active_marker() or None)
        else:
            self.select_image(nxt)

    def _update_scene(self, gps, pos, crs, scene_gcps):
        note = ""
        heights = [im.alt or 0.0 for im in gps]
        if gps and crs.is_compound:
            src = CRS.from_epsg(4979)  # GPS: WGS 84 lat/lon + ellipsoidal height
            grids = missing_grids(src, crs)
            if grids:
                note = (f"Camera heights are raw GPS ellipsoidal heights, not heights in {crs.name}: PROJ is "
                        f"missing {', '.join(grids)}. Download it from https://cdn.proj.org into the "
                        "PROJ data folder (projsync --file NAME) — MMVII needs it too.")
            else:
                tr = Transformer.from_crs(src, crs, always_xy=True)
                heights = [tr.transform(im.lon, im.lat, h)[2] for im, h in zip(gps, heights)]
        cams = [(im.band, *pos[im.path], h, im.path) for im, h in zip(gps, heights)]

        # Metashape's aligned cameras and coded targets (Show Cameras / Show Markers)
        aligned, targets, size = [], [], None
        res = self.ms_result
        if res is not None:
            aligned = [SceneCamera(c.path, c.est, None if c.rot is None else np.array(c.rot).reshape(3, 3))
                       for c in res.cameras if c.aligned and c.est is not None]
            targets = [(m.label, *m.position) for m in res.markers if m.position is not None]
            sensors = res.info.get("sensors") or []
            if sensors and sensors[0].get("f_px"):
                size = (sensors[0]["width"], sensors[0]["height"], sensors[0]["f_px"])
            if aligned and all(a.rot is None for a in aligned):
                note += (" " if note else "") + ("This Metashape result has no camera orientations: aligned "
                                                 "cameras show as points. Run the alignment again to see frusta.")
            if res.info.get("local_frame"):
                # Metashape worked in its own frame: GPS positions and GCPs would not line up.
                cams, scene_gcps = [], []
                note += (" " if note else "") + ("Metashape local frame" + (", scaled by scale bars" if res.scalebars
                                                                          else ", not to scale") + ".")
            elif res.info.get("crs") != ms.metashape_crs(crs):
                note += (" " if note else "") + (f"Metashape result is in {res.info.get('crs_name')}, not "
                                                 f"{crs.name}: aligned cameras and targets not shown.")
                aligned, targets = [], []
        # MMVII aligned cameras
        mmvii_aligned, mmvii_size = [], None
        if self.mmvii_ori is not None and self.mmvii_ori.poses:
            by_name = {Path(im.path).name: im.path for im in (self.project.images if self.project else [])}
            mmvii_aligned = [
                SceneCamera(by_name.get(pose.image_key, pose.image), pose.center, pose.rot)
                for pose in self.mmvii_ori.poses
            ]
            first_cal = self.mmvii_ori.calibration_for(self.mmvii_ori.poses[0])
            if first_cal is not None:
                mmvii_size = (first_cal.width, first_cal.height, first_cal.f)
            note += (" " if note else "") + f"MMVII orientation '{self.mmvii_ori.name}': {len(mmvii_aligned)} poses."
        self.scene_view.cloud_loader = None
        cloud, cloud_obj = None, None
        if self._studio_cloud_path is not None and self._studio_cloud_path.is_file():
            cloud, cloud_obj, cloud_note = self._load_ply_cloud(self._studio_cloud_path, [])
            note += (" " if note and cloud_note else "") + cloud_note
        elif self.ms_products is not None and (aligned or (res and res.info.get("local_frame"))):
            cloud, cloud_obj, cloud_note = self._load_cloud(self.ms_products)
            note += (" " if note and cloud_note else "") + cloud_note
        mesh_data = None
        if self._studio_mesh_path is not None and self._studio_mesh_path.is_file():
            mkey = (self._studio_mesh_path, self._studio_mesh_path.stat().st_mtime)
            if self._mesh_cache is None or self._mesh_cache[:2] != mkey:
                try:
                    self._mesh_cache = (*mkey, meshmod.read_obj_mesh(self._studio_mesh_path))
                except (OSError, ValueError) as e:
                    self.append_log(f"Cannot read mesh {self._studio_mesh_path}: {e}")
                    self._mesh_cache = None
            if self._mesh_cache is not None:
                mesh_data = self._mesh_cache[2]
                note += (" " if note else "") + f"Mesh ({self._studio_mesh_path.name}): {mesh_data.n_faces:,} faces."
        self.scene_view.set_data(cams, scene_gcps, note, aligned=aligned, image_size=size, targets=targets,
                                 cloud=cloud, mmvii_aligned=mmvii_aligned, mmvii_size=mmvii_size,
                                 cloud_obj=cloud_obj, mesh_data=mesh_data)

    def _load_ply_cloud(self, path: Path, bands: list[str]):
        """((xyz, rgb), PointCloud, note) for a PLY file, cached by path, mtime and display budget."""
        limit = self.scene_view.budget.currentData()
        try:
            key = (path, path.stat().st_mtime_ns, limit)
            if self._cloud_cache is None or self._cloud_cache[:3] != key:
                self._cloud_cache = (*key, geodata.read_ply(path, limit))
        except (OSError, ValueError, MemoryError) as e:
            self.append_log(f"Cannot read {path}: {e}")
            return None, None, ""
        self.scene_view.cloud_loader = lambda: self._load_ply_cloud(path, bands)
        pc = self._cloud_cache[3]
        rgb, how = geodata.cloud_colours(pc, bands)
        return (pc.xyz, rgb), pc, f"Dense cloud ({path.name}): {pc.total:,} points, {how}."

    def _load_cloud(self, prods: ms.ProductsResult):
        """((xyz, rgb), PointCloud, note) of a subsample of Metashape's dense cloud."""
        p = prods.get("Point cloud")
        path = p.path(prods.out_dir, "ply") if p else None
        if path is None or not path.is_file():
            return None, None, ""
        return self._load_ply_cloud(path, p.info.get("bands") or [])

    def _tab_changed(self, idx):
        if self.tabs.widget(idx) is self.scene_view:
            self.scene_view.ensure_plotter()

    def _on_ref_image_selected(self, path: str):
        self.map_view.select(path)
        self.scene_view.select(path)
        self.photos_pane.select_image(path)

    def _image_selected(self):
        path = self.reference_pane.selected_image_path()
        self.map_view.select(path)
        self.scene_view.select(path)
        self.photos_pane.select_image(path)

    def select_image(self, path: str):
        self.reference_pane.select_image(path)
        self.photos_pane.select_image(path)
        self.map_view.select(path)
        self.scene_view.select(path)

    def import_camera_reference(self):
        if not self.project:
            return
        from .. import camera_ref as camrefmod
        p = self.project
        if not p.images:
            QMessageBox.information(self, "Import Camera Reference CSV", "Scan project images first.")
            return
        eff = p.effective_crs()
        default_crs = f"EPSG:{eff.to_epsg()}" if eff.to_epsg() else "EPSG:4326"
        dlg = ImportCameraRefDialog(p.root, default_crs=default_crs, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        csv_p = dlg.csv_path()
        if csv_p is None or not csv_p.is_file():
            QMessageBox.information(self, "Import Camera Reference CSV", "Select an existing CSV/TXT file.")
            return
        try:
            refs, warns = camrefmod.read_camera_csv(csv_p)
            summary = camrefmod.apply_camera_refs_to_project(
                p, refs, src_crs=dlg.src_crs(), gnss_offset=dlg.gnss_offset(), save=True,
            )
        except Exception as e:
            QMessageBox.critical(self, "Import Camera Reference CSV", str(e))
            return
        self.append_log(
            f"Camera reference CSV ({csv_p.name}): matched {summary.matched}/{len(p.images)} images "
            f"(CRS={summary.src_crs}, GNSS offset=({summary.gnss_offset.dx_m:.3f}, "
            f"{summary.gnss_offset.dy_m:.3f}, {summary.gnss_offset.dz_m:.3f}) m)"
            + (f"; {len(warns)} warning(s)" if warns else "")
        )
        self.refresh_views()

    def generate_background_masks(self):
        if not self.project:
            return
        from .. import masks as masksmod
        p = self.project
        if not p.images:
            QMessageBox.information(self, "Generate Masks", "Scan project images first.")
            return
        dlg = GenerateMasksDialog(p.root, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        bg_p = dlg.background_path()
        if bg_p is None or not bg_p.is_file():
            QMessageBox.information(self, "Generate Masks", "Select a valid blank background photo.")
            return
        try:
            stats = masksmod.generate_masks_from_background_batch(
                p.root, [im.path for im in p.images], bg_p, dlg.config(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Generate Masks", str(e))
            return
        mean_pct = (sum(s.valid_pct for s in stats) / len(stats)) if stats else 0.0
        self.append_log(
            f"Generated {len(stats)} background mask(s) in {masksmod.MASKS_DIR}/ "
            f"(mean foreground {mean_pct:.1f}%)"
        )

    def open_workflow_wizard(self):
        from .. import wizard as wizmod
        start = self.project.root if self.project else None
        dlg = ImportWorkflowWizardDialog(initial_folder=start, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        folder = dlg.folder_path()
        rec = dlg.recommendation()
        if folder is None or rec is None:
            return
        wizmod.apply_wizard_setup(
            folder,
            rec,
            apply_crs=dlg.cb_apply_crs.isChecked(),
            save_batch_plan=dlg.cb_save_batch.isChecked(),
            scan_images=False,
        )
        self.open_project(folder)
        self.append_log(
            f"Import Wizard: {rec.title} [{rec.workflow_id}] (CRS={rec.recommended_crs})"
            + (f" — first step: {rec.steps[0].title} ({rec.steps[0].menu_or_tool})" if rec.steps else "")
        )

    def open_terrestrial_lidar(self):
        from PIL import Image
        from .. import lidar as lidarmod

        root = self.project.root if self.project else None
        dlg = TerrestrialLidarDialog(project_root=root, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        src = dlg.source_path()
        if src is None or not src.is_file():
            QMessageBox.information(self, "Terrestrial LiDAR", "Select an existing .e57, .ply, .pts, or .xyz file.")
            return

        work_dir = root if root is not None else src.parent
        out_dir = work_dir / "Studio-TLS"
        mode = dlg.action_mode()
        if mode == "import_tls":
            args = dlg.import_tls_args()
            try:
                res = mmvii.run_job(args, work_dir, on_log=self.append_log)
                self.append_log(f"MMVII ImportTLS finished ({res.elapsed_s:.1f}s): {' '.join(args)}")
            except Exception as e:
                QMessageBox.critical(self, "MMVII ImportTLS", str(e))
        elif mode == "icp_align":
            ref = dlg.reference_path()
            if ref is None or not ref.is_file():
                QMessageBox.information(self, "ICP Co-Registration", "Select a reference point cloud (.ply/.xyz/.pts).")
                return
            try:
                src_cloud = lidarmod.load_tls_cloud(src)
                ref_cloud = lidarmod.load_tls_cloud(ref)
                aln = lidarmod.align_tls_to_reference(
                    src_cloud.xyz,
                    ref_cloud.xyz,
                    allow_scale=dlg.cb_scale.isChecked(),
                    trim_fraction=float(dlg.sp_trim.value()),
                )
                aln.require_exportable()
                out_dir.mkdir(parents=True, exist_ok=True)
                aligned_ply = out_dir / f"{src.stem}_aligned.ply"
                lidarmod.export_ply_cloud(
                    aligned_ply,
                    aln.transform_points(src_cloud.xyz),
                    colors=src_cloud.colors,
                    intensity=src_cloud.intensity,
                )
                if dlg.cb_scale.isChecked():
                    mat_path = aln.write_sim3(out_dir / f"{src.stem}_sim3.txt")
                    self.append_log("Scale applied to aligned PLY. Studio Sim3 is not an InitTLS pose.")
                else:
                    mat_path = aln.write_init_tls_pose(out_dir / f"{src.stem}_pose.mat4x4")
                self.append_log(
                    f"TLS ICP aligned {src.name} -> {ref.name}: RMS {aln.rms_before:.4f}m -> {aln.rms_after:.4f}m "
                    f"(scale={aln.scale:.6f}, inliers={aln.inlier_count}, saved {aligned_ply.name} & {mat_path.name})"
                )
            except Exception as e:
                QMessageBox.critical(self, "ICP Co-Registration", str(e))
        else:
            try:
                cloud = lidarmod.load_tls_cloud(src)
                rgb, _ = lidarmod.render_equirectangular_preview(cloud)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_png = out_dir / f"{src.stem}_equirectangular.png"
                Image.fromarray(rgb, mode="RGB").save(out_png)
                self.append_log(f"Saved 360° TLS preview -> {out_png}")
            except Exception as e:
                QMessageBox.critical(self, "Terrestrial LiDAR Preview", str(e))



