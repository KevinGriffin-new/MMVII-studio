"""3D view (pyvista): GPS camera positions, aligned cameras drawn as frusta, coded targets, GCPs,
dense point cloud (Colors / Elevation / Classes / Confidence), 3D Region Box, and Predefined Views.

A row of check boxes shows or hides each layer, like Metashape's Show Cameras / Show Markers / Show Region.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .. import dense as densemod
from .. import geodata
from .. import mesh as meshmod
from ..bands import band_sort_key
from .map_view import BAND_COLORS

ALIGNED_COLOR, MMVII_COLOR, SELECTED_COLOR, TARGET_COLOR, GCP_COLOR, REGION_COLOR = (
    "#2a6fdb", "#169b75", "#ffb000", "#d62728", "#e8a400", "#ff6d00"
)
# Layer name -> shown by default
LAYERS = {
    "GPS positions": True,
    "Aligned cameras": True,
    "MMVII cameras": True,
    "Coded targets": True,
    "GCPs": True,
    "Dense cloud": True,
    "Mesh": True,
    "Region box": True,
}
CLOUD_MODES = ("Colors", "Elevation", "Classes", "Confidence")


@dataclass
class SceneCamera:
    """An aligned camera: centre and camera-to-world rotation (columns = camera x right,
    y down, z viewing direction), or rot None when only the centre is known."""
    path: str
    xyz: tuple[float, float, float]
    rot: np.ndarray | None = None


def frusta(cams: list[SceneCamera], size: tuple[float, float, float], depth: float):
    """Line geometry for camera pyramids: apex at the centre, image rectangle `depth` in front,
    and a small triangle on the image's top edge. size = (width, height, focal) in pixels."""
    import pyvista as pv
    w, h, f = size
    pts, lines = [], []
    for c in cams:
        if c.rot is None:
            continue
        o = np.asarray(c.xyz, float)
        k = len(pts)
        pts.append(o)
        for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            pts.append(o + c.rot @ np.array([u / f, v / f, 1.0]) * depth)
        pts.append(o + c.rot @ np.array([0.0, -0.75 * h / f, 1.0]) * depth)  # image y is down
        lines += [2, k, k + 1, 2, k, k + 2, 2, k, k + 3, 2, k, k + 4,
                  5, k + 1, k + 2, k + 3, k + 4, k + 1, 3, k + 1, k + 5, k + 2]
    if not pts:
        return None
    return pv.PolyData(np.array(pts), lines=np.array(lines))


def region_wireframe(region: densemod.RegionBox, origin: np.ndarray):
    """Build a 12-edge PyVista wireframe box for a 3D RegionBox shifted by ``origin``."""
    import pyvista as pv
    x0, x1 = region.xmin - origin[0], region.xmax - origin[0]
    y0, y1 = region.ymin - origin[1], region.ymax - origin[1]
    z0, z1 = region.zmin - origin[2], region.zmax - origin[2]
    pts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    lines = []
    for a, b in edges:
        lines += [2, a, b]
    return pv.PolyData(pts, lines=np.array(lines))


def frustum_depth(centres: np.ndarray) -> float:
    """Half the median distance to the nearest other camera, so neighbouring frusta don't overlap."""
    if len(centres) < 2:
        return 1.0
    d = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return float(np.median(nn[np.isfinite(nn)])) * 0.5 or 1.0


class SceneView(QWidget):
    """Created lazily: the VTK render window only starts when the tab is first shown."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = None
        self._pending = None
        self._actors: dict[str, list] = {name: [] for name in LAYERS}
        self._highlight = None
        self._selected: str | None = None
        self._region: densemod.RegionBox | None = None
        self._cloud_obj: geodata.PointCloud | None = None
        self.boxes: dict[str, QCheckBox] = {}

        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        bar.addWidget(QLabel("Show:"))
        for name, on in LAYERS.items():
            cb = QCheckBox(name)
            cb.setChecked(on)
            cb.toggled.connect(lambda checked, name=name: self._toggle(name, checked))
            self.boxes[name] = cb
            bar.addWidget(cb)

        self._lay.addLayout(bar)
        bar = QHBoxLayout()
        self._cloud_poly = None
        self._display_pc = None
        self._display_rgb = None
        self.cloud_loader = None
        self.budget = QComboBox()
        for label, limit in (("Fast · 250k", 250_000), ("Balanced · 1M", 1_000_000), ("Full", None)):
            self.budget.addItem(label, limit)
        self.budget.setCurrentIndex(1)
        self.budget.setToolTip("Display only. Full loads all points and can require substantial memory.")
        self.budget.currentIndexChanged.connect(self._budget_changed)
        bar.addWidget(QLabel("Points"))
        bar.addWidget(self.budget)
        self.count_label = QLabel()
        bar.addWidget(self.count_label)
        bar.addWidget(QLabel("Cloud:"))
        self.cloud_mode = QComboBox()
        self.cloud_mode.addItems(list(CLOUD_MODES))
        self.cloud_mode.currentTextChanged.connect(self._recolor_cloud)
        bar.addWidget(self.cloud_mode)

        bar.addSpacing(8)
        for label, view_fn in (("Top", "top"), ("Front", "front"), ("Side", "side"), ("Reset", "reset")):
            btn = QPushButton(label)
            btn.setMaximumWidth(52)
            btn.clicked.connect(lambda _=False, v=view_fn: self.set_predefined_view(v))
            bar.addWidget(btn)

        bar.addStretch(1)
        self._lay.addLayout(bar)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self._lay.addWidget(self.note)
        self._cams: dict[str, SceneCamera] = {}
        self._mmvii_cams: dict[str, SceneCamera] = {}
        self._gps: dict[str, tuple] = {}
        self._size = None
        self._mmvii_size = None
        self._depth = 1.0
        self._origin = np.zeros(3)
        self.frame = None

    def ensure_plotter(self):
        if self.plotter is not None:
            return
        try:
            from pyvistaqt import QtInteractor
            self.plotter = QtInteractor(self)
            self._lay.addWidget(self.plotter.interactor, 1)
        except Exception as e:  # no OpenGL context, e.g. headless
            self.note.setText(f"3D view unavailable: {e}")
            return
        if self._pending:
            self.set_data(*self._pending[0], **self._pending[1])

    def display_xyz(self, xyz):
        return self.frame.local(xyz) if self.frame else np.asarray(xyz, dtype=float) - self._origin

    def source_xyz(self, xyz):
        return self.frame.source(xyz) if self.frame else np.asarray(xyz, dtype=float) + self._origin

    def _display_camera(self, cam):
        rotation = cam.rot
        if self.frame and rotation is not None:
            rotation = self.frame.axes @ rotation
        return SceneCamera(cam.path, tuple(self.display_xyz(cam.xyz)), rotation)

    def _region_mesh(self, region):
        # Rotate the existing eight corners, keeping the source clipping box intact.
        wire = region_wireframe(region, np.zeros(3))
        wire.points = self.display_xyz(wire.points)
        return wire

    def current_region(self) -> densemod.RegionBox | None:
        return self._region

    def set_region(self, region: densemod.RegionBox | None):
        """Update the 3D bounding Region Box (drawn as an orange wireframe cube)."""
        self._region = region
        self.boxes["Region box"].setEnabled(region is not None)
        if self.plotter is None:
            return
        for a in self._actors["Region box"]:
            self.plotter.remove_actor(a, render=False)
        self._actors["Region box"].clear()
        if region is not None:
            mesh = self._region_mesh(region)
            self._add("Region box", self.plotter.add_mesh(mesh, color=REGION_COLOR, line_width=2.0, reset_camera=False))
            self._toggle("Region box", self.boxes["Region box"].isChecked(), render=True)
        else:
            self.plotter.render()

    def set_predefined_view(self, view: str):
        """Metashape-style predefined 3D camera views (Top / Front / Side / Reset)."""
        p = self.plotter
        if p is None:
            return
        if view == "top":
            p.view_xy()
        elif view == "front":
            p.view_xz()
        elif view == "side":
            p.view_yz()
        else:
            p.view_isometric()
        p.reset_camera()
        p.render()

    def _colors(self):
        mode = self.cloud_mode.currentText()
        if self._display_rgb is not None and (mode == "Colors" or
                (self._cloud_obj is None and mode != "Elevation")):
            rgb = self._display_rgb
        else:
            rgb = densemod.colorize_cloud_by_mode(self._display_pc, mode)
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def _recolor_cloud(self):
        if self._cloud_poly is None:
            return
        self._cloud_poly.point_data["RGB"][:] = self._colors()
        self._cloud_poly.Modified()
        self.plotter.render()

    def _budget_changed(self):
        if not self._pending or self._pending[1]["cloud"] is None:
            return
        data = self._pending[1]
        if self.cloud_loader is not None:
            cloud, pc, _ = self.cloud_loader()
            if pc is None:
                return
            data.update(cloud=cloud, cloud_obj=pc)
            self._cloud_obj = pc
        if self.plotter is not None:
            for actor in self._actors["Dense cloud"]:
                self.plotter.remove_actor(actor, reset_camera=False, render=False)
            self._actors["Dense cloud"].clear()
            self._draw_cloud()
            self._toggle("Dense cloud", self.boxes["Dense cloud"].isChecked())

    def _draw_cloud(self):
        import pyvista as pv
        xyz, rgb = self._pending[1]["cloud"]
        pc = self._cloud_obj
        total = pc.total if pc is not None else len(xyz)
        limit = self.budget.currentData()
        idx = slice(None)
        if limit and len(xyz) > limit:
            idx = np.sort(np.random.default_rng(0).choice(len(xyz), limit, replace=False))
        props = {k: v[idx] for k, v in pc.props.items()} if pc is not None else {}
        self._display_pc = geodata.PointCloud(self.display_xyz(xyz[idx]), props, total)
        self._display_rgb = None if rgb is None else np.asarray(rgb)[idx]
        self.count_label.setText(f"{len(self._display_pc.xyz):,} / {total:,}")
        self.boxes["Dense cloud"].setText(f"Dense cloud ({total:,})")
        poly = pv.PolyData(self._display_pc.xyz)
        poly.point_data["RGB"] = self._colors()
        self._cloud_poly = poly
        self._add("Dense cloud", self.plotter.add_mesh(
            poly, style="points", scalars="RGB", rgb=True, point_size=2,
            render_points_as_spheres=False, reset_camera=False, render=False))

    def set_data(self, cams, gcps, note: str = "", aligned: list[SceneCamera] | None = None,
                 image_size: tuple[float, float, float] | None = None, targets=None, cloud=None,
                 mmvii_aligned: list[SceneCamera] | None = None,
                 mmvii_size: tuple[float, float, float] | None = None,
                 cloud_obj: geodata.PointCloud | None = None,
                 region: densemod.RegionBox | None = None,
                 mesh_data: meshmod.MeshData | None = None):
        """cams: (band, x, y, z, path) GPS positions; gcps / targets: (name, x, y, z);
        aligned: Metashape's cameras; mmvii_aligned: MMVII cameras; image_size: (width, height, focal)
        in pixels for frusta; cloud: (xyz n x 3, rgb n x 3 in 0..1) or full PointCloud via cloud_obj."""
        aligned, mmvii_aligned, targets = aligned or [], mmvii_aligned or [], targets or []
        if isinstance(cloud, geodata.PointCloud):
            cloud_obj = cloud
            cloud = (cloud.xyz, None)
        elif cloud_obj is not None and cloud is None:
            cloud = (cloud_obj.xyz, None)
        self._cloud_obj = cloud_obj
        if region is not None:
            self._region = region
        elif self._region is None and cloud is not None and len(cloud[0]):
            self._region = densemod.RegionBox.from_points(cloud[0], pad_frac=0.03)
        elif self._region is None and mesh_data is not None and mesh_data.n_vertices:
            self._region = densemod.RegionBox.from_points(mesh_data.vertices, pad_frac=0.03)

        self.note.setText((f"Local frame · {self.frame.units}. " if self.frame else "") + note)
        self._pending = (
            (cams, gcps, note),
            {"aligned": aligned, "image_size": image_size, "targets": targets, "cloud": cloud,
             "mmvii_aligned": mmvii_aligned, "mmvii_size": mmvii_size,
             "cloud_obj": cloud_obj, "region": self._region, "mesh_data": mesh_data},
        )
        for name in LAYERS:  # disable boxes for empty layers
            n = {"GPS positions": len(cams), "Aligned cameras": len(aligned),
                 "MMVII cameras": len(mmvii_aligned), "Coded targets": len(targets), "GCPs": len(gcps),
                 "Dense cloud": 0 if cloud is None else len(cloud[0]),
                 "Mesh": 0 if mesh_data is None else mesh_data.n_faces,
                 "Region box": 1 if self._region is not None else 0}[name]
            self.boxes[name].setEnabled(n > 0)
            self.boxes[name].setText(f"{name} ({n})" if (n and name != "Region box") else name)
        if self.plotter is None:
            return
        p = self.plotter
        p.clear()
        self._actors = {name: [] for name in LAYERS}
        self._highlight = None
        allxyz = ([c[1:4] for c in cams] + [g[1:] for g in gcps] + [a.xyz for a in aligned]
                  + [a.xyz for a in mmvii_aligned] + [t[1:] for t in targets])
        self._origin = (np.array(allxyz, dtype=float).mean(axis=0) if allxyz else
                        cloud[0].mean(axis=0) if cloud is not None and len(cloud[0]) else
                        mesh_data.vertices.mean(axis=0) if mesh_data is not None and mesh_data.n_vertices else np.zeros(3))
        self._gps = {c[4]: c for c in cams}
        self._cams = {a.path: self._display_camera(a) for a in aligned}
        self._mmvii_cams = {a.path: self._display_camera(a) for a in mmvii_aligned}
        self._size = image_size
        self._mmvii_size = mmvii_size or image_size

        for band in sorted({c[0] for c in cams}, key=band_sort_key):
            xyz = self.display_xyz([c[1:4] for c in cams if c[0] == band])
            self._add("GPS positions", p.add_points(xyz, color=BAND_COLORS.get(band, "#555555"), point_size=8,
                                                    render_points_as_spheres=True, label=f"GPS {band}"))
        if aligned:
            centres = np.array([c.xyz for c in self._cams.values()], dtype=float)
            self._depth = frustum_depth(centres)
            self._add("Aligned cameras", p.add_points(centres, color=ALIGNED_COLOR, point_size=5,
                                                      render_points_as_spheres=True, label="Aligned cameras"))
            mesh = frusta(list(self._cams.values()), image_size, self._depth) if image_size else None
            if mesh is not None:
                self._add("Aligned cameras", p.add_mesh(mesh, color=ALIGNED_COLOR, line_width=1.5))
        if mmvii_aligned:
            centres = np.array([c.xyz for c in self._mmvii_cams.values()], dtype=float)
            depth = frustum_depth(centres)
            if not aligned:
                self._depth = depth
            self._add("MMVII cameras", p.add_points(centres, color=MMVII_COLOR, point_size=5,
                                                    render_points_as_spheres=True, label="MMVII cameras"))
            mesh = frusta(list(self._mmvii_cams.values()), self._mmvii_size, depth) if self._mmvii_size else None
            if mesh is not None:
                self._add("MMVII cameras", p.add_mesh(mesh, color=MMVII_COLOR, line_width=1.5))
        self._display_pc = self._display_rgb = self._cloud_poly = None
        self.count_label.clear()
        if cloud is not None and len(cloud[0]):
            self._draw_cloud()
        if mesh_data is not None and mesh_data.n_faces > 0:
            import pyvista as pv
            tri = np.hstack([np.full((mesh_data.n_faces, 1), 3, dtype=np.int32), mesh_data.faces]).ravel()
            poly = pv.PolyData(self.display_xyz(mesh_data.vertices), tri)
            tex = None
            if mesh_data.uvs is not None and mesh_data.texture_path is not None and mesh_data.texture_path.is_file():
                try:
                    poly.active_texture_coordinates = mesh_data.uvs
                    tex = pv.read_texture(str(mesh_data.texture_path))
                except Exception:
                    tex = None
            if tex is not None:
                self._add("Mesh", p.add_mesh(poly, texture=tex))
            else:
                self._add("Mesh", p.add_mesh(poly, color="#c8d0d8", show_edges=False, smooth_shading=True))
        if self._region is not None:
            self._add("Region box", p.add_mesh(
                self._region_mesh(self._region), color=REGION_COLOR, line_width=2.0,
            ))
        for layer, pts, color, size in (("Coded targets", targets, TARGET_COLOR, 12), ("GCPs", gcps, GCP_COLOR, 14)):
            if pts:
                xyz = self.display_xyz([g[1:] for g in pts])
                self._add(layer, p.add_points(xyz, color=color, point_size=size,
                                              render_points_as_spheres=True, label=layer))
                self._add(layer, p.add_point_labels(xyz, [g[0] for g in pts], font_size=10, point_size=1,
                                                    shape_opacity=0.3, always_visible=True))
        if allxyz or cloud is not None or (mesh_data is not None and mesh_data.n_faces > 0):
            if allxyz:
                p.add_legend(bcolor=None, face="circle")
            if self.frame:
                unit = "m" if self.frame.distance_m is not None else "source units"
                p.show_grid(xtitle=f"X ({unit})", ytitle=f"Y ({unit})", ztitle=f"Z ({unit})")
            else:
                p.show_grid(xtitle="X - x0", ytitle="Y - y0", ztitle="Z - z0")
        for name, cb in self.boxes.items():
            self._toggle(name, cb.isChecked(), render=False)
        self.select(self._selected, render=False)
        p.reset_camera()

    def _add(self, layer: str, actor):
        self._actors[layer].append(actor)

    def _toggle(self, name: str, on: bool, render: bool = True):
        for a in self._actors.get(name, []):
            a.SetVisibility(on)
        if name in ("Aligned cameras", "MMVII cameras"):
            self.select(self._selected, render=False)
        if render and self.plotter is not None:
            self.plotter.render()

    def select(self, path: str | None, render: bool = True):
        """Highlight one image: its frustum (Metashape or MMVII), else its GPS position."""
        self._selected = path
        p = self.plotter
        if p is None:
            return
        if self._highlight is not None:
            p.remove_actor(self._highlight, render=False)
            self._highlight = None
        cam = self._cams.get(path)
        mcam = self._mmvii_cams.get(path)
        if cam is not None and self.boxes["Aligned cameras"].isChecked():
            mesh = frusta([cam], self._size, self._depth * 1.3) if self._size and cam.rot is not None else None
            if mesh is not None:
                self._highlight = p.add_mesh(mesh, color=SELECTED_COLOR, line_width=4, reset_camera=False)
            else:
                self._highlight = p.add_points(np.array([cam.xyz]), color=SELECTED_COLOR, point_size=14,
                                               render_points_as_spheres=True, reset_camera=False)
        elif mcam is not None and self.boxes["MMVII cameras"].isChecked():
            mesh = (frusta([mcam], self._mmvii_size, self._depth * 1.3)
                    if self._mmvii_size and mcam.rot is not None else None)
            if mesh is not None:
                self._highlight = p.add_mesh(mesh, color=SELECTED_COLOR, line_width=4, reset_camera=False)
            else:
                self._highlight = p.add_points(np.array([mcam.xyz]), color=SELECTED_COLOR, point_size=14,
                                               render_points_as_spheres=True, reset_camera=False)
        elif path in self._gps and self.boxes["GPS positions"].isChecked():
            xyz = self.display_xyz([self._gps[path][1:4]])
            self._highlight = p.add_points(xyz, color=SELECTED_COLOR, point_size=14,
                                           render_points_as_spheres=True, reset_camera=False)
        if render:
            p.render()
