"""Phase 6 Mesh & Texture generation: explicit OpenMVS pipeline + native 2.5D DEM/heightfield mesh.

Supports:
  1. Explicit OpenMVS command generation (`ReconstructMesh`, `RefineMesh`, `TextureMesh`)
     operating on a dense `.mvs` scene (never silently faked if OpenMVS is absent).
  2. Zero-dependency vectorized 2.5D heightfield triangulation from any DSM/DTM GeoTIFF into
     Wavefront `.obj` (+ `.mtl` UV-mapped to an orthomosaic GeoTIFF/PNG when provided).
  3. Wavefront `.obj` reader & geometry statistics (vertex/face counts, surface area, bbox).
"""
from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dense as densemod
from . import geodata


@dataclass(frozen=True)
class MeshProviderStatus:
    id: str
    label: str
    available: bool
    exe: str | None = None
    detail: str = ""


def available_mesh_providers() -> list[MeshProviderStatus]:
    """Explicitly report available 3D mesh & texturing engines."""
    rec = shutil.which("ReconstructMesh")
    ref = shutil.which("RefineMesh")
    tex = shutil.which("TextureMesh")
    return [
        MeshProviderStatus(
            "openmvs_mesh",
            "OpenMVS (ReconstructMesh + RefineMesh + TextureMesh)",
            rec is not None,
            rec,
            (f"ReconstructMesh={rec}" + (f", RefineMesh={ref}" if ref else "") + (f", TextureMesh={tex}" if tex else ""))
            if rec
            else "Install OpenMVS and add ReconstructMesh / TextureMesh to PATH.",
        ),
        MeshProviderStatus(
            "dem_heightfield",
            "Native 2.5D Heightfield Mesh (from DSM/DTM GeoTIFF + optional Ortho UV texture)",
            True,
            None,
            "Built-in vectorized triangulator writing standard Wavefront .obj (+ .mtl).",
        ),
    ]


def build_openmvs_mesh_commands(
    scene_dense_mvs: Path,
    out_dir: Path,
    *,
    decimate: float = 0.5,
    refine: bool = False,
    texture: bool = True,
    max_texture_size: int = 8192,
) -> list[list[str]]:
    """Explicit OpenMVS ReconstructMesh -> [RefineMesh] -> [TextureMesh] command sequence."""
    out_dir = Path(out_dir)
    mesh_mvs = out_dir / "scene_mesh.mvs"
    mesh_ply = out_dir / "scene_mesh.ply"
    cmds: list[list[str]] = [
        [
            "ReconstructMesh",
            str(scene_dense_mvs),
            "--decimate", f"{float(decimate):g}",
            "-o", str(mesh_mvs),
            "--export-type", "ply",
        ],
    ]
    cur_mvs = mesh_mvs
    if refine:
        refined_mvs = out_dir / "scene_mesh_refined.mvs"
        cmds.append([
            "RefineMesh",
            str(cur_mvs),
            "-o", str(refined_mvs),
            "--export-type", "ply",
        ])
        cur_mvs = refined_mvs
    if texture:
        tex_mvs = out_dir / "scene_mesh_textured.mvs"
        cmds.append([
            "TextureMesh",
            str(cur_mvs),
            "--export-type", "obj",
            "--max-texture-size", str(int(max_texture_size)),
            "-o", str(tex_mvs),
        ])
    else:
        # Reference expected ply path for callers inspecting outputs
        _ = mesh_ply
    return cmds


@dataclass(frozen=True)
class MeshData:
    """Simple indexed triangle mesh."""
    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray     # (M, 3) int32 (0-based vertex indices)
    uvs: np.ndarray | None = None  # (N, 2) float32 in [0, 1]
    texture_path: Path | None = None

    @property
    def n_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def surface_area(self) -> float:
        if len(self.faces) == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        return float(0.5 * np.linalg.norm(cross, axis=1).sum())

    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        if len(self.vertices) == 0:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        lo = self.vertices.min(axis=0)
        hi = self.vertices.max(axis=0)
        return ((float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2])))


def build_mesh_from_dem(
    dem_path: Path,
    out_obj: Path,
    *,
    stride: int = 1,
    ortho_texture: Path | None = None,
    region: densemod.RegionBox | None = None,
) -> dict:
    """Triangulate a DSM/DTM GeoTIFF into a Wavefront ``.obj`` mesh (with optional ortho UV texture).

    Skips triangles touching NoData cells cleanly and optionally writes a companion ``.mtl``
    plus PNG texture derived from ``ortho_texture``.
    """
    dem_path = Path(dem_path)
    out_obj = Path(out_obj)
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, int(stride))

    r = geodata.read_geotiff(dem_path, geodata.DEM_NODATA)
    z_full = r.data[:, :, 0]
    z = z_full[::step, ::step]
    rows, cols = z.shape
    if rows < 2 or cols < 2:
        raise ValueError(f"DEM {dem_path.name} is too small ({cols}x{rows}) for stride={step}")

    dx = r.resolution * step
    dy = r.resolution_y * step
    xs = r.extent[0] + (np.arange(cols, dtype=np.float64) * step + 0.5) * r.resolution
    ys = r.extent[3] - (np.arange(rows, dtype=np.float64) * step + 0.5) * r.resolution_y
    gx, gy = np.meshgrid(xs, ys)

    valid = np.isfinite(z)
    if region is not None:
        valid &= (
            (gx >= region.xmin) & (gx <= region.xmax)
            & (gy >= region.ymin) & (gy <= region.ymax)
            & (z >= region.zmin) & (z <= region.zmax)
        )

    # Compact valid vertices -> 0-based vertex IDs
    vid = np.full((rows, cols), -1, dtype=np.int32)
    vr, vc = np.nonzero(valid)
    n_verts = len(vr)
    if n_verts < 3:
        raise ValueError("Fewer than 3 valid DEM cells inside mesh extent")
    vid[vr, vc] = np.arange(n_verts, dtype=np.int32)

    verts = np.column_stack([gx[vr, vc], gy[vr, vc], z[vr, vc].astype(np.float64)])

    # Build two triangles per cell (a=TL, b=TR, c=BL, d=BR) where all 3 corners are valid
    a = vid[:-1, :-1]
    b = vid[:-1, 1:]
    c = vid[1:, :-1]
    d = vid[1:, 1:]
    m1 = (a >= 0) & (c >= 0) & (b >= 0)
    m2 = (b >= 0) & (c >= 0) & (d >= 0)
    f1 = np.column_stack([a[m1], c[m1], b[m1]]) if m1.any() else np.zeros((0, 3), dtype=np.int32)
    f2 = np.column_stack([b[m2], c[m2], d[m2]]) if m2.any() else np.zeros((0, 3), dtype=np.int32)
    faces = np.vstack([f1, f2]).astype(np.int32)
    if len(faces) == 0:
        raise ValueError("No valid triangles could be formed from DEM")

    # Optional UV mapping + material from an orthomosaic GeoTIFF or image
    mtl_name: str | None = None
    tex_png: Path | None = None
    uvs: np.ndarray | None = None
    if ortho_texture is not None and Path(ortho_texture).is_file():
        tex_src = Path(ortho_texture)
        tex_png = out_obj.with_suffix(".png")
        try:
            o = geodata.read_geotiff(tex_src, max_pixels=2048)
            arr = o.data
            if arr.shape[2] >= 3:
                rgb = arr[:, :, :3]
            else:
                rgb = np.repeat(arr[:, :, :1], 3, axis=2)
            rgb = np.nan_to_num(rgb, nan=0.0)
            hi = float(np.percentile(rgb, 99.5)) if rgb.max() > 1.0 else 1.0
            if hi > 255.0:
                rgb = np.clip(rgb / hi * 255.0, 0, 255)
            elif hi <= 1.0:
                rgb = np.clip(rgb * 255.0, 0, 255)
            from PIL import Image
            Image.fromarray(rgb.astype(np.uint8)).save(tex_png)
            o_left, o_right, o_bot, o_top = o.extent
            u = np.clip((verts[:, 0] - o_left) / max(o_right - o_left, 1e-9), 0.0, 1.0)
            v = np.clip((verts[:, 1] - o_bot) / max(o_top - o_bot, 1e-9), 0.0, 1.0)
            uvs = np.column_stack([u, v]).astype(np.float32)
        except Exception:
            # Fallback: copy PNG/JPG directly and map UVs to DEM extent
            from PIL import Image
            Image.open(tex_src).convert("RGB").save(tex_png)
            u = np.clip((verts[:, 0] - r.extent[0]) / max(r.extent[1] - r.extent[0], 1e-9), 0.0, 1.0)
            v = np.clip((verts[:, 1] - r.extent[2]) / max(r.extent[3] - r.extent[2], 1e-9), 0.0, 1.0)
            uvs = np.column_stack([u, v]).astype(np.float32)

        mtl_path = out_obj.with_suffix(".mtl")
        mtl_name = mtl_path.name
        mtl_path.write_text(
            "newmtl ortho_mat\n"
            "Ka 1.0 1.0 1.0\n"
            "Kd 1.0 1.0 1.0\n"
            "Ks 0.0 0.0 0.0\n"
            f"map_Kd {tex_png.name}\n",
            encoding="utf-8",
        )

    # Write Wavefront .obj (1-based indices) via chunked C-level string formatting
    chunk_sz = 65536
    with open(out_obj, "w", encoding="utf-8", buffering=1024 * 1024) as fp:
        fp.write(f"# MMVII Studio 2.5D heightfield mesh from {dem_path.name} (stride={step})\n")
        if mtl_name:
            fp.write(f"mtllib {mtl_name}\nusemtl ortho_mat\n")
        for s in range(0, len(verts), chunk_sz):
            sub = verts[s : s + chunk_sz]
            fp.writelines(map(
                "v {:.4f} {:.4f} {:.4f}\n".format,
                sub[:, 0].tolist(),
                sub[:, 1].tolist(),
                sub[:, 2].tolist(),
            ))
        if uvs is not None:
            for s in range(0, len(uvs), chunk_sz):
                sub_u = uvs[s : s + chunk_sz]
                fp.writelines(map(
                    "vt {:.6f} {:.6f}\n".format,
                    sub_u[:, 0].tolist(),
                    sub_u[:, 1].tolist(),
                ))
            f1 = faces + 1
            for s in range(0, len(f1), chunk_sz):
                sub_f = f1[s : s + chunk_sz]
                fp.writelines(map(
                    "f {0}/{0} {1}/{1} {2}/{2}\n".format,
                    sub_f[:, 0].tolist(),
                    sub_f[:, 1].tolist(),
                    sub_f[:, 2].tolist(),
                ))
        else:
            f1 = faces + 1
            for s in range(0, len(f1), chunk_sz):
                sub_f = f1[s : s + chunk_sz]
                fp.writelines(map(
                    "f {} {} {}\n".format,
                    sub_f[:, 0].tolist(),
                    sub_f[:, 1].tolist(),
                    sub_f[:, 2].tolist(),
                ))

    md = MeshData(verts, faces, uvs, tex_png)
    area = md.surface_area()
    lo, hi = md.bounds()
    return {
        "provider": "dem_heightfield",
        "obj_path": str(out_obj),
        "mtl_path": str(out_obj.with_suffix(".mtl")) if mtl_name else None,
        "texture_path": str(tex_png) if tex_png else None,
        "vertices": md.n_vertices,
        "faces": md.n_faces,
        "surface_area_m2": round(area, 3),
        "resolution_m": round(max(dx, dy), 4),
        "bbox_min": list(lo),
        "bbox_max": list(hi),
    }


def read_obj_mesh(path: Path) -> MeshData:
    """Parse vertices, UVs, and triangle faces from a Wavefront ``.obj`` file."""
    path = Path(path)
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    tex_path: Path | None = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("vt "):
            parts = line.split()
            if len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            idx = [int(t.split("/")[0]) - 1 for t in toks]
            # Fan-triangulate quads / polygons
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
        elif line.startswith("mtllib "):
            mtl_file = path.parent / line.split(maxsplit=1)[1].strip()
            if mtl_file.is_file():
                for ml in mtl_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    if ml.strip().startswith("map_Kd "):
                        cand = mtl_file.parent / ml.strip().split(maxsplit=1)[1].strip()
                        if cand.is_file():
                            tex_path = cand

    v_arr = np.array(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)
    f_arr = np.array(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32)
    uv_arr = np.array(uvs, dtype=np.float32) if len(uvs) == len(verts) and uvs else None
    return MeshData(v_arr, f_arr, uv_arr, tex_path)
