"""3D shaded multi-angle PNG renderer and zero-CDN offline interactive 3D HTML viewer.

Reads actual Stormworks binary `.mesh` files directly from the local Stormworks
installation via DefinitionCatalog (no bundled game assets).
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

from .definitions import DefinitionCatalog, MeshData, _box_mesh
from .model import PlacedPart, VehicleModel
from .orientation import Mat3i, Vec3i
from .preview2d import classify_part_category, get_part_rgb
from .validator import ValidationReport


@dataclass
class SceneGeometry:
    """Packed triangle geometry in right-handed display meters (wx=sw_x, wy=sw_y, wz=-sw_z)."""
    tri_verts: np.ndarray        # (T, 3, 3) float32
    tri_normals: np.ndarray      # (T, 3) float32 unit face normals
    col_category: np.ndarray     # (T, 3) float32 RGB 0..1
    col_paint: np.ndarray        # (T, 3) float32 RGB 0..1
    col_body: np.ndarray         # (T, 3) float32 RGB 0..1
    is_structure: np.ndarray     # (T,) bool
    bbox_min: np.ndarray         # (3,) float32
    bbox_max: np.ndarray         # (3,) float32
    center: np.ndarray           # (3,) float32
    radius: float


def _rt_matrix_rows(r: Mat3i, t: int) -> np.ndarray:
    sx = -1.0 if (t & 1) else 1.0
    sy = -1.0 if (t & 2) else 1.0
    sz = -1.0 if (t & 4) else 1.0
    return np.array(
        [
            [sx * r[0], sx * r[1], sx * r[2]],
            [sy * r[3], sy * r[4], sy * r[5]],
            [sz * r[6], sz * r[7], sz * r[8]],
        ],
        dtype=np.float32,
    )


def _culled_block_tris(
    pos: Vec3i,
    solid_set: Set[Vec3i],
) -> Tuple[np.ndarray, np.ndarray]:
    """Emit only exposed quad faces (as 2 triangles each) for a 1x1x1 solid block."""
    x, y, z = pos
    cx, cy, cz = x * 0.25, y * 0.25, z * 0.25
    h = 0.125
    x0, x1 = cx - h, cx + h
    y0, y1 = cy - h, cy + h
    z0, z1 = cz - h, cz + h
    # Stormworks coordinates (before Z flip)
    face_specs = [
        ((1, 0, 0),  [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
        ((-1, 0, 0), [(x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (x0, y0, z0)]),
        ((0, 1, 0),  [(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)]),
        ((0, -1, 0), [(x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1)]),
        ((0, 0, 1),  [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
        ((0, 0, -1), [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)]),
    ]
    tris = []
    norms = []
    for (dx, dy, dz), q in face_specs:
        if (x + dx, y + dy, z + dz) in solid_set:
            continue
        tris.append([q[0], q[1], q[2]])
        tris.append([q[0], q[2], q[3]])
        norms.append([dx, dy, dz])
        norms.append([dx, dy, dz])
    if not tris:
        return np.empty((0, 3, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    return np.array(tris, dtype=np.float32), np.array(norms, dtype=np.float32)


def build_scene_geometry(
    model: VehicleModel,
    catalog: DefinitionCatalog,
    max_tris: int = 55000,
) -> SceneGeometry:
    """Assemble world-space triangles from real local Stormworks `.mesh` assets."""
    # Precompute 1x1x1 solid block sets per body for clean internal face culling
    cullable_defs = {"01_block", "01_block_weight"}
    body_blocks: Dict[str, Set[Vec3i]] = {}
    for body in model.bodies:
        bset: Set[Vec3i] = set()
        for p in body.parts:
            if p.def_id in cullable_defs:
                bset.add(p.pos)
        body_blocks[body.body_id] = bset

    # Estimate total triangle count so ultra-huge ships stay snappy
    mesh_cache_np: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_mesh_arrays(def_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if def_id in mesh_cache_np:
            return mesh_cache_np[def_id]
        try:
            md: MeshData = catalog.get_mesh(def_id)
        except KeyError:
            md = _box_mesh((0, 0, 0), (0, 0, 0), (239, 68, 68, 255))
        verts = np.asarray(md.vertices, dtype=np.float32)
        cols = np.asarray(md.colors, dtype=np.float32)[:, :3] / 255.0
        idxs = np.asarray(md.indices, dtype=np.int32)
        nt = len(idxs) // 3
        idxs = idxs[: nt * 3].reshape(-1, 3)
        tv = verts[idxs]                         # (T, 3, 3)
        tc = cols[idxs].mean(axis=1)             # (T, 3) per-triangle base RGB
        # Compute geometric face normals in LH coordinates
        e1 = tv[:, 1] - tv[:, 0]
        e2 = tv[:, 2] - tv[:, 0]
        fn = np.cross(e1, e2)
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(ln > 1e-8, fn / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        out = (tv, fn, tc)
        mesh_cache_np[def_id] = out
        return out

    # Rough triangle budget check
    est_tris = 0
    for body in model.bodies:
        for p in body.parts:
            if p.def_id in cullable_defs:
                est_tris += 4
            elif p.def_id == "microprocessor":
                est_tris += 12
            else:
                tv, _, _ = get_mesh_arrays(p.def_id)
                est_tris += len(tv)
    simplify_high_poly = est_tris > max_tris

    all_tv: List[np.ndarray] = []
    all_tn: List[np.ndarray] = []
    all_cat: List[np.ndarray] = []
    all_pnt: List[np.ndarray] = []
    all_bdy: List[np.ndarray] = []
    all_str: List[np.ndarray] = []

    for bi, body in enumerate(model.bodies):
        bset = body_blocks[body.body_id]
        for p in body.parts:
            cat_name = classify_part_category(p.def_id)
            is_str = (cat_name == "structure")
            c_cat = np.array(get_part_rgb(p, bi, "category"), dtype=np.float32)
            c_pnt = np.array(get_part_rgb(p, bi, "paint"), dtype=np.float32)
            c_bdy = np.array(get_part_rgb(p, bi, "body"), dtype=np.float32)

            if p.def_id in cullable_defs:
                tv_sw, fn_sw = _culled_block_tris(p.pos, bset)
                nt = len(tv_sw)
                if nt == 0:
                    continue
                tc_mesh = np.ones((nt, 3), dtype=np.float32) * 0.92
            elif p.def_id == "microprocessor" and p.mc is not None:
                mc_cells = {(ix, 0, iz) for ix in range(max(1, p.mc.width)) for iz in range(max(1, p.mc.length))}
                mc_tvs, mc_fns = [], []
                for cell in mc_cells:
                    ctv, cfn = _culled_block_tris(cell, mc_cells)
                    if len(ctv):
                        mc_tvs.append(ctv)
                        mc_fns.append(cfn)
                tv_loc = np.concatenate(mc_tvs, axis=0) if mc_tvs else np.empty((0, 3, 3), dtype=np.float32)
                fn_loc = np.concatenate(mc_fns, axis=0) if mc_fns else np.empty((0, 3), dtype=np.float32)
                M = _rt_matrix_rows(p.r, p.t)
                ofs = np.array(p.pos, dtype=np.float32) * 0.25
                tv_sw = tv_loc @ M + ofs
                fn_sw = fn_loc @ M
                nt = len(tv_sw)
                tc_mesh = np.ones((nt, 3), dtype=np.float32) * 0.92
            else:
                tv_loc, fn_loc, tc_mesh = get_mesh_arrays(p.def_id)
                if simplify_high_poly and len(tv_loc) > 300 and cat_name in ("other", "structure", "seat"):
                    # Fallback to voxel bbox for ultra-dense decorative parts on huge ships
                    try:
                        lo, hi = catalog.get(p.def_id).bbox
                    except KeyError:
                        lo, hi = (0, 0, 0), (0, 0, 0)
                    md = _box_mesh(lo, hi)
                    verts = np.asarray(md.vertices, dtype=np.float32)
                    idxs = np.asarray(md.indices, dtype=np.int32).reshape(-1, 3)
                    tv_loc = verts[idxs]
                    e1 = tv_loc[:, 1] - tv_loc[:, 0]
                    e2 = tv_loc[:, 2] - tv_loc[:, 0]
                    fn_loc = np.cross(e1, e2)
                    ln = np.linalg.norm(fn_loc, axis=1, keepdims=True)
                    fn_loc = np.where(ln > 1e-8, fn_loc / np.maximum(ln, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
                    tc_mesh = np.ones((len(tv_loc), 3), dtype=np.float32) * 0.9
                M = _rt_matrix_rows(p.r, p.t)
                ofs = np.array(p.pos, dtype=np.float32) * 0.25
                tv_sw = tv_loc @ M + ofs
                fn_sw = fn_loc @ M
                nt = len(tv_sw)

            # Blend real mesh vertex colors with semantic/paint/body colors
            # Luminance from mesh preserves mechanical grooves/treads/details in category/body modes
            mesh_lum = (0.299 * tc_mesh[:, 0:1] + 0.587 * tc_mesh[:, 1:2] + 0.114 * tc_mesh[:, 2:3])
            detail_factor = 0.62 + 0.38 * mesh_lum

            col_c = np.clip(c_cat[None, :] * detail_factor, 0.0, 1.0)
            col_b = np.clip(c_bdy[None, :] * detail_factor, 0.0, 1.0)

            # In Paint mode: paintable mesh regions are near-white (>= 0.85 avg) -> tint by paint color;
            # darker baked details (tires, gunmetal, carbon, brass) keep their authentic mesh color!
            is_paintable = (tc_mesh.mean(axis=1, keepdims=True) >= 0.82)
            col_p = np.where(is_paintable, np.clip(tc_mesh * c_pnt[None, :], 0.0, 1.0), tc_mesh)

            # Map Stormworks LH (sx, sy, sz) -> Right-Handed display (wx=sx, wy=sy, wz=-sz)
            tv_w = tv_sw.copy()
            tv_w[:, :, 2] *= -1.0
            fn_w = fn_sw.copy()
            fn_w[:, 2] *= -1.0

            all_tv.append(tv_w)
            all_tn.append(fn_w)
            all_cat.append(col_c.astype(np.float32))
            all_pnt.append(col_p.astype(np.float32))
            all_bdy.append(col_b.astype(np.float32))
            all_str.append(np.full(nt, is_str, dtype=bool))

    if not all_tv:
        z3 = np.zeros(3, dtype=np.float32)
        return SceneGeometry(
            np.empty((0, 3, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=bool),
            z3, z3, z3, 1.0,
        )

    tri_verts = np.concatenate(all_tv, axis=0)
    tri_normals = np.concatenate(all_tn, axis=0)
    col_category = np.concatenate(all_cat, axis=0)
    col_paint = np.concatenate(all_pnt, axis=0)
    col_body = np.concatenate(all_bdy, axis=0)
    is_structure = np.concatenate(all_str, axis=0)

    flat_v = tri_verts.reshape(-1, 3)
    bmin = flat_v.min(axis=0)
    bmax = flat_v.max(axis=0)
    center = 0.5 * (bmin + bmax)
    radius = float(max(0.5, np.linalg.norm(bmax - bmin) * 0.5))

    return SceneGeometry(
        tri_verts=tri_verts,
        tri_normals=tri_normals,
        col_category=col_category,
        col_paint=col_paint,
        col_body=col_body,
        is_structure=is_structure,
        bbox_min=bmin,
        bbox_max=bmax,
        center=center,
        radius=radius,
    )


def _camera_basis(azim_deg: float, elev_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute right, up, view_dir (from target to camera) in right-handed world space."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # az=0 looks from -Z_world (=+Z_sw front) toward origin; let's make az=0 look from Front-Right nicely:
    # eye direction from center:
    ce, se = math.cos(el), math.sin(el)
    view_dir = np.array([ce * math.sin(az), se, ce * math.cos(az)], dtype=np.float32)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(world_up, view_dir)
    rn = float(np.linalg.norm(right))
    if rn < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right = right / rn
    up = np.cross(view_dir, right)
    up = up / max(1e-6, float(np.linalg.norm(up)))
    return right, up, view_dir


def _project_points(
    pts: np.ndarray,
    center: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    view_dir: np.ndarray,
    cam_dist: float,
    fov_scale: float = 1.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perspective projection returning (sx, sy, depth_from_camera)."""
    rel = pts - center
    rx = rel @ right
    ry = rel @ up
    rz = rel @ view_dir
    depth = np.maximum(0.15, cam_dist - rz)
    persp = (cam_dist * fov_scale) / depth
    return rx * persp, ry * persp, depth


def _render_3d_panel(
    ax: plt.Axes,
    scene: SceneGeometry,
    model: VehicleModel,
    report: Optional[ValidationReport],
    title: str,
    azim_deg: float,
    elev_deg: float,
    color_mode: str = "category",
    xray: bool = False,
    show_wires: bool = False,
) -> None:
    ax.set_facecolor("#0f172a")
    ax.set_title(title, color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#334155")

    if len(scene.tri_verts) == 0:
        ax.text(0.5, 0.5, "Empty Vehicle", color="#94a3b8", ha="center", va="center", transform=ax.transAxes)
        return

    right, up, view_dir = _camera_basis(azim_deg, elev_deg)
    cam_dist = scene.radius * 3.15
    fov_scale = 1.15

    # Ground reference grid at bbox_min.y - 0.02
    gy = float(scene.bbox_min[1]) - 0.02
    g_ext = max(1.0, math.ceil(scene.radius * 1.15))
    gx0, gx1 = scene.center[0] - g_ext, scene.center[0] + g_ext
    gz0, gz1 = scene.center[2] - g_ext, scene.center[2] + g_ext
    step = 0.5 if g_ext <= 4.0 else (1.0 if g_ext <= 10.0 else 2.0)
    gx_vals = np.arange(math.floor(gx0 / step) * step, math.ceil(gx1 / step) * step + 1e-5, step)
    gz_vals = np.arange(math.floor(gz0 / step) * step, math.ceil(gz1 / step) * step + 1e-5, step)
    for xv in gx_vals:
        p = np.array([[xv, gy, gz_vals[0]], [xv, gy, gz_vals[-1]]], dtype=np.float32)
        px, py, _ = _project_points(p, scene.center, right, up, view_dir, cam_dist, fov_scale)
        ax.plot(px, py, color="#1e293b", linewidth=0.7, zorder=1)
    for zv in gz_vals:
        p = np.array([[gx_vals[0], gy, zv], [gx_vals[-1], gy, zv]], dtype=np.float32)
        px, py, _ = _project_points(p, scene.center, right, up, view_dir, cam_dist, fov_scale)
        ax.plot(px, py, color="#1e293b", linewidth=0.7, zorder=1)

    # Project all triangle vertices vectorized
    flat = scene.tri_verts.reshape(-1, 3)
    px, py, pdepth = _project_points(flat, scene.center, right, up, view_dir, cam_dist, fov_scale)
    T = len(scene.tri_verts)
    polys = np.stack([px.reshape(T, 3), py.reshape(T, 3)], axis=2)  # (T, 3, 2)
    tri_depth = pdepth.reshape(T, 3).mean(axis=1)

    # Two-sided studio hemisphere + directional key/fill lighting
    l_key = right * 0.45 + up * 0.72 + view_dir * 0.52
    l_key = l_key / max(1e-6, float(np.linalg.norm(l_key)))
    l_fill = -right * 0.65 + up * 0.30 + view_dir * 0.35
    l_fill = l_fill / max(1e-6, float(np.linalg.norm(l_fill)))

    n = scene.tri_normals
    diff_key = np.abs(n @ l_key)
    diff_fill = np.abs(n @ l_fill)
    hemi = 0.5 + 0.5 * np.abs(n[:, 1])
    shade = np.clip(0.28 + 0.52 * diff_key + 0.16 * diff_fill + 0.12 * hemi, 0.22, 1.12)

    base_rgb = (
        scene.col_paint if color_mode == "paint"
        else (scene.col_body if color_mode == "body" else scene.col_category)
    )
    rgb_lit = np.clip(base_rgb * shade[:, None], 0.0, 1.0)
    alpha = np.ones((T, 1), dtype=np.float32)
    if xray:
        alpha[scene.is_structure] = 0.13
    rgba = np.concatenate([rgb_lit, alpha], axis=1)

    # Sort back-to-front (largest depth first); in X-Ray mode draw opaque core cleanly
    if xray:
        # Draw structure faintly behind/around, then painter-sort within layers
        order = np.argsort(-tri_depth)
    else:
        order = np.argsort(-tri_depth)

    polys_s = polys[order]
    rgba_s = rgba[order]

    # Subtle edge darkening on non-xray helps distinguish adjacent blocks/parts
    edge_col = "none" if xray else (0.04, 0.06, 0.10, 0.14)
    pc = PolyCollection(polys_s, facecolors=rgba_s, edgecolors=edge_col, linewidths=0.25, antialiaseds=True, zorder=3)
    ax.add_collection(pc)

    # Optional logic & electric wire overlay in X-Ray mode
    if show_wires and model.links:
        link_colors = {0: "#ef4444", 1: "#22c55e", 4: "#eab308", 5: "#a855f7"}
        for lk in model.links[:250]:
            p0 = np.array([lk.pos0[0] * 0.25, lk.pos0[1] * 0.25, -lk.pos0[2] * 0.25], dtype=np.float32)
            p1 = np.array([lk.pos1[0] * 0.25, lk.pos1[1] * 0.25, -lk.pos1[2] * 0.25], dtype=np.float32)
            wx, wy, _ = _project_points(np.stack([p0, p1]), scene.center, right, up, view_dir, cam_dist, fov_scale)
            ax.plot(wx, wy, color=link_colors.get(lk.link_type, "#38bdf8"), linewidth=0.75, alpha=0.55, zorder=5)

    # Center of Mass marker
    if report is not None:
        mx, my, mz = report.center_of_mass_meters
        com_w = np.array([[mx, my, -mz]], dtype=np.float32)
        cx, cy, _ = _project_points(com_w, scene.center, right, up, view_dir, cam_dist, fov_scale)
        ax.scatter(cx, cy, s=110, c="#38bdf8", edgecolors="#ffffff", linewidths=1.5, marker="o", zorder=9)
        ax.scatter(cx, cy, s=55, c="#0f172a", marker="+", linewidths=1.5, zorder=10)

    # Diagnostic 3D error/warning markers
    if report is not None:
        e_i, w_i = 0, 0
        for d in report.diagnostics:
            if d.severity not in ("ERROR", "WARNING") or not d.locations:
                continue
            if d.severity == "ERROR":
                e_i += 1
                tag, col = f"E{e_i}", "#ef4444"
            else:
                w_i += 1
                if w_i > 10:
                    continue
                tag, col = f"W{w_i}", "#f59e0b"
            loc = d.locations[0]
            pt = np.array([[loc[0] * 0.25, loc[1] * 0.25, -loc[2] * 0.25]], dtype=np.float32)
            dx2, dy2, _ = _project_points(pt, scene.center, right, up, view_dir, cam_dist, fov_scale)
            ax.scatter(dx2, dy2, s=85, c=col, edgecolors="#ffffff", linewidths=1.2, zorder=11)
            ax.annotate(
                tag,
                (float(dx2[0]), float(dy2[0])),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.2,
                fontweight="bold",
                color="#ffffff",
                bbox=dict(boxstyle="round,pad=0.14", fc=col, ec="#ffffff", lw=0.6, alpha=0.92),
                zorder=12,
            )

    # Fit viewport nicely to projected vehicle vertices
    x_lo, x_hi = float(px.min()), float(px.max())
    y_lo, y_hi = float(py.min()), float(py.max())
    span = max(x_hi - x_lo, y_hi - y_lo, 0.5)
    pad = span * 0.14
    xm, ym = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    ax.set_xlim(xm - span * 0.5 - pad, xm + span * 0.5 + pad)
    ax.set_ylim(ym - span * 0.5 - pad, ym + span * 0.5 + pad)

    # Corner 3D Stormworks axis triad (+X Right red, +Y Up green, +Z Forward blue)
    tri_len = 0.085
    ox, oy = 0.10, 0.12
    axes_sw = [
        ("+X", np.array([1.0, 0.0, 0.0], dtype=np.float32), "#f87171"),
        ("+Y", np.array([0.0, 1.0, 0.0], dtype=np.float32), "#4ade80"),
        ("+Z(Fwd)", np.array([0.0, 0.0, -1.0], dtype=np.float32), "#60a5fa"),
    ]
    for lbl, vec_w, col in axes_sw:
        ux = float(vec_w @ right) * tri_len
        uy = float(vec_w @ up) * tri_len
        ax.annotate(
            "",
            xy=(ox + ux, oy + uy),
            xytext=(ox, oy),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=9),
            zorder=15,
        )
        ax.text(
            ox + ux * 1.25,
            oy + uy * 1.25,
            lbl,
            transform=ax.transAxes,
            color=col,
            fontsize=7.2,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=16,
        )


def render_3d_multiview(
    model: VehicleModel,
    catalog: DefinitionCatalog,
    report: Optional[ValidationReport],
    out_path: str | Path,
    color_mode: str = "category",
    dpi: int = 150,
) -> Path:
    """Render a 2x2 3D multi-angle studio sheet (Front-Right, Rear-Left, Top 3/4, X-Ray Cutaway)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = build_scene_geometry(model, catalog)

    bg = "#0b1120"
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=dpi, facecolor=bg)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.91, bottom=0.03, wspace=0.06, hspace=0.12)

    status_s = ""
    if report is not None:
        status_s = f"   |   {'PASS' if report.ok else 'FAIL'} ({len(report.errors)}E / {len(report.warnings)}W)   |   {report.total_mass:.1f} kg"
    fig.suptitle(f"SW 3D Multi-View — {model.name}  (real local .mesh, mode={color_mode}){status_s}", color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.965)

    # Note: In our RH display coords, +Z_sw (Forward) = -Z_world, so azim=142° looks from Front-Right (+X, -Z_w)
    _render_3d_panel(axes[0, 0], scene, model, report, "FRONT-RIGHT 3/4 ISO  (+Z Forward)", azim_deg=142.0, elev_deg=24.0, color_mode=color_mode, xray=False)
    _render_3d_panel(axes[0, 1], scene, model, report, "REAR-LEFT 3/4 ISO", azim_deg=-38.0, elev_deg=24.0, color_mode=color_mode, xray=False)
    _render_3d_panel(axes[1, 0], scene, model, report, "TOP-DOWN 3/4 OVERVIEW", azim_deg=155.0, elev_deg=58.0, color_mode=color_mode, xray=False)
    _render_3d_panel(axes[1, 1], scene, model, report, "X-RAY INTERIOR CUTAWAY  (Engines / Pipes / Wires / CoM)", azim_deg=142.0, elev_deg=22.0, color_mode="category", xray=True, show_wires=True)

    fig.savefig(out, dpi=dpi, facecolor=bg)
    plt.close(fig)
    return out


def export_3d_html(
    model: VehicleModel,
    catalog: DefinitionCatalog,
    report: Optional[ValidationReport],
    out_path: str | Path,
    embed_mode: bool = False,
    canvas_height: Optional[int] = None,
) -> Path:
    """Export a zero-CDN, single-file offline interactive 3D HTML5 viewer (WebGL + Canvas2D fallback).

    When `embed_mode=True`, omits outer background/card/banner so it integrates natively into
    inline thread renders (such as T3 Code html_render) using CSS theme variables.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = build_scene_geometry(model, catalog, max_tris=42000)

    # Center geometry around origin for numerical precision in WebGL/Canvas2D
    T = len(scene.tri_verts)
    verts_centered = (scene.tri_verts - scene.center[None, None, :]).astype(np.float32)
    norms = scene.tri_normals.astype(np.float32)

    # Expand per-triangle normals/colors/flags to per-vertex (3*T) for WebGL gl.drawArrays
    pos_b64 = base64.b64encode(verts_centered.reshape(-1).tobytes()).decode("ascii")
    nrm_b64 = base64.b64encode(np.repeat(norms, 3, axis=0).reshape(-1).tobytes()).decode("ascii")
    cat_u8 = np.clip(scene.col_category * 255.0, 0, 255).astype(np.uint8)
    pnt_u8 = np.clip(scene.col_paint * 255.0, 0, 255).astype(np.uint8)
    bdy_u8 = np.clip(scene.col_body * 255.0, 0, 255).astype(np.uint8)
    str_u8 = scene.is_structure.astype(np.uint8)

    cat_b64 = base64.b64encode(cat_u8.reshape(-1).tobytes()).decode("ascii")
    pnt_b64 = base64.b64encode(pnt_u8.reshape(-1).tobytes()).decode("ascii")
    bdy_b64 = base64.b64encode(bdy_u8.reshape(-1).tobytes()).decode("ascii")
    str_b64 = base64.b64encode(str_u8.tobytes()).decode("ascii")

    cx0, cy0, cz0 = [float(v) for v in scene.center]
    com_rel = [0.0, 0.0, 0.0]
    if report is not None:
        mx, my, mz = report.center_of_mass_meters
        com_rel = [round(mx - cx0, 4), round(my - cy0, 4), round(-mz - cz0, 4)]

    wires_data = []
    for lk in model.links[:350]:
        p0 = [round(lk.pos0[0] * 0.25 - cx0, 3), round(lk.pos0[1] * 0.25 - cy0, 3), round(-lk.pos0[2] * 0.25 - cz0, 3)]
        p1 = [round(lk.pos1[0] * 0.25 - cx0, 3), round(lk.pos1[1] * 0.25 - cy0, 3), round(-lk.pos1[2] * 0.25 - cz0, 3)]
        wires_data.append([lk.link_type, p0, p1])

    diags_data = []
    if report is not None:
        e_i, w_i = 0, 0
        for d in report.diagnostics[:40]:
            tag = ""
            if d.severity == "ERROR":
                e_i += 1
                tag = f"E{e_i}"
            elif d.severity == "WARNING":
                w_i += 1
                tag = f"W{w_i}"
            else:
                tag = "I"
            loc = d.locations[0] if d.locations else None
            pos_rel = (
                [round(loc[0] * 0.25 - cx0, 3), round(loc[1] * 0.25 - cy0, 3), round(-loc[2] * 0.25 - cz0, 3)]
                if loc else None
            )
            diags_data.append({
                "tag": tag,
                "severity": d.severity,
                "code": d.code,
                "message": d.message,
                "fix": d.fix_hint,
                "voxel": list(loc) if loc else None,
                "pos": pos_rel,
            })

    summary = {
        "name": model.name,
        "tris": T,
        "parts": len(model.all_parts()),
        "bodies": len(model.bodies),
        "mass": round(report.total_mass, 1) if report else 0.0,
        "ok": report.ok if report else True,
        "errors": len(report.errors) if report else 0,
        "warnings": len(report.warnings) if report else 0,
        "modEngines": report.modular_engines_found if report else 0,
        "jetEngines": report.jet_engines_found if report else 0,
        "radius": round(scene.radius, 3),
        "groundY": round(float(scene.bbox_min[1]) - cy0 - 0.01, 3),
        "com": com_rel,
        "comVox": [round(x, 2) for x in report.center_of_mass_voxels] if report else [0, 0, 0],
    }

    payload = {
        "summary": summary,
        "pos": pos_b64,
        "nrm": nrm_b64,
        "cat": cat_b64,
        "pnt": pnt_b64,
        "bdy": bdy_b64,
        "str": str_b64,
        "wires": wires_data,
        "diags": diags_data,
    }
    payload_json = json.dumps(payload, separators=(",", ":"))

    ch = canvas_height if canvas_height is not None else (430 if embed_mode else 560)
    page_css = (
        """
        body { margin: 0; font-family: var(--font-sans, system-ui, -apple-system, sans-serif); color: var(--foreground, #e2e8f0); }
        .wrap { width: 100%; display: flex; flex-direction: column; gap: 10px; }
        """
        if embed_mode
        else """
        :root {
            --background: #0b1120;
            --foreground: #e2e8f0;
            --muted: #1e293b;
            --muted-foreground: #94a3b8;
            --card: #111827;
            --border: #334155;
            --primary: #38bdf8;
            --primary-foreground: #0b1120;
            --destructive: #ef4444;
            --warning: #f59e0b;
            --success: #22c55e;
            --radius: 10px;
            --font-sans: system-ui, -apple-system, 'Segoe UI', sans-serif;
            --font-mono: ui-monospace, 'Cascadia Code', Consolas, monospace;
        }
        body { margin: 0; padding: 16px; background: var(--background); color: var(--foreground); font-family: var(--font-sans); }
        .wrap { max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }
        """
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SW Vehicle 3D Viewer — {model.name}</title>
<style>
  * {{ box-sizing: border-box; }}
  {page_css}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; padding: 10px 12px;
    background: var(--card, #111827); border: 1px solid var(--border, #334155); border-radius: var(--radius, 10px);
  }}
  .meta-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 12px; }}
  .title {{ font-weight: 700; font-size: 14px; color: var(--foreground, #f8fafc); }}
  .pill {{
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-family: var(--font-mono, monospace);
    background: var(--muted, #1e293b); color: var(--foreground, #cbd5e1); border: 1px solid var(--border, #334155);
  }}
  .pill.ok {{ border-color: var(--success, #22c55e); color: var(--success, #22c55e); }}
  .pill.err {{ border-color: var(--destructive, #ef4444); color: var(--destructive, #ef4444); }}
  .pill.warn {{ border-color: var(--warning, #f59e0b); color: var(--warning, #f59e0b); }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }}
  .btn {{
    appearance: none; cursor: pointer;
    padding: 4px 9px; font-size: 11.5px; font-weight: 600;
    color: var(--foreground, #e2e8f0); background: var(--muted, #1e293b);
    border: 1px solid var(--border, #334155); border-radius: 6px;
  }}
  .btn:hover {{ border-color: var(--primary, #38bdf8); }}
  .btn.active {{ background: var(--primary, #38bdf8); color: var(--primary-foreground, #0b1120); border-color: var(--primary, #38bdf8); }}
  .viewport-box {{
    position: relative; width: 100%; height: {ch}px; overflow: hidden;
    background: #0b1220; border: 1px solid var(--border, #334155); border-radius: var(--radius, 10px);
    user-select: none; touch-action: none;
  }}
  canvas {{ display: block; width: 100%; height: 100%; }}
  .hud-hint {{
    position: absolute; left: 10px; bottom: 8px; pointer-events: none;
    font-size: 11px; color: #94a3b8; background: rgba(11,17,32,0.72);
    padding: 3px 8px; border-radius: 6px; font-family: var(--font-mono, monospace);
  }}
  .hud-axes {{
    position: absolute; right: 10px; bottom: 8px; pointer-events: none;
    font-size: 11px; background: rgba(11,17,32,0.72); padding: 3px 8px; border-radius: 6px;
    font-family: var(--font-mono, monospace); display: flex; gap: 8px;
  }}
  .diag-panel {{
    background: var(--card, #111827); border: 1px solid var(--border, #334155);
    border-radius: var(--radius, 10px); padding: 10px 12px;
  }}
  .diag-hdr {{ font-size: 12px; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .diag-list {{ display: flex; flex-direction: column; gap: 5px; max-height: 155px; overflow-y: auto; }}
  .diag-item {{
    display: flex; align-items: flex-start; gap: 8px; padding: 5px 8px; border-radius: 6px;
    background: var(--muted, #1e293b); border-left: 3px solid var(--warning, #f59e0b);
    cursor: pointer; font-size: 11.5px; line-height: 1.35;
  }}
  .diag-item.ERROR {{ border-left-color: var(--destructive, #ef4444); }}
  .diag-item:hover {{ filter: brightness(1.1); }}
  .diag-tag {{ font-family: var(--font-mono, monospace); font-weight: 700; min-width: 26px; }}
  .diag-item.ERROR .diag-tag {{ color: var(--destructive, #ef4444); }}
  .diag-item.WARNING .diag-tag {{ color: var(--warning, #f59e0b); }}
  .diag-fix {{ font-size: 10.5px; opacity: 0.78; margin-top: 2px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="toolbar">
    <div class="meta-row">
      <span class="title" id="v-name"></span>
      <span class="pill" id="v-status"></span>
      <span class="pill" id="v-stats"></span>
    </div>
    <div class="controls">
      <button class="btn active" data-color="category">Category</button>
      <button class="btn" data-color="paint">Paint</button>
      <button class="btn" data-color="body">Body</button>
      <button class="btn" id="btn-xray">X-Ray</button>
      <button class="btn" id="btn-wires">Wires</button>
      <button class="btn active" id="btn-com">CoM</button>
      <button class="btn" data-view="iso">Iso</button>
      <button class="btn" data-view="rear">Rear</button>
      <button class="btn" data-view="top">Top</button>
      <button class="btn" data-view="side">Side</button>
      <button class="btn" data-view="front">Front</button>
    </div>
  </div>
  <div class="viewport-box" id="vp">
    <canvas id="glc"></canvas>
    <canvas id="ovc" style="position:absolute;inset:0;pointer-events:none;"></canvas>
    <div class="hud-hint" id="hud-hint">Drag: Orbit · Shift+Drag: Pan · Wheel: Zoom</div>
    <div class="hud-axes"><span style="color:#f87171">+X Right</span><span style="color:#4ade80">+Y Up</span><span style="color:#60a5fa">+Z Fwd</span></div>
  </div>
  <div class="diag-panel" id="diag-panel"></div>
</div>
<script>
(() => {{
  const DATA = {payload_json};
  const S = DATA.summary;

  function b64ToBytes(b64) {{
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8;
  }}
  const posArr = new Float32Array(b64ToBytes(DATA.pos).buffer);
  const nrmArr = new Float32Array(b64ToBytes(DATA.nrm).buffer);
  const catTri = b64ToBytes(DATA.cat);
  const pntTri = b64ToBytes(DATA.pnt);
  const bdyTri = b64ToBytes(DATA.bdy);
  const strTri = b64ToBytes(DATA.str);
  const T = S.tris;

  // Header metadata
  document.getElementById('v-name').textContent = S.name;
  const stEl = document.getElementById('v-status');
  if (S.errors > 0) {{ stEl.className = 'pill err'; stEl.textContent = `FAIL (${{S.errors}}E / ${{S.warnings}}W)`; }}
  else if (S.warnings > 0) {{ stEl.className = 'pill warn'; stEl.textContent = `PASS (${{S.warnings}}W)`; }}
  else {{ stEl.className = 'pill ok'; stEl.textContent = 'PASS (0E / 0W)'; }}
  document.getElementById('v-stats').textContent = `${{S.parts}} parts · ${{S.bodies}} bodies · ${{S.mass}} kg · ${{T}} tris`;

  // Diagnostics list
  const dp = document.getElementById('diag-panel');
  if (!DATA.diags.length) {{
    dp.innerHTML = `<div class="diag-hdr"><span style="color:var(--success,#22c55e)">✓ All multiblock, piping, electrical, and logic checks passed</span><span class="pill">CoM vox (${{S.comVox.join(', ')}})</span></div>`;
  }} else {{
    let html = `<div class="diag-hdr"><span>Diagnostics (${{S.errors}} Errors, ${{S.warnings}} Warnings) — click to focus 3D camera</span><span class="pill">CoM vox (${{S.comVox.join(', ')}})</span></div><div class="diag-list">`;
    DATA.diags.forEach((d, idx) => {{
      const vox = d.voxel ? ` @(${{d.voxel.join(',')}})` : '';
      html += `<div class="diag-item ${{d.severity}}" data-idx="${{idx}}"><span class="diag-tag">${{d.tag}}</span><div><b>${{d.code}}</b>${{vox}} — ${{d.message}}${{d.fix ? `<div class="diag-fix">Fix: ${{d.fix}}</div>` : ''}}</div></div>`;
    }});
    html += `</div>`;
    dp.innerHTML = html;
  }}

  const state = {{
    colorMode: 'category',
    xray: false,
    showWires: false,
    showCom: true,
    azim: 2.48,   // Front-right 3/4 (+Z_sw = -Z_w)
    elev: 0.42,
    dist: Math.max(1.8, S.radius * 2.85),
    target: [0, 0, 0],
    focusedDiag: -1,
  }};

  const vp = document.getElementById('vp');
  const glc = document.getElementById('glc');
  const ovc = document.getElementById('ovc');
  const ovCtx = ovc.getContext('2d');

  // Try WebGL 1.0 first; fallback cleanly to Canvas2D software renderer if unavailable
  let gl = null;
  try {{ gl = glc.getContext('webgl', {{ antialias: true, alpha: false }}) || glc.getContext('experimental-webgl'); }} catch (e) {{ gl = null; }}
  const useWebGL = !!gl;
  let glProg = null, bufs = null;

  function expandTriRGB(triRGB) {{
    const out = new Uint8Array(T * 9);
    for (let i = 0; i < T; i++) {{
      const r = triRGB[i * 3], g = triRGB[i * 3 + 1], b = triRGB[i * 3 + 2];
      const o = i * 9;
      out[o] = out[o+3] = out[o+6] = r;
      out[o+1] = out[o+4] = out[o+7] = g;
      out[o+2] = out[o+5] = out[o+8] = b;
    }}
    return out;
  }}

  // Split indices/arrays into opaque non-structure vs structure for crisp X-Ray in WebGL
  let corePos, coreNrm, coreColCat, coreColPnt, coreColBdy, coreCount = 0;
  let hullPos, hullNrm, hullColCat, hullColPnt, hullColBdy, hullCount = 0;
  (() => {{
    let nc = 0, nh = 0;
    for (let i = 0; i < T; i++) {{ if (strTri[i]) nh++; else nc++; }}
    coreCount = nc * 3; hullCount = nh * 3;
    corePos = new Float32Array(nc * 9); coreNrm = new Float32Array(nc * 9);
    coreColCat = new Uint8Array(nc * 9); coreColPnt = new Uint8Array(nc * 9); coreColBdy = new Uint8Array(nc * 9);
    hullPos = new Float32Array(nh * 9); hullNrm = new Float32Array(nh * 9);
    hullColCat = new Uint8Array(nh * 9); hullColPnt = new Uint8Array(nh * 9); hullColBdy = new Uint8Array(nh * 9);
    let ic = 0, ih = 0;
    for (let i = 0; i < T; i++) {{
      const isH = !!strTri[i];
      const dstP = isH ? hullPos : corePos;
      const dstN = isH ? hullNrm : coreNrm;
      const dC = isH ? hullColCat : coreColCat;
      const dP = isH ? hullColPnt : coreColPnt;
      const dB = isH ? hullColBdy : coreColBdy;
      const dstIdx = (isH ? ih++ : ic++) * 9;
      const srcIdx = i * 9;
      for (let k = 0; k < 9; k++) {{ dstP[dstIdx + k] = posArr[srcIdx + k]; dstN[dstIdx + k] = nrmArr[srcIdx + k]; }}
      const c3 = i * 3;
      for (let v = 0; v < 3; v++) {{
        dC[dstIdx + v*3] = catTri[c3]; dC[dstIdx + v*3 + 1] = catTri[c3+1]; dC[dstIdx + v*3 + 2] = catTri[c3+2];
        dP[dstIdx + v*3] = pntTri[c3]; dP[dstIdx + v*3 + 1] = pntTri[c3+1]; dP[dstIdx + v*3 + 2] = pntTri[c3+2];
        dB[dstIdx + v*3] = bdyTri[c3]; dB[dstIdx + v*3 + 1] = bdyTri[c3+1]; dB[dstIdx + v*3 + 2] = bdyTri[c3+2];
      }}
    }}
  }})();

  if (useWebGL) {{
    const vsSrc = `
      attribute vec3 aPos;
      attribute vec3 aNrm;
      attribute vec3 aCol;
      uniform mat4 uMVP;
      varying vec3 vNrm;
      varying vec3 vCol;
      void main() {{
        vNrm = aNrm;
        vCol = aCol;
        gl_Position = uMVP * vec4(aPos, 1.0);
      }}`;
    const fsSrc = `
      precision mediump float;
      varying vec3 vNrm;
      varying vec3 vCol;
      uniform vec3 uKeyDir;
      uniform vec3 uFillDir;
      uniform float uAlpha;
      void main() {{
        vec3 n = normalize(vNrm);
        float dk = abs(dot(n, uKeyDir));
        float df = abs(dot(n, uFillDir));
        float hemi = 0.5 + 0.5 * abs(n.y);
        float shade = clamp(0.28 + 0.52 * dk + 0.16 * df + 0.12 * hemi, 0.22, 1.12);
        gl_FragColor = vec4(vCol * shade, uAlpha);
      }}`;
    function mkShader(type, src) {{
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    }}
    glProg = gl.createProgram();
    gl.attachShader(glProg, mkShader(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(glProg, mkShader(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(glProg);
    gl.useProgram(glProg);

    function mkBuf(data) {{
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return b;
    }}
    bufs = {{
      corePos: mkBuf(corePos), coreNrm: mkBuf(coreNrm),
      coreCol: {{ category: mkBuf(coreColCat), paint: mkBuf(coreColPnt), body: mkBuf(coreColBdy) }},
      hullPos: mkBuf(hullPos), hullNrm: mkBuf(hullNrm),
      hullCol: {{ category: mkBuf(hullColCat), paint: mkBuf(hullColPnt), body: mkBuf(hullColBdy) }},
    }};
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }} else {{
    document.getElementById('hud-hint').textContent += ' [Canvas2D]';
  }}

  function mat4Mul(a, b) {{
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
    return o;
  }}
  function perspective(fovy, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  }}
  function lookAt(eye, tgt, up) {{
    let zx = eye[0]-tgt[0], zy = eye[1]-tgt[1], zz = eye[2]-tgt[2];
    let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
    let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
    let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
    const yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
    ]);
  }}

  function getCamera() {{
    const ce = Math.cos(state.elev), se = Math.sin(state.elev);
    const vx = ce * Math.sin(state.azim), vy = se, vz = ce * Math.cos(state.azim);
    const eye = [state.target[0] + vx * state.dist, state.target[1] + vy * state.dist, state.target[2] + vz * state.dist];
    const up = [0, 1, 0];
    let rx = up[1]*vz - up[2]*vy, ry = up[2]*vx - up[0]*vz, rz = up[0]*vy - up[1]*vx;
    const rl = Math.hypot(rx, ry, rz) || 1; rx /= rl; ry /= rl; rz /= rl;
    const ux = vy*rz - vz*ry, uy = vz*rx - vx*rz, uz = vx*ry - vy*rx;
    return {{ eye, viewDir: [vx, vy, vz], right: [rx, ry, rz], up: [ux, uy, uz] }};
  }}

  function projectToScreen(pt, mvp, W, H) {{
    const x = pt[0], y = pt[1], z = pt[2];
    const cx = mvp[0]*x + mvp[4]*y + mvp[8]*z + mvp[12];
    const cy = mvp[1]*x + mvp[5]*y + mvp[9]*z + mvp[13];
    const cz = mvp[2]*x + mvp[6]*y + mvp[10]*z + mvp[14];
    const cw = mvp[3]*x + mvp[7]*y + mvp[11]*z + mvp[15];
    if (cw <= 0.01) return null;
    return [(cx / cw * 0.5 + 0.5) * W, (0.5 - cy / cw * 0.5) * H, cz / cw];
  }}

  let needsRender = true;
  function resize() {{
    const r = vp.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(100, Math.round(r.width * dpr));
    const h = Math.max(100, Math.round(r.height * dpr));
    if (glc.width !== w || glc.height !== h) {{
      glc.width = w; glc.height = h;
      ovc.width = w; ovc.height = h;
      needsRender = true;
    }}
  }}

  function draw() {{
    resize();
    const W = glc.width, H = glc.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cam = getCamera();
    const proj = perspective(Math.PI / 4.2, W / H, 0.05, Math.max(200, S.radius * 40));
    const view = lookAt(cam.eye, state.target, [0, 1, 0]);
    const mvp = mat4Mul(proj, view);

    const kDir = [cam.right[0]*0.45 + cam.up[0]*0.72 + cam.viewDir[0]*0.52, cam.right[1]*0.45 + cam.up[1]*0.72 + cam.viewDir[1]*0.52, cam.right[2]*0.45 + cam.up[2]*0.72 + cam.viewDir[2]*0.52];
    const kl = Math.hypot(...kDir) || 1; kDir[0]/=kl; kDir[1]/=kl; kDir[2]/=kl;
    const fDir = [-cam.right[0]*0.65 + cam.up[0]*0.30 + cam.viewDir[0]*0.35, -cam.right[1]*0.65 + cam.up[1]*0.30 + cam.viewDir[1]*0.35, -cam.right[2]*0.65 + cam.up[2]*0.30 + cam.viewDir[2]*0.35];
    const fl = Math.hypot(...fDir) || 1; fDir[0]/=fl; fDir[1]/=fl; fDir[2]/=fl;

    if (useWebGL) {{
      gl.viewport(0, 0, W, H);
      gl.clearColor(0.043, 0.071, 0.125, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(glProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(glProg, 'uMVP'), false, mvp);
      gl.uniform3fv(gl.getUniformLocation(glProg, 'uKeyDir'), kDir);
      gl.uniform3fv(gl.getUniformLocation(glProg, 'uFillDir'), fDir);

      const aPos = gl.getAttribLocation(glProg, 'aPos');
      const aNrm = gl.getAttribLocation(glProg, 'aNrm');
      const aCol = gl.getAttribLocation(glProg, 'aCol');
      gl.enableVertexAttribArray(aPos);
      gl.enableVertexAttribArray(aNrm);
      gl.enableVertexAttribArray(aCol);
      const uAlpha = gl.getUniformLocation(glProg, 'uAlpha');

      function drawGroup(pBuf, nBuf, cBuf, count, alphaVal, depthWrite) {{
        if (!count) return;
        gl.depthMask(depthWrite);
        gl.uniform1f(uAlpha, alphaVal);
        gl.bindBuffer(gl.ARRAY_BUFFER, pBuf); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, nBuf); gl.vertexAttribPointer(aNrm, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, cBuf); gl.vertexAttribPointer(aCol, 3, gl.UNSIGNED_BYTE, true, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, count);
      }}
      const cm = state.colorMode;
      drawGroup(bufs.corePos, bufs.coreNrm, bufs.coreCol[cm], coreCount, 1.0, true);
      if (state.xray) {{
        drawGroup(bufs.hullPos, bufs.hullNrm, bufs.hullCol[cm], hullCount, 0.13, false);
      }} else {{
        drawGroup(bufs.hullPos, bufs.hullNrm, bufs.hullCol[cm], hullCount, 1.0, true);
      }}
      gl.depthMask(true);
    }}

    // Overlay canvas: ground grid, software Canvas2D fallback if !useWebGL, wires, CoM, diagnostic pins
    ovCtx.clearRect(0, 0, W, H);
    if (!useWebGL) {{
      ovCtx.fillStyle = '#0b1220';
      ovCtx.fillRect(0, 0, W, H);
    }}

    // Subtle ground grid
    const gExt = Math.max(1.5, Math.ceil(S.radius * 1.3));
    const gStep = gExt <= 4 ? 0.5 : (gExt <= 10 ? 1.0 : 2.0);
    ovCtx.strokeStyle = 'rgba(148,163,184,0.14)';
    ovCtx.lineWidth = 1;
    ovCtx.beginPath();
    for (let v = -gExt; v <= gExt + 0.001; v += gStep) {{
      const a1 = projectToScreen([v, S.groundY, -gExt], mvp, W, H);
      const a2 = projectToScreen([v, S.groundY,  gExt], mvp, W, H);
      if (a1 && a2) {{ ovCtx.moveTo(a1[0], a1[1]); ovCtx.lineTo(a2[0], a2[1]); }}
      const b1 = projectToScreen([-gExt, S.groundY, v], mvp, W, H);
      const b2 = projectToScreen([ gExt, S.groundY, v], mvp, W, H);
      if (b1 && b2) {{ ovCtx.moveTo(b1[0], b1[1]); ovCtx.lineTo(b2[0], b2[1]); }}
    }}
    ovCtx.stroke();

    // Canvas2D software fallback (painter's sort) when WebGL is unavailable
    if (!useWebGL && T > 0) {{
      const triRGB = state.colorMode === 'paint' ? pntTri : (state.colorMode === 'body' ? bdyTri : catTri);
      const list = [];
      for (let i = 0; i < T; i++) {{
        const o = i * 9;
        const p0 = projectToScreen([posArr[o], posArr[o+1], posArr[o+2]], mvp, W, H);
        const p1 = projectToScreen([posArr[o+3], posArr[o+4], posArr[o+5]], mvp, W, H);
        const p2 = projectToScreen([posArr[o+6], posArr[o+7], posArr[o+8]], mvp, W, H);
        if (!p0 || !p1 || !p2) continue;
        const z = (p0[2] + p1[2] + p2[2]) / 3;
        list.push([z, i, p0, p1, p2]);
      }}
      list.sort((a, b) => b[0] - a[0]);
      for (let k = 0; k < list.length; k++) {{
        const [, i, p0, p1, p2] = list[k];
        const no = i * 9;
        const nx = nrmArr[no], ny = nrmArr[no+1], nz = nrmArr[no+2];
        const dk = Math.abs(nx*kDir[0] + ny*kDir[1] + nz*kDir[2]);
        const df = Math.abs(nx*fDir[0] + ny*fDir[1] + nz*fDir[2]);
        const sh = Math.min(1.12, Math.max(0.22, 0.28 + 0.52*dk + 0.16*df + 0.12*(0.5 + 0.5*Math.abs(ny))));
        const c3 = i * 3;
        const r = Math.min(255, (triRGB[c3] * sh) | 0);
        const g = Math.min(255, (triRGB[c3+1] * sh) | 0);
        const b = Math.min(255, (triRGB[c3+2] * sh) | 0);
        const al = (state.xray && strTri[i]) ? 0.14 : 1.0;
        ovCtx.fillStyle = `rgba(${{r}},${{g}},${{b}},${{al}})`;
        ovCtx.beginPath();
        ovCtx.moveTo(p0[0], p0[1]); ovCtx.lineTo(p1[0], p1[1]); ovCtx.lineTo(p2[0], p2[1]);
        ovCtx.closePath();
        ovCtx.fill();
      }}
    }}

    // Wires overlay
    if (state.showWires && DATA.wires.length) {{
      const wCols = {{ 0: '#ef4444', 1: '#22c55e', 4: '#eab308', 5: '#a855f7' }};
      ovCtx.lineWidth = 1.4 * dpr;
      for (const [lt, p0, p1] of DATA.wires) {{
        const s0 = projectToScreen(p0, mvp, W, H);
        const s1 = projectToScreen(p1, mvp, W, H);
        if (!s0 || !s1) continue;
        ovCtx.strokeStyle = wCols[lt] || '#38bdf8';
        ovCtx.globalAlpha = 0.72;
        ovCtx.beginPath(); ovCtx.moveTo(s0[0], s0[1]); ovCtx.lineTo(s1[0], s1[1]); ovCtx.stroke();
      }}
      ovCtx.globalAlpha = 1.0;
    }}

    // CoM marker
    if (state.showCom) {{
      const cs = projectToScreen(S.com, mvp, W, H);
      if (cs) {{
        const rad = 6 * dpr;
        ovCtx.strokeStyle = '#38bdf8'; ovCtx.fillStyle = 'rgba(56,189,248,0.28)'; ovCtx.lineWidth = 2 * dpr;
        ovCtx.beginPath(); ovCtx.arc(cs[0], cs[1], rad, 0, Math.PI * 2); ovCtx.fill(); ovCtx.stroke();
        ovCtx.beginPath(); ovCtx.moveTo(cs[0]-rad*1.5, cs[1]); ovCtx.lineTo(cs[0]+rad*1.5, cs[1]);
        ovCtx.moveTo(cs[0], cs[1]-rad*1.5); ovCtx.lineTo(cs[0], cs[1]+rad*1.5); ovCtx.stroke();
      }}
    }}

    // Diagnostic pins
    ovCtx.font = `bold ${{10.5 * dpr}}px ui-monospace, monospace`;
    DATA.diags.forEach((d, idx) => {{
      if (!d.pos) return;
      const ps = projectToScreen(d.pos, mvp, W, H);
      if (!ps) return;
      const isErr = d.severity === 'ERROR';
      const isFoc = idx === state.focusedDiag;
      const col = isErr ? '#ef4444' : '#f59e0b';
      const rad = (isFoc ? 7.5 : 5) * dpr;
      ovCtx.fillStyle = col; ovCtx.strokeStyle = '#ffffff'; ovCtx.lineWidth = (isFoc ? 2.4 : 1.4) * dpr;
      ovCtx.beginPath(); ovCtx.arc(ps[0], ps[1], rad, 0, Math.PI * 2); ovCtx.fill(); ovCtx.stroke();
      const tx = ps[0] + rad + 4 * dpr, ty = ps[1] + 3.5 * dpr;
      const tw = ovCtx.measureText(d.tag).width + 6 * dpr;
      ovCtx.fillStyle = col;
      ovCtx.fillRect(tx - 3 * dpr, ty - 10 * dpr, tw, 13 * dpr);
      ovCtx.fillStyle = '#ffffff';
      ovCtx.fillText(d.tag, tx, ty);
    }});
  }}

  function frame() {{
    if (needsRender) {{ needsRender = false; draw(); }}
    requestAnimationFrame(frame);
  }}
  requestAnimationFrame(frame);

  // Pointer orbit / pan / zoom
  let dragging = false, panMode = false, lx = 0, ly = 0;
  vp.addEventListener('pointerdown', (e) => {{
    dragging = true; panMode = e.shiftKey || e.button === 2; lx = e.clientX; ly = e.clientY;
    vp.setPointerCapture(e.pointerId);
  }});
  vp.addEventListener('pointermove', (e) => {{
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
    if (panMode) {{
      const cam = getCamera();
      const sc = state.dist * 0.0018;
      for (let i = 0; i < 3; i++) state.target[i] += (-cam.right[i] * dx + cam.up[i] * dy) * sc;
    }} else {{
      state.azim -= dx * 0.0085;
      state.elev = Math.max(-1.45, Math.min(1.45, state.elev + dy * 0.0085));
    }}
    needsRender = true;
  }});
  vp.addEventListener('pointerup', () => {{ dragging = false; }});
  vp.addEventListener('contextmenu', (e) => e.preventDefault());
  vp.addEventListener('wheel', (e) => {{
    e.preventDefault();
    state.dist = Math.max(0.5, Math.min(S.radius * 18, state.dist * (e.deltaY > 0 ? 1.12 : 0.89)));
    needsRender = true;
  }}, {{ passive: false }});

  // UI buttons
  document.querySelectorAll('[data-color]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      state.colorMode = btn.dataset.color;
      document.querySelectorAll('[data-color]').forEach(b => b.classList.toggle('active', b === btn));
      needsRender = true;
    }});
  }});
  const btnXray = document.getElementById('btn-xray');
  btnXray.addEventListener('click', () => {{ state.xray = !state.xray; btnXray.classList.toggle('active', state.xray); needsRender = true; }});
  const btnWires = document.getElementById('btn-wires');
  btnWires.addEventListener('click', () => {{ state.showWires = !state.showWires; btnWires.classList.toggle('active', state.showWires); needsRender = true; }});
  const btnCom = document.getElementById('btn-com');
  btnCom.addEventListener('click', () => {{ state.showCom = !state.showCom; btnCom.classList.toggle('active', state.showCom); needsRender = true; }});

  const presets = {{
    iso:   [2.48, 0.42],
    rear:  [-0.66, 0.42],
    top:   [3.14, 1.42],
    side:  [1.57, 0.05],
    front: [3.14, 0.08],
  }};
  document.querySelectorAll('[data-view]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const p = presets[btn.dataset.view];
      state.azim = p[0]; state.elev = p[1]; state.target = [0, 0, 0]; state.dist = Math.max(1.8, S.radius * 2.85);
      needsRender = true;
    }});
  }});

  // Click diagnostic -> focus camera & enable X-Ray so interior faults are visible!
  dp.querySelectorAll('.diag-item').forEach(el => {{
    el.addEventListener('click', () => {{
      const idx = Number(el.dataset.idx);
      const d = DATA.diags[idx];
      state.focusedDiag = idx;
      if (d && d.pos) {{
        state.target = [...d.pos];
        state.dist = Math.max(1.2, S.radius * 1.55);
        state.xray = true;
        btnXray.classList.add('active');
      }}
      needsRender = true;
    }});
  }});
  window.addEventListener('resize', () => {{ needsRender = true; }});
}})();
</script>
</body>
</html>
"""
    out.write_text(html, encoding="utf-8")
    return out
