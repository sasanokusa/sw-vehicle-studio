"""Load Stormworks part definitions and binary .mesh geometry directly from the local installation.

Never bundles any Stormworks XML or mesh files. All data is parsed on demand
from the user's local `rom/data/definitions` and `rom/meshes` directories.
"""
from __future__ import annotations

import difflib
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .locator import StormworksPaths, locate_stormworks
from .orientation import ORI_TO_VEC, Vec3i


LOGIC_TYPE_NAMES = {
    0: "bool",
    1: "number",
    2: "power",
    3: "fluid",
    4: "electric",
    5: "composite",
    6: "video",
    7: "audio",
    8: "ammo_or_rope",
}


@dataclass(frozen=True)
class LogicNodeDef:
    label: str
    mode: int            # 0 = output, 1 = input
    node_type: int       # 0=bool,1=num,2=power,3=fluid,4=elec,5=comp,6=video,7=audio,8=ammo/rope
    pos: Vec3i
    orientation: int
    description: str = ""


@dataclass(frozen=True)
class SurfaceDef:
    pos: Vec3i
    orientation: int     # 0..5 -> ORI_TO_VEC
    shape: int           # 0=none, 1=full square, 3=pipe port, etc.
    trans_type: int      # 0=none, 1=power/universal pipe, 2=fluid port


@dataclass(frozen=True)
class CouplingDef:
    coupling_type: str
    coupling_name: str
    pos: Vec3i
    orientation: int
    alignment: int
    alignment_required: bool
    gender: int          # 0=neutral, 1=male, 2=female


@dataclass(frozen=True)
class JetConnDef:
    pos: Vec3i
    normal: Vec3i


@dataclass(frozen=True)
class VoxelDef:
    pos: Vec3i
    flags: int
    physics_shape: int


@dataclass
class MeshData:
    """Triangle mesh in local meters (1 voxel = 0.25m)."""
    vertices: List[Tuple[float, float, float]]
    normals: List[Tuple[float, float, float]]
    colors: List[Tuple[int, int, int, int]]
    indices: Tuple[int, ...]


@dataclass
class PartDefinition:
    def_id: str
    name: str
    category: int
    part_type: int
    mass: float
    value: int
    block_type: int
    flags: int
    tags: Tuple[str, ...]
    child_name: str
    extender_name: str
    weapon_type: int
    weapon_class: int
    weapon_belt_type: int
    weapon_barrel_length: int
    voxels: Tuple[VoxelDef, ...]
    surfaces: Tuple[SurfaceDef, ...]
    couplings: Tuple[CouplingDef, ...]
    jet_prev: Tuple[JetConnDef, ...]
    jet_next: Tuple[JetConnDef, ...]
    logic_nodes: Tuple[LogicNodeDef, ...]
    mesh_paths: Tuple[str, ...]
    voxel_location_child: Optional[Vec3i] = None
    tooltip: str = ""
    light_type: int = 0
    light_forward: Optional[Vec3i] = None
    wheel_radius: float = 0.0
    constraint_type: int = 0
    constraint_axis: Optional[int] = None  # 0=local X, 1=local Y, 2=local Z (for part_type==7 pivots/hinges/sliders)

    @property
    def bbox(self) -> Tuple[Vec3i, Vec3i]:
        if not self.voxels:
            return ((0, 0, 0), (0, 0, 0))
        xs = [v.pos[0] for v in self.voxels]
        ys = [v.pos[1] for v in self.voxels]
        zs = [v.pos[2] for v in self.voxels]
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    @property
    def size(self) -> Vec3i:
        lo, hi = self.bbox
        return (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1)

    @property
    def is_universal_pipe(self) -> bool:
        return self.def_id.startswith("trans_")

    @property
    def has_electric(self) -> bool:
        return any(n.node_type == 4 for n in self.logic_nodes)

    @property
    def is_battery(self) -> bool:
        return self.def_id.startswith("battery_") or any(
            n.node_type == 4 and "store" in n.label.lower() for n in self.logic_nodes
        )


def _parse_attrs(s: str) -> Dict[str, str]:
    return dict(re.findall(r'(\w+)="([^"]*)"', s))


def _parse_pos(body: str, tag: str = "position") -> Vec3i:
    m = re.search(rf"<{tag}\b([^>]*)/>", body)
    if not m:
        return (0, 0, 0)
    a = _parse_attrs(m.group(1))
    return (int(float(a.get("x", 0))), int(float(a.get("y", 0))), int(float(a.get("z", 0))))


def parse_definition_file(xml_path: Path) -> PartDefinition:
    """Parse a single Stormworks definition XML tolerantly (game XMLs occasionally have invalid tokens)."""
    raw = xml_path.read_text(encoding="utf-8", errors="replace")
    def_id = xml_path.stem

    m_def = re.search(r"<definition\b([^>]*)>", raw, re.S)
    da = _parse_attrs(m_def.group(1)) if m_def else {}

    # Voxels
    voxels: List[VoxelDef] = []
    m_vox = re.search(r"<voxels>(.*?)</voxels>", raw, re.S)
    if m_vox:
        for mv in re.finditer(r"<voxel\b([^>]*)>(.*?)</voxel>", m_vox.group(1), re.S):
            va = _parse_attrs(mv.group(1))
            pos = _parse_pos(mv.group(2))
            voxels.append(VoxelDef(
                pos=pos,
                flags=int(va.get("flags", 0)),
                physics_shape=int(va.get("physics_shape", 0)),
            ))
    if not voxels:
        voxels.append(VoxelDef((0, 0, 0), 1, 0))

    # Surfaces (Stormworks omits orientation="0" (+X) on many surfaces, e.g. train_wheels_piston_large fluid ports)
    surfaces: List[SurfaceDef] = []
    m_surf = re.search(r"<surfaces>(.*?)</surfaces>", raw, re.S)
    if m_surf:
        for ms in re.finditer(r"<surface\b([^>]*)>(.*?)</surface>", m_surf.group(1), re.S):
            sa = _parse_attrs(ms.group(1))
            ori_s = sa.get("orientation", "0")
            if not ori_s.isdigit():
                continue
            surfaces.append(SurfaceDef(
                pos=_parse_pos(ms.group(2)),
                orientation=int(ori_s),
                shape=int(sa.get("shape", 0)),
                trans_type=int(sa.get("trans_type", 0)),
            ))

    # Couplings
    couplings: List[CouplingDef] = []
    m_coup = re.search(r"<couplings>(.*?)</couplings>", raw, re.S)
    if m_coup:
        for mc in re.finditer(r"<coupling\b([^>]*)>(.*?)</coupling>", m_coup.group(1), re.S):
            ca = _parse_attrs(mc.group(1))
            couplings.append(CouplingDef(
                coupling_type=ca.get("coupling_type", ""),
                coupling_name=ca.get("coupling_name", ""),
                pos=_parse_pos(mc.group(2)),
                orientation=int(ca.get("orientation", 0)),
                alignment=int(ca.get("alignment", 0)),
                alignment_required=ca.get("alignment_required", "false").lower() == "true",
                gender=int(ca.get("coupling_gender", 0)),
            ))

    # Jet engine directed connections
    def parse_jet_conns(section: str) -> Tuple[JetConnDef, ...]:
        out: List[JetConnDef] = []
        ms = re.search(rf"<{section}>(.*?)</{section}>", raw, re.S)
        if ms:
            for mj in re.finditer(r"<j>(.*?)</j>", ms.group(1), re.S):
                p = _parse_pos(mj.group(1), "pos")
                n = _parse_pos(mj.group(1), "normal")
                out.append(JetConnDef(pos=p, normal=n))
        return tuple(out)

    jet_prev = parse_jet_conns("jet_engine_connections_prev")
    jet_next = parse_jet_conns("jet_engine_connections_next")

    # Logic nodes
    logic_nodes: List[LogicNodeDef] = []
    m_ln = re.search(r"<logic_nodes>(.*?)</logic_nodes>", raw, re.S)
    if m_ln:
        for mn in re.finditer(r"<logic_node\b([^>]*)>(.*?)</logic_node>", m_ln.group(1), re.S):
            na = _parse_attrs(mn.group(1))
            logic_nodes.append(LogicNodeDef(
                label=na.get("label", ""),
                mode=int(na.get("mode", 0)),
                node_type=int(na.get("type", 0)),
                pos=_parse_pos(mn.group(2)),
                orientation=int(na.get("orientation", 0)),
                description=na.get("description", ""),
            ))

    # Child voxel location for multibody parts (pivots, turrets, doors, sliders)
    vlc: Optional[Vec3i] = None
    m_vlc = re.search(r"<voxel_location_child\b([^>]*)/>", raw)
    if m_vlc:
        va = _parse_attrs(m_vlc.group(1))
        vlc = (int(float(va.get("x", 0))), int(float(va.get("y", 0))), int(float(va.get("z", 0))))

    # Renderable meshes (skip editor arrows, seat hats, and additive emissive overlays)
    meshes: List[str] = []
    for mk in ("mesh_data_name", "mesh_0_name", "mesh_1_name", "mesh_2_name"):
        mp = da.get(mk, "").strip()
        if not mp:
            continue
        low = mp.lower()
        if "_hat_" in low or "_additive" in low or low.endswith("_add.mesh") or "arrow_" in low:
            continue
        meshes.append(mp)

    # Functional direction vectors (lights, wheels)
    part_type = int(float(da.get("type", 0)))
    light_type = int(float(da.get("light_type", 0)))
    light_fwd: Optional[Vec3i] = None
    if part_type == 10 or def_id in ("searchlight", "searchlight_small", "searchlight_small_2", "small_light", "small_light_rgb", "rotating_light"):
        def _parse_vec_tag(tag_name: str) -> Optional[Vec3i]:
            mt = re.search(rf"<{tag_name}\b([^>]*)/>", raw)
            if not mt:
                return None
            va = _parse_attrs(mt.group(1))
            vx, vy, vz = int(round(float(va.get("x", 0)))), int(round(float(va.get("y", 0)))), int(round(float(va.get("z", 0))))
            if (vx, vy, vz) != (0, 0, 0):
                return (vx, vy, vz)
            return None
        light_fwd = _parse_vec_tag("light_forward") or _parse_vec_tag("light_position")

    wheel_radius = float(da.get("wheel_radius", 0.0)) if (part_type == 41 or def_id.startswith("wheel_")) else 0.0
    constraint_type = int(float(da.get("constraint_type", 0))) if part_type == 7 else 0
    constraint_axis: Optional[int] = None
    if part_type == 7 and (da.get("child_name", "").strip() or "constraint_axis" in da):
        constraint_axis = int(float(da.get("constraint_axis", 0)))

    # Tooltip
    m_tt = re.search(r"<tooltip_properties\b([^>]*)/>", raw)
    tooltip = _parse_attrs(m_tt.group(1)).get("short_description", "") if m_tt else ""

    tags_raw = da.get("tags", "").strip()
    tags = tuple(t.strip() for t in tags_raw.split(",") if t.strip()) if tags_raw else ()

    return PartDefinition(
        def_id=def_id,
        name=da.get("name", def_id),
        category=int(float(da.get("category", 0))),
        part_type=part_type,
        mass=float(da.get("mass", 1.0)),
        value=int(float(da.get("value", 0))),
        block_type=int(float(da.get("block_type", 0))),
        flags=int(float(da.get("flags", 0))),
        tags=tags,
        child_name=da.get("child_name", "").strip(),
        extender_name=da.get("extender_name", "").strip(),
        weapon_type=int(float(da.get("weapon_type", 0))),
        weapon_class=int(float(da.get("weapon_class", 0))),
        weapon_belt_type=int(float(da.get("weapon_belt_type", 0))),
        weapon_barrel_length=int(float(da.get("weapon_barrel_length_voxels", 0))),
        voxels=tuple(voxels),
        surfaces=tuple(surfaces),
        couplings=tuple(couplings),
        jet_prev=jet_prev,
        jet_next=jet_next,
        logic_nodes=tuple(logic_nodes),
        mesh_paths=tuple(meshes),
        voxel_location_child=vlc,
        tooltip=tooltip,
        light_type=light_type,
        light_forward=light_fwd,
        wheel_radius=wheel_radius,
        constraint_type=constraint_type,
        constraint_axis=constraint_axis,
    )


def parse_sw_mesh(mesh_path: Path) -> Optional[MeshData]:
    """Parse a Stormworks binary .mesh file (magic='mesh', hdr=14B, stride=28B)."""
    if not mesh_path.is_file():
        return None
    data = mesh_path.read_bytes()
    if len(data) < 18 or data[:4] != b"mesh":
        return None
    _ver, _h1, vcount, _h3, _h4 = struct.unpack_from("<5H", data, 4)
    off = 14
    vbytes = 28 * vcount
    if off + vbytes + 4 > len(data):
        return None
    verts: List[Tuple[float, float, float]] = []
    norms: List[Tuple[float, float, float]] = []
    cols: List[Tuple[int, int, int, int]] = []
    for i in range(vcount):
        px, py, pz, r, g, b, a, nx, ny, nz = struct.unpack_from("<3f4B3f", data, off + 28 * i)
        verts.append((px, py, pz))
        cols.append((r, g, b, a))
        norms.append((nx, ny, nz))
    off += vbytes
    (icount,) = struct.unpack_from("<I", data, off)
    off += 4
    if off + 2 * icount > len(data):
        return None
    indices = struct.unpack_from(f"<{icount}H", data, off)
    return MeshData(vertices=verts, normals=norms, colors=cols, indices=indices)


def _box_mesh(lo: Vec3i, hi: Vec3i, color: Tuple[int, int, int, int] = (205, 210, 218, 255)) -> MeshData:
    """Generate a solid axis-aligned box mesh in local meters for a voxel range."""
    x0, y0, z0 = lo[0] * 0.25 - 0.125, lo[1] * 0.25 - 0.125, lo[2] * 0.25 - 0.125
    x1, y1, z1 = hi[0] * 0.25 + 0.125, hi[1] * 0.25 + 0.125, hi[2] * 0.25 + 0.125
    faces = [
        ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), (1.0, 0.0, 0.0)),
        ((x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (x0, y0, z0), (-1.0, 0.0, 0.0)),
        ((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (0.0, 1.0, 0.0)),
        ((x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (0.0, -1.0, 0.0)),
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0)),
        ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0.0, 0.0, -1.0)),
    ]
    verts, norms, cols, idxs = [], [], [], []
    for p0, p1, p2, p3, n in faces:
        base = len(verts)
        verts.extend([p0, p1, p2, p3])
        norms.extend([n, n, n, n])
        cols.extend([color, color, color, color])
        idxs.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return MeshData(verts, norms, cols, tuple(idxs))


def _wedge_mesh(lo: Vec3i, hi: Vec3i, color: Tuple[int, int, int, int] = (205, 210, 218, 255)) -> MeshData:
    """Generate a sloped wedge mesh matching official Stormworks wedge orientation.

    Verified from rom/data/definitions/02_wedge.xml, 05_wedge_2.xml, 08_wedge_4.xml:
      - Solid full square faces: -Y (bottom) and +Z (back/tall wall at z1)
      - Sloped diagonal face: faces +Y and -Z (sloping down from (y1, z1) to (y0, z0))
    """
    x0, y0, z0 = lo[0] * 0.25 - 0.125, lo[1] * 0.25 - 0.125, lo[2] * 0.25 - 0.125
    x1, y1, z1 = hi[0] * 0.25 + 0.125, hi[1] * 0.25 + 0.125, hi[2] * 0.25 + 0.125
    dy, dz = y1 - y0, z1 - z0
    ln = (dy * dy + dz * dz) ** 0.5
    sn = (0.0, dz / ln, -dy / ln)
    verts, norms, cols, idxs = [], [], [], []

    def add_quad(p0, p1, p2, p3, n):
        b = len(verts)
        verts.extend([p0, p1, p2, p3])
        norms.extend([n, n, n, n])
        cols.extend([color] * 4)
        idxs.extend([b, b + 1, b + 2, b, b + 2, b + 3])

    def add_tri(p0, p1, p2, n):
        b = len(verts)
        verts.extend([p0, p1, p2])
        norms.extend([n, n, n])
        cols.extend([color] * 3)
        idxs.extend([b, b + 1, b + 2])

    add_quad((x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (0.0, -1.0, 0.0))  # bottom (-Y)
    add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0))   # tall wall (+Z)
    add_quad((x0, y0, z0), (x0, y1, z1), (x1, y1, z1), (x1, y0, z0), sn)                # slope (+Y / -Z)
    add_tri((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (-1.0, 0.0, 0.0))                 # left (-X)
    add_tri((x1, y0, z1), (x1, y0, z0), (x1, y1, z1), (1.0, 0.0, 0.0))                  # right (+X)
    return MeshData(verts, norms, cols, tuple(idxs))


class DefinitionCatalog:
    """Lazy-cached catalog backed strictly by the local Stormworks installation."""

    def __init__(self, paths: Optional[StormworksPaths] = None):
        self.paths = paths or locate_stormworks()
        self._defs: Dict[str, PartDefinition] = {}
        self._meshes: Dict[str, MeshData] = {}
        self._all_loaded = False

    def available_ids(self) -> List[str]:
        return sorted(p.stem for p in self.paths.definitions_dir.glob("*.xml"))

    def get(self, def_id: str) -> PartDefinition:
        if def_id in self._defs:
            return self._defs[def_id]
        xml_path = self.paths.definitions_dir / f"{def_id}.xml"
        if not xml_path.is_file():
            cands = difflib.get_close_matches(def_id, self.available_ids(), n=5, cutoff=0.4)
            hint = f" Did you mean: {', '.join(cands)}?" if cands else ""
            raise KeyError(f"Unknown Stormworks part definition {def_id!r}.{hint}")
        pd = parse_definition_file(xml_path)
        self._defs[def_id] = pd
        return pd

    def load_all(self) -> Dict[str, PartDefinition]:
        if not self._all_loaded:
            for p in self.paths.definitions_dir.glob("*.xml"):
                if p.stem not in self._defs:
                    self._defs[p.stem] = parse_definition_file(p)
            self._all_loaded = True
        return self._defs

    def search(self, query: str, limit: int = 25) -> List[PartDefinition]:
        self.load_all()
        terms = [t.lower() for t in query.strip().split() if t.strip()]
        scored: List[Tuple[int, PartDefinition]] = []
        for pd in self._defs.values():
            hay_id = pd.def_id.lower()
            hay_name = pd.name.lower()
            hay_all = f"{hay_id} {hay_name} {' '.join(pd.tags).lower()} {pd.tooltip.lower()}"
            if all(t in hay_all for t in terms):
                score = 0
                for t in terms:
                    if t == hay_id:
                        score += 100
                    elif t in hay_id:
                        score += 30
                    if t in hay_name:
                        score += 20
                scored.append((score, pd))
        scored.sort(key=lambda x: (-x[0], x[1].def_id))
        return [pd for _, pd in scored[:limit]]

    def get_mesh(self, def_id: str) -> MeshData:
        """Return combined local triangle mesh for a part (real .mesh if available, else procedural)."""
        if def_id in self._meshes:
            return self._meshes[def_id]
        pd = self.get(def_id)
        verts: List[Tuple[float, float, float]] = []
        norms: List[Tuple[float, float, float]] = []
        cols: List[Tuple[int, int, int, int]] = []
        idxs: List[int] = []

        # Block-type lights whose .mesh is only a thin front lens cap also have a solid 1x1x1 base block in-game
        if def_id in ("searchlight_small", "small_light", "small_light_rgb"):
            base_box = _box_mesh((0, 0, 0), (0, 0, 0), (180, 188, 200, 255))
            verts.extend(base_box.vertices)
            norms.extend(base_box.normals)
            cols.extend(base_box.colors)
            idxs.extend(base_box.indices)

        for rel in pd.mesh_paths:
            mesh_file = self.paths.rom_dir / rel
            y_offset = 0.0
            if not mesh_file.is_file() and not rel.endswith(".mesh"):
                for suf in ("_m.mesh", ".mesh", "_regular.mesh"):
                    cand = self.paths.rom_dir / (rel + suf)
                    if cand.is_file():
                        mesh_file = cand
                        if "wheel" in def_id and suf == "_m.mesh":
                            y_offset = 0.25
                        break
            md = parse_sw_mesh(mesh_file)
            if md and md.vertices and md.indices:
                base = len(verts)
                if y_offset != 0.0:
                    verts.extend((vx, vy + y_offset, vz) for vx, vy, vz in md.vertices)
                else:
                    verts.extend(md.vertices)
                norms.extend(md.normals)
                cols.extend(md.colors)
                idxs.extend(i + base for i in md.indices)

        if not verts:
            lo, hi = pd.bbox
            if "wedge" in def_id:
                mesh = _wedge_mesh(lo, hi)
            elif def_id == "01_block_weight":
                mesh = _box_mesh(lo, hi, (165, 172, 182, 255))
            else:
                mesh = _box_mesh(lo, hi)
            self._meshes[def_id] = mesh
            return mesh

        mesh = MeshData(verts, norms, cols, tuple(idxs))
        self._meshes[def_id] = mesh
        return mesh
