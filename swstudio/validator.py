"""Comprehensive Stormworks vehicle & multiblock functional validator.

Uses local Stormworks part definitions (<couplings>, <surfaces>, <jet_engine_connections_*>,
<logic_nodes>, child_name, weapon_class, mass) to detect non-working multiblock assemblies
(modular engines, jet engines, pipes, ammo feeds, pivots/turrets, electrical/logic wiring)
and emit actionable diagnostics with 3D voxel locations and fix hints.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .definitions import DefinitionCatalog, LOGIC_TYPE_NAMES, PartDefinition
from .model import BodyData, PlacedPart, VehicleModel
from .orientation import ORI_TO_VEC, Vec3i, add, apply_rt, dot, neg


@dataclass
class Diagnostic:
    severity: str       # "ERROR" | "WARNING" | "INFO"
    code: str
    message: str
    locations: List[Vec3i] = field(default_factory=list)
    fix_hint: str = ""
    category: str = "general"


@dataclass
class ValidationReport:
    vehicle_name: str
    diagnostics: List[Diagnostic] = field(default_factory=list)
    total_mass: float = 0.0
    center_of_mass_voxels: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_of_mass_meters: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_min: Vec3i = (0, 0, 0)
    bbox_max: Vec3i = (0, 0, 0)
    body_count: int = 0
    part_count: int = 0
    voxel_count: int = 0
    modular_engines_found: int = 0
    jet_engines_found: int = 0
    total_wheels: int = 0
    driven_wheels: int = 0
    drivetrain_summary: str = "None"

    @property
    def errors(self) -> List[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "ERROR"]

    @property
    def warnings(self) -> List[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "WARNING"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict:
        return {
            "vehicle_name": self.vehicle_name,
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "summary": {
                "bodies": self.body_count,
                "parts": self.part_count,
                "voxels": self.voxel_count,
                "total_mass_kg": round(self.total_mass, 2),
                "com_voxels": [round(x, 3) for x in self.center_of_mass_voxels],
                "com_meters": [round(x, 3) for x in self.center_of_mass_meters],
                "bbox_voxels": [list(self.bbox_min), list(self.bbox_max)],
                "modular_engines": self.modular_engines_found,
                "jet_engines": self.jet_engines_found,
                "total_wheels": self.total_wheels,
                "driven_wheels": self.driven_wheels,
                "drivetrain": self.drivetrain_summary,
            },
            "diagnostics": [
                {
                    "severity": d.severity,
                    "category": d.category,
                    "code": d.code,
                    "message": d.message,
                    "locations": [list(p) for p in d.locations],
                    "fix_hint": d.fix_hint,
                }
                for d in self.diagnostics
            ],
        }


def _gender_compatible(g1: int, g2: int) -> bool:
    if g1 == 0 or g2 == 0:
        return True
    return g1 != g2


def _part_voxels_world(part: PlacedPart, catalog: DefinitionCatalog) -> List[Vec3i]:
    if part.def_id == "microprocessor" and part.mc is not None:
        lvox = [(ix, 0, iz) for ix in range(part.mc.width) for iz in range(part.mc.length)]
    else:
        pd = catalog.get(part.def_id)
        lvox = [v.pos for v in pd.voxels]
    return [add(part.pos, apply_rt(part.r, part.t, lv)) for lv in lvox]


def _part_solid_voxels_world(part: PlacedPart, catalog: DefinitionCatalog) -> List[Vec3i]:
    """Voxels with physical collision/connectivity (excluding pure air/player-clearance voxels if flags==0)."""
    if part.def_id == "microprocessor" and part.mc is not None:
        lvox = [(ix, 0, iz) for ix in range(part.mc.width) for iz in range(part.mc.length)]
    else:
        pd = catalog.get(part.def_id)
        solid = [v.pos for v in pd.voxels if (v.flags & 1) != 0]
        lvox = solid if solid else [v.pos for v in pd.voxels]
    return [add(part.pos, apply_rt(part.r, part.t, lv)) for lv in lvox]


def validate_vehicle(model: VehicleModel, catalog: DefinitionCatalog) -> ValidationReport:
    """Run all geometric, multiblock, piping, electrical, and logic checks on a VehicleModel."""
    rep = ValidationReport(
        vehicle_name=model.name,
        body_count=len(model.bodies),
        part_count=sum(len(b.parts) for b in model.bodies),
    )

    # 1. Definition existence, voxel occupancy, overlaps, mass & CoM
    occ: Dict[Vec3i, List[PlacedPart]] = defaultdict(list)
    body_voxels: Dict[str, Set[Vec3i]] = defaultdict(set)
    body_part_voxels: Dict[str, List[Tuple[PlacedPart, List[Vec3i]]]] = defaultdict(list)
    valid_parts: List[Tuple[PlacedPart, Optional[PartDefinition]]] = []

    sum_m = 0.0
    mx = my = mz = 0.0
    all_voxels: List[Vec3i] = []

    for body in model.bodies:
        for p in body.parts:
            pd: Optional[PartDefinition] = None
            if p.def_id != "microprocessor":
                try:
                    pd = catalog.get(p.def_id)
                except KeyError as exc:
                    rep.diagnostics.append(Diagnostic(
                        "ERROR", "UNKNOWN_PART", str(exc), [p.pos],
                        "Run `swstudio catalog search <keyword>` to find the exact Stormworks definition ID.",
                        "geometry",
                    ))
                    continue

            valid_parts.append((p, pd))
            w_vox = _part_voxels_world(p, catalog)
            for v in w_vox:
                occ[v].append(p)
                all_voxels.append(v)
            solid_vox = _part_solid_voxels_world(p, catalog)
            for v in solid_vox:
                body_voxels[body.body_id].add(v)
            body_part_voxels[body.body_id].append((p, solid_vox))

            mass = (p.mc.width * p.mc.length * 1.0) if (p.def_id == "microprocessor" and p.mc) else (pd.mass if pd else 1.0)
            cx = sum(v[0] for v in w_vox) / len(w_vox)
            cy = sum(v[1] for v in w_vox) / len(w_vox)
            cz = sum(v[2] for v in w_vox) / len(w_vox)
            sum_m += mass
            mx += mass * cx
            my += mass * cy
            mz += mass * cz

    rep.voxel_count = len(all_voxels)
    rep.total_mass = sum_m
    if sum_m > 0:
        rep.center_of_mass_voxels = (mx / sum_m, my / sum_m, mz / sum_m)
        rep.center_of_mass_meters = (mx / sum_m * 0.25, my / sum_m * 0.25, mz / sum_m * 0.25)
    if all_voxels:
        rep.bbox_min = (min(v[0] for v in all_voxels), min(v[1] for v in all_voxels), min(v[2] for v in all_voxels))
        rep.bbox_max = (max(v[0] for v in all_voxels), max(v[1] for v in all_voxels), max(v[2] for v in all_voxels))

    # Voxel overlap check
    overlap_locs = []
    for v, plist in occ.items():
        if len(plist) > 1:
            overlap_locs.append((v, plist))
    if overlap_locs:
        for v, plist in overlap_locs[:20]:
            names = ", ".join(f"{p.part_id}({p.def_id})" for p in plist)
            rep.diagnostics.append(Diagnostic(
                "ERROR", "VOXEL_OVERLAP",
                f"Voxel overlap at {v} between: {names}.",
                [v],
                "Move or exclude one of the overlapping parts so no two parts occupy the same voxel.",
                "geometry",
            ))
        if len(overlap_locs) > 20:
            rep.diagnostics.append(Diagnostic(
                "ERROR", "VOXEL_OVERLAP_MORE",
                f"... and {len(overlap_locs) - 20} more overlapping voxels.",
                [v for v, _ in overlap_locs[20:40]],
                "Resolve overlapping box/part ranges.",
                "geometry",
            ))

    # Floating / disconnected sub-clusters within the same body
    for body in model.bodies:
        vset = body_voxels.get(body.body_id, set())
        if not vset:
            continue
        unvisited = set(vset)
        clusters: List[Set[Vec3i]] = []
        while unvisited:
            seed = next(iter(unvisited))
            comp: Set[Vec3i] = set()
            dq = deque([seed])
            unvisited.remove(seed)
            while dq:
                cur = dq.popleft()
                comp.add(cur)
                for d in ORI_TO_VEC.values():
                    nb = add(cur, d)
                    if nb in unvisited:
                        unvisited.remove(nb)
                        dq.append(nb)
            clusters.append(comp)
        if len(clusters) > 1:
            clusters.sort(key=len, reverse=True)
            for idx_c, cl in enumerate(clusters[1:], start=1):
                sample = next(iter(cl))
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "FLOATING_CLUSTER",
                    f"Body {body.body_id!r} has a disconnected floating cluster #{idx_c} ({len(cl)} voxels, e.g. at {sample}).",
                    [sample],
                    "Connect floating blocks to the main structure of the body (or move to a separate sub-body via pivot/merge).",
                    "geometry",
                ))

    # 2. Build Logic/Electric node map and validate all links
    # pos -> list of (part, label, mode, node_type)
    node_map: Dict[Vec3i, List[Tuple[PlacedPart, str, int, int]]] = defaultdict(list)
    elec_nodes: List[Tuple[Vec3i, PlacedPart]] = []
    battery_nodes: List[Vec3i] = []

    for p, pd in valid_parts:
        if p.def_id == "microprocessor" and p.mc is not None:
            for pt in p.mc.ports:
                wp = add(p.pos, apply_rt(p.r, p.t, (pt.x, 0, pt.z)))
                node_map[wp].append((p, pt.label, pt.mode, pt.node_type))
        elif pd is not None:
            for ln in pd.logic_nodes:
                wp = add(p.pos, apply_rt(p.r, p.t, ln.pos))
                node_map[wp].append((p, ln.label, ln.mode, ln.node_type))
                if ln.node_type == 4:
                    elec_nodes.append((wp, p))
                    if pd.is_battery:
                        battery_nodes.append(wp)

    elec_adj: Dict[Vec3i, Set[Vec3i]] = defaultdict(set)
    wired_inputs: Set[Tuple[int, Vec3i]] = set()
    wired_outputs: Set[Tuple[int, Vec3i]] = set()
    driven_by: Dict[Tuple[int, Vec3i], Vec3i] = {}

    for lk in model.links:
        m0 = [x for x in node_map.get(lk.pos0, []) if x[3] == lk.link_type]
        m1 = [x for x in node_map.get(lk.pos1, []) if x[3] == lk.link_type]
        if not m0 or not m1:
            rep.diagnostics.append(Diagnostic(
                "ERROR", "BROKEN_LINK",
                f"Logic link type={LOGIC_TYPE_NAMES.get(lk.link_type, lk.link_type)} {lk.pos0} -> {lk.pos1} ({lk.label}) has missing endpoint.",
                [lk.pos0, lk.pos1],
                "Ensure both parts exist, have matching port types, and coordinates/orientations match.",
                "wiring",
            ))
            continue
        if lk.link_type == 4:
            elec_adj[lk.pos0].add(lk.pos1)
            elec_adj[lk.pos1].add(lk.pos0)
        elif lk.link_type != 8:
            if not any(x[2] == 0 for x in m0):
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "LINK_DIRECTION",
                    f"Link source {lk.pos0} ({lk.label}) is not an output for type {LOGIC_TYPE_NAMES.get(lk.link_type)}.",
                    [lk.pos0],
                    "Connect output (OUT) -> input (IN).",
                    "wiring",
                ))
            if not any(x[2] == 1 for x in m1):
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "LINK_DIRECTION",
                    f"Link destination {lk.pos1} ({lk.label}) is not an input for type {LOGIC_TYPE_NAMES.get(lk.link_type)}.",
                    [lk.pos1],
                    "Connect output (OUT) -> input (IN).",
                    "wiring",
                ))
            key = (lk.link_type, lk.pos1)
            if key in driven_by and driven_by[key] != lk.pos0:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "DUPLICATE_DRIVE",
                    f"Input node at {lk.pos1} (type={LOGIC_TYPE_NAMES.get(lk.link_type)}) is driven by multiple outputs ({driven_by[key]} and {lk.pos0}).",
                    [lk.pos1],
                    "Remove one of the conflicting links or combine signals inside a microcontroller.",
                    "wiring",
                ))
            driven_by[key] = lk.pos0
            wired_inputs.add(key)
            wired_outputs.add((lk.link_type, lk.pos0))

    # Electrical reachability from batteries
    if elec_nodes:
        if not battery_nodes:
            rep.diagnostics.append(Diagnostic(
                "WARNING", "NO_BATTERY",
                f"Vehicle has {len(elec_nodes)} electrical components but no battery.",
                [elec_nodes[0][0]],
                "Add a battery (e.g. battery_small / battery_medium) and wire it to powered components.",
                "electric",
            ))
        else:
            visited_e: Set[Vec3i] = set()
            dq_e = deque(battery_nodes)
            visited_e.update(battery_nodes)
            while dq_e:
                cur = dq_e.popleft()
                for nb in elec_adj.get(cur, ()):
                    if nb not in visited_e:
                        visited_e.add(nb)
                        dq_e.append(nb)
            for wp, part in elec_nodes:
                if wp not in visited_e:
                    # Equipment inventories only use electricity to recharge stored items (optional).
                    if part.def_id.startswith("inventory_"):
                        continue
                    # Gearboxes pass ratio 1 without power; electricity is only needed if Gear Switch is wired.
                    if "gearbox" in part.def_id:
                        sw_pos, _, _ = _resolve_single_node(part, catalog, 0, "gear")
                        if sw_pos is None or (0, sw_pos) not in wired_inputs:
                            continue
                    rep.diagnostics.append(Diagnostic(
                        "WARNING", "UNPOWERED_PART",
                        f"Component {part.part_id} ({part.def_id}) at {part.pos} is NOT connected to any battery.",
                        [wp],
                        f"Add {part.part_id!r} to wires.electric connected to a battery.",
                        "electric",
                    ))

    # 3. Fluid & Power (Torque/RPS) physical pipe network (trans_type 1 & 2, shape 3)
    # Build port entries: (body_id, world_voxel, world_normal, domain, subkind, part, label)
    @dataclass
    class PipePort:
        body_id: str
        pos: Vec3i
        normal: Vec3i
        domain: str      # "universal" | "power" | "fluid"
        subkind: str     # e.g. "air", "fuel", "exhaust", "coolant", "rps", "pipe", "generic"
        part: PlacedPart
        label: str

    pipe_ports: List[PipePort] = []
    ports_by_cell: Dict[Tuple[str, Vec3i, Vec3i], List[PipePort]] = defaultdict(list)

    for p, pd in valid_parts:
        if pd is None:
            continue
        # Index logic_nodes with type 2 (power) or 3 (fluid) by (local_pos, ori)
        ln_by_face: Dict[Tuple[Vec3i, int], Tuple[int, str]] = {}
        for ln in pd.logic_nodes:
            if ln.node_type in (2, 3):
                ln_by_face[(ln.pos, ln.orientation)] = (ln.node_type, ln.label)

        seen_face = set()
        for sf in pd.surfaces:
            if sf.trans_type not in (1, 2) and sf.shape != 3:
                continue
            key_f = (sf.pos, sf.orientation)
            if key_f in seen_face:
                continue
            seen_face.add(key_f)
            wp = add(p.pos, apply_rt(p.r, p.t, sf.pos))
            wn = apply_rt(p.r, p.t, ORI_TO_VEC[sf.orientation])

            if pd.is_universal_pipe:
                dom, sub, lbl = "universal", "pipe", pd.name
            elif key_f in ln_by_face:
                lt, lbl = ln_by_face[key_f]
                dom = "power" if lt == 2 else "fluid"
                low = f"{lbl} {pd.def_id}".lower()
                if dom == "power":
                    sub = "rps"
                elif "exhaust" in low:
                    sub = "exhaust"
                elif "fuel" in low or "tank" in low:
                    sub = "fuel"
                elif "air" in low or "intake" in low:
                    sub = "air"
                elif "cool" in low or "radiator" in low or "heat" in low:
                    sub = "coolant"
                else:
                    sub = "generic"
            else:
                dom = "power" if sf.trans_type == 1 else "fluid"
                low = pd.def_id.lower()
                sub = "rps" if dom == "power" else (
                    "exhaust" if "exhaust" in low else
                    "fuel" if "tank" in low else
                    "coolant" if "radiator" in low else
                    "generic"
                )
                lbl = pd.name
            pp = PipePort(p.body_id, wp, wn, dom, sub, p, lbl)
            pipe_ports.append(pp)
            ports_by_cell[(p.body_id, wp, wn)].append(pp)

    # Build adjacency graph over PlacedParts for connected pipe networks (by part_id)
    # Track the concrete domain carried on each edge to avoid mixing fluid/power ports on dual-port parts
    pipe_adj: Dict[str, Set[str]] = defaultdict(set)
    pipe_edge_domains: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    port_connected: Dict[int, bool] = {}
    for idx_pp, pp in enumerate(pipe_ports):
        adj_pos = add(pp.pos, pp.normal)
        opp_n = neg(pp.normal)
        matches = ports_by_cell.get((pp.body_id, adj_pos, opp_n), [])
        connected = False
        for mp in matches:
            if mp.part.part_id == pp.part.part_id:
                continue
            # Check domain compatibility
            if pp.domain != "universal" and mp.domain != "universal" and pp.domain != mp.domain:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "PIPE_DOMAIN_MISMATCH",
                    f"Incompatible direct port connection between {pp.part.part_id} ({pp.domain}:{pp.label}) at {pp.pos} "
                    f"and {mp.part.part_id} ({mp.domain}:{mp.label}) at {mp.pos}.",
                    [pp.pos, mp.pos],
                    "Do not connect Fluid ports directly to Power (RPS/Torque) ports.",
                    "piping",
                ))
                continue
            pipe_adj[pp.part.part_id].add(mp.part.part_id)
            pipe_adj[mp.part.part_id].add(pp.part.part_id)
            eff_dom = pp.domain if pp.domain != "universal" else mp.domain
            pipe_edge_domains[(pp.part.part_id, mp.part.part_id)].add(eff_dom)
            pipe_edge_domains[(mp.part.part_id, pp.part.part_id)].add(eff_dom)
            connected = True
        port_connected[idx_pp] = connected

        # Check if a universal pipe (trans_*) has an open dead-end port facing no matching neighbor!
        if not connected and pp.part.def_id.startswith("trans_"):
            rep.diagnostics.append(Diagnostic(
                "WARNING", "OPEN_PIPE_PORT",
                f"Universal pipe {pp.part.part_id} ({pp.part.def_id}) at {pp.pos} has an open dead-end port facing {pp.normal} toward {adj_pos}.",
                [pp.pos, adj_pos],
                "Verify pipe rotation (`r`), connect the open face to an adjacent pipe/port, or replace with a fitting having fewer openings.",
                "piping",
            ))

        # Check if an unconnected engine/tank port is blocked by a solid non-port block!
        if not connected and not pp.part.def_id.startswith("trans_") and adj_pos in occ:
            blockers = [bp for bp in occ[adj_pos] if bp.body_id == pp.body_id and bp.part_id != pp.part.part_id]
            if blockers and pp.part.def_id.startswith(("modular_engine_", "jet_engine_", "engine_")):
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "PORT_BLOCKED",
                    f"Port {pp.label!r} ({pp.domain}) on {pp.part.part_id} ({pp.part.def_id}) faces {adj_pos}, "
                    f"which is blocked by {blockers[0].part_id} ({blockers[0].def_id}) with no matching port.",
                    [pp.pos, adj_pos],
                    "Replace the blocking part with a matching pipe (trans_straight/angle/t) or open/rotate the port.",
                    "piping",
                ))

    # Detect mixed Power + Fluid domains inside the same universal pipe network
    part_by_id = {p.part_id: p for p, _ in valid_parts}
    part_domains: Dict[str, Set[str]] = defaultdict(set)
    for pp in pipe_ports:
        if pp.domain in ("power", "fluid"):
            part_domains[pp.part.part_id].add(pp.domain)

    # Check connected components of universal pipes
    uni_parts = {p.part_id for p, pd in valid_parts if pd and pd.is_universal_pipe}
    visited_uni: Set[str] = set()
    for upid in uni_parts:
        if upid in visited_uni:
            continue
        dq = deque([upid])
        comp_uni = {upid}
        visited_uni.add(upid)
        touching_domains: Set[str] = set()
        touching_parts: List[str] = []
        while dq:
            cur = dq.popleft()
            for nb in pipe_adj.get(cur, ()):
                if nb in uni_parts and nb not in visited_uni:
                    visited_uni.add(nb)
                    comp_uni.add(nb)
                    dq.append(nb)
                elif nb not in uni_parts:
                    edoms = pipe_edge_domains.get((cur, nb), set())
                    for d in edoms:
                        if d in ("power", "fluid"):
                            touching_domains.add(d)
                    touching_parts.append(nb)
        if "power" in touching_domains and "fluid" in touching_domains:
            sample_pos = part_by_id[upid].pos
            rep.diagnostics.append(Diagnostic(
                "WARNING", "PIPE_DOMAIN_MIXED",
                f"Universal pipe network containing {upid} carries BOTH Power (RPS) and Fluid ({sorted(set(touching_parts))[:6]}). "
                f"Stormworks allows pipe multiplexing, so this works, but verify it is intentional.",
                [sample_pos],
                "Separate fluid pipes and RPS torque pipes into independent runs unless you intentionally multiplex them.",
                "piping",
            ))

    def reachable_via_pipes(start_part_id: str, domain_filter: str) -> Set[str]:
        """Find all non-pipe parts reachable from start_part_id via matching ports & universal pipes."""
        visited: Set[str] = {start_part_id}
        dq = deque([start_part_id])
        reached: Set[str] = set()
        while dq:
            cur = dq.popleft()
            for nb in pipe_adj.get(cur, ()):
                if nb in visited:
                    continue
                edoms = pipe_edge_domains.get((cur, nb), set())
                if domain_filter not in edoms and "universal" not in edoms:
                    continue
                if nb in uni_parts:
                    visited.add(nb)
                    dq.append(nb)
                elif domain_filter in edoms:
                    visited.add(nb)
                    reached.add(nb)
                    # Also traverse pass-through fluid/power components (valves, pumps, gearboxes, radiators, clutches, catalytic converters)
                    nb_def = part_by_id[nb].def_id
                    if any(k in nb_def for k in ("valve", "pump", "turbocharger", "filter", "gearbox", "clutch", "radiator", "heat_sink", "torque_", "catalytic", "fluid_pressure", "fluid_flow")):
                        dq.append(nb)
        return reached

    # 4. Generic <coupling> graph + misalignment / gender validation
    @dataclass
    class CouplingPort:
        body_id: str
        part: PlacedPart
        ctype: str
        cname: str
        pos: Vec3i
        normal: Vec3i
        align: Vec3i
        align_req: bool
        gender: int

    coup_ports: List[CouplingPort] = []
    coup_by_cell: Dict[Tuple[str, Vec3i, Vec3i], List[CouplingPort]] = defaultdict(list)

    for p, pd in valid_parts:
        if pd is None or not pd.couplings:
            continue
        for cp in pd.couplings:
            wp = add(p.pos, apply_rt(p.r, p.t, cp.pos))
            wn = apply_rt(p.r, p.t, ORI_TO_VEC[cp.orientation])
            wa = apply_rt(p.r, p.t, ORI_TO_VEC[cp.alignment])
            cport = CouplingPort(p.body_id, p, cp.coupling_type, cp.coupling_name, wp, wn, wa, cp.alignment_required, cp.gender)
            coup_ports.append(cport)
            coup_by_cell[(p.body_id, wp, wn)].append(cport)

    # Coupling adjacency: coupling_type -> part_id -> set of neighbor part_ids
    coup_adj: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    checked_pairs: Set[Tuple[str, str, Vec3i, Vec3i]] = set()

    for cp in coup_ports:
        adj_pos = add(cp.pos, cp.normal)
        opp_n = neg(cp.normal)
        for nb in coup_by_cell.get((cp.body_id, adj_pos, opp_n), []):
            if nb.part.part_id == cp.part.part_id:
                continue
            pair_key = tuple(sorted([(cp.part.part_id, cp.pos), (nb.part.part_id, nb.pos)]))
            flat_key = (pair_key[0][0], pair_key[1][0], pair_key[0][1], pair_key[1][1])
            if flat_key in checked_pairs:
                continue
            checked_pairs.add(flat_key)

            if cp.ctype != nb.ctype:
                # Size mismatch between modular engine families (e.g., crankshaft 1x1 vs crankshaft_3 or cylinder vs cylinder_3)
                if cp.ctype.split("_")[0] == nb.ctype.split("_")[0]:
                    rep.diagnostics.append(Diagnostic(
                        "ERROR", "COUPLING_SIZE_MISMATCH",
                        f"Mismatched multiblock size between {cp.part.part_id} ({cp.ctype}) at {cp.pos} "
                        f"and {nb.part.part_id} ({nb.ctype}) at {nb.pos}.",
                        [cp.pos, nb.pos],
                        "Use matching size parts (1x1 / 3x3 / 5x5) or insert a crankshaft converter.",
                        "multiblock",
                    ))
                continue

            if not _gender_compatible(cp.gender, nb.gender):
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "COUPLING_GENDER_MISMATCH",
                    f"Incompatible coupling gender ({cp.gender} vs {nb.gender}) for {cp.ctype!r} "
                    f"between {cp.part.part_id} at {cp.pos} and {nb.part.part_id} at {nb.pos}.",
                    [cp.pos, nb.pos],
                    "Connect male/female counterpart components (e.g. cylinder onto crankshaft, starter onto drive belt).",
                    "multiblock",
                ))
                continue

            if cp.align_req or nb.align_req:
                d_align = dot(cp.align, nb.align)
                if d_align == 0:
                    rep.diagnostics.append(Diagnostic(
                        "ERROR", "COUPLING_ALIGNMENT_MISMATCH",
                        f"Rotation alignment mismatch on {cp.ctype!r} between {cp.part.part_id} ({cp.part.def_id}, align={cp.align}) at {cp.pos} "
                        f"and {nb.part.part_id} ({nb.part.def_id}, align={nb.align}) at {nb.pos}. It will NOT engage in Stormworks!",
                        [cp.pos, nb.pos],
                        "Rotate one of the parts by 90 degrees around the connection axis so their alignment vectors are parallel.",
                        "multiblock",
                    ))
                    continue

            coup_adj[cp.ctype][cp.part.part_id].add(nb.part.part_id)
            coup_adj[cp.ctype][nb.part.part_id].add(cp.part.part_id)

    # Also catch parts with modular/belt/ammo couplings placed adjacent to a compatible family but facing the WRONG side!
    part_coups_by_id: Dict[str, List[CouplingPort]] = defaultdict(list)
    for cp in coup_ports:
        part_coups_by_id[cp.part.part_id].append(cp)

    for p, pd in valid_parts:
        if pd is None:
            continue
        if p.def_id in ("modular_engine_starter", "modular_engine_alternator", "modular_engine_fluid_pump"):
            if not coup_adj["belt"].get(p.part_id):
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "BELT_ACCESSORY_DISCONNECTED",
                    f"Belt accessory {p.part_id} ({p.def_id}) at {p.pos} is NOT coupled to any drive belt / power manifold.",
                    [p.pos],
                    "Place it directly on a side face of a modular_engine_drive_belt (or power_manifold) with local -Y facing the belt and local +Z parallel to the crankshaft axis.",
                    "modular_engine",
                ))
        elif p.def_id in ("modular_engine_cylinder_straight", "modular_engine_piston_3x3", "modular_engine_piston_5x5"):
            ctype = "cylinder" if "straight" in p.def_id else ("cylinder_3" if "3x3" in p.def_id else "cylinder_5")
            if not coup_adj[ctype].get(p.part_id):
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "CYLINDER_NOT_ON_CRANKSHAFT",
                    f"Modular cylinder {p.part_id} ({p.def_id}) at {p.pos} is NOT coupled to a matching crankshaft!",
                    [p.pos],
                    "Mount the cylinder with its local -Y base facing a side face of a same-size modular crankshaft.",
                    "modular_engine",
                ))
        elif p.def_id in (
            "modular_engine_air_manifold",
            "modular_engine_intake_manifold",
            "modular_engine_exhaust_manifold_straight",
            "modular_engine_exhaust_manifold_corner",
            "modular_engine_coolant_manifold",
            "modular_engine_air_ram",
        ):
            if not coup_adj["manifold"].get(p.part_id):
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "MANIFOLD_DISCONNECTED",
                    f"Modular manifold {p.part_id} ({p.def_id}) at {p.pos} is NOT connected to any cylinder or manifold network.",
                    [p.pos],
                    "Attach the manifold's local -Y coupling face to a cylinder's side manifold face (or manifold pipe).",
                    "modular_engine",
                ))

    # 5. Deep Modular Engine System Validation (per connected crankshaft assembly!)
    crank_types = ("crankshaft", "crankshaft_3", "crankshaft_5")
    crank_parts = [
        p for p, pd in valid_parts
        if pd and any(cp.coupling_type in crank_types for cp in pd.couplings)
    ]
    # Build unified crankshaft graph (converters bridge crankshaft <-> crankshaft_3 <-> crankshaft_5)
    crank_adj: Dict[str, Set[str]] = defaultdict(set)
    for ct in crank_types:
        for u, nbs in coup_adj[ct].items():
            crank_adj[u].update(nbs)

    visited_crank: Set[str] = set()
    eng_idx = 0
    for cp in crank_parts:
        if cp.part_id in visited_crank:
            continue
        # Only start an engine group if the cluster contains at least one crankshaft/converter/clutch/drive_belt
        dq = deque([cp.part_id])
        cluster: Set[str] = {cp.part_id}
        visited_crank.add(cp.part_id)
        while dq:
            cur = dq.popleft()
            for nb in crank_adj.get(cur, ()):
                if nb not in visited_crank:
                    visited_crank.add(nb)
                    cluster.add(nb)
                    dq.append(nb)

        # Find all cylinders coupled to this crankshaft cluster
        cyls: List[PlacedPart] = []
        for cid_t in ("cylinder", "cylinder_3", "cylinder_5"):
            for m_id in cluster:
                for nb_id in coup_adj[cid_t].get(m_id, ()):
                    nb_p = part_by_id[nb_id]
                    if "cylinder" in nb_p.def_id or "piston" in nb_p.def_id:
                        if nb_p not in cyls:
                            cyls.append(nb_p)

        # Find all belt accessories attached to drive belts / power manifolds in this cluster
        belt_accs: List[PlacedPart] = []
        for m_id in cluster:
            for nb_id in coup_adj["belt"].get(m_id, ()):
                belt_accs.append(part_by_id[nb_id])

        eng_idx += 1
        rep.modular_engines_found += 1
        anchor_pos = cp.pos
        label_eng = f"Modular Engine #{eng_idx} (around {anchor_pos})"

        if not cyls:
            rep.diagnostics.append(Diagnostic(
                "ERROR", "MOD_ENG_NO_CYLINDER",
                f"{label_eng} has crankshaft components ({len(cluster)}) but ZERO connected cylinders. It cannot produce power.",
                [anchor_pos],
                "Attach at least one modular_engine_cylinder_straight (or 3x3/5x5 piston) to the crankshaft side faces.",
                "modular_engine",
            ))
            continue

        # Trace manifold networks from each cylinder!
        def manifold_network(start_cyl_id: str) -> Set[str]:
            vis = {start_cyl_id}
            q = deque([start_cyl_id])
            while q:
                c = q.popleft()
                for nb in coup_adj["manifold"].get(c, ()):
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            return vis

        eng_air_parts: Set[str] = set()
        eng_fuel_parts: Set[str] = set()
        eng_exh_parts: Set[str] = set()
        eng_cool_parts: Set[str] = set()

        for cyl in cyls:
            mnet = manifold_network(cyl.part_id)
            mdefs = {mid: part_by_id[mid].def_id for mid in mnet}
            has_air = [mid for mid, d in mdefs.items() if d in ("modular_engine_air_manifold", "modular_engine_air_ram")]
            has_fuel = [mid for mid, d in mdefs.items() if d == "modular_engine_intake_manifold"]
            has_exh = [mid for mid, d in mdefs.items() if d in ("modular_engine_exhaust_manifold_straight", "modular_engine_exhaust_manifold_corner")]
            has_cool = [mid for mid, d in mdefs.items() if d == "modular_engine_coolant_manifold"]
            eng_air_parts.update(has_air)
            eng_fuel_parts.update(has_fuel)
            eng_exh_parts.update(has_exh)
            eng_cool_parts.update(has_cool)

            missing = []
            if not has_air:
                missing.append("Air Manifold")
            if not has_fuel:
                missing.append("Fuel Manifold (modular_engine_intake_manifold)")
            if not has_exh:
                missing.append("Exhaust Manifold")
            if missing:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "MOD_ENG_CYLINDER_MISSING_MANIFOLD",
                    f"{label_eng}: cylinder {cyl.part_id} at {cyl.pos} cannot reach {', '.join(missing)} via manifold couplings! Cylinder will NOT fire.",
                    [cyl.pos],
                    "Connect the missing manifold directly to this cylinder or bridge cylinders with modular_engine_manifold_straight/corner/t.",
                    "modular_engine",
                ))

        # Check starter, cooling, clutch/power output
        starters = [p for p in belt_accs if p.def_id == "modular_engine_starter"]
        if not starters:
            rep.diagnostics.append(Diagnostic(
                "WARNING", "MOD_ENG_NO_STARTER",
                f"{label_eng} has no modular_engine_starter coupled to a drive belt / power manifold. It will not self-start.",
                [anchor_pos],
                "Add a modular_engine_drive_belt onto the crankshaft and mount a modular_engine_starter with matching belt alignment.",
                "modular_engine",
            ))
        else:
            for st in starters:
                wp_st, _, _ = _resolve_single_node(st, catalog, 0, "starter")
                if wp_st is not None and (0, wp_st) not in wired_inputs:
                    rep.diagnostics.append(Diagnostic(
                        "WARNING", "MOD_ENG_STARTER_UNWIRED",
                        f"{label_eng}: starter {st.part_id} at {st.pos} has no On/Off logic input wired.",
                        [st.pos],
                        "Wire a push button, seat hotkey, or ECU starter output to the starter's Starter input.",
                        "modular_engine",
                    ))

        if not eng_cool_parts:
            rep.diagnostics.append(Diagnostic(
                "WARNING", "MOD_ENG_NO_COOLING",
                f"{label_eng} has no modular_engine_coolant_manifold. The engine will rapidly overheat and catch fire!",
                [anchor_pos],
                "Attach a modular_engine_coolant_manifold and connect its Coolant A/B ports to a radiator/heat exchanger loop.",
                "modular_engine",
            ))

        # Check fluid pipe reachability for Fuel, Air, Exhaust, Cooling
        has_custom_tank_spawner = any(
            p.def_id == "water_spawner" or "spawner" in p.def_id for p, _ in valid_parts
        )
        for fid in eng_fuel_parts:
            fp = part_by_id[fid]
            reached = reachable_via_pipes(fid, "fluid")
            has_tank = any(
                "fluid_tank" in part_by_id[r].def_id
                or "spawner" in part_by_id[r].def_id
                or (has_custom_tank_spawner and part_by_id[r].def_id in ("water_inlet", "water_outlet", "fluid_port_end"))
                for r in reached
            )
            if not has_tank:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "MOD_ENG_NO_FUEL_SUPPLY",
                    f"{label_eng}: fuel manifold {fp.part_id} at {fp.pos} is NOT piped to any fuel tank!",
                    [fp.pos],
                    "Connect a fluid_tank_small/medium/large (or custom tank with water_spawner + water_inlet) to the fuel manifold's Fuel port via trans_* pipes.",
                    "modular_engine",
                ))
            wp_th, _, _ = _resolve_single_node(fp, catalog, 1, "throttle")
            if wp_th is not None and (1, wp_th) not in wired_inputs:
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "MOD_ENG_FUEL_THROTTLE_UNWIRED",
                    f"{label_eng}: fuel manifold {fp.part_id} Throttle input is unwired (stays at 0 -> engine won't run).",
                    [fp.pos],
                    "Wire an ECU or throttle lever to the fuel manifold's Throttle input (ideal AFR ~ 0.5x air throttle).",
                    "modular_engine",
                ))

        for aid in eng_air_parts:
            ap = part_by_id[aid]
            if ap.def_id == "modular_engine_air_ram":
                continue
            reached = reachable_via_pipes(aid, "fluid")
            has_intake = any(
                any(k in part_by_id[r].def_id for k in ("air_filter", "fluid_port", "fluid_intake", "water_inlet", "water_outlet", "impeller", "catalytic"))
                for r in reached
            )
            if not has_intake:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "MOD_ENG_NO_AIR_SUPPLY",
                    f"{label_eng}: air manifold {ap.part_id} at {ap.pos} is NOT piped to an air filter or fluid port!",
                    [ap.pos],
                    "Attach an air_filter, water_inlet, or fluid_port_end to the air manifold's Air port (directly or via pipes).",
                    "modular_engine",
                ))
            wp_th, _, _ = _resolve_single_node(ap, catalog, 1, "throttle")
            if wp_th is not None and (1, wp_th) not in wired_inputs:
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "MOD_ENG_AIR_THROTTLE_UNWIRED",
                    f"{label_eng}: air manifold {ap.part_id} Throttle input is unwired (stays at 0 -> engine won't run).",
                    [ap.pos],
                    "Wire an ECU or throttle lever to the air manifold's Throttle input.",
                    "modular_engine",
                ))

        for eid in eng_exh_parts:
            ep = part_by_id[eid]
            reached = reachable_via_pipes(eid, "fluid")
            has_out = any(
                any(k in part_by_id[r].def_id for k in ("exhaust", "fluid_port", "water_inlet", "water_outlet", "catalytic"))
                for r in reached
            )
            if not has_out:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "MOD_ENG_NO_EXHAUST_OUTLET",
                    f"{label_eng}: exhaust manifold {ep.part_id} at {ep.pos} is NOT piped to a fluid_exhaust or fluid_port_end!",
                    [ep.pos],
                    "Connect a fluid_exhaust, water_inlet, or fluid_port_end to the exhaust manifold's Exhaust port.",
                    "modular_engine",
                ))

        for clid in eng_cool_parts:
            clp = part_by_id[clid]
            # Check that BOTH Coolant A and Coolant B ports are connected for a real circulation loop
            cool_ports_for_part = [idx_pp for idx_pp, pp in enumerate(pipe_ports) if pp.part.part_id == clid]
            connected_cool_ports = sum(1 for idx_pp in cool_ports_for_part if port_connected.get(idx_pp, False))
            if len(cool_ports_for_part) >= 2 and connected_cool_ports < 2:
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "MOD_ENG_COOLANT_LOOP_INCOMPLETE",
                    f"{label_eng}: coolant manifold {clp.part_id} at {clp.pos} only has {connected_cool_ports}/2 coolant ports piped (open loop won't circulate).",
                    [clp.pos],
                    "Connect BOTH Coolant A and Coolant B ports in a closed loop with a radiator and pump.",
                    "modular_engine",
                ))
            reached = reachable_via_pipes(clid, "fluid")
            has_rad = any(
                any(k in part_by_id[r].def_id for k in ("radiator", "heat_sink", "exchanger", "fluid_port"))
                for r in reached
            )
            if not has_rad:
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "MOD_ENG_COOLANT_NO_RADIATOR",
                    f"{label_eng}: coolant manifold {clp.part_id} at {clp.pos} is not piped to a radiator/heat exchanger.",
                    [clp.pos],
                    "Pipe Coolant A & B to a fluid_radiator (or fluid_radiator_electric) with a pump.",
                    "modular_engine",
                ))

        # Check RPS power output (clutch / gearbox / converter / generator)
        clutches = [part_by_id[mid] for mid in cluster if "clutch" in part_by_id[mid].def_id or "gearbox" in part_by_id[mid].def_id]
        has_rps_load = False
        for cl in clutches:
            if reachable_via_pipes(cl.part_id, "power"):
                has_rps_load = True
                break
        if not has_rps_load:
            rep.diagnostics.append(Diagnostic(
                "WARNING", "MOD_ENG_NO_POWER_OUTPUT",
                f"{label_eng} has no RPS load connected via a modular clutch/gearbox.",
                [anchor_pos],
                "Mount a modular_engine_clutch on the crankshaft and pipe its RPS output to wheels, propellers, or a generator.",
                "modular_engine",
            ))

    # 6. Jet Engine Multiblock Validation (<jet_engine_connections_prev> & <jet_engine_connections_next>)
    jet_parts = [(p, pd) for p, pd in valid_parts if pd and (pd.jet_prev or pd.jet_next)]
    if jet_parts:
        @dataclass
        class JetPort:
            body_id: str
            part: PlacedPart
            pos: Vec3i
            normal: Vec3i
            is_next: bool

        jet_prev_map: Dict[Tuple[str, Vec3i, Vec3i], List[JetPort]] = defaultdict(list)
        jet_next_list: List[JetPort] = []
        jet_prev_list: List[JetPort] = []
        for p, pd in jet_parts:
            for jp in pd.jet_prev:
                wp = add(p.pos, apply_rt(p.r, p.t, jp.pos))
                wn = apply_rt(p.r, p.t, jp.normal)
                jpo = JetPort(p.body_id, p, wp, wn, False)
                jet_prev_map[(p.body_id, wp, wn)].append(jpo)
                jet_prev_list.append(jpo)
            for jn in pd.jet_next:
                wp = add(p.pos, apply_rt(p.r, p.t, jn.pos))
                wn = apply_rt(p.r, p.t, jn.normal)
                jet_next_list.append(JetPort(p.body_id, p, wp, wn, True))

        jet_fwd: Dict[str, Set[str]] = defaultdict(set)
        jet_bwd: Dict[str, Set[str]] = defaultdict(set)
        jet_undir: Dict[str, Set[str]] = defaultdict(set)

        for jn in jet_next_list:
            adj_pos = add(jn.pos, jn.normal)
            opp_n = neg(jn.normal)
            matches = jet_prev_map.get((jn.body_id, adj_pos, opp_n), [])
            for jp in matches:
                if jp.part.part_id != jn.part.part_id:
                    jet_fwd[jn.part.part_id].add(jp.part.part_id)
                    jet_bwd[jp.part.part_id].add(jn.part.part_id)
                    jet_undir[jn.part.part_id].add(jp.part.part_id)
                    jet_undir[jp.part.part_id].add(jn.part.part_id)
            if not matches and adj_pos in occ:
                # Adjacent jet component placed backwards or misaligned!
                adj_jets = [bp for bp in occ[adj_pos] if bp.body_id == jn.body_id and bp.def_id.startswith("jet_engine_") and bp.part_id != jn.part.part_id]
                if adj_jets:
                    rep.diagnostics.append(Diagnostic(
                        "ERROR", "JET_MISALIGNED",
                        f"Jet component {jn.part.part_id} ({jn.part.def_id}) next-port at {jn.pos} faces {adj_jets[0].part_id} ({adj_jets[0].def_id}), "
                        f"but its prev-port is not facing back (reversed or rotated wrongly)!",
                        [jn.pos, adj_pos],
                        "Align jet flow arrows in the same direction: Intake -> Compressor -> Combustion Chamber -> Turbine -> Exhaust.",
                        "jet_engine",
                    ))

        # Group jet components into connected assemblies (also merging adjacent misaligned ones by proximity would be noisy, so check each directed component)
        vis_j: Set[str] = set()
        j_idx = 0
        for p, _ in jet_parts:
            if p.part_id in vis_j:
                continue
            dq = deque([p.part_id])
            cl = {p.part_id}
            vis_j.add(p.part_id)
            while dq:
                cur = dq.popleft()
                for nb in jet_undir.get(cur, ()):
                    if nb not in vis_j:
                        vis_j.add(nb)
                        cl.add(nb)
                        dq.append(nb)
            j_idx += 1
            rep.jet_engines_found += 1
            defs_in_cl = {part_by_id[mid].def_id for mid in cl}
            stages = {
                "Intake": any("intake" in d for d in defs_in_cl),
                "Compressor": any("compressor" in d for d in defs_in_cl),
                "Combustion Chamber": any("combustion" in d for d in defs_in_cl),
                "Turbine": any("turbine" in d for d in defs_in_cl),
            }
            missing_stages = [k for k, ok in stages.items() if not ok]
            if missing_stages:
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "JET_INCOMPLETE_CHAIN",
                    f"Jet assembly #{j_idx} ({p.part_id} at {p.pos}) is missing required stage(s): {', '.join(missing_stages)}. It will NOT run!",
                    [p.pos],
                    "A working Stormworks jet engine requires directed connections: Intake -> Compressor -> Combustion Chamber -> Turbine (-> Exhaust/RPS).",
                    "jet_engine",
                ))
            else:
                # Verify directed order: Intake ->* Compressor ->* Combustion ->* Turbine
                def can_reach(starts: Set[str], targets: Set[str]) -> bool:
                    v = set(starts)
                    q = deque(starts)
                    while q:
                        c = q.popleft()
                        if c in targets:
                            return True
                        for nb in jet_fwd.get(c, ()):
                            if nb not in v:
                                v.add(nb)
                                q.append(nb)
                    return False
                s_in = {m for m in cl if "intake" in part_by_id[m].def_id}
                s_co = {m for m in cl if "compressor" in part_by_id[m].def_id}
                s_cb = {m for m in cl if "combustion" in part_by_id[m].def_id}
                s_tb = {m for m in cl if "turbine" in part_by_id[m].def_id}
                if not (can_reach(s_in, s_co) and can_reach(s_co, s_cb) and can_reach(s_cb, s_tb)):
                    rep.diagnostics.append(Diagnostic(
                        "ERROR", "JET_WRONG_STAGE_ORDER",
                        f"Jet assembly #{j_idx} (at {p.pos}) stages are connected in the wrong order! Required: Intake -> Compressor -> Combustion Chamber -> Turbine.",
                        [p.pos],
                        "Reorder jet stages along the airflow direction (local +Y).",
                        "jet_engine",
                    ))
                # Check combustion chamber fuel pipe
                has_custom_tank_j = any(
                    p.def_id == "water_spawner" or "spawner" in p.def_id for p, _ in valid_parts
                )
                for cb_id in s_cb:
                    reached = reachable_via_pipes(cb_id, "fluid")
                    has_fuel_j = any(
                        "fluid_tank" in part_by_id[r].def_id
                        or "spawner" in part_by_id[r].def_id
                        or (has_custom_tank_j and part_by_id[r].def_id in ("water_inlet", "water_outlet", "fluid_port_end"))
                        for r in reached
                    )
                    if not has_fuel_j:
                        rep.diagnostics.append(Diagnostic(
                            "ERROR", "JET_NO_FUEL",
                            f"Jet Combustion Chamber {cb_id} at {part_by_id[cb_id].pos} is NOT piped to a fuel tank.",
                            [part_by_id[cb_id].pos],
                            "Pipe a fuel tank (Jet Fuel, or custom tank with water_spawner + water_inlet) to the Combustion Chamber's Fuel port.",
                            "jet_engine",
                        ))

    # 7. Multibody parent/child pair validation (pivots, turret rings, sliders, hinges)
    parts_by_def: Dict[str, List[PlacedPart]] = defaultdict(list)
    for p, _ in valid_parts:
        parts_by_def[p.def_id].append(p)

    for p, pd in valid_parts:
        if pd is None or not pd.child_name:
            continue
        child_cands = parts_by_def.get(pd.child_name, [])
        if pd.voxel_location_child is not None:
            exp_pos = add(p.pos, apply_rt(p.r, p.t, pd.voxel_location_child))
        else:
            exp_pos = add(p.pos, apply_rt(p.r, p.t, (0, 1, 0)))
        matched_child = None
        for ch in child_cands:
            if ch.pos == exp_pos:
                matched_child = ch
                break
        if matched_child is None:
            rep.diagnostics.append(Diagnostic(
                "ERROR", "MULTIBODY_MISSING_CHILD",
                f"Multibody parent {p.part_id} ({p.def_id}) at {p.pos} expects child {pd.child_name!r} at {exp_pos}, but none was found there.",
                [p.pos, exp_pos],
                f"Place {pd.child_name!r} at {exp_pos} on a SEPARATE child body with matching orientation.",
                "multibody",
            ))
        elif matched_child.body_id == p.body_id:
            rep.diagnostics.append(Diagnostic(
                "ERROR", "MULTIBODY_SAME_BODY",
                f"Multibody parent {p.part_id} ({p.def_id}) and child {matched_child.part_id} ({matched_child.def_id}) are on the SAME body {p.body_id!r}! Joint will be frozen.",
                [p.pos, matched_child.pos],
                "Move the child component and everything attached to it into a separate entry under `bodies:`.",
                "multibody",
            ))
        elif matched_child.r != p.r or matched_child.t != p.t:
            rep.diagnostics.append(Diagnostic(
                "ERROR", "MULTIBODY_ORIENTATION_MISMATCH",
                f"Multibody parent {p.part_id} ({p.def_id}, r={p.r}, t={p.t}) and child {matched_child.part_id} ({matched_child.def_id}, r={matched_child.r}, t={matched_child.t}) have mismatched orientations! Joint will fail or bind in Stormworks.",
                [p.pos, matched_child.pos],
                "Match the child part's orientation (`r` and `t`) to its parent part.",
                "multibody",
            ))

    # 8. Weapon barrel / muzzle class compatibility check
    for p, pd in valid_parts:
        if pd is None or pd.weapon_type != 2 or pd.weapon_class <= 0:
            continue
        # Main gun body (weapon_type==2): tip is along local +Y at max_y + 1
        max_y = max(v.pos[1] for v in pd.voxels)
        tip_world = add(p.pos, apply_rt(p.r, p.t, (0, max_y + 1, 0)))
        axis_world = apply_rt(p.r, p.t, (0, 1, 0))
        # Walk along barrel extensions/muzzles attached at tip
        cur_tip = tip_world
        seen_ext_ids: Set[str] = set()
        for _ in range(10):
            found_ext = None
            for cand in occ.get(cur_tip, []):
                if cand.body_id != p.body_id or cand.part_id == p.part_id:
                    continue
                cpd = catalog.get(cand.def_id) if cand.def_id != "microprocessor" else None
                if cpd and cpd.weapon_type in (4, 7):  # barrel extension or muzzle brake
                    found_ext = (cand, cpd)
                    break
            if not found_ext:
                break
            cand, cpd = found_ext
            if cand.part_id not in seen_ext_ids:
                seen_ext_ids.add(cand.part_id)
                if cpd.weapon_class != pd.weapon_class:
                    rep.diagnostics.append(Diagnostic(
                        "WARNING", "WEAPON_BARREL_CLASS_MISMATCH",
                        f"Barrel/muzzle {cand.part_id} ({cand.def_id}, weapon_class={cpd.weapon_class}) attached to "
                        f"{p.part_id} ({p.def_id}, weapon_class={pd.weapon_class}) at {cur_tip} is a different caliber class (decorative only).",
                        [cur_tip],
                        "Use barrel/muzzle parts matching the weapon's caliber class if you intend functional recoil/accuracy effects.",
                        "weapon",
                    ))
            step = max(1, cpd.weapon_barrel_length)
            cur_tip = (cur_tip[0] + axis_world[0] * step, cur_tip[1] + axis_world[1] * step, cur_tip[2] + axis_world[2] * step)

    # 9. Microprocessor Lua script size & syntax check
    for p, _ in valid_parts:
        if p.def_id == "microprocessor" and p.mc is not None:
            for lcid, code in p.mc.lua_scripts:
                if len(code) > 8192:
                    rep.diagnostics.append(Diagnostic(
                        "ERROR", "LUA_TOO_LONG",
                        f"Microprocessor {p.part_id} ({p.mc.name}) Lua block {lcid} is {len(code)} chars (Stormworks limit: 8192).",
                        [p.pos],
                        "Minify or split logic across multiple Lua blocks.",
                        "microprocessor",
                    ))

    # 10. Physical Light Direction, Pedestal Surface-Mount, and Wheel Suspension / Drivetrain Checks
    # Compute power-source parts (modular clutches/gearboxes, motors, legacy engines, jet turbines)
    rps_source_ids: Set[str] = set()
    for p, pd in valid_parts:
        if pd is None:
            continue
        if any(k in p.def_id for k in ("modular_engine_clutch", "modular_engine_gearbox", "motor_", "engine_small", "engine_medium", "engine_large", "jet_engine_turbine", "steam_turbine", "steam_piston")):
            rps_source_ids.add(p.part_id)

    wheel_parts = [(p, pd) for p, pd in valid_parts if pd is not None and (pd.part_type == 41 or p.def_id.startswith("wheel_"))]
    rep.total_wheels = len(wheel_parts)
    driven_wheel_parts: List[PlacedPart] = []

    for p, pd in wheel_parts:
        # Check if wheel receives RPS from any power source
        reached_pwr = reachable_via_pipes(p.part_id, "power")
        if any(rid in rps_source_ids for rid in reached_pwr):
            driven_wheel_parts.append(p)
        # Check steerable suspension wheel orientation:
        # In Stormworks wheel_advanced_*: local +Y = axle outward (horizontal), local +Z = suspension/steering UP (vertical +/-Y)
        if pd.part_type == 41 and "steerable" in pd.tags:
            w_axle = apply_rt(p.r, p.t, (0, 1, 0))
            w_susp = apply_rt(p.r, p.t, (0, 0, 1))
            if w_axle[1] != 0 or w_susp[1] == 0:
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "WHEEL_SUSPENSION_AXIS_MISORIENTED",
                    f"Steerable wheel {p.part_id} ({p.def_id}) at {p.pos} has axle={w_axle}, suspension/steering axis(local +Z)={w_susp}. "
                    f"In Stormworks, wheel_advanced_* requires local +Y horizontal (axle outward) and local +Z vertical (+Y up) for proper steering & suspension!",
                    [p.pos],
                    "Mount left wheels with local_y: '-x', local_z: '+y' (and mirror_x: true for right wheels).",
                    "propulsion",
                ))

    rep.driven_wheels = len(driven_wheel_parts)
    if rep.total_wheels > 0:
        if rep.driven_wheels == 0:
            rep.drivetrain_summary = f"Unpowered (0/{rep.total_wheels} wheels)"
        elif rep.driven_wheels == rep.total_wheels:
            rep.drivetrain_summary = f"{rep.total_wheels}WD / AWD ({rep.driven_wheels}/{rep.total_wheels} wheels)"
        else:
            # Distinguish FWD vs RWD if driven wheels are clearly front or rear of wheel midpoint Z
            avg_wz = sum(wp.pos[2] for wp, _ in wheel_parts) / rep.total_wheels
            avg_dz = sum(wp.pos[2] for wp in driven_wheel_parts) / rep.driven_wheels
            tag = "FWD" if avg_dz > avg_wz + 0.5 else ("RWD" if avg_dz < avg_wz - 0.5 else "Partial")
            rep.drivetrain_summary = f"{tag} ({rep.driven_wheels}/{rep.total_wheels} wheels)"

    for p, pd in valid_parts:
        if pd is None:
            continue
        # Light beam blocked check (e.g. headlight accidentally aimed sideways into radiator/hull!)
        if pd.light_forward is not None:
            w_beam = apply_rt(p.r, p.t, pd.light_forward)
            front_vox = add(p.pos, w_beam)
            blockers = [bp for bp in occ.get(front_vox, []) if bp.body_id == p.body_id and bp.part_id != p.part_id]
            if blockers:
                rep.diagnostics.append(Diagnostic(
                    "WARNING", "LIGHT_BEAM_BLOCKED",
                    f"Light {p.part_id} ({p.def_id}) at {p.pos} shines toward {w_beam} directly into {blockers[0].part_id} ({blockers[0].def_id}) at {front_vox}!",
                    [p.pos, front_vox],
                    f"Check `swstudio catalog info {p.def_id}` for Light Beam Forward ({pd.light_forward}) and rotate the light so its lens faces open air.",
                    "orientation",
                ))

        # Single-surface pedestal mount check (parts that ONLY weld on 1 specific face, e.g. searchlight_small_2, wheel_*, radar_advanced_missile, warhead_small)
        if len(pd.surfaces) == 1 and p.def_id not in ("01_block",):
            ms = pd.surfaces[0]
            wp = add(p.pos, apply_rt(p.r, p.t, ms.pos))
            wn = apply_rt(p.r, p.t, ORI_TO_VEC[ms.orientation])
            mount_target = add(wp, wn)
            opp_n = neg(wn)
            supporters = [bp for bp in occ.get(mount_target, []) if bp.body_id == p.body_id and bp.part_id != p.part_id]
            has_welded_face = False
            for sp in supporters:
                if sp.def_id == "microprocessor":
                    has_welded_face = True
                    break
                try:
                    spd = catalog.get(sp.def_id)
                except KeyError:
                    has_welded_face = True
                    break
                for sf in spd.surfaces:
                    swp = add(sp.pos, apply_rt(sp.r, sp.t, sf.pos))
                    swn = apply_rt(sp.r, sp.t, ORI_TO_VEC[sf.orientation])
                    if swp == mount_target and swn == opp_n:
                        has_welded_face = True
                        break
                if has_welded_face:
                    break
            if not supporters or not has_welded_face:
                reason = (
                    f"empty voxel {mount_target}"
                    if not supporters
                    else f"{supporters[0].part_id} ({supporters[0].def_id}) at {mount_target}, which has NO opposing weld surface on that face"
                )
                rep.diagnostics.append(Diagnostic(
                    "ERROR", "PART_MOUNT_UNATTACHED",
                    f"Mounted part {p.part_id} ({p.def_id}) at {p.pos} has its ONLY mounting surface facing {wn} toward {reason} (will detach in Stormworks!).",
                    [p.pos, mount_target],
                    f"Mount {p.part_id} against a solid block face (e.g. 01_block) on body {p.body_id!r} facing {opp_n}.",
                    "orientation",
                ))

    return rep


def _resolve_single_node(part: PlacedPart, catalog: DefinitionCatalog, node_type: int, substr: str) -> Tuple[Optional[Vec3i], Optional[int], str]:
    pd = catalog.get(part.def_id)
    for ln in pd.logic_nodes:
        if ln.node_type == node_type and substr in ln.label.lower():
            wp = add(part.pos, apply_rt(part.r, part.t, ln.pos))
            return wp, ln.mode, ln.label
    return None, None, ""
