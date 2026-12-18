"""Stormworks propulsion & powertrain physics models (60 Hz tick).

Covers:
  1. Solid Rocket Boosters (`solid_rocket_nozzle_*` + stacked fuel/fin segments)
  2. Modular & Legacy Diesel Engines (AFR combustion, RPS/torque, clutch/gearbox, cooling/overheat)
  3. Jet Engines (directed Intake -> Compressor -> Combustion -> Turbine -> Exhaust spool & thrust)
  4. Steam Power (Firebox/Furnace -> Boiler pressure -> Pistons/Turbines -> Condenser vapor lock)
  5. Ground Wheels (RPS traction, steering, braking), Propellers, and Batteries/Alternators
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..definitions import DefinitionCatalog
from ..model import PlacedPart, VehicleModel
from ..orientation import ORI_TO_VEC, Vec3i, add, apply_rt, neg
from .constants import CalibratedParams, RealtimeDebugConstants
from .lua_runtime import CompositeSignal
from .rigid_body import RigidBody6DoF

# Verified Stormworks gearbox ratio XML enum (`gear_ratio_1` / `gear_ratio_2`)
GEARBOX_RATIO_ENUM: Dict[int, float] = {
    0: -1.0,
    1: 1.0,
    2: 1.2,   # 6:5
    3: 1.5,   # 3:2
    4: 1.8,   # 9:5
    5: 2.0,   # 2:1
    6: 2.5,   # 5:2
    7: 3.0,   # 3:1
}


@dataclass
class GearboxStage:
    part_id: str
    ratio_1: float
    ratio_2: float
    arrow_toward_engine: bool  # True = RPS B (+local_y) faces engine -> multiplies RPS


@dataclass
class GeneratorUnit:
    gen_id: str
    def_id: str
    gearboxes: List[GearboxStage] = field(default_factory=list)
    rps: float = 0.0
    output_sw: float = 0.0


@dataclass
class SolidRocketStack:
    nozzle_id: str
    def_id: str
    size: str                      # "small" | "medium" | "large"
    segment_ids: List[str]
    pos_vehicle_m: np.ndarray      # Nozzle position in vehicle meters
    thrust_dir_body: np.ndarray    # Unit thrust direction in body frame (local -Y of nozzle)
    burn_rate: float               # XML burn_rate (0.01..1.0 normal, >1 modded)
    fuel_factor: float             # XML fuel_factor (1.0 default)
    max_fuel_s: float              # Total fuel capacity in unit-seconds at burn_rate=1.0
    fuel_rem_s: float              # Remaining fuel in unit-seconds
    propellant_mass_kg: float      # Initial burnable propellant mass [kg]
    ignited: bool = False
    burnout_time_s: Optional[float] = None
    current_thrust_n: float = 0.0

    @property
    def fuel_fraction(self) -> float:
        return self.fuel_rem_s / self.max_fuel_s if self.max_fuel_s > 1e-9 else 0.0


@dataclass
class DieselEngineUnit:
    engine_id: str
    is_modular: bool
    crank_ids: List[str]
    cylinder_ids: List[str]
    cylinder_count: int
    cylinder_vol_sum: float
    flywheel_count: int
    starter_ids: List[str]
    air_manifold_ids: List[str]
    fuel_manifold_ids: List[str]
    exhaust_manifold_ids: List[str]
    clutch_ids: List[str]
    radiator_ids: List[str]
    supercharger_pumps: List[Tuple[str, str]]  # (part_id, def_id) on air intake path
    has_exhaust: bool
    has_air_supply: bool
    has_fuel_supply: bool
    radiator_count: int
    has_coolant_pump: bool
    driven_wheel_ids: List[str]
    driven_prop_ids: List[str]
    driven_generators: List[GeneratorUnit] = field(default_factory=list)
    intake_pressure_sensor_ids: List[str] = field(default_factory=list)
    gear_ratio: float = 1.0
    rps: float = 0.0
    temp_c: float = 20.0
    fuel_liters: float = 180.0
    afr: float = 13.6
    boost_factor: float = 1.0
    intake_pressure_atm: float = 1.0
    torque_nm: float = 0.0
    on_fire: bool = False


@dataclass
class JetEngineUnit:
    jet_id: str
    compressor_ids: List[str]
    combustion_ids: List[str]
    turbine_ids: List[str]
    exhaust_parts: List[Tuple[str, str, np.ndarray, np.ndarray]]  # (part_id, def_id, pos_m, thrust_dir_body)
    has_fuel_supply: bool
    driven_wheel_ids: List[str]
    driven_prop_ids: List[str]
    driven_generators: List[GeneratorUnit] = field(default_factory=list)
    rps: float = 0.0
    temp_c: float = 20.0
    pressure: float = 0.0
    fuel_liters: float = 400.0
    current_thrust_n: float = 0.0


@dataclass
class SteamUnit:
    steam_id: str
    firebox_ids: List[str]
    firebox_defs: List[str]
    boiler_id: str
    piston_parts: List[Tuple[str, str]]  # (part_id, def_id)
    turbine_ids: List[str]
    condenser_ids: List[str]
    driven_wheel_ids: List[str]
    driven_prop_ids: List[str]
    driven_generators: List[GeneratorUnit] = field(default_factory=list)
    pressure_sensor_ids: List[str] = field(default_factory=list)
    firebox_temp_c: float = 20.0
    boiler_temp_c: float = 20.0
    boiler_pressure_bar: float = 0.0
    water_level: float = 0.85
    condenser_temp_c: float = 20.0
    output_rps: float = 0.0
    output_torque_nm: float = 0.0
    vapor_locked: bool = False


@dataclass
class WheelActuator:
    part_id: str
    def_id: str
    pos_vehicle_m: np.ndarray
    radius_m: float
    axle_dir_body: np.ndarray
    forward_dir_body: np.ndarray
    is_steerable: bool
    rps: float = 0.0


@dataclass
class PropellerActuator:
    part_id: str
    def_id: str
    pos_vehicle_m: np.ndarray
    thrust_dir_body: np.ndarray
    max_force_n: float
    rps: float = 0.0


class PropulsionManager:
    """Auto-discovers and simulates all Stormworks propulsion systems on a vehicle."""

    def __init__(
        self,
        parts: List[PlacedPart],
        catalog: DefinitionCatalog,
        dbg: RealtimeDebugConstants,
        cal: CalibratedParams,
    ):
        self.catalog = catalog
        self.dbg = dbg
        self.cal = cal
        self.part_by_id: Dict[str, PlacedPart] = {p.part_id: p for p in parts}

        self.rockets: List[SolidRocketStack] = []
        self.diesels: List[DieselEngineUnit] = []
        self.jets: List[JetEngineUnit] = []
        self.steams: List[SteamUnit] = []
        self.wheels: Dict[str, WheelActuator] = {}
        self.propellers: Dict[str, PropellerActuator] = {}
        self.generators: Dict[str, GeneratorUnit] = {}
        self.comp_outputs: Dict[Tuple[str, str], CompositeSignal] = {}
        self.battery_charge: float = 1.0
        self.has_battery: bool = any("battery" in p.def_id for p in parts)

        self._discover_systems(parts)

    def _discover_systems(self, parts: List[PlacedPart]) -> None:
        # Build coupling adjacency and pipe adjacency across parts (same exact rules as validator.py)
        coup_cells: Dict[Tuple[Vec3i, Vec3i], List[Tuple[PlacedPart, str, int]]] = defaultdict(list)
        pipe_cells: Dict[Tuple[Vec3i, Vec3i], List[PlacedPart]] = defaultdict(list)
        jet_prev_cells: Dict[Tuple[Vec3i, Vec3i], List[PlacedPart]] = defaultdict(list)
        jet_next_list: List[Tuple[PlacedPart, Vec3i, Vec3i]] = []

        for p in parts:
            if p.def_id == "microprocessor":
                continue
            try:
                pd = self.catalog.get(p.def_id)
            except KeyError:
                continue

            for cp in pd.couplings:
                wp = add(p.pos, apply_rt(p.r, p.t, cp.pos))
                wn = apply_rt(p.r, p.t, ORI_TO_VEC[cp.orientation])
                coup_cells[(wp, wn)].append((p, cp.coupling_type, cp.gender))

            for sf in pd.surfaces:
                if sf.trans_type != 0 or sf.shape == 3:
                    wp = add(p.pos, apply_rt(p.r, p.t, sf.pos))
                    wn = apply_rt(p.r, p.t, ORI_TO_VEC[sf.orientation])
                    if p not in pipe_cells[(wp, wn)]:
                        pipe_cells[(wp, wn)].append(p)
            for ln in pd.logic_nodes:
                if ln.node_type in (2, 3):  # Power (RPS) or Fluid port
                    wp = add(p.pos, apply_rt(p.r, p.t, ln.pos))
                    wn = apply_rt(p.r, p.t, ORI_TO_VEC[ln.orientation])
                    if p not in pipe_cells[(wp, wn)]:
                        pipe_cells[(wp, wn)].append(p)

            for jp in pd.jet_prev:
                wp = add(p.pos, apply_rt(p.r, p.t, jp.pos))
                wn = apply_rt(p.r, p.t, jp.normal)
                jet_prev_cells[(wp, wn)].append(p)
            for jn in pd.jet_next:
                wp = add(p.pos, apply_rt(p.r, p.t, jn.pos))
                wn = apply_rt(p.r, p.t, jn.normal)
                jet_next_list.append((p, wp, wn))

            # Wheels & Propellers
            if pd.part_type == 41 or p.def_id.startswith("wheel_"):
                pos_m = np.array([p.pos[0] * 0.25, p.pos[1] * 0.25, p.pos[2] * 0.25], dtype=np.float64)
                axle = np.array(apply_rt(p.r, p.t, (0, 1, 0)), dtype=np.float64)
                up_v = np.array(apply_rt(p.r, p.t, (0, 0, 1)), dtype=np.float64)
                fwd = np.cross(axle, up_v)
                if np.linalg.norm(fwd) < 0.5:
                    fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                elif fwd[2] < 0:
                    fwd = -fwd
                self.wheels[p.part_id] = WheelActuator(
                    part_id=p.part_id,
                    def_id=p.def_id,
                    pos_vehicle_m=pos_m,
                    radius_m=max(0.25, pd.wheel_radius),
                    axle_dir_body=axle,
                    forward_dir_body=fwd,
                    is_steerable="steerable" in pd.tags,
                )
            elif "propeller" in p.def_id or "ducted_fan" in p.def_id:
                pos_m = np.array([p.pos[0] * 0.25, p.pos[1] * 0.25, p.pos[2] * 0.25], dtype=np.float64)
                # Aircraft propellers push along local +Y
                tdir = np.array(apply_rt(p.r, p.t, (0, 1, 0)), dtype=np.float64)
                max_f = 1800.0 if "small" in p.def_id else (6500.0 if "large" in p.def_id or "huge" in p.def_id else 3500.0)
                self.propellers[p.part_id] = PropellerActuator(p.part_id, p.def_id, pos_m, tdir, max_f)

        coup_adj: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        for (wp, wn), items in coup_cells.items():
            adj_p = add(wp, wn)
            opp = neg(wn)
            for p1, ct1, g1 in items:
                for p2, ct2, g2 in coup_cells.get((adj_p, opp), []):
                    if p1.part_id != p2.part_id and ct1 == ct2 and (g1 == 0 or g2 == 0 or g1 != g2):
                        coup_adj[ct1][p1.part_id].add(p2.part_id)
                        coup_adj[ct1][p2.part_id].add(p1.part_id)

        pipe_adj: Dict[str, Set[str]] = defaultdict(set)
        pipe_edge_dir: Dict[Tuple[str, str], Vec3i] = {}
        for (wp, wn), items in pipe_cells.items():
            adj_p = add(wp, wn)
            opp = neg(wn)
            for p1 in items:
                for p2 in pipe_cells.get((adj_p, opp), []):
                    if p1.part_id != p2.part_id:
                        pipe_adj[p1.part_id].add(p2.part_id)
                        pipe_adj[p2.part_id].add(p1.part_id)
                        pipe_edge_dir[(p1.part_id, p2.part_id)] = wn
                        pipe_edge_dir[(p2.part_id, p1.part_id)] = opp

        def pipe_reach(start_id: str) -> Set[str]:
            vis = {start_id}
            q = deque([start_id])
            out: Set[str] = set()
            while q:
                c = q.popleft()
                for nb in pipe_adj.get(c, ()):
                    if nb in vis:
                        continue
                    vis.add(nb)
                    out.add(nb)
                    nd = self.part_by_id[nb].def_id
                    if nd.startswith("trans_") or any(k in nd for k in ("valve", "pump", "turbocharger", "filter", "gearbox", "clutch", "radiator", "catalytic", "boiler", "condenser", "piston", "turbine")):
                        q.append(nb)
            return out

        def trace_generators(start_id: str) -> List[GeneratorUnit]:
            """Trace power shafts from clutch/engine to any generator, recording inline gearboxes & orientation."""
            vis = {start_id}
            q: deque[Tuple[str, List[GearboxStage]]] = deque([(start_id, [])])
            found: List[GeneratorUnit] = []
            while q:
                c, gbs = q.popleft()
                for nb in pipe_adj.get(c, ()):
                    if nb in vis:
                        continue
                    vis.add(nb)
                    nb_p = self.part_by_id[nb]
                    nd = nb_p.def_id
                    if nd in ("generator_small", "generator_medium", "generator_large"):
                        gu = self.generators.get(nb)
                        if gu is None:
                            gu = GeneratorUnit(gen_id=nb, def_id=nd, gearboxes=list(gbs))
                            self.generators[nb] = gu
                        found.append(gu)
                        continue
                    next_gbs = list(gbs)
                    if "gearbox" in nd:
                        r1_idx = int(float(nb_p.props.get("gear_ratio_1", 1)))
                        r2_idx = int(float(nb_p.props.get("gear_ratio_2", 1)))
                        r1 = GEARBOX_RATIO_ENUM.get(r1_idx, 1.0)
                        r2 = GEARBOX_RATIO_ENUM.get(r2_idx, 1.0)
                        # Entry face normal on gearbox is opposite the edge vector leaving `c`
                        wn_c_to_nb = pipe_edge_dir.get((c, nb), (0, 0, 0))
                        entry_n = neg(wn_c_to_nb)
                        # On Stormworks gearboxes, RPS B is local +Y (arrow pointing toward engine = overdrive!)
                        gb_rps_b = apply_rt(nb_p.r, nb_p.t, (0, 1, 0))
                        arrow_toward_eng = (entry_n == gb_rps_b)
                        next_gbs.append(GearboxStage(nb, r1, r2, arrow_toward_eng))
                    if nd.startswith("trans_") or any(k in nd for k in ("gearbox", "clutch", "valve")):
                        q.append((nb, next_gbs))
            return found

        # 1. Discover Solid Rocket Boosters
        for p in parts:
            if not p.def_id.startswith("solid_rocket_nozzle_"):
                continue
            sz = "medium" if "medium" in p.def_id else ("large" if "large" in p.def_id else "small")
            ctype = f"rocket_{sz}"
            # Trace stacked rocket segments from nozzle
            vis = {p.part_id}
            q = deque([p.part_id])
            segs: List[str] = []
            while q:
                cur = q.popleft()
                for nb in coup_adj[ctype].get(cur, ()):
                    if nb not in vis:
                        vis.add(nb)
                        segs.append(nb)
                        q.append(nb)
            burn_rate = max(0.01, float(p.props.get("burn_rate", 1.0)))
            fuel_factor = max(0.05, float(p.props.get("fuel_factor", 1.0)))
            base_s = self.cal.rocket_nozzle_fuel_s.get(sz, 1.5)
            seg_s = self.cal.rocket_segment_fuel_s.get(sz, 2.5)
            max_fuel = (base_s + len(segs) * seg_s) * fuel_factor
            prop_kg = (0.4 + len(segs)) * self.cal.rocket_segment_propellant_kg.get(sz, 2.5) * min(fuel_factor, 2.0)
            # Exhaust exits local +Y -> thrust pushes along local -Y!
            tdir = np.array(apply_rt(p.r, p.t, (0, -1, 0)), dtype=np.float64)
            pos_m = np.array([p.pos[0] * 0.25, p.pos[1] * 0.25, p.pos[2] * 0.25], dtype=np.float64)
            self.rockets.append(SolidRocketStack(
                nozzle_id=p.part_id,
                def_id=p.def_id,
                size=sz,
                segment_ids=segs,
                pos_vehicle_m=pos_m,
                thrust_dir_body=tdir,
                burn_rate=burn_rate,
                fuel_factor=fuel_factor,
                max_fuel_s=max_fuel,
                fuel_rem_s=max_fuel,
                propellant_mass_kg=prop_kg,
            ))

        # 2. Discover Modular Engines & Legacy Diesel Engines
        crank_adj: Dict[str, Set[str]] = defaultdict(set)
        for ct in ("crankshaft", "crankshaft_3", "crankshaft_5"):
            for u, nbs in coup_adj[ct].items():
                crank_adj[u].update(nbs)

        vis_crank: Set[str] = set()
        eng_n = 0
        for p in parts:
            if p.part_id in vis_crank:
                continue
            if not any(k in p.def_id for k in ("modular_engine_crankshaft", "modular_engine_clutch", "modular_engine_drive_belt")):
                continue
            dq = deque([p.part_id])
            cl = {p.part_id}
            vis_crank.add(p.part_id)
            while dq:
                cur = dq.popleft()
                for nb in crank_adj.get(cur, ()):
                    if nb not in vis_crank:
                        vis_crank.add(nb)
                        cl.add(nb)
                        dq.append(nb)

            cyls: List[PlacedPart] = []
            for cid_t in ("cylinder", "cylinder_3", "cylinder_5"):
                for m_id in cl:
                    for nb_id in coup_adj[cid_t].get(m_id, ()):
                        nb_p = self.part_by_id[nb_id]
                        if ("cylinder" in nb_p.def_id or "piston" in nb_p.def_id) and nb_p not in cyls:
                            cyls.append(nb_p)
            if not cyls:
                continue

            # Trace manifolds from cylinders
            m_vis: Set[str] = {c.part_id for c in cyls}
            mq = deque(m_vis)
            while mq:
                c = mq.popleft()
                for nb in coup_adj["manifold"].get(c, ()):
                    if nb not in m_vis:
                        m_vis.add(nb)
                        mq.append(nb)

            air_ids = [mid for mid in m_vis if self.part_by_id[mid].def_id in ("modular_engine_air_manifold", "modular_engine_air_ram")]
            fuel_ids = [mid for mid in m_vis if self.part_by_id[mid].def_id == "modular_engine_intake_manifold"]
            exh_ids = [mid for mid in m_vis if "exhaust_manifold" in self.part_by_id[mid].def_id]
            cool_ids = [mid for mid in m_vis if self.part_by_id[mid].def_id == "modular_engine_coolant_manifold"]

            belt_ids: List[str] = []
            for m_id in cl:
                belt_ids.extend(coup_adj["belt"].get(m_id, ()))
            starters = [bid for bid in belt_ids if self.part_by_id[bid].def_id == "modular_engine_starter"]
            alternators = [bid for bid in belt_ids if self.part_by_id[bid].def_id == "modular_engine_alternator"]
            clutches = [mid for mid in cl if "clutch" in self.part_by_id[mid].def_id]
            flywheels = [mid for mid in cl if "flywheel" in self.part_by_id[mid].def_id]

            has_fuel = any(any("tank" in self.part_by_id[r].def_id or "water_inlet" in self.part_by_id[r].def_id for r in pipe_reach(fid)) for fid in fuel_ids)
            sc_pumps: List[Tuple[str, str]] = []
            seen_sc: Set[str] = set()
            air_psensors: Set[str] = set()
            has_air = False
            for aid in air_ids:
                if self.part_by_id[aid].def_id == "modular_engine_air_ram":
                    has_air = True
                for r in pipe_reach(aid):
                    rd = self.part_by_id[r].def_id
                    if any(k in rd for k in ("air_filter", "fluid_port", "water_inlet", "water_outlet")):
                        has_air = True
                    if rd == "fluid_pressure":
                        air_psensors.add(r)
                    if r not in seen_sc and any(k in rd for k in ("modular_engine_fluid_pump", "water_pump", "turbocharger")):
                        seen_sc.add(r)
                        sc_pumps.append((r, rd))
            has_exh = any(any(k in self.part_by_id[r].def_id for r in pipe_reach(eid) for k in ("exhaust", "fluid_port", "water_inlet", "water_outlet", "catalytic")) for eid in exh_ids)

            rads: Set[str] = set()
            has_cpump = False
            for clid in cool_ids:
                for r in pipe_reach(clid):
                    if "radiator" in self.part_by_id[r].def_id or "heat_sink" in self.part_by_id[r].def_id:
                        rads.add(r)
                    if "pump" in self.part_by_id[r].def_id:
                        has_cpump = True

            dw: Set[str] = set()
            dp: Set[str] = set()
            dgens: List[GeneratorUnit] = []
            seen_g: Set[str] = set()
            for cl_id in clutches:
                for r in pipe_reach(cl_id):
                    if r in self.wheels:
                        dw.add(r)
                    if r in self.propellers:
                        dp.add(r)
                for gu in trace_generators(cl_id):
                    if gu.gen_id not in seen_g:
                        seen_g.add(gu.gen_id)
                        dgens.append(gu)
            for alt_id in alternators:
                gu = GeneratorUnit(gen_id=alt_id, def_id="modular_engine_alternator")
                self.generators[alt_id] = gu
                dgens.append(gu)

            cyl_vol_sum = 0.0
            for cy in cyls:
                if "3x3" in cy.def_id:
                    cyl_vol_sum += 27.0
                elif "5x5" in cy.def_id:
                    cyl_vol_sum += 125.0
                else:
                    cyl_vol_sum += 1.0

            eng_n += 1
            self.diesels.append(DieselEngineUnit(
                engine_id=f"mod_eng_{eng_n}",
                is_modular=True,
                crank_ids=sorted(cl),
                cylinder_ids=[c.part_id for c in cyls],
                cylinder_count=len(cyls),
                cylinder_vol_sum=cyl_vol_sum,
                flywheel_count=len(flywheels),
                starter_ids=starters,
                air_manifold_ids=air_ids,
                fuel_manifold_ids=fuel_ids,
                exhaust_manifold_ids=exh_ids,
                clutch_ids=clutches,
                radiator_ids=sorted(rads),
                supercharger_pumps=sc_pumps,
                has_exhaust=has_exh,
                has_air_supply=has_air,
                has_fuel_supply=has_fuel,
                radiator_count=len(rads),
                has_coolant_pump=has_cpump,
                driven_wheel_ids=sorted(dw),
                driven_prop_ids=sorted(dp),
                driven_generators=dgens,
                intake_pressure_sensor_ids=sorted(air_psensors),
            ))

        # Legacy Diesel Engines (engine_small, engine_medium, engine_large)
        for p in parts:
            if p.def_id in ("engine_small", "engine_medium", "engine_large"):
                reached = pipe_reach(p.part_id)
                has_fuel = any("tank" in self.part_by_id[r].def_id or "water_inlet" in self.part_by_id[r].def_id for r in reached)
                has_air = any(k in self.part_by_id[r].def_id for r in reached for k in ("air_filter", "fluid_port", "water_inlet", "water_outlet"))
                has_exh = any(k in self.part_by_id[r].def_id for r in reached for k in ("exhaust", "fluid_port", "water_inlet", "water_outlet", "catalytic"))
                rads = [r for r in reached if "radiator" in self.part_by_id[r].def_id or "heat_sink" in self.part_by_id[r].def_id]
                dw = [r for r in reached if r in self.wheels]
                dp = [r for r in reached if r in self.propellers]
                dgens = trace_generators(p.part_id)
                self.diesels.append(DieselEngineUnit(
                    engine_id=p.part_id,
                    is_modular=False,
                    crank_ids=[p.part_id],
                    cylinder_ids=[],
                    cylinder_count=1,
                    cylinder_vol_sum=4.0 if "small" in p.def_id else (16.0 if "medium" in p.def_id else 50.0),
                    flywheel_count=0,
                    starter_ids=[p.part_id],
                    air_manifold_ids=[p.part_id],
                    fuel_manifold_ids=[p.part_id],
                    exhaust_manifold_ids=[p.part_id],
                    clutch_ids=[p.part_id],
                    radiator_ids=rads,
                    supercharger_pumps=[],
                    has_exhaust=has_exh or True,
                    has_air_supply=has_air or True,
                    has_fuel_supply=has_fuel,
                    radiator_count=len(rads),
                    has_coolant_pump=len(rads) > 0,
                    driven_wheel_ids=dw,
                    driven_prop_ids=dp,
                    driven_generators=dgens,
                ))

        # 3. Discover Jet Engines (directed jet_next -> jet_prev graph)
        jet_undir: Dict[str, Set[str]] = defaultdict(set)
        jet_nodes: Set[str] = set()
        for p, wp, wn in jet_next_list:
            jet_nodes.add(p.part_id)
            adj_p = add(wp, wn)
            opp = neg(wn)
            for nb in jet_prev_cells.get((adj_p, opp), []):
                if nb.part_id != p.part_id:
                    jet_undir[p.part_id].add(nb.part_id)
                    jet_undir[nb.part_id].add(p.part_id)
                    jet_nodes.add(nb.part_id)

        vis_j: Set[str] = set()
        j_n = 0
        for jid in sorted(jet_nodes):
            if jid in vis_j:
                continue
            dq = deque([jid])
            cl = {jid}
            vis_j.add(jid)
            while dq:
                c = dq.popleft()
                for nb in jet_undir.get(c, ()):
                    if nb not in vis_j:
                        vis_j.add(nb)
                        cl.add(nb)
                        dq.append(nb)
            comps = [m for m in cl if "compressor" in self.part_by_id[m].def_id]
            combs = [m for m in cl if "combustion" in self.part_by_id[m].def_id]
            turbs = [m for m in cl if "turbine" in self.part_by_id[m].def_id]
            intakes = [m for m in cl if "intake" in self.part_by_id[m].def_id]
            if not (intakes and comps and combs and turbs):
                continue
            exhs = []
            for m in cl:
                mp = self.part_by_id[m]
                if "exhaust" in mp.def_id:
                    pos_m = np.array([mp.pos[0] * 0.25, mp.pos[1] * 0.25, mp.pos[2] * 0.25], dtype=np.float64)
                    # Jet exhaust jet leaves +local_y -> thrust pushes along -local_y
                    tdir = np.array(apply_rt(mp.r, mp.t, (0, -1, 0)), dtype=np.float64)
                    exhs.append((m, mp.def_id, pos_m, tdir))
            has_fuel = any(any("tank" in self.part_by_id[r].def_id or "water_inlet" in self.part_by_id[r].def_id for r in pipe_reach(cb)) for cb in combs)
            dw_j: Set[str] = set()
            dp_j: Set[str] = set()
            dg_j: List[GeneratorUnit] = []
            seen_jg: Set[str] = set()
            for tb in turbs:
                for r in pipe_reach(tb):
                    if r in self.wheels:
                        dw_j.add(r)
                    if r in self.propellers:
                        dp_j.add(r)
                for gu in trace_generators(tb):
                    if gu.gen_id not in seen_jg:
                        seen_jg.add(gu.gen_id)
                        dg_j.append(gu)
            j_n += 1
            self.jets.append(JetEngineUnit(
                jet_id=f"jet_{j_n}",
                compressor_ids=comps,
                combustion_ids=combs,
                turbine_ids=turbs,
                exhaust_parts=exhs,
                has_fuel_supply=has_fuel,
                driven_wheel_ids=sorted(dw_j),
                driven_prop_ids=sorted(dp_j),
                driven_generators=dg_j,
            ))

        # 4. Discover Steam Systems (Boiler + Firebox/Furnace + Pistons/Turbines + Condenser)
        for p in parts:
            if p.def_id != "steam_boiler":
                continue
            reached = pipe_reach(p.part_id)
            fboxes = [r for r in reached if any(k in self.part_by_id[r].def_id for k in ("firebox", "furnace"))]
            pistons = [(r, self.part_by_id[r].def_id) for r in reached if self.part_by_id[r].def_id.startswith("steam_piston")]
            turbs = [r for r in reached if self.part_by_id[r].def_id == "steam_turbine"]
            conds = [r for r in reached if self.part_by_id[r].def_id == "steam_condenser"]
            psensors = [r for r in reached if self.part_by_id[r].def_id == "fluid_pressure"]
            dw_s: Set[str] = set()
            dp_s: Set[str] = set()
            dg_s: List[GeneratorUnit] = []
            seen_sg: Set[str] = set()
            for pid, _ in pistons:
                for r in pipe_reach(pid):
                    if r in self.wheels:
                        dw_s.add(r)
                    if r in self.propellers:
                        dp_s.add(r)
                for gu in trace_generators(pid):
                    if gu.gen_id not in seen_sg:
                        seen_sg.add(gu.gen_id)
                        dg_s.append(gu)
            for tid in turbs:
                for r in pipe_reach(tid):
                    if r in self.wheels:
                        dw_s.add(r)
                    if r in self.propellers:
                        dp_s.add(r)
                for gu in trace_generators(tid):
                    if gu.gen_id not in seen_sg:
                        seen_sg.add(gu.gen_id)
                        dg_s.append(gu)
            self.steams.append(SteamUnit(
                steam_id=p.part_id,
                firebox_ids=fboxes,
                firebox_defs=[self.part_by_id[f].def_id for f in fboxes],
                boiler_id=p.part_id,
                piston_parts=pistons,
                turbine_ids=turbs,
                condenser_ids=conds,
                driven_wheel_ids=sorted(dw_s),
                driven_prop_ids=sorted(dp_s),
                driven_generators=dg_s,
                pressure_sensor_ids=sorted(psensors),
            ))

    def step(
        self,
        body: RigidBody6DoF,
        dt: float,
        sim_time_s: float,
        part_bool_in: Dict[Tuple[str, str], bool],
        part_num_in: Dict[Tuple[str, str], float],
    ) -> Tuple[Dict[Tuple[str, str], float], Dict[str, float]]:
        """Advance all propulsion states by 1 tick (dt=1/60s), apply forces/torques, return sensor outputs & telemetry."""
        num_outputs: Dict[Tuple[str, str], float] = {}
        self.comp_outputs.clear()
        cal = self.cal
        total_thrust_n = 0.0
        total_mass_loss_kg = 0.0

        # Reset wheel, propeller & generator accumulators
        for w in self.wheels.values():
            w.rps = 0.0
        for pr in self.propellers.values():
            pr.rps = 0.0
        for gu in self.generators.values():
            gu.rps = 0.0
            gu.output_sw = 0.0

        # --- 1. Solid Rocket Boosters ---
        for rk in self.rockets:
            trig = part_bool_in.get((rk.nozzle_id, "trigger"), False)
            if trig and not rk.ignited and rk.fuel_rem_s > 0.0:
                rk.ignited = True
            if rk.ignited and rk.fuel_rem_s > 0.0:
                burn_step = rk.burn_rate * dt
                frac_burn = min(1.0, rk.fuel_rem_s / max(burn_step, 1e-9))
                rk.fuel_rem_s = max(0.0, rk.fuel_rem_s - burn_step)
                base_thrust = cal.rocket_thrust_n.get(rk.size, 3400.0)
                rk.current_thrust_n = base_thrust * rk.burn_rate * frac_burn
                r_rel = rk.pos_vehicle_m - body.mass_props.com_m
                body.apply_force_body(rk.thrust_dir_body * rk.current_thrust_n, r_rel)
                total_thrust_n += rk.current_thrust_n
                if rk.fuel_rem_s <= 0.0 and rk.burnout_time_s is None:
                    rk.burnout_time_s = sim_time_s
            else:
                rk.current_thrust_n = 0.0

            burned_frac = 1.0 - rk.fuel_fraction
            total_mass_loss_kg += burned_frac * rk.propellant_mass_kg
            num_outputs[(rk.nozzle_id, "fuel_remaining")] = rk.fuel_fraction

        # Update dynamic vehicle mass when solid propellant burns (keep safe floor > 20% dry mass)
        if self.rockets:
            if not hasattr(body, "_initial_mass_kg"):
                body._initial_mass_kg = body.mass_props.total_mass  # type: ignore[attr-defined]
            init_m = float(getattr(body, "_initial_mass_kg"))
            body.mass_props.total_mass = max(init_m * 0.25, init_m - total_mass_loss_kg)

        # --- 2. Modular & Legacy Diesel Engines (with Superchargers, Gearboxes & Generators) ---
        for eng in self.diesels:
            if eng.is_modular:
                air_th = max((part_num_in.get((aid, "throttle"), 0.0) for aid in eng.air_manifold_ids), default=0.0)
                fuel_th = max((part_num_in.get((fid, "throttle"), 0.0) for fid in eng.fuel_manifold_ids), default=0.0)
                starter_on = any(part_bool_in.get((sid, "starter"), False) for sid in eng.starter_ids)
                clutch_p = max((part_num_in.get((cid, "clutch_pressure"), 0.0) for cid in eng.clutch_ids), default=0.0)
            else:
                th = max(0.0, part_num_in.get((eng.engine_id, "throttle"), 0.0))
                air_th = th
                fuel_th = 0.5 * th
                starter_on = part_bool_in.get((eng.engine_id, "starter"), False)
                clutch_p = 1.0 if th > 0.02 else 0.0

            air_th = float(np.clip(air_th, 0.0, 1.0))
            fuel_th = float(np.clip(fuel_th, 0.0, 1.0))
            clutch_p = float(np.clip(clutch_p, 0.0, 1.0))

            # Supercharger intake pressure boost (belt-driven modular_engine_fluid_pump / electric pumps / impellers)
            boost = 1.0
            target_p_atm = 1.0
            tau_sc_drag = 0.0
            for pid, pdef in eng.supercharger_pumps:
                if pdef == "modular_engine_fluid_pump":
                    sc_cl = float(np.clip(part_num_in.get((pid, "clutch_pressure"), 0.0), 0.0, 1.0))
                    if sc_cl > 0.01:
                        # 1:1 belt impeller boost builds with RPS up to ~8 RPS sweet spot (~2.34x NA air flow, ~15-20 atm flow-limited)
                        rps_frac = min(1.0, eng.rps / 8.0)
                        boost = max(boost, 1.0 + (cal.mod_belt_pump_max_boost - 1.0) * sc_cl * rps_frac)
                        target_p_atm = max(target_p_atm, 1.0 + 17.0 * sc_cl * rps_frac)
                        tau_sc_drag += cal.mod_belt_pump_drag * sc_cl * eng.rps
                elif pdef == "water_pump_large":
                    if part_bool_in.get((pid, "on_off"), False) and self.battery_charge > 0.01:
                        boost = max(boost, cal.mod_large_pump_boost)
                        target_p_atm = max(target_p_atm, 60.0)
                elif pdef == "water_pump":
                    if part_bool_in.get((pid, "on_off"), False) and self.battery_charge > 0.01:
                        boost = max(boost, cal.mod_small_pump_boost)
                        target_p_atm = max(target_p_atm, 10.0)
                elif "turbocharger" in pdef:
                    # Mechanical impeller pump (driven via clutch/gearbox): zero drag while disengaged,
                    # scales with RPS up toward Stormworks' 60 atm cap when overdriven (2:1 / 3:1)
                    imp_rps = eng.rps * clutch_p
                    rps_frac = min(1.0, imp_rps / 10.0)
                    boost = max(boost, 1.0 + 1.45 * rps_frac)
                    target_p_atm = max(target_p_atm, 1.0 + 55.0 * rps_frac)
                    tau_sc_drag += 0.016 * clutch_p * eng.rps
            eng.boost_factor = boost
            eng.intake_pressure_atm += (target_p_atm - eng.intake_pressure_atm) * min(1.0, 4.0 * dt)
            for psid in eng.intake_pressure_sensor_ids:
                num_outputs[(psid, "pressure")] = eng.intake_pressure_atm

            n_air = max(1, len(eng.air_manifold_ids))
            n_fuel = max(1, len(eng.fuel_manifold_ids))
            air_flow = air_th * n_air * boost
            # In Stormworks, 1x modular_engine_intake_manifold supplies enough fuel flow for small/medium
            # supercharged engines (e.g. ~0.85 throttle at 60 atm on 3-12 cyl 1x1), while NA (boost=1.0)
            # remains exact 0.50 fuel throttle for AFR=13.6.
            fuel_man_scale = (1.0 + 0.32 * max(0.0, boost - 1.0)) if n_fuel == 1 else float(n_fuel)
            fuel_flow = fuel_th * fuel_man_scale
            target_afr = cal.mod_optimal_afr_0c + float(np.clip(0.004 * eng.temp_c, 0.0, 0.4))

            # Publish authentic Stormworks Cylinder Composite Data (ch1=Air, ch2=Fuel, ch3=Temp C)
            if eng.is_modular and eng.cylinder_ids:
                rps_flow = max(0.15, eng.rps)
                ch1_air = 0.004 * air_flow * rps_flow if eng.has_air_supply else 0.0
                ch2_fuel = (0.004 / 6.8) * fuel_flow * rps_flow if (eng.has_fuel_supply and eng.fuel_liters > 0.0) else 0.0
                cs_cyl = CompositeSignal(nums={1: ch1_air, 2: ch2_fuel, 3: eng.temp_c})
                for cid in eng.cylinder_ids:
                    self.comp_outputs[(cid, "composite_data")] = cs_cyl

            # Combustion torque [SW_mech / RPS]
            tau_comb = 0.0
            can_fire = (
                eng.has_fuel_supply and eng.has_air_supply and eng.has_exhaust
                and eng.fuel_liters > 0.0 and not eng.on_fire
                and eng.rps >= 1.8 and air_flow > 0.01 and fuel_flow > 0.005
            )
            if can_fire:
                eng.afr = 6.8 * air_flow / max(fuel_flow, 1e-5)
                eff = math.exp(-0.5 * ((eng.afr - target_afr) / cal.mod_afr_bandwidth) ** 2)
                if eng.afr < 4.5 or eng.afr > 26.0:
                    eff = 0.0
                # Mild volumetric efficiency taper past 14 RPS
                vol_eff = 1.0 / (1.0 + max(0.0, eng.rps - 14.0) * 0.016)
                # Actual burned charge normalized to 1 NA cylinder charge (=1.0)
                max_burn = min(boost, 3.5)
                burn_scale = min(max_burn, air_flow / n_air, (fuel_flow / n_air) * (target_afr / 6.8))
                # Exhaust manifold backpressure clearance factor (1x 1x1 exhaust clears ~10 cyl-burn units cleanly)
                n_exh = max(1, len(eng.exhaust_manifold_ids))
                exh_cap = min(1.0, (n_exh * 10.0) / max(1.0, eng.cylinder_vol_sum * max(1.0, burn_scale)))
                if eng.is_modular:
                    base_t = eng.cylinder_vol_sum * cal.mod_cyl_torque_1x1
                else:
                    base_t = cal.legacy_engine_torque.get(self.part_by_id[eng.engine_id].def_id, 3.4)
                tau_comb = base_t * burn_scale * eff * vol_eff * exh_cap
                eng.fuel_liters = max(0.0, eng.fuel_liters - fuel_flow * eng.cylinder_vol_sum * 0.006 * max(1.0, eng.rps / 10.0) * dt)
                # Thermal gain scales with burned combustion power per cylinder
                power_per_cyl = (tau_comb * max(1.0, eng.rps)) / max(1.0, eng.cylinder_vol_sum)
                eng.temp_c += power_per_cyl * cal.mod_heat_per_power * dt
            else:
                eng.afr = 0.0

            # Cooling (ambient + connected radiator loop; electric radiator fan boosts dissipation)
            rad_eff_sum = 0.0
            for rid in eng.radiator_ids:
                rdef = self.part_by_id[rid].def_id
                fan_on = part_bool_in.get((rid, "fan_on_off"), False) if "electric" in rdef else False
                size_mult = 2.2 if "_5" in rdef else 1.0
                rad_eff_sum += size_mult * (1.85 if fan_on else 1.0)
            if eng.radiator_count > 0 and rad_eff_sum == 0.0:
                rad_eff_sum = float(eng.radiator_count)
            cool_k = 0.008 + rad_eff_sum * (cal.mod_radiator_cooling if eng.has_coolant_pump else cal.mod_radiator_cooling * 0.25)
            eng.temp_c -= (eng.temp_c - 20.0) * cool_k * dt
            if eng.temp_c >= cal.mod_overheat_temp_c:
                eng.on_fire = True

            # Starter torque (requires battery charge)
            starter_scale = max(1.0, eng.cylinder_vol_sum * 0.25)
            tau_start = (cal.mod_starter_torque * starter_scale if (starter_on and self.battery_charge > 0.01) else 0.0)
            if starter_on:
                self.battery_charge = max(0.0, self.battery_charge - 0.002 * dt)

            # Internal friction + belt supercharger drag + drivetrain & generator loads
            tau_fric = eng.cylinder_vol_sum * (cal.mod_friction_linear * eng.rps + cal.mod_friction_quad * (eng.rps ** 2))
            wheel_prop_load = clutch_p * (len(eng.driven_wheel_ids) * 0.006 + len(eng.driven_prop_ids) * 0.09)
            tau_load = wheel_prop_load * eng.rps * (1.0 + 0.04 * eng.rps) + tau_sc_drag

            # Generator loads reflected through inline gearboxes (exact SW = GC * gen_rps^2)
            # Modular engine clutch exhibits ~0.906 loaded RPS ratio in Stormworks (0.24107 * 0.906^2 = 0.1979)
            clutch_slip = cal.mod_clutch_rps_ratio if eng.is_modular else 1.0
            for gu in eng.driven_generators:
                is_alt = (gu.def_id == "modular_engine_alternator")
                cl_eff = 1.0 if is_alt else clutch_p
                slip_eff = 1.0 if is_alt else clutch_slip
                ratio = 1.0
                gb_eff = 1.0
                for gb in gu.gearboxes:
                    sw = part_bool_in.get((gb.part_id, "gear_switch"), False)
                    r_val = gb.ratio_2 if sw else gb.ratio_1
                    if gb.arrow_toward_engine:
                        ratio *= r_val
                    else:
                        ratio /= (r_val if abs(r_val) > 1e-6 else 1.0)
                    gb_eff *= cal.gearbox_efficiency
                gen_rps = abs(eng.rps * cl_eff * slip_eff * ratio)
                gc = cal.generator_gc.get(gu.def_id, 0.00642)
                g_eff = cal.generator_eff.get(gu.def_id, 0.75)
                gu.rps = gen_rps
                gu.output_sw = gc * (gen_rps ** 2)
                tau_load += (gc / max(0.1, g_eff * gb_eff)) * ((ratio * slip_eff) ** 2) * (cl_eff ** 2) * eng.rps
                num_outputs[(gu.gen_id, "output")] = gu.output_sw
                self.battery_charge = min(1.0, self.battery_charge + gu.output_sw * 0.0001 * dt)

            I_crank = max(0.35, 0.14 * eng.cylinder_vol_sum + 0.75 * eng.flywheel_count)
            drps = (tau_comb + tau_start - tau_fric - tau_load) / I_crank
            eng.rps = float(np.clip(eng.rps + drps * dt, 0.0, 60.0))
            eng.torque_nm = max(0.0, tau_comb)

            # Output RPS to crank nodes and connected loads
            for cid in eng.crank_ids:
                num_outputs[(cid, "rps")] = eng.rps
            out_rps = eng.rps * clutch_p * eng.gear_ratio
            for wid in eng.driven_wheel_ids:
                if wid in self.wheels:
                    self.wheels[wid].rps = max(self.wheels[wid].rps, out_rps)
            for pid in eng.driven_prop_ids:
                if pid in self.propellers:
                    self.propellers[pid].rps = max(self.propellers[pid].rps, out_rps)

        # --- 3. Jet Engines ---
        for jet in self.jets:
            starter_on = any(part_bool_in.get((cid, "compressor"), False) for cid in jet.compressor_ids)
            th = max((part_num_in.get((cb, "throttle"), 0.0) for cb in jet.combustion_ids), default=0.0)
            th = float(np.clip(th, 0.0, 1.0))

            target_rps = 0.0
            if starter_on and self.battery_charge > 0.01:
                target_rps = max(target_rps, cal.jet_starter_rps)
                self.battery_charge = max(0.0, self.battery_charge - 0.005 * dt)

            # Generator load slows jet spool slightly when heavily loaded
            jet_gen_drag = 0.0
            for gu in jet.driven_generators:
                ratio, gb_eff = 1.0, 1.0
                for gb in gu.gearboxes:
                    sw = part_bool_in.get((gb.part_id, "gear_switch"), False)
                    r_val = gb.ratio_2 if sw else gb.ratio_1
                    ratio = ratio * r_val if gb.arrow_toward_engine else ratio / (r_val if abs(r_val) > 1e-6 else 1.0)
                    gb_eff *= cal.gearbox_efficiency
                gc = cal.generator_gc.get(gu.def_id, 0.00642)
                g_eff = cal.generator_eff.get(gu.def_id, 0.75)
                jet_gen_drag += (gc / max(0.1, g_eff * gb_eff)) * (ratio ** 2)

            lit = jet.has_fuel_supply and jet.fuel_liters > 0.0 and jet.rps >= 0.45 and th > 0.01
            # Calibrated Stormworks exponential jet spool dynamics:
            #   Electric compressor builds up cleanly (~0.11 RPS/s to ~1.25 RPS -> lights @ ~4-6s), then
            #   combustion accelerates exponentially (doubling ~every 2.7s @ 95% thr) against turbine/gen load.
            drps_jet = 0.0
            if starter_on and self.battery_charge > 0.01 and jet.rps < cal.jet_starter_rps:
                # Unloaded aircraft jet spools to light-off in ~1.2s; Medium-Gen-loaded jet takes ~4-5s
                starter_k = 0.55 / (1.0 + jet_gen_drag * 8.0)
                drps_jet += starter_k * (cal.jet_starter_rps - jet.rps)
            if lit:
                # Calibrated steady-state RPS vs throttle under Medium Generator load (~48% thr -> 20 RPS)
                load_atten = 1.0 / (1.0 + jet_gen_drag * 9.5)
                eq_rps = th * cal.jet_max_rps * load_atten
                # Exponential growth factor matching real Stormworks jet curve (0.6 -> 20 RPS in ~13s)
                spool_gain = cal.jet_spool_accel * (0.45 + min(jet.rps, 12.0) * 0.25)
                drps_jet += (eq_rps - jet.rps) * spool_gain * (0.35 if jet_gen_drag > 0.01 else 0.75)
                jet.fuel_liters = max(0.0, jet.fuel_liters - cal.jet_fuel_burn_per_rps * jet.rps * len(jet.combustion_ids) * dt)
            elif not starter_on and jet.rps > 0.0:
                drps_jet -= jet.rps * (0.18 + jet_gen_drag * 0.5)

            jet.rps = float(np.clip(jet.rps + drps_jet * dt, 0.0, cal.jet_max_rps))
            jet.pressure = jet.rps * cal.jet_pressure_per_rps
            jet.temp_c += ((20.0 + jet.rps * 3.8) - jet.temp_c) * 0.4 * dt

            jet_thrust_sum = 0.0
            for eid, edef, pos_m, tdir in jet.exhaust_parts:
                spoiler = float(np.clip(part_num_in.get((eid, "thrust_spoiler"), 0.0), 0.0, 1.0))
                k_thr = cal.jet_thrust_per_rps_n.get(edef, 500.0)
                f_n = k_thr * jet.rps * (1.0 - spoiler)
                if f_n > 0.0:
                    r_rel = pos_m - body.mass_props.com_m
                    body.apply_force_body(tdir * f_n, r_rel)
                    jet_thrust_sum += f_n
                    total_thrust_n += f_n
            jet.current_thrust_n = jet_thrust_sum

            # Update jet-driven generators (exact SW = GC * gen_rps^2)
            for gu in jet.driven_generators:
                ratio = 1.0
                for gb in gu.gearboxes:
                    sw = part_bool_in.get((gb.part_id, "gear_switch"), False)
                    r_val = gb.ratio_2 if sw else gb.ratio_1
                    ratio = ratio * r_val if gb.arrow_toward_engine else ratio / (r_val if abs(r_val) > 1e-6 else 1.0)
                gen_rps = abs(jet.rps * ratio)
                gc = cal.generator_gc.get(gu.def_id, 0.00642)
                gu.rps = gen_rps
                gu.output_sw = gc * (gen_rps ** 2)
                num_outputs[(gu.gen_id, "output")] = gu.output_sw
                self.battery_charge = min(1.0, self.battery_charge + gu.output_sw * 0.0001 * dt)

            for cid in jet.compressor_ids + jet.combustion_ids + jet.turbine_ids:
                num_outputs[(cid, "rps")] = jet.rps
                num_outputs[(cid, "temperature")] = jet.temp_c
                num_outputs[(cid, "air_pressure")] = jet.pressure
            for wid in jet.driven_wheel_ids:
                if wid in self.wheels:
                    self.wheels[wid].rps = max(self.wheels[wid].rps, jet.rps * 0.4)
            for pid in jet.driven_prop_ids:
                if pid in self.propellers:
                    self.propellers[pid].rps = max(self.propellers[pid].rps, jet.rps * 0.6)

        # --- 4. Steam Power (Firebox -> Boiler -> Piston/Turbine -> Condenser & Generators) ---
        for st in self.steams:
            heat_on = any(
                part_bool_in.get((fid, "ignition"), False) or part_bool_in.get((fid, "enable"), False)
                for fid in st.firebox_ids
            )
            heat_w = sum(cal.steam_firebox_heat_w.get(fd, 20.0) for fd in st.firebox_defs) if heat_on else 0.0
            target_fb = 280.0 if heat_on else 20.0
            st.firebox_temp_c += (target_fb - st.firebox_temp_c) * (0.08 if heat_on else 0.02) * dt

            # Boiler water heating
            heat_transfer = max(0.0, (st.firebox_temp_c - st.boiler_temp_c) * 0.045) * (heat_w / 20.0 if heat_w > 0 else 0.15)
            st.boiler_temp_c += (heat_transfer - (st.boiler_temp_c - 20.0) * 0.005) * dt
            st.boiler_temp_c = float(np.clip(st.boiler_temp_c, 20.0, 220.0))

            # Steam pressure builds above 100 C up to cap (~8.5 bar)
            if st.boiler_temp_c > 100.0 and st.water_level > 0.05:
                target_p = min(cal.steam_boiler_max_pressure, (st.boiler_temp_c - 100.0) * 0.14)
            else:
                target_p = 0.0
            st.boiler_pressure_bar += (target_p - st.boiler_pressure_bar) * 0.25 * dt

            # Condenser thermal load & vapor lock check
            if st.condenser_ids:
                steam_heat = st.boiler_pressure_bar * (len(st.piston_parts) * 0.8 + len(st.turbine_ids) * 0.5)
                cond_cool = len(st.condenser_ids) * 4.5
                st.condenser_temp_c += (steam_heat - (st.condenser_temp_c - 20.0) * 0.12 * cond_cool) * 0.05 * dt
                st.condenser_temp_c = float(np.clip(st.condenser_temp_c, 20.0, 120.0))
                st.vapor_locked = st.condenser_temp_c >= cal.steam_condenser_lock_temp_c
            else:
                st.vapor_locked = False
                if st.boiler_pressure_bar > 0.2:
                    st.water_level = max(0.0, st.water_level - 0.0015 * st.boiler_pressure_bar * dt)

            eff_p = 0.0 if st.vapor_locked else st.boiler_pressure_bar
            # Compute steam piston/turbine stall torque [SW_mech/RPS] & reflected generator load
            piston_sw_per_bar = {"steam_piston": 1.65, "steam_piston_3x3": 11.5, "steam_piston_5x5": 34.0}
            tau_stall = sum(piston_sw_per_bar.get(pd, 1.65) for _, pd in st.piston_parts) * eff_p
            turb_eff = min(len(st.turbine_ids), 2) + max(0, len(st.turbine_ids) - 2) * 0.25
            tau_stall += turb_eff * 1.15 * eff_p
            st.output_torque_nm = tau_stall

            gen_load_k = 0.0
            for gu in st.driven_generators:
                ratio, gb_eff = 1.0, 1.0
                for gb in gu.gearboxes:
                    sw = part_bool_in.get((gb.part_id, "gear_switch"), False)
                    r_val = gb.ratio_2 if sw else gb.ratio_1
                    ratio = ratio * r_val if gb.arrow_toward_engine else ratio / (r_val if abs(r_val) > 1e-6 else 1.0)
                    gb_eff *= cal.gearbox_efficiency
                gc = cal.generator_gc.get(gu.def_id, 0.00642)
                g_eff = cal.generator_eff.get(gu.def_id, 0.75)
                gen_load_k += (gc / max(0.1, g_eff * gb_eff)) * (ratio ** 2)

            max_rps = cal.steam_piston_max_rps if st.piston_parts else cal.steam_turbine_max_rps
            if eff_p > 0.05 and tau_stall > 0.0:
                # Equilibrium of linear back-pressure droop: tau_stall*(1 - rps/max_rps) = gen_load_k * rps
                target_out_rps = tau_stall / (tau_stall / max_rps + gen_load_k)
                target_out_rps = min(max_rps, target_out_rps)
            else:
                target_out_rps = 0.0
            st.output_rps += (target_out_rps - st.output_rps) * 0.85 * dt

            for gu in st.driven_generators:
                ratio = 1.0
                for gb in gu.gearboxes:
                    sw = part_bool_in.get((gb.part_id, "gear_switch"), False)
                    r_val = gb.ratio_2 if sw else gb.ratio_1
                    ratio = ratio * r_val if gb.arrow_toward_engine else ratio / (r_val if abs(r_val) > 1e-6 else 1.0)
                gen_rps = abs(st.output_rps * ratio)
                gc = cal.generator_gc.get(gu.def_id, 0.00642)
                gu.rps = gen_rps
                gu.output_sw = gc * (gen_rps ** 2)
                num_outputs[(gu.gen_id, "output")] = gu.output_sw
                self.battery_charge = min(1.0, self.battery_charge + gu.output_sw * 0.0001 * dt)

            num_outputs[(st.boiler_id, "temperature")] = st.boiler_temp_c
            num_outputs[(st.boiler_id, "fluid_volume")] = st.water_level * 100.0
            for psid in st.pressure_sensor_ids:
                num_outputs[(psid, "pressure")] = st.boiler_pressure_bar
            for cid in st.condenser_ids:
                num_outputs[(cid, "temperature")] = st.condenser_temp_c
            for fid in st.firebox_ids:
                num_outputs[(fid, "temperature")] = st.firebox_temp_c
            for pid, _ in st.piston_parts:
                num_outputs[(pid, "rps")] = st.output_rps
            for wid in st.driven_wheel_ids:
                if wid in self.wheels:
                    self.wheels[wid].rps = max(self.wheels[wid].rps, st.output_rps)
            for pid in st.driven_prop_ids:
                if pid in self.propellers:
                    self.propellers[pid].rps = max(self.propellers[pid].rps, st.output_rps)

        # --- 5. Ground Wheel Traction, Steering & Braking ---
        if self.wheels and body.grounded:
            R = body.rot_mat()
            v_body = R.T @ body.vel
            for w in self.wheels.values():
                steer = float(np.clip(part_num_in.get((w.part_id, "steering"), 0.0), -1.0, 1.0)) if w.is_steerable else 0.0
                brake_on = part_bool_in.get((w.part_id, "brake"), False)
                var_brake = float(np.clip(part_num_in.get((w.part_id, "variable_brake"), 0.0), 0.0, 1.0))
                br = 1.0 if brake_on else var_brake

                # Wheel surface speed target vs body forward speed
                v_target = w.rps * (2.0 * math.pi * w.radius_m) * 0.65
                v_fwd = float(np.dot(v_body, w.forward_dir_body))
                drive_force = (v_target - v_fwd) * self.dbg.tire_grip_multiplier * 0.85
                if br > 0.01:
                    drive_force -= v_fwd * br * self.dbg.tire_max_friction * 0.6
                drive_force = float(np.clip(drive_force, -2500.0, 2500.0))
                r_rel = w.pos_vehicle_m - body.mass_props.com_m
                body.apply_force_body(w.forward_dir_body * drive_force, r_rel)
                if abs(steer) > 1e-3 and abs(v_fwd) > 0.2:
                    # Yaw torque from front wheel steering angle
                    yaw_tau = steer * v_fwd * 45.0
                    body.apply_torque_body(np.array([0.0, yaw_tau, 0.0], dtype=np.float64))

        # --- 6. Aircraft Propellers ---
        for pr in self.propellers.values():
            if pr.rps > 0.2:
                f_n = min(pr.max_force_n, pr.rps * pr.rps * 4.5)
                r_rel = pr.pos_vehicle_m - body.mass_props.com_m
                body.apply_force_body(pr.thrust_dir_body * f_n, r_rel)
                total_thrust_n += f_n

        gen_sw_total = sum(g.output_sw for g in self.generators.values())
        gen_rps_max = max((g.rps for g in self.generators.values()), default=0.0)
        telemetry = {
            "thrust_n": total_thrust_n,
            "rocket_fuel_frac": self.rockets[0].fuel_fraction if self.rockets else 0.0,
            "diesel_rps": self.diesels[0].rps if self.diesels else 0.0,
            "diesel_temp_c": self.diesels[0].temp_c if self.diesels else 20.0,
            "diesel_afr": self.diesels[0].afr if self.diesels else 0.0,
            "supercharger_boost": self.diesels[0].boost_factor if self.diesels else 1.0,
            "generator_sw": gen_sw_total,
            "generator_rps": gen_rps_max,
            "jet_rps": self.jets[0].rps if self.jets else 0.0,
            "steam_pressure_bar": self.steams[0].boiler_pressure_bar if self.steams else 0.0,
            "steam_rps": self.steams[0].output_rps if self.steams else 0.0,
            "battery": self.battery_charge,
        }
        return num_outputs, telemetry
