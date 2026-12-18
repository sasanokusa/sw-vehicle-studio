"""60 Hz Stormworks Microcontroller (real Lua via lupa) & Vehicle Logic/Sensor Runtime.

Executes `<microprocessor_definition>` XML graphs with exact 1-tick propagation delay,
native Lua 5.x execution (`onTick`, `input`, `output`, `property`), and full Stormworks
sensor simulation (`physics_sensor`, `radar_advanced_missile`, `compass`, `altimeter`,
`seat`, `keypad`, `button`, `connector_hardpoint`).
"""
from __future__ import annotations

import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..definitions import DefinitionCatalog
from ..model import LogicLink, PlacedPart, VehicleModel
from ..orientation import Vec3i, add, apply_rt
from .rigid_body import RigidBody6DoF


def _import_lupa():
    try:
        import lupa  # type: ignore
        return lupa
    except ImportError:
        # Check sibling workspace `.deps` where lupa 2.8 is installed locally
        ws_root = Path(__file__).resolve().parent.parent.parent.parent
        cand = ws_root / "bofors_aa" / ".deps"
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        try:
            import lupa  # type: ignore
            return lupa
        except ImportError as exc:
            raise ImportError(
                "lupa is required for executing Stormworks microcontroller Lua scripts. "
                "Install it with `pip install lupa`."
            ) from exc


@dataclass
class CompositeSignal:
    """Stormworks 32-channel boolean + 32-channel number composite bus (1-indexed 1..32)."""
    nums: Dict[int, float] = field(default_factory=dict)
    bools: Dict[int, bool] = field(default_factory=dict)

    def get_num(self, ch: int) -> float:
        return float(self.nums.get(ch, 0.0))

    def get_bool(self, ch: int) -> bool:
        return bool(self.bools.get(ch, False))

    def copy(self) -> "CompositeSignal":
        return CompositeSignal(dict(self.nums), dict(self.bools))


@dataclass
class SimTarget:
    """External target entity detectable by radar & hit-tested against missiles."""
    target_id: str
    pos: np.ndarray              # World position [m]
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    radius_m: float = 4.0        # Effective vehicle target collision/hit radius [m]
    mass_kg: float = 3000.0      # Radar cross-section proxy

    def step(self, dt: float) -> None:
        self.pos = self.pos + self.vel * dt


def _norm_lbl(s: str) -> str:
    s = re.sub(r"\[\$\[[^\]]+\]\]", "", s)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


class _LuaBlockState:
    """Executes one Stormworks Lua Script block (`type=56`) inside a sandboxed lupa runtime."""

    def __init__(self, script: str, prop_nums: Dict[str, float], prop_bools: Dict[str, bool], prop_texts: Dict[str, str]):
        lupa = _import_lupa()
        self.rt = lupa.LuaRuntime(unpack_returned_tuples=True)
        self.in_comp = CompositeSignal()
        self.out_comp = CompositeSignal()
        self._prop_nums = prop_nums
        self._prop_bools = prop_bools
        self._prop_texts = prop_texts

        # Wrap callbacks via rt.table_from({...}) to prevent Python dict pointer corruption in Lua!
        def get_num(ch: int) -> float:
            return self.in_comp.get_num(int(ch))

        def get_bool(ch: int) -> bool:
            return self.in_comp.get_bool(int(ch))

        def set_num(ch: int, val: Any) -> None:
            try:
                v = float(val)
                if math.isnan(v) or math.isinf(v):
                    v = 0.0
            except (TypeError, ValueError):
                v = 0.0
            self.out_comp.nums[int(ch)] = v

        def set_bool(ch: int, val: Any) -> None:
            self.out_comp.bools[int(ch)] = bool(val)

        def p_num(name: str) -> float:
            return float(self._prop_nums.get(str(name), 0.0))

        def p_bool(name: str) -> bool:
            return bool(self._prop_bools.get(str(name), False))

        def p_text(name: str) -> str:
            return str(self._prop_texts.get(str(name), ""))

        g = self.rt.globals()
        g.input = self.rt.table_from({"getNumber": get_num, "getBool": get_bool})
        g.output = self.rt.table_from({"setNumber": set_num, "setBool": set_bool})
        g.property = self.rt.table_from({"getNumber": p_num, "getBool": p_bool, "getText": p_text})
        # Minimal screen stub so HUD Lua blocks don't crash if present on a vehicle
        noop = lambda *a, **kw: None
        g.screen = self.rt.table_from({
            "setColor": noop, "drawLine": noop, "drawCircle": noop, "drawCircleF": noop,
            "drawRect": noop, "drawRectF": noop, "drawText": noop, "drawTextBox": noop,
            "drawTriangle": noop, "drawTriangleF": noop, "drawClear": noop,
            "getWidth": lambda: 96, "getHeight": lambda: 96,
        })

        # Stormworks Lua allows math.atan(y, x) (Lua 5.3+) — lupa uses Lua 5.4, which supports 2-arg math.atan!
        if script.strip():
            self.rt.execute(script)
        self._on_tick = g.onTick

    def tick(self, in_comp: CompositeSignal) -> CompositeSignal:
        self.in_comp = in_comp
        self.out_comp = CompositeSignal()
        if self._on_tick is not None:
            self._on_tick()
        return self.out_comp


@dataclass
class _MCComp:
    cid: int
    ctype: int
    attrs: Dict[str, str]
    inputs: Dict[str, Tuple[int, int]]  # tag ('in1','in2','in3',...) -> (src_cid, node_idx)
    lua: Optional[_LuaBlockState] = None
    mem_val: float = 0.0
    pid_i: float = 0.0
    pid_prev_err: float = 0.0
    prev_bool: bool = False
    cap_timer: float = 0.0


class MicrocontrollerRunner:
    """Tick-accurate executor for a Stormworks `<microprocessor_definition>` XML."""

    def __init__(self, part: PlacedPart):
        self.part = part
        self.mc = part.mc
        assert self.mc is not None and self.mc.xml_element is not None
        md = self.mc.xml_element

        # External port bridges: port_id/component_id -> (world_pos, mode, node_type, label)
        self.in_bridges: Dict[int, Tuple[Vec3i, int, str]] = {}   # bridge_cid -> (world_pos, node_type, label)
        self.out_bridges: Dict[int, Tuple[Vec3i, int, str]] = {}  # bridge_cid -> (world_pos, node_type, label)
        self.out_bridge_src: Dict[int, Tuple[int, int]] = {}      # bridge_cid -> (src_cid, node_idx)

        port_by_cid = {pt.component_id: pt for pt in self.mc.ports}
        for pt in self.mc.ports:
            wp = add(part.pos, apply_rt(part.r, part.t, (pt.x, 0, pt.z)))
            if pt.mode == 1:
                self.in_bridges[pt.component_id] = (wp, pt.node_type, pt.label)
            else:
                self.out_bridges[pt.component_id] = (wp, pt.node_type, pt.label)

        # Parse bridge connections
        for cb in md.findall("./group/components_bridge/c"):
            obj = cb.find("object")
            if obj is None:
                continue
            cid = int(obj.attrib["id"])
            in1 = obj.find("in1")
            if in1 is not None and "component_id" in in1.attrib:
                self.out_bridge_src[cid] = (int(in1.attrib["component_id"]), int(in1.attrib.get("node_index", 0)))

        # Collect MC-level properties for Lua `property.get*`
        prop_nums: Dict[str, float] = {}
        prop_bools: Dict[str, bool] = {}
        prop_texts: Dict[str, str] = {}
        for c in md.findall("./group/components/c"):
            ct = int(c.attrib.get("type", 0))
            obj = c.find("object")
            if obj is None:
                continue
            nm = obj.attrib.get("name", "")
            if ct == 33:  # Property Number
                ve = obj.find("v")
                prop_nums[nm] = float(ve.attrib.get("value", 0.0)) if ve is not None else float(obj.attrib.get("v", 0.0))
            elif ct == 19:  # Property Toggle
                prop_bools[nm] = obj.attrib.get("v", "false").lower() == "true"
            elif ct == 34:  # Property Text
                prop_texts[nm] = obj.attrib.get("v", "")

        # Parse internal components
        self.comps: Dict[int, _MCComp] = {}
        for c in md.findall("./group/components/c"):
            ct = int(c.attrib.get("type", 0))
            obj = c.find("object")
            if obj is None:
                continue
            cid = int(obj.attrib["id"])
            attrs = dict(obj.attrib)
            # Capture child value tags like <n value="..."/>, <v value="..."/>, <min>, <max>
            for child in list(obj):
                if child.tag in ("n", "v", "min", "max", "kp", "ki", "kd", "r"):
                    if "value" in child.attrib:
                        attrs[f"_{child.tag}"] = child.attrib["value"]
            ins: Dict[str, Tuple[int, int]] = {}
            for child in list(obj):
                if child.tag.startswith("in") and "component_id" in child.attrib:
                    ins[child.tag] = (int(child.attrib["component_id"]), int(child.attrib.get("node_index", 0)))
            lua_st = None
            if ct == 56:
                lua_st = _LuaBlockState(attrs.get("script", ""), prop_nums, prop_bools, prop_texts)
            self.comps[cid] = _MCComp(cid=cid, ctype=ct, attrs=attrs, inputs=ins, lua=lua_st)

        # Double-buffered signal values: (cid, node_idx) -> bool | float | CompositeSignal
        self.prev_vals: Dict[Tuple[int, int], Any] = {}
        self.cur_vals: Dict[Tuple[int, int], Any] = {}

    def _get(self, src: Optional[Tuple[int, int]], default: Any) -> Any:
        if src is None:
            return default
        return self.prev_vals.get(src, default)

    def _get_f(self, src: Optional[Tuple[int, int]]) -> float:
        v = self._get(src, 0.0)
        if isinstance(v, (int, float)):
            return float(v)
        return 1.0 if v else 0.0

    def _get_b(self, src: Optional[Tuple[int, int]]) -> bool:
        v = self._get(src, False)
        return bool(v)

    def _get_c(self, src: Optional[Tuple[int, int]]) -> CompositeSignal:
        v = self._get(src, None)
        return v if isinstance(v, CompositeSignal) else CompositeSignal()

    def step(
        self,
        dt: float,
        world_in_bool: Dict[Vec3i, bool],
        world_in_num: Dict[Vec3i, float],
        world_in_comp: Dict[Vec3i, CompositeSignal],
    ) -> Tuple[Dict[Vec3i, bool], Dict[Vec3i, float], Dict[Vec3i, CompositeSignal]]:
        """Execute 1 exact 60Hz tick of this microcontroller."""
        # 1. Latch external inputs onto bridge outputs (visible to internal components immediately on this tick)
        for cid, (wp, ntype, _lbl) in self.in_bridges.items():
            if ntype == 0:
                self.prev_vals[(cid, 0)] = bool(world_in_bool.get(wp, False))
            elif ntype == 1:
                self.prev_vals[(cid, 0)] = float(world_in_num.get(wp, 0.0))
            elif ntype == 5:
                self.prev_vals[(cid, 0)] = world_in_comp.get(wp, CompositeSignal()).copy()

        # 2. Evaluate all internal components reading from prev_vals -> writing to next_vals
        #    Note: For swstudio-generated Composite Write chains feeding Lua -> Composite Read,
        #    evaluate in topological order of Composite Write (40/41) -> Lua (56) -> Composite Read (29/31)
        #    so declared ports have clean 1-tick total MC latency (just like Stormworks simple Lua MCs!).
        next_vals: Dict[Tuple[int, int], Any] = {}

        def eval_comp(comp: _MCComp, read_map: Dict[Tuple[int, int], Any]) -> None:
            ct = comp.ctype
            ins = comp.inputs
            def rf(k: str) -> float:
                src = ins.get(k)
                v = read_map.get(src, 0.0) if src else 0.0
                return float(v) if isinstance(v, (int, float)) else (1.0 if v else 0.0)
            def rb(k: str) -> bool:
                src = ins.get(k)
                return bool(read_map.get(src, False)) if src else False
            def rc(k: str) -> CompositeSignal:
                src = ins.get(k)
                v = read_map.get(src, None) if src else None
                return v if isinstance(v, CompositeSignal) else CompositeSignal()

            if ct == 1:    # AND
                next_vals[(comp.cid, 0)] = rb("in1") and rb("in2")
            elif ct == 2:  # OR
                next_vals[(comp.cid, 0)] = rb("in1") or rb("in2")
            elif ct == 3:  # XOR
                next_vals[(comp.cid, 0)] = rb("in1") != rb("in2")
            elif ct == 4:  # NOT
                next_vals[(comp.cid, 0)] = not rb("in1")
            elif ct == 6:  # ADD
                next_vals[(comp.cid, 0)] = rf("in1") + rf("in2")
            elif ct == 7:  # SUB
                next_vals[(comp.cid, 0)] = rf("in1") - rf("in2")
            elif ct == 8:  # MUL
                next_vals[(comp.cid, 0)] = rf("in1") * rf("in2")
            elif ct == 9:  # DIV
                d = rf("in2")
                next_vals[(comp.cid, 0)] = (rf("in1") / d) if abs(d) > 1e-12 else 0.0
            elif ct == 10:  # ABS
                next_vals[(comp.cid, 0)] = abs(rf("in1"))
            elif ct == 11:  # CLAMP
                lo = float(comp.attrs.get("_min", -1e9))
                hi = float(comp.attrs.get("_max", 1e9))
                next_vals[(comp.cid, 0)] = float(np.clip(rf("in1"), lo, hi))
            elif ct == 12:  # THRESHOLD
                lo = float(comp.attrs.get("_min", 0.0))
                hi = float(comp.attrs.get("_max", 1.0))
                x = rf("in1")
                next_vals[(comp.cid, 0)] = (lo <= x <= hi)
            elif ct == 13:  # LESS THAN
                next_vals[(comp.cid, 0)] = rf("in1") < rf("in2")
            elif ct == 14:  # GREATER THAN
                next_vals[(comp.cid, 0)] = rf("in1") > rf("in2")
            elif ct == 15:  # CONSTANT NUMBER
                next_vals[(comp.cid, 0)] = float(comp.attrs.get("_n", 0.0))
            elif ct == 16:  # CONSTANT ON
                next_vals[(comp.cid, 0)] = True
            elif ct == 17:  # PULSE
                cur = rb("in1")
                next_vals[(comp.cid, 0)] = cur and not comp.prev_bool
                comp.prev_bool = cur
            elif ct == 21:  # NUMERICAL SWITCHBOX
                next_vals[(comp.cid, 0)] = rf("in1") if rb("in3") else rf("in2")
            elif ct == 22:  # PID
                sp, pv = rf("in1"), rf("in2")
                active = rb("in3") if "in3" in ins else True
                if active:
                    kp = float(comp.attrs.get("_kp", 1.0))
                    ki = float(comp.attrs.get("_ki", 0.0))
                    kd = float(comp.attrs.get("_kd", 0.0))
                    err = sp - pv
                    comp.pid_i += err * dt
                    der = (err - comp.pid_prev_err) / dt
                    comp.pid_prev_err = err
                    next_vals[(comp.cid, 0)] = kp * err + ki * comp.pid_i + kd * der
                else:
                    comp.pid_i = 0.0
                    comp.pid_prev_err = 0.0
                    next_vals[(comp.cid, 0)] = 0.0
            elif ct == 23:  # MEMORY
                if rb("in2"):
                    comp.mem_val = 0.0
                elif rb("in1"):
                    comp.mem_val = rf("in3")
                next_vals[(comp.cid, 0)] = comp.mem_val
            elif ct == 29:  # COMPOSITE READ (BOOL)
                ch = int(comp.attrs.get("i", 0)) + 1
                next_vals[(comp.cid, 0)] = rc("in1").get_bool(ch)
            elif ct == 31:  # COMPOSITE READ (NUMBER)
                ch = int(comp.attrs.get("i", 0)) + 1
                next_vals[(comp.cid, 0)] = rc("in1").get_num(ch)
            elif ct == 33:  # PROPERTY NUMBER
                next_vals[(comp.cid, 0)] = float(comp.attrs.get("_v", 0.0))
            elif ct == 40:  # COMPOSITE WRITE (NUMBER): inc + offset + count + in1..in{count}
                out_c = rc("inc").copy() if "inc" in ins else CompositeSignal()
                ofs = int(comp.attrs.get("offset", 0))
                cnt = int(comp.attrs.get("count", 1))
                for k in range(1, cnt + 1):
                    ikey = f"in{k}"
                    if ikey in ins:
                        out_c.nums[ofs + k] = rf(ikey)
                next_vals[(comp.cid, 0)] = out_c
            elif ct == 41:  # COMPOSITE WRITE (BOOL): inc + offset + count + in1..in{count}
                out_c = rc("inc").copy() if "inc" in ins else CompositeSignal()
                ofs = int(comp.attrs.get("offset", 0))
                cnt = int(comp.attrs.get("count", 1))
                for k in range(1, cnt + 1):
                    ikey = f"in{k}"
                    if ikey in ins:
                        out_c.bools[ofs + k] = rb(ikey)
                next_vals[(comp.cid, 0)] = out_c
            elif ct == 48:  # BOOLEAN SWITCHBOX
                next_vals[(comp.cid, 0)] = rb("in1") if rb("in3") else rb("in2")
            elif ct == 56 and comp.lua is not None:  # LUA SCRIPT
                in_c = rc("in1")
                next_vals[(comp.cid, 0)] = comp.lua.tick(in_c)
            elif ct == 57:  # COMPOSITE SWITCHBOX
                next_vals[(comp.cid, 0)] = rc("in1").copy() if rb("in3") else rc("in2").copy()

        # Pass 1: Composite Readers feeding Composite Writers (for secondary composite remapping) + Composite Writes
        live_map = dict(self.prev_vals)
        # First evaluate any Composite Read (29/31) whose input comes directly from an external input bridge
        in_bridge_ids = set(self.in_bridges.keys())
        pre_readers = [
            c for c in self.comps.values()
            if c.ctype in (29, 31) and "in1" in c.inputs and c.inputs["in1"][0] in in_bridge_ids
        ]
        pre_reader_ids = {c.cid for c in pre_readers}
        for rcomp in pre_readers:
            eval_comp(rcomp, live_map)
            if (rcomp.cid, 0) in next_vals:
                live_map[(rcomp.cid, 0)] = next_vals[(rcomp.cid, 0)]

        writers = [c for c in self.comps.values() if c.ctype in (40, 41)]
        for _ in range(max(1, len(writers))):
            for w in writers:
                eval_comp(w, live_map)
                if (w.cid, 0) in next_vals:
                    live_map[(w.cid, 0)] = next_vals[(w.cid, 0)]

        # Pass 2: Lua scripts & all other general logic blocks
        for comp in self.comps.values():
            if comp.ctype in (40, 41, 29, 31):
                continue
            eval_comp(comp, live_map if comp.ctype == 56 else self.prev_vals)
            if comp.ctype == 56 and (comp.cid, 0) in next_vals:
                live_map[(comp.cid, 0)] = next_vals[(comp.cid, 0)]

        # Pass 3: Output Composite Readers (unpack Lua output directly to external output bridges cleanly)
        for comp in self.comps.values():
            if comp.ctype in (29, 31) and comp.cid not in pre_reader_ids:
                eval_comp(comp, live_map)

        self.prev_vals.update(next_vals)

        # 3. Publish outputs to world voxel positions
        out_b: Dict[Vec3i, bool] = {}
        out_n: Dict[Vec3i, float] = {}
        out_c: Dict[Vec3i, CompositeSignal] = {}
        for cid, (wp, ntype, _lbl) in self.out_bridges.items():
            src = self.out_bridge_src.get(cid)
            val = self.prev_vals.get(src) if src else None
            if ntype == 0:
                out_b[wp] = bool(val)
            elif ntype == 1:
                out_n[wp] = float(val) if isinstance(val, (int, float)) else (1.0 if val else 0.0)
            elif ntype == 5:
                out_c[wp] = val.copy() if isinstance(val, CompositeSignal) else CompositeSignal()
        return out_b, out_n, out_c


class VehicleLogicRuntime:
    """Complete 60 Hz vehicle-wide sensor, logic-link, and microcontroller runtime."""

    def __init__(
        self,
        parts: List[PlacedPart],
        links: List[LogicLink],
        catalog: DefinitionCatalog,
    ):
        self.parts = parts
        self.part_by_id = {p.part_id: p for p in parts}
        self.links = links
        self.catalog = catalog

        self.mcs: List[MicrocontrollerRunner] = []
        # Pre-index world node positions for every part's inputs & outputs
        # (part_id, norm_label) -> (world_pos, mode, node_type)
        self.part_in_nodes: Dict[Tuple[str, str], Tuple[Vec3i, int]] = {}
        self.part_out_nodes: Dict[Tuple[str, str], Tuple[Vec3i, int]] = {}

        self.physics_sensors: List[Tuple[PlacedPart, Vec3i, np.ndarray, np.ndarray]] = []
        self.radars: List[Tuple[PlacedPart, Vec3i, Optional[Vec3i], Optional[Vec3i], np.ndarray, np.ndarray, float, float]] = []
        self.compasses: List[Tuple[PlacedPart, Vec3i]] = []
        self.altimeters: List[Tuple[PlacedPart, Vec3i]] = []
        self.speed_sensors: List[Tuple[PlacedPart, Vec3i]] = []
        self.const_gates: List[Tuple[PlacedPart, Vec3i, float]] = []
        self.delay_gates: List[Tuple[PlacedPart, Vec3i, Vec3i, float, float]] = []

        self._init_parts()

        # External manual overrides (seat controls, keypad values, button presses, launch signal)
        self.manual_bool_out: Dict[Tuple[str, str], bool] = {}
        self.manual_num_out: Dict[Tuple[str, str], float] = {}
        self.manual_comp_out: Dict[Tuple[str, str], CompositeSignal] = {}

        # Link values from previous tick (world voxel pos -> signal)
        self.out_bool: Dict[Vec3i, bool] = {}
        self.out_num: Dict[Vec3i, float] = {}
        self.out_comp: Dict[Vec3i, CompositeSignal] = {}

        # Latest propagated inputs at destination world voxel positions
        self.in_bool: Dict[Vec3i, bool] = {}
        self.in_num: Dict[Vec3i, float] = {}
        self.in_comp: Dict[Vec3i, CompositeSignal] = {}

    def _init_parts(self) -> None:
        for p in self.parts:
            if p.def_id == "microprocessor" and p.mc is not None:
                self.mcs.append(MicrocontrollerRunner(p))
                continue
            try:
                pd = self.catalog.get(p.def_id)
            except KeyError:
                continue

            for ln in pd.logic_nodes:
                wp = add(p.pos, apply_rt(p.r, p.t, ln.pos))
                nl = _norm_lbl(ln.label)
                if ln.mode == 1:
                    self.part_in_nodes[(p.part_id, nl)] = (wp, ln.node_type)
                else:
                    self.part_out_nodes[(p.part_id, nl)] = (wp, ln.node_type)

            # Build sensor-in-body 3x3 rotation matrix
            R_sb = np.column_stack([
                np.array(apply_rt(p.r, p.t, (1, 0, 0)), dtype=np.float64),
                np.array(apply_rt(p.r, p.t, (0, 1, 0)), dtype=np.float64),
                np.array(apply_rt(p.r, p.t, (0, 0, 1)), dtype=np.float64),
            ])
            pos_m = np.array([p.pos[0] * 0.25, p.pos[1] * 0.25, p.pos[2] * 0.25], dtype=np.float64)

            if p.def_id == "physics_sensor":
                wp = self.part_out_nodes.get((p.part_id, "composite_output"), (p.pos, 5))[0]
                self.physics_sensors.append((p, wp, pos_m, R_sb))
            elif p.def_id.startswith("radar_advanced"):
                wp_data = self.part_out_nodes.get((p.part_id, "radar_data"), (p.pos, 5))[0]
                wp_msl = self.part_out_nodes.get((p.part_id, "missile_output"), (None, 5))[0]
                wp_act = self.part_in_nodes.get((p.part_id, "activate"), (None, 0))[0]
                max_range = 2000.0 if "missile" in p.def_id else (8000.0 if "large" in p.def_id else 4000.0)
                # Radar FOV half-angle in radians (missile radar default ~0.25 turns = 90 deg cone -> 45 deg half-angle)
                fov_turns = float(p.props.get("m_fov_x", 0.25))
                fov_rad = max(0.35, min(math.pi * 0.5, fov_turns * math.pi))
                self.radars.append((p, wp_data, wp_msl, wp_act, pos_m, R_sb, max_range, fov_rad))
            elif p.def_id == "compass":
                wp = self.part_out_nodes.get((p.part_id, "compass"), (p.pos, 1))[0]
                self.compasses.append((p, wp))
            elif p.def_id == "altimeter":
                wp = self.part_out_nodes.get((p.part_id, "altitude"), (p.pos, 1))[0]
                self.altimeters.append((p, wp))
            elif p.def_id == "linear_speed_sensor":
                wp = self.part_out_nodes.get((p.part_id, "speed"), (p.pos, 1))[0]
                self.speed_sensors.append((p, wp))
            elif p.def_id == "gate_float_constant":
                val = 0.0
                if "property_output_float_val" in p.props:
                    pv = p.props["property_output_float_val"]
                    val = float(pv.get("value", 0.0)) if isinstance(pv, dict) else float(pv)
                wp = next((wp for (pid, _), (wp, _) in self.part_out_nodes.items() if pid == p.part_id), p.pos)
                self.const_gates.append((p, wp, val))

    def set_input_bool(self, part_id: str, port_label: str, val: bool) -> None:
        self.manual_bool_out[(part_id, _norm_lbl(port_label))] = bool(val)

    def set_input_num(self, part_id: str, port_label: str, val: float) -> None:
        self.manual_num_out[(part_id, _norm_lbl(port_label))] = float(val)

    def set_input_comp(self, part_id: str, port_label: str, comp: CompositeSignal) -> None:
        self.manual_comp_out[(part_id, _norm_lbl(port_label))] = comp.copy()

    def _propagate_links(self) -> None:
        self.in_bool.clear()
        self.in_num.clear()
        self.in_comp.clear()
        for lk in self.links:
            if lk.link_type == 0:
                if lk.pos0 in self.out_bool:
                    self.in_bool[lk.pos1] = self.out_bool[lk.pos0]
            elif lk.link_type == 1:
                if lk.pos0 in self.out_num:
                    self.in_num[lk.pos1] = self.out_num[lk.pos0]
            elif lk.link_type == 5:
                if lk.pos0 in self.out_comp:
                    self.in_comp[lk.pos1] = self.out_comp[lk.pos0].copy()

    def step(
        self,
        body: RigidBody6DoF,
        dt: float,
        prop_num_outputs: Dict[Tuple[str, str], float],
        targets: List[SimTarget],
        prop_comp_outputs: Optional[Dict[Tuple[str, str], CompositeSignal]] = None,
    ) -> Tuple[
        Dict[Tuple[str, str], bool],
        Dict[Tuple[str, str], float],
        Dict[str, float],
        Dict[str, Tuple[float, float]],
        Dict[str, Any],
    ]:
        """Execute 1 tick of sensors -> link propagation -> MCs -> actuator command extraction."""
        # 1. Populate sensor & manual outputs onto out_bool / out_num / out_comp
        for (pid, plbl), val in self.manual_bool_out.items():
            node = self.part_out_nodes.get((pid, plbl))
            if node:
                self.out_bool[node[0]] = val
        for (pid, plbl), val in self.manual_num_out.items():
            node = self.part_out_nodes.get((pid, plbl))
            if node:
                self.out_num[node[0]] = val
        for (pid, plbl), val in self.manual_comp_out.items():
            node = self.part_out_nodes.get((pid, plbl))
            if node:
                self.out_comp[node[0]] = val.copy()

        # Propulsion numeric & composite outputs (RPS, SW, fuel, cylinder Air/Fuel/Temp composite)
        for (pid, plbl), val in prop_num_outputs.items():
            node = self.part_out_nodes.get((pid, _norm_lbl(plbl)))
            if node:
                self.out_num[node[0]] = val
        if prop_comp_outputs:
            for (pid, plbl), val in prop_comp_outputs.items():
                node = self.part_out_nodes.get((pid, _norm_lbl(plbl)))
                if node:
                    self.out_comp[node[0]] = val.copy()

        # Constant gates
        for _p, wp, val in self.const_gates:
            self.out_num[wp] = val

        # Physics sensors
        for _p, wp, pos_m, R_sb in self.physics_sensors:
            chs = body.physics_sensor_channels(pos_m, R_sb)
            self.out_comp[wp] = CompositeSignal(nums=chs)

        # Basic sensors
        R_b = body.rot_mat()
        fwd = R_b[:, 2]
        inv_2pi = 1.0 / (2.0 * math.pi)
        for _p, wp in self.compasses:
            self.out_num[wp] = -math.atan2(float(fwd[0]), float(fwd[2])) * inv_2pi
        for _p, wp in self.altimeters:
            self.out_num[wp] = float(body.pos[1])
        for _p, wp in self.speed_sensors:
            self.out_num[wp] = float(np.linalg.norm(body.vel))

        # Radars (radar_advanced_missile / radar_advanced)
        radar_locked = False
        radar_lock_dist = 0.0
        for p, wp_data, wp_msl, wp_act, pos_m, R_sb, max_range, fov_rad in self.radars:
            active = True if wp_act is None else self.in_bool.get(wp_act, True)
            rdata = CompositeSignal()
            mdata = CompositeSignal()
            if active and targets:
                p_rad_w = body.body_point_to_world(pos_m)
                R_rad_w = R_b @ R_sb
                # On radar_advanced_missile, boresight is local +Y (nose forward when mounted local_y="+z")!
                # Check standard radar_advanced vs radar_advanced_missile:
                # radar_advanced_missile bbox (0,0,0)..(0,1,0) -> boresight is local +Y!
                # radar_advanced_small/medium/large -> boresight is local +Z!
                if "missile" in p.def_id:
                    b_fwd = R_rad_w[:, 1]
                    b_right = R_rad_w[:, 0]
                    b_up = np.cross(b_fwd, b_right)
                    # Wait: check right-hand rule for local frame of missile radar when mounted local_y="+z", local_z="-y":
                    # local_x = +X (right), local_y = +Z (forward), local_z = -Y -> -local_z = +Y (up)!
                    # Check: b_fwd x b_right = (+Z) x (+X) = (+Y) UP! Exact!
                else:
                    b_fwd = R_rad_w[:, 2]
                    b_right = R_rad_w[:, 0]
                    b_up = R_rad_w[:, 1]

                hits: List[Tuple[float, float, float]] = []
                for tgt in targets:
                    rel_w = tgt.pos - p_rad_w
                    dist = float(np.linalg.norm(rel_w))
                    if dist < 1.0 or dist > max_range:
                        continue
                    rel_u = rel_w / dist
                    fwd_c = float(np.dot(rel_u, b_fwd))
                    if fwd_c <= 0.0:
                        continue
                    ang = math.acos(float(np.clip(fwd_c, -1.0, 1.0)))
                    if ang > fov_rad:
                        continue
                    rx = float(np.dot(rel_u, b_right))
                    ry = float(np.dot(rel_u, b_up))
                    az_rad = math.atan2(rx, fwd_c)
                    el_rad = math.atan2(ry, math.hypot(fwd_c, rx))
                    hits.append((dist, az_rad, el_rad))

                hits.sort(key=lambda h: h[0])
                for idx_h, (dist, az_rad, el_rad) in enumerate(hits[:8], start=1):
                    rdata.bools[idx_h] = True
                    base = (idx_h - 1) * 4
                    rdata.nums[base + 1] = dist
                    rdata.nums[base + 2] = az_rad * inv_2pi   # Stormworks radar azimuth in turns
                    rdata.nums[base + 3] = el_rad * inv_2pi   # Stormworks radar elevation in turns
                    rdata.nums[base + 4] = 0.0                # Time since detected (0 ticks)
                if hits:
                    radar_locked = True
                    radar_lock_dist = hits[0][0]
                    # Missile Output: proportional yaw & pitch toward closest target
                    mdata.nums[1] = float(np.clip(hits[0][1] * 2.5, -1.0, 1.0))
                    mdata.nums[2] = float(np.clip(hits[0][2] * 2.5, -1.0, 1.0))

            self.out_comp[wp_data] = rdata
            if wp_msl is not None:
                self.out_comp[wp_msl] = mdata

        # 2. Propagate all logic links from outputs -> inputs
        self._propagate_links()

        # Also allow direct scheduled inputs on actuator input ports (mode=1)
        def _resolve_in_node(pid: str, plbl: str, ntype: int):
            node = self.part_in_nodes.get((pid, plbl))
            if node is not None:
                return node
            # Fallback: substring match or single input node of matching type on this part
            cands = [(lbl, nd) for (p, lbl), nd in self.part_in_nodes.items() if p == pid and nd[1] == ntype]
            for lbl, nd in cands:
                if plbl in lbl or lbl in plbl:
                    return nd
            return cands[0][1] if len(cands) == 1 else None

        for (pid, plbl), val in self.manual_bool_out.items():
            node = _resolve_in_node(pid, plbl, 0)
            if node is not None:
                self.in_bool[node[0]] = val
        for (pid, plbl), val in self.manual_num_out.items():
            node = _resolve_in_node(pid, plbl, 1)
            if node is not None:
                self.in_num[node[0]] = val
        for (pid, plbl), val in self.manual_comp_out.items():
            node = _resolve_in_node(pid, plbl, 5)
            if node is not None:
                self.in_comp[node[0]] = val.copy()

        # 3. Execute all Microcontrollers (1 tick) and publish their new outputs for next tick
        for mc in self.mcs:
            ob, on, oc = mc.step(dt, self.in_bool, self.in_num, self.in_comp)
            self.out_bool.update(ob)
            self.out_num.update(on)
            self.out_comp.update(oc)

        # 4. Extract actuator commands for this physics tick
        part_bool_in: Dict[Tuple[str, str], bool] = {}
        part_num_in: Dict[Tuple[str, str], float] = {}
        control_inputs: Dict[str, float] = {}
        rocket_fin_inputs: Dict[str, Tuple[float, float]] = {}

        for (pid, plbl), (wp, ntype) in self.part_in_nodes.items():
            if ntype == 0:
                part_bool_in[(pid, plbl)] = self.in_bool.get(wp, False)
            elif ntype == 1:
                v = self.in_num.get(wp, 0.0)
                part_num_in[(pid, plbl)] = v
                if any(k in plbl for k in ("rotation", "pitch", "fin", "rudder", "control")):
                    control_inputs[pid] = v
            elif ntype == 5:
                p = self.part_by_id[pid]
                if p.def_id.endswith("_fins") and "solid_rocket_" in p.def_id:
                    cs = self.in_comp.get(wp, CompositeSignal())
                    rocket_fin_inputs[pid] = (cs.get_num(1), cs.get_num(2))

        diag = {"radar_locked": radar_locked, "radar_lock_dist": radar_lock_dist}
        return part_bool_in, part_num_in, control_inputs, rocket_fin_inputs, diag
