"""60 Hz Stormworks 6-DOF + Propulsion + Lua Co-Simulator & Trajectory Visualization."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..definitions import DefinitionCatalog
from ..model import PlacedPart, VehicleModel
from .aero import AeroModel
from .constants import (
    CalibratedParams,
    RealtimeDebugConstants,
    ToleranceSpec,
    load_calibrated_params,
    load_realtime_debug_constants,
)
from .lua_runtime import CompositeSignal, SimTarget, VehicleLogicRuntime
from .propulsion import PropulsionManager
from .rigid_body import (
    RigidBody6DoF,
    compute_mass_properties,
    euler_xyz_to_mat,
    mat_to_euler_xyz,
    quat_from_mat,
)


@dataclass
class SimulationConfig:
    duration_s: float = 25.0
    initial_pos: Tuple[float, float, float] = (0.0, 2.0, 0.0)
    initial_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (ex, ey, ez) matching Stormworks Rz*Ry*Rx
    wind_world: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ground_y: float = 0.0
    allow_ground_contact: bool = True
    stop_on_ground_impact: bool = False
    stop_on_target_hit: bool = True
    body_id: Optional[str] = None      # Simulate only this body (e.g. detached VLS missile body)
    targets: List[SimTarget] = field(default_factory=list)
    # Scheduled inputs: list of (time_s, part_id, port_label, value)
    scheduled_inputs: List[Tuple[float, str, str, Any]] = field(default_factory=list)
    # Optional direct hook called each tick: hook(sim_time, body, logic, prop)
    tick_hook: Optional[Callable[..., None]] = None


@dataclass
class SimResult:
    vehicle_name: str
    dt: float
    ticks: int
    times: np.ndarray               # (N,)
    pos: np.ndarray                 # (N, 3)
    vel: np.ndarray                 # (N, 3)
    speed: np.ndarray               # (N,)
    pitch_deg: np.ndarray           # (N,)
    yaw_deg: np.ndarray             # (N,)
    aoa_deg: np.ndarray             # (N,)
    thrust_n: np.ndarray            # (N,)
    drag_n: np.ndarray              # (N,)
    lift_n: np.ndarray              # (N,)
    rocket_fuel: np.ndarray         # (N,)
    diesel_rps: np.ndarray          # (N,)
    diesel_temp_c: np.ndarray       # (N,)
    jet_rps: np.ndarray             # (N,)
    steam_pressure_bar: np.ndarray  # (N,)
    steam_rps: np.ndarray           # (N,)
    radar_locked: np.ndarray        # (N,) bool
    fin_yaw: np.ndarray             # (N,)
    fin_pitch: np.ndarray           # (N,)
    diesel_afr: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    supercharger_boost: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    generator_sw: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    generator_rps: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    # Summary metrics
    max_range_m: float = 0.0
    max_alt_m: float = 0.0
    max_speed_ms: float = 0.0
    burnout_time_s: Optional[float] = None
    flight_time_s: float = 0.0
    min_target_dist_m: Optional[float] = None
    hit_target: bool = False
    hit_target_id: Optional[str] = None
    impact_time_s: Optional[float] = None
    impact_pos: Optional[Tuple[float, float, float]] = None
    impact_speed_ms: float = 0.0
    target_snapshots: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict:
        return {
            "vehicle_name": self.vehicle_name,
            "ticks": self.ticks,
            "flight_time_s": round(self.flight_time_s, 3),
            "max_range_m": round(self.max_range_m, 2),
            "max_alt_m": round(self.max_alt_m, 2),
            "max_speed_ms": round(self.max_speed_ms, 2),
            "burnout_time_s": round(self.burnout_time_s, 3) if self.burnout_time_s is not None else None,
            "min_target_dist_m": round(self.min_target_dist_m, 3) if self.min_target_dist_m is not None else None,
            "hit_target": self.hit_target,
            "hit_target_id": self.hit_target_id,
            "impact_time_s": round(self.impact_time_s, 3) if self.impact_time_s is not None else None,
            "impact_pos": [round(x, 2) for x in self.impact_pos] if self.impact_pos else None,
            "impact_speed_ms": round(self.impact_speed_ms, 2),
            "final_pos": [round(float(x), 2) for x in self.pos[-1]] if len(self.pos) else [0, 0, 0],
            "max_diesel_rps": round(float(self.diesel_rps.max()), 2) if len(self.diesel_rps) else 0.0,
            "max_generator_sw": round(float(self.generator_sw.max()), 2) if len(self.generator_sw) else 0.0,
            "steady_generator_sw": round(float(self.generator_sw[-1]), 2) if len(self.generator_sw) else 0.0,
            "max_jet_rps": round(float(self.jet_rps.max()), 2) if len(self.jet_rps) else 0.0,
            "max_steam_pressure_bar": round(float(self.steam_pressure_bar.max()), 2) if len(self.steam_pressure_bar) else 0.0,
            "max_steam_rps": round(float(self.steam_rps.max()), 2) if len(self.steam_rps) else 0.0,
        }


class SimulationEngine:
    """Runs 60 Hz coupled 6-DOF rigid body + aero + propulsion + Lua microcontroller simulation."""

    def __init__(
        self,
        model: VehicleModel,
        catalog: DefinitionCatalog,
        cal: Optional[CalibratedParams] = None,
        dbg: Optional[RealtimeDebugConstants] = None,
    ):
        self.model = model
        self.catalog = catalog
        self.dbg = dbg or load_realtime_debug_constants(catalog.paths)
        self.cal = cal or load_calibrated_params()

    def run(self, cfg: SimulationConfig) -> SimResult:
        # Select parts for requested body (or entire vehicle)
        if cfg.body_id is not None:
            parts = []
            for b in self.model.bodies:
                if b.body_id == cfg.body_id:
                    parts = list(b.parts)
                    break
            if not parts:
                raise ValueError(f"Body {cfg.body_id!r} not found in vehicle {self.model.name!r}.")
        else:
            parts = self.model.all_parts()

        mprops = compute_mass_properties(parts, self.catalog)
        ex, ey, ez = [math.radians(a) for a in cfg.initial_euler_deg]
        R0 = euler_xyz_to_mat(ex, ey, ez)
        body = RigidBody6DoF(
            mass_props=mprops,
            pos=np.array(cfg.initial_pos, dtype=np.float64),
            vel=np.array(cfg.initial_vel, dtype=np.float64),
            quat=quat_from_mat(R0),
        )

        aero = AeroModel(parts, self.catalog, self.dbg, self.cal)
        prop = PropulsionManager(parts, self.catalog, self.dbg, self.cal)
        logic = VehicleLogicRuntime(parts, self.model.links, self.catalog)

        # Clone targets so original SimTarget objects aren't mutated across runs
        targets = [
            SimTarget(t.target_id, t.pos.astype(np.float64).copy(), t.vel.astype(np.float64).copy(), t.radius_m, t.mass_kg)
            for t in cfg.targets
        ]
        wind_w = np.array(cfg.wind_world, dtype=np.float64)

        dt = self.cal.dt
        max_ticks = max(1, int(round(cfg.duration_s / dt)))
        sched = sorted(cfg.scheduled_inputs, key=lambda x: x[0])
        sched_idx = 0

        # Telemetry arrays
        t_list, pos_list, vel_list, spd_list = [], [], [], []
        pitch_list, yaw_list, aoa_list = [], [], []
        thr_list, drag_list, lift_list = [], [], []
        rfuel_list, drps_list, dtemp_list, jrps_list, sp_list, srps_list = [], [], [], [], [], []
        dafr_list, boost_list, gsw_list, grps_list = [], [], [], []
        rlock_list, fy_list, fp_list = [], [], []

        prop_num_out: Dict[Tuple[str, str], float] = {}
        prop_comp_out: Dict[Tuple[str, str], CompositeSignal] = {}
        min_t_dist: Optional[float] = None
        hit_target = False
        hit_target_id: Optional[str] = None
        impact_time: Optional[float] = None
        impact_pos: Optional[Tuple[float, float, float]] = None
        impact_speed = 0.0
        p0 = np.array(cfg.initial_pos, dtype=np.float64)
        left_ground = False

        for tick in range(max_ticks):
            sim_t = tick * dt

            # Apply any scheduled inputs at or before sim_t
            while sched_idx < len(sched) and sched[sched_idx][0] <= sim_t + 1e-9:
                _, pid, plbl, val = sched[sched_idx]
                if isinstance(val, CompositeSignal):
                    logic.set_input_comp(pid, plbl, val)
                elif isinstance(val, bool):
                    logic.set_input_bool(pid, plbl, val)
                else:
                    logic.set_input_num(pid, plbl, float(val))
                sched_idx += 1

            if cfg.tick_hook is not None:
                cfg.tick_hook(sim_t, body, logic, prop)

            # 1. Sensors -> Logic Links -> 60 Hz Lua Microcontrollers -> Actuators
            p_bool_in, p_num_in, ctrl_in, rfin_in, ldiag = logic.step(body, dt, prop_num_out, targets, prop_comp_out)

            # 2. Clear force/torque accumulators
            body.clear_accumulators()

            # 3. Propulsion forces & state updates
            prop_num_out, pdiag = prop.step(body, dt, sim_t, p_bool_in, p_num_in)
            prop_comp_out = prop.comp_outputs

            # 4. Aerodynamic drag, lift & control surface moments
            adiag = aero.apply_forces(body, wind_w, ctrl_in, rfin_in)

            # 5. Integrate 6-DOF rigid body & targets
            prev_pos = body.pos.copy()
            body.step(
                dt,
                gravity=self.cal.gravity,
                ground_y=cfg.ground_y,
                allow_ground_contact=cfg.allow_ground_contact and not cfg.stop_on_ground_impact,
            )
            for tgt in targets:
                tgt.step(dt)

            if body.pos[1] > cfg.ground_y + 2.0:
                left_ground = True

            # Record telemetry (align nose axis with rocket thrust axis for vertical VLS missiles)
            R = body.rot_mat()
            nose_body = prop.rockets[0].thrust_dir_body if prop.rockets else np.array([0.0, 0.0, 1.0])
            fwd_w = R @ nose_body
            spd = float(np.linalg.norm(body.vel))
            pitch_d = math.degrees(math.asin(float(np.clip(fwd_w[1], -1.0, 1.0))))
            yaw_d = math.degrees(math.atan2(float(fwd_w[0]), float(fwd_w[2])))
            if spd > 1.0:
                v_u = body.vel / spd
                aoa_d = math.degrees(math.acos(float(np.clip(np.dot(fwd_w, v_u), -1.0, 1.0))))
            else:
                aoa_d = 0.0

            fy_cmd = next((v[0] for v in rfin_in.values()), 0.0)
            fp_cmd = next((v[1] for v in rfin_in.values()), 0.0)

            t_list.append(sim_t)
            pos_list.append(body.pos.copy())
            vel_list.append(body.vel.copy())
            spd_list.append(spd)
            pitch_list.append(pitch_d)
            yaw_list.append(yaw_d)
            aoa_list.append(aoa_d)
            thr_list.append(pdiag["thrust_n"])
            drag_list.append(adiag["drag_n"])
            lift_list.append(adiag["lift_n"])
            rfuel_list.append(pdiag["rocket_fuel_frac"])
            drps_list.append(pdiag["diesel_rps"])
            dtemp_list.append(pdiag["diesel_temp_c"])
            dafr_list.append(pdiag["diesel_afr"])
            boost_list.append(pdiag["supercharger_boost"])
            gsw_list.append(pdiag["generator_sw"])
            grps_list.append(pdiag["generator_rps"])
            jrps_list.append(pdiag["jet_rps"])
            sp_list.append(pdiag["steam_pressure_bar"])
            srps_list.append(pdiag["steam_rps"])
            rlock_list.append(bool(ldiag["radar_locked"]))
            fy_list.append(fy_cmd)
            fp_list.append(fp_cmd)

            # 6. Continuous segment-to-target closest-approach & impact check (no tunneling at high speed!)
            seg = body.pos - prev_pos
            seg_len2 = float(np.dot(seg, seg))
            for tgt in targets:
                if seg_len2 > 1e-12:
                    s = float(np.clip(np.dot(tgt.pos - prev_pos, seg) / seg_len2, 0.0, 1.0))
                    closest_pt = prev_pos + s * seg
                else:
                    closest_pt = body.pos
                d = float(np.linalg.norm(closest_pt - tgt.pos))
                if min_t_dist is None or d < min_t_dist:
                    min_t_dist = d
                if d <= tgt.radius_m and not hit_target:
                    hit_target = True
                    hit_target_id = tgt.target_id
                    impact_time = sim_t
                    impact_pos = (float(closest_pt[0]), float(closest_pt[1]), float(closest_pt[2]))
                    impact_speed = spd

            if hit_target and cfg.stop_on_target_hit:
                break

            # Ground impact stop (for missiles / ballistic tests)
            if cfg.stop_on_ground_impact and left_ground and body.pos[1] <= cfg.ground_y:
                # Linear interpolate exact ground crossing
                if prev_pos[1] > cfg.ground_y and prev_pos[1] != body.pos[1]:
                    frac = (prev_pos[1] - cfg.ground_y) / (prev_pos[1] - body.pos[1])
                    gp = prev_pos + frac * (body.pos - prev_pos)
                    pos_list[-1] = gp
                    impact_pos = (float(gp[0]), float(gp[1]), float(gp[2]))
                else:
                    impact_pos = (float(body.pos[0]), float(body.pos[1]), float(body.pos[2]))
                impact_time = sim_t
                impact_speed = spd
                break

        pos_arr = np.array(pos_list, dtype=np.float64)
        vel_arr = np.array(vel_list, dtype=np.float64)
        horiz_d = np.hypot(pos_arr[:, 0] - p0[0], pos_arr[:, 2] - p0[2])
        burnout = prop.rockets[0].burnout_time_s if prop.rockets else None

        tgt_snaps = [
            {"id": t.target_id, "pos": [round(float(x), 2) for x in t.pos], "radius_m": t.radius_m}
            for t in targets
        ]

        return SimResult(
            vehicle_name=self.model.name,
            dt=dt,
            ticks=len(t_list),
            times=np.array(t_list, dtype=np.float64),
            pos=pos_arr,
            vel=vel_arr,
            speed=np.array(spd_list, dtype=np.float64),
            pitch_deg=np.array(pitch_list, dtype=np.float64),
            yaw_deg=np.array(yaw_list, dtype=np.float64),
            aoa_deg=np.array(aoa_list, dtype=np.float64),
            thrust_n=np.array(thr_list, dtype=np.float64),
            drag_n=np.array(drag_list, dtype=np.float64),
            lift_n=np.array(lift_list, dtype=np.float64),
            rocket_fuel=np.array(rfuel_list, dtype=np.float64),
            diesel_rps=np.array(drps_list, dtype=np.float64),
            diesel_temp_c=np.array(dtemp_list, dtype=np.float64),
            jet_rps=np.array(jrps_list, dtype=np.float64),
            steam_pressure_bar=np.array(sp_list, dtype=np.float64),
            steam_rps=np.array(srps_list, dtype=np.float64),
            radar_locked=np.array(rlock_list, dtype=bool),
            fin_yaw=np.array(fy_list, dtype=np.float64),
            fin_pitch=np.array(fp_list, dtype=np.float64),
            diesel_afr=np.array(dafr_list, dtype=np.float64),
            supercharger_boost=np.array(boost_list, dtype=np.float64),
            generator_sw=np.array(gsw_list, dtype=np.float64),
            generator_rps=np.array(grps_list, dtype=np.float64),
            max_range_m=float(horiz_d.max()) if len(horiz_d) else 0.0,
            max_alt_m=float(pos_arr[:, 1].max()) if len(pos_arr) else 0.0,
            max_speed_ms=float(max(spd_list)) if spd_list else 0.0,
            burnout_time_s=burnout,
            flight_time_s=float(t_list[-1]) if t_list else 0.0,
            min_target_dist_m=min_t_dist,
            hit_target=hit_target,
            hit_target_id=hit_target_id,
            impact_time_s=impact_time,
            impact_pos=impact_pos,
            impact_speed_ms=impact_speed,
            target_snapshots=tgt_snaps,
        )


def render_telemetry_plot(res: SimResult, out_path: str | Path, dpi: int = 150) -> Path:
    """Render a 2x2 flight / propulsion telemetry engineering chart PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bg = "#0b1120"
    pbg = "#111827"
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=dpi, facecolor=bg)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.07, wspace=0.22, hspace=0.28)

    hit_s = f" | HIT ({res.min_target_dist_m:.2f}m)" if res.hit_target else (
        f" | Miss {res.min_target_dist_m:.2f}m" if res.min_target_dist_m is not None else ""
    )
    fig.suptitle(
        f"60Hz Physics & Lua Co-Simulation — {res.vehicle_name} | Range {res.max_range_m:.0f}m | MaxAlt {res.max_alt_m:.0f}m | MaxSpd {res.max_speed_ms:.1f}m/s{hit_s}",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.96,
    )

    def style_ax(ax: plt.Axes, title: str, xl: str, yl: str) -> None:
        ax.set_facecolor(pbg)
        ax.set_title(title, color="#f1f5f9", fontsize=10, fontweight="bold", pad=6)
        ax.set_xlabel(xl, color="#94a3b8", fontsize=8.5)
        ax.set_ylabel(yl, color="#94a3b8", fontsize=8.5)
        ax.grid(True, color="#334155", linestyle="--", linewidth=0.5, alpha=0.6)
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    horiz = np.hypot(res.pos[:, 0] - res.pos[0, 0], res.pos[:, 2] - res.pos[0, 2])

    # 1. Trajectory Profile: Altitude vs Horizontal Range
    ax0 = axes[0, 0]
    ax0.plot(horiz, res.pos[:, 1], color="#38bdf8", lw=2.2, label="Flight Path")
    if res.burnout_time_s is not None:
        bi = int(np.argmin(np.abs(res.times - res.burnout_time_s)))
        ax0.scatter([horiz[bi]], [res.pos[bi, 1]], color="#f97316", s=65, zorder=6, label=f"Burnout ({res.burnout_time_s:.2f}s)")
    if np.any(res.radar_locked):
        li = int(np.argmax(res.radar_locked))
        ax0.scatter([horiz[li]], [res.pos[li, 1]], color="#a855f7", s=65, zorder=6, label=f"Radar Lock ({res.times[li]:.2f}s)")
    for ts in res.target_snapshots:
        tr = math.hypot(ts["pos"][0] - res.pos[0, 0], ts["pos"][2] - res.pos[0, 2])
        ax0.scatter([tr], [ts["pos"][1]], color="#ef4444", marker="X", s=110, zorder=8, label=f"Target ({tr:.0f}m)")
    style_ax(ax0, "Trajectory Profile (Altitude vs Horizontal Range)", "Horizontal Range [m]", "Altitude Y [m]")
    ax0.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)

    # 2. Speed, Thrust & Drag vs Time
    ax1 = axes[0, 1]
    ax1.plot(res.times, res.speed, color="#22c55e", lw=2.0, label="Speed [m/s]")
    ax1_r = ax1.twinx()
    ax1_r.plot(res.times, res.thrust_n / 1000.0, color="#f97316", lw=1.6, linestyle="--", label="Thrust [kN]")
    ax1_r.plot(res.times, res.drag_n / 1000.0, color="#ef4444", lw=1.4, linestyle=":", label="Drag [kN]")
    ax1_r.set_ylabel("Force [kN]", color="#f97316", fontsize=8.5)
    ax1_r.tick_params(colors="#f97316", labelsize=8)
    style_ax(ax1, "Speed, Thrust & Aerodynamic Drag", "Time [s]", "Speed [m/s]")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)

    # 3. Pitch, AoA & Lua Fin Commands
    ax2 = axes[1, 0]
    ax2.plot(res.times, res.pitch_deg, color="#38bdf8", lw=1.8, label="Pitch [deg]")
    ax2.plot(res.times, res.aoa_deg, color="#eab308", lw=1.4, label="AoA [deg]")
    ax2_r = ax2.twinx()
    ax2_r.plot(res.times, res.fin_pitch, color="#ec4899", lw=1.2, alpha=0.85, label="Fin Pitch Cmd")
    ax2_r.plot(res.times, res.fin_yaw, color="#a855f7", lw=1.2, alpha=0.85, label="Fin Yaw Cmd")
    ax2_r.set_ylim(-1.15, 1.15)
    ax2_r.set_ylabel("Fin Cmd [-1..1]", color="#ec4899", fontsize=8.5)
    ax2_r.tick_params(colors="#ec4899", labelsize=8)
    style_ax(ax2, "Attitude (Pitch / AoA) & Lua Control Commands", "Time [s]", "Angle [deg]")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)

    # 4. Top-Down Ground Track OR Propulsion State (Diesel/Jet/Steam/Fuel)
    ax3 = axes[1, 1]
    if float(res.diesel_rps.max()) > 0.1 or float(res.jet_rps.max()) > 0.1 or float(res.steam_pressure_bar.max()) > 0.05:
        if float(res.diesel_rps.max()) > 0.1:
            ax3.plot(res.times, res.diesel_rps, color="#f97316", lw=2.0, label="Diesel RPS")
            ax3.plot(res.times, res.diesel_temp_c / 5.0, color="#ef4444", lw=1.4, linestyle="--", label="Temp/5 [degC]")
        if float(res.jet_rps.max()) > 0.1:
            ax3.plot(res.times, res.jet_rps, color="#ef4444", lw=2.0, label="Jet RPS")
        if float(res.steam_pressure_bar.max()) > 0.05:
            ax3.plot(res.times, res.steam_pressure_bar, color="#38bdf8", lw=2.0, label="Steam Pressure [bar]")
            ax3.plot(res.times, res.steam_rps, color="#22c55e", lw=1.8, label="Steam RPS")
        style_ax(ax3, "Propulsion State (RPS / Pressure / Temp)", "Time [s]", "RPS / bar")
    else:
        ax3.plot(res.pos[:, 0], res.pos[:, 2], color="#38bdf8", lw=2.0, label="Ground Track (X-Z)")
        for ts in res.target_snapshots:
            ax3.scatter([ts["pos"][0]], [ts["pos"][2]], color="#ef4444", marker="X", s=110, zorder=8, label=f"Target {ts['id']}")
        ax3.scatter([res.pos[0, 0]], [res.pos[0, 2]], color="#22c55e", s=70, zorder=7, label="Launch")
        style_ax(ax3, "Top-Down Ground Track (X vs Z)", "East X [m]", "North Z [m]")
    ax3.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)

    fig.savefig(out, dpi=dpi, facecolor=bg)
    plt.close(fig)
    return out


def export_trajectory_3d_html(
    res: SimResult,
    out_path: str | Path,
    embed_mode: bool = False,
    canvas_height: int = 380,
) -> Path:
    """Export an offline zero-CDN interactive 3D flight trajectory replay viewer (Canvas2D/orbit)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Decimate smoothly to <= 400 samples for ultra-snappy UI
    step = max(1, len(res.times) // 360)
    idx = np.arange(0, len(res.times), step)
    if idx[-1] != len(res.times) - 1:
        idx = np.append(idx, len(res.times) - 1)

    pts = [[round(float(res.pos[i, 0]), 2), round(float(res.pos[i, 1]), 2), round(float(res.pos[i, 2]), 2)] for i in idx]
    spds = [round(float(res.speed[i]), 1) for i in idx]
    ts = [round(float(res.times[i]), 2) for i in idx]
    rlock = [bool(res.radar_locked[i]) for i in idx]
    burn_i = -1
    if res.burnout_time_s is not None:
        burn_i = int(np.argmin(np.abs(np.array(ts) - res.burnout_time_s)))

    payload = {
        "summary": res.summary_dict(),
        "pts": pts,
        "spds": spds,
        "ts": ts,
        "rlock": rlock,
        "burnIdx": burn_i,
        "targets": res.target_snapshots,
    }
    pjson = json.dumps(payload, separators=(",", ":"))
    page_css = (
        "body{margin:0;font-family:var(--font-sans,system-ui,sans-serif);color:var(--foreground,#e2e8f0);}"
        if embed_mode
        else ":root{--background:#0b1120;--foreground:#e2e8f0;--card:#111827;--muted:#1e293b;--border:#334155;--primary:#38bdf8;--success:#22c55e;--destructive:#ef4444;--warning:#f59e0b;--radius:10px;--font-sans:system-ui,sans-serif;--font-mono:ui-monospace,monospace;}body{margin:0;padding:16px;background:var(--background);color:var(--foreground);font-family:var(--font-sans);}"
    )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>3D Trajectory — {res.vehicle_name}</title>
<style>
*{{box-sizing:border-box;}}{page_css}
.wrap{{width:100%;display:flex;flex-direction:column;gap:8px;}}
.bar{{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:8px 12px;background:var(--card,#111827);border:1px solid var(--border,#334155);border-radius:var(--radius,10px);font-size:12px;}}
.pill{{padding:2px 8px;border-radius:999px;font-family:var(--font-mono,monospace);font-size:11px;background:var(--muted,#1e293b);border:1px solid var(--border,#334155);}}
.pill.hit{{border-color:var(--success,#22c55e);color:var(--success,#22c55e);}}
.pill.miss{{border-color:var(--warning,#f59e0b);color:var(--warning,#f59e0b);}}
.btn{{cursor:pointer;padding:4px 10px;font-size:11.5px;font-weight:600;border-radius:6px;border:1px solid var(--border,#334155);background:var(--muted,#1e293b);color:var(--foreground,#e2e8f0);}}
.btn.active{{background:var(--primary,#38bdf8);color:#0b1120;border-color:var(--primary,#38bdf8);}}
.vp{{position:relative;width:100%;height:{canvas_height}px;background:#0b1220;border:1px solid var(--border,#334155);border-radius:var(--radius,10px);overflow:hidden;user-select:none;}}
canvas{{display:block;width:100%;height:100%;}}
.hud{{position:absolute;left:10px;bottom:8px;font-family:var(--font-mono,monospace);font-size:11px;color:#cbd5e1;background:rgba(11,17,32,0.78);padding:4px 8px;border-radius:6px;}}
.scrub{{display:flex;align-items:center;gap:8px;padding:6px 12px;background:var(--card,#111827);border:1px solid var(--border,#334155);border-radius:var(--radius,10px);font-size:11.5px;font-family:var(--font-mono,monospace);}}
input[type=range]{{flex:1;accent-color:var(--primary,#38bdf8);}}
</style></head><body>
<div class="wrap">
  <div class="bar">
    <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
      <b>{res.vehicle_name}</b>
      <span class="pill" id="st-badge"></span>
      <span class="pill" id="st-meta"></span>
    </div>
    <div style="display:flex;gap:5px;">
      <button class="btn" data-v="iso">Iso</button>
      <button class="btn" data-v="side">Side</button>
      <button class="btn" data-v="top">Top</button>
      <button class="btn" id="btn-play">Replay</button>
    </div>
  </div>
  <div class="vp" id="vp"><canvas id="c"></canvas><div class="hud" id="hud"></div></div>
  <div class="scrub"><span id="t-cur">0.00s</span><input type="range" id="sl" min="0" max="{len(pts)-1}" value="{len(pts)-1}"/><span id="t-end">{ts[-1]:.2f}s</span></div>
</div>
<script>
(() => {{
  const D = {pjson};
  const S = D.summary;
  const sb = document.getElementById('st-badge');
  if (S.hit_target) {{ sb.className='pill hit'; sb.textContent=`DIRECT HIT (${{S.min_target_dist_m}}m)`; }}
  else if (S.min_target_dist_m !== null) {{ sb.className='pill miss'; sb.textContent=`CPA ${{S.min_target_dist_m}}m`; }}
  else {{ sb.className='pill'; sb.textContent=`RANGE ${{S.max_range_m}}m`; }}
  const burnStr = S.burnout_time_s !== null ? `Burnout ${{S.burnout_time_s}}s` : `Flight ${{S.flight_time_s}}s`;
  document.getElementById('st-meta').textContent = `MaxAlt ${{S.max_alt_m}}m · MaxSpd ${{S.max_speed_ms}}m/s · ${{burnStr}}`;

  // Compute scene center & scale in RH display (wx=x, wy=y, wz=-z)
  const pts = D.pts.map(p => [p[0], p[1], -p[2]]);
  const tgts = D.targets.map(t => ({{...t, p:[t.pos[0], t.pos[1], -t.pos[2]]}}));
  let x0=1e9,x1=-1e9,y0=0,y1=10,z0=1e9,z1=-1e9;
  pts.concat(tgts.map(t=>t.p)).forEach(p=>{{x0=Math.min(x0,p[0]);x1=Math.max(x1,p[0]);y0=Math.min(y0,p[1]);y1=Math.max(y1,p[1]);z0=Math.min(z0,p[2]);z1=Math.max(z1,p[2]);}});
  const ctr = [(x0+x1)/2, (y0+y1)/2, (z0+z1)/2];
  const rad = Math.max(50, Math.hypot(x1-x0, y1-y0, z1-z0)*0.55);

  const vp = document.getElementById('vp'), cv = document.getElementById('c'), ctx = cv.getContext('2d');
  const sl = document.getElementById('sl'), hud = document.getElementById('hud'), tCur = document.getElementById('t-cur');
  const st = {{ az: 0.92, el: 0.30, dist: rad*2.2, cur: pts.length-1, play: false }};

  function proj(p, W, H) {{
    const ce=Math.cos(st.el), se=Math.sin(st.el), sa=Math.sin(st.az), ca=Math.cos(st.az);
    const vx=ce*sa, vy=se, vz=ce*ca;
    const rx=vz, ry=0, rz=-vx, rl=Math.hypot(rx,rz)||1;
    const R=[rx/rl, 0, rz/rl];
    const U=[vy*R[2]-vz*R[1], vz*R[0]-vx*R[2], vx*R[1]-vy*R[0]];
    const dx=p[0]-ctr[0], dy=p[1]-ctr[1], dz=p[2]-ctr[2];
    const px=dx*R[0]+dy*R[1]+dz*R[2], py=dx*U[0]+dy*U[1]+dz*U[2], pz=dx*vx+dy*vy+dz*vz;
    const dep = Math.max(10, st.dist - pz);
    const f = Math.min(W, H) * 0.95 * (st.dist / dep) / (rad * 2.1);
    return [W*0.5 + px*f, H*0.56 - py*f];
  }}

  function draw() {{
    const r = vp.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio||1, 2);
    const W = Math.max(100, (r.width*dpr)|0), H = Math.max(100, (r.height*dpr)|0);
    if (cv.width!==W || cv.height!==H) {{ cv.width=W; cv.height=H; }}
    ctx.fillStyle='#0b1220'; ctx.fillRect(0,0,W,H);

    // Ground grid (200m steps)
    const gStep = rad > 600 ? 250 : 100;
    const gx0 = Math.floor((ctr[0]-rad*1.4)/gStep)*gStep, gx1 = Math.ceil((ctr[0]+rad*1.4)/gStep)*gStep;
    const gz0 = Math.floor((ctr[2]-rad*1.4)/gStep)*gStep, gz1 = Math.ceil((ctr[2]+rad*1.4)/gStep)*gStep;
    ctx.strokeStyle='rgba(148,163,184,0.14)'; ctx.lineWidth=1; ctx.beginPath();
    for (let x=gx0; x<=gx1; x+=gStep) {{ const a=proj([x,0,gz0],W,H), b=proj([x,0,gz1],W,H); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); }}
    for (let z=gz0; z<=gz1; z+=gStep) {{ const a=proj([gx0,0,z],W,H), b=proj([gx1,0,z],W,H); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); }}
    ctx.stroke();

    // Ground shadow
    ctx.strokeStyle='rgba(56,189,248,0.22)'; ctx.lineWidth=1.5*dpr; ctx.beginPath();
    for (let i=0;i<=st.cur;i++) {{ const s=proj([pts[i][0],0,pts[i][2]],W,H); if(i===0) ctx.moveTo(s[0],s[1]); else ctx.lineTo(s[0],s[1]); }}
    ctx.stroke();

    // Faint full trajectory preview ghost
    ctx.strokeStyle='rgba(148,163,184,0.22)'; ctx.lineWidth=1.2*dpr; ctx.setLineDash([4*dpr, 4*dpr]); ctx.beginPath();
    for (let i=0;i<pts.length;i++) {{ const s=proj(pts[i],W,H); if(i===0) ctx.moveTo(s[0],s[1]); else ctx.lineTo(s[0],s[1]); }}
    ctx.stroke(); ctx.setLineDash([]);

    // 3D Flight arc (boost=orange, cruise=cyan, radar-lock=purple)
    ctx.lineWidth=2.6*dpr;
    for (let i=1;i<=st.cur;i++) {{
      const a=proj(pts[i-1],W,H), b=proj(pts[i],W,H);
      ctx.strokeStyle = D.rlock[i] ? '#a855f7' : ((D.burnIdx<0 || i<=D.burnIdx) ? '#f97316' : '#38bdf8');
      ctx.beginPath(); ctx.moveTo(a[0],a[1]); ctx.lineTo(b[0],b[1]); ctx.stroke();
    }}

    // Launch marker
    const lp = proj(pts[0],W,H);
    ctx.fillStyle='#22c55e'; ctx.beginPath(); ctx.arc(lp[0],lp[1],5*dpr,0,6.28); ctx.fill();
    ctx.font=`bold ${{10*dpr}}px ui-monospace,monospace`; ctx.fillText('VLS LAUNCH', lp[0]+7*dpr, lp[1]-5*dpr);

    // Burnout marker
    if (D.burnIdx>0 && st.cur>=D.burnIdx) {{
      const bp = proj(pts[D.burnIdx],W,H);
      ctx.fillStyle='#f97316'; ctx.beginPath(); ctx.arc(bp[0],bp[1],4.5*dpr,0,6.28); ctx.fill();
      ctx.fillText('BURNOUT', bp[0]+6*dpr, bp[1]-5*dpr);
    }}

    // Targets
    tgts.forEach(t => {{
      const tp = proj(t.p,W,H);
      ctx.fillStyle='#ef4444'; ctx.strokeStyle='#fff'; ctx.lineWidth=1.6*dpr;
      ctx.beginPath(); ctx.arc(tp[0],tp[1],6.5*dpr,0,6.28); ctx.fill(); ctx.stroke();
      ctx.fillStyle='#fca5a5'; ctx.fillText(`TARGET (${{Math.round(Math.hypot(t.pos[0],t.pos[2]))}}m)`, tp[0]+9*dpr, tp[1]-5*dpr);
    }});

    // Current missile dot
    const cp = proj(pts[st.cur],W,H);
    ctx.fillStyle='#ffffff'; ctx.strokeStyle='#38bdf8'; ctx.lineWidth=2*dpr;
    ctx.beginPath(); ctx.arc(cp[0],cp[1],5*dpr,0,6.28); ctx.fill(); ctx.stroke();

    const p0 = D.pts[st.cur];
    tCur.textContent = `${{D.ts[st.cur].toFixed(2)}}s`;
    hud.textContent = `t=${{D.ts[st.cur].toFixed(2)}}s | Pos=(${{p0[0]}}, ${{p0[1]}}, ${{p0[2]}})m | Spd=${{D.spds[st.cur]}}m/s | ${{D.rlock[st.cur]?'RADAR LOCK':'INS/MIDCOURSE'}}`;
  }}

  let drag=false,lx=0,ly=0;
  vp.addEventListener('pointerdown', e=>{{drag=true;lx=e.clientX;ly=e.clientY;vp.setPointerCapture(e.pointerId);}});
  vp.addEventListener('pointermove', e=>{{if(!drag)return; st.az-=(e.clientX-lx)*0.008; st.el=Math.max(0.05,Math.min(1.48,st.el+(e.clientY-ly)*0.008)); lx=e.clientX; ly=e.clientY; draw();}});
  vp.addEventListener('pointerup', ()=>{{drag=false;}});
  vp.addEventListener('wheel', e=>{{e.preventDefault(); st.dist=Math.max(rad*0.4,Math.min(rad*8,st.dist*(e.deltaY>0?1.12:0.89))); draw();}},{{passive:false}});
  sl.addEventListener('input', ()=>{{st.play=false; document.getElementById('btn-play').textContent='Replay'; document.getElementById('btn-play').classList.remove('active'); st.cur=Number(sl.value); draw();}});
  document.getElementById('btn-play').addEventListener('click', (e)=>{{
    st.play=!st.play;
    if (st.play && st.cur >= pts.length - 2) st.cur = 0;
    e.target.textContent=st.play?'Pause':'Replay';
    e.target.classList.toggle('active',st.play);
  }});
  const views={{iso:[0.92,0.30], side:[1.57,0.06], top:[0.0,1.46]}};
  document.querySelectorAll('[data-v]').forEach(b=>b.addEventListener('click', ()=>{{const v=views[b.dataset.v]; st.az=v[0]; st.el=v[1]; st.dist=rad*2.2; draw();}}));

  let last=0;
  function anim(ts) {{
    if (st.play && ts-last>33) {{ last=ts; st.cur=(st.cur+2)%pts.length; sl.value=st.cur; draw(); }}
    requestAnimationFrame(anim);
  }}
  draw(); requestAnimationFrame(anim);
}})();
</script></body></html>"""
    out.write_text(html, encoding="utf-8")
    return out
