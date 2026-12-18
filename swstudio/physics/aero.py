"""Vectorized Stormworks aerodynamics & control surface model.

Directly implements Stormworks' surface pressure/suction drag model parameterized by
`rom/data/realtime_values/general_debug.txt` (Kerner 2015 surface drag + high-speed
drag ramp above 15 m/s & 50 m/s) plus wings, control fins, control surfaces, and
solid rocket guided fins (`solid_rocket_*_fins`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..definitions import DefinitionCatalog
from ..model import PlacedPart
from ..orientation import Vec3i, add, apply_rt, apply_rt_float
from .constants import CalibratedParams, RealtimeDebugConstants
from .rigid_body import RigidBody6DoF


@dataclass
class AeroWingSurface:
    part_id: str
    def_id: str
    pos_vehicle_m: np.ndarray     # Center in vehicle meters
    local_x_body: np.ndarray      # Unit right/hinge axis in body frame
    local_y_body: np.ndarray      # Unit normal (lift) axis in body frame
    local_z_body: np.ndarray      # Unit chord/forward axis in body frame
    area: float                   # Stormworks rudder_surface_area
    max_deflection_rad: float     # dynamic_max_rotation
    is_wing: bool                 # rudder_type == 1 (fixed wing / dihedral) vs control surface
    is_rocket_fin: bool = False
    rocket_size: str = "small"
    fin_factor: float = 1.0


class AeroModel:
    """Precomputed vectorized exposed-surface + wing/fin aerodynamic evaluator."""

    def __init__(
        self,
        parts: List[PlacedPart],
        catalog: DefinitionCatalog,
        debug_const: RealtimeDebugConstants,
        cal: CalibratedParams,
    ):
        self.dbg = debug_const
        self.cal = cal
        self.wings: List[AeroWingSurface] = []
        self._build_surfaces(parts, catalog)

    def _build_surfaces(self, parts: List[PlacedPart], catalog: DefinitionCatalog) -> None:
        # 1. Collect all occupied solid voxels to find exposed exterior faces
        occ: Dict[Vec3i, PlacedPart] = {}
        for p in parts:
            if p.def_id == "microprocessor" and p.mc is not None:
                lvox = [(ix, 0, iz) for ix in range(p.mc.width) for iz in range(p.mc.length)]
            else:
                try:
                    pd = catalog.get(p.def_id)
                    solid = [v.pos for v in pd.voxels if (v.flags & 1) != 0]
                    lvox = solid if solid else [v.pos for v in pd.voxels]
                except KeyError:
                    lvox = [(0, 0, 0)]
            for lv in lvox:
                wp = add(p.pos, apply_rt(p.r, p.t, lv))
                occ[wp] = p

        # Exposed voxel face centroids (vehicle meters), outward normals, and areas
        face_centers: List[Tuple[float, float, float]] = []
        face_normals: List[Tuple[float, float, float]] = []
        face_areas: List[float] = []
        face_area_base = 0.25 * 0.25  # 0.0625 m^2 per exposed voxel face

        dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        for vpos, p in occ.items():
            # Streamlining reduction for wedges/pyramids/warhead cones & small UI switches/dials
            is_sloped = any(k in p.def_id for k in ("wedge", "pyramid", "nose", "warhead"))
            is_small_ui = any(p.def_id.startswith(k) for k in ("button_", "dial", "sign_"))
            area_scale = 0.20 if is_small_ui else (0.58 if is_sloped else 1.0)
            cx, cy, cz = vpos[0] * 0.25, vpos[1] * 0.25, vpos[2] * 0.25
            for dx, dy, dz in dirs:
                nb = (vpos[0] + dx, vpos[1] + dy, vpos[2] + dz)
                if nb in occ:
                    continue
                face_centers.append((cx + 0.125 * dx, cy + 0.125 * dy, cz + 0.125 * dz))
                face_normals.append((float(dx), float(dy), float(dz)))
                face_areas.append(face_area_base * area_scale)

        if face_centers:
            self.face_centers_m = np.array(face_centers, dtype=np.float64)
            self.face_normals = np.array(face_normals, dtype=np.float64)
            self.face_areas = np.array(face_areas, dtype=np.float64)
        else:
            self.face_centers_m = np.empty((0, 3), dtype=np.float64)
            self.face_normals = np.empty((0, 3), dtype=np.float64)
            self.face_areas = np.empty((0,), dtype=np.float64)

        # 2. Extract wings, control surfaces, control fins, rudders, and solid rocket fins
        for p in parts:
            if p.def_id == "microprocessor":
                continue
            try:
                pd = catalog.get(p.def_id)
            except KeyError:
                continue

            lx = np.array(apply_rt(p.r, p.t, (1, 0, 0)), dtype=np.float64)
            ly = np.array(apply_rt(p.r, p.t, (0, 1, 0)), dtype=np.float64)
            lz = np.array(apply_rt(p.r, p.t, (0, 0, 1)), dtype=np.float64)
            pos_m = np.array([p.pos[0] * 0.25, p.pos[1] * 0.25, p.pos[2] * 0.25], dtype=np.float64)

            if p.def_id in ("solid_rocket_small_fins", "solid_rocket_medium_fins", "solid_rocket_large_fins"):
                sz = "medium" if "medium" in p.def_id else ("large" if "large" in p.def_id else "small")
                ff = float(p.props.get("fin_factor", 1.0))
                self.wings.append(AeroWingSurface(
                    part_id=p.part_id,
                    def_id=p.def_id,
                    pos_vehicle_m=pos_m,
                    local_x_body=lx,
                    local_y_body=ly,  # Rocket longitudinal axis along local +Y
                    local_z_body=lz,
                    area=1.0,
                    max_deflection_rad=0.35,
                    is_wing=False,
                    is_rocket_fin=True,
                    rocket_size=sz,
                    fin_factor=ff,
                ))
            elif pd.part_type == 18 or any(k in p.def_id for k in ("wing_", "control_surface_", "control_fin_", "rudder")):
                # Parse rudder_surface_area & dynamic_max_rotation cleanly from local XML
                xml_p = catalog.paths.definitions_dir / f"{p.def_id}.xml"
                rsa = 4.0
                max_rot = 0.5
                is_wing = "wing" in p.def_id
                if xml_p.is_file():
                    import re
                    raw = xml_p.read_text(encoding="utf-8", errors="replace")
                    m_rsa = re.search(r'rudder_surface_area="([^"]+)"', raw)
                    m_rot = re.search(r'dynamic_max_rotation="([^"]+)"', raw)
                    m_rt = re.search(r'rudder_type="([^"]+)"', raw)
                    if m_rsa:
                        rsa = float(m_rsa.group(1))
                    if m_rot:
                        max_rot = float(m_rot.group(1))
                    if m_rt:
                        is_wing = int(float(m_rt.group(1))) == 1
                self.wings.append(AeroWingSurface(
                    part_id=p.part_id,
                    def_id=p.def_id,
                    pos_vehicle_m=pos_m,
                    local_x_body=lx,
                    local_y_body=ly,
                    local_z_body=lz,
                    area=rsa,
                    max_deflection_rad=max_rot,
                    is_wing=is_wing,
                ))

    def apply_forces(
        self,
        body: RigidBody6DoF,
        wind_world: np.ndarray,
        control_inputs: Dict[str, float],
        rocket_fin_inputs: Dict[str, Tuple[float, float]],
    ) -> Dict[str, float]:
        """Compute & apply aerodynamic drag, lift, stabilization, and control forces.

        Args:
            body: 6-DOF rigid body to accumulate forces/torques onto.
            wind_world: Ambient wind velocity in world frame [m/s].
            control_inputs: `part_id -> deflection (-1..1)` for control surfaces / fins.
            rocket_fin_inputs: `part_id -> (yaw_cmd, pitch_cmd)` in [-1..1] for `solid_rocket_*_fins`.
        """
        R = body.rot_mat()
        v_air_world = body.vel - wind_world
        v_air_body = R.T @ v_air_world
        speed = float(np.linalg.norm(v_air_body))
        dbg = self.dbg
        cal = self.cal

        total_drag_n = 0.0
        total_lift_n = 0.0

        # 1. Surface Pressure & Suction Drag (Stormworks Kerner formula from general_debug.txt)
        if len(self.face_centers_m) > 0 and speed > 1e-4:
            rel_pts = self.face_centers_m - body.mass_props.com_m[None, :]  # (F, 3)
            # Local velocity of each face relative to air in body frame: v_body + omega x r
            v_loc = v_air_body[None, :] + np.cross(body.omega_body[None, :], rel_pts)
            v_mag = np.linalg.norm(v_loc, axis=1)
            valid = v_mag > 1e-4
            if np.any(valid):
                vm = v_mag[valid]
                vn = v_loc[valid] / vm[:, None]
                nrm = self.face_normals[valid]
                area = self.face_areas[valid]
                cos_t = np.sum(vn * nrm, axis=1)

                # Stormworks high-speed drag ramp (air_speed_threshold=15, air_high_speed_threshold=50)
                v_ref = max(0.1, dbg.reference_speed)
                vr = vm / v_ref
                # Smooth high-speed factor scaling (15 -> 50 m/s: 1.0 -> 8.0) + measured Stormworks
                # transonic/high-speed drag ramp above 50 m/s (calibrated to 30 Hz Cal Rocket telemetry)
                hs_t = np.clip(
                    (vm - dbg.air_speed_threshold) / max(1.0, dbg.air_high_speed_threshold - dbg.air_speed_threshold),
                    0.0, 1.0,
                )
                transonic = 1.0 + cal.aero_high_speed_slope * np.maximum(0.0, vm - dbg.air_high_speed_threshold)
                drag_mult = (
                    dbg.air_drag_factor * cal.aero_drag_scale
                    * (1.0 + hs_t * (dbg.air_high_speed_factor_scale - 1.0))
                    * transonic
                )

                f_mag = np.zeros_like(vm)
                # Pressure side (cos_t > 0): pushes opposite normal
                pos_m = cos_t > 0.0
                if np.any(pos_m):
                    c = cos_t[pos_m]
                    f_mag[pos_m] = -(
                        dbg.air_drag_factor_linear_pressure * vr[pos_m]
                        + dbg.air_drag_factor_quadratic_pressure * (vr[pos_m] ** 2)
                    ) * area[pos_m] * (c ** dbg.air_falloff_power_pressure) * drag_mult[pos_m]

                # Suction side (cos_t < 0): pulls along normal
                neg_m = cos_t < 0.0
                if np.any(neg_m):
                    c = -cos_t[neg_m]
                    f_mag[neg_m] = (
                        dbg.air_drag_factor_linear_suction * vr[neg_m]
                        + dbg.air_drag_factor_quadratic_suction * (vr[neg_m] ** 2)
                    ) * area[neg_m] * (c ** dbg.air_falloff_power_suction) * drag_mult[neg_m]

                f_faces = f_mag[:, None] * nrm
                # Tangential viscous skin friction
                v_tan = v_loc[valid] - (np.sum(v_loc[valid] * nrm, axis=1, keepdims=True) * nrm)
                f_visc = -cal.aero_viscous_scale * area[:, None] * v_tan
                f_tot = f_faces + f_visc

                F_body = f_tot.sum(axis=0)
                T_body = np.cross(rel_pts[valid], f_tot).sum(axis=0)
                body.apply_force_body(F_body)
                body.apply_torque_body(T_body)
                total_drag_n = float(-np.dot(F_body, v_air_body / max(speed, 1e-6)))

        # 2. Wings, Control Surfaces, Control Fins, and Solid Rocket Guided Fins
        for w in self.wings:
            r_rel = w.pos_vehicle_m - body.mass_props.com_m
            v_loc = v_air_body + np.cross(body.omega_body, r_rel)
            vm = float(np.linalg.norm(v_loc))
            if vm < 0.2:
                continue

            if w.is_rocket_fin:
                # Solid rocket fin module: longitudinal axis = local +Y; X and Z are lateral fin axes.
                # Yaw cmd (ch 1) steers around local Z / applies lateral force along local X;
                # Pitch cmd (ch 2) steers around local X / applies normal force along local Z.
                yaw_cmd, pitch_cmd = rocket_fin_inputs.get(w.part_id, (0.0, 0.0))
                yaw_cmd = float(np.clip(yaw_cmd, -1.0, 1.0))
                pitch_cmd = float(np.clip(pitch_cmd, -1.0, 1.0))

                # Axial flow speed along missile body (+Y local)
                v_ax = float(np.dot(v_loc, w.local_y_body))
                v_lat_x = float(np.dot(v_loc, w.local_x_body))
                v_lat_z = float(np.dot(v_loc, w.local_z_body))

                k_stab = cal.rocket_fin_stab_scale.get(w.rocket_size, 0.55) * w.fin_factor
                k_ctrl = cal.rocket_fin_ctrl_scale.get(w.rocket_size, 0.42) * w.fin_factor

                # Weathercock stabilizing lateral restoring forces (oppose crossflow velocity)
                q_lin = max(2.0, abs(v_ax))
                fx_stab = -k_stab * q_lin * v_lat_x
                fz_stab = -k_stab * q_lin * v_lat_z

                # Active fin deflection steering force & torque (proportional to dynamic pressure v^2 * max_deflection_rad)
                # At full deflection (cmd=1.0), equilibrium AoA is ~ (k_ctrl / k_stab) * max_deflection_rad (~12-15 deg),
                # giving Stormworks-authentic 6-12G agile guided missile maneuverability.
                q_ctrl = min(vm * vm, 90000.0) * w.max_deflection_rad
                # Verified against real Stormworks solid_rocket_*_fins + radar_advanced_missile Missile Output:
                #   When horizontal (+local_y = +Z fwd, +local_x = +X right, +local_z = -Y down -> -local_z = +Y up):
                #   +Yaw   (ch1 > 0) turns nose (+local_y) toward +local_x (Right)
                #   +Pitch (ch2 > 0) turns nose (+local_y) toward -local_z (Up)
                fx_ctrl = k_ctrl * q_ctrl * yaw_cmd
                fz_ctrl = k_ctrl * q_ctrl * pitch_cmd

                f_stab_vec = fx_stab * w.local_x_body + fz_stab * w.local_z_body
                body.apply_force_body(f_stab_vec, r_rel)

                # Exact right-handed steering torque axes (immune to mirror bitmask t):
                #   axis_yaw   = ly x lx    => axis_yaw   x ly = +lx (turns nose +ly toward +lx)
                #   axis_pitch = ly x (-lz) => axis_pitch x ly = -lz (turns nose +ly toward -lz)
                axis_yaw = np.cross(w.local_y_body, w.local_x_body)
                axis_pitch = np.cross(w.local_z_body, w.local_y_body)
                arm = max(0.5, float(np.linalg.norm(r_rel)))
                tau_steer = (fx_ctrl * arm) * axis_yaw + (fz_ctrl * arm) * axis_pitch
                body.apply_torque_body(tau_steer)
                # Lateral force component of deflected fin (tail kicks opposite nose turn direction)
                body.apply_force_body(-0.25 * (fx_ctrl * w.local_x_body - fz_ctrl * w.local_z_body))
                total_lift_n += float(np.linalg.norm(f_stab_vec))
            else:
                # Standard Stormworks Wing / Control Surface / Control Fin
                # Normal axis = local +Y; flow speed perpendicular to normal generates restoring/lift force
                cmd = float(np.clip(control_inputs.get(w.part_id, 0.0), -1.0, 1.0))
                deflect = cmd * w.max_deflection_rad
                # Effective surface normal rotated around local X (hinge) by deflect
                n_eff = w.local_y_body * math.cos(deflect) + w.local_z_body * math.sin(deflect)
                v_n = float(np.dot(v_loc, n_eff))
                # Stormworks wings also provide mild zero-AoA camber lift along +local_y when moving forward
                v_fwd = float(np.dot(v_loc, w.local_z_body))
                camber = (0.14 * max(0.0, v_fwd)) if (w.is_wing and dbg.apply_lift) else 0.0

                k_area = cal.wing_lift_scale if w.is_wing else cal.control_fin_force_scale
                # Lift/normal force proportional to area * speed * (-v_n + camber)
                f_n = k_area * w.area * dbg.lift_force * vm * (-v_n + camber)
                # Soft cap at extreme hypersonic speeds
                f_n = float(np.clip(f_n, -80000.0, 80000.0))
                f_vec = f_n * n_eff
                body.apply_force_body(f_vec, r_rel)
                total_lift_n += abs(f_n)

        # 3. Mild aerodynamic angular damping proportional to airspeed
        if speed > 0.5:
            damp = -cal.aero_angular_damping * min(speed, 250.0) * body.mass_props.inertia_body.diagonal() * body.omega_body
            body.apply_torque_body(damp)

        return {"drag_n": total_drag_n, "lift_n": total_lift_n, "airspeed_ms": speed}
