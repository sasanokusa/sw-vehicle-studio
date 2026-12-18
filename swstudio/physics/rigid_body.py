"""6-DOF rigid body physics in Stormworks coordinate conventions.

Coordinate conventions (verified directly against Stormworks XML & `physics_sensor`):
  - World & body frame: +X = Right (East), +Y = Up, +Z = Forward (North)
  - 1 voxel = 0.25 meters
  - `physics_sensor` Euler angles (ex, ey, ez) satisfy:
        v_world = Rz(ez) @ Ry(ey) @ Rx(ex) @ v_body
    where Rx, Ry, Rz are standard right-handed rotation matrices:
        Rx(a) = [[1, 0, 0], [0, c, -s], [0, s, c]]
        Ry(a) = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        Rz(a) = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
  - Fixed simulation tick: 60 Hz (`dt = 1/60` s), vehicle gravity = 10.0 m/s^2.
"""
from __future__ import annotations

import math
from itertools import product
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..definitions import DefinitionCatalog
from ..model import PlacedPart, VehicleModel
from ..orientation import add, apply_rt


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def euler_xyz_to_mat(ex: float, ey: float, ez: float) -> np.ndarray:
    """Stormworks `physics_sensor` rotation matrix: R = Rz(ez) @ Ry(ey) @ Rx(ex)."""
    return rot_z(ez) @ rot_y(ey) @ rot_x(ex)


def mat_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    """Invert R = Rz(ez) @ Ry(ey) @ Rx(ex) -> (ex, ey, ez) in radians.

    In R = Rz(ez) @ Ry(ey) @ Rx(ex):
      R[2, 0] = -sin(ey)
      R[2, 1] = cos(ey) * sin(ex)
      R[2, 2] = cos(ey) * cos(ex)
      R[1, 0] = cos(ey) * sin(ez)
      R[0, 0] = cos(ey) * cos(ez)
    """
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ey = math.asin(sy)
    if abs(abs(sy) - 1.0) < 1e-6:
        # Gimbal lock at ey = +/- pi/2
        ez = 0.0
        ex = math.atan2(-R[1, 2], R[1, 1])
    else:
        ex = math.atan2(R[2, 1], R[2, 2])
        ez = math.atan2(R[1, 0], R[0, 0])
    return (ex, ey, ez)


def quat_from_mat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix R to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def mat_from_quat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 body-to-world rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


@dataclass
class MassProperties:
    total_mass: float
    com_m: np.ndarray          # (3,) CoM in vehicle local voxel-meter frame
    inertia_body: np.ndarray   # (3, 3) Inertia tensor about CoM [kg*m^2]
    inertia_inv: np.ndarray    # (3, 3) Inverse inertia tensor
    bbox_min_m: np.ndarray     # (3,)
    bbox_max_m: np.ndarray     # (3,)
    voxel_centers_m: Optional[np.ndarray] = None


def compute_mass_properties(
    parts: List[PlacedPart],
    catalog: DefinitionCatalog,
    extra_part_mass: Optional[Dict[str, float]] = None,
) -> MassProperties:
    """Compute exact 3D mass, Center of Mass, and 3x3 inertia tensor from all voxels."""
    pts: List[np.ndarray] = []
    masses: List[float] = []
    extra = extra_part_mass or {}

    for p in parts:
        if p.def_id == "microprocessor" and p.mc is not None:
            lvox = [(ix, 0, iz) for ix in range(p.mc.width) for iz in range(p.mc.length)]
            pmass = float(max(1, len(lvox)))
        else:
            try:
                pd = catalog.get(p.def_id)
                lvox = [v.pos for v in pd.voxels]
                pmass = float(pd.mass)
            except KeyError:
                lvox = [(0, 0, 0)]
                pmass = 1.0
        pmass = max(0.05, pmass + extra.get(p.part_id, 0.0))
        if not lvox:
            lvox = [(0, 0, 0)]
        vm = pmass / len(lvox)
        for lv in lvox:
            wp = add(p.pos, apply_rt(p.r, p.t, lv))
            pts.append(np.array([wp[0] * 0.25, wp[1] * 0.25, wp[2] * 0.25], dtype=np.float64))
            masses.append(vm)

    if not pts:
        eye = np.eye(3, dtype=np.float64)
        z = np.zeros(3, dtype=np.float64)
        return MassProperties(1.0, z, eye, eye, z, z)

    P = np.stack(pts, axis=0)          # (N, 3)
    M = np.array(masses, dtype=np.float64)
    total_mass = float(M.sum())
    com = (P * M[:, None]).sum(axis=0) / total_mass

    # Parallel Axis Theorem + intrinsic 0.25m cube inertia (m * s^2 / 6)
    rel = P - com[None, :]
    s2_6 = (0.25 ** 2) / 6.0
    I = np.zeros((3, 3), dtype=np.float64)
    r2 = np.sum(rel * rel, axis=1)
    for i in range(3):
        I[i, i] = float(np.sum(M * (r2 - rel[:, i] ** 2 + s2_6)))
        for j in range(i + 1, 3):
            val = float(-np.sum(M * rel[:, i] * rel[:, j]))
            I[i, j] = val
            I[j, i] = val

    # Numerical floor to prevent singular inertia on 1-voxel/needle bodies
    min_i = max(0.02, total_mass * 0.008)
    for i in range(3):
        if I[i, i] < min_i:
            I[i, i] = min_i
    I_inv = np.linalg.inv(I)

    return MassProperties(
        total_mass=total_mass,
        com_m=com,
        inertia_body=I,
        inertia_inv=I_inv,
        voxel_centers_m=P,
        bbox_min_m=P.min(axis=0) - 0.125,
        bbox_max_m=P.max(axis=0) + 0.125,
    )


@dataclass
class RigidBody6DoF:
    """6-DOF rigid body state & integrator."""
    mass_props: MassProperties
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))      # World CoM pos [m]
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))      # World CoM vel [m/s]
    quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    omega_body: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))  # Body angular vel [rad/s]
    force_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    torque_body: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    grounded: bool = False
    frozen: bool = False

    def rot_mat(self) -> np.ndarray:
        """Body-to-world 3x3 rotation matrix."""
        return mat_from_quat(self.quat)

    def clear_accumulators(self) -> None:
        self.force_world[:] = 0.0
        self.torque_body[:] = 0.0

    def apply_force_world(self, f_world: np.ndarray, r_rel_body: Optional[np.ndarray] = None) -> None:
        """Apply a world-frame force [N] at body-frame offset r_rel_body from CoM [m]."""
        self.force_world += f_world
        if r_rel_body is not None:
            R = self.rot_mat()
            f_body = R.T @ f_world
            self.torque_body += np.cross(r_rel_body, f_body)

    def apply_force_body(self, f_body: np.ndarray, r_rel_body: Optional[np.ndarray] = None) -> None:
        """Apply a body-frame force [N] at body-frame offset r_rel_body from CoM [m]."""
        R = self.rot_mat()
        self.force_world += R @ f_body
        if r_rel_body is not None:
            self.torque_body += np.cross(r_rel_body, f_body)

    def apply_torque_body(self, tau_body: np.ndarray) -> None:
        self.torque_body += tau_body

    def body_point_to_world(self, r_vehicle_m: np.ndarray) -> np.ndarray:
        """Convert a point in vehicle voxel-meter frame to world coordinates."""
        R = self.rot_mat()
        return self.pos + R @ (r_vehicle_m - self.mass_props.com_m)

    def body_point_vel_world(self, r_rel_body: np.ndarray) -> np.ndarray:
        """World linear velocity of a point at body offset r_rel_body from CoM."""
        R = self.rot_mat()
        return self.vel + R @ np.cross(self.omega_body, r_rel_body)

    def step(self, dt: float, gravity: float = 10.0, ground_y: float = 0.0, allow_ground_contact: bool = True) -> None:
        if self.frozen:
            return
        m = self.mass_props.total_mass
        # Gravity along -Y
        acc = self.force_world / m + np.array([0.0, -gravity, 0.0], dtype=np.float64)
        self.vel += acc * dt
        self.pos += self.vel * dt

        # Rotational Euler equation: I * dw/dt = tau - w x (I * w)
        Iw = self.mass_props.inertia_body @ self.omega_body
        gyro = np.cross(self.omega_body, Iw)
        alpha_body = self.mass_props.inertia_inv @ (self.torque_body - gyro)
        self.omega_body += alpha_body * dt

        # Soft safety clamp on extreme angular rates (numerical stability)
        wmag = float(np.linalg.norm(self.omega_body))
        if wmag > 60.0:
            self.omega_body *= (60.0 / wmag)

        # Exponential map for constant body-frame angular velocity over this tick.
        speed = float(np.linalg.norm(self.omega_body))
        if speed:
            half = 0.5 * dt * speed
            dq = np.empty(4)
            dq[0] = math.cos(half)
            dq[1:] = self.omega_body * (math.sin(half) / speed)
            self.quat = quat_mul(self.quat, dq)
            self.quat /= np.linalg.norm(self.quat)

        self.grounded = False
        if allow_ground_contact:
            self._resolve_ground(ground_y, dt)

    def _resolve_ground(self, ground_y: float, dt: float) -> None:
        props = self.mass_props
        R = self.rot_mat()
        normal = R[1]
        lo = props.bbox_min_m - props.com_m
        hi = props.bbox_max_m - props.com_m
        clearance = self.pos[1] - ground_y
        if clearance + np.minimum(normal * lo, normal * hi).sum() > 1e-9:
            return

        # Only the lowest corners of occupied cells can touch a horizontal plane.
        centers = props.voxel_centers_m
        if centers is None:
            points = np.array(list(product(*zip(lo, hi))))
        else:
            heights = centers @ normal
            bottom = centers[heights <= heights.min() + 1e-9]
            offsets = np.array(list(product(*[
                (-0.125, 0.125) if abs(n) < 1e-10 else (-math.copysign(0.125, n),)
                for n in normal
            ])))
            points = (bottom[:, None, :] + offsets).reshape(-1, 3) - props.com_m
        y = points @ normal
        depth = -clearance - y.min()
        if depth < -1e-9:
            return
        self.pos[1] += max(depth, 0.0)
        self.grounded = True
        contacts = points[y <= y.min() + 1e-9]
        # Bound the manifold size on large flat hulls.
        if len(contacts) > 8:
            angles = np.arange(8) * (math.pi / 4)
            directions = np.outer(np.cos(angles), R[0]) + np.outer(np.sin(angles), R[2])
            contacts = contacts[np.unique(np.argmax(contacts @ directions.T, axis=0))]

        # Project accumulated normal impulses onto the unilateral constraint.
        arms = np.cross(contacts, normal)
        response = arms @ props.inertia_inv.T
        inv_mass = 1.0 / props.total_mass
        effective = 1.0 / (inv_mass + np.sum(arms * response, axis=1))
        impulses = np.zeros(len(arms))
        for _ in range(16):
            for i, arm in enumerate(arms):
                vn = self.vel[1] + arm @ self.omega_body
                delta = max(-impulses[i], -vn * effective[i])
                impulses[i] += delta
                self.vel[1] += delta * inv_mass
                self.omega_body += delta * response[i]

        # Retain the existing rolling and lateral damping on the ground plane.
        if impulses.sum() > 0:
            horizontal = self.vel.copy()
            horizontal[1] = 0
            local = R.T @ horizontal
            local[0] *= max(0.0, 1.0 - 0.08 * dt * 60.0)
            local[2] *= max(0.0, 1.0 - 0.004 * dt * 60.0)
            self.vel[[0, 2]] = (R @ local)[[0, 2]]

    def physics_sensor_channels(
        self,
        sensor_pos_vehicle_m: Optional[np.ndarray] = None,
        sensor_rot_in_body: Optional[np.ndarray] = None,
    ) -> Dict[int, float]:
        """Return exact Stormworks 17-channel `physics_sensor` composite output."""
        R_body = self.rot_mat()
        R_s = R_body if sensor_rot_in_body is None else (R_body @ sensor_rot_in_body)
        if sensor_pos_vehicle_m is not None:
            r_rel = sensor_pos_vehicle_m - self.mass_props.com_m
            p_world = self.pos + R_body @ r_rel
            v_world = self.vel + R_body @ np.cross(self.omega_body, r_rel)
        else:
            p_world = self.pos
            v_world = self.vel

        ex, ey, ez = mat_to_euler_xyz(R_s)
        v_local = R_s.T @ v_world
        # Real Stormworks physics_sensor ch10..12 output WORLD-FRAME angular velocity in turns/sec (rad/s / 2pi)
        w_world = R_body @ self.omega_body
        inv_2pi = 1.0 / (2.0 * math.pi)
        w_turns = w_world * inv_2pi

        abs_v = float(np.linalg.norm(v_world))
        abs_w = float(np.linalg.norm(w_turns))

        # Local Z tilt (forward pitch in turns -0.25..0.25), Local X tilt (right roll in turns)
        fwd_w = R_s[:, 2]
        right_w = R_s[:, 0]
        tilt_z = math.asin(float(np.clip(fwd_w[1], -1.0, 1.0))) * inv_2pi
        tilt_x = math.asin(float(np.clip(right_w[1], -1.0, 1.0))) * inv_2pi
        # Compass heading in turns (-0.5..+0.5): +Z North = 0, +X East = -0.25 (Stormworks compass convention)
        compass = -math.atan2(float(fwd_w[0]), float(fwd_w[2])) * inv_2pi

        return {
            1: float(p_world[0]),
            2: float(p_world[1]),
            3: float(p_world[2]),
            4: float(ex),
            5: float(ey),
            6: float(ez),
            7: float(v_local[0]),
            8: float(v_local[1]),
            9: float(v_local[2]),
            10: float(w_turns[0]),
            11: float(w_turns[1]),
            12: float(w_turns[2]),
            13: abs_v,
            14: abs_w,
            15: float(tilt_z),
            16: float(tilt_x),
            17: float(compass),
        }
