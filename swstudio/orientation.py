"""Orientation, rotation matrix, mirror flag, and direction helpers for Stormworks XML.

Stormworks vehicle voxel coordinate system:
  +X = Right (East at spawn)
  +Y = Up
  +Z = Forward (North at spawn)
  1 voxel = 0.25 meters

Rotation matrix `r` in XML is 9 integers stored column-major:
  r = [Xx, Xy, Xz,  Yx, Yy, Yz,  Zx, Zy, Zz]
where:
  local (1,0,0) -> (r[0], r[1], r[2])
  local (0,1,0) -> (r[3], r[4], r[5])
  local (0,0,1) -> (r[6], r[7], r[8])

Mirror bitmask `t`:
  bit 0 (1): flip local X
  bit 1 (2): flip local Y
  bit 2 (4): flip local Z
Applied BEFORE multiplying by `r`.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

Vec3i = Tuple[int, int, int]
Mat3i = Tuple[int, int, int, int, int, int, int, int, int]

IDENTITY_R: Mat3i = (1, 0, 0, 0, 1, 0, 0, 0, 1)

# Native Stormworks vehicle XML serializer omits `<o r="...">` ONLY when the
# rotation matrix equals `(0, 0, 1, -1, 0, 0, 0, -1, 0)` (NOT `IDENTITY_R`!).
# Leaving `r` omitted on an identity-oriented part causes Stormworks to load it
# rotated by SW_XML_OMITTED_R instead of IDENTITY_R.
SW_XML_OMITTED_R: Mat3i = (0, 0, 1, -1, 0, 0, 0, -1, 0)

# Stormworks surface/coupling orientation enum -> local unit normal vector
ORI_TO_VEC: Dict[int, Vec3i] = {
    0: (1, 0, 0),
    1: (-1, 0, 0),
    2: (0, 1, 0),
    3: (0, -1, 0),
    4: (0, 0, 1),
    5: (0, 0, -1),
}

VEC_TO_ORI: Dict[Vec3i, int] = {v: k for k, v in ORI_TO_VEC.items()}

DIR_ALIASES: Dict[str, Vec3i] = {
    "+x": (1, 0, 0), "x": (1, 0, 0), "right": (1, 0, 0), "r": (1, 0, 0), "east": (1, 0, 0), "starboard": (1, 0, 0),
    "-x": (-1, 0, 0), "left": (-1, 0, 0), "l": (-1, 0, 0), "west": (-1, 0, 0), "port": (-1, 0, 0),
    "+y": (0, 1, 0), "y": (0, 1, 0), "up": (0, 1, 0), "u": (0, 1, 0), "top": (0, 1, 0),
    "-y": (0, -1, 0), "down": (0, -1, 0), "d": (0, -1, 0), "bottom": (0, -1, 0),
    "+z": (0, 0, 1), "z": (0, 0, 1), "forward": (0, 0, 1), "front": (0, 0, 1), "fwd": (0, 0, 1), "f": (0, 0, 1), "north": (0, 0, 1), "bow": (0, 0, 1),
    "-z": (0, 0, -1), "back": (0, 0, -1), "backward": (0, 0, -1), "rear": (0, 0, -1), "aft": (0, 0, -1), "b": (0, 0, -1), "south": (0, 0, -1), "stern": (0, 0, -1),
}


def cross(a: Vec3i, b: Vec3i) -> Vec3i:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot(a: Vec3i, b: Vec3i) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def neg(a: Vec3i) -> Vec3i:
    return (-a[0], -a[1], -a[2])


def add(a: Vec3i, b: Vec3i) -> Vec3i:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def parse_dir(spec: str | Sequence[int]) -> Vec3i:
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in DIR_ALIASES:
            return DIR_ALIASES[key]
        raise ValueError(f"Unknown direction string: {spec!r}. Use e.g. '+Z', '-X', 'front', 'up', 'right'.")
    if len(spec) != 3:
        raise ValueError(f"Direction vector must have length 3: {spec!r}")
    v = (int(spec[0]), int(spec[1]), int(spec[2]))
    if v not in VEC_TO_ORI:
        raise ValueError(f"Direction vector must be a cardinal unit vector: {v}")
    return v


def validate_r(r: Sequence[int]) -> Mat3i:
    if len(r) != 9:
        raise ValueError(f"Rotation matrix r must have 9 integers, got {len(r)}")
    m = tuple(int(x) for x in r)
    ex = (m[0], m[1], m[2])
    ey = (m[3], m[4], m[5])
    ez = (m[6], m[7], m[8])
    if ex not in VEC_TO_ORI or ey not in VEC_TO_ORI or ez not in VEC_TO_ORI:
        raise ValueError(f"Rotation matrix columns must be cardinal unit vectors: {m}")
    if dot(ex, ey) != 0 or dot(ey, ez) != 0 or dot(ez, ex) != 0:
        raise ValueError(f"Rotation matrix columns are not orthogonal: {m}")
    if cross(ex, ey) != ez:
        raise ValueError(f"Rotation matrix must be right-handed (det=+1), got det=-1: {m}")
    return m  # type: ignore[return-value]


def r_from_facing_up(facing: str | Sequence[int], up: str | Sequence[int] | None = None) -> Mat3i:
    """Build column-major right-handed matrix r mapping local +Z -> facing, local +Y -> up.

    Note: In Stormworks, local +X = Right, +Y = Up, +Z = Forward (right-handed: X x Y = Z,
    or wait: in vehicle coordinates (+X Right, +Y Up, +Z Forward), check X x Y:
      (1,0,0) x (0,1,0) = (0,0,1) = +Z! So (+X, +Y, +Z) is strictly right-handed!)
    Therefore local +X = cross(up, facing)! Wait: check with up=(0,1,0), facing=(0,0,1):
      cross((0,1,0), (0,0,1)) = (1*1 - 0, 0 - 0, 0 - 0) = (1, 0, 0) = +X! Exact!
    """
    ez = parse_dir(facing)
    if up is None:
        ey = (0, 1, 0) if ez[1] == 0 else (0, 0, -1 if ez[1] > 0 else 1)
    else:
        ey = parse_dir(up)
    if dot(ez, ey) != 0:
        raise ValueError(f"'facing' ({ez}) and 'up' ({ey}) must be perpendicular!")
    ex = cross(ey, ez)
    return validate_r((ex[0], ex[1], ex[2], ey[0], ey[1], ey[2], ez[0], ez[1], ez[2]))


def _rot_axis_90(v: Vec3i, axis: int, steps: int) -> Vec3i:
    x, y, z = v
    s = steps % 4
    for _ in range(s):
        if axis == 0:    # +X right-hand: Y -> Z, Z -> -Y
            x, y, z = x, -z, y
        elif axis == 1:  # +Y right-hand: Z -> X, X -> -Z
            x, y, z = z, y, -x
        else:            # +Z right-hand: X -> Y, Y -> -X
            x, y, z = -y, x, z
    return (x, y, z)


def r_from_rot_deg(rot_deg: Sequence[int | float]) -> Mat3i:
    """Build matrix from 90-degree Euler steps [rx, ry, rz] (applied X, then Y, then Z)."""
    if len(rot_deg) != 3:
        raise ValueError(f"rot must be [rx, ry, rz] in multiples of 90 deg, got {rot_deg}")
    steps = []
    for a in rot_deg:
        if abs(a % 90) > 1e-6:
            raise ValueError(f"Rotation angle must be a multiple of 90 degrees, got {a}")
        steps.append(int(round(a / 90.0)) % 4)
    cols = []
    for basis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        v = _rot_axis_90(basis, 0, steps[0])
        v = _rot_axis_90(v, 1, steps[1])
        v = _rot_axis_90(v, 2, steps[2])
        cols.append(v)
    return validate_r(cols[0] + cols[1] + cols[2])


def r_from_axes(
    local_x: str | Sequence[int] | None = None,
    local_y: str | Sequence[int] | None = None,
    local_z: str | Sequence[int] | None = None,
) -> Mat3i:
    """Build matrix from any two orthogonal local axis targets (e.g. local_y='+Z', local_z='-Y')."""
    vx = parse_dir(local_x) if local_x is not None else None
    vy = parse_dir(local_y) if local_y is not None else None
    vz = parse_dir(local_z) if local_z is not None else None
    given = sum(1 for v in (vx, vy, vz) if v is not None)
    if given < 2:
        raise ValueError("Provide at least two of local_x, local_y, local_z.")
    if vx is None:
        vx = cross(vy, vz)  # type: ignore[arg-type]
    elif vy is None:
        vy = cross(vz, vx)  # type: ignore[arg-type]
    elif vz is None:
        vz = cross(vx, vy)
    return validate_r(vx + vy + vz)


def resolve_orientation(spec: dict) -> Tuple[Mat3i, int]:
    """Resolve AI-friendly orientation fields in a part spec dict into (r, t)."""
    t = int(spec.get("t", 0))
    if not (0 <= t <= 7):
        raise ValueError(f"Mirror bitmask t must be 0..7, got {t}")

    if "r" in spec and spec["r"] is not None:
        raw = spec["r"]
        if isinstance(raw, str):
            raw = [int(x.strip()) for x in raw.split(",")]
        return validate_r(raw), t

    if any(k in spec for k in ("local_x", "local_y", "local_z")):
        return r_from_axes(spec.get("local_x"), spec.get("local_y"), spec.get("local_z")), t

    if "facing" in spec:
        return r_from_facing_up(spec["facing"], spec.get("up")), t

    if "rot" in spec:
        return r_from_rot_deg(spec["rot"]), t

    return IDENTITY_R, t


def apply_rt(r: Mat3i, t: int, v: Vec3i) -> Vec3i:
    """Apply mirror bitmask t and column-major rotation r to an integer local vector."""
    x, y, z = v
    if t & 1:
        x = -x
    if t & 2:
        y = -y
    if t & 4:
        z = -z
    return (
        r[0] * x + r[3] * y + r[6] * z,
        r[1] * x + r[4] * y + r[7] * z,
        r[2] * x + r[5] * y + r[8] * z,
    )


def apply_rt_float(r: Mat3i, t: int, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Apply mirror bitmask t and column-major rotation r to a float vector (meters)."""
    x, y, z = v
    if t & 1:
        x = -x
    if t & 2:
        y = -y
    if t & 4:
        z = -z
    return (
        r[0] * x + r[3] * y + r[6] * z,
        r[1] * x + r[4] * y + r[7] * z,
        r[2] * x + r[5] * y + r[8] * z,
    )


def mirror_x_transform(pos: Vec3i, r: Mat3i, t: int) -> Tuple[Vec3i, Mat3i, int]:
    """Mirror a placed component across the vehicle X=0 plane (right <-> left).

    Matches Stormworks' native workbench X-mirror rule identically:
    find the unique local axis k in {0, 1, 2} mapped to world +/-X,
    keep `r` unchanged, and toggle bit k in mirror bitmask `t` (`t ^ (1 << k)`).
    """
    mpos = (-pos[0], pos[1], pos[2])
    for k in range(3):
        if r[3 * k] != 0:
            return mpos, validate_r(r), (t ^ (1 << k))
    return mpos, validate_r(r), (t ^ 1)


def format_r(r: Mat3i) -> str:
    return ",".join(str(x) for x in r)


def describe_orientation(r: Mat3i) -> str:
    """Return human-readable mapping of local +X,+Y,+Z for catalog/import output."""
    def fmt(v: Vec3i) -> str:
        return {
            (1, 0, 0): "+X", (-1, 0, 0): "-X",
            (0, 1, 0): "+Y", (0, -1, 0): "-Y",
            (0, 0, 1): "+Z", (0, 0, -1): "-Z",
        }[v]
    return f"localX->{fmt(r[0:3])}, localY->{fmt(r[3:6])}, localZ->{fmt(r[6:9])}"
