# SWVS v1 Format Reference (Stormworks Vehicle Spec)

SWVS v1 is a declarative YAML / JSON format designed to be concise, readable, and unambiguous for both humans and AI agents. It compiles directly into native Stormworks Vehicle XML (`data_version="3"`) and is validated against `schemas/swvs_v1.schema.json`.

---

## 1. Coordinate System

Stormworks uses a **left-handed integer voxel grid** (`1 voxel = 0.25 meters`):

| Axis | Meaning | Direction aliases |
|---|---|---|
| `+X` | Right (Starboard) | `"+x"`, `"x"`, `"right"`, `"r"`, `"east"`, `"starboard"` |
| `-X` | Left (Port) | `"-x"`, `"left"`, `"l"`, `"west"`, `"port"` |
| `+Y` | Up | `"+y"`, `"y"`, `"up"`, `"u"`, `"top"` |
| `-Y` | Down | `"-y"`, `"down"`, `"d"`, `"bottom"` |
| `+Z` | Forward (Bow / Front) | `"+z"`, `"z"`, `"forward"`, `"front"`, `"fwd"`, `"f"`, `"north"`, `"bow"` |
| `-Z` | Rear (Stern / Back) | `"-z"`, `"back"`, `"backward"`, `"rear"`, `"aft"`, `"b"`, `"south"`, `"stern"` |

All part positions `pos: [x, y, z]` are integer voxel coordinates.

---

## 2. Top-Level Structure

### Single-Body Shorthand
```yaml
swvs_version: "1.0"
name: "My Vehicle"
description: "Optional description"
editor_offset_y: 0.5          # Optional workbench vertical offset (meters)

structures: [ ... ]           # Volumetric fill macros (box / line / points)
parts: [ ... ]                # Individual named parts
microprocessors: [ ... ]      # Declarative Lua or imported XML microcontrollers
wires:
  electric: [ ... ]           # Electric power buses
  links: [ ... ]              # Typed logic/composite/video/audio/ammo wires
```

### Multi-Body Vehicles (Required for Pivots, Turrets, Hinges, Sliders, Doors)
Use `bodies:` instead of top-level `structures`/`parts`/`microprocessors`:
```yaml
swvs_version: "1.0"
name: "Turret Platform"
bodies:
  - id: hull
    unique_id: 1
    structures: [ ... ]
    parts:
      - id: pivot_base
        part: multibody_compact_pivot_robotic_a
        pos: [0, 1, 0]
  - id: turret
    unique_id: 2
    parent: hull
    parts:
      - id: pivot_top
        part: multibody_compact_pivot_b
        pos: [0, 2, 0]        # Exact voxel_location_child of parent pivot!
wires:
  electric: [ ... ]
  links: [ ... ]
```

> Note: Wires span freely across bodies using part `id`s (just like in the Stormworks editor).

---

## 3. Orientation Specification

Every entry in `structures`, `parts`, and `microprocessors` accepts any of the following orientation forms (default is identity: `local_x=+x, local_y=+y, local_z=+z`, `t=0`):

1. **Explicit Local Axes (Recommended for AI & Multiblock Parts!)**:
   Provide any **two** perpendicular axes from `local_x`, `local_y`, `local_z`; the third is computed automatically via the right-hand rule (`local_x × local_y = local_z`):
   ```yaml
   local_y: "+z"    # e.g., align crankshaft axis (+Y) along vehicle forward (+Z)
   local_x: "+x"    # -> local_z automatically becomes -Y
   ```
   Or:
   ```yaml
   local_y: "-x"    # e.g., wheel mounted on left side (hub -Y faces +X inward)
   local_z: "+z"    # -> local_x automatically becomes +Y
   ```
   You may also provide all 3 axes (`local_x`, `local_y`, `local_z`) if they form a right-handed basis (`det = +1`).

2. **`facing` + `up` (Convenient for Seats, Radars, Sensors, Wedges)**:
   Maps `local +Z` to `facing` and `local +Y` to `up` (defaults to `"+y"`, or `"+z"` if `facing` is vertical):
   ```yaml
   facing: "+z"
   up: "+y"
   ```

3. **`rot: [rx, ry, rz]`**:
   Integer multiples of 90° (`0`, `90`, `180`, `270`, `-90`) applied around world X, then Y, then Z.

4. **Raw Stormworks `r` & `t`**:
   ```yaml
   r: [1, 0, 0, 0, 1, 0, 0, 0, 1]   # or "1,0,0,0,1,0,0,0,1" (column-major)
   t: 0                             # mirror bitmask: bit0=X(1), bit1=Y(2), bit2=Z(4)
   ```

---

## 4. `structures` Macros

Volumetric macros reduce hundreds of blocks or pipes to a few lines:

### `kind: box`
```yaml
- kind: box
  part: 01_block              # Default: "01_block"
  from: [-2, 0, -5]
  to: [2, 0, 5]
  hollow: false               # true = shell only (skip interior voxels)
  walls: [left, right, top]   # Optional subset of: left, right, bottom, top, back, front
  exclude: [[0, 0, 0]]        # Optional individual voxels to skip
  exclude_boxes:              # Optional rectangular cutouts to skip
    - [[-1, 0, 2], [1, 0, 4]]
  mirror_x: false             # Optional mirror across X=0
  color: "334155"             # Optional 6-hex RGB paint
```

### `kind: line`
Axis-aligned straight line (ideal for hulls, frames, crankshafts, and straight pipes):
```yaml
- kind: line
  part: trans_straight
  from: [0, 0, -3]
  to: [0, 0, 1]
  step: 1                     # Optional stride (default 1)
  auto_orient: true           # Auto-aligns trans_* (local_x) or crankshaft (local_y) along line!
  id_prefix: driveshaft       # Creates driveshaft_1, driveshaft_2, ...
  exclude: [[0, 0, 0]]        # Optional voxels to skip
```

### `kind: points`
Explicit coordinate list for symmetric or scattered blocks:
```yaml
- kind: points
  part: 01_block
  color: "1e293b"
  points:
    - [-2, 1, 5]
    - [2, 1, 5]
```

---

## 5. `parts` Entries

```yaml
- id: wheel_front             # Unique logical ID (used by wires & diagnostics)
  part: wheel_advanced_3      # Stormworks definition stem (verify via `swstudio catalog search`)
  pos: [-3, 0, 3]             # Base voxel [x, y, z]
  local_y: "-x"               # Orientation
  local_z: "+z"
  mirror_x: true              # Also spawns `wheel_front_mirror` at [+3, 0, 3] with mirrored r/t!
  color: "1e293b"             # Optional 6-hex RGB paint
  props:                      # Optional Stormworks XML <o> attributes / sub-elements
    sc: "6"
```

When `mirror_x: true` is set on a part with `x != 0`, the compiler automatically creates `<id>_mirror` at `[-x, y, z]` with an exact Stormworks mirror transform (`t ^ 1` + reflected columns preserving `det(r) = +1`).

---

## 6. `microprocessors` Entries

Two modes are supported:

### Mode A: Declarative Single-Lua Microprocessor (AI-Friendly)
Automatically generates a valid native `<microprocessor_definition>` with external port bridges, Composite Read/Write encoders/decoders, and a Lua Script block:

```yaml
microprocessors:
  - id: ecu
    name: "Engine ECU"
    pos: [-2, 1, -5]
    local_x: "+x"
    local_z: "+y"
    width: 5                  # Local +X extent (1..12)
    length: 2                 # Local +Z extent (1..12); width*length >= len(ports)
    ports:
      - { name: ws,      dir: in,  type: number, channel: 1 }   # input.getNumber(1)
      - { name: active,  dir: in,  type: bool,   channel: 1 }   # input.getBool(1)
      - { name: air,     dir: out, type: number, channel: 1 }   # output.setNumber(1, v)
      - { name: starter, dir: out, type: bool,   channel: 1 }   # output.setBool(1, v)
    lua: |
      function onTick()
        -- Standard Stormworks Lua (max 8192 chars)
      end
```
- Optional `lua_file: "path/to/script.lua"` loads Lua from an external file.
- Optional `x` / `z` on each port pins its exact local position on the `width × length` footprint (otherwise packed row-by-row automatically).
- Supported port types: `bool`, `number`, `composite`, `video`, `audio`.

### Mode B: Import Existing Stormworks Microcontroller XML
```yaml
microprocessors:
  - id: fcs
    pos: [-3, -2, -7]
    import_xml: "C:/Users/.../AppData/Roaming/Stormworks/data/microprocessors/Bofors Moving FCS.xml"
```
All external ports from the imported XML become immediately wireable by name in `wires.links`!

---

## 7. `wires` Section

### `wires.electric`
Daisy-chains electrical connections (`type=4`) between parts automatically:
```yaml
wires:
  electric:
    - battery
    - starter
    - alternator
    - radiator
    - [battery, radar, pivot_base]      # Nested lists create separate branches
    - { from: battery, to: headlight }  # Explicit pair also supported
```

### `wires.links`
Connects named `part_id.port_name` endpoints with automatic port lookup and type inference:
```yaml
wires:
  links:
    - { from: seat.axis_2,   to: ecu.ws }
    - { from: ecu.air,       to: air_man.throttle }
    - { from: seat.hotkey_1, to: headlight.light_switch }
    - { from: loader,        to: gun, type: ammo }  # Optional explicit type override
```

**Port Name Resolution Rules**:
- Port labels are normalized to lowercase snake_case (Stripping Stormworks localization tags like `[$[action_up]]`).
- Unique substring matches work (e.g. `seat.axis_2` matches `Axis 2 [$[action_up]]/[$[action_down]]`; `clutch.clutch` matches `Clutch Pressure`).
- If a part has only one matching output/input port, the `.port_name` suffix can be omitted.
- On ambiguity or typos, the compiler prints every available port name, direction (`IN`/`OUT`), and type on that part.
