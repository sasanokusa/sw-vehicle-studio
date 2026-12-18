# AI Authoring Guide — Building Working Stormworks Vehicles from Scratch

This guide is written specifically for **AI agents** (text LLMs, coding agents, and **3D / vision-capable multimodal AIs**) so you can autonomously design, assemble, validate, visually inspect, debug, and export 100% playable Stormworks vehicles without guessing part IDs, port positions, or multiblock coupling rules.

---

## 1. Golden Rules for AI Authors

1. **NEVER guess a `def_id`, voxel bounding box, port name, or coupling axis.**
   Always query the local Stormworks catalog first:
   ```bash
   python -m swstudio catalog search "<keywords>"
   python -m swstudio catalog info <def_id>
   ```
   The tool reads the **actual 759 definitions** installed on the user's PC — it is your ground truth.
2. **Always build in a closed loop**: Write SWVS YAML → Run `build --preview-dir` → Read JSON/CLI diagnostics → Inspect 2D/3D PNGs (if vision-capable) → Fix until **0 Errors, 0 Warnings**.
3. **Never bundle or copy Stormworks files.** Always call `swstudio` commands so assets are read dynamically from the user's local Stormworks installation.
4. **Understand the exact Stormworks grid**:
   - Integer voxels `[x, y, z]`, **`1 voxel = 0.25 meters`**.
   - **`+X` = Right (Starboard)**, **`-X` = Left (Port)**
   - **`+Y` = Up**, **`-Y` = Down**
   - **`+Z` = Forward (Front / Bow)**, **`-Z` = Rear (Back / Stern)**
   - Prefer `local_x`, `local_y`, `local_z` (specify any two perpendicular axes; the third is derived via `X × Y = Z`) whenever orienting pipes, engines, manifolds, belts, wheels, or jets!

---

## 2. Step-by-Step Authoring Workflow (Especially for Vision / 3D AIs)

```text
Step 1: Plan voxel layout on paper/scratchpad (width X, height Y, length Z)
        - Reserve X=0 centerline for symmetry (use `mirror_x: true` for left/right pairs!)
        - Plan engine bay, wheel wells, fuel tank, radiator, seat clearance, and ECU bay.

Step 2: Look up exact parts with `catalog search` and `catalog info <def_id>`
        - Verify `bbox_voxels` (watch out for multi-voxel parts like seats, wheels, tanks, guns!)
        - Verify `pipe_surfaces` (exact local pos & normal)
        - Verify `couplings` (exact local normal, gender, and `alignment_required`)
        - Verify `logic_nodes` (exact port labels & types)

Step 3: Write your SWVS `.yaml` file
        - Use `structures:` (`box` with `exclude_boxes`, `line` with `auto_orient`) for hull & straight pipes.
        - Use `parts:` with explicit descriptive `id`s for all functional/engine/mechanical parts.
        - Use `microprocessors:` for custom Lua controllers (ECU, gearbox, autopilot, FCS).
        - Wire everything in `wires.electric` and `wires.links`.

Step 4: Compile, validate, and render 2D + 3D previews
        python -m swstudio build my_vehicle.yaml \
          --out out/my_vehicle.xml \
          --preview-dir out/preview \
          --slice y:0,1,2

Step 5: Diagnose & Fix (Functional Loop)
        - Read `out/preview/report.json` (or stdout).
        - Fix EVERY `ERROR` (multiblock disconnects, alignment mismatches, missing fuel/air/exhaust, overlaps, broken links).
        - Review every `WARNING` (unpowered parts, missing cooling, unwired throttle, blocked ports).

Step 6: Visual Self-Inspection (Vision / 3D AI Loop)
        Inspect all 3 generated images:
        1. `out/preview/blueprint_2d.png`:
           - Verify overall proportions, wheelbase, CoM (cyan crosshair should sit low & centered), and no red/amber pins.
        2. `out/preview/slice_y.png` (and `--slice x:0` for longitudinal section!):
           - Read the 2-letter part codes (`CK`, `CY`, `DB`, `ST`, `AM`, `FM`, `EM`, `CM`, `P`, `TK`, `RD`, `MC`, `BT`, `SE`, `WH`) on exact integer grid coordinates to verify internal plumbing and clearances.
        3. `out/preview/view_3d.png`:
           - Check Front-Right 3/4, Rear-Left 3/4, Top 3/4, and **X-Ray Interior Cutaway**.
           - Verify wheel tire placement, seat orientation (steering wheel facing forward `+Z`), radiator/headlight facing, wedge slope direction, and clean interior routing.

Step 7: Re-build with `--strict` (and `--install` when ready to spawn in Stormworks!)
        python -m swstudio build my_vehicle.yaml --out out/my_vehicle.xml --strict --install
```

---

## 3. Verified Multiblock Recipes (Copy-Ready Rules)

### 3.1 Universal Pipe Orientations (`trans_*`)

Stormworks pipes carry **BOTH Fluid and RPS (Power)** via `trans_*` parts (`trans_straight`, `trans_angle`, `trans_t`, `trans_cross`, `trans_corner`, `trans_omni`, and enclosed `trans_block_*`).

Check their local port normals BEFORE orienting:
| Part (`def_id`) | Local Port Normals | How to Orient with `local_x` / `local_y` |
|---|---|---|
| `trans_straight` | `+X`, `-X` | Set `local_x` to the pipe run axis (or use `line` + `auto_orient: true`). |
| `trans_angle` | **`-X`**, **`+Y`** | Point `local_x` **opposite** Port A, and `local_y` **along** Port B! Example: to connect `+Z` and `-Y`, set `local_x: "-z", local_y: "-y"`. |
| `trans_t` | **`-X`**, **`+Y`**, **`-Y`** | Point `local_y` along the straight bar (`±Y`), and `local_x` **opposite** the branch (`-X`). Example: connect `-X, +X, +Z` → `local_y: "+x", local_x: "-z"`. |
| `trans_cross` | `+X, -X, +Y, -Y` | Lies in the local X-Y plane. |
| `trans_corner` | `-X, +Y, +Z` | 3-way 90° corner. |
| `trans_omni` | All 6 faces | Connects in all 6 directions (watch out for unintended side connections!). |

> **Pitfall**: On `trans_angle` and `trans_t`, the side port is **`-X`**, NOT `+X`! Always remember: to point the side port toward direction `D`, set `local_x: -D`.

---

### 3.2 Modular Engine (1x1 — and same rules for 3x3 / 5x5)

A working Stormworks modular engine requires **ALL 6 subsystems** properly coupled & plumbed:

1. **Crankshaft Chain** (aligned along one axis, e.g. `+Z`):
   - `modular_engine_crankshaft`: crankshaft couplings on local `±Y`; cylinder sockets on local `±X, ±Z`.
     → Place along `+Z` with `local_y: "+z", local_x: "+x"`.
   - `modular_engine_clutch`: crankshaft coupling on local **`-Y`**, RPS pipe port on local **`+Y`**.
     → Place at the rear of the crankshaft `(0, 1, 1)` pointing crankshaft face forward (`+Z`) and RPS rear (`-Z`): `local_y: "-z", local_x: "+x"`.
   - `modular_engine_drive_belt`: crankshaft coupling on local **`-Y`**; belt sockets on all 4 side faces (`±X, ±Z`) with **`alignment = local +Y`** (`alignment_required = true`!).
     → Place at the front of the crankshaft `(0, 1, 4)` with `local_y: "+z", local_x: "+x"` (crankshaft coupling `-Y` faces `-Z` into crankshaft; belt alignment vector in world space is **`+Z`**!).

2. **Cylinders** (`modular_engine_cylinder_straight`):
   - `cylinder` coupling on local **`-Y`** (mounts onto crankshaft side face).
   - `manifold` couplings on all 4 side faces (`±X, ±Z`).
   - **Rule**: Two cylinders placed directly side-by-side share manifold air/fuel/exhaust/coolant automatically! If cylinders are separated (e.g. V-engine or gap), bridge them with `modular_engine_manifold_straight` / `modular_engine_manifold_corner` / `modular_engine_manifold_t`.
   - If ANY cylinder cannot reach Air + Fuel + Exhaust via manifold couplings, `MOD_ENG_CYLINDER_MISSING_MANIFOLD` fires and that cylinder will NOT fire!

3. **Belt Accessories** (`modular_engine_starter`, `modular_engine_alternator`, `modular_engine_fluid_pump`):
   - **MOST COMMON BUG IN STORMWORKS**: `belt` coupling has `alignment_required: true`!
   - On all belt accessories: coupling face is local **`-Y`**, and alignment axis is local **`+Z`**.
   - **Rule**: Point `local_y` **AWAY** from the drive belt (so `-Y` touches the belt) AND set **`local_z` PARALLEL (`+axis` or `-axis`) to the crankshaft axis**!
   - Example (crankshaft along `Z`, drive belt at `(0,1,4)`):
     - Starter on TOP `(0,2,4)`: `local_y: "+y", local_z: "+z"` ✅
     - Alternator on RIGHT `(1,1,4)`: `local_y: "+x", local_z: "+z"` ✅
     - Fluid Pump on LEFT `(-1,1,4)`: `local_y: "-x", local_z: "-z"` ✅ (parallel to `Z`, `dot = -1` is valid!)
     - ❌ `local_y: "+y", local_z: "+x"` → FAILS with `COUPLING_ALIGNMENT_MISMATCH`!

4. **4 Manifolds + Plumbing** (manifold coupling is ALWAYS local **`-Y`**):
   - **Air**: `modular_engine_air_manifold` (Air port local `+Z`) → pipe to `air_filter`, `water_inlet`, or `fluid_port_end` (or use `modular_engine_air_ram` directly). Wire `Throttle` input!
   - **Fuel**: `modular_engine_intake_manifold` (Fuel port local `+Z`) → pipe to `fluid_tank_small/medium/large` (or custom tank with `water_spawner` + `water_inlet`). Wire `Throttle` input!
   - **Exhaust**: `modular_engine_exhaust_manifold_straight` (port `+Y`) or `_corner` (port `-Z`) → pipe to `fluid_exhaust`, `water_inlet`, or `fluid_port_end`.
   - **Coolant**: `modular_engine_coolant_manifold` (ports `-Z` and `+Z`) → closed loop with `modular_engine_fluid_pump` (or electric pump) + `fluid_radiator` / `fluid_radiator_electric`!

5. **ECU / Logic & Power**:
   - Wire a battery (`wires.electric`) to `starter`, `alternator`, `radiator`, etc.
   - Maintain stoichiometric AFR (~13.6:1): in Stormworks modular engines, **`fuel_throttle ≈ 0.5 × air_throttle`** works reliably at standard pressure!
   - Wire `clutch.clutch_pressure`, `starter.starter`, and drive `coolant_pump.clutch_pressure` / `alternator.clutch_pressure` (e.g. `> 0` when running).

See the complete working reference implementation in `examples/sample_modular_car.yaml`!

---

### 3.3 Jet Engine Chain

A working Stormworks jet engine MUST form a **strictly directed chain**:
`Intake → Compressor → Combustion Chamber → Turbine (→ Exhaust / RPS Output)`

Check `<jet_engine_connections_prev/next>` directions carefully via `catalog info`:
- **`jet_engine_intake_small`**: `bbox (-1,0,-1)..(1,0,1)`, **`jet_next` is local `(0, 0, 0)` facing `(0, -1, 0)`** (local `-Y`!).
  - Notice! To point the intake opening FORWARD (`+Z`) and push airflow REARWARD (`-Z`), set `local_y: "+z"`!
- **`jet_engine_compressor`**: `bbox (-1,-2,-1)..(1,2,1)`, **`jet_prev` at `(0,-2,0)` facing `-Y`**, **`jet_next` at `(0,+2,0)` facing `+Y`**.
  - Notice! Airflow goes from local `-Y` to local `+Y`! So for airflow moving REARWARD (`-Z`), set **`local_y: "-z"`**!
- **`jet_engine_combustion_chamber`**: `bbox (-1,-1,-1)..(1,1,1)`, `jet_prev` at `(0,-1,0)` facing `-Y`, `jet_next` at `(0,+1,0)` facing `+Y`.
  - Also set **`local_y: "-z"`** for rearward airflow!
  - **Fuel port**: local `(0, 0, -1)` facing `(0, 0, -1)` → MUST be piped to a jet fuel tank!
- **`jet_engine_turbine_small`**: `bbox (-1,0,-1)..(1,1,1)`, `jet_prev` at `(0,0,0)` facing `-Y`, `jet_next` at `(0,+1,0)` facing `+Y`.
  - Set **`local_y: "-z"`**!
- **`jet_engine_exhaust_basic`** (or `_afterburner` / `_rotating`): `bbox (-1,0,-1)..(1,1,1)`, `jet_prev` at `(0,0,0)` facing `-Y`.
  - Set **`local_y: "-z"`**!

Example Z coordinates along centerline `X=0, Y=2` (airflow `+Z → -Z`):
- `jet_engine_intake_small` at `(0, 2, 4)`, `local_y: "+z"` → `jet_next` at `(0,2,4)` facing `-Z` (connects to `z=3`)
- `jet_engine_compressor` at `(0, 2, 1)`, `local_y: "-z"` → spans `z=-1..3`; `jet_prev` at `(0,2,3)` facing `+Z`, `jet_next` at `(0,2,-1)` facing `-Z`
- `jet_engine_combustion_chamber` at `(0, 2, -3)`, `local_y: "-z"` → spans `z=-4..-2`; `jet_prev` at `(0,2,-2)` facing `+Z`, `jet_next` at `(0,2,-4)` facing `-Z`
- `jet_engine_turbine_small` at `(0, 2, -5)`, `local_y: "-z"` → spans `z=-6..-5`; `jet_prev` at `(0,2,-5)` facing `+Z`, `jet_next` at `(0,2,-6)` facing `-Z`
- `jet_engine_exhaust_basic` at `(0, 2, -7)`, `local_y: "-z"` → spans `z=-8..-7`; `jet_prev` at `(0,2,-7)` facing `+Z`

---

### 3.4 Multibody Joints (Pivots, Turrets, Hinges, Sliders)

1. Run `catalog info <parent_def_id>` and inspect `child_name` and `voxel_location_child`.
   Example: `multibody_compact_pivot_robotic_a` → `child_name: multibody_compact_pivot_b`, `voxel_location_child: [0, 1, 0]`.
2. Place the parent part on `body A` (e.g. `hull`), and place the exact `child_name` part on a **DIFFERENT** body `body B` (e.g. `turret`) at world position `parent.pos + apply_rt(parent.r, parent.t, voxel_location_child)`.
3. Attach all moving sub-assembly blocks/guns/radars onto `body B` so they connect to the child part!
4. Never put both parent and child on the same body (triggers `MULTIBODY_SAME_BODY` and freezes the joint in Stormworks).

---

### 3.5 Wheels, Lights & Wedges (Exact Stormworks Local Axes)

Always verify directional axes with `swstudio catalog info <def_id>` before placing!

- **Steerable Wheels (`wheel_advanced_3`, `wheel_advanced_5`, etc.)**:
  - `local +Y` = **Axle Outward** (`local -Y` = RPS hub bolted into chassis).
  - **`local +Z` = Suspension & Steering UP (`+Y` vertical!)** — NEVER set `local_z: "+z"` on a car wheel or steering/suspension will point horizontally!
  - Standard left-side mount at `[-3, 0, z]`:
    ```yaml
    local_y: "-x"
    local_z: "+y"
    mirror_x: true   # Produces exact Stormworks canonical t=2 symmetry for right wheel!
    ```
  - For **4WD / AWD**, pipe BOTH front and rear axles to the engine clutch/transfer T-junction and verify `Drive: 4WD / AWD (4/4 wheels)` in validation output.
- **Lights (`searchlight_small_2` vs `searchlight_small` / `small_light`)**:
  - `searchlight_small_2` (Mounted pedestal spotlight): **Mount base = `local -Y`**, **Light beam forward = `local +X`**!
    → To bolt upright onto a bumper/fender and shine forward (`+Z`): **`local_y: "+y", local_x: "+z"`**.
  - `searchlight_small` / `small_light` (Block headlight): **Light beam forward = `local +Y`**, solid mounts on the other sides!
    → To flush-mount shining forward (`+Z`): **`local_y: "+z", local_x: "+x"`**.
- **Wedges (`02_wedge`, `05_wedge_2`, `08_wedge_4`)**:
  - Official Stormworks solid square faces are **`-Y` (bottom)** and **`+Z` (vertical tall wall)**; the diagonal slope faces **`+Y / -Z`**.
  - Example: left side fender sloping outward (`-X / +Y`) → `local_y: "+y", local_z: "+x"`; right side fender sloping outward (`+X / +Y`) → `local_y: "+y", local_z: "-x"`.

---

## 4. Reading Preview Images (For Vision / 3D AIs)

When you run `swstudio build ... --preview-dir <dir>` or `swstudio preview ...`:

1. **`blueprint_2d.png`**:
   - Top-Left = **Top View** (`-X` Left, `+X` Right, `+Z` Forward UP)
   - Top-Right = **Right Side View** (`+Z` Forward RIGHT, `+Y` Up)
   - Bottom-Left = **Rear View** (`-X` Left, `+X` Right, `+Y` Up)
   - Cyan crosshair `+` = 3D Center of Mass (CoM).
   - Red circles (`E1..En`) = Errors; Amber circles (`W1..Wn`) = Warnings, keyed to the list in Bottom-Right.
2. **`slice_<axis>.png`**:
   - Exact integer voxel planes with 2-letter component codes:
     - `CK` Crankshaft, `CY` Cylinder, `DB` Drive Belt, `CL` Clutch, `ST` Starter, `AL` Alternator, `FP` Fluid Pump
     - `AM` Air Manifold, `FM` Fuel Manifold, `EM` Exhaust Manifold, `CM` Coolant Manifold, `MN` Manifold Pipe
     - `JI`/`JC`/`JB`/`JT`/`JE` Jet Intake/Compressor/Combustion/Turbine/Exhaust
     - `P` Pipe (`trans_*`), `TK` Tank, `RD` Radiator, `AF` Air Filter, `EX` Exhaust, `PT` Fluid Port
     - `WH` Wheel, `SE` Seat, `BT` Battery, `MC` Microprocessor, `PV` Pivot, `TR` Turret, `LT` Light, `RA` Radar
   - Red/amber square borders mark exact voxels with diagnostics on that slice!
3. **`view_3d.png`**:
   - Uses real local Stormworks `.mesh` geometry (including treaded tires, radiator fans, seats, engine heads, weapons).
   - Bottom-Right panel is **X-Ray Interior Cutaway**: structural blocks become translucent (`13%` opacity) so you can visually trace every pipe, engine block, wire, CoM, and fault pin inside the hull.
4. **`viewer_3d.html`**:
   - Interactive offline WebGL viewer you can hand directly to the user so they can inspect your vehicle from every angle, toggle X-Ray / Paint / Body modes, and click any diagnostic to fly the camera to it.

---

## 5. Diagnostic Code → Exact Fix Reference

| Code | Severity | Meaning | How to Fix |
|---|---|---|---|
| `UNKNOWN_PART` | ERROR | `def_id` does not exist in local `rom/data/definitions`. | Run `swstudio catalog search` and use the exact stem. |
| `VOXEL_OVERLAP` | ERROR | Two parts on the same body occupy the same voxel. | Move one part, or add its coordinates to `exclude` / `exclude_boxes`. |
| `FLOATING_CLUSTER` | WARNING | Disconnected group of voxels within a single body. | Connect with structural blocks or move to a separate body via a pivot/joint. |
| `COUPLING_SIZE_MISMATCH` | ERROR | E.g. 1x1 crankshaft touching 3x3 cylinder/crankshaft. | Match sizes (1x1/3x3/5x5) or insert a crankshaft converter. |
| `COUPLING_GENDER_MISMATCH` | ERROR | Two male or two female couplings touching. | Connect complementary parts (e.g. cylinder onto crankshaft). |
| `COUPLING_ALIGNMENT_MISMATCH` | ERROR | `alignment_required` coupling rotated 90° wrong (e.g. belt accessory). | Rotate accessory so its `local_z` is parallel (`+` or `-`) to the drive belt's `local_y` (crankshaft axis). |
| `BELT_ACCESSORY_DISCONNECTED` | ERROR | Starter/alternator/pump not coupled to a drive belt. | Mount with `local_y` away from `modular_engine_drive_belt` and `local_z` parallel to crankshaft. |
| `CYLINDER_NOT_ON_CRANKSHAFT` | ERROR | Cylinder base (`local -Y`) does not touch a crankshaft socket. | Point cylinder `local_y` outward from the crankshaft face. |
| `MANIFOLD_DISCONNECTED` | ERROR | Manifold (`local -Y`) does not touch a cylinder or manifold network. | Point manifold `local_y` outward from a cylinder side face. |
| `MOD_ENG_NO_CYLINDER` | ERROR | Crankshaft has 0 coupled cylinders. | Attach at least one matching cylinder. |
| `MOD_ENG_CYLINDER_MISSING_MANIFOLD` | ERROR | A cylinder cannot reach Air, Fuel, or Exhaust manifold. | Place cylinders adjacent along their side faces, or bridge with `modular_engine_manifold_*`. |
| `MOD_ENG_NO_FUEL_SUPPLY` | ERROR | Fuel manifold not piped to a fuel tank. | Pipe `modular_engine_intake_manifold` to `fluid_tank_*` (or custom tank `water_spawner` + `water_inlet`). |
| `MOD_ENG_NO_AIR_SUPPLY` | ERROR | Air manifold not piped to an air intake. | Attach `air_filter`, `water_inlet`, or `fluid_port_end`. |
| `MOD_ENG_NO_EXHAUST_OUTLET` | ERROR | Exhaust manifold not piped to an outlet. | Attach `fluid_exhaust`, `water_inlet`, or `fluid_port_end`. |
| `MOD_ENG_NO_STARTER` / `_COOLING` / `_POWER_OUTPUT` | WARNING | Missing starter, cooling loop, or RPS clutch load. | Add drive belt + starter, coolant manifold + radiator loop, and clutch -> drivetrain. |
| `MOD_ENG_COOLANT_LOOP_INCOMPLETE` | WARNING | Coolant manifold has only 1 of 2 ports piped (open loop). | Pipe BOTH Coolant A and Coolant B into a closed radiator + pump loop. |
| `WHEEL_SUSPENSION_AXIS_MISORIENTED` | WARNING | Steerable wheel `local +Z` (suspension/steering axis) is not vertical `±Y`, or axle `local +Y` is not horizontal. | Mount left wheels with `local_y: "-x", local_z: "+y", mirror_x: true`. |
| `LIGHT_BEAM_BLOCKED` | WARNING | Light's `<light_forward>` lens shines directly into a solid block. | Check `catalog info <def_id>` for `Light Beam Forward` and aim it into open air. |
| `PART_MOUNT_UNATTACHED` | ERROR | Single-surface mounted part (e.g. `searchlight_small_2`, `wheel_*`, `air_filter`) has its sole mount surface facing empty air. | Rotate or move the part so its mounting surface rests on a solid block of the same body. |
| `MOD_ENG_*_THROTTLE_UNWIRED` | WARNING | Air or Fuel manifold `Throttle` input has no logic link. | Wire ECU or throttle control to both Air & Fuel manifold `Throttle` inputs. |
| `JET_MISALIGNED` | ERROR | Adjacent jet part's `prev` port doesn't face back at `next` port. | Verify airflow direction (`intake` `local_y` = forward; `compressor`/`combustion`/`turbine`/`exhaust` `local_y` = rearward!). |
| `JET_INCOMPLETE_CHAIN` | ERROR | Jet assembly missing Intake, Compressor, Combustion, or Turbine. | Complete all 4 directed stages in order. |
| `JET_WRONG_STAGE_ORDER` | ERROR | Stages connected out of order. | Reorder: `Intake -> Compressor -> Combustion Chamber -> Turbine`. |
| `JET_NO_FUEL` | ERROR | Combustion chamber fuel port not piped to a fuel tank. | Pipe `fluid_tank_*` (or custom tank) to the combustion chamber's `Fuel` port. |
| `PIPE_DOMAIN_MISMATCH` | ERROR | Direct connection between a Fluid port and a Power (RPS) port. | Separate fluid and RPS ports (never plug a fluid port directly into an RPS port). |
| `PIPE_DOMAIN_MIXED` | WARNING | Universal `trans_*` pipe carries both Fluid & RPS simultaneously. | Allowed by Stormworks pipe multiplexing; separate unless intentional. |
| `PORT_BLOCKED` | WARNING | Engine/jet fluid or power port faces a solid non-port block. | Replace blocking block with a matching `trans_*` pipe or rotate the port. |
| `MULTIBODY_MISSING_CHILD` | ERROR | Parent pivot/turret/hinge has no matching child at `voxel_location_child`. | Place exact `child_name` part at the reported voxel on a separate body. |
| `MULTIBODY_SAME_BODY` | ERROR | Multibody parent & child are on the SAME body (frozen!). | Move child and its sub-assembly into a separate entry under `bodies:`. |
| `WEAPON_BARREL_CLASS_MISMATCH` | WARNING | Barrel/muzzle caliber class differs from cannon body. | Match barrel/muzzle caliber (`gun_s_*`, `gun_m_*`, `gun_l_*`, etc.). |
| `NO_BATTERY` / `UNPOWERED_PART` | WARNING | Powered component not connected to a battery via electric wires. | Add a `battery_*` and include all powered part IDs in `wires.electric`. |
| `BROKEN_LINK` / `LINK_DIRECTION` / `DUPLICATE_DRIVE` | ERROR | Invalid logic link endpoint, reversed IN/OUT, or two outputs driving one input. | Check port names via `catalog info`, wire OUT → IN, and combine signals in a microcontroller. |
| `LUA_TOO_LONG` | ERROR | Microcontroller Lua script exceeds 8192 characters. | Minify or split across multiple Lua blocks. (Keep `<= 4096` bytes to remain editable inside Stormworks' in-game Lua editor!) |

---

## 10. 60 Hz Physics, Propulsion & Lua Co-Simulation (`swstudio sim` / `calibrate`)

After passing `validate` with `0 Errors`, AI agents can flight-test or road-test the vehicle at Stormworks' native **60 Hz** tick rate (including real Lua microcontroller execution, aerodynamics from local `general_debug.txt`, solid rockets, modular/legacy diesel, jets, steam, and active missile radar):

```powershell
# Simulate a vertical-launch guided missile against a 1.5 km target
python -m swstudio sim examples/vls_missile_system.yaml \
  --body missile --pos 0,3,0 --target 0,1.5,1500 --duration 25 --stop-on-impact \
  --set-input 0.05:hp_b.launched=true --out-dir examples/out_vls --embed-html

# Simulate a 4WD modular diesel vehicle driven via seat + ECU microcontroller
python -m swstudio sim examples/sample_modular_car.yaml \
  --duration 15 --pos 0,1,0 \
  --set-input 0:seat.occupied=true --set-input 0:seat.hotkey_1=true \
  --set-input 0:seat.axis_2=0.85 --set-input 1.2:seat.hotkey_1=false \
  --out-dir examples/out_car_sim
```

### Key Modeling Rules for AI Guidance & Control Design
1. **Hardpoint Launch (`connector_hardpoint_a` ↔ `connector_hardpoint_b`)**:
   - Pair `hp_a` (`magnet_offset=(0,1,0)`) and `hp_b` (`bbox=(0,0,0)..(0,1,0)`, `magnet_offset=(0,1,0)`) on separate bodies so their magnets coincide at the exact same voxel (e.g. `hp_a` at `(-4,14,0)` facing `+X` and `hp_b` at `(-2,14,0)` facing `-X`, both meeting at `(-3,14,0)`).
   - Wire `hp_a.composite_data_send` ← launcher target coordinates, `hp_a.launch` ← launch button, and on the missile body wire `hp_b.launched` & `hp_b.composite_data_receive` → `guidance_mc`.
2. **Multiple Composite Inputs on a Single Lua MC**:
   - Use `copy_nums` / `copy_bools` on secondary `type: composite` input ports in SWVS YAML to remap channels cleanly onto a single 32-channel bus (compiled to native Stormworks Composite Read `31/29` → Composite Write `40/41` blocks).
3. **Rocket Fin Gain Scheduling**:
   - `solid_rocket_*_fins` torque scales with dynamic pressure `v²`. Schedule PD gains inversely with speed (e.g. `q_scale = clamp((110 / max(60, spd))^1.3, 0.40, 1.0)`) to avoid 30 Hz fin chatter at 200+ m/s.
4. **Live Stormworks HTTP Calibration**:
   - Run `python -m swstudio calibrate --install-addon --port 28561` (or attach to existing `claude_range` on port `28461`) to capture real in-game telemetry via `server.httpGet` and verify against `ToleranceSpec.standard()` / `ToleranceSpec.strict()`.


## Stormworks の実測を使った挙動の確認

Studio の作業ディレクトリで次を実行すると、保存された実測に対する予測誤差を JSON で取得できる。

```powershell
python -m swstudio replay examples/diesel_4cyl_sc_gen.yaml logs/session_20261203_231417/diesel_4cyl_sc_gen_vid1144.csv --samples
```

- 新しい計測には既存のゲーム内計測アドオンを有効にしたワールドと python -m swstudio logger を使う。記録時の車両設計、ゲームビルド、初期状態、負荷、環境条件を別途保存する。過去の CSV と現在の設計の同一性は自動判定できない。
- logs/benchmarks の JSON は保存ログに基づく比較例。observed はロガーの値、predicted は Studio の予測。tick は先頭からの相対値。先頭は入力の初期化に使い、次の観測から比較する。入力は同名のトグルボタンを初めて観測した時刻から保持する。観測間の操作時刻や短いパルスは復元できない。
- metrics の mae は観測点ごとの絶対誤差の平均。bias は予測から実測を引いた値の平均。worst_tick の前後を samples で確認する。gaps_ticks は観測間隔ごとの回数。観測の密な区間ほど平均への寄与が大きい。
- observed_varies が false なら動的応答は未検証。untested_columns は比較対象外。古いロガーでは欠測がゼロで保存される場合がある。定常時と始動時を区別し、未観測の条件に結果を一般化しない。
- 追加の対応付けには --channel "dial:Engine RPS=diesel_rps" の形式を使う。単位、軸、計測位置を照合する。--calibration で係数を変更した場合は別の記録で再評価する。--samples を省略すると要約だけを返す。-o で新規 JSON を保存できる。
