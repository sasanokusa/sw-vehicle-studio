"""Stormworks physics constants loader & calibration/tolerance profiles.

Reads official Stormworks runtime constants directly from the local installation's
`rom/data/realtime_values/general_debug.txt` (zero bundled game files).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

from ..locator import StormworksPaths, locate_stormworks


@dataclass
class RealtimeDebugConstants:
    """Official Stormworks parameters parsed from `rom/data/realtime_values/general_debug.txt`."""
    air_drag_factor_linear_pressure: float = 0.05
    air_drag_factor_quadratic_pressure: float = 0.1
    air_drag_factor_linear_suction: float = 0.025
    air_drag_factor_quadratic_suction: float = 0.05
    air_falloff_power_pressure: float = 0.6
    air_falloff_power_suction: float = 0.4
    air_drag_factor: float = 0.2
    lift_force: float = 0.25
    apply_lift: int = 1
    air_speed_threshold: float = 15.0
    air_high_speed_threshold: float = 50.0
    air_high_speed_factor_scale: float = 8.0
    reference_speed: float = 1.0

    # Water / buoyancy
    buoyancy_mass_multiplier: float = 12.0
    buoyancy_damping_multiplier_angular: float = 0.1
    drag_factor_linear_pressure: float = 15.0
    drag_factor_quadratic_pressure: float = 17.0
    drag_factor_linear_suction: float = 12.0
    drag_factor_quadratic_suction: float = 5.0
    falloff_power_pressure: float = 2.5
    falloff_power_suction: float = 0.3
    water_drag_factor: float = 1.0

    # Wheel & tire
    tire_max_friction: float = 100.0
    tire_grip_body_factor: float = 0.5
    tire_grip_multiplier: float = 50.0
    wheel_drive_torque_multiplier: float = 0.0004
    wheel_drag_velocity_factor: float = 30.0

    # Electric & fluids
    electric_consumption_scale: float = 0.01
    fluid_base_damping_gas: float = 0.99
    fluid_base_damping_liquid: float = 0.9999


@dataclass
class CalibratedParams:
    """Empirical / calibratable Stormworks physics parameters.

    Defaults match community-measured Stormworks 1.x behavior and can be
    automatically fitted to live in-game HTTP telemetry via `swstudio calibrate`.
    """
    # Core rigid body
    gravity: float = 10.0          # Stormworks vehicle gravity [m/s^2] (bullets use 30.0)
    dt: float = 1.0 / 60.0         # Exact 60 Hz fixed tick [s]
    voxel_size: float = 0.25       # 1 voxel = 0.25 m

    # Aerodynamics scaling (calibrated directly against 30 Hz Stormworks Cal Rocket flight telemetry:
    #   3D-RMSE 716m -> 43m, Apex +0.01%/-1.7%, AirTime +0.96%)
    aero_drag_scale: float = 5.80
    aero_high_speed_slope: float = 0.0070  # Transonic/high-speed drag growth per (m/s) above 50 m/s
    aero_viscous_scale: float = 0.018
    aero_angular_damping: float = 0.08
    # Wing & control surface lift/torque scales (multiplied by rudder_surface_area & dynamic pressure)
    wing_lift_scale: float = 0.042
    control_fin_force_scale: float = 0.036
    # Built-in solid rocket fin stabilization & control authority (at fin_factor = 1.0)
    rocket_fin_stab_scale: Dict[str, float] = field(default_factory=lambda: {
        "small": 2.40,
        "medium": 4.80,
        "large": 9.50,
    })
    rocket_fin_ctrl_scale: Dict[str, float] = field(default_factory=lambda: {
        "small": 0.95,
        "medium": 2.80,
        "large": 5.80,
    })

    # Solid rocket boosters (calibrated directly to Stormworks 1x1 30 Hz telemetry:
    #   2x solid_rocket_small + 1x nozzle @ burn_rate=0.6 -> 5.53 s burn, 246.9 m/s max speed)
    rocket_thrust_n: Dict[str, float] = field(default_factory=lambda: {
        "small": 19500.0,
        "medium": 105000.0,
        "large": 280000.0,
    })
    rocket_nozzle_fuel_s: Dict[str, float] = field(default_factory=lambda: {
        "small": 0.92,
        "medium": 2.0,
        "large": 2.5,
    })
    rocket_segment_fuel_s: Dict[str, float] = field(default_factory=lambda: {
        "small": 1.20,
        "medium": 3.5,
        "large": 4.5,
    })
    rocket_segment_propellant_kg: Dict[str, float] = field(default_factory=lambda: {
        "small": 2.5,
        "medium": 12.0,
        "large": 20.0,
    })

    # Modular & legacy diesel engines (calibrated to real Stormworks 10 Hz telemetry:
    #   4Cyl 1x1 Belt-SC Direct -> 13.00 EngRPS, 33.42 SW, AFR 13.72, 0.0281 L/s, 20->32.5 C in 45s)
    mod_cyl_torque_1x1: float = 0.490        # Gross combustion torque [SW_mech/RPS] per 1x1 cyl at stoich 0.2, 1 atm (zero-backpressure calibrated)
    mod_optimal_afr_0c: float = 13.6         # Exact Stormworks stoich=0.2 AFR at 0 C (+0.004/C up to 14.0 at 100 C)
    mod_afr_bandwidth: float = 3.6           # Half-width of combustion efficiency curve around target AFR
    mod_friction_linear: float = 0.012       # Per-cylinder-volume linear friction [SW_mech/RPS^2]
    mod_friction_quad: float = 0.00055       # Per-cylinder-volume high-RPS pumping loss
    mod_starter_torque: float = 1.65         # Starter cranking torque [SW_mech/RPS]
    mod_belt_pump_max_boost: float = 2.34    # Measured 1:1 belt-driven modular_engine_fluid_pump max supercharge air multiplier
    mod_small_pump_boost: float = 1.75       # Electric water_pump air boost multiplier
    mod_large_pump_boost: float = 2.50       # Electric water_pump_large air boost multiplier
    mod_belt_pump_drag: float = 0.012        # Belt supercharger parasitic torque per RPS
    mod_clutch_rps_ratio: float = 0.9060     # Measured modular_engine_clutch loaded RPS ratio (0.24107*0.906^2 = 0.1979)
    mod_heat_per_power: float = 0.088        # degC/s thermal gain per SW_mech per cylinder (calibrated: 20->32.5C in 45s)
    mod_radiator_cooling: float = 0.048      # Thermal dissipation coefficient per radiator (fan ON = 1.8x)
    mod_overheat_temp_c: float = 115.0       # Engine fire/stall threshold [degC]
    legacy_engine_torque: Dict[str, float] = field(default_factory=lambda: {
        "engine_small": 3.4,
        "engine_medium": 13.5,
        "engine_large": 42.0,
    })

    # Generators (Power_SW = GC * gen_rps^2; generator_medium measured exact 0.241072 +- 0.000001)
    generator_gc: Dict[str, float] = field(default_factory=lambda: {
        "modular_engine_alternator": 0.00540,
        "generator_small": 0.00642,
        "generator_medium": 0.24107,
        "generator_large": 1.13800,
    })
    generator_eff: Dict[str, float] = field(default_factory=lambda: {
        "modular_engine_alternator": 0.65,
        "generator_small": 0.60,
        "generator_medium": 0.75,
        "generator_large": 0.85,
    })
    gearbox_efficiency: float = 0.95         # 5% mechanical loss per gearbox stage

    # Jet engines (calibrated to real Stormworks 10 Hz Jet GenBench telemetry:
    #   Exponential spool 0.61 -> 22.7 RPS in 13.5s @ 95% thr, steady Thr~48% @ 20 RPS w/ Med Gen,
    #   compressor pressure = 27.6 * RPS, fuel burn = 0.83 L/s @ 20 RPS)
    jet_spool_accel: float = 0.265           # Exponential combustion spool rate [1/s] at full throttle
    jet_starter_rps: float = 1.25            # Electric compressor starter target RPS (~0.10 RPS/s)
    jet_max_rps: float = 180.0               # Core RPS soft cap (safety/efficiency around 20-160 RPS)
    jet_thrust_per_rps_n: Dict[str, float] = field(default_factory=lambda: {
        "jet_engine_exhaust_basic": 520.0,
        "jet_engine_exhaust_rotating": 480.0,
        "jet_engine_exhaust_afterburner": 780.0,
    })
    jet_turbine_torque_per_rps: float = 3.2
    jet_fuel_burn_per_rps: float = 0.0415    # Measured Liters/sec per RPS per combustion chamber (0.83 L/s @ 20 RPS)
    jet_pressure_per_rps: float = 27.6       # Measured compressor Air Pressure per RPS (556 @ 20 RPS)

    # Steam power (boiler, firebox, piston, turbine, condenser)
    steam_firebox_heat_w: Dict[str, float] = field(default_factory=lambda: {
        "steam_coal_firebox": 18.0,
        "steam_coal_firebox_l": 45.0,
        "furnace_electric": 22.0,
        "furnace_industrial": 55.0,
    })
    steam_boiler_max_pressure: float = 8.5   # Modern Stormworks boiler pressure cap (~8-9 atm)
    steam_piston_max_rps: float = 10.0       # Characteristic Stormworks steam piston ~10 RPS cap
    steam_piston_torque_per_bar: Dict[str, float] = field(default_factory=lambda: {
        "steam_piston": 45.0,
        "steam_piston_3x3": 260.0,
        "steam_piston_5x5": 720.0,
    })
    steam_turbine_torque_per_bar: float = 32.0
    steam_turbine_max_rps: float = 40.0
    steam_condenser_lock_temp_c: float = 96.0  # Condenser over-temp vapor lock threshold

    # Calibration metadata
    calibration_source: str = "calibrated_stormworks_20261203"


@dataclass
class ToleranceSpec:
    """Agreed quantitative acceptance tolerances (Standard Tier default; Strict Tier optional)."""
    tier: str = "standard"
    missile_range_pct: float = 5.0
    missile_alt_pct: float = 5.0
    missile_speed_pct: float = 5.0
    missile_burn_time_pct: float = 2.0
    missile_guided_miss_m: float = 2.0
    missile_unguided_axis_deg: float = 0.5
    lua_delay_ticks: int = 0
    pid_response_pct: float = 10.0
    aircraft_speed_pct: float = 8.0
    aircraft_trim_deg: float = 2.0
    diesel_pct: float = 8.0
    jet_pct: float = 8.0
    steam_pct: float = 10.0

    @classmethod
    def standard(cls) -> "ToleranceSpec":
        return cls()

    @classmethod
    def strict(cls) -> "ToleranceSpec":
        return cls(
            tier="strict",
            missile_range_pct=3.0,
            missile_alt_pct=3.0,
            missile_speed_pct=2.0,
            missile_burn_time_pct=1.0,
            missile_guided_miss_m=1.0,
            missile_unguided_axis_deg=0.3,
            lua_delay_ticks=0,
            pid_response_pct=5.0,
            aircraft_speed_pct=5.0,
            aircraft_trim_deg=1.0,
            diesel_pct=5.0,
            jet_pct=5.0,
            steam_pct=5.0,
        )


def load_realtime_debug_constants(paths: Optional[StormworksPaths] = None) -> RealtimeDebugConstants:
    """Parse `rom/data/realtime_values/general_debug.txt` from the local Stormworks install."""
    sw = paths or locate_stormworks()
    cfg = RealtimeDebugConstants()
    dbg_file = sw.rom_dir / "data" / "realtime_values" / "general_debug.txt"
    if not dbg_file.is_file():
        return cfg

    raw = dbg_file.read_text(encoding="utf-8", errors="replace")
    valid_fields = set(RealtimeDebugConstants.__dataclass_fields__.keys())
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(f32|s32)\s+(\w+)\s+([-+]?\d+(?:\.\d+)?f?)", line)
        if not m:
            continue
        typ, name, val_s = m.group(1), m.group(2), m.group(3).rstrip("f")
        if name not in valid_fields:
            continue
        if typ == "s32":
            setattr(cfg, name, int(float(val_s)))
        else:
            setattr(cfg, name, float(val_s))
    return cfg


def load_calibrated_params(profile_path: Optional[str | Path] = None) -> CalibratedParams:
    """Load default or user-calibrated physics parameters from JSON."""
    params = CalibratedParams()
    if profile_path is None:
        return params
    p = Path(profile_path)
    if not p.is_file():
        return params
    data = json.loads(p.read_text(encoding="utf-8"))
    for k, v in data.items():
        if hasattr(params, k):
            setattr(params, k, v)
    return params


def save_calibrated_params(params: CalibratedParams, profile_path: str | Path) -> Path:
    p = Path(profile_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(params), indent=2), encoding="utf-8")
    return p
