"""Stormworks 60 Hz Physics, Propulsion, Lua Co-Simulation & HTTP Calibration Package."""
from .aero import AeroModel
from .calibrate import (
    StormworksHTTPBridge,
    ToleranceComparison,
    compare_missile_flight_to_reference,
    install_calibrator_addon,
    parse_telemetry_csv_lines,
)
from .constants import (
    CalibratedParams,
    RealtimeDebugConstants,
    ToleranceSpec,
    load_calibrated_params,
    load_realtime_debug_constants,
    save_calibrated_params,
)
from .lua_runtime import CompositeSignal, MicrocontrollerRunner, SimTarget, VehicleLogicRuntime
from .propulsion import PropulsionManager
from .rigid_body import RigidBody6DoF, compute_mass_properties, euler_xyz_to_mat, mat_to_euler_xyz
from .simulator import (
    SimResult,
    SimulationConfig,
    SimulationEngine,
    export_trajectory_3d_html,
    render_telemetry_plot,
)
from .telemetry_logger import ExternalTelemetryLogger, format_session_summary

__all__ = [
    "RealtimeDebugConstants",
    "CalibratedParams",
    "ToleranceSpec",
    "load_realtime_debug_constants",
    "load_calibrated_params",
    "save_calibrated_params",
    "RigidBody6DoF",
    "compute_mass_properties",
    "euler_xyz_to_mat",
    "mat_to_euler_xyz",
    "AeroModel",
    "PropulsionManager",
    "CompositeSignal",
    "SimTarget",
    "MicrocontrollerRunner",
    "VehicleLogicRuntime",
    "SimulationConfig",
    "SimResult",
    "SimulationEngine",
    "render_telemetry_plot",
    "export_trajectory_3d_html",
    "StormworksHTTPBridge",
    "ToleranceComparison",
    "install_calibrator_addon",
    "compare_missile_flight_to_reference",
    "parse_telemetry_csv_lines",
    "ExternalTelemetryLogger",
    "format_session_summary",
]
