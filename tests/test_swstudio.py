"""Comprehensive automated test suite for Stormworks Vehicle Studio (`swstudio`)."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swstudio import (
    DefinitionCatalog,
    StormworksNotFoundError,
    compile_to_xml,
    export_3d_html,
    export_to_swvs_dict,
    import_from_xml,
    load_swvs,
    locate_stormworks,
    render_2d_blueprint,
    render_3d_multiview,
    render_cross_section,
    validate_vehicle,
)
from swstudio.cli import main as cli_main
from swstudio.orientation import SW_XML_OMITTED_R, apply_rt, mirror_x_transform, r_from_axes, validate_r


class TestNonBundlingAndLocator(unittest.TestCase):
    def test_no_stormworks_assets_bundled_in_repo(self) -> None:
        """Strictly enforce that ZERO Stormworks .mesh or definition files are copied into this toolkit."""
        mesh_files = list(ROOT.rglob("*.mesh"))
        self.assertEqual(mesh_files, [], f"Bundled .mesh files forbidden: {mesh_files}")
        # Ensure no rom/data/definitions directory exists inside sw_vehicle_studio
        self.assertFalse((ROOT / "rom").exists(), "Bundled 'rom' directory forbidden!")
        self.assertFalse((ROOT / "definitions").exists(), "Bundled 'definitions' directory forbidden!")

    def test_fails_cleanly_when_stormworks_absent(self) -> None:
        """Must raise StormworksNotFoundError on any PC without Stormworks installed."""
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("swstudio.locator._candidate_install_dirs", return_value=[]):
                with self.assertRaises(StormworksNotFoundError):
                    locate_stormworks(install_override=Path(td))

    def test_local_stormworks_detected(self) -> None:
        paths = locate_stormworks()
        self.assertTrue(paths.definitions_dir.is_dir())
        self.assertTrue(paths.meshes_dir.is_dir())
        cat = DefinitionCatalog(paths)
        self.assertGreater(len(cat.available_ids()), 500)


class TestOrientationAndCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = locate_stormworks()
        cls.cat = DefinitionCatalog(cls.paths)

    def test_mirror_x_preserves_right_handed_det(self) -> None:
        # Standard Stormworks car left wheel: local_y=-X (outward), local_z=+Y (suspension UP)
        r = r_from_axes(local_y=(-1, 0, 0), local_z=(0, 1, 0))
        self.assertEqual(validate_r(r), r)
        mpos, mr, mt = mirror_x_transform((-3, 0, 2), r, 0)
        self.assertEqual(mpos, (3, 0, 2))
        # Must match Stormworks canonical workbench symmetry: r unchanged, t=2 (local Y bit)
        self.assertEqual(mr, r)
        self.assertEqual(mt, 2)
        inward_left = apply_rt(r, 0, (0, -1, 0))
        inward_right = apply_rt(mr, mt, (0, -1, 0))
        self.assertEqual(inward_left, (1, 0, 0))
        self.assertEqual(inward_right, (-1, 0, 0))
        # Suspension/steering axis (local +Z) stays +Y UP on both sides
        self.assertEqual(apply_rt(mr, mt, (0, 0, 1)), (0, 1, 0))

    def test_mesh_loading_including_wheel_tire(self) -> None:
        md_cyl = self.cat.get_mesh("modular_engine_cylinder_straight")
        self.assertGreater(len(md_cyl.vertices), 100)
        self.assertGreater(len(md_cyl.indices), 300)
        # wheel_advanced_3 should include both hub and resolved _m.mesh rubber tire (>3000 tris)
        md_whl = self.cat.get_mesh("wheel_advanced_3")
        self.assertGreater(len(md_whl.indices) // 3, 2000)

    def test_omitted_surface_orientation_and_pivot_constraint_axis(self) -> None:
        # Stormworks omits orientation="0" (+X) on train_wheels_piston_large's 4 fluid ports
        pd_piston = self.cat.get("train_wheels_piston_large")
        fluid_surfs = [s for s in pd_piston.surfaces if s.trans_type == 2]
        self.assertEqual(len(fluid_surfs), 4, f"Expected 4 fluid surfaces on train_wheels_piston_large, got {fluid_surfs}")
        self.assertTrue(all(s.orientation == 0 for s in fluid_surfs))

        # Multibody pivot constraint axes: Pivot is a hinge around local Z (2), Compact Pivot (Power) is a turntable around local Y (1)
        pd_piv = self.cat.get("multibody_pivot_a")
        self.assertEqual(pd_piv.constraint_axis, 2)
        pd_cp = self.cat.get("multibody_compact_pivot_torque_a")
        self.assertEqual(pd_cp.constraint_axis, 1)
        # Also confirm omitted orientation="0" (+X) weld face is parsed on Compact Pivot (Power)
        self.assertIn(0, {s.orientation for s in pd_cp.surfaces})

    def test_import_omitted_r_uses_stormworks_default_matrix(self) -> None:
        # Native Stormworks XML omits `r` ONLY when r == SW_XML_OMITTED_R = (0,0,1,-1,0,0,0,-1,0), NOT identity!
        xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<vehicle data_version="3" bodies_id="2">
  <bodies>
    <body unique_id="1">
      <components>
        <c d="trans_angle"><o sc="2"><vp x="0" y="0" z="0" /></o></c>
        <c d="water_pump_large"><o sc="6" max_force_scale="1"><vp x="5" y="0" z="0" /></o></c>
      </components>
    </body>
  </bodies>
</vehicle>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "omitted_r.xml"
            p.write_text(xml_text, encoding="utf-8")
            m = import_from_xml(p, self.cat)
            parts = m.all_parts()
            self.assertEqual(len(parts), 2)
            self.assertEqual(parts[0].r, SW_XML_OMITTED_R)
            self.assertEqual(parts[1].r, SW_XML_OMITTED_R)
            # Re-compiling MUST emit explicit `r` (even for IDENTITY_R parts)
            out_p = Path(td) / "recompiled.xml"
            parts[0].r = (1, 0, 0, 0, 1, 0, 0, 0, 1)
            xml_out = compile_to_xml(m, self.cat, out_p)
            self.assertIn('r="1,0,0,0,1,0,0,0,1"', xml_out)


class TestWorkingVehicleAndRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = locate_stormworks()
        cls.cat = DefinitionCatalog(cls.paths)

    def test_sample_modular_car_zero_errors_and_xml_roundtrip(self) -> None:
        spec = ROOT / "examples" / "sample_modular_car.yaml"
        model = load_swvs(spec, self.cat, validate_schema=True)
        rep = validate_vehicle(model, self.cat)
        self.assertEqual(len(rep.errors), 0, f"Unexpected errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, f"Unexpected warnings: {rep.warnings}")
        self.assertEqual(rep.modular_engines_found, 1)
        self.assertEqual(rep.total_wheels, 4)
        self.assertEqual(rep.driven_wheels, 4)
        self.assertIn("4WD", rep.drivetrain_summary)

        with tempfile.TemporaryDirectory() as td:
            xml_path = Path(td) / "rover.xml"
            xml_str = compile_to_xml(model, self.cat, xml_path)
            self.assertIn('data_version="3"', xml_str)
            self.assertIn("<microprocessor_definition", xml_str)
            self.assertIn("<logic_node_links>", xml_str)

            # Re-import compiled XML and re-validate!
            reloaded = import_from_xml(xml_path, self.cat)
            rep2 = validate_vehicle(reloaded, self.cat)
            self.assertEqual(len(rep2.errors), 0, f"Roundtrip errors: {rep2.errors}")
            self.assertEqual(len(rep2.warnings), 0, f"Roundtrip warnings: {rep2.warnings}")
            self.assertEqual(rep2.part_count, rep.part_count)
            self.assertAlmostEqual(rep2.total_mass, rep.total_mass, places=2)
            self.assertEqual(rep2.modular_engines_found, 1)

            # Export to SWVS dict and reload again (full lossless XML -> SWVS -> Model round-trip!)
            swvs_path = Path(td) / "reexported.json"
            swvs_path.write_text(json.dumps(export_to_swvs_dict(reloaded, self.cat)), encoding="utf-8")
            reloaded2 = load_swvs(swvs_path, self.cat, validate_schema=True)
            rep3 = validate_vehicle(reloaded2, self.cat)
            self.assertEqual(len(reloaded2.all_parts()), len(model.all_parts()))
            self.assertEqual(len(rep3.errors), 0)
            self.assertEqual(len(rep3.warnings), 0)

    def test_working_jet_engine_and_multibody_pivot(self) -> None:
        spec_dict = {
            "swvs_version": "1.0",
            "name": "Working Jet & Pivot Bench",
            "bodies": [
                {
                    "id": "hull",
                    "unique_id": 1,
                    "structures": [
                        {"kind": "box", "part": "01_block", "from": [-2, 0, -8], "to": [2, 0, 5]}
                    ],
                    "parts": [
                        {"id": "j_in", "part": "jet_engine_intake_small", "pos": [0, 2, 4], "local_y": "+z", "local_x": "+x"},
                        {"id": "j_co", "part": "jet_engine_compressor", "pos": [0, 2, 1], "local_y": "-z", "local_x": "+x"},
                        {"id": "j_cb", "part": "jet_engine_combustion_chamber", "pos": [0, 2, -3], "local_y": "-z", "local_x": "-x"},
                        {"id": "j_tb", "part": "jet_engine_turbine_small", "pos": [0, 2, -5], "local_y": "-z", "local_x": "+x"},
                        {"id": "j_ex", "part": "jet_engine_exhaust_basic", "pos": [0, 2, -7], "local_y": "-z", "local_x": "+x"},
                        # Fuel tank piped directly into combustion chamber Fuel port (local -Z -> world +Y at (0,3,-3))
                        {"id": "fuel_tank", "part": "fluid_tank_small", "pos": [0, 4, -3], "local_y": "+y", "local_z": "+z"},
                        {"id": "bat", "part": "battery_small", "pos": [2, 1, 5], "local_y": "+y", "local_z": "+z"},
                        # Multibody pivot parent on hull
                        {"id": "piv_a", "part": "multibody_compact_pivot_robotic_a", "pos": [-2, 1, 4], "local_y": "+y", "local_z": "+z"},
                    ],
                },
                {
                    "id": "arm",
                    "unique_id": 2,
                    "parent": "hull",
                    "parts": [
                        # Multibody pivot child on separate body at exact voxel_location_child (0, 1, 0)
                        {"id": "piv_b", "part": "multibody_compact_pivot_b", "pos": [-2, 2, 4], "local_y": "+y", "local_z": "+z"},
                        {"id": "arm_tip", "part": "01_block", "pos": [-2, 3, 4]},
                    ],
                },
            ],
            "wires": {
                "electric": ["bat", "j_co", "j_tb", "piv_a"],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "jet.json"
            sp.write_text(json.dumps(spec_dict), encoding="utf-8")
            m = load_swvs(sp, self.cat, validate_schema=True)
            rep = validate_vehicle(m, self.cat)
            self.assertEqual(len(rep.errors), 0, f"Unexpected jet/pivot errors: {rep.errors}")
            self.assertEqual(rep.jet_engines_found, 1)


class TestBrokenMultiblockDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = locate_stormworks()
        cls.cat = DefinitionCatalog(cls.paths)

    def test_sample_broken_engines_triggers_all_expected_codes(self) -> None:
        spec = ROOT / "examples" / "sample_broken_engines.yaml"
        model = load_swvs(spec, self.cat, validate_schema=True)
        rep = validate_vehicle(model, self.cat)
        self.assertFalse(rep.ok)
        codes = {d.code for d in rep.diagnostics}
        expected = {
            "VOXEL_OVERLAP",
            "NO_BATTERY",
            "PORT_BLOCKED",
            "COUPLING_ALIGNMENT_MISMATCH",
            "BELT_ACCESSORY_DISCONNECTED",
            "MOD_ENG_CYLINDER_MISSING_MANIFOLD",
            "MOD_ENG_NO_FUEL_SUPPLY",
            "MOD_ENG_NO_AIR_SUPPLY",
            "MOD_ENG_NO_EXHAUST_OUTLET",
            "MOD_ENG_NO_COOLING",
            "JET_MISALIGNED",
            "JET_INCOMPLETE_CHAIN",
            "MULTIBODY_SAME_BODY",
            "WEAPON_BARREL_CLASS_MISMATCH",
        }
        missing = expected - codes
        self.assertEqual(missing, set(), f"Missing expected diagnostics: {missing}. Got: {sorted(codes)}")

    def test_pipe_domain_mismatch_lua_limit_and_missing_child(self) -> None:
        spec_dict = {
            "swvs_version": "1.0",
            "name": "Extra Edge Faults",
            "parts": [
                # Fluid tank port (+Y) directly touching wheel RPS port (-Y) -> PIPE_DOMAIN_MISMATCH
                {"id": "tk", "part": "fluid_tank_small", "pos": [0, 0, 0], "local_y": "+y", "local_z": "+z"},
                {"id": "wh", "part": "wheel_advanced_3", "pos": [0, 1, 0], "local_y": "+y", "local_z": "+z"},
                # Pivot with NO child placed -> MULTIBODY_MISSING_CHILD
                {"id": "piv", "part": "multibody_compact_pivot_robotic_a", "pos": [2, 0, 0]},
            ],
            "microprocessors": [
                {
                    "id": "big_mc",
                    "name": "Huge Lua",
                    "pos": [-3, 0, 0],
                    "width": 1,
                    "length": 1,
                    "ports": [{"name": "a", "dir": "in", "type": "number", "channel": 1}],
                    "lua": "--" + ("x" * 9000),
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "edge.json"
            sp.write_text(json.dumps(spec_dict), encoding="utf-8")
            m = load_swvs(sp, self.cat, validate_schema=True)
            rep = validate_vehicle(m, self.cat)
            codes = {d.code for d in rep.diagnostics}
            self.assertIn("PIPE_DOMAIN_MISMATCH", codes)
            self.assertIn("MULTIBODY_MISSING_CHILD", codes)
            self.assertIn("LUA_TOO_LONG", codes)

    def test_orientation_and_mount_checks_catch_wrong_light_and_wheel(self) -> None:
        spec_dict = {
            "swvs_version": "1.0",
            "name": "Bad Light & Wheel Axes",
            "structures": [
                {"kind": "box", "part": "01_block", "from": [-2, 0, -2], "to": [2, 0, 2]}
            ],
            "parts": [
                # Light bolted to (0,0,0) via -Y, but shining +X straight into wall block at (1,1,0) -> LIGHT_BEAM_BLOCKED
                {"id": "wall", "part": "01_block", "pos": [1, 1, 0]},
                {"id": "bad_light", "part": "searchlight_small_2", "pos": [0, 1, 0], "local_y": "+y", "local_x": "+x"},
                # Light whose sole mount face (-Y) faces open air (-Y -> (0,0,4) empty) -> PART_MOUNT_UNATTACHED
                {"id": "float_light", "part": "searchlight_small_2", "pos": [0, 1, 3], "local_y": "+y", "local_x": "+z"},
                # Steerable wheel with horizontal local_z (+Z instead of +Y) -> WHEEL_SUSPENSION_AXIS_MISORIENTED
                {"id": "bad_wheel", "part": "wheel_advanced_3", "pos": [-3, 0, 0], "local_y": "-x", "local_z": "+z"},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "bad_ori.json"
            sp.write_text(json.dumps(spec_dict), encoding="utf-8")
            m = load_swvs(sp, self.cat, validate_schema=True)
            rep = validate_vehicle(m, self.cat)
            codes = {d.code for d in rep.diagnostics}
            self.assertIn("LIGHT_BEAM_BLOCKED", codes)
            self.assertIn("PART_MOUNT_UNATTACHED", codes)
            self.assertIn("WHEEL_SUSPENSION_AXIS_MISORIENTED", codes)

    def test_open_pipe_port_and_multibody_orientation_mismatch(self) -> None:
        spec_dict = {
            "swvs_version": "1.0",
            "name": "Open Pipe & Mismatched Pivot",
            "bodies": [
                {
                    "id": "main",
                    "unique_id": 1,
                    "parts": [
                        {"id": "stub", "part": "trans_angle", "pos": [0, 0, 0]},
                        {"id": "piv_a", "part": "multibody_compact_pivot_torque_a", "pos": [3, 0, 0], "local_x": "+x", "local_y": "+y"},
                    ],
                },
                {
                    "id": "sub",
                    "unique_id": 2,
                    "parts": [
                        # Same position as voxel_location_child (3,1,0), but rotated 90 deg -> MULTIBODY_ORIENTATION_MISMATCH
                        {"id": "piv_b", "part": "multibody_compact_pivot_torque_b", "pos": [3, 1, 0], "local_x": "+z", "local_y": "+y"},
                    ],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "pipe_piv.json"
            sp.write_text(json.dumps(spec_dict), encoding="utf-8")
            m = load_swvs(sp, self.cat, validate_schema=True)
            rep = validate_vehicle(m, self.cat)
            codes = {d.code for d in rep.diagnostics}
            self.assertIn("OPEN_PIPE_PORT", codes)
            self.assertIn("MULTIBODY_ORIENTATION_MISMATCH", codes)


class TestPreviewsAndCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = locate_stormworks()
        cls.cat = DefinitionCatalog(cls.paths)

    def test_previews_and_zero_cdn_html(self) -> None:
        model = load_swvs(ROOT / "examples" / "sample_modular_car.yaml", self.cat)
        rep = validate_vehicle(model, self.cat)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p2d = render_2d_blueprint(model, self.cat, rep, tdp / "bp.png")
            psl = render_cross_section(model, self.cat, rep, tdp / "sl.png", axis="y", positions=[0, 1, 2])
            p3d = render_3d_multiview(model, self.cat, rep, tdp / "v3d.png")
            pht = export_3d_html(model, self.cat, rep, tdp / "view.html", embed_mode=False)
            pht_emb = export_3d_html(model, self.cat, rep, tdp / "view_emb.html", embed_mode=True)

            for png in (p2d, psl, p3d):
                raw = png.read_bytes()
                self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
                self.assertGreater(len(raw), 10_000)

            for hp in (pht, pht_emb):
                txt = hp.read_text(encoding="utf-8")
                self.assertIn("<canvas", txt)
                # Zero external CDN URLs allowed!
                self.assertIsNone(re.search(r"https?://", txt), f"External URL found in offline HTML {hp}")

    def test_cli_exit_codes(self) -> None:
        self.assertEqual(cli_main(["doctor"]), 0)
        self.assertEqual(cli_main(["catalog", "search", "crankshaft", "--limit", "5"]), 0)
        self.assertEqual(cli_main(["catalog", "info", "modular_engine_drive_belt"]), 0)
        self.assertEqual(cli_main(["validate", str(ROOT / "examples" / "sample_modular_car.yaml")]), 0)
        self.assertEqual(cli_main(["validate", str(ROOT / "examples" / "sample_broken_engines.yaml")]), 2)

        with tempfile.TemporaryDirectory() as td:
            out_bad = Path(td) / "should_not_exist.xml"
            rc = cli_main(["build", str(ROOT / "examples" / "sample_broken_engines.yaml"), "--out", str(out_bad), "--strict"])
            self.assertEqual(rc, 2)
            self.assertFalse(out_bad.exists())

    def test_real_local_vehicles_if_present(self) -> None:
        if not self.paths.vehicles_dir:
            self.skipTest("No local Stormworks AppData vehicles directory.")
        bofors = self.paths.vehicles_dir / "40mm bofos Moving FCS.xml"
        if bofors.is_file():
            m = import_from_xml(bofors, self.cat)
            rep = validate_vehicle(m, self.cat)
            self.assertEqual(len(rep.errors), 0)
            self.assertIn("WEAPON_BARREL_CLASS_MISMATCH", {d.code for d in rep.warnings})

    # ------------------------------------------------------------------
    # 60 Hz Physics, Propulsion, Lua Co-Simulation & VLS Acceptance Tests
    # ------------------------------------------------------------------
    def test_realtime_debug_constants_loaded_locally(self) -> None:
        from swstudio.physics import ToleranceSpec, load_realtime_debug_constants

        dbg = load_realtime_debug_constants(self.paths)
        self.assertAlmostEqual(dbg.air_drag_factor, 0.2, places=3)
        self.assertAlmostEqual(dbg.air_high_speed_factor_scale, 8.0, places=3)
        self.assertAlmostEqual(dbg.lift_force, 0.25, places=3)
        std = ToleranceSpec.standard()
        strict = ToleranceSpec.strict()
        self.assertLess(strict.missile_range_pct, std.missile_range_pct)
        self.assertEqual(std.lua_delay_ticks, 0)

    def test_rigid_body_euler_and_physics_sensor_17ch(self) -> None:
        import math
        import numpy as np
        from swstudio.physics import (
            RigidBody6DoF,
            compute_mass_properties,
            euler_xyz_to_mat,
            mat_to_euler_xyz,
        )
        from swstudio.physics.rigid_body import quat_from_mat

        ex, ey, ez = 0.25, -0.60, 0.40
        R = euler_xyz_to_mat(ex, ey, ez)
        ex2, ey2, ez2 = mat_to_euler_xyz(R)
        self.assertAlmostEqual(ex, ex2, places=6)
        self.assertAlmostEqual(ey, ey2, places=6)
        self.assertAlmostEqual(ez, ez2, places=6)

        m = load_swvs(ROOT / "examples" / "cal_straight_rocket.yaml", self.cat)
        mp = compute_mass_properties(m.bodies[0].parts, self.cat)
        body = RigidBody6DoF(
            mass_props=mp,
            pos=np.array([10.0, 25.0, -30.0]),
            vel=np.array([0.0, 5.0, 50.0]),
            quat=quat_from_mat(R),
            omega_body=np.array([0.1, -0.2, 0.3]),
        )
        chs = body.physics_sensor_channels()
        self.assertEqual(len(chs), 17)
        self.assertAlmostEqual(chs[1], 10.0, places=4)
        self.assertAlmostEqual(chs[2], 25.0, places=4)
        self.assertAlmostEqual(chs[3], -30.0, places=4)
        self.assertAlmostEqual(chs[4], ex, places=4)
        # Real Stormworks physics_sensor ch10..12 output WORLD-frame angular velocity (turns/sec)
        w_world = R @ np.array([0.1, -0.2, 0.3])
        self.assertAlmostEqual(chs[10], float(w_world[0]) / (2.0 * math.pi), places=5)
        self.assertAlmostEqual(chs[11], float(w_world[1]) / (2.0 * math.pi), places=5)
        self.assertAlmostEqual(chs[12], float(w_world[2]) / (2.0 * math.pi), places=5)

    def test_rocket_fin_stormworks_sign_convention(self) -> None:
        """Verify solid_rocket_*_fins ch1>0 -> +local_x and ch2>0 -> -local_z (exact Stormworks convention)."""
        import numpy as np
        from swstudio.physics.aero import AeroModel
        from swstudio.physics.constants import CalibratedParams, load_realtime_debug_constants
        from swstudio.physics.rigid_body import RigidBody6DoF, compute_mass_properties

        m = load_swvs(ROOT / "examples" / "vls_missile_system.yaml", self.cat)
        msl_parts = m.bodies[1].parts
        dbg = load_realtime_debug_constants(self.paths)
        aero = AeroModel(msl_parts, self.cat, dbg, CalibratedParams())
        mp = compute_mass_properties(msl_parts, self.cat)
        fin_id = next(p.part_id for p in msl_parts if p.def_id == "solid_rocket_medium_fins")

        # Vertical rocket moving upward along +local_y (nose):
        # ch1 = +1.0 must pitch nose (+Y) toward +X => torque around -Z (omega_z < 0 => w x Y = +X)
        b1 = RigidBody6DoF(mass_props=mp, vel=np.array([0.0, 120.0, 0.0]))
        aero.apply_forces(b1, np.zeros(3), {}, {fin_id: (1.0, 0.0)})
        self.assertLess(float(b1.torque_body[2]), -10.0)

        # ch2 = +1.0 must pitch nose (+Y) toward -Z => torque around -X (omega_x < 0 => w x Y = -Z)
        b2 = RigidBody6DoF(mass_props=mp, vel=np.array([0.0, 120.0, 0.0]))
        aero.apply_forces(b2, np.zeros(3), {}, {fin_id: (0.0, 1.0)})
        self.assertLess(float(b2.torque_body[0]), -10.0)

    def test_vls_2000_validation_roundtrip_and_lua_limit(self) -> None:
        vls_yaml = ROOT / "examples" / "vls_missile_system.yaml"
        m = load_swvs(vls_yaml, self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"VLS errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, msg=f"VLS warnings: {rep.warnings}")

        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / "vls.xml"
            compile_to_xml(m, self.cat, out_xml)
            m2 = import_from_xml(out_xml, self.cat)
            rep2 = validate_vehicle(m2, self.cat)
            self.assertTrue(rep2.ok, msg=f"VLS XML roundtrip errors: {rep2.errors}")
            self.assertEqual(len(rep2.warnings), 0, msg=f"VLS XML roundtrip warnings: {rep2.warnings}")

        # Verify every Lua script in VLS stays safely within Stormworks' 4096-byte in-game editor limit
        for b in m.bodies:
            for p in b.parts:
                if p.mc and p.mc.lua_scripts:
                    for _nid, script in p.mc.lua_scripts:
                        self.assertLessEqual(len(script.encode("utf-8")), 4096)

        # Verify validator flags oversized Lua scripts (>8192 bytes)
        for p in m.bodies[1].parts:
            if p.mc and p.mc.lua_scripts:
                p.mc.lua_scripts = [(p.mc.lua_scripts[0][0], "--" + "x" * 9000)]
        rep_big = validate_vehicle(m, self.cat)
        self.assertIn("LUA_TOO_LONG", {d.code for d in rep_big.diagnostics})

    def test_vls_2000_acceptance_1500m_and_2km_plus_range(self) -> None:
        import numpy as np
        from swstudio.physics import (
            CompositeSignal,
            SimTarget,
            SimulationConfig,
            SimulationEngine,
        )

        vls_yaml = ROOT / "examples" / "vls_missile_system.yaml"
        m = load_swvs(vls_yaml, self.cat)
        eng = SimulationEngine(m, self.cat)

        cases = [
            ("1500m_north", (0.0, 1.5, 1500.0), (0.0, 0.0, 0.0), 1490.0),
            ("1500m_offaxis", (600.0, 1.5, 1375.0), (0.0, 0.0, 0.0), 1490.0),
            ("1500m_moving", (0.0, 1.5, 1500.0), (20.0, 0.0, 0.0), 1490.0),
            ("2400m_range", (0.0, 1.5, 2400.0), (0.0, 0.0, 0.0), 2000.0),
        ]
        for label, tgt, tvel, min_range in cases:
            cfg = SimulationConfig(
                body_id="missile",
                duration_s=35.0,
                initial_pos=(0.0, 3.0, 0.0),
                stop_on_ground_impact=True,
                stop_on_target_hit=False,
                targets=[SimTarget(target_id="veh", pos=np.array(tgt), vel=np.array(tvel), radius_m=4.0)],
                scheduled_inputs=[
                    (0.0, "hp_b", "composite_data_receive", CompositeSignal(nums={1: tgt[0], 2: tgt[2]})),
                    (0.05, "hp_b", "launched", True),
                ],
            )
            res = eng.run(cfg)
            self.assertTrue(res.hit_target, msg=f"{label} missed target! min_dist={res.min_target_dist_m}")
            self.assertLessEqual(res.min_target_dist_m, 2.0, msg=f"{label} CPA > 2.0m: {res.min_target_dist_m}")
            self.assertGreaterEqual(res.max_range_m, min_range, msg=f"{label} range too short: {res.max_range_m}")

        # Verify compiled Stormworks XML round-trip executes identically to SWVS YAML!
        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / "vls.xml"
            compile_to_xml(m, self.cat, out_xml)
            m_xml = import_from_xml(out_xml, self.cat)
            hp_b_id = next(p.part_id for p in m_xml.bodies[1].parts if p.def_id == "connector_hardpoint_b")
            res_xml = SimulationEngine(m_xml, self.cat).run(SimulationConfig(
                body_id=m_xml.bodies[1].body_id,
                duration_s=25.0,
                initial_pos=(0.0, 3.0, 0.0),
                stop_on_ground_impact=True,
                stop_on_target_hit=False,
                targets=[SimTarget(target_id="veh", pos=np.array([0.0, 1.5, 1500.0]), radius_m=4.0)],
                scheduled_inputs=[(0.05, hp_b_id, "launched", True)],
            ))
            self.assertTrue(res_xml.hit_target)
            self.assertLessEqual(res_xml.min_target_dist_m, 0.5)

            # Verify South-facing workbench spawn (yaw=180 deg) with NO keypad input flies straight ahead (-Z)
            res_south = SimulationEngine(m_xml, self.cat).run(SimulationConfig(
                body_id=m_xml.bodies[1].body_id,
                duration_s=25.0,
                initial_pos=(0.0, 3.0, 0.0),
                initial_euler_deg=(0.0, 180.0, 0.0),
                stop_on_ground_impact=True,
                stop_on_target_hit=False,
                targets=[SimTarget(target_id="veh_south", pos=np.array([0.0, 1.5, -1500.0]), radius_m=4.0)],
                scheduled_inputs=[(0.05, hp_b_id, "launched", True)],
            ))
            self.assertTrue(res_south.hit_target, msg=f"South-facing default launch missed: {res_south.min_target_dist_m}")
            self.assertLessEqual(res_south.min_target_dist_m, 1.0)

    def test_straight_rocket_ballistic_stability(self) -> None:
        import numpy as np
        from swstudio.physics import SimulationConfig, SimulationEngine

        m = load_swvs(ROOT / "examples" / "cal_straight_rocket.yaml", self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"Cal rocket errors: {rep.errors}")
        res = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=20.0,
            initial_pos=(0.0, 200.0, 0.0),
            initial_euler_deg=(-20.0, 0.0, 0.0),
            stop_on_ground_impact=True,
            scheduled_inputs=[(0.0, "nozzle", "trigger", True)],
        ))
        self.assertGreater(res.max_speed_ms, 130.0)
        self.assertLess(float(np.max(np.abs(res.yaw_deg))), 0.5)

    def test_modular_diesel_4wd_car_60hz_sim(self) -> None:
        from swstudio.physics import SimulationConfig, SimulationEngine

        car = load_swvs(ROOT / "examples" / "sample_modular_car.yaml", self.cat)
        res = SimulationEngine(car, self.cat).run(SimulationConfig(
            duration_s=15.0,
            initial_pos=(0.0, 1.0, 0.0),
            ground_y=0.0,
            allow_ground_contact=True,
            stop_on_ground_impact=False,
            scheduled_inputs=[
                (0.0, "seat", "occupied", True),
                (0.0, "seat", "hotkey_1", True),
                (0.0, "seat", "axis_2", 0.85),
                (1.2, "seat", "hotkey_1", False),
            ],
        ))
        self.assertGreater(float(res.diesel_rps[-1]), 8.0)
        self.assertGreater(res.max_speed_ms, 10.0)
        self.assertGreater(res.max_range_m, 80.0)
        self.assertLess(float(res.diesel_temp_c[-1]), 95.0)

    def test_jet_engine_aircraft_and_steam_60hz_sims(self) -> None:
        import yaml
        from swstudio.physics import SimulationConfig, SimulationEngine

        with tempfile.TemporaryDirectory() as td:
            jet_p = Path(td) / "jet.yaml"
            jet_p.write_text(yaml.safe_dump({
                "swvs_version": "1.0", "name": "Test Jet",
                "bodies": [{
                    "id": "main",
                    "structures": [{"kind": "line", "part": "01_block", "from": [0, -1, -6], "to": [0, -1, 6], "exclude": [[0, -1, -1], [0, -1, -2]]}],
                    "parts": [
                        {"id": "intake", "part": "jet_engine_intake_small", "pos": [0, 1, 6], "local_y": "+z", "local_x": "+x"},
                        {"id": "comp", "part": "jet_engine_compressor", "pos": [0, 1, 3], "local_y": "-z", "local_x": "+x"},
                        {"id": "comb", "part": "jet_engine_combustion_chamber", "pos": [0, 1, -1], "local_y": "-z", "local_x": "+x"},
                        {"id": "turb", "part": "jet_engine_turbine_medium", "pos": [0, 1, -4], "local_y": "-z", "local_x": "+x"},
                        {"id": "exh", "part": "jet_engine_exhaust_basic", "pos": [0, 1, -6], "local_y": "-z", "local_x": "+x"},
                        {"id": "tank", "part": "fluid_tank_small", "pos": [0, -1, -1], "local_y": "+y", "local_z": "+z"},
                        {"id": "wing_l", "part": "wing_small", "pos": [-3, 0, 0], "local_x": "+x", "local_y": "+y", "local_z": "+z"},
                        {"id": "wing_r", "part": "wing_small", "pos": [3, 0, 0], "local_x": "+x", "local_y": "+y", "local_z": "+z"},
                        {"id": "elev", "part": "control_surface_small", "pos": [0, 0, -6], "local_x": "+x", "local_y": "+y", "local_z": "+z"},
                        {"id": "bat", "part": "battery_small", "pos": [0, -2, 2]},
                    ],
                }],
            }), encoding="utf-8")
            jet = load_swvs(jet_p, self.cat)
            res_jet = SimulationEngine(jet, self.cat).run(SimulationConfig(
                duration_s=10.0, initial_pos=(0.0, 80.0, 0.0), initial_vel=(0.0, 0.0, 50.0),
                scheduled_inputs=[
                    (0.0, "comp", "compressor", True),
                    (0.0, "comb", "throttle", 0.35),
                    (1.8, "comp", "compressor", False),
                ],
            ))
            self.assertGreater(float(res_jet.jet_rps.max()), 50.0)
            self.assertGreater(float(res_jet.thrust_n.max()), 20000.0)
            self.assertGreater(res_jet.max_speed_ms, 100.0)

            stm_p = Path(td) / "steam.yaml"
            stm_p.write_text(yaml.safe_dump({
                "swvs_version": "1.0", "name": "Test Steam",
                "bodies": [{
                    "id": "main",
                    "parts": [
                        {"id": "boiler", "part": "steam_boiler", "pos": [0, 2, 0]},
                        {"id": "firebox", "part": "steam_coal_firebox", "pos": [-1, 6, -2], "local_x": "+y", "local_y": "-x", "local_z": "+z"},
                        {"id": "piston", "part": "steam_piston", "pos": [-5, 2, 4], "local_x": "-z", "local_y": "+x", "local_z": "-y"},
                        {"id": "cond", "part": "steam_condenser", "pos": [0, 2, 7]},
                    ],
                }],
            }), encoding="utf-8")
            stm = load_swvs(stm_p, self.cat)
            res_stm = SimulationEngine(stm, self.cat).run(SimulationConfig(
                duration_s=90.0, initial_pos=(0.0, 2.0, 0.0),
                scheduled_inputs=[(0.0, "firebox", "ignition", True)],
            ))
            self.assertGreater(float(res_stm.steam_pressure_bar.max()), 7.5)
            self.assertAlmostEqual(float(res_stm.steam_rps.max()), 10.0, delta=0.5)

    def test_http_bridge_and_tolerance_comparison(self) -> None:
        import urllib.request
        import numpy as np
        from swstudio.physics import (
            StormworksHTTPBridge,
            ToleranceSpec,
            compare_missile_flight_to_reference,
            parse_telemetry_csv_lines,
            SimulationConfig,
            SimulationEngine,
        )

        # Pick an ephemeral free port for isolated unit testing
        bridge = StormworksHTTPBridge(port=0)
        bridge.start()
        try:
            port = bridge._server.server_address[1]
            r = urllib.request.urlopen(f"http://127.0.0.1:{port}/cmd", timeout=2).read().decode()
            self.assertEqual(r, "none")
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/log?c=cal&d=t=0,vid=1,x=0.0,y=10.0,z=0.0,fx=0,fy=0,fz=1",
                timeout=2,
            ).read()
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/log?c=cal&d=t=60,vid=1,x=0.0,y=110.0,z=100.0,fx=0,fy=0.7,fz=0.7",
                timeout=2,
            ).read()
            logs = bridge.get_logs("cal")
            self.assertEqual(len(logs), 2)
            ref_t, ref_p = parse_telemetry_csv_lines(logs)
            self.assertEqual(len(ref_t), 2)
            self.assertAlmostEqual(float(ref_t[1]), 1.0, places=3)
            self.assertAlmostEqual(float(ref_p[1, 2]), 100.0, places=2)
        finally:
            bridge.stop()

        # Verify self-comparison passes both Standard and Strict tolerances
        m = load_swvs(ROOT / "examples" / "cal_straight_rocket.yaml", self.cat)
        res = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=5.0, initial_pos=(0.0, 200.0, 0.0),
            scheduled_inputs=[(0.0, "nozzle", "trigger", True)],
        ))
        cmp_std = compare_missile_flight_to_reference(res, res.times, res.pos, ToleranceSpec.standard())
        cmp_str = compare_missile_flight_to_reference(res, res.times, res.pos, ToleranceSpec.strict())
        self.assertTrue(cmp_std.passed, msg=str(cmp_std.metrics))
        self.assertTrue(cmp_str.passed, msg=str(cmp_str.metrics))

    def test_4cyl_supercharged_diesel_medium_generator(self) -> None:
        from swstudio.physics import SimulationConfig, SimulationEngine

        p = ROOT / "examples" / "diesel_4cyl_sc_gen.yaml"
        m = load_swvs(p, self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"SC GenBench errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, msg=f"SC GenBench warnings: {rep.warnings}")

        eng = SimulationEngine(m, self.cat)
        res_sc = eng.run(SimulationConfig(
            duration_s=30.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "sc_off_btn", "toggled", False)],
        ))
        res_na = eng.run(SimulationConfig(
            duration_s=30.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "sc_off_btn", "toggled", True)],
        ))
        # Verify supercharged medium generator matches real Stormworks measured 33.42 SW @ 13.00 RPS!
        self.assertAlmostEqual(float(res_sc.generator_sw[-1]), 33.42, delta=2.0)
        self.assertAlmostEqual(float(res_sc.diesel_rps[-1]), 13.00, delta=0.5)
        self.assertGreater(float(res_sc.generator_sw[-1]), float(res_na.generator_sw[-1]) * 3.0)
        self.assertAlmostEqual(float(res_sc.diesel_afr[-1]), 13.72, delta=0.35)
        self.assertLess(float(res_sc.diesel_temp_c[-1]), 80.0)

    def test_multi_gear_sc_diesel_calibration_bench(self) -> None:
        from swstudio.physics import SimulationConfig, SimulationEngine

        p = ROOT / "examples" / "diesel_4cyl_sc_gear.yaml"
        m = load_swvs(p, self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"SC GearBench errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, msg=f"SC GearBench warnings: {rep.warnings}")

        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / "sc_gear.xml"
            compile_to_xml(m, self.cat, out_xml)
            m2 = import_from_xml(out_xml, self.cat)
            rep2 = validate_vehicle(m2, self.cat)
            self.assertTrue(rep2.ok, msg=f"SC GearBench XML errors: {rep2.errors}")
            self.assertEqual(len(rep2.warnings), 0, msg=f"SC GearBench XML warnings: {rep2.warnings}")

        # Verify 1:1 SC > 6:5 SC > 3:2 SC > 9:5 SC (overdrive gearboxes pull engine RPS down on 4-cyl)
        sws = []
        for g1, g2 in [(False, False), (True, False), (False, True), (True, True)]:
            res = SimulationEngine(m, self.cat).run(SimulationConfig(
                duration_s=30.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
                scheduled_inputs=[
                    (0.0, "run_btn", "toggled", True),
                    (0.0, "gb_1_btn", "toggled", g1),
                    (0.0, "gb_2_btn", "toggled", g2),
                    (0.0, "sc_off_btn", "toggled", False),
                ],
            ))
            sws.append(float(res.generator_sw[-1]))
        self.assertGreater(sws[0], 25.0)
        self.assertGreater(sws[0], sws[1])
        self.assertGreater(sws[1], sws[2])
        self.assertGreater(sws[2], sws[3])

    def test_zero_thrust_jet_generator_bench(self) -> None:
        from swstudio.physics import SimulationConfig, SimulationEngine

        p = ROOT / "examples" / "jet_gen_bench.yaml"
        m = load_swvs(p, self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"Jet GenBench errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, msg=f"Jet GenBench warnings: {rep.warnings}")

        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / "jet_gen.xml"
            compile_to_xml(m, self.cat, out_xml)
            m2 = import_from_xml(out_xml, self.cat)
            rep2 = validate_vehicle(m2, self.cat)
            self.assertTrue(rep2.ok, msg=f"Jet GenBench XML errors: {rep2.errors}")
            self.assertEqual(len(rep2.warnings), 0, msg=f"Jet GenBench XML warnings: {rep2.warnings}")

        res_lo = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=40.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "high_btn", "toggled", False)],
        ))
        res_hi = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=40.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "high_btn", "toggled", True)],
        ))
        # Exact zero thrust + quadratic Medium Gen SW scaling (40 RPS = 4x SW of 20 RPS!)
        self.assertEqual(float(res_lo.thrust_n.max()), 0.0)
        self.assertEqual(float(res_hi.thrust_n.max()), 0.0)
        self.assertAlmostEqual(float(res_lo.jet_rps[-1]), 20.0, delta=0.5)
        self.assertAlmostEqual(float(res_hi.jet_rps[-1]), 40.0, delta=0.5)
        self.assertAlmostEqual(float(res_hi.generator_sw[-1]) / float(res_lo.generator_sw[-1]), 4.0, delta=0.15)

    def test_steam_piston_generator_bench(self) -> None:
        from swstudio.physics import SimulationConfig, SimulationEngine

        p = ROOT / "examples" / "steam_gen_bench.yaml"
        m = load_swvs(p, self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"Steam GenBench errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, msg=f"Steam GenBench warnings: {rep.warnings}")

        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / "steam_gen.xml"
            compile_to_xml(m, self.cat, out_xml)
            m2 = import_from_xml(out_xml, self.cat)
            rep2 = validate_vehicle(m2, self.cat)
            self.assertTrue(rep2.ok, msg=f"Steam GenBench XML errors: {rep2.errors}")
            self.assertEqual(len(rep2.warnings), 0, msg=f"Steam GenBench XML warnings: {rep2.warnings}")

        res_3_1 = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=180.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "gear_1_1_btn", "toggled", False)],
        ))
        res_1_1 = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=180.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "gear_1_1_btn", "toggled", True)],
        ))
        # Safe boiler thermostat pressure (~7.7 bar < 8.5 bar) & 3:1 overdrive beats 1:1 direct on high-torque pistons!
        self.assertGreater(float(res_3_1.steam_pressure_bar[-1]), 6.5)
        self.assertLess(float(res_3_1.steam_pressure_bar[-1]), 8.6)
        self.assertGreater(float(res_3_1.generator_sw[-1]), 35.0)
        self.assertGreater(float(res_3_1.generator_sw[-1]), float(res_1_1.generator_sw[-1]) * 1.8)

    def test_external_telemetry_logger_and_vehicle_tags(self) -> None:
        import csv
        import urllib.parse
        import urllib.request
        from swstudio.physics import ExternalTelemetryLogger, format_session_summary

        # 1. Verify all 8 test vehicles embed a valid `SWVS_LOG:<profile>:<hz>` sign_na tag
        expected_tags = {
            "cal_straight_rocket.yaml": {"SWVS_LOG:cal_rocket:30"},
            "vls_missile_system.yaml": {"SWVS_LOG:vls_launcher:5", "SWVS_LOG:vls_missile:30"},
            "diesel_4cyl_sc_gen.yaml": {"SWVS_LOG:diesel_4cyl_sc_gen:10"},
            "diesel_4cyl_sc_gear.yaml": {"SWVS_LOG:diesel_4cyl_sc_gear:10"},
            "diesel_3cyl_micro_sc.yaml": {"SWVS_LOG:diesel_3cyl_micro_sc:10"},
            "diesel_3cyl_micro_impeller.yaml": {"SWVS_LOG:diesel_3cyl_micro_impeller:10"},
            "jet_gen_bench.yaml": {"SWVS_LOG:jet_gen_bench:10"},
            "steam_gen_bench.yaml": {"SWVS_LOG:steam_gen_bench:10"},
        }
        for fname, req_tags in expected_tags.items():
            m = load_swvs(ROOT / "examples" / fname, self.cat)
            rep = validate_vehicle(m, self.cat)
            self.assertTrue(rep.ok, msg=f"{fname} errors: {rep.errors}")
            self.assertEqual(len(rep.warnings), 0, msg=f"{fname} warnings: {rep.warnings}")
            found = {
                p.props.get("custom_name", "")
                for b in m.bodies
                for p in b.parts
                if p.def_id == "sign_na"
            }
            for tag in req_tags:
                self.assertIn(tag, found, msg=f"{fname} missing telemetry sign tag {tag!r}")

        # 2. Verify ExternalTelemetryLogger HTTP ingestion -> CSV, JSONL, summary.json & VLS auto-CPA
        with tempfile.TemporaryDirectory() as td:
            logger = ExternalTelemetryLogger(port=0, log_root=Path(td), session_name="test_sess", quiet=True)
            logger.start()
            try:
                port = logger._server.server_address[1]
                base = f"http://127.0.0.1:{port}"
                # Load launcher & send keypad target X=0, Z=1500
                urllib.request.urlopen(
                    f"{base}/event?type=load&vid=10&profile=vls_launcher&mass=850&voxels=250&"
                    + urllib.parse.urlencode({"dials": "LOG:TGT_X|LOG:TGT_Z", "buttons": "LAUNCH"}),
                    timeout=2,
                ).read()
                urllib.request.urlopen(
                    f"{base}/telemetry?vid=10&p=vls_launcher&t=60&d="
                    + urllib.parse.quote("x=0;y=2;z=0;fx=0;fy=0;fz=1;D:LOG:TGT_X=0.0;D:LOG:TGT_Z=1500.0;B:LAUNCH=1"),
                    timeout=2,
                ).read()
                # Load missile & fly to (0.4, 2.0, 1500.3) -> CPA ~0.50 m!
                urllib.request.urlopen(
                    f"{base}/event?type=load&vid=11&profile=vls_missile&mass=220&voxels=98&"
                    + urllib.parse.urlencode({"dials": "LOG:FUEL|LOG:PHASE|LOG:TGT_DIST", "buttons": ""}),
                    timeout=2,
                ).read()
                for tick, (mx, my, mz), fuel, ph, dist in [
                    (60,  (0.0,   3.0,    0.0), 1.00, 1, 1500.0),
                    (660, (0.0, 220.0,  750.0), 0.55, 2,  780.0),
                    (1260,(0.4,   2.0, 1500.3), 0.12, 4,    0.5),
                ]:
                    payload = f"x={mx};y={my};z={mz};fx=0;fy=0;fz=1;D:LOG:FUEL={fuel};D:LOG:PHASE={ph};D:LOG:TGT_DIST={dist}"
                    urllib.request.urlopen(
                        f"{base}/telemetry?vid=11&p=vls_missile&t={tick}&d={urllib.parse.quote(payload)}",
                        timeout=2,
                    ).read()
                # Also test power bench mode switching & steady means
                urllib.request.urlopen(
                    f"{base}/event?type=load&vid=20&profile=diesel_4cyl_sc_gear&mass=1526&voxels=289&"
                    + urllib.parse.urlencode({"dials": "Medium Gen [SW]|Engine RPS", "buttons": "RUN / START|GEAR +6:5 (1.2x)"}),
                    timeout=2,
                ).read()
                for t_i, sw_v, rps_v, g65 in [(100, 54.0, 15.0, 0), (160, 54.4, 15.0, 0), (220, 45.4, 11.4, 1)]:
                    pl = f"x=10;y=1;z=10;fx=0;fy=0;fz=1;D:Medium Gen [SW]={sw_v};D:Engine RPS={rps_v};B:RUN / START=1;B:GEAR +6:5 (1.2x)={g65}"
                    urllib.request.urlopen(
                        f"{base}/telemetry?vid=20&p=diesel_4cyl_sc_gear&t={t_i}&d={urllib.parse.quote(pl)}",
                        timeout=2,
                    ).read()
                st_json = json.loads(urllib.request.urlopen(f"{base}/status", timeout=2).read().decode("utf-8"))
                self.assertIn("11", st_json["vehicles"])
                self.assertIn("20", st_json["vehicles"])
            finally:
                summ = logger.stop()

            # Verify missile CPA, CSV rows, and power bench per-mode steady averages
            msl = summ["vehicles"]["11"]
            self.assertAlmostEqual(msl["kinematics"]["min_target_horiz_cpa_m"], 0.50, delta=0.05)
            self.assertGreater(msl["kinematics"]["max_horiz_dist_m"], 1495.0)
            msl_csv = logger.session_dir / msl["csv_file"]
            self.assertTrue(msl_csv.is_file())
            with msl_csv.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3)
            self.assertIn("dial:LOG:FUEL", rows[0])

            dsl = summ["vehicles"]["20"]
            self.assertIn("RUN / START", dsl["modes"])
            self.assertIn("GEAR +6:5 (1.2x)+RUN / START", dsl["modes"])
            self.assertAlmostEqual(dsl["modes"]["RUN / START"]["steady_means"]["Medium Gen [SW]"], 54.2, places=2)
            txt = format_session_summary(logger.summary_path)
            self.assertIn("vls_missile", txt)
            self.assertIn("diesel_4cyl_sc_gear", txt)

    def test_3cyl_micro_sc_diesel_core_and_peak_power(self) -> None:
        from swstudio.orientation import add, apply_rt
        from swstudio.physics import SimulationConfig, SimulationEngine

        m = load_swvs(ROOT / "examples" / "diesel_3cyl_micro_sc.yaml", self.cat)
        rep = validate_vehicle(m, self.cat)
        self.assertTrue(rep.ok, msg=f"3Cyl MicroSC errors: {rep.errors}")
        self.assertEqual(len(rep.warnings), 0, msg=f"3Cyl MicroSC warnings: {rep.warnings}")

        # Verify v5 low-profile car-bay 4W x 3H x 5L (1.00m x 0.75m x 1.25m, ONLY 3 BLOCKS TALL!)
        # all-in-one drop-in 60-atm powerpack (40-vox core+clutch + flush flat 2x4 ECU = 48 vox total)
        core_clutch_ids = {
            "clutch", "crank_1", "drive_belt", "starter",
            "cyl_1", "cyl_2", "cyl_3", "man_bl", "man_tl",
            "sc_pump_lg", "air_flt", "p_sc1", "p_sc2", "air_man",
            "rad", "cool_pump", "cool_man", "p_c1", "p_c2", "p_c3", "p_c4", "p_c5",
            "fuel_man", "exh_man_1", "exh_out_1",
        }
        voxels = set()
        core_mass = 0.0
        for p in m.bodies[0].parts:
            if p.part_id in core_clutch_ids:
                pd = self.cat.get(p.def_id)
                core_mass += pd.mass
                for v in pd.voxels:
                    voxels.add(add(p.pos, apply_rt(p.r, p.t, v.pos)))
        xs = [v[0] for v in voxels]
        ys = [v[1] for v in voxels]
        zs = [v[2] for v in voxels]
        self.assertEqual((max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1), (4, 3, 5))
        self.assertEqual(len(voxels), 40)
        self.assertLessEqual(core_mass, 43.5)

        # Verify minimal 2x4 (8-pin) Automotive ECU fits COMPLETELY INSIDE the SAME 4W x 3H x 5L box!
        ecu_part = next(p for p in m.bodies[0].parts if p.part_id == "micro_ecu")
        self.assertEqual((ecu_part.mc.width, ecu_part.mc.length), (2, 4))
        self.assertEqual(len(ecu_part.mc.ports), 8)
        dropin_vox = set(voxels)
        for ix in range(ecu_part.mc.width):
            for iz in range(ecu_part.mc.length):
                dropin_vox.add(add(ecu_part.pos, apply_rt(ecu_part.r, ecu_part.t, (ix, 0, iz))))
        dxs, dys, dzs = [v[0] for v in dropin_vox], [v[1] for v in dropin_vox], [v[2] for v in dropin_vox]
        self.assertEqual((max(dxs) - min(dxs) + 1, max(dys) - min(dys) + 1, max(dzs) - min(dzs) + 1), (4, 3, 5))
        self.assertEqual(len(dropin_vox), 48)

        # Also verify v5 Super-Flat 2-BLOCK-TALL (6W x 2H x 5L, 0.50m!) pancake variant
        m_flat = load_swvs(ROOT / "examples" / "diesel_3cyl_micro_sc_flat2h.yaml", self.cat)
        rep_flat = validate_vehicle(m_flat, self.cat)
        self.assertTrue(rep_flat.ok, msg=f"Flat2H errors: {rep_flat.errors}")
        self.assertEqual(len(rep_flat.warnings), 0, msg=f"Flat2H warnings: {rep_flat.warnings}")
        flat_ids = {
            "clutch", "crank_1", "crank_2", "crank_3", "drive_belt", "starter",
            "cyl_1", "cyl_2", "cyl_3", "sc_pump_lg", "air_flt", "air_man",
            "rad", "cool_pump", "cool_man", "p_c1", "p_c2", "p_c3", "p_c4", "p_c5", "p_c6", "p_c7", "p_c8", "p_c9",
            "fuel_man", "exh_man_1", "exh_out_1", "micro_ecu",
        }
        fvox = set()
        for p in m_flat.bodies[0].parts:
            if p.part_id in flat_ids:
                lv = [(ix, 0, iz) for ix in range(p.mc.width) for iz in range(p.mc.length)] if p.def_id == "microprocessor" else [v.pos for v in self.cat.get(p.def_id).voxels]
                for v in lv:
                    fvox.add(add(p.pos, apply_rt(p.r, p.t, v)))
        fxs, fys, fzs = [v[0] for v in fvox], [v[1] for v in fvox], [v[2] for v in fvox]
        self.assertEqual((max(fxs) - min(fxs) + 1, max(fys) - min(fys) + 1, max(fzs) - min(fzs) + 1), (6, 2, 5))
        self.assertEqual(len(fvox), 50)
        with tempfile.TemporaryDirectory() as td:
            f_xml = Path(td) / "flat2h.xml"
            f_txt = compile_to_xml(m_flat, self.cat, f_xml)
            self.assertIn('max_force_scale="1"', f_txt)
            self.assertIn('<max_lever_value text="1" value="1"', f_txt)
            rep_f2 = validate_vehicle(import_from_xml(f_xml, self.cat), self.cat)
            self.assertTrue(rep_f2.ok, msg=f"Flat2H XML errors: {rep_f2.errors}")
            self.assertEqual(len(rep_f2.warnings), 0, msg=f"Flat2H XML warnings: {rep_f2.warnings}")
        res_flat = SimulationEngine(m_flat, self.cat).run(SimulationConfig(
            duration_s=25.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[(0.0, "run_btn", "toggled", True), (0.0, "thr_lever", "throttle", 1.0)],
        ))
        self.assertGreater(float(res_flat.generator_sw[-1]), 29.0)

        # XML round-trip & native Stormworks pump/fluid/throttle-lever default attribute checks
        with tempfile.TemporaryDirectory() as td:
            out_xml = Path(td) / "micro_sc.xml"
            xml_txt = compile_to_xml(m, self.cat, out_xml)
            self.assertIn('max_force_scale="1"', xml_txt)
            self.assertIn('fluid_filter="4294967295"', xml_txt)
            self.assertIn('<max_lever_value text="1" value="1"', xml_txt)
            self.assertIn('width="2" length="4"', xml_txt)
            m2 = import_from_xml(out_xml, self.cat)
            rep2 = validate_vehicle(m2, self.cat)
            self.assertTrue(rep2.ok, msg=f"3Cyl MicroSC XML errors: {rep2.errors}")
            self.assertEqual(len(rep2.warnings), 0, msg=f"3Cyl MicroSC XML warnings: {rep2.warnings}")

        # 60Hz automotive simulation: Idle (6 RPS, clutch=0), Cruise (50% -> ~13 RPS), WOT 2:3 Peak & 1:1 Load
        res_idle = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=15.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[
                (0.0, "run_btn", "toggled", True),
                (0.0, "thr_lever", "throttle", 0.0),
            ],
        ))
        res_cruise = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=20.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[
                (0.0, "run_btn", "toggled", True),
                (0.0, "thr_lever", "throttle", 0.5),
            ],
        ))
        res_peak = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=60.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[
                (0.0, "run_btn", "toggled", True),
                (0.0, "thr_lever", "throttle", 1.0),
                (0.0, "gear_1_1_btn", "toggled", False),
            ],
        ))
        res_1_1 = SimulationEngine(m, self.cat).run(SimulationConfig(
            duration_s=40.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[
                (0.0, "run_btn", "toggled", True),
                (0.0, "thr_lever", "throttle", 1.0),
                (0.0, "gear_1_1_btn", "toggled", True),
            ],
        ))
        self.assertAlmostEqual(float(res_idle.diesel_rps[-1]), 6.0, delta=0.5)
        self.assertLess(float(res_idle.generator_sw[-1]), 0.05)
        self.assertAlmostEqual(float(res_cruise.diesel_rps[-1]), 13.0, delta=0.5)
        self.assertGreater(float(res_peak.generator_sw[-1]), 29.0)
        self.assertGreater(float(res_peak.generator_sw[-1]), float(res_1_1.generator_sw[-1]) * 1.15)
        self.assertLess(float(res_peak.diesel_temp_c[-1]), 60.0)
        afr_tail = res_peak.diesel_afr[-600:]
        self.assertLess(float(afr_tail.max() - afr_tail.min()), 0.05)

        # Also verify Small Impeller Pump (turbocharger_small) 3-cyl mechanical SC variant
        m_imp = load_swvs(ROOT / "examples" / "diesel_3cyl_micro_impeller.yaml", self.cat)
        rep_imp = validate_vehicle(m_imp, self.cat)
        self.assertTrue(rep_imp.ok, msg=f"3Cyl MicroImpeller errors: {rep_imp.errors}")
        self.assertEqual(len(rep_imp.warnings), 0, msg=f"3Cyl MicroImpeller warnings: {rep_imp.warnings}")
        with tempfile.TemporaryDirectory() as td:
            imp_xml = Path(td) / "micro_imp.xml"
            imp_txt = compile_to_xml(m_imp, self.cat, imp_xml)
            self.assertIn('fluid_filter="4294967295"', imp_txt)
            rep_imp2 = validate_vehicle(import_from_xml(imp_xml, self.cat), self.cat)
            self.assertTrue(rep_imp2.ok, msg=f"3Cyl MicroImpeller XML errors: {rep_imp2.errors}")
            self.assertEqual(len(rep_imp2.warnings), 0, msg=f"3Cyl MicroImpeller XML warnings: {rep_imp2.warnings}")
        res_imp = SimulationEngine(m_imp, self.cat).run(SimulationConfig(
            duration_s=60.0, initial_pos=(0.0, 1.0, 0.0), ground_y=0.0, allow_ground_contact=True,
            scheduled_inputs=[
                (0.0, "run_btn", "toggled", True),
                (0.0, "gear_1_1_btn", "toggled", False),
            ],
        ))
        self.assertGreater(float(res_imp.generator_sw[-1]), 25.0)
        self.assertLess(float(res_imp.diesel_temp_c[-1]), 60.0)
        imp_afr_tail = res_imp.diesel_afr[-600:]
        self.assertLess(float(imp_afr_tail.max() - imp_afr_tail.min()), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
