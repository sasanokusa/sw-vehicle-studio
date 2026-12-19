"""Command-line interface for Stormworks Vehicle Studio (`python -m swstudio`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .compiler import compile_to_xml, export_to_swvs_dict, import_from_xml, load_swvs
from .definitions import DefinitionCatalog, LOGIC_TYPE_NAMES
from .locator import StormworksNotFoundError, locate_stormworks
from .model import VehicleModel
from .orientation import ORI_TO_VEC
from .preview2d import render_2d_blueprint, render_cross_section
from .preview3d import export_3d_html, render_3d_multiview
from .validator import ValidationReport, validate_vehicle


def _load_any(path: Path, catalog: DefinitionCatalog) -> VehicleModel:
    suf = path.suffix.lower()
    if suf == ".xml":
        return import_from_xml(path, catalog)
    return load_swvs(path, catalog)


def _print_report(rep: ValidationReport, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        return
    status = "PASS" if rep.ok else "FAIL"
    print(f"=== Validation: {rep.vehicle_name} [{status}] ===")
    drive_s = f" | Drive: {rep.drivetrain_summary}" if rep.total_wheels > 0 else ""
    print(
        f"  Bodies: {rep.body_count} | Parts: {rep.part_count} | Voxels: {rep.voxel_count} | "
        f"Mass: {rep.total_mass:.1f} kg | ModEng: {rep.modular_engines_found} | JetEng: {rep.jet_engines_found}{drive_s}"
    )
    cx, cy, cz = rep.center_of_mass_voxels
    mx, my, mz = rep.center_of_mass_meters
    print(f"  CoM: ({cx:.2f}, {cy:.2f}, {cz:.2f}) vox  /  ({mx:.2f}, {my:.2f}, {mz:.2f}) m")
    print(f"  BBox: {rep.bbox_min} .. {rep.bbox_max}")
    print(f"  Diagnostics: {len(rep.errors)} ERROR(s), {len(rep.warnings)} WARNING(s)")
    for d in rep.diagnostics:
        loc_s = f" @{d.locations[0]}" if d.locations else ""
        print(f"  [{d.severity}/{d.category}] {d.code}{loc_s}: {d.message}")
        if d.fix_hint:
            print(f"      Fix: {d.fix_hint}")


def _cmd_doctor(args: argparse.Namespace) -> int:
    paths = locate_stormworks(args.sw_dir)
    cat = DefinitionCatalog(paths)
    ids = cat.available_ids()
    mesh_count = len(list(paths.meshes_dir.glob("*.mesh"))) if paths.meshes_dir.is_dir() else 0
    print("Stormworks Local Environment OK (zero bundled assets):")
    print(f"  install_dir:         {paths.install_dir}")
    print(f"  definitions_dir:     {paths.definitions_dir} ({len(ids)} definitions)")
    print(f"  meshes_dir:          {paths.meshes_dir} ({mesh_count} .mesh files)")
    print(f"  appdata_vehicles:    {paths.vehicles_dir}")
    print(f"  appdata_mc:          {paths.microprocessors_dir}")
    return 0


def _cmd_catalog_search(args: argparse.Namespace) -> int:
    cat = DefinitionCatalog(locate_stormworks(args.sw_dir))
    results = cat.search(args.query, limit=args.limit)
    if args.json:
        out = [
            {
                "def_id": pd.def_id,
                "name": pd.name,
                "mass": pd.mass,
                "bbox": [list(pd.bbox[0]), list(pd.bbox[1])],
                "couplings": sorted({c.coupling_type for c in pd.couplings}),
                "has_jet": bool(pd.jet_prev or pd.jet_next),
                "child_name": pd.child_name or None,
            }
            for pd in results
        ]
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if not results:
        print(f"No definitions matching {args.query!r}.")
        return 1
    print(f"Found {len(results)} match(es) for {args.query!r}:")
    for pd in results:
        lo, hi = pd.bbox
        sz = (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1)
        extras = []
        if pd.couplings:
            extras.append("couplings=" + ",".join(sorted({c.coupling_type for c in pd.couplings})))
        if pd.jet_prev or pd.jet_next:
            extras.append("JET")
        if pd.child_name:
            extras.append(f"child={pd.child_name}")
        extra_s = f"  [{'; '.join(extras)}]" if extras else ""
        print(f"  {pd.def_id:<42} {pd.name:<34} {pd.mass:>6.1f}kg  {sz[0]}x{sz[1]}x{sz[2]}{extra_s}")
    return 0


def _cmd_catalog_info(args: argparse.Namespace) -> int:
    cat = DefinitionCatalog(locate_stormworks(args.sw_dir))
    pd = cat.get(args.def_id)
    lo, hi = pd.bbox
    info = {
        "def_id": pd.def_id,
        "name": pd.name,
        "mass": pd.mass,
        "value": pd.value,
        "bbox_voxels": [list(lo), list(hi)],
        "voxel_count": len(pd.voxels),
        "solid_voxels": [list(v.pos) for v in pd.voxels if (v.flags & 1) != 0],
        "child_name": pd.child_name or None,
        "voxel_location_child": list(pd.voxel_location_child) if pd.voxel_location_child else None,
        "constraint_axis": pd.constraint_axis,
        "constraint_axis_local": ["+X", "+Y", "+Z"][pd.constraint_axis] if pd.constraint_axis in (0, 1, 2) else None,
        "weapon_type": pd.weapon_type,
        "weapon_class": pd.weapon_class,
        "light_type": pd.light_type,
        "light_forward": list(pd.light_forward) if pd.light_forward else None,
        "wheel_radius": pd.wheel_radius if pd.wheel_radius > 0 else None,
        "mount_surfaces": [
            {
                "pos": list(s.pos),
                "normal": list(ORI_TO_VEC[s.orientation]),
                "shape": s.shape,
            }
            for s in pd.surfaces
        ],
        "pipe_surfaces": [
            {
                "pos": list(s.pos),
                "orientation": s.orientation,
                "normal": list(ORI_TO_VEC[s.orientation]),
                "trans_type": s.trans_type,
                "shape": s.shape,
            }
            for s in pd.surfaces
            if s.trans_type != 0 or s.shape == 3
        ],
        "couplings": [
            {
                "type": c.coupling_type,
                "name": c.coupling_name,
                "pos": list(c.pos),
                "normal": list(ORI_TO_VEC[c.orientation]),
                "alignment": list(ORI_TO_VEC[c.alignment]),
                "alignment_required": c.alignment_required,
                "gender": c.gender,
            }
            for c in pd.couplings
        ],
        "jet_prev": [{"pos": list(j.pos), "normal": list(j.normal)} for j in pd.jet_prev],
        "jet_next": [{"pos": list(j.pos), "normal": list(j.normal)} for j in pd.jet_next],
        "logic_nodes": [
            {
                "label": n.label,
                "mode": "OUT" if n.mode == 0 else "IN",
                "type": LOGIC_TYPE_NAMES.get(n.node_type, str(n.node_type)),
                "pos": list(n.pos),
                "orientation_normal": list(ORI_TO_VEC.get(n.orientation, (0, 0, 0))),
            }
            for n in pd.logic_nodes
        ],
        "meshes": list(pd.mesh_paths),
        "tooltip": pd.tooltip,
    }
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"=== {pd.def_id}: {pd.name} ===")
    print(f"  Mass: {pd.mass} kg | Value: ${pd.value} | BBox: {lo}..{hi} ({len(pd.voxels)} voxels)")
    if pd.tooltip:
        print(f"  Tooltip: {pd.tooltip}")
    if pd.child_name:
        axis_str = f" | rotation/constraint axis = local {info['constraint_axis_local']} (constraint_axis={pd.constraint_axis})" if pd.constraint_axis is not None else ""
        print(f"  Multibody child: {pd.child_name} at local {pd.voxel_location_child}{axis_str}")
    if pd.weapon_type:
        print(f"  Weapon: type={pd.weapon_type}, class={pd.weapon_class}, barrel_len={pd.weapon_barrel_length}")
    if pd.light_forward:
        print(f"  Light Beam Forward (local): {pd.light_forward}  (light_type={pd.light_type})")
    if pd.wheel_radius > 0:
        print(f"  Wheel: radius={pd.wheel_radius}m | Axle Outward=local +Y (hub=-Y) | Suspension/Steering UP=local +Z")
    if info["mount_surfaces"] and len(info["mount_surfaces"]) <= 6:
        mfaces = [f"{tuple(s['pos'])}->{tuple(s['normal'])}(shape={s['shape']})" for s in info["mount_surfaces"]]
        print(f"  Mount Surfaces: {', '.join(mfaces)}")
    if info["pipe_surfaces"]:
        print("  Pipe/Port Surfaces:")
        for s in info["pipe_surfaces"]:
            print(f"    pos={tuple(s['pos'])} normal={tuple(s['normal'])} trans_type={s['trans_type']} shape={s['shape']}")
    if info["couplings"]:
        print("  Multiblock Couplings:")
        for c in info["couplings"]:
            al_req = "ALIGN_REQUIRED" if c["alignment_required"] else "any_rot"
            print(f"    type={c['type']} gender={c['gender']} pos={tuple(c['pos'])} normal={tuple(c['normal'])} align={tuple(c['alignment'])} ({al_req})")
    if info["jet_prev"] or info["jet_next"]:
        print(f"  Jet Flow: prev={info['jet_prev']}  next={info['jet_next']}")
    if info["logic_nodes"]:
        print("  Logic Nodes:")
        for n in info["logic_nodes"]:
            print(f"    [{n['mode']:<3} {n['type']:<9}] {n['label']!r:<26} local_pos={tuple(n['pos'])}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    cat = DefinitionCatalog(locate_stormworks(args.sw_dir))
    model = _load_any(Path(args.input), cat)
    rep = validate_vehicle(model, cat)
    _print_report(rep, as_json=args.json)
    return 0 if rep.ok else 2


def _parse_slice_arg(slice_arg: Optional[str]) -> Tuple[str, Optional[List[int]]]:
    if not slice_arg:
        return "y", None
    if ":" not in slice_arg:
        return slice_arg.strip().lower(), None
    ax, nums = slice_arg.split(":", 1)
    pos_list = [int(x.strip()) for x in nums.split(",") if x.strip()]
    return ax.strip().lower(), pos_list or None


def _generate_previews(
    model: VehicleModel,
    cat: DefinitionCatalog,
    rep: ValidationReport,
    out_dir: Path,
    color_mode: str = "category",
    slice_arg: Optional[str] = None,
    embed_html: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ax, positions = _parse_slice_arg(slice_arg)
    p2d = render_2d_blueprint(model, cat, rep, out_dir / "blueprint_2d.png", color_mode=color_mode)
    pslice = render_cross_section(model, cat, rep, out_dir / f"slice_{ax}.png", axis=ax, positions=positions, color_mode=color_mode)
    p3d = render_3d_multiview(model, cat, rep, out_dir / "view_3d.png", color_mode=color_mode)
    phtml = export_3d_html(model, cat, rep, out_dir / "viewer_3d.html", embed_mode=embed_html)
    prep = out_dir / "report.json"
    prep.write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "blueprint_2d": str(p2d),
        "slice": str(pslice),
        "view_3d": str(p3d),
        "viewer_3d_html": str(phtml),
        "report_json": str(prep),
    }


def _cmd_build(args: argparse.Namespace) -> int:
    paths = locate_stormworks(args.sw_dir)
    cat = DefinitionCatalog(paths)
    model = load_swvs(Path(args.spec), cat)
    rep = validate_vehicle(model, cat)
    _print_report(rep, as_json=args.json)

    if args.strict and not rep.ok:
        print("Build aborted due to validation errors (--strict).", file=sys.stderr)
        return 2

    out_xml = Path(args.out) if args.out else Path(args.spec).with_suffix(".xml")
    compile_to_xml(model, cat, out_xml)
    if not args.json:
        print(f"\nCompiled Stormworks XML -> {out_xml}")

    if args.install:
        if not paths.vehicles_dir:
            print("Warning: Stormworks AppData vehicles directory not found; skipping --install.", file=sys.stderr)
        else:
            safe_name = "".join(c for c in model.name if c not in r'\/:*?"<>|').strip() or out_xml.stem
            dst = paths.vehicles_dir / f"{safe_name}.xml"
            compile_to_xml(model, cat, dst)
            if not args.json:
                print(f"Installed to Stormworks vehicles -> {dst}")

    if args.preview_dir:
        art = _generate_previews(
            model, cat, rep, Path(args.preview_dir),
            color_mode=args.color_mode, slice_arg=args.slice, embed_html=args.embed_html,
        )
        if not args.json:
            print("Generated previews:")
            for k, v in art.items():
                print(f"  {k:<16} {v}")

    return 0 if rep.ok else 2


def _cmd_preview(args: argparse.Namespace) -> int:
    cat = DefinitionCatalog(locate_stormworks(args.sw_dir))
    model = _load_any(Path(args.input), cat)
    rep = validate_vehicle(model, cat)
    art = _generate_previews(
        model, cat, rep, Path(args.out_dir),
        color_mode=args.color_mode, slice_arg=args.slice, embed_html=args.embed_html,
    )
    if args.json:
        print(json.dumps({"artifacts": art, "validation": rep.to_dict()}, ensure_ascii=False, indent=2))
    else:
        _print_report(rep)
        print("\nGenerated previews:")
        for k, v in art.items():
            print(f"  {k:<16} {v}")
    return 0


def _cmd_import_xml(args: argparse.Namespace) -> int:
    cat = DefinitionCatalog(locate_stormworks(args.sw_dir))
    model = import_from_xml(Path(args.xml), cat)
    d = export_to_swvs_dict(model, cat)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported SWVS spec ({len(model.all_parts())} parts, {len(model.links)} links) -> {out}")
    return 0


def _cmd_sim(args: argparse.Namespace) -> int:
    import numpy as np
    from .physics import (
        SimTarget,
        SimulationConfig,
        SimulationEngine,
        export_trajectory_3d_html,
        load_calibrated_params,
        render_telemetry_plot,
    )

    paths = locate_stormworks(args.sw_dir)
    cat = DefinitionCatalog(paths)
    model = _load_any(Path(args.input), cat)
    cal = load_calibrated_params(args.calibration)
    eng = SimulationEngine(model, cat, cal=cal)

    def _parse_vec3(s: str) -> tuple[float, float, float]:
        parts = [float(x.strip()) for x in s.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Expected 3 comma-separated floats, got {s!r}")
        return (parts[0], parts[1], parts[2])

    targets = []
    if args.target:
        tx, ty, tz = _parse_vec3(args.target)
        targets.append(SimTarget("target_1", np.array([tx, ty, tz], dtype=np.float64), radius_m=args.target_radius))

    sched = []
    for item in args.set_input or []:
        # format: time:part.port=value
        t_part, rest = item.split(":", 1)
        ep, val_s = rest.split("=", 1)
        pid, plbl = ep.split(".", 1)
        low = val_s.strip().lower()
        val = True if low == "true" else (False if low == "false" else float(val_s))
        sched.append((float(t_part), pid.strip(), plbl.strip(), val))

    cfg = SimulationConfig(
        duration_s=args.duration,
        initial_pos=_parse_vec3(args.pos),
        initial_vel=_parse_vec3(args.vel),
        initial_euler_deg=_parse_vec3(args.euler),
        wind_world=_parse_vec3(args.wind),
        stop_on_ground_impact=args.stop_on_impact,
        body_id=args.body,
        targets=targets,
        scheduled_inputs=sched,
    )
    res = eng.run(cfg)
    summ = res.summary_dict()
    if args.out_dir:
        od = Path(args.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        render_telemetry_plot(res, od / "telemetry.png")
        export_trajectory_3d_html(res, od / "trajectory_3d.html", embed_mode=args.embed_html)
        (od / "sim_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(summ, ensure_ascii=False, indent=2))
    else:
        print(f"=== Simulation: {res.vehicle_name} ({res.ticks} ticks, {res.flight_time_s:.2f}s) ===")
        for k, v in summ.items():
            if k != "vehicle_name":
                print(f"  {k:<24} {v}")
        if args.out_dir:
            print(f"  Artifacts saved to -> {args.out_dir}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from .physics import StormworksHTTPBridge, install_calibrator_addon

    paths = locate_stormworks(args.sw_dir)
    if args.install_addon:
        ad = install_calibrator_addon(paths, port=args.port)
        print(f"Installed Stormworks HTTP calibrator addon -> {ad}")
        print(f"Enable 'SWStudio Physics Calibrator' in a Stormworks save and connect on localhost:{args.port}.")
        return 0

    bridge = StormworksHTTPBridge(port=args.port)
    bridge.start()
    print(f"Listening for Stormworks HTTP bridge on http://127.0.0.1:{args.port} (timeout={args.wait}s)...")
    import time
    t0 = time.time()
    try:
        while time.time() - t0 < args.wait:
            if bridge.is_connected(within_s=2.0):
                pong = bridge.send_command("ping", timeout_s=3.0)
                print(f"Connected to Stormworks! ping -> {pong}")
                return 0
            time.sleep(0.25)
        print("No Stormworks HTTP heartbeat received within timeout.")
        return 2
    finally:
        bridge.stop()


def _cmd_logger(args: argparse.Namespace) -> int:
    import time
    from .physics import ExternalTelemetryLogger, format_session_summary, install_calibrator_addon

    paths = locate_stormworks(args.sw_dir)
    if args.summary:
        sp = Path(args.summary)
        if sp.is_dir():
            sp = sp / "summary.json"
        if not sp.is_file():
            print(f"Summary file not found: {sp}", file=sys.stderr)
            return 2
        print(format_session_summary(sp))
        return 0

    if args.install_addon:
        ad = install_calibrator_addon(paths, port=args.port)
        print(f"Installed/updated Stormworks telemetry addon -> {ad}")

    logger = ExternalTelemetryLogger(
        port=args.port,
        log_root=Path(args.log_dir) if args.log_dir else None,
        session_name=args.session,
    )
    logger.start()
    print("Waiting for Stormworks (enable addon 'SWStudio Physics Calibrator'). Press Ctrl+C to stop & save summary.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping logger and saving final summary...")
    finally:
        logger.stop()
    print(format_session_summary(logger.summary_path))
    return 0


def _cmd_replay(args):
    from .physics import SimulationEngine, load_calibrated_params
    from .physics.replay import replay

    cat = DefinitionCatalog(locate_stormworks(args.sw_dir))
    model = _load_any(Path(args.input), cat)
    engine = SimulationEngine(model, cat, cal=load_calibrated_params(args.calibration))
    report = replay(args, model, engine)
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with Path(args.out).open("x", encoding="utf8") as f:
            f.write(data)
    else:
        print(data)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swstudio",
        description="Stormworks Vehicle Studio: AI-friendly vehicle builder, multiblock validator, XML compiler & 2D/3D previewer.",
    )
    p.add_argument("--sw-dir", default=None, help="Optional override for local Stormworks install directory.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check local Stormworks installation (strictly local, zero bundled assets).")
    p_doc.set_defaults(func=_cmd_doctor)

    p_cat = sub.add_parser("catalog", help="Search and inspect local Stormworks part definitions.")
    sub_cat = p_cat.add_subparsers(dest="cat_cmd", required=True)

    p_cs = sub_cat.add_parser("search", help="Search local definitions by keyword.")
    p_cs.add_argument("query", help="Search keywords (e.g. 'modular engine', 'jet', 'wheel').")
    p_cs.add_argument("--limit", type=int, default=25)
    p_cs.add_argument("--json", action="store_true")
    p_cs.set_defaults(func=_cmd_catalog_search)

    p_ci = sub_cat.add_parser("info", help="Show full geometry, ports, couplings, and logic nodes of a part.")
    p_ci.add_argument("def_id", help="Stormworks part definition ID (e.g. 'modular_engine_cylinder_straight').")
    p_ci.add_argument("--json", action="store_true")
    p_ci.set_defaults(func=_cmd_catalog_info)

    p_val = sub.add_parser("validate", help="Validate a SWVS YAML/JSON spec or Stormworks vehicle XML.")
    p_val.add_argument("input", help="Path to .yaml, .json, or .xml vehicle file.")
    p_val.add_argument("--json", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

    p_bld = sub.add_parser("build", help="Compile SWVS YAML/JSON spec to Stormworks vehicle XML + optional previews.")
    p_bld.add_argument("spec", help="Path to SWVS .yaml or .json file.")
    p_bld.add_argument("--out", "-o", default=None, help="Output Stormworks .xml path.")
    p_bld.add_argument("--install", action="store_true", help="Also copy compiled XML to local Stormworks AppData vehicles folder.")
    p_bld.add_argument("--preview-dir", default=None, help="Directory to output 2D/3D PNGs & interactive HTML preview.")
    p_bld.add_argument("--color-mode", choices=("category", "paint", "body"), default="category")
    p_bld.add_argument("--slice", default=None, help="Cross-section slice spec, e.g. 'y:0,1' or 'x:0'.")
    p_bld.add_argument("--embed-html", action="store_true")
    p_bld.add_argument("--strict", action="store_true", help="Refuse to write XML if validation has ERRORs.")
    p_bld.add_argument("--json", action="store_true")
    p_bld.set_defaults(func=_cmd_build)

    p_prv = sub.add_parser("preview", help="Generate 2D blueprint, cross-section slices, 3D multi-view PNG & interactive 3D HTML.")
    p_prv.add_argument("input", help="Path to SWVS .yaml/.json or Stormworks .xml file.")
    p_prv.add_argument("--out-dir", "-o", required=True, help="Output directory for previews.")
    p_prv.add_argument("--color-mode", choices=("category", "paint", "body"), default="category")
    p_prv.add_argument("--slice", default=None, help="Cross-section slice spec, e.g. 'y:0,1,2' or 'x:0'.")
    p_prv.add_argument("--embed-html", action="store_true")
    p_prv.add_argument("--json", action="store_true")
    p_prv.set_defaults(func=_cmd_preview)

    p_imp = sub.add_parser("import-xml", help="Convert an existing Stormworks .xml vehicle into editable SWVS JSON.")
    p_imp.add_argument("xml", help="Input Stormworks .xml path.")
    p_imp.add_argument("--out", "-o", required=True, help="Output SWVS .json path.")
    p_imp.set_defaults(func=_cmd_import_xml)

    p_sim = sub.add_parser("sim", help="Run 60 Hz 6-DOF physics + propulsion + Lua microcontroller co-simulation.")
    p_sim.add_argument("input", help="Path to SWVS .yaml/.json or Stormworks .xml file.")
    p_sim.add_argument("--duration", type=float, default=25.0, help="Simulation duration in seconds.")
    p_sim.add_argument("--pos", default="0,2,0", help="Initial world position x,y,z [m].")
    p_sim.add_argument("--vel", default="0,0,0", help="Initial world velocity vx,vy,vz [m/s].")
    p_sim.add_argument("--euler", default="0,0,0", help="Initial Euler deg ex,ey,ez.")
    p_sim.add_argument("--wind", default="0,0,0", help="Ambient wind world velocity wx,wy,wz [m/s].")
    p_sim.add_argument("--body", default=None, help="Optional specific body_id to simulate.")
    p_sim.add_argument("--target", default=None, help="Optional target world position x,y,z [m].")
    p_sim.add_argument("--target-radius", type=float, default=4.0, help="Target hit radius [m].")
    p_sim.add_argument("--stop-on-impact", action="store_true")
    p_sim.add_argument("--set-input", action="append", help="Scheduled input: 't:part.port=val' (repeatable).")
    p_sim.add_argument("--calibration", default=None, help="Optional calibrated params JSON path.")
    p_sim.add_argument("--out-dir", "-o", default=None, help="Output directory for telemetry PNG & 3D trajectory HTML.")
    p_sim.add_argument("--embed-html", action="store_true")
    p_sim.add_argument("--json", action="store_true")
    p_sim.set_defaults(func=_cmd_sim)

    replay = sub.add_parser("replay", help="Compare a 60 Hz model with a recorded vehicle CSV.")
    replay.add_argument("input")
    replay.add_argument("csv")
    replay.add_argument("--channel", action="append", default=[], help="CSV_COLUMN=SIM_FIELD")
    replay.add_argument("--calibration")
    replay.add_argument("--samples", action="store_true", help="Include observed and predicted series.")
    replay.add_argument("-o", "--out", help="Write a new JSON file.")
    replay.set_defaults(func=_cmd_replay)

    p_cal = sub.add_parser("calibrate", help="Install or connect to the Stormworks localhost HTTP telemetry bridge.")
    p_cal.add_argument("--install-addon", action="store_true", help="Install swstudio_calibrator addon to Stormworks AppData.")
    p_cal.add_argument("--port", type=int, default=28561, help="Localhost HTTP port (default 28561; claude_range uses 28461).")
    p_cal.add_argument("--wait", type=float, default=5.0, help="Seconds to wait for Stormworks HTTP heartbeat.")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_log = sub.add_parser("logger", help="Run the live external HTTP telemetry logger (saves CSV/JSONL/summary per vehicle).")
    p_log.add_argument("--port", type=int, default=28561, help="Localhost HTTP port (default 28561).")
    p_log.add_argument("--log-dir", default=None, help="Directory to store timestamped telemetry sessions (default: ./logs).")
    p_log.add_argument("--session", default=None, help="Optional custom session folder name.")
    p_log.add_argument("--install-addon", action="store_true", help="Install/update swstudio_calibrator addon before starting.")
    p_log.add_argument("--summary", default=None, help="Print formatted summary of an existing session folder or summary.json.")
    p_log.set_defaults(func=_cmd_logger)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except StormworksNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
