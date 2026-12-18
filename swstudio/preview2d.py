"""2D orthographic blueprint and cross-section slice renderer for Stormworks vehicles.

Produces high-contrast engineering sheets (Top / Side / Rear + Telemetry & Diagnostics)
and voxel-grid cross-section slice PNGs designed for both human review and vision-capable AIs.
Uses only local Stormworks definitions loaded via DefinitionCatalog.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from .definitions import DefinitionCatalog
from .model import PlacedPart, VehicleModel
from .orientation import Vec3i, add, apply_rt
from .validator import ValidationReport


# Category color palette (RGB 0..1)
CATEGORY_COLORS: Dict[str, Tuple[float, float, float]] = {
    "structure":   (0.45, 0.53, 0.63),  # Slate steel
    "mod_core":    (0.96, 0.45, 0.09),  # Vivid orange (crankshaft/cylinders/belt/clutch)
    "mod_aux":     (0.92, 0.70, 0.03),  # Amber yellow (manifolds/starter/alt/pump)
    "jet":         (0.94, 0.27, 0.27),  # Red-orange (jet stages)
    "pipe":        (0.02, 0.71, 0.83),  # Cyan (trans_* pipes)
    "fluid":       (0.06, 0.73, 0.51),  # Emerald (tanks/radiators/filters/exhausts)
    "propulsion":  (0.39, 0.40, 0.95),  # Indigo (wheels/propellers/fins/rotors)
    "seat":        (0.22, 0.74, 0.97),  # Sky blue (seats/controls)
    "logic":       (0.66, 0.33, 0.97),  # Purple (microprocessors/sensors/radars/gates)
    "electric":    (0.52, 0.80, 0.09),  # Lime (batteries/generators/motors)
    "weapon":      (0.96, 0.25, 0.37),  # Rose red (cannons/ammo/barrels)
    "multibody":   (0.93, 0.28, 0.60),  # Magenta (pivots/turrets/hinges/sliders)
    "other":       (0.58, 0.64, 0.72),  # Neutral gray
}

CATEGORY_LABELS: List[Tuple[str, str]] = [
    ("structure", "Hull / Blocks"),
    ("mod_core", "Modular Eng Core"),
    ("mod_aux", "Manifold / Belt Aux"),
    ("jet", "Jet Engine"),
    ("pipe", "Pipes (Fluid/RPS)"),
    ("fluid", "Tank / Rad / Exhaust"),
    ("propulsion", "Wheels / Aero"),
    ("seat", "Seats / Helm"),
    ("logic", "MC / Sensors / Radar"),
    ("electric", "Battery / Electric"),
    ("weapon", "Weapons / Ammo"),
    ("multibody", "Pivots / Turrets"),
]

BODY_PALETTE: List[Tuple[float, float, float]] = [
    (0.38, 0.65, 0.98),
    (0.98, 0.57, 0.24),
    (0.29, 0.87, 0.50),
    (0.75, 0.52, 0.99),
    (0.96, 0.45, 0.71),
    (0.98, 0.80, 0.08),
    (0.18, 0.83, 0.75),
]


def classify_part_category(def_id: str) -> str:
    d = def_id.lower()
    if d.startswith(("01_", "02_", "03_", "04_", "05_", "06_", "07_", "08_", "09_", "10_", "11_", "12_", "13_", "14_", "15_", "16_", "17_", "18_", "19_", "20_", "21_", "22_", "23_", "24_", "25_", "26_", "27_", "28_", "29_", "30_", "31_", "32_", "33_", "34_", "35_", "36_", "37_", "38_", "39_", "40_", "41_", "42_", "43_", "window", "glass", "hatch", "door_frame")):
        return "structure"
    if d.startswith("modular_engine_"):
        if any(k in d for k in ("crankshaft", "cylinder", "piston", "drive_belt", "power_manifold", "clutch", "flywheel", "gearbox")):
            return "mod_core"
        return "mod_aux"
    if d.startswith("jet_engine_"):
        return "jet"
    if d.startswith("trans_"):
        return "pipe"
    if any(k in d for k in ("fluid_", "water_", "air_filter", "catalytic_", "exhaust")):
        return "fluid"
    if any(k in d for k in ("wheel", "tyre", "propeller", "rotor", "fin", "rudder", "wing", "control_surface")):
        return "propulsion"
    if "seat" in d or "helm" in d or "throttle" in d:
        return "seat"
    if d == "microprocessor" or any(k in d for k in ("radar", "sensor", "gate_", "compass", "gps", "altimeter", "speed", "display", "monitor", "dial", "gauge", "indicator", "button", "key", "switch", "antenna", "radio", "camera", "laser", "gyro")):
        return "logic"
    if any(k in d for k in ("battery", "generator", "motor", "solar", "breaker", "relay", "electric")):
        return "electric"
    if any(k in d for k in ("gun_", "cannon", "ammo", "missile", "warhead", "flare", "chaff", "turret_ring", "weapon")):
        return "weapon"
    if any(k in d for k in ("pivot", "hinge", "slider", "track", "connector", "mag_all", "winch", "door_")):
        return "multibody"
    return "other"


def short_part_code(def_id: str) -> str:
    """2-character compact code for voxel cross-section slice labeling."""
    d = def_id.lower()
    table = [
        ("modular_engine_crankshaft", "CK"),
        ("modular_engine_cylinder", "CY"),
        ("modular_engine_piston", "CY"),
        ("modular_engine_drive_belt", "DB"),
        ("modular_engine_power_manifold", "PM"),
        ("modular_engine_clutch", "CL"),
        ("modular_engine_flywheel", "FW"),
        ("modular_engine_starter", "ST"),
        ("modular_engine_alternator", "AL"),
        ("modular_engine_fluid_pump", "FP"),
        ("modular_engine_air_manifold", "AM"),
        ("modular_engine_air_ram", "AR"),
        ("modular_engine_intake_manifold", "FM"),
        ("modular_engine_exhaust_manifold", "EM"),
        ("modular_engine_coolant_manifold", "CM"),
        ("modular_engine_manifold", "MN"),
        ("modular_engine_gearbox", "GB"),
        ("jet_engine_intake", "JI"),
        ("jet_engine_compressor", "JC"),
        ("jet_engine_combustion", "JB"),
        ("jet_engine_turbine", "JT"),
        ("jet_engine_exhaust", "JE"),
        ("fluid_tank", "TK"),
        ("fluid_radiator", "RD"),
        ("fluid_exhaust", "EX"),
        ("fluid_port", "PT"),
        ("water_inlet", "PT"),
        ("water_spawner", "SP"),
        ("air_filter", "AF"),
        ("catalytic", "CC"),
        ("trans_", "P"),
        ("battery", "BT"),
        ("generator", "GN"),
        ("motor", "MT"),
        ("microprocessor", "MC"),
        ("radar", "RA"),
        ("physics_sensor", "PH"),
        ("wind_sensor", "WS"),
        ("wheel", "WH"),
        ("searchlight", "LT"),
        ("light", "LT"),
        ("seat", "SE"),
        ("pivot", "PV"),
        ("turret", "TR"),
        ("multibody", "MB"),
        ("gun_drum", "DR"),
        ("gun_belt", "BL"),
        ("gun_", "GN"),
        ("ammo", "AM"),
        ("01_block", ""),
        ("02_wedge", "/"),
    ]
    for pref, code in table:
        if pref in d:
            return code
    if d[:2].isdigit():
        return ""
    return d[:2].upper()


def _parse_hex_rgb(hex_str: Optional[str]) -> Optional[Tuple[float, float, float]]:
    if not hex_str:
        return None
    s = hex_str.strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
        except ValueError:
            return None
    return None


def get_part_rgb(
    part: PlacedPart,
    body_index: int,
    color_mode: str = "category",
) -> Tuple[float, float, float]:
    if color_mode == "body":
        return BODY_PALETTE[body_index % len(BODY_PALETTE)]
    if color_mode == "paint":
        rgb = _parse_hex_rgb(part.color)
        if rgb is not None:
            return rgb
        cat = classify_part_category(part.def_id)
        if cat == "structure":
            return (0.76, 0.80, 0.85)
        return CATEGORY_COLORS.get(cat, CATEGORY_COLORS["other"])
    # default: category (highlight non-structure vividly; slightly tint structure by paint if present)
    cat = classify_part_category(part.def_id)
    if cat == "structure":
        rgb = _parse_hex_rgb(part.color)
        if rgb is not None:
            # Blend 55% paint + 45% slate so painted hulls stay distinguishable
            base = CATEGORY_COLORS["structure"]
            return tuple(0.55 * rgb[i] + 0.45 * base[i] for i in range(3))  # type: ignore[return-value]
    return CATEGORY_COLORS.get(cat, CATEGORY_COLORS["other"])


def _collect_voxels(
    model: VehicleModel,
    catalog: DefinitionCatalog,
    color_mode: str,
) -> List[Tuple[Vec3i, Tuple[float, float, float], PlacedPart, int]]:
    """Expand all parts into world voxels with RGB colors."""
    entries: List[Tuple[Vec3i, Tuple[float, float, float], PlacedPart, int]] = []
    for bi, body in enumerate(model.bodies):
        for p in body.parts:
            rgb = get_part_rgb(p, bi, color_mode)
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
                entries.append((wp, rgb, p, bi))
    return entries


def _render_ortho_grid(
    entries: Sequence[Tuple[Vec3i, Tuple[float, float, float], PlacedPart, int]],
    u_idx: int,
    v_idx: int,
    d_idx: int,
    d_sign: int,
    u_min: int,
    u_max: int,
    v_min: int,
    v_max: int,
    d_min: int,
    d_max: int,
) -> np.ndarray:
    """Rasterize voxels into an RGBA image (H, W, 4) with subtle depth shading."""
    w = max(1, u_max - u_min + 1)
    h = max(1, v_max - v_min + 1)
    img = np.zeros((h, w, 4), dtype=np.float32)
    zbuf = np.full((h, w), -10**9, dtype=np.int32)
    d_span = max(1, d_max - d_min)

    for wp, rgb, _p, _bi in entries:
        u = wp[u_idx] - u_min
        v = wp[v_idx] - v_min
        d = wp[d_idx]
        score = d * d_sign
        if 0 <= u < w and 0 <= v < h and score >= zbuf[v, u]:
            zbuf[v, u] = score
            # Depth brightness modulation: closer = brighter (0.72 .. 1.08)
            norm_d = (d - d_min) / d_span if d_sign > 0 else (d_max - d) / d_span
            shade = 0.72 + 0.36 * norm_d
            img[v, u, 0] = min(1.0, rgb[0] * shade)
            img[v, u, 1] = min(1.0, rgb[1] * shade)
            img[v, u, 2] = min(1.0, rgb[2] * shade)
            img[v, u, 3] = 1.0
    return img


def _plot_diagnostic_pins(
    ax: plt.Axes,
    report: Optional[ValidationReport],
    u_idx: int,
    v_idx: int,
) -> None:
    if report is None:
        return
    e_num, w_num = 0, 0
    for diag in report.diagnostics:
        if diag.severity not in ("ERROR", "WARNING") or not diag.locations:
            continue
        if diag.severity == "ERROR":
            e_num += 1
            tag = f"E{e_num}"
            col = "#ef4444"
            edge = "#fef2f2"
        else:
            w_num += 1
            if w_num > 12:
                continue
            tag = f"W{w_num}"
            col = "#f59e0b"
            edge = "#fffbeb"
        loc = diag.locations[0]
        ax.scatter([loc[u_idx]], [loc[v_idx]], s=95, c=col, edgecolors=edge, linewidths=1.3, zorder=10)
        ax.annotate(
            tag,
            (loc[u_idx], loc[v_idx]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color="#ffffff",
            bbox=dict(boxstyle="round,pad=0.16", fc=col, ec=edge, lw=0.7, alpha=0.92),
            zorder=11,
        )


def render_2d_blueprint(
    model: VehicleModel,
    catalog: DefinitionCatalog,
    report: Optional[ValidationReport],
    out_path: str | Path,
    color_mode: str = "category",
    dpi: int = 150,
) -> Path:
    """Render a 2x2 2D orthographic engineering sheet (Top, Side, Rear + Telemetry/Diagnostics)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    entries = _collect_voxels(model, catalog, color_mode)

    if entries:
        xs = [e[0][0] for e in entries]
        ys = [e[0][1] for e in entries]
        zs = [e[0][2] for e in entries]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        z0, z1 = min(zs), max(zs)
    else:
        x0, x1, y0, y1, z0, z1 = -2, 2, -2, 2, -2, 2

    pad = 2
    bg = "#0b1120"
    panel_bg = "#111827"
    grid_col = "#334155"
    text_col = "#e2e8f0"
    muted_col = "#94a3b8"

    fig = plt.figure(figsize=(15.5, 10.5), dpi=dpi, facecolor=bg)
    gs = fig.add_gridspec(2, 2, left=0.05, right=0.98, top=0.92, bottom=0.06, wspace=0.16, hspace=0.22)

    title_str = f"SW Vehicle Blueprint — {model.name}  (mode: {color_mode})"
    status_badge = ""
    if report is not None:
        status_badge = f"   |   {'PASS' if report.ok else 'FAIL'}  ({len(report.errors)} Errors, {len(report.warnings)} Warnings)"
    fig.suptitle(title_str + status_badge, color="#f8fafc", fontsize=14, fontweight="bold", y=0.965)

    def setup_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str, u_lo: int, u_hi: int, v_lo: int, v_hi: int) -> None:
        ax.set_facecolor(panel_bg)
        ax.set_title(title, color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color=muted_col, fontsize=8.5)
        ax.set_ylabel(ylabel, color=muted_col, fontsize=8.5)
        ax.set_xlim(u_lo - pad - 0.5, u_hi + pad + 0.5)
        ax.set_ylim(v_lo - pad - 0.5, v_hi + pad + 0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color=grid_col, linestyle="--", linewidth=0.5, alpha=0.55)
        ax.tick_params(colors=muted_col, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
        ax.axhline(0, color="#475569", linewidth=0.8, alpha=0.7)
        ax.axvline(0, color="#475569", linewidth=0.8, alpha=0.7)

    # 1. Top View (-X Left .. +X Right, -Z Rear .. +Z Forward UP)
    ax_top = fig.add_subplot(gs[0, 0])
    img_top = _render_ortho_grid(entries, 0, 2, 1, +1, x0, x1, z0, z1, y0, y1)
    ax_top.imshow(img_top, origin="lower", extent=(x0 - 0.5, x1 + 0.5, z0 - 0.5, z1 + 0.5), interpolation="nearest")
    setup_ax(ax_top, "TOP VIEW  (+Z Forward ↑, +X Right →)", "X (voxels: -Left / +Right)", "Z (voxels: -Rear / +Forward)", x0, x1, z0, z1)
    if report is not None:
        cx, cy, cz = report.center_of_mass_voxels
        ax_top.plot([cx], [cz], marker="+", markersize=12, markeredgewidth=2.0, color="#38bdf8", zorder=9)
        ax_top.plot([cx], [cz], marker="o", markersize=7, fillstyle="none", markeredgewidth=1.4, color="#38bdf8", zorder=9)
    _plot_diagnostic_pins(ax_top, report, 0, 2)

    # 2. Right Side View (-Z Rear .. +Z Forward →, -Y Down .. +Y Up ↑)
    ax_side = fig.add_subplot(gs[0, 1])
    img_side = _render_ortho_grid(entries, 2, 1, 0, +1, z0, z1, y0, y1, x0, x1)
    ax_side.imshow(img_side, origin="lower", extent=(z0 - 0.5, z1 + 0.5, y0 - 0.5, y1 + 0.5), interpolation="nearest")
    setup_ax(ax_side, "RIGHT SIDE VIEW  (+Z Forward →, +Y Up ↑)", "Z (voxels: -Rear / +Forward)", "Y (voxels: -Down / +Up)", z0, z1, y0, y1)
    if report is not None:
        cx, cy, cz = report.center_of_mass_voxels
        ax_side.plot([cz], [cy], marker="+", markersize=12, markeredgewidth=2.0, color="#38bdf8", zorder=9)
        ax_side.plot([cz], [cy], marker="o", markersize=7, fillstyle="none", markeredgewidth=1.4, color="#38bdf8", zorder=9)
    _plot_diagnostic_pins(ax_side, report, 2, 1)

    # 3. Rear View (-X Left .. +X Right →, -Y Down .. +Y Up ↑)
    ax_rear = fig.add_subplot(gs[1, 0])
    img_rear = _render_ortho_grid(entries, 0, 1, 2, -1, x0, x1, y0, y1, z0, z1)
    ax_rear.imshow(img_rear, origin="lower", extent=(x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5), interpolation="nearest")
    setup_ax(ax_rear, "REAR VIEW  (-X Left / +X Right →, +Y Up ↑)", "X (voxels: -Left / +Right)", "Y (voxels: -Down / +Up)", x0, x1, y0, y1)
    if report is not None:
        cx, cy, cz = report.center_of_mass_voxels
        ax_rear.plot([cx], [cy], marker="+", markersize=12, markeredgewidth=2.0, color="#38bdf8", zorder=9)
        ax_rear.plot([cx], [cy], marker="o", markersize=7, fillstyle="none", markeredgewidth=1.4, color="#38bdf8", zorder=9)
    _plot_diagnostic_pins(ax_rear, report, 0, 1)

    # 4. Telemetry, Legend & Diagnostics panel
    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.set_facecolor(panel_bg)
    ax_info.set_xlim(0, 1)
    ax_info.set_ylim(0, 1)
    ax_info.axis("off")
    rect = patches.FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.01", facecolor=panel_bg, edgecolor="#334155", linewidth=1.2)
    ax_info.add_patch(rect)

    dx, dy, dz = (x1 - x0 + 1), (y1 - y0 + 1), (z1 - z0 + 1)
    ax_info.text(0.04, 0.94, "SPECIFICATIONS & DIAGNOSTICS", color="#f8fafc", fontsize=10.5, fontweight="bold", va="top")

    if report is not None:
        cx, cy, cz = report.center_of_mass_voxels
        mx, my, mz = report.center_of_mass_meters
        drive_str = f"   |   Drive: {report.drivetrain_summary}" if report.total_wheels > 0 else ""
        stats_lines = [
            f"Size:   {dx} x {dy} x {dz} voxels  ({dx*0.25:.2f}m W x {dy*0.25:.2f}m H x {dz*0.25:.2f}m L)",
            f"BBox:   X[{x0}..{x1}]  Y[{y0}..{y1}]  Z[{z0}..{z1}]",
            f"Mass:   {report.total_mass:.1f} kg   |   Bodies: {report.body_count}   |   Parts: {report.part_count}   |   Voxels: {report.voxel_count}",
            f"CoM:    ({cx:.2f}, {cy:.2f}, {cz:.2f}) vox   /   ({mx:.2f}, {my:.2f}, {mz:.2f}) m   [cyan crosshair]",
            f"Power:  ModEng: {report.modular_engines_found}   |   JetEng: {report.jet_engines_found}{drive_str}",
        ]
    else:
        stats_lines = [
            f"Size:   {dx} x {dy} x {dz} voxels  ({dx*0.25:.2f}m W x {dy*0.25:.2f}m H x {dz*0.25:.2f}m L)",
            f"Bodies: {len(model.bodies)}   |   Parts: {len(model.all_parts())}",
        ]

    y_cur = 0.87
    for line in stats_lines:
        ax_info.text(0.04, y_cur, line, color=text_col, fontsize=8.3, family="monospace", va="top")
        y_cur -= 0.052

    # Category color legend (3 columns x 4 rows)
    if color_mode == "category":
        ax_info.text(0.04, y_cur - 0.015, "COLOR LEGEND (Category Mode)", color="#cbd5e1", fontsize=8.5, fontweight="bold", va="top")
        y_cur -= 0.06
        for idx_l, (ckey, clabel) in enumerate(CATEGORY_LABELS):
            col_i = idx_l % 3
            row_i = idx_l // 3
            lx = 0.04 + col_i * 0.315
            ly = y_cur - row_i * 0.048
            sw = patches.Rectangle((lx, ly - 0.022), 0.028, 0.024, facecolor=CATEGORY_COLORS[ckey], edgecolor="#0f172a", linewidth=0.5)
            ax_info.add_patch(sw)
            ax_info.text(lx + 0.036, ly - 0.01, clabel, color=text_col, fontsize=7.6, va="center")
        y_cur -= 0.22
    elif color_mode == "body":
        ax_info.text(0.04, y_cur - 0.015, "BODY COLOR LEGEND", color="#cbd5e1", fontsize=8.5, fontweight="bold", va="top")
        y_cur -= 0.06
        for bi, b in enumerate(model.bodies[:9]):
            col_i = bi % 3
            row_i = bi // 3
            lx = 0.04 + col_i * 0.315
            ly = y_cur - row_i * 0.048
            sw = patches.Rectangle((lx, ly - 0.022), 0.028, 0.024, facecolor=BODY_PALETTE[bi % len(BODY_PALETTE)], edgecolor="#0f172a", linewidth=0.5)
            ax_info.add_patch(sw)
            ax_info.text(lx + 0.036, ly - 0.01, f"{b.body_id} ({len(b.parts)})", color=text_col, fontsize=7.6, va="center")
        y_cur -= 0.16

    # Diagnostics list
    ax_info.plot([0.04, 0.96], [y_cur + 0.01, y_cur + 0.01], color="#334155", linewidth=0.8)
    y_cur -= 0.02
    if report is None:
        ax_info.text(0.04, y_cur, "Validation not run.", color=muted_col, fontsize=8.5, va="top")
    elif not report.diagnostics:
        ax_info.text(0.04, y_cur, "ALL VALIDATION CHECKS PASSED (0 errors, 0 warnings)", color="#22c55e", fontsize=9.2, fontweight="bold", va="top")
    else:
        hdr_col = "#f87171" if report.errors else "#fbbf24"
        ax_info.text(0.04, y_cur, f"DIAGNOSTICS ({len(report.errors)} Errors, {len(report.warnings)} Warnings):", color=hdr_col, fontsize=8.8, fontweight="bold", va="top")
        y_cur -= 0.048
        e_i, w_i = 0, 0
        shown = 0
        for diag in report.diagnostics:
            if shown >= 7 or y_cur < 0.05:
                rem = len(report.diagnostics) - shown
                if rem > 0:
                    ax_info.text(0.04, y_cur, f"... and {rem} more diagnostic(s) (see JSON/CLI report)", color=muted_col, fontsize=7.6, va="top")
                break
            if diag.severity == "ERROR":
                e_i += 1
                tag, tcol = f"[E{e_i}]", "#f87171"
            elif diag.severity == "WARNING":
                w_i += 1
                tag, tcol = f"[W{w_i}]", "#fbbf24"
            else:
                tag, tcol = "[I]", "#38bdf8"
            loc_s = f" @{diag.locations[0]}" if diag.locations else ""
            msg = f"{tag} {diag.code}{loc_s}: {diag.message}"
            if len(msg) > 96:
                msg = msg[:93] + "..."
            ax_info.text(0.04, y_cur, msg, color=tcol, fontsize=7.3, family="monospace", va="top")
            y_cur -= 0.043
            shown += 1

    fig.savefig(out, dpi=dpi, facecolor=bg)
    plt.close(fig)
    return out


def render_cross_section(
    model: VehicleModel,
    catalog: DefinitionCatalog,
    report: Optional[ValidationReport],
    out_path: str | Path,
    axis: str = "y",
    positions: Optional[Sequence[int]] = None,
    color_mode: str = "category",
    dpi: int = 150,
) -> Path:
    """Render 1 to 3 labeled voxel cross-section slices along axis ('x', 'y', or 'z').

    If `positions` is None, automatically picks up to 3 informative planes (e.g. engine/warning/CoM planes).
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")

    entries = _collect_voxels(model, catalog, color_mode)
    if not entries:
        raise ValueError("Vehicle has no voxels to slice.")

    ax_idx = {"x": 0, "y": 1, "z": 2}[axis]
    # Axes displayed on the slice plane
    if axis == "y":
        u_idx, v_idx = 0, 2
        u_lbl, v_lbl = "X (-Left / +Right)", "Z (-Rear / +Forward)"
    elif axis == "x":
        u_idx, v_idx = 2, 1
        u_lbl, v_lbl = "Z (-Rear / +Forward)", "Y (-Down / +Up)"
    else:
        u_idx, v_idx = 0, 1
        u_lbl, v_lbl = "X (-Left / +Right)", "Y (-Down / +Up)"

    all_u = [e[0][u_idx] for e in entries]
    all_v = [e[0][v_idx] for e in entries]
    u0, u1 = min(all_u), max(all_u)
    v0, v1 = min(all_v), max(all_v)

    if positions is None:
        # Score each slice plane by number of non-structural functional parts + diagnostic hits
        plane_scores: Dict[int, int] = {}
        for wp, _rgb, p, _bi in entries:
            plane = wp[ax_idx]
            w = 5 if classify_part_category(p.def_id) != "structure" else 1
            plane_scores[plane] = plane_scores.get(plane, 0) + w
        if report:
            for d in report.diagnostics:
                for loc in d.locations:
                    plane_scores[loc[ax_idx]] = plane_scores.get(loc[ax_idx], 0) + 15
        top_planes = sorted(plane_scores.keys(), key=lambda k: (-plane_scores[k], k))[:3]
        positions = sorted(top_planes)
    else:
        positions = list(positions)

    n = max(1, len(positions))
    bg = "#0b1120"
    panel_bg = "#111827"
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 6.2), dpi=dpi, facecolor=bg)
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f"Cross-Section Slice ({axis.upper()}-axis) — {model.name}",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    for ax, slice_val in zip(axes, positions):
        ax.set_facecolor(panel_bg)
        ax.set_title(f"{axis.upper()} = {slice_val}  ({slice_val * 0.25:+.2f}m)", color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(u_lbl, color="#94a3b8", fontsize=8.5)
        ax.set_ylabel(v_lbl, color="#94a3b8", fontsize=8.5)
        ax.set_xlim(u0 - 1.5, u1 + 1.5)
        ax.set_ylim(v0 - 1.5, v1 + 1.5)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#334155", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

        # Integer grid ticks when compact enough
        span = max(u1 - u0 + 1, v1 - v0 + 1)
        if span <= 26:
            ax.set_xticks(range(u0, u1 + 1))
            ax.set_yticks(range(v0, v1 + 1))

        # Draw voxels on this slice
        for wp, rgb, part, _bi in entries:
            if wp[ax_idx] != slice_val:
                continue
            uu, vv = wp[u_idx], wp[v_idx]
            rect = patches.Rectangle(
                (uu - 0.48, vv - 0.48), 0.96, 0.96,
                facecolor=rgb,
                edgecolor="#0f172a",
                linewidth=0.8,
            )
            ax.add_patch(rect)
            code = short_part_code(part.def_id)
            if code and span <= 30:
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                tcol = "#0f172a" if lum > 0.55 else "#f8fafc"
                ax.text(uu, vv, code, color=tcol, fontsize=max(5.5, min(8.0, 140.0 / max(span, 10))), ha="center", va="center", fontweight="bold")

        # Diagnostic markers landing on this slice
        if report:
            for d in report.diagnostics:
                if d.severity not in ("ERROR", "WARNING"):
                    continue
                for loc in d.locations:
                    if loc[ax_idx] == slice_val:
                        ecol = "#ef4444" if d.severity == "ERROR" else "#f59e0b"
                        ring = patches.Rectangle(
                            (loc[u_idx] - 0.5, loc[v_idx] - 0.5), 1.0, 1.0,
                            facecolor="none", edgecolor=ecol, linewidth=2.2, zorder=10,
                        )
                        ax.add_patch(ring)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out, dpi=dpi, facecolor=bg)
    plt.close(fig)
    return out
