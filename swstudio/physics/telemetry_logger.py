"""External HTTP Telemetry Logger for Stormworks Vehicle Studio (swstudio).

Receives live 10-30 Hz telemetry streamed from the `swstudio_calibrator` Stormworks
Mission Addon (`server.httpGet` -> `http://127.0.0.1:28561`), persists per-vehicle
CSV time-series + JSONL event logs + per-mode steady-state & flight summaries to disk,
and provides live console output + direct comparison against `swstudio.physics`.
"""
from __future__ import annotations

import csv
import json
import math
import queue
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, IO, List, Optional, Tuple


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sanitize_col(name: str) -> str:
    out = []
    for ch in name.strip():
        if ch.isalnum() or ch in ("_", "-", ":"):
            out.append(ch)
        elif ch in (" ", "/", ".", "[", "]", "(", ")", "%", "+"):
            out.append("_")
    s = "".join(out).strip("_")
    while "__" in s:
        s = s.replace("__", "_")
    return s or "field"


@dataclass
class ModeAccumulator:
    mode_key: str
    start_t_s: float
    last_t_s: float
    samples: int = 0
    recent: Deque[Dict[str, float]] = field(default_factory=lambda: deque(maxlen=60))

    def add(self, t_s: float, dials: Dict[str, float]) -> None:
        self.last_t_s = t_s
        self.samples += 1
        self.recent.append(dict(dials))

    def steady_means(self) -> Dict[str, float]:
        if not self.recent:
            return {}
        keys = list(self.recent[-1].keys())
        out: Dict[str, float] = {}
        n = len(self.recent)
        for k in keys:
            out[k] = round(sum(r.get(k, 0.0) for r in self.recent) / n, 4)
        return out


@dataclass
class VehicleSession:
    vid: int
    profile: str
    csv_path: Path
    mass: float = 0.0
    voxels: int = 0
    dial_names: List[str] = field(default_factory=list)
    button_names: List[str] = field(default_factory=list)
    first_tick: Optional[int] = None
    last_tick: Optional[int] = None
    origin_pos: Optional[Tuple[float, float, float]] = None
    prev_pos: Optional[Tuple[float, float, float]] = None
    prev_t_s: Optional[float] = None
    sample_count: int = 0
    max_speed_ms: float = 0.0
    max_alt_m: float = -1e9
    max_alt_rel_m: float = 0.0
    max_horiz_dist_m: float = 0.0
    last_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    last_dials: Dict[str, float] = field(default_factory=dict)
    last_buttons: Dict[str, int] = field(default_factory=dict)
    target_xz: Optional[Tuple[float, float]] = None
    min_target_dist_m: Optional[float] = None
    current_mode: str = ""
    modes: Dict[str, ModeAccumulator] = field(default_factory=dict)
    _csv_file: Optional[IO[str]] = field(default=None, repr=False)
    _csv_writer: Any = field(default=None, repr=False)
    _csv_columns: List[str] = field(default_factory=list, repr=False)
    _last_print_wall: float = 0.0

    def close(self) -> None:
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except OSError:
                pass
            self._csv_file = None
            self._csv_writer = None

    def ensure_csv(self, dial_keys: List[str], btn_keys: List[str]) -> None:
        if self._csv_writer is not None:
            return
        base_cols = [
            "wall_ts",
            "tick",
            "sim_t_s",
            "x",
            "y",
            "z",
            "speed_ms",
            "alt_rel_m",
            "horiz_dist_m",
            "pitch_deg",
            "fx",
            "fy",
            "fz",
        ]
        d_cols = [f"dial:{k}" for k in dial_keys]
        b_cols = [f"btn:{k}" for k in btn_keys]
        self._csv_columns = base_cols + d_cols + b_cols
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(self._csv_columns)
        self._csv_file.flush()

    def record(
        self,
        tick: int,
        pos: Tuple[float, float, float],
        fwd: Tuple[float, float, float],
        dials: Dict[str, float],
        buttons: Dict[str, int],
        shared_target_xz: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float, bool]:
        """Record one telemetry sample; returns (sim_t_s, speed_ms, mode_changed)."""
        if self.first_tick is None:
            self.first_tick = tick
        sim_t_s = max(0.0, (tick - self.first_tick) / 60.0)
        x, y, z = pos
        fx, fy, fz = fwd

        if self.origin_pos is None:
            self.origin_pos = (x, y, z)
        ox, oy, oz = self.origin_pos
        alt_rel = y - oy
        horiz_dist = math.hypot(x - ox, z - oz)

        speed_ms = 0.0
        if self.prev_pos is not None and self.prev_t_s is not None:
            dt = sim_t_s - self.prev_t_s
            if dt > 1e-4:
                speed_ms = math.sqrt(
                    (x - self.prev_pos[0]) ** 2
                    + (y - self.prev_pos[1]) ** 2
                    + (z - self.prev_pos[2]) ** 2
                ) / dt
        self.prev_pos = (x, y, z)
        self.prev_t_s = sim_t_s
        self.last_tick = tick
        self.last_pos = (x, y, z)
        self.sample_count += 1

        if speed_ms > self.max_speed_ms:
            self.max_speed_ms = speed_ms
        if y > self.max_alt_m:
            self.max_alt_m = y
        if alt_rel > self.max_alt_rel_m:
            self.max_alt_rel_m = alt_rel
        if horiz_dist > self.max_horiz_dist_m:
            self.max_horiz_dist_m = horiz_dist

        tgt = shared_target_xz or self.target_xz
        if tgt is not None:
            self.target_xz = tgt
            d_tgt = math.hypot(x - tgt[0], z - tgt[1])
            if self.min_target_dist_m is None or d_tgt < self.min_target_dist_m:
                self.min_target_dist_m = d_tgt

        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, fy))))

        self.last_dials = dict(dials)
        self.last_buttons = dict(buttons)

        # Build mode signature from active buttons (stable sorted string)
        active_btns = [k for k, v in sorted(buttons.items()) if v]
        mode_key = "+".join(active_btns) if active_btns else "IDLE"
        mode_changed = mode_key != self.current_mode
        self.current_mode = mode_key
        acc = self.modes.get(mode_key)
        if acc is None:
            acc = ModeAccumulator(mode_key=mode_key, start_t_s=sim_t_s, last_t_s=sim_t_s)
            self.modes[mode_key] = acc
        acc.add(sim_t_s, dials)

        d_keys = self.dial_names if self.dial_names else sorted(dials.keys())
        b_keys = self.button_names if self.button_names else sorted(buttons.keys())
        self.ensure_csv(d_keys, b_keys)

        row: List[Any] = [
            f"{time.time():.3f}",
            tick,
            f"{sim_t_s:.3f}",
            f"{x:.3f}",
            f"{y:.3f}",
            f"{z:.3f}",
            f"{speed_ms:.3f}",
            f"{alt_rel:.3f}",
            f"{horiz_dist:.3f}",
            f"{pitch_deg:.2f}",
            f"{fx:.4f}",
            f"{fy:.4f}",
            f"{fz:.4f}",
        ]
        for col in self._csv_columns[13:]:
            if col.startswith("dial:"):
                k = col[5:]
                row.append(f"{dials.get(k, 0.0):.4f}")
            elif col.startswith("btn:"):
                k = col[4:]
                row.append(int(buttons.get(k, 0)))
            else:
                row.append("")
        assert self._csv_writer is not None and self._csv_file is not None
        self._csv_writer.writerow(row)
        self._csv_file.flush()
        return sim_t_s, speed_ms, mode_changed

    def to_summary_dict(self) -> Dict[str, Any]:
        dur_s = 0.0
        if self.first_tick is not None and self.last_tick is not None:
            dur_s = round(max(0.0, (self.last_tick - self.first_tick) / 60.0), 2)
        return {
            "vid": self.vid,
            "profile": self.profile,
            "csv_file": self.csv_path.name,
            "mass_kg": self.mass,
            "voxels": self.voxels,
            "samples": self.sample_count,
            "duration_s": dur_s,
            "kinematics": {
                "origin_xyz": [round(v, 2) for v in self.origin_pos] if self.origin_pos else None,
                "last_xyz": [round(v, 2) for v in self.last_pos],
                "max_speed_ms": round(self.max_speed_ms, 2),
                "max_alt_m": round(self.max_alt_m, 2) if self.max_alt_m > -1e8 else None,
                "max_alt_rel_m": round(self.max_alt_rel_m, 2),
                "max_horiz_dist_m": round(self.max_horiz_dist_m, 2),
                "target_xz": list(self.target_xz) if self.target_xz else None,
                "min_target_horiz_cpa_m": round(self.min_target_dist_m, 2) if self.min_target_dist_m is not None else None,
            },
            "modes": {
                mk: {
                    "samples": acc.samples,
                    "start_t_s": round(acc.start_t_s, 2),
                    "last_t_s": round(acc.last_t_s, 2),
                    "steady_means": acc.steady_means(),
                }
                for mk, acc in self.modes.items()
            },
        }


class ExternalTelemetryLogger:
    """Multi-vehicle localhost HTTP telemetry logger compatible with `swstudio_calibrator`."""

    def __init__(
        self,
        port: int = 28561,
        log_root: Optional[Path] = None,
        session_name: Optional[str] = None,
        quiet: bool = False,
    ) -> None:
        self.port = port
        self.quiet = quiet
        base = log_root or (Path(__file__).resolve().parent.parent.parent / "logs")
        sname = session_name or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = base / sname
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.session_dir / "events.jsonl"
        self.summary_path = self.session_dir / "summary.json"

        self._lock = threading.Lock()
        self._vehicles: Dict[int, VehicleSession] = {}
        self._latest_vls_target_xz: Optional[Tuple[float, float]] = None
        self._cmd_q: "queue.Queue[str]" = queue.Queue()
        self._results: Dict[str, str] = {}
        self._res_events: Dict[str, threading.Event] = {}
        self._raw_logs: Dict[str, List[str]] = {}
        self._next_id = 1
        self._last_poll_t = 0.0
        self._connected_announced = False
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._events_file: Optional[IO[str]] = self.events_path.open("a", encoding="utf-8")

    def _emit(self, msg: str) -> None:
        if not self.quiet:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {msg}", flush=True)

    def _write_event(self, payload: Dict[str, Any]) -> None:
        payload = {"wall_ts": round(time.time(), 3), **payload}
        if self._events_file is not None:
            self._events_file.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._events_file.flush()

    def _get_or_create_vehicle(
        self,
        vid: int,
        profile: str,
        mass: float = 0.0,
        voxels: int = 0,
        dial_names: Optional[List[str]] = None,
        button_names: Optional[List[str]] = None,
    ) -> VehicleSession:
        vs = self._vehicles.get(vid)
        if vs is None:
            safe_prof = _sanitize_col(profile or "vehicle")
            csv_path = self.session_dir / f"{safe_prof}_vid{vid}.csv"
            vs = VehicleSession(
                vid=vid,
                profile=profile or "vehicle",
                csv_path=csv_path,
                mass=mass,
                voxels=voxels,
                dial_names=list(dial_names or []),
                button_names=list(button_names or []),
            )
            self._vehicles[vid] = vs
        else:
            if profile and vs.profile == "vehicle":
                vs.profile = profile
            if mass > 0:
                vs.mass = mass
            if voxels > 0:
                vs.voxels = voxels
            if dial_names and not vs.dial_names:
                vs.dial_names = list(dial_names)
            if button_names and not vs.button_names:
                vs.button_names = list(button_names)
        return vs

    def _handle_event(self, qs: Dict[str, List[str]]) -> None:
        etype = qs.get("type", ["event"])[0]
        vid = int(_safe_float(qs.get("vid", ["0"])[0], 0))
        profile = qs.get("profile", [""])[0]
        mass = _safe_float(qs.get("mass", ["0"])[0], 0.0)
        voxels = int(_safe_float(qs.get("voxels", ["0"])[0], 0))
        dials_raw = qs.get("dials", [""])[0]
        btns_raw = qs.get("buttons", [""])[0]
        note = qs.get("note", [""])[0]
        dials = [s for s in dials_raw.split("|") if s] if dials_raw else []
        btns = [s for s in btns_raw.split("|") if s] if btns_raw else []

        with self._lock:
            self._write_event({
                "type": etype,
                "vid": vid,
                "profile": profile,
                "mass": mass,
                "voxels": voxels,
                "dials": dials,
                "buttons": btns,
                "note": note,
            })
            if etype == "load" and vid > 0:
                self._get_or_create_vehicle(vid, profile or f"veh_{vid}", mass, voxels, dials, btns)
                self._emit(
                    f"TRACKING [{profile or 'vehicle'}] vid={vid} "
                    f"(mass={mass:.1f}kg, {len(dials)} dials, {len(btns)} buttons)"
                )
            elif etype == "despawn" and vid in self._vehicles:
                vs = self._vehicles[vid]
                self._emit(
                    f"DESPAWN  [{vs.profile}] vid={vid} samples={vs.sample_count} "
                    f"maxSpd={vs.max_speed_ms:.1f}m/s maxRange={vs.max_horiz_dist_m:.1f}m"
                )
                self.save_summary_unlocked()
            elif etype == "note":
                self._emit(f"NOTE     {note}")
            elif etype == "damage":
                self._emit(f"DAMAGE   vid={vid} {note}")

    def _handle_telemetry(self, qs: Dict[str, List[str]]) -> None:
        vid = int(_safe_float(qs.get("vid", ["0"])[0], 0))
        if vid <= 0:
            return
        profile = qs.get("p", ["vehicle"])[0]
        tick = int(_safe_float(qs.get("t", ["0"])[0], 0))
        data = qs.get("d", [""])[0]

        pos = [0.0, 0.0, 0.0]
        fwd = [0.0, 0.0, 1.0]
        dials: Dict[str, float] = {}
        buttons: Dict[str, int] = {}

        for tok in data.split(";"):
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "x":
                pos[0] = _safe_float(v)
            elif k == "y":
                pos[1] = _safe_float(v)
            elif k == "z":
                pos[2] = _safe_float(v)
            elif k == "fx":
                fwd[0] = _safe_float(v)
            elif k == "fy":
                fwd[1] = _safe_float(v)
            elif k == "fz":
                fwd[2] = _safe_float(v)
            elif k.startswith("D:"):
                dials[k[2:]] = _safe_float(v)
            elif k.startswith("B:"):
                buttons[k[2:]] = 1 if v in ("1", "true", "True") else 0

        with self._lock:
            vs = self._get_or_create_vehicle(vid, profile)
            # Capture launcher target X/Z for automatic missile CPA computation!
            if "LOG:TGT_X" in dials and "LOG:TGT_Z" in dials:
                tx, tz = dials["LOG:TGT_X"], dials["LOG:TGT_Z"]
                if abs(tx) > 1.0 or abs(tz) > 1.0:
                    self._latest_vls_target_xz = (tx, tz)
            shared_tgt = self._latest_vls_target_xz if "missile" in vs.profile else None

            sim_t_s, speed_ms, mode_changed = vs.record(
                tick=tick,
                pos=(pos[0], pos[1], pos[2]),
                fwd=(fwd[0], fwd[1], fwd[2]),
                dials=dials,
                buttons=buttons,
                shared_target_xz=shared_tgt,
            )

            now = time.time()
            if mode_changed and vs.sample_count > 1:
                self._write_event({
                    "type": "mode_change",
                    "vid": vid,
                    "profile": vs.profile,
                    "sim_t_s": round(sim_t_s, 2),
                    "mode": vs.current_mode,
                })
                self._emit(f"MODE     [{vs.profile} vid={vid}] t={sim_t_s:.1f}s -> {vs.current_mode}")

            # Compact periodic console status every ~2.0s per active vehicle
            if now - vs._last_print_wall >= 2.0:
                vs._last_print_wall = now
                self._print_live_line(vs, sim_t_s, speed_ms)
                self.save_summary_unlocked()

    def _print_live_line(self, vs: VehicleSession, sim_t_s: float, speed_ms: float) -> None:
        d = vs.last_dials
        if "rocket" in vs.profile or "missile" in vs.profile:
            extras = []
            if "LOG:FUEL" in d:
                extras.append(f"Fuel={d['LOG:FUEL']*100:.0f}%")
            if "LOG:PHASE" in d:
                extras.append(f"Ph={int(d['LOG:PHASE'])}")
            if "LOG:TGT_DIST" in d and d["LOG:TGT_DIST"] > 0:
                extras.append(f"TgtD={d['LOG:TGT_DIST']:.0f}m")
            cpa_s = f" CPA={vs.min_target_dist_m:.2f}m" if vs.min_target_dist_m is not None else ""
            ex_s = (" | " + " ".join(extras)) if extras else ""
            self._emit(
                f"FLIGHT   [{vs.profile} vid={vs.vid}] t={sim_t_s:5.1f}s | "
                f"Spd={speed_ms:5.1f}m/s Alt={vs.last_pos[1]:5.1f}m Rng={vs.max_horiz_dist_m:6.1f}m{cpa_s}{ex_s}"
            )
            return

        # Generator / Propulsion bench line
        parts = []
        for k, label, fmt in [
            ("Medium Gen [SW]", "SW", "{:.2f}"),
            ("Engine RPS", "EngRPS", "{:.2f}"),
            ("Jet Turbine RPS", "JetRPS", "{:.2f}"),
            ("Piston RPS", "PistRPS", "{:.2f}"),
            ("Steam Press [bar]", "Press", "{:.2f}bar"),
            ("AFR (Stoich 0.2)", "AFR", "{:.2f}"),
            ("AFR (Target ~13.7)", "AFR", "{:.2f}"),
            ("Jet Throttle [%]", "Thr", "{:.1f}%"),
            ("Cylinder Temp [C]", "Temp", "{:.1f}C"),
            ("Boiler Temp [C]", "Boil", "{:.1f}C"),
            ("Condenser Temp [C]", "Cond", "{:.1f}C"),
            ("Jet Core Temp [C]", "Core", "{:.1f}C"),
        ]:
            if k in d:
                parts.append(f"{label}={fmt.format(d[k])}")
        if not parts:
            parts = [f"{k}={v:.2f}" for k, v in list(d.items())[:5]]
        self._emit(
            f"DATA     [{vs.profile} vid={vs.vid} | {vs.current_mode}] "
            f"t={sim_t_s:5.1f}s | " + " | ".join(parts)
        )

    def save_summary_unlocked(self) -> Dict[str, Any]:
        summary = {
            "session_dir": str(self.session_dir),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "port": self.port,
            "vehicles": {str(vid): vs.to_summary_dict() for vid, vs in sorted(self._vehicles.items())},
        }
        tmp = self.summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.summary_path)
        return summary

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            return self.save_summary_unlocked()

    def start(self) -> None:
        logger = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/cmd":
                    logger._last_poll_t = time.time()
                    if not logger._connected_announced:
                        logger._connected_announced = True
                        logger._emit("CONNECTED to Stormworks addon (swstudio_calibrator)!")
                    try:
                        cmd = logger._cmd_q.get_nowait()
                    except queue.Empty:
                        cmd = "none"
                    body = cmd.encode("utf-8")
                elif parsed.path == "/telemetry":
                    logger._last_poll_t = time.time()
                    if not logger._connected_announced:
                        logger._connected_announced = True
                        logger._emit("CONNECTED to Stormworks addon (swstudio_calibrator)!")
                    logger._handle_telemetry(qs)
                    body = b"ok"
                elif parsed.path == "/event":
                    logger._last_poll_t = time.time()
                    logger._handle_event(qs)
                    body = b"ok"
                elif parsed.path == "/res":
                    cid = qs.get("id", [""])[0]
                    data = qs.get("d", [""])[0]
                    with logger._lock:
                        logger._results[cid] = data
                        ev = logger._res_events.get(cid)
                        if ev:
                            ev.set()
                    body = b"ok"
                elif parsed.path == "/log":
                    ch = qs.get("c", ["default"])[0]
                    data = qs.get("d", [""])[0]
                    with logger._lock:
                        logger._raw_logs.setdefault(ch, []).append(data)
                        logger._write_event({"type": "raw_log", "channel": ch, "data": data})
                    body = b"ok"
                elif parsed.path == "/status":
                    body = json.dumps(logger.get_summary(), ensure_ascii=False).encode("utf-8")
                else:
                    body = b"swstudio_telemetry_logger_ok"

                self.send_response(200)
                ctype = "application/json; charset=utf-8" if parsed.path == "/status" else "text/plain; charset=utf-8"
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._emit(f"SWVS External Telemetry Logger listening on http://127.0.0.1:{self.port}")
        self._emit(f"Saving session logs to: {self.session_dir}")

    def stop(self) -> Dict[str, Any]:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        with self._lock:
            summary = self.save_summary_unlocked()
            for vs in self._vehicles.values():
                vs.close()
            if self._events_file is not None:
                try:
                    self._events_file.flush()
                    self._events_file.close()
                except OSError:
                    pass
                self._events_file = None
        return summary

    def is_connected(self, within_s: float = 3.0) -> bool:
        return (time.time() - self._last_poll_t) <= within_s

    def send_command(self, cmd_body: str, timeout_s: float = 5.0) -> Optional[str]:
        with self._lock:
            cid = str(self._next_id)
            self._next_id += 1
            ev = threading.Event()
            self._res_events[cid] = ev
        self._cmd_q.put(f"{cid}|{cmd_body}")
        if ev.wait(timeout_s):
            with self._lock:
                return self._results.pop(cid, None)
        return None


def format_session_summary(summary_path: Path) -> str:
    """Format a saved `summary.json` into a clean human-readable table."""
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        f"=== SWVS Telemetry Session Summary ===",
        f"Dir: {data.get('session_dir')} | Updated: {data.get('updated_at')}",
    ]
    vehicles = data.get("vehicles", {})
    if not vehicles:
        lines.append("  (No vehicles recorded yet.)")
        return "\n".join(lines)
    for vid, v in vehicles.items():
        k = v.get("kinematics", {})
        lines.append(
            f"\n[{v.get('profile')}] vid={vid} | {v.get('samples')} samples ({v.get('duration_s')}s) | "
            f"mass={v.get('mass_kg')}kg | file={v.get('csv_file')}"
        )
        if k.get("max_speed_ms", 0) > 1.0 or "rocket" in str(v.get("profile")) or "missile" in str(v.get("profile")):
            lines.append(
                f"  Flight: maxSpd={k.get('max_speed_ms')} m/s | maxAlt={k.get('max_alt_m')} m "
                f"(+{k.get('max_alt_rel_m')} m) | maxHorizRange={k.get('max_horiz_dist_m')} m"
                + (f" | TargetXZ={k.get('target_xz')} | CPA={k.get('min_target_horiz_cpa_m')} m" if k.get("min_target_horiz_cpa_m") is not None else "")
            )
        for mk, mv in v.get("modes", {}).items():
            means = mv.get("steady_means", {})
            top = ", ".join(f"{dk}={dv}" for dk, dv in list(means.items())[:8])
            lines.append(f"  Mode [{mk}] ({mv.get('samples')} samples, {mv.get('start_t_s')}s..{mv.get('last_t_s')}s): {top}")
    return "\n".join(lines)
