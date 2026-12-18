"""Stormworks in-game HTTP telemetry bridge, calibration addon installer, and parameter fitter.

Uses Stormworks' official Mission/Addon `server.httpGet(port, url)` mechanism to record
live 60 Hz vehicle position/velocity/dial telemetry from a running Stormworks session,
compare against `swstudio.physics` under the agreed ToleranceSpec (Standard / Strict),
and automatically fit `CalibratedParams` via SciPy least-squares.
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..locator import StormworksPaths, locate_stormworks
from .constants import CalibratedParams, ToleranceSpec, save_calibrated_params
from .simulator import SimResult


ADDON_PLAYLIST_XML = """<?xml version="1.0" encoding="UTF-8"?>
<playlist folder_path="data/missions/swstudio_calibrator" file_store="4" name="SWStudio Physics Calibrator">
\t<locations location_id_counter="1" component_id_counter="1">
\t\t<locations/>
\t</locations>
</playlist>
"""

ADDON_SCRIPT_LUA = """-- Stormworks Vehicle Studio (swstudio) Live HTTP Telemetry & Calibration Bridge
-- Connects to localhost:{port} using Stormworks built-in server.httpGet().
-- Auto-discovers all vehicles carrying a `SWVS_LOG:<profile>:<hz>` sign (or `LOG:` dials)
-- via a single O(1)-cached `server.getVehicleComponents()` call on load, then streams
-- position/orientation + every named dial/display & button state at 10-30 Hz!
local PORT = {port}
local tickn = 0
local pending = false
local pend_t = 0
local watches = {{}}      -- manual cmd watches: vid -> {{ch, every, dials, t0}}
local auto_watches = {{}} -- auto-detected SWVS vehicles: vid -> {{profile, every, hz, dials, btns, t0, active, px, py, pz}}
local pending_scan = {{}} -- vid -> {{due_tick, tries}}
local known_vids = {{}}   -- vid -> true
local outq = {{}}
local MAX_OUTQ = 240

local function enc(s)
\ts = tostring(s)
\treturn (s:gsub("[^%w%-%._~]", function(c) return string.format("%%%02X", string.byte(c)) end))
end

local function clean_key(s)
\treturn (tostring(s):gsub("[;=]", "_"))
end

local function split(s)
\tlocal t = {{}}
\tfor p in (s .. "|"):gmatch("(.-)|") do t[#t + 1] = p end
\treturn t
end

local function enqueue(url)
\tif #outq >= MAX_OUTQ then table.remove(outq, 1) end
\toutq[#outq + 1] = url
end

local function rep(id, s)
\tenqueue("/res?id=" .. enc(id) .. "&d=" .. enc(s))
end

local function send_log(ch, s)
\tenqueue("/log?c=" .. enc(ch) .. "&d=" .. enc(s))
end

local function send_event(etype, vid, profile, mass, voxels, dials, btns, note)
\tlocal u = "/event?type=" .. enc(etype) .. "&vid=" .. tostring(vid or 0)
\tif profile and #profile > 0 then u = u .. "&profile=" .. enc(profile) end
\tif mass then u = u .. "&mass=" .. string.format("%.1f", mass) end
\tif voxels then u = u .. "&voxels=" .. tostring(voxels) end
\tif dials and #dials > 0 then u = u .. "&dials=" .. enc(table.concat(dials, "|")) end
\tif btns and #btns > 0 then u = u .. "&buttons=" .. enc(table.concat(btns, "|")) end
\tif note and #note > 0 then u = u .. "&note=" .. enc(note) end
\tenqueue(u)
end

local function scan_vehicle(vid)
\tlocal comp, ok = server.getVehicleComponents(vid)
\tif not ok or not comp or not comp.components then
\t\treturn false
\tend
\tlocal profile = nil
\tlocal hz = 10
\tlocal c = comp.components
\tif c.signs then
\t\tfor _, sg in pairs(c.signs) do
\t\t\tlocal nm = sg and sg.name or ""
\t\t\tif nm:sub(1, 9) == "SWVS_LOG:" then
\t\t\t\tlocal p, h = nm:match("^SWVS_LOG:([^:]+):(%d+)$")
\t\t\t\tif not p then p = nm:match("^SWVS_LOG:([^:]+)$") end
\t\t\t\tif p and #p > 0 then
\t\t\t\t\tprofile = p
\t\t\t\t\tif h and #h > 0 then hz = math.max(1, math.min(60, tonumber(h) or 10)) end
\t\t\t\t\tbreak
\t\t\t\tend
\t\t\tend
\t\tend
\tend
\tlocal dials, dseen = {{}}, {{}}
\tlocal has_log_dial = false
\tif c.dials then
\t\tfor _, dl in pairs(c.dials) do
\t\t\tlocal nm = dl and dl.name or ""
\t\t\tif #nm > 0 and not dseen[nm] then
\t\t\t\tdseen[nm] = true
\t\t\t\tdials[#dials + 1] = nm
\t\t\t\tif nm:sub(1, 4) == "LOG:" then has_log_dial = true end
\t\t\tend
\t\tend
\tend
\tlocal btns, bseen = {{}}, {{}}
\tif c.buttons then
\t\tfor _, bt in pairs(c.buttons) do
\t\t\tlocal nm = bt and bt.name or ""
\t\t\tif #nm > 0 and not bseen[nm] then
\t\t\t\tbseen[nm] = true
\t\t\t\tbtns[#btns + 1] = nm
\t\t\tend
\t\tend
\tend
\tif not profile then
\t\tlocal vd, vok = server.getVehicleData(vid)
\t\tlocal vn = (vok and vd and (vd.filename or vd.name)) or ""
\t\tif vn:find("SWVS", 1, true) or has_log_dial then
\t\t\tprofile = (#vn > 0 and vn) or ("swvs_" .. tostring(vid))
\t\telse
\t\t\treturn true -- scanned, not a tracked SWVS vehicle
\t\tend
\tend
\tlocal every = math.max(1, math.floor(60 / hz + 0.5))
\tlocal is_fast = (profile:find("rocket", 1, true) ~= nil) or (profile:find("missile", 1, true) ~= nil) or (hz >= 20)
\tauto_watches[vid] = {{
\t\tprofile = profile,
\t\tevery = every,
\t\thz = hz,
\t\tdials = dials,
\t\tbtns = btns,
\t\tt0 = tickn,
\t\tfast = is_fast,
\t\tlast_send = 0,
\t\tpx = 0, py = 0, pz = 0,
\t\thas_pos = false,
\t}}
\tsend_event("load", vid, profile, comp.mass or 0, comp.voxels or 0, dials, btns, nil)
\tserver.announce("[SWVS Logger]", string.format("Auto-tracking %s (vid=%d, %d dials, %d btns @ %dHz)", profile, vid, #dials, #btns, hz))
\treturn true
end

local function tf(x, y, z, yawdeg, pitchdeg)
\tlocal m = matrix.translation(x, y, z)
\tif yawdeg and yawdeg ~= 0 then m = matrix.multiply(m, matrix.rotationY(math.rad(yawdeg))) end
\tif pitchdeg and pitchdeg ~= 0 then m = matrix.multiply(m, matrix.rotationX(math.rad(-pitchdeg))) end
\treturn m
end

local N = tonumber
local cmds = {{}}

cmds.ping = function(a)
\treturn "pong tick=" .. tickn .. " addon=" .. tostring(server.getAddonIndex())
end

cmds.spawnfile = function(a)
\tlocal m = tf(N(a[4]), N(a[5]), N(a[6]), N(a[7] or 0), N(a[8] or 0))
\tif not server.spawnVehicleSavefile then return "err:no_spawnVehicleSavefile" end
\tlocal vid, ok, ids = server.spawnVehicleSavefile(m, a[3])
\tlocal s = "vid=" .. tostring(vid) .. " ok=" .. tostring(ok)
\tif type(ids) == "table" then s = s .. " ids=" .. table.concat(ids, ",") end
\treturn s
end

cmds.despawn = function(a)
\tlocal vid = N(a[3])
\twatches[vid] = nil
\tauto_watches[vid] = nil
\treturn tostring(server.despawnVehicle(vid, true))
end

cmds.pos = function(a)
\tlocal m, ok = server.getVehiclePos(N(a[3]))
\tif not ok then return "fail" end
\tlocal x, y, z = matrix.position(m)
\treturn string.format("%.3f,%.3f,%.3f,%.4f,%.4f,%.4f", x, y, z, m[9], m[10], m[11])
end

cmds.press = function(a)
\treturn tostring(server.pressVehicleButton(N(a[3]), a[4]))
end

cmds.keypad = function(a)
\treturn tostring(server.setVehicleKeypad(N(a[3]), a[4], N(a[5])))
end

cmds.dial = function(a)
\tlocal d, ok = server.getVehicleDial(N(a[3]), a[4])
\tif not ok then return "fail" end
\treturn tostring(d.value or 0)
end

cmds.rescan = function(a)
\tlocal cnt = 0
\tfor vid, _ in pairs(known_vids) do
\t\tif scan_vehicle(vid) then cnt = cnt + 1 end
\tend
\treturn "rescanned=" .. tostring(cnt)
end

cmds.watch = function(a)
\t-- watch|vid|channel|every_ticks|dial1,dial2
\tlocal dials = {{}}
\tif a[6] and #a[6] > 0 then
\t\tfor dn in (a[6] .. ","):gmatch("(.-),") do
\t\t\tif #dn > 0 then dials[#dials + 1] = dn end
\t\tend
\tend
\twatches[N(a[3])] = {{ch = a[4] or "telemetry", every = math.max(1, N(a[5] or 2)), dials = dials, t0 = tickn}}
\treturn "ok"
end

cmds.unwatch = function(a)
\twatches[N(a[3])] = nil
\tauto_watches[N(a[3])] = nil
\treturn "ok"
end

cmds.player = function(a)
\tlocal out = {{}}
\tfor _, p in pairs(server.getPlayers()) do
\t\tlocal m = server.getPlayerPos(p.id)
\t\tlocal x, y, z = matrix.position(m)
\t\tout[#out + 1] = string.format("%d:%.2f,%.2f,%.2f", p.id, x, y, z)
\tend
\treturn table.concat(out, ";")
end

local function exec(line)
\tlocal a = split(line)
\tlocal id = a[1]
\tlocal f = cmds[a[2]]
\tif not f then rep(id, "unknown:" .. tostring(a[2])); return end
\tlocal r = f(a)
\trep(id, tostring(r))
end

function httpReply(port, request, reply)
\tif port ~= PORT then return end
\tif request:sub(1, 4) == "/cmd" then
\t\tpending = false
\t\tif reply and reply ~= "none" and reply:find("|", 1, true) then
\t\t\texec(reply)
\t\tend
\tend
end

function onVehicleSpawn(vehicle_id, peer_id, x, y, z, cost, group_id)
\tknown_vids[vehicle_id] = true
\tpending_scan[vehicle_id] = {{due = tickn + 5, tries = 0}}
end

function onVehicleLoad(vehicle_id)
\tknown_vids[vehicle_id] = true
\tif not auto_watches[vehicle_id] then
\t\tif not scan_vehicle(vehicle_id) then
\t\t\tpending_scan[vehicle_id] = {{due = tickn + 20, tries = 1}}
\t\tend
\tend
end

function onVehicleDespawn(vehicle_id, peer_id)
\tknown_vids[vehicle_id] = nil
\tpending_scan[vehicle_id] = nil
\tlocal w = auto_watches[vehicle_id]
\tif w then
\t\tsend_event("despawn", vehicle_id, w.profile, nil, nil, nil, nil, nil)
\t\tauto_watches[vehicle_id] = nil
\tend
\twatches[vehicle_id] = nil
end

function onVehicleDamaged(vehicle_id, amount, x, y, z, body_id)
\tif amount and amount > 0 then
\t\tlocal msg = string.format("t=%d vid=%d amt=%.1f pos=%.2f,%.2f,%.2f", tickn, vehicle_id, amount, x or 0, y or 0, z or 0)
\t\tsend_log("damage", msg)
\t\tlocal w = auto_watches[vehicle_id]
\t\tif w then
\t\t\tsend_event("damage", vehicle_id, w.profile, nil, nil, nil, nil, msg)
\t\tend
\tend
end

function onCustomCommand(full_message, user_peer_id, is_admin, is_auth, command, arg1, arg2)
\tif command == "?swlog" then
\t\tif arg1 == "rescan" then
\t\t\tlocal n = 0
\t\t\tfor vid, _ in pairs(known_vids) do
\t\t\t\tif scan_vehicle(vid) then n = n + 1 end
\t\t\tend
\t\t\tserver.announce("[SWVS Logger]", "Rescanned " .. tostring(n) .. " vehicle(s).", user_peer_id)
\t\telseif arg1 == "note" then
\t\t\tlocal txt = full_message:match("^%?swlog%s+note%s+(.+)$") or ""
\t\t\tsend_event("note", 0, "user", nil, nil, nil, nil, txt)
\t\t\tserver.announce("[SWVS Logger]", "Logged note: " .. txt, user_peer_id)
\t\telse
\t\t\tlocal list = {{}}
\t\t\tfor vid, w in pairs(auto_watches) do
\t\t\t\tlist[#list + 1] = string.format("%s(vid=%d,%dHz)", w.profile, vid, w.hz)
\t\t\tend
\t\t\tserver.announce("[SWVS Logger]", "Port " .. PORT .. " | Tracked: " .. (#list > 0 and table.concat(list, ", ") or "none"), user_peer_id)
\t\tend
\telseif command == "?swfire" then
\t\tlocal fired = 0
\t\tfor vid, w in pairs(auto_watches) do
\t\t\tif w.profile == "cal_rocket" or w.profile == "vls_launcher" then
\t\t\t\tfor _, bn in ipairs(w.btns) do
\t\t\t\t\tif bn == "FIRE" or bn == "LAUNCH" then
\t\t\t\t\t\tserver.pressVehicleButton(vid, bn)
\t\t\t\t\t\tfired = fired + 1
\t\t\t\t\tend
\t\t\t\tend
\t\t\tend
\t\tend
\t\tserver.announce("[SWVS Logger]", "Triggered FIRE/LAUNCH on " .. tostring(fired) .. " vehicle(s).", user_peer_id)
\tend
end

function onTick(ticks)
\ttickn = tickn + 1
\t-- Process deferred component scans
\tfor vid, ps in pairs(pending_scan) do
\t\tif tickn >= ps.due then
\t\t\tif auto_watches[vid] or scan_vehicle(vid) then
\t\t\t\tpending_scan[vid] = nil
\t\t\telseif ps.tries < 4 then
\t\t\t\tps.tries = ps.tries + 1
\t\t\t\tps.due = tickn + 25
\t\t\telse
\t\t\t\tpending_scan[vid] = nil
\t\t\tend
\t\tend
\tend
\t-- Auto-tracked SWVS vehicles (O(1) per-component reads)
\tfor vid, w in pairs(auto_watches) do
\t\tlocal dt_t = tickn - w.last_send
\t\tif dt_t >= w.every then
\t\t\tlocal m, ok = server.getVehiclePos(vid)
\t\t\tif ok then
\t\t\t\tlocal x, y, z = matrix.position(m)
\t\t\t\tlocal moved = w.has_pos and ((x - w.px)^2 + (y - w.py)^2 + (z - w.pz)^2 > 0.04)
\t\t\t\tw.px, w.py, w.pz, w.has_pos = x, y, z, true
\t\t\t\tlocal any_on = false
\t\t\t\tlocal parts = {{
\t\t\t\t\tstring.format("x=%.3f;y=%.3f;z=%.3f;fx=%.4f;fy=%.4f;fz=%.4f", x, y, z, m[9] or 0, m[10] or 0, m[11] or 0)
\t\t\t\t}}
\t\t\t\tfor _, bn in ipairs(w.btns) do
\t\t\t\t\tlocal b, bok = server.getVehicleButton(vid, bn)
\t\t\t\t\tlocal on = (bok and b and b.on) and 1 or 0
\t\t\t\t\tif on == 1 then any_on = true end
\t\t\t\t\tparts[#parts + 1] = "B:" .. clean_key(bn) .. "=" .. tostring(on)
\t\t\t\tend
\t\t\t\t-- Throttle idle parked benches down to 2Hz; run full 10-30Hz when active or moving!
\t\t\t\tlocal should_send = w.fast or any_on or moved or (dt_t >= 30)
\t\t\t\tif should_send then
\t\t\t\t\tw.last_send = tickn
\t\t\t\t\tfor _, dn in ipairs(w.dials) do
\t\t\t\t\t\tlocal d, dok = server.getVehicleDial(vid, dn)
\t\t\t\t\t\tlocal val = (dok and d and d.value) or 0
\t\t\t\t\t\tparts[#parts + 1] = "D:" .. clean_key(dn) .. "=" .. string.format("%.4f", val)
\t\t\t\t\tend
\t\t\t\t\tenqueue("/telemetry?vid=" .. tostring(vid) .. "&p=" .. enc(w.profile) .. "&t=" .. tostring(tickn) .. "&d=" .. enc(table.concat(parts, ";")))
\t\t\t\tend
\t\t\tend
\t\tend
\tend
\t-- Legacy manual watches
\tfor vid, w in pairs(watches) do
\t\tif (tickn - w.t0) % w.every == 0 then
\t\t\tlocal m, ok = server.getVehiclePos(vid)
\t\t\tif ok then
\t\t\t\tlocal x, y, z = matrix.position(m)
\t\t\t\tlocal extra = ""
\t\t\t\tfor _, dn in ipairs(w.dials) do
\t\t\t\t\tlocal d, dok = server.getVehicleDial(vid, dn)
\t\t\t\t\textra = extra .. "," .. dn .. "=" .. string.format("%.3f", (dok and d and d.value) or 0)
\t\t\t\tend
\t\t\t\tsend_log(w.ch, string.format("t=%d,vid=%d,x=%.3f,y=%.3f,z=%.3f,fx=%.4f,fy=%.4f,fz=%.4f%s",
\t\t\t\t\ttickn - w.t0, vid, x, y, z, m[9] or 0, m[10] or 0, m[11] or 0, extra))
\t\t\tend
\t\tend
\tend
\tlocal nsend = 0
\twhile #outq > 0 and nsend < 12 do
\t\tserver.httpGet(PORT, table.remove(outq, 1))
\t\tnsend = nsend + 1
\tend
\tif pending and tickn - pend_t > 120 then pending = false end
\tif not pending then
\t\tpending = true
\t\tpend_t = tickn
\t\tserver.httpGet(PORT, "/cmd")
\tend
end
"""


def install_calibrator_addon(
    paths: Optional[StormworksPaths] = None,
    port: int = 28561,
) -> Path:
    """Install the `swstudio_calibrator` Mission Addon into Stormworks AppData missions."""
    sw = paths or locate_stormworks()
    if not sw.appdata_dir:
        raise FileNotFoundError("Stormworks AppData directory not found.")
    addon_dir = sw.appdata_dir / "data" / "missions" / "swstudio_calibrator"
    addon_dir.mkdir(parents=True, exist_ok=True)
    (addon_dir / "playlist.xml").write_text(ADDON_PLAYLIST_XML, encoding="utf-8")
    (addon_dir / "script.lua").write_text(ADDON_SCRIPT_LUA.format(port=port), encoding="utf-8")
    return addon_dir


class StormworksHTTPBridge:
    """Localhost HTTP server communicating with the Stormworks calibrator / claude_range addon."""

    def __init__(self, port: int = 28561):
        self.port = port
        self._cmd_q: "queue.Queue[str]" = queue.Queue()
        self._results: Dict[str, str] = {}
        self._res_events: Dict[str, threading.Event] = {}
        self._logs: Dict[str, List[str]] = {}
        self._lock = threading.Lock()
        self._next_id = 1
        self._last_poll_t = 0.0
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/cmd":
                    bridge._last_poll_t = time.time()
                    try:
                        cmd = bridge._cmd_q.get_nowait()
                    except queue.Empty:
                        cmd = "none"
                    body = cmd.encode("utf-8")
                elif parsed.path == "/res":
                    cid = qs.get("id", [""])[0]
                    data = qs.get("d", [""])[0]
                    with bridge._lock:
                        bridge._results[cid] = data
                        ev = bridge._res_events.get(cid)
                        if ev:
                            ev.set()
                    body = b"ok"
                elif parsed.path == "/log":
                    ch = qs.get("c", ["default"])[0]
                    data = qs.get("d", [""])[0]
                    with bridge._lock:
                        bridge._logs.setdefault(ch, []).append(data)
                    body = b"ok"
                else:
                    body = b"swstudio_bridge_ok"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = HTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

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

    def get_logs(self, channel: str, clear: bool = False) -> List[str]:
        with self._lock:
            out = list(self._logs.get(channel, []))
            if clear and channel in self._logs:
                self._logs[channel].clear()
            return out


@dataclass
class ToleranceComparison:
    passed: bool
    tier: str
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def compare_missile_flight_to_reference(
    sim_res: SimResult,
    ref_times: np.ndarray,
    ref_pos: np.ndarray,
    tol: Optional[ToleranceSpec] = None,
) -> ToleranceComparison:
    """Compare simulated straight/guided missile flight against real Stormworks telemetry."""
    tol = tol or ToleranceSpec.standard()
    p0_ref = ref_pos[0]
    p0_sim = sim_res.pos[0]
    ref_rel = ref_pos - p0_ref
    sim_rel = sim_res.pos - p0_sim

    ref_range = float(np.hypot(ref_rel[:, 0], ref_rel[:, 2]).max())
    sim_range = float(np.hypot(sim_rel[:, 0], sim_rel[:, 2]).max())
    ref_alt = float(ref_rel[:, 1].max())
    sim_alt = float(sim_rel[:, 1].max())

    dt_r = np.diff(ref_times)
    ref_spd = np.linalg.norm(np.diff(ref_pos, axis=0), axis=1) / np.maximum(dt_r, 1e-4)
    ref_max_spd = float(ref_spd.max()) if len(ref_spd) else 0.0
    sim_max_spd = sim_res.max_speed_ms

    def pct_err(sim_v: float, ref_v: float) -> float:
        return abs(sim_v - ref_v) / max(abs(ref_v), 1e-3) * 100.0

    err_range = pct_err(sim_range, ref_range)
    err_alt = pct_err(sim_alt, ref_alt) if ref_alt > 2.0 else 0.0
    err_spd = pct_err(sim_max_spd, ref_max_spd)

    metrics = {
        "range_m": {"sim": round(sim_range, 2), "ref": round(ref_range, 2), "err_pct": round(err_range, 2), "limit_pct": tol.missile_range_pct, "ok": err_range <= tol.missile_range_pct},
        "max_alt_m": {"sim": round(sim_alt, 2), "ref": round(ref_alt, 2), "err_pct": round(err_alt, 2), "limit_pct": tol.missile_alt_pct, "ok": err_alt <= tol.missile_alt_pct},
        "max_speed_ms": {"sim": round(sim_max_spd, 2), "ref": round(ref_max_spd, 2), "err_pct": round(err_spd, 2), "limit_pct": tol.missile_speed_pct, "ok": err_spd <= tol.missile_speed_pct},
    }
    passed = all(m["ok"] for m in metrics.values())
    return ToleranceComparison(passed=passed, tier=tol.tier, metrics=metrics)


def parse_telemetry_csv_lines(lines: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Parse `/log` lines from `swstudio_calibrator` (`t=...,x=...,y=...,z=...`) or `claude_range`."""
    ts: List[float] = []
    pts: List[List[float]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if "x=" in line and "y=" in line and "z=" in line:
            kv = {}
            for tok in line.split(","):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k.strip()] = v.strip()
            if "t" in kv and "x" in kv:
                ts.append(float(kv["t"]) / 60.0)
                pts.append([float(kv["x"]), float(kv["y"]), float(kv["z"])])
        else:
            # claude_range format: "t=123 vid=5 10.00 20.00 30.00"
            toks = line.split()
            if len(toks) >= 5 and toks[0].startswith("t="):
                ts.append(float(toks[0][2:]) / 60.0)
                pts.append([float(toks[2]), float(toks[3]), float(toks[4])])
    if not ts:
        return np.empty((0,), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    t_arr = np.array(ts, dtype=np.float64)
    t_arr -= t_arr[0]
    return t_arr, np.array(pts, dtype=np.float64)
