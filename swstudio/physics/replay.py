"""Replay sampled switch states and compare Studio predictions with game logs."""
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .simulator import SimulationConfig

DIALS = {
    "Medium Gen [SW]": "generator_sw",
    "Engine RPS": "diesel_rps",
    "Cylinder Temp [C]": "diesel_temp_c",
    "AFR (Target ~13.7)": "diesel_afr",
    "Jet Turbine RPS": "jet_rps",
    "Piston RPS": "steam_rps",
    "Steam Press [bar]": "steam_pressure_bar",
}


def load_trace(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate CSV headings")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("Need at least two observations")
    ticks = [int(r["tick"]) for r in rows]
    if any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("Expected strictly increasing ticks from one vehicle")
    return rows, [t - ticks[0] for t in ticks]


def schedule(rows, ticks, parts):
    events = []
    bindings = {}
    for key in rows[0]:
        if not key.startswith("btn:"):
            continue
        matches = [p.part_id for p in parts if p.def_id == "button_toggle"
                   and p.props.get("custom_name") == key[4:]]
        if len(matches) != 1:
            raise ValueError(f"Expected one matching toggle for {key}")
        bindings[key] = matches[0]
        last = None
        for row, tick in zip(rows, ticks):
            if row[key] not in ("0", "1"):
                raise ValueError(f"Invalid {key} at tick {tick}")
            state = row[key] == "1"
            if state != last:
                events.append((tick / 60, matches[0], "toggled", state))
                last = state
    return sorted(events), bindings


def compare(rows, ticks, result, mapping):
    # Result index 0 is the state AFTER the first integration step.
    indices = np.asarray(ticks[1:]) - 1
    metrics = {}
    samples = [{"tick": t, "observed": {}, "predicted": {}} for t in ticks[1:]]
    for key, field in mapping.items():
        values = np.asarray(getattr(result, field, None))
        if values.ndim != 1 or len(values) <= indices[-1] or values.dtype.kind not in "fi":
            raise ValueError(f"No complete numeric prediction for {field}")
        pred = values[indices]
        obs = np.array([float(row[key]) for row in rows[1:]])
        if not (np.isfinite(pred).all() and np.isfinite(obs).all()):
            raise ValueError(f"Nonfinite data for {key}")
        err = pred - obs
        worst = int(np.argmax(np.abs(err)))
        metrics[key] = dict(signal=field, observed_min=float(obs.min()),
                            observed_max=float(obs.max()), observed_varies=bool(np.ptp(obs)),
                            mae=float(np.abs(err).mean()),
                            rmse=math.sqrt(float(np.mean(err**2))), bias=float(err.mean()),
                            max_abs=float(abs(err[worst])), worst_tick=ticks[worst+1])
        for sample, actual, estimate in zip(samples, obs, pred):
            sample["observed"][key] = float(actual)
            sample["predicted"][key] = float(estimate)
    return metrics, samples


def replay(args, model, engine):
    rows, ticks = load_trace(args.csv)
    if not math.isclose(engine.cal.dt, 1 / 60, rel_tol=1e-10):
        raise ValueError("Replay requires a 60 Hz model")
    events, bindings = schedule(rows, ticks, model.all_parts())
    mapping = {"dial:" + k: v for k, v in DIALS.items() if "dial:" + k in rows[0]}
    for spec in args.channel:
        key, field = spec.rsplit("=", 1)
        if key not in rows[0]:
            raise ValueError(f"Missing observation {key}")
        mapping[key] = field
    if not mapping:
        raise ValueError("Specify --channel CSV_COLUMN=SIM_FIELD")
    result = engine.run(SimulationConfig(duration_s=ticks[-1]/60, scheduled_inputs=events))
    metrics, samples = compare(rows, ticks, result, mapping)
    return dict(source=Path(args.csv).name, model=Path(args.input).name,
                sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
                        for k, v in vars(args).items() if k in ('csv', 'input', 'calibration') and v},
                tick_origin=int(rows[0]["tick"]), compared=len(samples),
                gaps_ticks=dict(Counter(b-a for a,b in zip(ticks,ticks[1:]))),
                buttons=bindings, input_events=events,
                untested_columns=sorted(set(rows[0])-set(mapping)-set(bindings)-{"wall_ts","tick","sim_t_s"}),
                assumptions=["60 Hz; default initial state", "Toggle changes take effect from first observed tick",
                             "Sample-weighted errors; bias = prediction minus observation"],
                metrics=metrics, **({"samples": samples} if args.samples else {}))
