"""Persist and audit a finished electrical/thermal result without loading a solver.

The desktop's fields buffer contains float32 display-grid temperature *rises*.
Pass engine.LAST_FIELD_BYTES explicitly before its owner clears it.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _shape(result):
    meta = result.get("fields_meta") or {}
    if meta.get("dtype") != "float32":
        raise ValueError("expected float32 fields_meta")
    dims = tuple(meta[key] for key in ("moments", "cases", "layers", "ny", "nx"))
    if any(type(n) is not int or n < 1 for n in dims):
        raise ValueError("invalid fields_meta dimensions")
    return dims


def _replace(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        scratch = Path(tmp.name)
        try:
            write(tmp)
            tmp.close()
            os.replace(scratch, path)
        finally:
            tmp.close()
            scratch.unlink(missing_ok=True)


def save_results(root: Path, result: dict, *, field_bytes=None, ambient_C=None):
    """Save the original JSON and optional display field in a per-run directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    record = dict(schema=1, result=result, ambient_C=ambient_C, fields=dict(present=False))
    if field_bytes is not None and not result.get("fields_meta") and not memoryview(field_bytes).nbytes:
        field_bytes = None
    if field_bytes is not None:
        shape = _shape(result)
        buf = memoryview(field_bytes).cast("B")
        if len(buf) != 4 * math.prod(shape):
            raise ValueError("field byte length disagrees with fields_meta")
        arr = np.frombuffer(buf, dtype="<f4").reshape(shape)
        record["fields"] = dict(present=True, sha256=hashlib.sha256(buf).hexdigest())
    raw = json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf8")
    if field_bytes is not None:
        _replace(root / "fields.npz", lambda f: np.savez(f, temperature_rise_K=arr))
    _replace(root / "results.json", lambda f: f.write(raw))


def _comparison(computed, recorded, atol, rtol=1e-8):
    if recorded is None:
        return dict(computed=computed, recorded=None, passed=None)
    return dict(computed=computed, recorded=recorded, difference=computed-recorded,
                passed=math.isclose(computed, recorded, abs_tol=atol, rel_tol=rtol))


def _circuit(report):
    ports = report.get("ports") or []
    copper = report.get("copper_W")
    out = {}
    if copper is not None and report.get("projected_W") is not None:
        out["projected_vs_copper_W"] = _comparison(report["projected_W"], copper, 1e-10)
    if not ports or any("potential_mV" not in p or "current_A" not in p for p in ports):
        return out
    currents = [p["current_A"] for p in ports]
    volts = [p["potential_mV"] for p in ports]
    out["port_current_sum_A"] = _comparison(math.fsum(currents), 0., 1e-9 * max(1., *map(abs,currents)))
    power = math.fsum(i*v for i,v in zip(currents,volts)) / 1000.
    out["terminal_vs_copper_W"] = _comparison(power, copper, 1e-9)
    out["port_drop_mV"] = [_comparison(volts[0]-v, p.get("drop_mV"), 1e-8)
                           for v,p in zip(volts,ports)]
    if len(volts)>=2 and "drop_mV" in report:
        out["drop_mV"] = _comparison(volts[0]-volts[1],report["drop_mV"],1e-8)
    if currents[0] and "effective_mOhm" in report:
        out["effective_mOhm"] = _comparison(1000*power/currents[0]**2,report["effective_mOhm"],1e-7)
    return out


def _event(report):
    event = report.get("first_exceeded")
    out = dict(recorded=event)
    if not event:
        out["interpretation"] = "no recorded threshold event"
        return out
    t = event.get("time_s")
    bracket = event.get("bracket_s")
    if t is not None and bracket is not None and len(bracket)==2:
        out["in_recorded_bracket"] = bool(bracket[0] <= t <= bracket[1])
    if t is not None and event.get("constraint") in ("drop", "voltage"):
        limit = event.get("drop_limit_mV")
        history = [(row[0],row[2]) for row in (report.get("history") or [])
                   if len(row)>=3 and row[0] is not None]
        if limit is not None:
            for (t0,v0),(t1,v1) in zip(history, history[1:]):
                if t1>t0 and v0<=limit<v1:
                    out["sampled_drop_crossing_bracket_s"] = [t0,t1]
                    out["sampled_drop_linear_estimate_s"] = t0+(t1-t0)*(limit-v0)/(v1-v0)
                    break
    return out


def _display_fields(data, result, ambient, limit):
    if data.shape != _shape(result) or data.dtype != np.dtype("<f4"):
        raise ValueError("stored field shape or dtype disagrees with result")
    times = result.get("moment_times_s", [])
    if len(times)!=len(data):
        raise ValueError("field time axis disagrees with result")
    peaks = []
    for idx,frame in enumerate(data):
        if not np.isfinite(frame).all():
            raise ValueError("nonfinite recorded temperature field")
        rise = float(frame.max())
        peaks.append(dict(frame=idx, time_s=times[idx], peak_rise_K=rise,
                          peak_C=None if ambient is None else ambient+rise))
    out = dict(present=True, kind="display_temperature_rise_K", shape=list(data.shape), frame_peaks=peaks)
    if ambient is None or limit is None:
        return out
    # Frame zero can be the separate continuous steady reference (time=None).
    # Interpolate the same node between two transient samples so moving hot spots
    # do not create a fictitious crossing. This is a sample-based estimate only.
    ids = sorted((i for i,t in enumerate(times) if t is not None), key=lambda i: times[i])
    threshold = limit-ambient
    first = next((n for n,i in enumerate(ids) if peaks[i]["peak_C"]>limit), None)
    out["first_board_sample_above_limit_s"] = None if first is None else times[ids[first]]
    if first is not None and first>0:
        i,j = ids[first-1:first+1]
        if times[i]<times[j]:
            before, after = data[i], data[j]
            mask = (after>threshold) & (before<=threshold)
            if mask.any():
                a,b = before[mask].astype(float),after[mask].astype(float)
                out["board_sample_crossing_bracket_s"] = [times[i],times[j]]
                out["board_sample_linear_estimate_s"] = float(times[i]+(times[j]-times[i])*np.min((threshold-a)/(b-a)))
    return out


def _check_summary(report):
    checks = {}
    def visit(value, path):
        if isinstance(value, dict):
            if type(value.get("passed")) is bool:
                checks[path] = value["passed"]
            for key, detail in value.items():
                name = f"{path}.{key}" if path else key
                if key in ("peak_covers_board", "in_recorded_bracket", "within_reported_run_peak"):
                    checks[name] = detail
                else:
                    visit(detail, name)
        elif isinstance(value, list):
            for index, detail in enumerate(value):
                visit(detail, f"{path}[{index}]")
    visit(report, "")
    return dict(performed=len(checks), failed=[k for k, passed in checks.items() if not passed])


def replay_results(root: Path) -> dict:
    """Audit the saved record or an existing experimental result.json directory."""
    root = Path(root)
    saved = root/"results.json"
    if saved.exists():
        rec = json.loads(saved.read_bytes())
        if rec.get("schema")!=1:
            raise ValueError("unsupported result checkpoint")
        result, ambient = rec["result"],rec.get("ambient_C")
        manifest = rec["fields"]
    else:
        result = json.loads((root/"result.json").read_bytes())
        ambient = None
        if (root/"input.json").is_file():
            ambient = json.loads((root/"input.json").read_bytes()).get("ambient")
        manifest = None
    e = result.get("electrical") or {}
    field = dict(present=False, declared=bool(result.get("fields_meta")))
    if manifest and manifest["present"]:
        with np.load(root/"fields.npz", allow_pickle=False) as packed:
            data = packed["temperature_rise_K"]
            if hashlib.sha256(memoryview(data).cast("B")).hexdigest()!=manifest["sha256"]:
                raise ValueError("field checksum mismatch")
            field = _display_fields(data,result,ambient,e.get("limit_C"))
    elif manifest is None and (root/"fields.npz").is_file():
        # validate.py saves two raw state vectors, including auxiliary enclosure
        # nodes. Their extrema are not guaranteed to be board or junction peaks.
        with np.load(root/"fields.npz", allow_pickle=False) as packed:
            field = dict(present=True, kind="external_array_archive", arrays={})
            count = ((e.get("adaptive_mesh") or {}).get("overlay") or {}).get("count")
            layers = result.get("layers")
            for key in packed.files:
                a = packed[key]
                field["arrays"][key] = dict(shape=list(a.shape), dtype=str(a.dtype),
                                            maximum=float(a.max()) if a.size else None)
                if (key=="end" and ambient is not None and a.ndim==1 and
                        isinstance(layers,int) and isinstance(count,int) and 0<layers*count<=a.size):
                    record = field["arrays"][key]
                    record["sample_s"] = e.get("sample_s")
                    record["board_peak_C"] = float(a[:layers*count].max())+ambient
                    if e.get("board_peak_C") is not None:
                        record["within_reported_run_peak"] = record["board_peak_C"]<=e["board_peak_C"]+1e-8
                    hot = e.get("thermal_hotspot") or {}
                    if (hot.get("kind")=="board" and record["sample_s"] is not None and
                            record["sample_s"]==hot.get("time_s") and hot.get("temperature_C") is not None):
                        record["hotspot_at_same_time_C"] = _comparison(record["board_peak_C"],hot["temperature_C"],1e-7)
    out = dict(fields=field, event=_event(e), electrical=_circuit(e), thermal={})
    if e.get("networks"):
        out["networks"] = [dict(name=r.get("name"),checks=_circuit(r)) for r in e["networks"]]
        out["electrical"]["network_copper_sum_W"] = _comparison(math.fsum(r["copper_W"] for r in e["networks"]),e.get("copper_W"),1e-9)
    thermal = out["thermal"]
    thermal.update(reported_peak_C=e.get("peak_C"), reported_board_peak_C=e.get("board_peak_C"),
                   reported_thermal_balance_W=result.get("balance"),
                   reported_transient_balance_W=result.get("transient_balance_W"))
    hotspot = e.get("thermal_hotspot") or {}
    if e.get("limit_C") is not None and hotspot.get("kind")=="board" and "temperature_C" in hotspot:
        thermal["limiting_board_margin_K"] = _comparison(e["limit_C"]-hotspot["temperature_C"],e.get("margin_K"),1e-6)
    if e.get("peak_C") is not None and e.get("board_peak_C") is not None:
        thermal["peak_covers_board"] = e["peak_C"]+1e-8>=e["board_peak_C"]
    if result.get("transient_balance_W") is not None:
        thermal["transient_balance_scope"] = "recorded residual; per-step capacity, heat flux and states were not saved"
    if result.get("runMode")=="pulse" and result.get("transient_board_peak_C") is not None:
        thermal["reported_display_peak_C"] = result["transient_board_peak_C"]
    powers=result.get("power_W")
    if isinstance(powers,list) and len(powers)==1 and result.get("balance") is not None:
        percent=100*abs(result["balance"])/max(1e-9,powers[0])
        thermal["steady_balance_pct"] = _comparison(percent,(result.get("nonlinear_log") or {}).get("balance_pct"),1e-7)
    out["checks"] = _check_summary(out)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(replay_results(parser.parse_args().root),ensure_ascii=False,indent=2,allow_nan=False))
