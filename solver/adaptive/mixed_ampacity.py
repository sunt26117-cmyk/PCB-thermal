"""Cold-start ampacity trials on one fixed whole-board P1/Q1 model."""
from copy import copy
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import engine
from electrical.ampacity import search
from electrical.coupling import JouleLoad
from electrical.mixed_dc import ConnectivityError
from electrical.topology import number, require
from .mixed_primary import Circuit


def _ratings(cfg, dc):
    """Use the same primary current and fixed-ratio convention as NetworkGroup."""
    rated = number(cfg['current_A'], 1.e-9, 1.e6, '入口电流')
    rating = SimpleNamespace(cfg=cfg, members=dc.members, names=dc.names)
    rows = [cfg, *cfg.get('additional_networks', ())]
    if len(rows) > 1:
        require(all(type(row.get('current_A')) in (int, float) for row in rows),
                '多网络载流反推需明确各路标称电流')
        rating.rated_currents = [float(row['current_A']) for row in rows]
    # For a return specified in amps the DC builder normalizes the outlet
    # currents to shares. Its total must agree with the search reference.
    for row, member in zip(rows, dc.members):
        require(np.isclose(float(row['current_A']), member.cfg['current_A'], rtol=1.e-12, atol=0.),
                '载流反推需要标称电流与出口电流之和一致')
    return rated, rating


def _trial_circuit(dc, net, cfg, current, rated):
    # Keep the rated inputs and all profile switches immutable. Scale the
    # prescribed drives, never previously solved heat or voltage fields.
    trial = copy(dc)
    ratio = current/rated
    trial.profiles = [(times, [ratio*f for f in scales]) for times, scales in dc.profiles]
    for member in trial.members:
        # These are the only per-drive inputs to the next DC solve. The
        # unit-current solution at constant resistivity is still reusable.
        member.static_row = None
        member.wall_loss = np.zeros_like(member.wall_loss)
    return Circuit(trial, net, dict(cfg, current_A=current))


def solve(d, context, dc):
    net, cfg = context['net'], d['electrical']
    rated, rating = _ratings(cfg, dc)
    data = dict(d, fields=False)
    trials = []
    sample = {}
    flow = None

    def evaluate(current):
        nonlocal flow
        circuit = _trial_circuit(dc, net, cfg, current, rated)
        load = context['joule'] = JouleLoad(circuit, context, data, current, event_refine=False)
        net.heat_flow = None
        trial = dict(current_A=current, report=False)
        trials.append(trial)
        start = perf_counter()
        try:
            result = engine.solve_prepared(data, context)
            summary = load.summary(result)
        except ConnectivityError:
            raise
        except ValueError as exc:
            if not any(word in str(exc) for word in ('熔断', '未收敛')):
                raise
            return dict(resolved=False, exceeded=None, status=str(exc))
        finally:
            end = perf_counter()
            trial.update(solve_s=end-start, load_s=load.load_seconds, load_calls=load.load_calls,
                         event_probes=load.probe_calls, mapping_max_error_W=circuit.error_W)
            if load.transient_start is not None:
                trial.update(pre_transient_s=load.transient_start-start,
                             transient_and_pack_s=end-load.transient_start)
            # Release the tracker -> load -> powered_state cycle between trials.
            context.pop('joule')
            load.tracker = None
        log = result['nonlinear_log']
        transient = log.get('transient') or {}
        trial.update(steady_iterations=log.get('iterations'), accepted_steps=transient.get('steps', 0),
                     transient_iterations=transient.get('iterations', 0),
                     matrix_builds=transient.get('matrix_builds', 0),
                     matrix_reuses=transient.get('matrix_reuses', 0),
                     fixed_flux_reuses=transient.get('fixed_flux_reuses', 0))
        for key in ('acceleration', 'auto_time_step'):
            if key in transient:
                trial[key] = transient[key]
        if log.get('table_feedback'):
            summary['table_feedback'] = log['table_feedback']
            for key in ('table_peaks', 'power_warnings'):
                if transient.get(key):
                    summary[key] = transient[key]
        if summary['resolved'] and load.powered_state is not None:
            # JouleLoad captured this accepted steady or end-of-heating state.
            # Never pair a failed later trial's diagnostics with this field.
            if d.get('fields') is not False:
                net.view = load.powered_state[:net.board_size].reshape(net.C.shape)
            flow = net.heat_flow
            sample.update(sample_current_A=current, sample_s=load.powered_time)
        return summary

    allow_response = not (d.get('sources') or d.get('packages') or d.get('packagePaths')
                          or cfg.get('tj_limits_C'))
    bounds = search(evaluate, cfg.get('search') or {}, rated, circuit=rating,
                    allow_response=allow_response, project=d, net=net)
    net.heat_flow = flow
    pitch = net.system.pitch
    performance = dict(requested_mode='smart', requested_cell_mm=d['cell'], thermal_mesh='mixed',
                       thermal_nodes=net.board_size, thermal_cell_mm=pitch, trial_count=len(trials), trials=trials)
    electrical = dict(ampacity=bounds, thermal_mesh='mixed', thermal_cell_mm=pitch, thermal_nodes=net.board_size,
                      mapping_max_error_W=max(row['mapping_max_error_W'] for row in trials),
                      performance=performance, **sample)
    return dict(electrical=electrical, notes=context['notes'])
