"""Desktop benchmark for an external four-layer PCB2_6 Gerber ZIP.

One invocation runs one case. Use --preflight to measure the assembled mesh
before a large solve. The assumed load is a single VCC_IN path, not a motor
drive cycle. The six 1 W sources are fixed pad loads, not junction models.
The default 2 s pulse includes 2 s cooling and automatic integration steps.
Examples (in a Windows x64 desktop shell, PCB_THERMAL_NATIVE_64BIT=1):
  --board PCB2.zip --preflight --report probe.json
  --board PCB2.zip --route serial --report base.json
  --board PCB2.zip --route multicore --report native.json
  --compare base.json native.json --report pair.json
  --board PCB2.zip --route cpu-auto --report restored.json
  --board PCB2.zip --route cpu-auto --cool-s 0 --quick-estimate --metal-event-check --report event.json
  --board PCB2.zip --route multicore --solver auto --report current.json
  --compare current.json restored.json --report restoration.json

cpu-auto reproduces a restored CPU-only smart pulse with large_board_cpu
and no fast_pulse_cpu key. Both the solver and the time step are automatic.

Keep .fields.npz files beside each solve report in private storage. A report
with status fallback, failed, unresolved or outside_scope is not a speed test.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import intake
from pcbthermal.gerber.outline import read_outline
from verify_submodel import _base_payload


MULTICORE_ROUTES = ('multicore', 'cpu-auto', 'fast')
ROUTES = ('serial', *MULTICORE_ROUTES, 'amgx')
POWER_NET = 'VCC_IN'
MOS_NETS = dict(Q2=POWER_NET, Q3=POWER_NET, Q4=POWER_NET, Q5='A_OUT', Q6='B_OUT', Q7='C_OUT')
LARGE_ROWS = 650_000


def snapshot_step(duration):
    # Keep the desktop UI's recommendSnapshotStep and solver timestep independent.
    intervals = 12 if duration <= 1.5 else 20
    choices = (.001, .002, .005, .01, .02, .05, .1, .2, .25, .5,
               1., 2., 5., 10., 15., 20., 30., 60., 100., 120., 300., 600.)
    return next((s for s in choices if duration/s <= intervals + 1.e-9),
                math.ceil(duration/intervals/60)*60.)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def payload(board, *, route='serial', mode='pulse', pixel_mm=.1, thermal_cell_mm=None,
            current_A=8., mos_W=1., heat_s=2., cool_s=2., steps=12, load_focus=True,
            auto_time_step=True, max_level=2, max_extra_level=2, electrical_cell_mm=.2,
            history=False, balanced_focus=False, solver=None, protect_high_loss=False, quick_estimate=False,
            metal_event_check=False, source_edge_detail=False):
    """Build a fresh production request. No DLL paths or saved worker settings."""
    require(route in ROUTES and mode in ('pulse', 'steady'), 'Invalid route or mode')
    if solver is None:
        solver = 'auto' if route == 'cpu-auto' else 'cg'
    require(solver in ('auto', 'cg'), 'Invalid solver')
    if route == 'cpu-auto':
        require(mode == 'pulse' and auto_time_step is True and solver == 'auto',
                'cpu-auto requires --mode pulse, --auto-time-step and --solver auto')
        require(not history, 'cpu-auto does not enable --history')
    require(route != 'amgx' or mode == 'pulse', 'AMGX is a pulse route')
    require(not quick_estimate or route in ('fast', 'cpu-auto'),
            'Use --quick-estimate with --route fast or cpu-auto')
    require(not protect_high_loss or route != 'amgx', 'High copper loss protection requires CPU')
    if thermal_cell_mm is None:
        thermal_cell_mm = max(1., 10*pixel_mm)
    require(.1 <= pixel_mm <= .2 and 10*pixel_mm <= thermal_cell_mm + 1.e-12 and thermal_cell_mm <= 10.,
            'Choose pixel_mm in [0.1, 0.2] and thermal_cell_mm in [10*pixel_mm, 10]')
    require(all(math.isfinite(x) and x > 0 for x in (current_A, mos_W, heat_s))
            and 0 <= cool_s <= 1.e6 and 4 <= steps <= 60 and max_level in range(1, 9)
            and pixel_mm <= electrical_cell_mm <= 2 and max_extra_level in (0, 1, 2), 'Invalid load or mesh settings')
    archive = intake.archive(Path(board).read_bytes())
    require(len(archive['files']) == 4 and archive['edge'] and archive['drill'] and archive['pth'],
            'Expected four copper layers, outline and PTH drill data')
    outline = read_outline(archive['edge']['text'])
    x0, y0, x1, y1 = outline.bbox
    require(len(outline.polygons) == 1 and abs(x1-x0-60) < .001 and abs(y1-y0-80) < .001,
            'Expected a single 60 x 80 mm outline')

    def pad(ref, pin, net):
        part = archive['parts'].get(ref, {})
        coords = [(round(x-x0, 3), round(y-y0, 3)) for number, x, y, name in part.get('pins', [])
                  if number == pin and name == net]
        require(part.get('bottom') is False and len(coords) == 1, f'Expected one top pad {ref}.{pin} on {net}')
        x, y = coords[0]
        require(2.25 < x < 60-2.25 and 2 < y < 78, f'Invalid pad location for {ref}.{pin}')
        return x, y

    xy = {ref: pad(ref, '9', net) for ref, net in MOS_NETS.items()}
    ports = [dict(name=ref, layer=1, x_mm=x, y_mm=y, w_mm=2.5, h_mm=2.5)
             for ref, (x, y) in [('P2', pad('P2', '1', POWER_NET)), ('Q2', xy['Q2'])]]
    # Production topology.select checks both contacts are conductive, in one
    # network and unambiguous. Never waive the high-current conflict guard.
    # UI defaults after importing a four-layer ZIP. The archive itself has
    # neither finished copper thickness nor a measured thermal boundary.
    data = _base_payload(60., 80., cu=[70, 35, 35, 70], cell=thermal_cell_mm, run_mode=mode,
                         h_top=8., h_bottom=5., h_side=6., heat=heat_s, cool=cool_s, steps=steps)
    data.update(archive, rasterMM=pixel_mm, fields=True, layers=4, plate=20., kcu=385.,
                rhoCu=8960., cpCu=385., copperOnly=True, gaps=[.1968, .9964, .1968],
                nonlinear=dict(enabled=False, tolT=.02, tolP=.001, maxIter=50, relax=.5, tLimitC=175.),
                sources=[[name, 1, x, y, 4.5, 4., mos_W] for name, (x, y) in xy.items()],
                probes=[['P_'+name, 1, x, y, 1., 1.] for name, (x, y) in xy.items()])
    cfg = data['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode='smart', current_A=current_A,
        pixel_mm=pixel_mm, cell_mm=electrical_cell_mm, ports=ports, alpha_per_K=.00393,
        reference_C=20., maps=True, net_class='power', transient_backend='cpu',
        adaptive_mesh=dict(solver=solver, max_level=max_level, max_extra_level=max_extra_level,
                           load_focus=load_focus))
    if mode == 'pulse':
        data.update(snapshotStep=snapshot_step(heat_s+cool_s), snapshotMaxFrames=120)
        cfg['auto_time_step'] = auto_time_step
    if route == 'cpu-auto':
        # Absence is part of the restored request. Do not send False either.
        cfg['large_board_cpu'] = True
    elif route in ('multicore', 'fast'):
        cfg.update(large_board_cpu=True, fast_pulse_cpu=mode == 'pulse')
    if history:
        require(route in ('multicore', 'fast') and mode == 'pulse' and auto_time_step,
                'History requires a multicore automatic pulse')
        cfg['krylov_history'] = True
    if balanced_focus:
        require(load_focus and route != 'amgx', 'Balanced focus requires CPU load focus')
        cfg['adaptive_mesh']['balanced_focus'] = True
    if protect_high_loss:
        cfg['adaptive_mesh']['protect_high_loss'] = True
    if source_edge_detail:
        require(not balanced_focus, 'Source-edge refinement is incompatible with balanced focus')
        cfg['adaptive_mesh']['source_edge_detail'] = True
    if route == 'fast' or quick_estimate:
        require(mode == 'pulse' and auto_time_step, 'Fast stepping needs automatic pulse timesteps')
        cfg['fast_auto_step'] = True
        if quick_estimate:
            cfg['quick_estimate'] = True
    if route == 'amgx':
        cfg.update(transient_backend='gpu', quadtree_gpu=True, quadtree_gpu_extended=True,
                   quadtree_amgx=True, large_board_amgx=True, amgx_reuse='resetup')
    if metal_event_check:
        require(route == 'cpu-auto', 'The fixed enclosure event check requires --route cpu-auto')
        # Exercise the voltage midpoints without narrowing the temperature limit.
        data['environment'] = dict(mode='metal', length=70., width=90., height=15., wall=1.,
                                   density=2700., specific=900., conductivity=200., inside=8., outside=15.)
        cfg.update(drop_limit_mV=100., event_locator='high')
    return data


def conditions(data):
    cfg = data['electrical']
    addition = {}
    if (data.get('environment') or {}).get('mode') == 'metal':
        addition = dict(enclosure=data['environment'], drop_limit_mV=cfg.get('drop_limit_mV'),
                        event_locator=cfg.get('event_locator'))
    return dict(**addition, unmeasured=True, assumed_load='one P2 to Q2 drain path, six fixed pad loads',
                mode=data['runMode'], power_net=POWER_NET, current_A=cfg['current_A'],
                heat_s=data['heat'], cool_s=data['cool'], steps=data['steps'],
                auto_time_step=cfg.get('auto_time_step', False), snapshot_step_s=data.get('snapshotStep'),
                per_mos_W=data['sources'][0][-1], contact_mm=2.5, pad_mm=[4.5, 4.],
                cu_um=data['cu'], via_wall_um=data['plate'], gaps_mm=data['gaps'],
                thickness_mm=data['thick'], kcu=data['kcu'], ambient_C=data['ambient'],
                bare_h_W_m2K=[data[k] for k in ('top', 'bottom', 'side')],
                pixel_mm=cfg['pixel_mm'], electrical_cell_mm=cfg['cell_mm'],
                thermal_cell_mm=data['cell'], mesh_request=cfg['adaptive_mesh'])


def cpu_auto_request(data):
    cfg = data['electrical']
    return dict(mode=data['runMode'], action=cfg['action'], thermal_mode=cfg['thermal_mode'],
                transient_backend=cfg['transient_backend'], auto_time_step=cfg.get('auto_time_step'),
                solver=cfg['adaptive_mesh']['solver'], large_board_cpu=cfg.get('large_board_cpu'),
                fast_pulse_cpu_present='fast_pulse_cpu' in cfg,
                extra_flags=sorted(cfg.keys() & {'fast_auto_step', 'quick_estimate', 'krylov_history',
                                                'quadtree_gpu', 'large_board_amgx', 'cpu_opt_out'}))


def check_cpu_auto(report):
    request = report.get('cpu_auto_request') or {}
    from adaptive_time import ThermalClock
    estimate = request.get('extra_flags') == ['fast_auto_step', 'quick_estimate']
    if request != dict(mode='pulse', action='coupled', thermal_mode='smart', transient_backend='cpu',
                       auto_time_step=True, solver='auto', large_board_cpu=True,
                       fast_pulse_cpu_present=False,
                       extra_flags=['fast_auto_step', 'quick_estimate'] if estimate else []):
        return 'missing or conflicting restored CPU request'
    clock = report.get('auto_time_step') or {}
    if not clock.get('steps') or clock.get('target_K') != ThermalClock({}, fast=estimate, estimate=estimate).target:
        return 'restored CPU time indicator differs from request'
    conditions = report['conditions']
    if (conditions['mode'] != 'pulse' or conditions['auto_time_step'] is not True
            or conditions['mesh_request']['solver'] != 'auto' or report.get('history_requested')):
        return 'conflicting automatic CPU pulse conditions'
    selection = report.get('solver_selection') or {}
    if (selection.get('requested') != 'auto' or selection.get('selected') != 'cg'
            or selection.get('auto_cpu_skip') or not (
                selection.get('auto_reason') == 'large_pulse_amgcl' or selection.get('budget_fallback') == 'cg')):
        return 'automatic solver did not select large-board CG'


def main_calls(cpu):
    return cpu.get('calls', 0) + cpu.get('short_calls', 0) - cpu.get('steady_calls', 0)


def check_fixed_probes(trials):
    """Main-step teams alone do not qualify an enclosure event benchmark."""
    if not trials:
        return 'missing enclosure trials'
    for trial in trials:
        acc = trial.get('acceleration') or {}
        cpu = trial.get('native_amg') or {}
        calls = acc.get('cpu_probe_native_calls', 0)
        samples = acc.get('cpu_probe_team_samples', 0)
        fixed_block = (cpu.get('fixed_block') is True and cpu.get('block_border') == 3
                       and cpu.get('steady_schur_border') == 3 and not cpu.get('schur_border')
                       and cpu.get('block_calls', 0) == cpu.get('calls', 0) - cpu.get('steady_calls', 0) > 0)
        schur = (cpu.get('schur_border') == 3 and not cpu.get('fixed_block') and not cpu.get('block_border'))
        if (not (fixed_block or schur) or not trial.get('event_probes')
                or acc.get('cpu_probe_fallback') or not 0 < samples <= calls
                or acc.get('cpu_probe_min_threads', 0) < 2):
            return 'missing verified multicore fixed-enclosure event probes'


def check_backend(route, mode, trials):
    """Count native calls on the requested phase, not the raster or steady warm-up."""
    if route not in ROUTES or (route == 'cpu-auto' and mode != 'pulse'):
        return 'invalid benchmark route or phase'
    if not trials:
        return 'missing solver telemetry'
    for trial in trials:
        acc = trial.get('acceleration') or {}
        cpu = trial.get('native_amg') or {}
        gpu_calls = acc.get('gpu_calls', 0)
        native_calls = cpu.get('calls', 0)
        if route == 'serial':
            if native_calls or cpu.get('short_calls') or cpu.get('diagonal_calls') or gpu_calls:
                return 'serial run used an accelerator'
        elif route in MULTICORE_ROUTES:
            if cpu.get('fallback') or cpu.get('memory_pauses'):
                return cpu.get('fallback') or 'native memory pause'
            if mode == 'pulse':
                native_calls = main_calls(cpu)
                if (not cpu.get('main_team_samples') or cpu.get('team_samples', 0) !=
                        cpu.get('steady_team_samples', 0) + cpu.get('main_team_samples', 0)):
                    return 'no independent main-step kernel measurement'
                if route == 'cpu-auto' and cpu.get('main_min_observed_threads', 0) <= 1:
                    return 'no measured multicore CPU main step'
            if (cpu.get('large_board') is not True or cpu.get('threads', 0) <= 1 or gpu_calls
                    or cpu.get('team_source') != 'preconditioner' or cpu.get('min_observed_threads', 0) <= 1
                    or not cpu.get('team_samples') or native_calls <= 0):
                return 'no verified large-board multicore calls on requested phase'
        elif route == 'amgx':
            if acc.get('fallback') or acc.get('cleanup_error'):
                return acc.get('fallback') or acc['cleanup_error']
            if not (gpu_calls and acc.get('gpu_solver') == 'amgx' and acc.get('amgx_mode') == 'dDDI'
                    and acc.get('actual') in ('mixed', 'gpu')):
                return 'no verified AMGX FP64 calls'


def measure(data, route, report_path, *, preflight=False, case_conditions=None):
    """A public fixture may supply its own conditions without the PCB2 assumptions."""
    import numpy as np
    from contextlib import ExitStack
    import benchmark_bldc_pulse as bench
    from electrical.coupling import probe_solver
    from pcbthermal import memory
    report = dict(route=route, conditions=conditions(data) if case_conditions is None else case_conditions,
                  cpu=bench.cpu_model(),
                  history_requested=bool(data['electrical'].get('krylov_history')),
                  threads=bench.thread_configuration(), platform=sys.platform, pid=os.getpid())
    if route == 'cpu-auto':
        report['cpu_auto_request'] = cpu_auto_request(data)
    np.random.seed(0)
    if preflight:
        start = perf_counter()
        probe = probe_solver(data)
        probe.pop('overlay', None)
        report.update(probe=probe, wall_s=perf_counter()-start, peak_rss_bytes=memory.peak_rss_bytes(),
                      status='preflight', large=probe['nodes'] >= LARGE_ROWS,
                      exceeds_legacy_gpu=probe['nodes'] > 700000 or probe['nnz'] > 6000000)
        return report

    # Same production capture as the established BLDC benchmark, without
    # patching DLL paths, supplier, budget or requested thread count.
    profile = bench.Profile()
    with ExitStack() as stack:
        profile.install(stack)
        result = profile.run(data)
    elapsed, cpu = profile.elapsed, sum(profile.cpu.values())
    e = result['electrical']
    grid = e.get('adaptive_mesh') or {}
    report['solver_selection'] = dict(requested=data['electrical']['adaptive_mesh']['solver'],
                                      selected=grid.get('solver'), auto_reason=grid.get('auto_reason'),
                                      auto_cpu_skip=grid.get('auto_cpu_skip'),
                                      auto_cpu_limit=grid.get('auto_cpu_limit'),
                                      budget_fallback=grid.get('budget_fallback'))
    transient = result['nonlinear_log'].get('transient') or {}
    metrics = {key: e.get(key) for key in ('resolved', 'peak_C', 'board_peak_C', 'sample_s',
               'max_drop_mV', 'copper_W', 'projected_W', 'kcl_error_A', 'power_error_W',
               'exceeded', 'first_exceeded', 'substeps_accepted', 'thermal_mesh')}
    metrics.update(balance_W=result['transient_balance_W'], max_step_balance_W=transient.get('max_balance_W'))
    trials = [t for r in profile.runs for t in r['trials']]
    fields_path = report_path.with_suffix('.fields.npz')
    with fields_path.open('xb') as out:
        np.savez(out, **profile.fields)
    report.update(wall_s=elapsed, cpu_s=cpu, mean_active_cores=cpu/elapsed,
                  peak_rss_bytes=memory.peak_rss_bytes(), meshes=profile.meshes,
                  runs=profile.runs, backend=bench.actual_backend(profile.runs), metrics=metrics,
                  auto_time_step=transient.get('auto_time_step'), snapshot=result.get('snapshot_meta'),
                  field_layouts=profile.field_layouts, steady_preconditioner=result.get('cg_preconditioner'),
                  field_data=dict(file=fields_path.name, sha256=bench.fingerprint(fields_path)),
                  refinement={key: grid.get(key) for key in ('load_focus', 'refined_coverage', 'dof_ratio',
                              'fine_cell_mm', 'minimum_pitch_mm', 'reason')},
                  exclusive_wall_s=dict(profile.wall))
    report['large'] = bool(profile.meshes) and all(m['nodes'] >= LARGE_ROWS for m in profile.meshes)
    reason = check_backend(route, data['runMode'], trials)
    if route == 'cpu-auto':
        stats = [trial.get('native_amg') or {} for trial in trials]
        report['main_step_cpu'] = dict(calls=sum(main_calls(cpu) for cpu in stats),
                                       team_samples=sum(cpu.get('main_team_samples', 0) for cpu in stats),
                                       min_observed_threads=min((cpu.get('main_min_observed_threads', 0)
                                                                 for cpu in stats), default=0))
        reason = reason or check_cpu_auto(report)
        if report['conditions'].get('enclosure'):
            reason = reason or check_fixed_probes(trials)
    if data['electrical']['adaptive_mesh'].get('source_edge_detail'):
        detail = report['refinement']['source_edge_detail'] = grid.get('source_edge_detail') or {}
        if detail.get('active') is not True:
            reason = reason or detail.get('reason') or 'Requested source-edge detail was not active'
    if data['electrical']['adaptive_mesh'].get('protect_high_loss'):
        loss = report['refinement']['protect_high_loss'] = grid.get('protect_high_loss') or {}
        if loss.get('active') is not True:
            reason = reason or loss.get('reason') or 'High copper loss protection was not active'
    if not reason and data['electrical'].get('auto_time_step'):
        from adaptive_time import ThermalClock
        clock = report['auto_time_step'] or {}
        # A restored standard benchmark can import K's engine. Its clock
        # predates both fast flags, but exposes the same standard target.
        expected = ThermalClock.target
        if data['electrical'].get('fast_auto_step') is True:
            expected = ThermalClock({}, fast=True, estimate=data['electrical'].get('quick_estimate') is True).target
        if not clock.get('steps') or clock.get('target_K') != expected:
            reason = 'requested time-step policy was not used'
    if reason:
        report.update(status='fallback', reason=reason)
    elif not report['large'] or metrics['thermal_mesh'] != 'quadtree' or any(
            mesh['solver'] != 'cg' for mesh in profile.meshes):
        report.update(status='outside_scope', reason='Requires >=650000 quadtree thermal rows')
    elif not metrics['resolved']:
        report.update(status='unresolved')
    else:
        report.update(status='measured')
    return report


def compare(left, right, *, protect_high_loss=False, source_edge_detail=False):
    """Compare identical loads and meshes. Fast stepping may change accepted times."""
    from contextlib import ExitStack
    import numpy as np
    from stage_archive import fingerprint

    def delta(x, y):
        require(x.shape == y.shape and x.size, 'Missing or mismatched field')
        diff = np.abs(np.subtract(x, y, dtype=np.float64))
        require(np.isfinite(diff).all(), 'Non-finite field')
        return dict(max_K=float(diff.max()), p95_K=float(np.percentile(diff, 95)),
                    hotspot_K=abs(float(x.max()) - float(y.max())))

    with ExitStack() as stack:
        reports, arrays = [], []
        for path in (left, right):
            r = json.loads(path.read_bytes())
            require(r['status'] == 'measured' and r['large'] and r['metrics']['resolved'],
                    'Only resolved large-board measurements can be compared')
            detail = r['conditions'].get('mesh_request', {}).get('source_edge_detail')
            if source_edge_detail or detail:
                require(detail is True and (r['refinement'].get('source_edge_detail') or {}).get('active') is True,
                        'Missing requested source-edge detail')
            requested = r['conditions'].get('mesh_request', {}).get('protect_high_loss')
            if protect_high_loss or requested:
                require(requested is True and (r['refinement'].get('protect_high_loss') or {}).get('active') is True,
                        'Missing requested high-loss protection')
            trials = [t for run in r['runs'] for t in run['trials']]
            require(not check_backend(r['route'], r['conditions']['mode'], trials),
                    'Unverified acceleration or fallback')
            if r['route'] == 'cpu-auto':
                reason = check_cpu_auto(r)
                require(not reason, reason)
                if r['conditions'].get('enclosure'):
                    reason = check_fixed_probes(trials)
                    require(not reason, reason)
            fields = path.with_suffix('.fields.npz')
            require(fields.name == r['field_data']['file'] and fingerprint(fields) == r['field_data']['sha256'],
                    'Missing or changed companion field data')
            arrays.append(stack.enter_context(np.load(fields, allow_pickle=False)))
            reports.append(r)
        a, b = reports
        for key in ('board_sha256', 'conditions', 'meshes', 'field_layouts'):
            require(a[key] == b[key], f'Incompatible {key}')
        require(a['meshes'] and len(a['runs']) == len(b['runs']) == len(a['meshes']) == len(a['field_layouts']),
                'Different mesh passes')
        x, y = arrays
        same_steps = True
        differences = []
        for i, layout in enumerate(a['field_layouts']):
            t, u = x[f'accepted_{i}'], y[f'accepted_{i}']
            if a['conditions']['mode'] == 'pulse':
                require(t.size and u.size and np.isfinite(t).all() and np.isfinite(u).all(),
                        'Missing accepted steps')
            same_steps &= np.array_equal(t, u)
            da, db = x[f'display_{i}'], y[f'display_{i}']
            require(da.shape[0] == len(layout['times_s']), 'Unmatched frame labels')
            entry = dict(steps=[len(t), len(u)], display=delta(da, db),
                         powered=delta(x[f'powered_{i}'], y[f'powered_{i}']))
            if a['conditions']['mode'] == 'pulse':
                # Frame zero is the separate steady result; keep pulse metrics independent.
                entry['pulse'] = delta(da[1:], db[1:])
            if np.array_equal(x[f'time_{i}'], y[f'time_{i}']):
                entry['probes'] = delta(x[f'probes_{i}'], y[f'probes_{i}'])
            differences.append(entry)

    metrics = ('peak_C', 'board_peak_C', 'max_drop_mV', 'copper_W', 'projected_W',
               'kcl_error_A', 'power_error_W', 'balance_W')
    elapsed = [r['wall_s'] for r in reports]
    require(all(math.isfinite(s) and s > 0 for s in elapsed), 'Invalid wall times')
    speedup = elapsed[0]/elapsed[1]
    return dict(status='compared', routes=[r['route'] for r in reports],
                same_accepted_steps=same_steps, wall_s=elapsed, workload_speedup=speedup,
                same_step_speedup=speedup if same_steps else None, fields=differences,
                cpu_model=[r['cpu'] for r in reports], platform=[r['platform'] for r in reports],
                peak_rss_bytes=[r['peak_rss_bytes'] for r in reports],
                absolute_delta={k: abs(a['metrics'][k]-b['metrics'][k]) for k in metrics},
                exceeded=[r['metrics']['exceeded'] for r in reports],
                first_exceeded=[r['metrics']['first_exceeded'] for r in reports])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--board', type=Path)
    source.add_argument('--compare', type=Path, nargs=2, metavar=('BASE', 'CANDIDATE'))
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--preflight', '--probe', action='store_true')
    parser.add_argument('--route', choices=ROUTES, action='append',
                        help='Default serial. cpu-auto simulates a restored CPU-only automatic pulse.')
    parser.add_argument('--solver', choices=('cg', 'auto'),
                        help='Default cg. cpu-auto requires auto. Both inputs to --compare must match.')
    parser.add_argument('--mode', choices=('steady', 'pulse'), default='pulse')
    parser.add_argument('--pixel-mm', type=float, default=.1)
    parser.add_argument('--thermal-cell-mm', type=float)
    parser.add_argument('--electrical-cell-mm', type=float, default=.2)
    parser.add_argument('--max-level', type=int, default=2)
    parser.add_argument('--max-extra-level', type=int, default=2)
    parser.add_argument('--current-A', '--current-a', type=float, default=8.)
    parser.add_argument('--mos-W', '--mos-w', type=float, default=1.)
    parser.add_argument('--heat-s', type=float, default=2.)
    parser.add_argument('--cool-s', type=float, default=2.)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--auto-time-step', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--quick-estimate', action='store_true',
                        help='Opt in to a 0.075 K time indicator with --route fast or cpu-auto')
    parser.add_argument('--metal-event-check', action='store_true',
                        help='With cpu-auto, exercise a fixed metal enclosure and 100 mV voltage limit')
    parser.add_argument('--load-focus', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--history', action='store_true')
    parser.add_argument('--balanced-focus', action='store_true')
    parser.add_argument('--protect-high-loss', action='store_true', help='Protect high-loss pixels and one ring on CPU')
    parser.add_argument('--source-edge-detail', action='store_true', help='Refine copper edges near heat sources')
    args = vars(parser.parse_args())
    board, dest, preflight = args.pop('board'), args.pop('report'), args.pop('preflight')
    pair = args.pop('compare')
    routes = args.pop('route') or []
    if len(routes) > 1 or (pair and routes):
        parser.error('Use one --route with --board only')
    args['route'] = routes[0] if routes else 'serial'
    if pair and preflight:
        parser.error('Choose either --compare or --preflight')
    if dest.exists() or not pair and not preflight and dest.with_suffix('.fields.npz').exists():
        parser.error('Choose an unused report and companion field file')
    dest.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status='failed', route=args['route'])
    try:
        if pair:
            report = compare(*pair, protect_high_loss=args['protect_high_loss'],
                             source_edge_detail=args['source_edge_detail'])
        else:
            data = payload(board, **args)
            report['board_sha256'] = sha256(board.read_bytes()).hexdigest()
            report.update(measure(data, args['route'], dest, preflight=preflight))
    except Exception as exc:
        report.update(error=type(exc).__name__, reason=str(exc)[:480])
    with dest.open('x', encoding='utf-8') as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False, indent=2)
    print(report['status'], dest, report.get('reason', ''), flush=True)
    return 0 if report['status'] in ('measured', 'preflight', 'compared') else 2


if __name__ == '__main__':
    sys.exit(main())
