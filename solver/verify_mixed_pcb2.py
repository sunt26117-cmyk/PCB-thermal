"""Strict real-board mixed mesh checks. Supply the private PCB2 ZIP explicitly.

Example: python solver/verify_mixed_pcb2.py --board PCB2.zip --out result.json
Add --check-dc --backend direct to scan the electrical systems on the initial
and feedback meshes instead of running the pulse. This exercises MixedDC.solve
with prescribed nodal temperatures and the coupled barrel model. Only mesh
grading uses a thermal predictor. This is not a standalone DC UI benchmark.
A solver fallback must not turn this check green. No archive is redistributed.
"""
import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

import progress
from adaptive import mixed_board, mixed_primary
from adaptive.mixed_backend import Backend
from pcbthermal.memory import peak_rss_bytes
from verify_pcb2_large import payload, require


def _assembly_profile(net):
    """Compare foil assembly only, never solve the ill-conditioned control."""
    basis = net.basis
    mesh = net.mesh
    shortest = min(np.linalg.norm(mesh.xy[cells[:, i]]-mesh.xy[cells[:, i-1]], axis=1).min()
                   for cells in (mesh.tri, mesh.quad) if len(cells) for i in range(cells.shape[1]))
    summary = dict(free_dofs=len(net.rhs), voltage_difference_dofs=0, basis_arrays_bytes=0,
                   min_foil_edge_mm=float(shortest), triangles=len(mesh.tri), quads=len(mesh.quad))
    if basis is None:
        return summary
    sheet = net.foil/net.rho
    summary.update(voltage_difference_dofs=basis.count,
                   basis_arrays_bytes=sum(a.nbytes for a in (basis.cell, basis.weight, basis.row))
                   + sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes
                         for m in (basis.P, basis.E, basis.trace)))
    for name, assemble in (
            ('control', lambda: net.S.T @ net.op.stiffness(sheet) @ net.S),
            ('difference', lambda: basis.assemble(sheet)[0])):
        times = []
        for _ in range(3):
            start = perf_counter()
            matrix = assemble()
            times.append(perf_counter()-start)
            nnz = matrix.nnz
            del matrix
        summary[name] = dict(foil_nnz=int(nnz), median_foil_assembly_s=float(np.median(times)))
    return summary


def _fields(shape, phase):
    if phase == 'initial':
        for t in (25., 30., 50., 100., 200.):
            yield dict(uniform_C=t), t
        for seed in range(4):
            yield dict(uniform_random_C=[20., 125.], seed=seed), np.random.default_rng(seed).uniform(
                20., 125., shape)
    else:
        for i, t in enumerate((25., 35., 50., 100., 150., 200.)):
            if i % 2:
                yield dict(uniform_random_C=[t-2., t+2.], seed=i), np.random.default_rng(i).uniform(
                    t-2., t+2., shape)
            else:
                yield dict(uniform_C=t), t


def _scan_dc(system, data, phase):
    # A separate circuit keeps scan state, factor reuse and statistics out of
    # the production predictor, which must always start from a cold network.
    with closing(Backend.from_project(data)) as backend:
        start = perf_counter()
        dc = mixed_primary._circuit(system, data, data['electrical'], backend)
        setup = perf_counter()-start
        profiles = [_assembly_profile(net) for net in dc.members]
        electric = backend.stats['electric']
        samples = []
        for field, temperature in _fields(system.heat.C.shape, phase):
            calls = electric['calls']
            start, cpu = perf_counter(), process_time()
            watts, report = dc.solve(temperature)
            elapsed, used = perf_counter()-start, process_time()-cpu
            require(np.isfinite(watts).all() and report['copper_W'] > 0.
                    and report['kcl_error_A'] < 1.e-7 and report['power_error_W'] < 1.e-8
                    and abs(float(watts.sum())-report['copper_W']) < 1.e-10,
                    f'{phase} {field}: power or current mismatch')
            require(not electric['fallbacks'] and electric['max_relative_residual'] <= 1.e-9,
                    f'{phase} {field}: electrical fallback or residual failure {electric}')
            samples.append(dict(**field, elapsed_s=elapsed, cpu_s=used, calls=electric['calls']-calls,
                                **{k:report[k] for k in ('copper_W', 'max_drop_mV', 'kcl_error_A',
                                   'power_error_W', 'projection_error_W', 'transfer_error_W_C')}))
        require(electric['calls'] and not backend.stats['thermal']['calls'], 'Expected DC solves only')
        return dict(phase=phase, pitch_mm=system.pitch, circuit_build_s=setup, backend=electric,
                    thermal_shape=list(system.heat.C.shape), plated_slots=len(getattr(system.heat, 'slot_edges', ())),
                    networks=profiles, samples=samples)


def check_dc_project(project):
    """Mirror mixed_primary._build, checking each mesh before it is released."""
    import engine
    start, cpu = perf_counter(), process_time()
    el = project['electrical']
    mixed_primary._check(project, el)
    data = mixed_primary._inputs(project, el)
    problem, _ = engine.board(data)
    with closing(Backend.from_project(data)) as backend:
        system = mixed_board.build(data, problem, backend=backend)
        initial_build = perf_counter()-start
        meshes = [_scan_dc(system, data, 'initial')]
        predictor = rebuild = 0.
        if data.get('hybrid_quality') != 'fast':
            before = perf_counter()
            dc = mixed_primary._circuit(system, data, el, backend)
            update = mixed_primary._predict_feedback(system, dc, data, backend)
            del dc
            predictor = perf_counter()-before
            if update:
                before = perf_counter()
                final = mixed_board.build(data, problem, backend=backend, feedback=update, previous=system)
                rebuild = perf_counter()-before
                if final is not system:
                    meshes.append(_scan_dc(final, data, 'feedback'))
    return dict(scope='mixed_electrothermal_dc_scan', elapsed_s=perf_counter()-start,
                cpu_s=process_time()-cpu, peak_RSS_MiB=peak_rss_bytes()/2**20,
                temperature_domain='thermal_nodes', heat_s=data['heat'],
                current_A=el['current_A'], quality=data.get('hybrid_quality'), initial_build_s=initial_build,
                predictor_with_circuit_s=predictor, predictor_backend=backend.stats, rebuild_s=rebuild,
                feedback_rebuilt=len(meshes) == 2, meshes=meshes)


@contextmanager
def _observe_pulse():
    """Instrument only the standalone benchmark worker, never the UI solver.

    Time the steady solve up to Picard return, then the transient from
    stepper setup through the last accepted callback. Hash actual substeps,
    including the two startup half-steps, independently of output sampling.
    """
    from unittest.mock import patch
    import engine
    from electrical.events import ExceedanceTracker
    from nonlinear_step import PicardStepper
    from pcbthermal import fvm

    prepare, picard = engine.solve_prepared, engine.solve_steady_picard
    init, accept = PicardStepper.__init__, ExceedanceTracker.on_accept
    times, report, steps = {}, {}, sha256()

    def begin(*args, **kwargs):
        times['steady'] = perf_counter()
        return prepare(*args, **kwargs)

    def steady(*args, **kwargs):
        result = picard(*args, **kwargs)
        if 'steady' in times:
            report['steady_s'] = perf_counter() - times['steady']
        return result

    def pulse(*args, **kwargs):
        init(*args, **kwargs)
        times['pulse'] = perf_counter()

    def accepted(self, stepper, before, after, t0, dt, scale, weight, *args, **kwargs):
        result = accept(self, stepper, before, after, t0, dt, scale, weight, *args, **kwargs)
        steps.update(np.asarray([t0, dt, weight, scale], dtype='<f8').tobytes())
        report['transient_s'] = perf_counter() - times['pulse']
        return result

    with patch.object(engine, 'solve_prepared', begin), patch.object(engine, 'solve_steady_picard', steady), \
            patch.object(PicardStepper, '__init__', pulse), patch.object(ExceedanceTracker, 'on_accept', accepted), \
            fvm.record_pardiso_phases(report.setdefault('pardiso_phases', {})):
        yield report
    report['step_sha256'] = steps.hexdigest()


def measure(board, *, current=8., seconds=2., quality='balanced', backend='auto', mesh=None,
            check_dc=False, copper_level=0):
    data = payload(board, route='multicore', heat_s=seconds, cool_s=0., current_A=current,
                   mos_W=1., steps=12, auto_time_step=True, load_focus=False, solver='auto')
    data.update(hybrid_primary=True, auto_hybrid=True, hybrid_quality=quality, mixed_backend=backend)
    if copper_level:
        require(copper_level in (1, 2) and not check_dc, 'Copper k(T) requires an electrothermal run')
        data['nonlinear'].update(enabled=True, copperK=dict(
            enabled=True, level=copper_level, kRef=398., aK=-.13, tRef=25.))
    if check_dc:
        require(not mesh, '--mesh is only available for the pulse check')
        row = check_dc_project(data)
        require(quality == 'fast' or row['feedback_rebuilt'], 'Expected a distinct feedback mesh')
        for stage in row['meshes']:
            require(stage['plated_slots'] == 3, 'Missing slot wall')
            require(any(net['voltage_difference_dofs'] for net in stage['networks']),
                    'Expected the short-edge basis on PCB2')
        return row
    start, cpu = perf_counter(), process_time()
    last = [None, 0]

    def record(event):
        phase = event.get('phase_id')
        step = event.get('accepted_steps') or 0
        if phase != last[0] or step >= last[1]+20:
            last[:] = [phase, step]
            print(f'{perf_counter()-start:.2f}s {phase} step {step}', flush=True)

    with progress.progress_scope(record, 'pcb2'), _observe_pulse() as timings:
        result = mixed_primary.run(data)
    elapsed, used = perf_counter()-start, process_time()-cpu
    info, electrical = result['mixed_mesh'], result['electrical']
    transient = result['nonlinear_log']['transient']
    steady = result['nonlinear_log']['steady_reference']
    if copper_level:
        require(steady['converged'], 'Unresolved pre-pulse steady reference')
    geom = info['geometry']
    require(info['active'] and electrical['thermal_mesh'] == 'mixed', 'Expected mixed primary')
    require(geom['plated_slots'] == 3 and geom['slot_segments'] > 0, 'Missing slot wall')
    require(info['thermal_xy_tri'] > 0 and info['thermal_xy_quad'] > 0, 'Missing P1 or Q1 cells')
    require(electrical['resolved'] and transient['auto_time_step']['steps'] > 0, 'Unresolved pulse')
    require(abs(result['t'][-1]-seconds) < 1.e-9, 'Missing final time')
    require(electrical['mapping_max_error_W'] < 1.e-10 and electrical['power_error_W'] < 1.e-8
            and electrical['kcl_error_A'] < 1.e-7 and transient['max_balance_W'] < 1.e-7,
            'Board power or current mismatch')
    view, = result['auto_hybrid']['windows']
    require(view['scope'] == 'board', 'Expected entire board')
    if mesh:
        np.savez(mesh, **{k:np.asarray(view['thermal'][k]) for k in ('xy', 'tri', 'quad', 'temperature_C')})
    return dict(elapsed_s=elapsed, cpu_s=used, peak_RSS_MiB=peak_rss_bytes()/2**20, **timings,
                copper_level=copper_level, steady_reference=steady,
                pulse_peak_C=result['transient_board_peak_C'],
                current_A=current, heat_s=seconds, mos_W=1., probe_C=(np.array(result['z'][-1][0])
                + data['ambient']).tolist(), **{k:electrical.get(k) for k in (
                    'peak_C', 'copper_W', 'max_drop_mV', 'mapping_max_error_W', 'power_error_W',
                    'kcl_error_A', 'slot_W', 'plated_slots')},
                **{k:info[k] for k in ('build_s', 'solve_s', 'feedback_rebuilt', 'geometry', 'thermal_nodes',
                    'thermal_xy_tri', 'thermal_xy_quad', 'backend', 'capacity_J_K', 'pitch_mm')},
                transient={k:transient.get(k) for k in ('auto_time_step','steps','iterations','matrix_builds',
                           'matrix_reuses','max_balance_W','peak_C','peak_time_s','picard_step_counts',
                           'subdivisions','max_residual_W')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--current', type=float, default=8.)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--backend', default='auto')
    parser.add_argument('--quality', choices=['fast', 'balanced', 'fine'], default='balanced')
    parser.add_argument('--mesh', type=Path)
    parser.add_argument('--copper-level', choices=(0, 1, 2), default=0, type=int,
                        help='foil thermal conductivity: 0 fixed, 1 per layer, 2 per element')
    parser.add_argument('--check-dc', action='store_true',
                        help='check DC solves on shared meshes only (fast skips feedback)')
    args = vars(parser.parse_args())
    output = args.pop('out')
    row = measure(**args)
    output.write_text(json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    print(output)
