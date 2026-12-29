"""Exercise report checks using synthetic archives. Never launch a solve or load a GPU."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import benchmark_pulse_backends as pairing


def series():
    # Nine doubled intervals with 12 output samples each. Two BE half steps
    # precede the first output. The constant fields compress to a few KiB.
    dt = np.repeat(5. * 2.**np.arange(9) / (511*12), 12)
    time = np.r_[0., np.cumsum(dt)]
    time[-1] = 5.
    step = np.r_[dt[0]/2, dt[0]/2, dt[1:]]
    weights = np.full(step.size, .5)
    weights[:2] = 1.
    accepted = np.column_stack((np.r_[0., np.cumsum(step[:-1])], step, np.ones(step.size), weights))
    return dict(time_0=time, accepted_0=accepted, powered_0=np.full(637882, .75),
                display_0=np.full((2, 1, 4, 50, 50), .75, np.float32),
                probes_0=np.empty((109, 1, 0)), aux_0=np.empty((109, 1, 0)))


def measurement(route, time, refine=False):
    cpu = route == 'cpu4'
    main = dict(factors=0, reuse=0, max_l1_W=0.)
    stats = dict(requested='cpu' if cpu else 'gpu', actual='cpu' if cpu else 'gpu',
                 cpu_calls=218 if cpu else 0, gpu_calls=0 if cpu else 229,
                 main=main, probe=dict(factors=0, reuse=0, max_l1_W=0.))
    if not cpu:
        stats.update(experimental_extended=True, variable_copper=True, total_mib=8192,
                     reserve_mib=3072, budget_mib=2048, start_free_mib=6400, min_free_mib=5200,
                     observed_delta_mib=1200, device_pci_bus_id='0000:01:00.0', device_name='test')
        main.update(factors=229, refactors=228, max_l1_W=1e-12, max_balance_W=1e-14,
                    max_scaled_residual=1e-15)
        if route.startswith('amgx'):
            resetup = route == 'amgx'
            stats.update(gpu_solver='amgx', amgx_mode='dDDI', amgx_version='2.5.0',
                         amgx_reuse='resetup' if resetup else 'rebuild')
            main.update(setups=1 if resetup else 229, resetups=228 if resetup else 0, iterations=458)
        if refine:
            stats.update(cudss_refine_reuse=True)
            main.update(factors=228, refactors=227, refinement_attempts=1, refinement_accepted=1,
                        refinement_corrections=1, max_refinement_K=1e-11)
    transient = dict(steps=109, iterations=218, acceleration=stats, matrix_builds=218,
                     max_balance_W=1e-14, peak_C=25.75, peak_time_s=5.)
    trial = dict(report=True, current_A=8., steady_iterations=11, transient_iterations=218,
                 matrix_builds=218, matrix_reuses=0, accepted_steps=109, event_probes=0,
                 acceleration=deepcopy(stats))
    native, raster = None, {}
    if cpu:
        native = dict(requested_threads=4)
        raster = dict(islands=dict(threads=[4]), widths=dict(threads=[4]))
        trial['native_amg'] = dict(threads=4, calls=229, steady_calls=11, variable_copper=True)
        transient['native_amg'] = deepcopy(trial['native_amg'])
        transient['pattern_reuse'] = dict(active=True, builds=1, updates=218)
    run = dict(trials=[trial], trial_count=1, thermal_mesh='quadtree', thermal_nodes=637882,
               raster_cpu=raster, requested_mode='smart')
    metrics = dict(resolved=True, thermal_mesh='quadtree', peak_C=25.75, board_peak_C=25.75,
                   margin_K=149.25, sample_s=5., substeps_accepted=109, exceeded=False,
                   first_exceeded=None, max_drop_mV=20., copper_W=.16, projected_W=.16,
                   kcl_error_A=1e-12, power_error_W=1e-14, balance_W=1e-14, max_step_balance_W=1e-14)
    mesh = dict(topology_sha256=sha256(b'synthetic').hexdigest(), solver='cg', extra_level=2,
                nodes=637882, nnz=4451486, leaves=91126, faces=193714, copper_scale=cpu)
    layout = dict(moments=2, cases=1, layers=4, ny=50, nx=50, dtype='float32')
    return dict(route=route, status='measured', cpu='synthetic', platform='Windows', python='3.12',
                numpy=np.__version__, scipy='test', cpu_s=2., wall_s=1., peak_rss_bytes=1000000000,
                case_sha=pairing.bench.digest(pairing.case(route, cpu, refine)),
                native=native, metrics=metrics, runs=[run], transient=transient, meshes=[mesh],
                refinement=dict(load_focus=dict(active=True)), fields_requested=True,
                history=[[float(t), .16, 20.] for t in time[1:]],
                field_layouts=[dict(layout=layout, labels=['持续发热稳态', '加热结束'],
                                    times_s=[None, 5.], aux_names=[])])


def archive(path, data, arrays):
    packed = arrays['display_0'].tobytes()
    npz = path.with_suffix('.npz')
    np.savez_compressed(npz, **arrays)
    data.update(fields_bytes=len(packed), fields_sha256=sha256(packed).hexdigest(),
                field_data=dict(file=npz.name, sha256=pairing.bench.fingerprint(npz)))


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')


def reject(left, right, reason):
    try:
        result = pairing.compare(left, right)
    except (ValueError, AssertionError):
        return
    assert result['status'] != 'passed' and not result['passed'] and result['issues'], reason
    assert 'wall_ratio' not in result and 'cpu_ratio' not in result, reason


def verify(folder):
    left, right = folder / 'base.json', folder / 'test.json'
    fields = series()
    a, b = (measurement(route, fields['time_0']) for route in ('gpu', 'cpu4'))
    for path, data in ((left, a), (right, b)):
        archive(path, data, fields)
        write(path, data)
    good = pairing.compare(left, right)
    assert good['status'] == 'passed' and good['passed'] and not good['issues']
    assert good['wall_ratio'] == good['cpu_ratio'] == 1.
    assert good['field_differences']['powered_0']['samples'] == 637882

    for route in ('amgx', 'amgx-rebuild', 'gpu'):
        experiment = measurement(route, fields['time_0'], refine=route == 'gpu')
        for key in ('fields_bytes', 'fields_sha256', 'field_data'):
            experiment[key] = a[key]
        write(left, experiment)
        assert pairing.compare(left, right)['passed']
        for section in (experiment['transient'], experiment['runs'][0]['trials'][0]):
            if route == 'gpu':
                section['acceleration']['main']['max_refinement_K'] = 1e-9
            else:
                section['acceleration']['amgx_reuse'] = 'resetup' if route == 'amgx-rebuild' else 'rebuild'
        write(left, experiment)
        reject(left, right, route)
    write(left, a)

    def bad_json(path, original, reason, mutate):
        candidate = deepcopy(original)
        mutate(candidate)
        write(path, candidate)
        reject(left, right, reason)
        write(path, original)

    def bad_gpu(reason, **changes):
        def both(r):
            r['transient']['acceleration'].update(changes)
            r['runs'][0]['trials'][0]['acceleration'].update(changes)
        bad_json(left, a, reason, both)

    bad_gpu('fallback', fallback='allocation')
    bad_gpu('unexpected CPU solve', actual='mixed', cpu_calls=1)
    bad_gpu('misidentified AMGX', gpu_solver='amgx')
    bad_gpu('GPU call count', gpu_calls=228)
    bad_gpu('residual boundary', main=dict(a['transient']['acceleration']['main'], max_l1_W=1e-10))
    bad_json(left, a, 'trial fallback', lambda r: r['runs'][0]['trials'][0]['acceleration'].update(fallback='lost'))
    bad_json(right, b, 'unverified run', lambda r: r.update(status='fallback'))
    bad_json(right, b, 'wrong case', lambda r: r.update(case_sha=a['case_sha']))
    bad_json(right, b, 'other topology', lambda r: r['meshes'][0].update(topology_sha256='0'*64))
    bad_json(right, b, 'inactive pattern', lambda r: r['transient']['pattern_reuse'].update(active=False))
    bad_json(right, b, 'missed update', lambda r: r['transient']['pattern_reuse'].update(updates=217))
    bad_json(right, b, 'no accepted steps', lambda r: r['runs'][0]['trials'][0].update(accepted_steps=0))
    bad_json(right, b, 'history length', lambda r: r['history'].pop())
    bad_json(right, b, 'history power', lambda r: r['history'][4].__setitem__(1, .1600002))
    bad_json(right, b, 'history clock', lambda r: r['history'][4].__setitem__(0, 0.))
    bad_json(right, b, 'temperature threshold', lambda r: r['metrics'].update(peak_C=25.7500002))
    bad_json(right, b, 'balance threshold', lambda r: r['metrics'].update(balance_W=1e-8))
    bad_json(right, b, 'projection', lambda r: r['metrics'].update(projected_W=.16000000001))
    bad_json(right, b, 'verdict', lambda r: r['metrics'].update(exceeded=True))
    bad_json(right, b, 'packed hash', lambda r: r.update(fields_sha256='0'*64))
    bad_json(right, b, 'archive hash', lambda r: r['field_data'].update(sha256='0'*64))
    bad_json(right, b, 'archive path', lambda r: r['field_data'].update(file='../test.npz'))
    print('PASS synthetic pair, backend admission, history, conservation and archive identity')

    for key, index, change in (('powered_0', 12, 2e-5), ('display_0', 0, 2e-5),
                               ('powered_0', 36, np.nan), ('accepted_0', (1, 0), 2e-10)):
        altered = fields[key].copy()
        altered[index] += change
        data = deepcopy(b)
        archive(right, data, dict(fields, **{key: altered}))
        write(right, data)
        reject(left, right, (key, change))

    # Comparing matching truncated files must never qualify a speed ratio.
    for key in ('powered_0', 'accepted_0', 'display_0'):
        altered = dict(fields, **{key: fields[key][:1]})
        for path, data in ((left, deepcopy(a)), (right, deepcopy(b))):
            archive(path, data, altered)
            write(path, data)
        reject(left, right, 'both truncated ' + key)
    print('PASS field, timing, nonfinite data and matching truncation rejections')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Verification requires Python assertions')
    with TemporaryDirectory() as tmp:
        verify(Path(tmp))
