"""Compare native leaf windows with uniform fine windows. Add --benchmark for peak RSS."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

if __name__ == '__main__':
    os.environ['PCB_THERMAL_NATIVE_64BIT'] = '1'

import engine
import submodel_cache
from adaptive.coupled import CoupledNetwork
from pcbthermal import fvm, memory
import submodel
from verify_submodel import _base_payload, neck_payload


def solve(case, smart):
    large = case == 'benchmark'
    width, height = (100., 80.) if large else (48., 40.)
    d = _base_payload(width=width, height=height, cu=(70, 35), cell=2.,
                      heat=.5, cool=.15, steps=4, run_mode='steady' if large else 'pulse')
    x, y = width / 2, height / 2
    d['sources'] = [['A', 1, x, y, 4., 4., 1.5]]
    d['probes'] = [['hot', 1, x, y, 2., 2.], ['offset', 2, x + 4., y - 2., 2., 2.]]
    cut = case == 'cut'
    d['submodel'] = dict(smart_mesh=smart, window_strategy='fixed' if cut else 'full_board',
                         reuse_cache=False, cpu_solver='direct')
    nx, ny = int(width / d['cell']), int(height / d['cell'])
    initial = None
    if cut:
        d['nonlinear'] = dict(enabled=True, tolT=1e-9, tolP=1e-10, maxIter=80, relax=1.,
                              powerModels={'A': dict(enabled=True, kind='alpha', alpha=.005, tRef=25.)})
        coarse = submodel._prepare_global_network(d)['net']
        k, i, j = np.indices(coarse.C.shape)
        initial = (4. + .08 * j + .04 * i + .1 * k).ravel()
        del coarse

    original_init = fvm.Network.__init__

    def coarse_only(self, problem, nx_local, ny_local, *args, **kwargs):
        assert (nx_local, ny_local) == (nx, ny), f'constructed uniform network at {nx_local} by {ny_local}'
        return original_init(self, problem, nx_local, ny_local, *args, **kwargs)

    with patch.object(fvm.Network, '__init__', coarse_only) if smart else nullcontext():
        result = submodel.run_submodel(d, margin_mm=12., fine_cell_mm=.5,
                                       bidirectional_power=False, theta_init_global=initial)
    if smart:
        assert result['perf']['mesh']['mode'] == 'native', result['perf']['mesh']
        assert isinstance(result['_sub_ctx']['net'], CoupledNetwork)
    return result


def copper_views(result, key):
    net = result['_sub_ctx']['net']
    if hasattr(net, 'mesh'):
        return net.window_field(result['_local_res'][key])
    win = result['window']
    ny, nx = win['ny_f'], win['nx_f']
    return np.asarray(result['_local_res'][key])[:2*ny*nx].reshape(2, ny, nx)


def max_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b)))


def check(case):
    ref, actual = solve(case, False), solve(case, True)
    a, b = ref['_local_res'], actual['_local_res']
    win = actual['window']
    inside = np.s_[win['pad_b']:win['ny_f'] - win['pad_t'], win['pad_l']:win['nx_f'] - win['pad_r']]
    dense, tree = ref['_sub_ctx']['net'], actual['_sub_ctx']['net']
    regular_active = np.broadcast_to(dense.active, dense.C.shape)
    if dense.drop is not None:
        regular_active = regular_active & ~dense.drop
    expected_reference = np.count_nonzero(regular_active[:, inside[0], inside[1]])
    owners = np.unique(tree.owner[inside])
    expected_solved = np.count_nonzero(~tree.window_drop[:, owners[owners >= 0]])
    mesh = actual['perf']['mesh']
    assert mesh['reference'] == expected_reference == ref['perf']['mesh']['leaves'], mesh
    assert 0 < mesh['leaves'] == expected_solved < expected_reference, mesh
    assert tree.window_drop.any(), 'fixture must exercise removal of inactive dielectric rows'
    np.testing.assert_array_equal(a['t'], b['t'])
    assert len(b['t']) > 2 and len(b['probes_t']) == len(b['t'])
    for key in ('steady_energy_balance_W', 'max_transient_balance_W'):
        assert 0 <= b[key] < 1e-8, (case, key, b[key])
    assert actual['probes'] == ref['probes'] == ['hot', 'offset']
    probes = max(max_delta(a[key], b[key]) for key in ('steady_probes', 'probes_t'))
    fields = max(max_delta(copper_views(ref, key), copper_views(actual, key))
                 for key in ('steady_full', 'heat_end_full', 'end_full'))
    print(f'{case}: max probe difference {probes:.6g} K, max copper field difference {fields:.6g} K',
          f"energy error {b['steady_energy_balance_W']:.3g}/{b['max_transient_balance_W']:.3g} W",
          f"DOFs {mesh['leaves']}/{mesh['reference']}")
    assert probes <= .1 and fields <= .5, (case, probes, fields)
    assert actual['window']['cut_edges_count'] == (4 if case == 'cut' else 0)
    if case == 'whole':
        capacity = [float(result['_sub_ctx']['net'].C.sum()) for result in (ref, actual)]
        print(f'capacity relative error {abs(1.-capacity[1]/capacity[0]):.3g}')
        np.testing.assert_allclose(capacity[1], capacity[0], rtol=1e-10, atol=0)
        return
    assert np.min(a['probes_t'][0]) > 4.
    np.testing.assert_allclose(b['probes_t'][0], a['probes_t'][0], atol=.02, rtol=0)
    for key in ('steady_full', 'heat_end_full', 'end_full'):
        expected, observed = copper_views(ref, key), copper_views(actual, key)
        for edge in (np.s_[:, 0, :], np.s_[:, -1, :], np.s_[:, :, 0], np.s_[:, :, -1]):
            np.testing.assert_allclose(observed[edge], expected[edge], atol=1e-8, rtol=0)
    assert max_delta(copper_views(ref, 'end_full')[:, 0], copper_views(ref, 'heat_end_full')[:, 0]) > .001
    history = b['cut_history']
    np.testing.assert_allclose([row['t_s'] for row in history], b['t'][1:], rtol=0, atol=1e-12)
    cut_w = max_delta([row['local_W'] for row in a['cut_history']], [row['local_W'] for row in history])
    print(f'max local cut-flow difference {cut_w:.4g} W')
    assert cut_w <= .03, cut_w
    assert b['picard']['converged'] and b['steady_powers_sub'][0] > 1.5
    for segment in (0, 1):
        ref_times, ref_power = a['seg_waveforms'][segment]
        times, power = b['seg_waveforms'][segment]
        np.testing.assert_array_equal(times, ref_times)
        np.testing.assert_allclose(power, ref_power, atol=.001, rtol=0)
    assert np.ptp(b['seg_waveforms'][0][1][1:, 0]) > .001
    np.testing.assert_allclose(b['seg_waveforms'][1][1][1:], 0., atol=1e-12, rtol=0)


def check_ui():
    d = _base_payload(width=48., height=40., cu=(70, 35), cell=2.,
                      heat=.06, cool=.03, steps=4)
    d.update(sources=[['A', 1, 24., 20., 4., 4., .1]],
             probes=[['hot', 1, 24., 20., 4., 4.]], fields=True, snapshotStep=.02,
             submodel=dict(smart_mesh=True, reuse_cache=True, cpu_solver='direct',
                           fine_cell_mm=.5, margin_mm=15., window_strategy='fixed', bidirectional_power=False))
    table = [[25., .1], [80., .12]]
    d['nonlinear'] = dict(enabled=True, relax=1., tolT=1e-7, tolP=1e-9, maxIter=40,
                          powerModels={'A': dict(enabled=True, kind='power_table',
                                                 tempNode='Pad', powerTable=table, tRef=25.)})
    submodel_cache.clear()
    try:
        first = submodel.run_submodel_ui(d)
        cache = first['perf']['cache']
        assert not cache['global_hit'] and cache['window_hits'] == 0, cache
        assert first['perf']['mesh']['mode'] == 'native', first['perf']['mesh']
        # Change the cooling period to catch cached schedules or snapshot buffers.
        d['cool'] = .05
        warm = submodel.run_submodel_ui(d)
        cache = warm['perf']['cache']
        assert cache['global_hit'] and cache['window_hits'] == 1, cache
        assert warm['perf']['mesh']['mode'] == 'native', warm['perf']['mesh']
        times = warm['moment_times_s']
        assert times[0] is None and times[1] == 0. and len(times) > 4
        np.testing.assert_allclose([times[-1], warm['t'][-1]], d['heat'] + d['cool'])
        assert times[warm['default_moment_idx']] == d['heat']
        assert len(times) == warm['snapshot_meta']['count'] + 1
        assert first['moment_times_s'][-1] != times[-1]
        for key in ('table_feedback', 'table_peaks'):
            feedback = warm['nonlinear_log'][key]['A']
            assert feedback['node'] == 'Pad' and feedback['temperature_C'] > 25.
            np.testing.assert_allclose(feedback['power_W'], np.interp(feedback['temperature_C'], *zip(*table)),
                                       atol=1e-10, rtol=0)
        meta = warm['submodel_fields_meta']
        shape = tuple(meta[k] for k in ('moments', 'cases', 'layers', 'ny', 'nx'))
        assert shape[:3] == (len(times), 1, 2)
        fields = np.frombuffer(engine.LAST_FIELD_BYTES, dtype=np.float32)
        frames = fields[meta['offset_floats']:].reshape(shape)
        assert np.isfinite(frames).all()
        np.testing.assert_array_equal(frames[1], 0.)
        heat_frame = frames[warm['default_moment_idx'], 0, 0]
        assert heat_frame.max() > frames[-1, 0, 0].max() > 0.

        d['submodel']['reuse_cache'] = False
        cold = submodel.run_submodel_ui(d)
        assert cold['perf']['mesh']['mode'] == 'native', cold['perf']['mesh']
        assert cold['moment_times_s'] == times
        np.testing.assert_allclose(cold['z'], warm['z'], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(np.frombuffer(engine.LAST_FIELD_BYTES, np.float32), fields,
                                   rtol=1e-6, atol=1e-7)

        # Decline only the forest's temporary reservation. The application must
        # report the reason and finish through its original projection solver.
        original_budget = memory.check_desktop_budget

        def budget(stage, *args, **kwargs):
            return (False, {}) if stage == 'window_mesh' else original_budget(stage, *args, **kwargs)

        with patch.object(memory, 'check_desktop_budget', budget):
            fallback = submodel.run_submodel_ui(dict(d, runMode='steady', fields=False))
        mesh = fallback['perf']['mesh']
        assert mesh['mode'] == 'smart' and '预算' in mesh['native_reason'], mesh
        assert 0 < mesh['leaves'] < mesh['reference'] and fallback['balance'] < 1e-8
        np.testing.assert_allclose(fallback['steady'], warm['steady'], atol=.1, rtol=0)
    finally:
        submodel_cache.clear()


def check_neck():
    """Resolve an actual rasterized 0.5 mm neck including fractional copper pixels."""
    def run(smart):
        d = neck_payload()
        d['submodel'] = dict(smart_mesh=smart, window_strategy='fixed',
                             reuse_cache=False, cpu_solver='direct')
        return submodel.run_submodel(d, margin_mm=14., fine_cell_mm=.375,
                                     bidirectional_power=False)

    native, regular = run(True), run(False)
    mesh = native['perf']['mesh']
    assert mesh['mode'] == 'native' and mesh['reference'] == regular['perf']['mesh']['leaves'], mesh
    peaks = max(max_delta(native['_local_res'][k], regular['_local_res'][k])
                for k in ('steady_probes', 'probes_t'))
    fields = max(max_delta(copper_views(native, k), copper_views(regular, k))
                 for k in ('steady_full', 'end_full'))
    print(f'Gerber neck: max probe difference {peaks:.6g} K, max copper field difference {fields:.6g} K')
    assert peaks <= .5 and fields <= 1., (peaks, fields)
    assert max(native['steady_energy_balance_W'], native['max_transient_balance_W']) < 1e-8


def benchmark_worker(mode):
    start = perf_counter()
    result = solve('benchmark', mode == 'native')
    elapsed = perf_counter() - start
    net = result['_sub_ctx']['net']
    rss = memory.peak_rss_bytes()
    # Linux getrusage can include the parent's RSS at fork, before exec.
    # VmHWM covers only this executable, including its imports and global pass.
    if sys.platform == 'linux' and Path('/proc/self/status').is_file():
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                rss = 1024 * int(line.split()[1])
    assert rss is not None, 'native peak RSS unavailable'
    print(json.dumps(dict(mode=mode, seconds=elapsed, peak_rss_bytes=rss,
                          rows=net.K.shape[0], solved=result['perf']['mesh']['leaves'],
                          reference=result['perf']['mesh']['reference'], steady_probes=result['_local_res']['steady_probes'])))


def benchmark():
    measurements = {}
    for mode in ('uniform', 'native'):
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', mode]
        env = dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        output = subprocess.check_output(command, env=env, text=True)
        row = json.loads(output.splitlines()[-1])
        measurements[mode] = row
        print(f"{mode}: {row['rows']} full network rows, {row['solved']} solved interior rows, "
              f"{row['peak_rss_bytes']/2**20:.1f} MiB peak RSS, {row['seconds']:.2f} s")
    a, b = measurements['uniform'], measurements['native']
    assert b['reference'] == a['solved'], (a, b)
    np.testing.assert_allclose(b['steady_probes'], a['steady_probes'], rtol=0, atol=.1)
    reduction = 1. - b['peak_rss_bytes'] / a['peak_rss_bytes']
    print(f'Peak RSS reduction {reduction:.1%}')
    assert reduction >= .40, reduction


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--worker', choices=['uniform', 'native'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        benchmark_worker(args.worker)
    else:
        for test_case in ('whole', 'cut'):
            check(test_case)
        check_ui()
        check_neck()
        if args.benchmark:
            benchmark()
        print('PASS native thermal windows')
