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
from verify_submodel import (_base_payload, neck_payload, _gerber_rect, _wrap_gerber,
                             _make_outline_gerber)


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



def check_gap():
    """Two banks, one 100 µm gap, two probes in the same 500 µm cell."""
    from adaptive.window_cut import compute_q_cut, cut_indices
    from adaptive.window_islands import _terminals
    d = _base_payload(width=48., height=40., cu=(35, 35), cell=2., heat=.03, cool=.01, steps=4)
    top = _wrap_gerber([_gerber_rect(1, 1, 24.2, 39), _gerber_rect(24.3, 1, 47, 39)])
    d.update(rasterMM=.05, files=[dict(name='top.gtl', text=top),
                    dict(name='bottom.gbl', text=_wrap_gerber([_gerber_rect(1, 1, 47, 39)]))],
             edge=dict(name='edge.gko', text=_make_outline_gerber([(0, 0), (48, 0), (48, 40), (0, 40)])),
             sources=[['Q', 1, 20., 20., 3., 3., .5]],
             probes=[['left', 1, 24.1, 20.25, .1, .2], ['right', 1, 24.4, 20.25, .1, .2]],
             submodel=dict(smart_mesh=True, window_strategy='fixed', reuse_cache=False, cpu_solver='direct'))
    result = submodel.run_submodel(d, margin_mm=12., fine_cell_mm=.5, bidirectional_power=False)
    net = result['_sub_ctx']['net']
    win = result['window']
    mesh = result['perf']['mesh']
    assert mesh['mode'] == 'native' and mesh['island_nodes'] == win['ny_f']-2, mesh
    assert mesh['island_cut_cells'] == 2 and mesh['xy_leaves'] < mesh['xy_reference']
    i = int((20.25-win['sub_y0'])/.5)
    j = int((24.25-win['sub_x0'])/.5)
    u, v = net.islands.avg[net.owner[i, j]].indices
    # The only same-cell coupling is finite resin. An opposite bank must
    # have no direct path to a neighbour across the gap.
    assert 0. < -net.K[u, v] < .001
    assert net.K[u, net.owner[i, j+1]] == net.K[v, net.owner[i, j-1]] == 0.
    assert net.K[u, net.owner[i, j-1]] < -.01 and net.K[v, net.owner[i, j+1]] < -.01
    np.testing.assert_allclose(result['_local_res']['steady_probes'],
                               result['_local_res']['steady_full'][[u, v]], rtol=1e-10)
    left, right = result['_local_res']['steady_probes']
    assert left > right + 1.
    assert result['steady_energy_balance_W'] < 1e-8 and result['max_transient_balance_W'] < 1e-8
    np.testing.assert_allclose(net.K @ np.ones(net.C.size),
        net.g + np.r_[net.window_drop.ravel(), np.zeros(mesh['island_nodes'])], atol=1e-12)
    # Compare the independent, signed per-side cut audit to K_IB for
    # arbitrary temperatures. Opposite sides must not cancel a warning.
    cut = cut_indices(net, win)
    interior = np.ones(net.C.size, bool)
    interior[cut] = False
    state = np.random.default_rng(42).uniform(0., 40., net.C.size)
    audit = compute_q_cut(net, state, win)
    rows = net.K[interior][:, cut].tocoo()
    watts = rows.data @ (state[cut[rows.col]] - state[interior][rows.row])
    np.testing.assert_allclose([audit['total_W'], sum(audit['sides'].values()),
                                sum(audit['by_medium'].values())], watts, atol=1e-12)
    quality = result['quality']
    assert quality['cut_pct_of_steady_power'] < 5 < quality['side_pct_of_steady_power']
    assert quality['rating'] == 'review' and 'cut_flux' in quality['reasons'], quality
    assert all(len(row['sides_diff_W']) == 4 for row in result['q_cut_history'])
    # Even a blocked adjacency with no intervening bare pixel cannot
    # conduct at copper strength. The two parallel edges are dielectric.
    for metal in (.01, 10.):
        _, _, _, g = _terminals(np.array([[1, 2], [1, 2]]), 1e-4, metal)
        np.testing.assert_allclose(g, [2e-4], atol=1e-14)
    print(f'Gerber gap: {left-right:.5g} K across two terminals, cut audit {abs(audit["total_W"]-watts):.3g} W')


def check_dense_cell():
    """A diagonal chain stays separate, including the ten-island BLDC case."""
    from types import SimpleNamespace
    from adaptive.window_islands import MAX_PATCHES, patches, _terminals
    foil = np.zeros((1, 10, 10), bool)
    art = SimpleNamespace(foil=foil, source_layers=[0], nx=10, ny=10, pitch=.05,
                          blocked_x=np.zeros((1, 10, 9), bool), blocked_y=np.zeros((1, 9, 10), bool))
    mesh = SimpleNamespace(raster_topology=art, origin=np.zeros((1, 2), int), shape=(1, 1),
                           pitch=np.array([.0005, .0005]), size=np.array([1]), cover=None,
                           residual_multi_island=1)
    np.fill_diagonal(foil[0], True)
    labels = patches(mesh)[0, 0]
    assert len(np.unique(labels[foil[0]])) == 10
    basis, _, _, g = _terminals(labels, .0001, .014)
    np.testing.assert_allclose(basis.sum(axis=2), 1., atol=1e-12)
    assert g.size == 45 and g.min() >= 0. and g.max() < .001
    foil[:] = False
    foil[0, ::2, ::2] = True
    with np.testing.assert_raises_regex(ValueError, f'超过 {MAX_PATCHES} 个'):
        patches(mesh)


def check_island_contacts():
    """A via and a small heater must land exclusively on the left bank."""
    from pcbthermal import copper
    from pcbthermal.model import Problem
    from adaptive.window_solve import prepare

    p = Problem.new(10., 10., 2)
    plane = np.full((200, 200), 255, np.uint8)
    top = plane.copy()
    top[:, 104:106] = 0
    p.imported = copper.imported_from_rasters([top, plane], .05)
    p.add_via(5.10, 5.25, .15)
    d = _base_payload(width=10., height=10., cu=(35, 35), cell=1.)
    d.update(copperOnly=True, sources=[['Q', 1, 5.1, 5.25, .1, .1, 1.]], submodel=dict(smart_mesh=True))
    p.add_heater(1, 1., rect=(5.05, 5.2, 5.15, 5.3), name='Q')
    info = dict(dx_f=.5, dy_f=.5, nx_f=20, ny_f=20,
                cut_edges=dict(left=False, right=False, bottom=False, top=False))
    sub, reason = prepare(p, d, info, p.board, lambda *_: 0, 10000, lambda _: 1)
    assert sub, reason
    net = sub['net']
    cell = net.owner[10, 10]
    u, v = net.islands.avg[cell].indices
    assert sub['native_mesh']['island_via_contacts'] == 1
    np.testing.assert_allclose(sub['Q_unit_board'][[u, v], 0], [1., 0.], atol=1e-12)
    assert net.K[u, cell+len(net.mesh.size)] < -.001 and net.K[v, cell+len(net.mesh.size)] == 0.
    ref = fvm.Network(p, 20, 20, assemble=False)
    np.testing.assert_allclose(net.C.sum(), ref.C.sum(), rtol=1e-8)


def check_q3(reference=False):
    """Public four-layer BLDC board with six 1 W MOSFETs, two inside this window."""
    from verify_board_seams import payload
    d, _ = payload(2.)
    d.update(rasterMM=.1, submodel=dict(smart_mesh=True, window_strategy='fixed',
                                      reuse_cache=False, cpu_solver='direct'))
    def run(pitch):
        return submodel.run_submodel(d, margin_mm=11., fine_cell_mm=pitch, target_names=['Q3'],
                                     bidirectional_power=False)

    result = run(.5)
    mesh = result['perf']['mesh']
    assert mesh['mode'] == 'native' and mesh['multi_island_cells'] == 925, mesh
    assert mesh['island_via_contacts'] > 0 and mesh['reduction_bypassed']
    assert mesh['reference'] == 32522 and mesh['leaves'] == 32522 + mesh['island_nodes']
    assert result['sources'] == ['Q1', 'Q3']
    assert abs(result['energy']['steady']['input_W'] - 2.) < 1e-12
    assert result['steady_energy_balance_W'] < 1e-8
    np.testing.assert_allclose(result['energy']['steady']['cut_W'],
                               result['_local_res']['q_cut_steady']['total_W'], atol=1e-10)
    assert 'seam_temperature' in result['quality']['reasons']
    assert result['quality']['rating'] == 'review'
    print('BLDC Q3', mesh, result['probe_steady_rise_K'], result['quality'], result['energy']['steady'])
    if not reference:
        return

    def values(case):
        net, local = case['_sub_ctx']['net'], case['_local_res']
        state = local['steady_full']
        copper = (net.window_field(state) if hasattr(net, 'mesh') else
                  state[:net.C.size].reshape(net.C.shape)[:4])
        assert case['sources'] == ['Q1', 'Q3'] and case['steady_energy_balance_W'] < 1e-8
        return copper[:, 1:-1, 1:-1].copy(), np.asarray(local['steady_probes']).copy()

    # Keep the physical interior fixed. Otherwise the finer automatic
    # planner may pick a different cut around the components.
    native = values(result)
    del result
    d['submodel']['smart_mesh'] = False
    ctx = submodel._prepare_global_network(d)
    win = submodel._plan(d, ctx, 11., .5, ['Q3'])
    assert (win['nx_f'], win['ny_f'], win['sub_x0'], win['sub_y0']) == (62, 90, 27.5, 21.5)
    with patch.object(submodel, '_prepare_global_network', return_value=ctx):
        ordinary = values(run(.5))
        # Each side still has one prescribed cell, now 0.25 mm wide.
        win.update(dx_f=.25, dy_f=.25, mx=8, my=8, nx_f=122, ny_f=178,
                   sub_x0=27.75, sub_x1=58.25, sub_y0=21.75, sub_y1=66.25, sub_w=30.5, sub_h=44.5)
        with patch.object(submodel, '_plans', return_value=[win]):
            fine, probes = values(run(.25))
    mean = fine.reshape(4, 88, 2, 60, 2).mean(axis=(2, 4))
    for name, (field, measured) in [('uniform', ordinary), ('native', native)]:
        error = abs(field-mean)
        probe = max_delta(probes, measured)
        print('Q3 vs 0.25 mm', name, 'probe K', probe, 'RMS K', float(np.sqrt(np.mean(error**2))),
              'max local K', float(error.max()))
        if name == 'native':
            assert probe <= 1. and np.isfinite(error).all()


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
    parser.add_argument('--q3', action='store_true', help='Also solve the public BLDC window')
    parser.add_argument('--q3-reference', action='store_true', help='Compare Q3 to a 0.25 mm fixed-interior solve')
    parser.add_argument('--worker', choices=['uniform', 'native'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        benchmark_worker(args.worker)
    else:
        for test_case in ('whole', 'cut'):
            check(test_case)
        check_ui()
        check_neck()
        check_gap()
        check_dense_cell()
        check_island_contacts()
        if args.q3 or args.q3_reference:
            check_q3(args.q3_reference)
        if args.benchmark:
            benchmark()
        print('PASS native thermal windows')
