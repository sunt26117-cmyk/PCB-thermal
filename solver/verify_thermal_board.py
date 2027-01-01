"""Desktop pure-thermal fallback. Optional --board PCB2.zip compares two fresh processes."""
import argparse
from copy import deepcopy
import json
import os
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

if __name__ == '__main__':
    os.environ['PCB_THERMAL_NATIVE_64BIT'] = '1'

import numpy as np
import shapely

import engine
import progress
import submodel
from adaptive import coupled, thermal_board
from pcbthermal import fvm, memory
from verify_enclosure import METAL, PLASTIC
from verify_excellon import mill
from verify_slot_electrical import fixture
from verify_slot_thermal import check_terms


def small():
    d = fixture()
    del d['electrical']
    d.update(runMode='pulse', heat=.05, steps=4, fields=True, auto_hybrid=False,
             environment=dict(METAL, length=20., width=18.),
             sources=[['Q', 1, 2., 2., 1., 1., .05]], probes=[['P', 1, 2., 2., 1., 1.]],
             submodel=dict(enabled=True, smart_mesh=True, window_strategy='fixed', margin_mm=10.,
                           fine_cell_mm=.25, cpu_solver='direct', reuse_cache=False))
    return d


def walls():
    d = small()
    moves = ['G00X4000Y%d\nM15\nG01X6000' % y for y in (2000, 4000, 6000)]
    d['drill']['text'] = mill('\nM17\n'.join(moves), 'Plated', '.800')
    d['files'][1:1] = [dict(name=f'inner{k}.gbr', text=d['files'][0]['text']) for k in (1, 2)]
    d.update(cu=[70, 35, 35, 70], plate=20., gaps=[.1968, .9964, .1968])
    ctx = thermal_board._prepare(d, lambda c: submodel._plan(d, c, 10., .125, None),
                                 dict(strategy='fixed'), submodel.MAX_SUBMODEL_CELLS)
    b = ctx['prob'].board
    net = ctx['net']
    assert isinstance(net, coupled.CoupledNetwork) and len(b.plated_slots) == 3
    opened = sum(shapely.Polygon(s.ring).area for s in b.plated_slots)
    np.testing.assert_allclose(net.mesh.area.sum(), b.width*b.height-opened, rtol=1.e-12)
    # Keep the same holes while removing just the liner.
    unplated = deepcopy(ctx['prob'])
    unplated.board.plated_slots = ()
    reference = coupled.CoupledNetwork(unplated, net.mesh, False, (net.ny, net.nx))
    reference.attach_boundary(d, [])
    cross = 3*b.via_plating*(.004+np.pi*(.0008-b.via_plating))
    g, c = check_terms(net, reference, cross)
    assert len(g) == 3
    print(f'Three plated slots: area removed {opened*1e6:.6g} mm2, G {g} W/K, C {c:.8g} J/K')


def check_routes():
    for env in (dict(mode='bare'), METAL, dict(PLASTIC, specific=1400., conductivity=.2)):
        d = small()
        d.update(environment=dict(env, length=20., width=18.), pause_after_mesh=True, snapshotStep=.005)
        d['nonlinear'].update(tLimitC=25.5, powerModels={'Q': dict(enabled=True, kind='alpha', alpha=.5)})
        published = []
        with progress.mesh_scope(lambda mesh, paused: published.append((mesh, paused))), \
                patch.object(coupled, '_hotspots', side_effect=AssertionError('unexpected DC solve')):
            r = engine.run(d)
        meta = r['adaptive_mesh']
        (live, pause), = published
        assert pause and live['mesh'] == r['refinement_status'] == meta['mode'] == 'quadtree'
        assert live['overlay'] == meta['overlay'] and meta['overlay']['count'] == meta['xy_leaves']
        assert 'electrical' not in r and not r['nonlinearMode']
        assert r['nonlinear_log']['transient']['max_residual_W'] < 1.e-8
        assert r['balance'] < 1.e-8 and r['transient_balance_W'] < 1.e-8
        assert r['verdict'] == 'exceeded'
        np.testing.assert_allclose(r['power_W'], [.05], atol=1.e-12)
        if env['mode'] != 'bare':
            assert r['aux_names'] == ['Air', 'Shell_in', 'Shell_out']
            assert np.all(np.asarray(r['aux'][-1]) > 0.)
        assert r['fields_meta']['nx'] == 40 and engine.LAST_FIELD_BYTES
        reference = engine.run(dict(d, submodel={}, cell=.25, rasterMM=.025,
                                    snapshotStep=None, pause_after_mesh=False))
        np.testing.assert_allclose(r['t'], reference['t'], atol=1.e-14)
        np.testing.assert_allclose(r['z'], reference['z'], atol=.003, rtol=0.)
        print(env['mode'], meta['xy_leaves'], r['peak_ref_C'], r['transient_balance_W'])

    d = small()
    d.update(runMode='steady', fields=False)
    with patch('adaptive.mixed_primary.run', side_effect=ValueError('mixed unavailable')):
        fallback = engine.run(dict(d, hybrid_primary=True))
    assert fallback['mixed_mesh']['reason'] == 'mixed unavailable'
    assert fallback['adaptive_mesh']['mode'] == 'quadtree' and fallback['balance'] < 1.e-8
    assert fallback['aux_names'] == ['Air', 'Shell_in', 'Shell_out']
    with patch.object(coupled, 'prepare', side_effect=MemoryError('test budget')):
        rejected = engine.run(d)
    assert 'test budget' in rejected['window_decision']['reason'] and 'submodel' in rejected
    assert rejected['window_decision']['selected'] == 'window'
    assert not engine.LAST_FIELD_BYTES
    d['submodel'].update(margin_mm=.5)
    published = []
    with progress.mesh_scope(lambda mesh, pause: published.append((mesh, pause))):
        cut = engine.run(dict(d, pause_after_mesh=True))
    assert published[0][0]['mesh'] == 'fallback' and not published[0][1]
    assert cut['window_decision']['pause_unavailable']
    assert cut['window_decision']['selected'] == 'window' and cut['submodel']['window']['cut_edges_count']
    d['submodel'].update(window_strategy='full_board')
    full = engine.run(d)
    assert full['refinement_status'] == 'quadtree' and full['balance'] < 1.e-8
    d['submodel']['multi_window'] = True
    assert engine.run(d)['window_decision']['selected'] == 'window'
    print('Window and memory guards passed')


def ecu_routes():
    from verify_ecu_thermal import checked, housing, payload
    d = small()
    d.update(environment=dict(mode='ecu'), ecu=housing(), thermal_smart_board=True,
             pads=[[1, 2., 2., 1., 1., 2000.]], submodel=dict(enabled=False, fine_cell_mm=.25))
    original = deepcopy(d)
    for mode in ('steady', 'pulse'):
        data = dict(d, runMode=mode, pause_after_mesh=True)
        mesh = []
        with progress.mesh_scope(lambda m, p: mesh.append((m, p))):
            r = checked(data)
        assert len(mesh) == 1 and mesh[0][1] and mesh[0][0]['mesh'] == 'quadtree'
        assert 'submodel' not in r and 'electrical' not in r
        assert r['adaptive_mesh']['ecu_pitch_mm'] == 4. and r['adaptive_mesh']['ecu_nodes'] == 193
        ref = checked(dict(data, thermal_smart_board=False, cell=.25, rasterMM=.025, pause_after_mesh=False))
        assert ref['ecu']['nodes'] == r['ecu']['nodes']
        assert abs(ref['peak_ref_C']-r['peak_ref_C']) < .1
        print('STEP equivalent', mode, r['peak_ref_C'], ref['peak_ref_C'], r['balance'])
    assert original == d
    bad = deepcopy(d)
    bad['ecu']['pitch_mm'] = 0.
    with np.testing.assert_raises(ValueError):
        engine.run(bad)
    with np.testing.assert_raises(ValueError):
        engine.run(dict(d, environment=dict(mode='bare')))
    dense = checked(payload(thermal_smart_board=True))
    assert dense['adaptive_mesh']['mode'] == 'full_fine'
    with patch.object(coupled, 'prepare', side_effect=MemoryError('test budget')):
        board = checked(d)
    assert board['adaptive_mesh']['mode'] == 'full_fine'
    assert 'test budget' in board['window_decision']['reason']
    assert board['adaptive_mesh']['display_pitch_mm'] == [.25, .25]
    assert board['ecu']['nodes'] == 193
    with patch.object(coupled, 'prepare', side_effect=MemoryError('tree budget')), \
            patch.object(fvm, 'Network', side_effect=MemoryError('fine budget')):
        with np.testing.assert_raises_regex(ValueError, 'tree budget.*fine budget'):
            engine.run(d)


def measure(path, strategy):
    from verify_pcb2_large import payload
    d = payload(path, heat_s=.05, cool_s=0., steps=4, mos_W=4.)
    del d['electrical']
    d['sources'] = [row for row in d['sources'] if row[0] in ('Q2', 'Q6')]
    d.update(environment=dict(METAL, length=70., width=90., height=15.), auto_hybrid=False,
             submodel=dict(enabled=True, smart_mesh=True, window_strategy=strategy, margin_mm=15.,
                           fine_cell_mm=.5, cpu_solver='direct', reuse_cache=False))
    with fvm.mkl_threads(4):
        start = perf_counter()
        r = engine.run(d)
        elapsed = perf_counter()-start
    assert r['window_decision']['plated_slots'] == 3
    assert r['aux_names'] == ['Air', 'Shell_in', 'Shell_out']
    assert abs(r['balance']) < 1.e-8 and abs(r['transient_balance_W']) < 1.e-8
    peak = memory.peak_rss_bytes()
    return dict(seconds=elapsed, peak_MiB=peak/2**20 if peak else None, decision=r['window_decision'],
                z=np.asarray(r['z'])[:, 0, :].tolist(), verdict=r['verdict'], peak_C=r['peak_ref_C'],
                balance_W=r['balance'], transient_balance_W=r['transient_balance_W'],
                steady_rise_K=r['steady'][0], solver=fvm.solver_backend_name(), t=r['t'])


def compare(path):
    def run(strategy):
        output = subprocess.check_output([sys.executable, '-B', __file__, '--board', path, '--strategy', strategy],
                                         env=dict(os.environ, PYTHONUTF8='1'), encoding='utf-8')
        return json.loads(output.strip().splitlines()[-1])

    a, b = run('fixed'), run('adaptive')
    assert a['decision']['selected'] == 'window' and b['decision']['selected'] in ('quadtree', 'full_fine')
    np.testing.assert_allclose(a['decision']['window_mm'], [59., 80.])
    np.testing.assert_allclose(a['t'], b['t'], atol=1.e-14, rtol=0.)
    delta = np.max(np.abs(np.asarray(a['z'])-np.asarray(b['z'])), axis=0)
    assert a['verdict'] == b['verdict'] and abs(a['peak_C']-b['peak_C']) < .1 and delta.max() < .1
    print(json.dumps(dict(fixed=a, adaptive=b, max_probe_delta_K=delta.tolist()), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--board')
    parser.add_argument('--strategy', choices=('fixed', 'adaptive'))
    args = parser.parse_args()
    if args.strategy and args.board:
        print(json.dumps(measure(args.board, args.strategy), allow_nan=False))
    elif args.board:
        compare(args.board)
    else:
        walls()
        check_routes()
        ecu_routes()
