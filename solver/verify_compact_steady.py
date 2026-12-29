"""Regression for compact, already-mapped quadtree steady networks.

Run python -B solver/verify_compact_steady.py. --benchmark enlarges the
synthetic four-layer raster for the live-array comparison.
"""
import argparse
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import engine
from adaptive.coupled import CoupledNetwork
from adaptive.quadtree import build
from electrical.coupling import probe_solver
from stage_archive import matrix_hash
from thermal_ports import extend
from verify_adaptive import coupled_payload
from verify_enclosure import COPPER, METAL
from verify_stage2a_topology import _raw_problem


def array_bytes(net, extended):
    """Count backing arrays once, including the CSC system used by Picard.

    Exclude the project, raw raster, electrical solver and factor. This is
    retained operator/assembly storage, independent of OS allocator caching.
    """
    seen = set()

    def count(value):
        if isinstance(value, np.ndarray):
            while isinstance(value.base, np.ndarray):
                value = value.base
            if id(value) in seen:
                return 0
            seen.add(id(value))
            return value.nbytes
        if sp.issparse(value):
            return count((value.data, value.indices, value.indptr))
        if isinstance(value, dict):
            return sum(count(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(count(v) for v in value)
        return 0

    return count([vars(net), vars(net.mesh), vars(net.boundary), extended,
                  vars(net.links) if net.links is not None else ()])


def retained(large):
    n = 768 if large else 144
    y, x = np.indices((n, n))
    raw = np.where((x + y//3) % 96 < 21, 255, 0).astype('u1')
    problem = _raw_problem(raw, .025, [raw, raw.T, raw[::-1], raw.T[::-1]])
    mesh = build(problem, .8, 3, 2, allow_coarse_raster=True)
    net = CoupledNetwork(problem, mesh, True, mesh.shape)
    data = dict(sources=[], nonlinear={})
    net.attach_boundary(data, [])
    assert net.hanging.size and net.nl == 7
    state = np.random.default_rng(915).uniform(0., 80., net.C.size)
    rhs = net.correction_rhs(state)
    assert np.any(rhs)
    load = np.empty((net.C.size, 0))
    a = extend(net, data, load, {})[0]
    expected = matrix_hash(a)
    before = array_bytes(net, a)
    del a
    # Failed temporary allocation must leave the original solver functional.
    with patch('adaptive.coupled.np.take', side_effect=MemoryError):
        assert not net.finalize_fixed_steady()
    np.testing.assert_array_equal(net.correction_rhs(state), rhs)
    assert net.finalize_fixed_steady() and net.finalize_fixed_steady()
    b = extend(net, data, load, {})[0]
    assert b is net.K and matrix_hash(b) == expected
    np.testing.assert_array_equal(net.correction_rhs(state), rhs)
    assert net._fixed_faces is None and net.links is net.G is net.start is net.end is None
    assert mesh.raster_topology is not None
    after = array_bytes(net, b)
    assert after < before
    print(f'PASS {net.C.size} nodes, {len(net.hanging)} hanging subfaces, '
          f'retained arrays {before} -> {after} bytes, saved {(before-after)/before:.2%}')


def same_solve(data, archive=False):
    with patch.object(CoupledNetwork, 'finalize_fixed_steady', return_value=False):
        original = engine.run(deepcopy(data))
        fields = engine.LAST_FIELD_BYTES
    with TemporaryDirectory() as folder, patch.dict(os.environ, LOCALAPPDATA=folder):
        if archive:
            data['electrical']['save_stage_data'] = True
        current = engine.run(data)
        if archive:
            record = current['stage_archive']
            assert {'assembly', 'steady', 'results'} <= set(record['stages']), record
            assert (Path(record['path'])/'assembly.npz').exists()
    a, b = original['electrical'], current['electrical']
    assert b['thermal_mesh'] == 'quadtree' and b['adaptive_mesh']['compact_steady']
    assert not a['adaptive_mesh']['compact_steady']
    if 'ampacity' in b:
        assert b['ampacity']['status'] == 'bracketed'
        assert a['ampacity'] == b['ampacity']
        print('PASS identical ampacity trials', len(b['ampacity']['trials']))
        return
    assert b['resolved'] and fields and fields == engine.LAST_FIELD_BYTES
    for key in ('steady', 'aux_steady', 'boundary_flux', 'balance', 'power_W'):
        assert original[key] == current[key], key
    for key in ('peak_C', 'thermal_hotspot', 'drop_mV', 'copper_W', 'projected_W',
                'vias', 'diagnostics', 'fields'):
        assert a[key] == b[key], key
    assert abs(b['projected_W']-b['copper_W']) < 1.e-12
    print('PASS identical', b['adaptive_mesh']['solver'], 'fields, feedback, probes and diagnostics')


def coupled():
    data, cfg = coupled_payload(True, layers=4)
    cfg.update(thermal_mode='smart', maps=True, current_A=2.,
               rects=[dict(cfg['rects'][0], layer=k, h_mm=10.) for k in (1, 4)],
               via_arrays=[dict(nx=1, ny=2, x_mm=10., y_mm=5., w_mm=2., h_mm=4., diameter_mm=.4)])
    cfg['ports'][1]['layer'] = 4
    same_solve(data, archive=True)
    data, cfg = coupled_payload(True)
    data['environment'] = METAL
    cfg.update(thermal_mode='smart', maps=True, current_A=.5)
    cfg['adaptive_mesh']['solver'] = 'cg'
    same_solve(data)
    data, cfg = coupled_payload(True)
    cfg.update(action='ampacity', search=dict(max_A=8., tolerance_A=.25))
    same_solve(data)


def exclusions():
    data, cfg = coupled_payload(True)
    cfg.update(thermal_mode='smart')
    for options in (dict(copperK=dict(COPPER, level=1)), dict(autoNaturalConv=True)):
        out = engine.run(dict(data, nonlinear=dict(enabled=True, **options)))
        assert not out['electrical']['adaptive_mesh']['compact_steady']
    with patch.object(CoupledNetwork, 'finalize_fixed_steady', side_effect=AssertionError):
        assert probe_solver(data)['mesh'] == 'quadtree'
        assert engine.run(dict(data, runMode='pulse'))['electrical']['resolved']
    print('PASS temperature-dependent copper, variable film, probes and pulse exclusions')


def edge_metadata():
    """The candidate may refine a source edge even when the final grid is uniform."""
    from verify_v24_accuracy import payload
    data = payload('full', 'smart', None, tiny=True)
    data['cell'] = .4
    data['sources'][0][3] = 1.1
    cfg = data['electrical']
    cfg['pixel_mm'] = .025
    for halo, mode in ((1, 'quadtree'), (2, 'full_fine')):
        cfg['adaptive_mesh'].update(source_edge_detail=True, halo=halo)
        meta = engine.run(deepcopy(data))['electrical']['adaptive_mesh']
        detail = meta['source_edge_detail']
        assert meta['mode'] == mode and detail['promoted_cells'] > 0
        assert detail['active'] == (mode == 'quadtree')
        assert bool(meta.get('compact_steady')) == detail['active']
        if mode == 'full_fine':
            assert meta['reason'] == 'dense_refinement' and detail['reason']
    print('PASS source edge detail in both active and dense fallback modes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', action='store_true')
    retained(parser.parse_args().benchmark)
    coupled()
    exclusions()
    edge_metadata()
