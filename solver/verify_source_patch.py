"""Windows desktop patch gates. --artwork also checks the six real Gerber cuts."""
import argparse
import json
from unittest.mock import patch

import numpy as np

import engine
from adaptive.quadtree import validate_mesh_topology
from adaptive.source_patch import sample, windows
from electrical.coupling import _run_electrical_impl
from pcbthermal.raster_topology import RasterTopology
from verify_submodel import _make_outline_gerber
from verify_v24_accuracy import payload, require
from verify_v24_windows import FIXTURE, NAMES, verify_inputs


def artwork_test():
    d = payload('full', 'smart', None)
    d['rasterMM'] = d['electrical']['pixel_mm'] = .1
    art = {}
    p, _ = engine.board(d, artwork=art)
    parent = RasterTopology(p, art)
    boxes = windows(d['sources'], parent.nx, parent.ny, parent.pitch, 2)
    raw, mask = sample(parent, art, boxes)
    with np.load(FIXTURE, allow_pickle=False) as records:
        verify_inputs(records)
        for name in NAMES:
            x, y = np.rint(records[name+'_box'][:2]*40).astype(int)
            view = raw[:, y:y+240, x:x+240]
            selected = mask[y:y+240, x:x+240]
            expected = records[name+'_raw'][:, ::-1]
            bad = np.count_nonzero(view[:, selected] != expected[:, selected])
            print(name, 'native pixels', selected.sum(), 'of', selected.size, 'different bytes', bad)
            require(not bad and selected.all(), 'Incomplete or inconsistent fine Gerber artwork')
    print('PASS: six original four-layer Gerber windows, including shifted Q6')


def trial(enable=None, dense=False, refuse=False):
    d = payload('full', 'smart', None, tiny=True)
    d['width'] = d['height'] = 20
    d['edge']['text'] = _make_outline_gerber([(0, 0), (20, 0), (20, 20), (0, 20)])
    d['rasterMM'] = d['electrical']['pixel_mm'] = .1
    settings = d['electrical']['adaptive_mesh']
    settings.update(source_edge_detail=True, halo=2)
    if enable is not None:
        settings.update(source_patch_detail=enable, source_patch_dense=dense)
    expected = bool(enable and not refuse)

    class Audit:
        def dc_input(self, data):
            return data

        def before_mesh(self, data, circuit):
            self.initial = circuit.topology.raster_topology.signature

        def prepared(self, ctx, circuit):
            net = ctx['net']
            m = net.mesh
            meta = ctx['info']['adaptive_mesh'].get('source_patch_detail', {})
            require(bool(meta.get('active')) == expected, str(meta))
            if refuse:
                require(meta.get('reason'), 'Unexplained fallback')
            require(self.initial == circuit.topology.raster_topology.signature, 'DC topology replaced')
            validate_mesh_topology(m, full_rectangle=True)
            assert m.residual_multi_island == 0 and abs(m.area.sum()/.0004-1) < 1.e-10
            assert np.all(net.C > 0) and np.max(abs((net.K-net.K.T).data), initial=0.) == 0.
            # The solver constructs K as an anchored positive graph Laplacian.
            # Verify the row sum and the positive quadratic form separately.
            np.testing.assert_allclose(np.asarray(net.K.sum(1)).ravel(), net.g_amb.ravel(), atol=1e-12)
            v = np.random.default_rng(1).normal(size=net.K.shape[0])
            assert v @ (net.K @ v) > 0
            assert abs(net.correction_rhs(v).sum()) < 1e-12
            M = circuit.mapping
            np.testing.assert_allclose(np.asarray(M.sum(0)), 1., atol=1e-12, rtol=0)
            h = np.linspace(0., 1., M.shape[1])/M.shape[1]
            np.testing.assert_allclose((M @ h) @ v, h @ (M.T @ v), atol=1.e-12, rtol=0)
            np.testing.assert_allclose(ctx['Q_unit_board'].sum(0), 1., atol=1e-12, rtol=0)
            if expected:
                assert meta['dense'] == dense and meta['registration']['selected_vias'] == 2
                assert np.isclose(m.pitch[0], .000025) and np.min(m.size)*m.pitch[0] < .0001
                assert m.raster_topology.signature != self.initial
                json.dumps(meta, allow_nan=False)
            self.capacity = net.C.sum()
            self.count = len(m.size)

        def trial(self, ctx, load, result, summary):
            assert summary['resolved'] and result['balance'] <= 1e-6
            self.peak = summary['peak_C']

    audit = Audit()
    if refuse:
        from pcbthermal import memory
        check = memory.check_desktop_budget
        def guard(stage, *args, **kwargs):
            if stage == 'source_patch':
                return False, {}
            return check(stage, *args, **kwargs)
        with patch.object(memory, 'check_desktop_budget', guard):
            _run_electrical_impl(d, _verification=audit)
    else:
        _run_electrical_impl(d, _verification=audit)
    return audit.count, audit.capacity, audit.peak


def rim_at_seam():
    from types import SimpleNamespace
    from adaptive.interfaces import _touches_patch
    from pcbthermal.viawell import RIM_SAMPLES, RimMasks

    via = SimpleNamespace(x=.00345, y=.003, diameter=.0003)
    mask = np.zeros((60, 80), bool)
    mask[:, 40:] = True
    angle = (np.arange(RIM_SAMPLES)+.5)*2*np.pi/RIM_SAMPLES

    def share(scale):
        data = np.full((60*scale, 80*scale), 255, dtype=np.uint8)
        if scale == 4:
            data[:, 161] = 0
        source = SimpleNamespace(pix=.0001/scale, layers=(0,), raster=lambda layer: data)
        return RimMasks(source, .006).rays(0, via, angle).mean()

    assert share(1) == 1. and 0. < share(4) < 1.
    assert _touches_patch(mask, via, .1, 4)
    via.x = .003
    assert not _touches_patch(mask, via, .1, 4)
    print('PASS: via rim crossing the patch seam and remote via exclusion')


def self_test():
    rim_at_seam()
    base = trial()
    for actual in (trial(False), trial(True, refuse=True)):
        np.testing.assert_allclose(actual, base, rtol=1e-12, atol=0)
    normal, dense = trial(True), trial(True, dense=True)
    assert base[0] < normal[0] < dense[0]
    assert abs(normal[1]/dense[1]-1.) <= 1e-10
    print('PASS: disabled and refused equivalence, overlapping sources and two plated holes,')
    print('2:1, capacity, symmetry, anchoring, adjoint power transfer and steady balance')
    print('leaves / J per K / peak C', base, normal, dense)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artwork', action='store_true')
    args = parser.parse_args()
    if args.artwork:
        artwork_test()
    else:
        self_test()
