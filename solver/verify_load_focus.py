"""End-to-end comparison of load-aware and default thermal grids on two DC nets.

Run with python -B solver/verify_load_focus.py. The Gerbers are rasterized by
the normal import path. No native CPU library or external board is required.
"""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == '__main__':
    # Avoid BLAS thread startup on every small CG dot product.
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

import engine
from adaptive import quadtree
from adaptive.load_focus import (_include_disk_halo, _hot_fraction, _indices, _loaded_core,
                                 focus_ratio, high_loss_targets, plan)
from pcbthermal.model import Problem
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def fixture(focus):
    width, height = 28.8, 14.4
    d = _base_payload(width=width, height=height, cu=(35, 35), cell=2.,
                      run_mode='pulse', heat=.35, cool=0., steps=4)
    rails = [_gerber_rect(.9, y-.9, 9.9, y+.9) for y in (3., 11.4)]
    # Each 0.15 mm slit separates two disconnected islands within a 0.6 mm
    # base cell. Their outer edges also request ordinary level-one splits.
    islands = []
    for x in (13.2, 18., 22.8, 26.4):
        islands.extend([_gerber_rect(x-1.05, 1.05, x+.15, 13.35),
                        _gerber_rect(x+.3, 1.05, x+1.35, 13.35)])
    # Q1 lies on the main rail. Q2 and Far are both outside the 4.8 mm
    # power buffer, on the conducting backplane below two different slits.
    pads = [['P1', 1, 4.8, 3., 1.2, 1.2], ['P2', 2, 18., 10.8, 1.2, 1.2]]
    d.update(fields=False, rasterMM=.15,
             edge=dict(name='board.gko', text=_make_outline_gerber(
                 [(0, 0), (width, 0), (width, height), (0, height)])),
             files=[dict(name='top.gtl', text=_wrap_gerber(rails + islands)),
                    dict(name='bottom.gbl', text=_wrap_gerber([_gerber_rect(0, 0, width, height)]))],
             sources=[[f'Q{i}', *pad[1:], watts] for i, (pad, watts) in
                      enumerate(zip(pads, (.04, .07)), 1)],
             probes=pads + [['Far', 2, 22.95, 6.6, .6, .6]],
             packages={'Q1': [[.7, .005], [1.8, .01]], 'Q2': [[1.2, .006], [1., .015]]})

    def ports(y):
        return [dict(layer=1, x_mm=x, y_mm=y, w_mm=.6, h_mm=1.2) for x in (1.5, 9.3)]

    d['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode='smart', transient_backend='cpu',
        pixel_mm=.15, cell_mm=.3, alpha_per_K=.00393, maps=False,
        current_A=4., ports=ports(3.),
        additional_networks=[dict(name='Aux', current_A=1.5, ports=ports(11.4))],
        adaptive_mesh=dict(enabled=True, max_level=1, max_extra_level=2,
                           solver='cg', load_focus=focus))
    return d


def balanced_fixture(enabled):
    """Registered 5:2 copper raster with a narrow slit, via, and plated slot."""
    from verify_excellon import mill
    d = _base_payload(width=16., height=10., cu=[35, 35], cell=1.,
                      run_mode='pulse', steps=4, heat=.01, cool=.01)
    # Two island centres and an intervening void in a 0.25 mm cell.
    top = [_gerber_rect(.5, 2.4, 4.5, 3.6), _gerber_rect(5.3, 1., 6.3, 9.),
           _gerber_rect(6.4, 1., 6.8, 9.), _gerber_rect(8., 1., 13., 9.)]
    outline = [(0, .5), (.5, 0), (15.5, 0), (16, .5), (16, 9.5), (15.5, 10), (.5, 10), (0, 9.5)]
    d.update(fields=False, rasterMM=.1,
             edge=dict(name='board.gko', text=_make_outline_gerber(outline)),
             files=[dict(name='top.gtl', text=_wrap_gerber(top)),
                    dict(name='bottom.gbl', text=_wrap_gerber([_gerber_rect(0., 0., 16., 10.)]))],
             sources=[['Q', 1, 2.5, 3., 1., 1., .1]], probes=[['P', 1, 2.5, 3., 1., 1.]],
             drill=dict(name='mill.ncd', text=mill('G00X9500Y5000\nM15\nG01X10500', 'Plated', '.800')),
             pth=True, vias=[[11.5, 2.5, .3]])
    d['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode='smart', transient_backend='cpu',
        pixel_mm=.1, cell_mm=.2, alpha_per_K=.00393, maps=False, current_A=4., auto_time_step=True,
        ports=[dict(layer=1, x_mm=x, y_mm=3., w_mm=.4, h_mm=.8) for x in (1., 4.)],
        adaptive_mesh=dict(max_level=2, max_extra_level=2, halo=2, solver='cg',
                           load_focus=True, balanced_focus=enabled))
    return d


def test_focus_ratio():
    from electrical.coupling import probe_solver
    assert 1.2/4/.1 < 3. and focus_ratio(1.2/4, .1) == 3.
    for edge in (2.5, 3., 4.01):
        assert focus_ratio(edge, 1.) == edge
        for delta in (-np.spacing(edge), np.spacing(edge)):
            assert focus_ratio(edge+4*delta, 1.) == edge
            assert focus_ratio(edge+5*delta, 1.) == edge+5*delta

    d = balanced_fixture(False)
    default = probe_solver(d)['load_focus']
    assert not default['active'] and '边长比' in default['reason'] and '2.5' in default['reason']

    # The 0.1 mm copper gap lies inside one nominal 0.3 mm cell. At
    # exactly 3:1, even the opt-in flag must keep the ordinary slot guard.
    d['cell'] = 1.2
    d['files'][0]['text'] = _wrap_gerber([_gerber_rect(.5, 2.4, 4.5, 3.6),
                                         _gerber_rect(6., 1., 6.4, 9.), _gerber_rect(6.5, 1., 9.6, 9.)])
    cfg = d['electrical']['adaptive_mesh']
    cfg['balanced_focus'] = True
    slotted = probe_solver(d)['load_focus']
    assert not slotted['active'] and '开槽板' in slotted['reason']
    d.pop('drill')
    d['edge']['text'] = _make_outline_gerber([(0, 0), (16, 0), (16, 10), (0, 10)])
    first = probe_solver(d)
    assert first['mesh'] == 'quadtree' and first['load_focus']['active']
    assert first['load_focus']['relaxed_level_2'] > 0 and first['load_focus']['relaxed_level_0'] == 0
    cfg['balanced_focus'] = False
    second = probe_solver(d)
    assert first['load_focus'] == second['load_focus'] and first['overlay'] == second['overlay']
    d['cell'] = 1.1999
    below = probe_solver(d)
    assert not below['load_focus']['active'] and '边长比' in below['load_focus']['reason']
    assert below['nodes'] > second['nodes']

    # The actual fitted Y pitch is 10/34 mm. Require every positive-area
    # intersection, including partial pixels, using integer endpoint math.
    for count in (34, 68):
        rows = _indices(np.arange(count), count, 10., 0., .1, 100)
        for i, row in enumerate(rows):
            assert set(row) == set(range(i*100//count, ((i+1)*100+count-1)//count))


def test_balanced_protection():
    # A 0.5 mm parent occupies raw pixels 50:55 in each axis, plus a
    # two-pixel material halo. A blocked edge can have one endpoint outside.
    raw = np.full((2, 100, 100), 255, np.uint8)
    labels = np.ones_like(raw, dtype=np.int32)
    cut = np.zeros_like(raw, dtype=bool)
    rt = SimpleNamespace(width=10., height=10., pitch=.1, y_origin=0., nx=100, ny=100,
                         layers=2, raw=raw, foil=labels > 0, labels=labels, cut_pixels=cut,
                         unresolved_mask=cut.copy(), blocked_x=cut[:, :, 1:].copy(),
                         blocked_y=cut[:, 1:, :].copy())
    c = SimpleNamespace(mask=cut.copy(), topology=SimpleNamespace(raster_topology=rt))
    c.mask[0, 1, 1] = True
    problem = Problem.new(10, 10, 2)
    target = np.zeros((40, 40), np.uint8)
    target[2, 2] = 2

    def permitted(level=2, enabled=True):
        result = plan(rt, target, problem, .25, c, (), (), {}, (), {}, level, balanced=enabled)
        return result[10, 10]

    assert permitted()
    for array, y, x, value in ((raw, 50, 48, 254), (labels, 50, 51, 2),
                               (rt.blocked_x, 50, 47, True), (rt.blocked_y, 56, 51, True),
                               (cut, 54, 54, True), (rt.unresolved_mask, 54, 50, True),
                               (c.mask, 50, 45, True)):
        old = array[1, y, x]
        array[1, y, x] = value
        assert not permitted()
        array[1, y, x] = old
    with np.testing.assert_raises(ValueError):
        permitted(enabled=False)
    with np.testing.assert_raises(ValueError):
        permitted(level=1)
    # This candidate is 3.5 mm from a 0.5 x 3.5 mm heater, clear of
    # the power-based halo even at full drive. A cold pad still needs its
    # complete long-side halo in the transverse direction, including ties.
    for rect, outside in (((1., 2., 1.5, 5.5), (10, 11)), ((2., 1., 5.5, 1.5), (11, 10))):
        p = Problem.new(10, 10, 2)
        p.add_heater(layer=1, power=1., rect=rect)
        status = {}
        result = plan(rt, target, p, .25, c, (), (), status, (), {}, 2, balanced=True)
        assert not result[10, 10] and result[outside] and status['source_guard'] == 'long_side'
    rt.y_origin = -.05
    with np.testing.assert_raises(ValueError):
        permitted()
    rt.y_origin = 0.
    c.topology.raster_topology = None
    with np.testing.assert_raises(ValueError):
        permitted()


def test_balanced_fallback():
    from electrical.coupling import probe_solver
    d = balanced_fixture(True)
    cfg = d['electrical']['adaptive_mesh']
    cfg['load_focus'] = False
    plain = probe_solver(d)
    cfg['load_focus'] = True
    with patch.object(quadtree, 'validate_mesh_topology', side_effect=ValueError('injected')):
        refused = probe_solver(d)
    assert not refused['load_focus']['active'] and refused['load_focus']['reason'] == 'injected'
    assert refused['overlay'] == plain['overlay'] and refused['nnz'] == plain['nnz']
    cfg['halo'] = 1
    refused = probe_solver(d)['load_focus']
    assert not refused['active'] and 'Halo' in refused['reason']
    legacy = fixture(True)
    original = probe_solver(legacy)
    legacy['electrical']['adaptive_mesh']['balanced_focus'] = True
    repeated = probe_solver(legacy)
    assert repeated['load_focus'] == original['load_focus'] and repeated['overlay'] == original['overlay']


def test_balanced_focus():
    from electrical.dc import Circuit
    from scipy.sparse import csr_matrix
    inspected = []
    original = Circuit.map_to_heat

    def capture(circuit, net):
        original(circuit, net)
        inspected.append((net.mesh, net.C.copy(), net.links.copper_width, circuit.mapping))

    with patch.object(Circuit, 'map_to_heat', capture):
        left, right = [engine.run(balanced_fixture(enabled)) for enabled in (False, True)]
    from verify_pcb2_focus import preflight
    audit, assigned, clearance = preflight(balanced_fixture(True), include_clearance=True)
    assert audit['protected_merges'] == 0 and audit['partial_faces'] > 0
    assert audit['minimum_merged_source_gap_mm'] == clearance[np.bincount(assigned) == 4].min() > 2.
    a, b = left['electrical'], right['electrical']
    assert not a['adaptive_mesh']['load_focus']['active']
    status = b['adaptive_mesh']['load_focus']
    assert status['active'] and status['method'] == 'balanced_siblings', status
    assert status['plated_slots'] == status['vias'] == status['networks'] == 1
    assert status['protected_pixels'] >= status['network_pixels'] >= status['power_pixels'] > 0
    (old, ca, wa, ma), (new, cb, wb, mb) = inspected
    assert (status['before_leaves'], status['after_leaves']) == (len(old.size), len(new.size))
    assert len(old.size) - len(new.size) == 3*status['relaxed_level_0'] > 0
    assert new.residual_multi_island == 0 and quadtree.validate_mesh_topology(new)
    # Reconstruct the exact contraction independently on the common XY grid.
    owner = np.full(new.shape, -1, np.intp)
    for index, ((x, y), size) in enumerate(zip(new.origin, new.size)):
        owner[y:y+size, x:x+size] = index
    parent = owner[old.origin[:, 1], old.origin[:, 0]]
    np.testing.assert_array_equal(assigned, parent)
    changed = new.size[parent] != old.size
    assert (parent >= 0).all() and np.all(old.size[changed] == old.base_size)
    assert np.all(new.size[parent[changed]] == 2*old.base_size)
    np.testing.assert_array_equal(new.cover[parent], old.cover)
    np.testing.assert_array_equal(new.edge_length[parent], old.edge_length)
    # Preserve the same copper crossing width at every shared face on every
    # layer. Contracting pairs of open half-faces must never bridge a slit.
    n = len(new.size)

    def widths(mesh, ids, rows):
        a, b, _ = mesh.faces.T
        a, b = ids[a], ids[b]
        used = a != b
        for w in rows:
            yield csr_matrix((w[used], (np.minimum(a, b)[used], np.maximum(a, b)[used])), shape=(n, n))

    for u, v in zip(widths(old, parent, wa), widths(new, np.arange(n), wb), strict=True):
        assert abs(u-v).max() < 1.e-14
    for c, d in zip(ca, cb, strict=True):
        np.testing.assert_allclose(np.bincount(parent, c), d, atol=1.e-16, rtol=1.e-12)
    # Every column of the electrical projection retains its support and weight.
    row = (np.arange(len(ca))[:, None]*n + parent).ravel()
    reindex = csr_matrix((np.ones(len(row)), (row, np.arange(len(row)))), shape=(cb.size, ca.size))
    assert abs(reindex @ ma - mb).max() < 1.e-12
    assert a['resolved'] and b['resolved'] and a['exceeded'] == b['exceeded']
    assert abs(right['transient_balance_W']) < 1.e-8
    np.testing.assert_allclose(a['peak_C'], b['peak_C'], rtol=0, atol=.01)
    np.testing.assert_allclose(a['max_drop_mV'], b['max_drop_mV'], rtol=.001)
    print('PASS post-balance groups, copper widths, slot edge, heat capacity and projection', status)


def test_position_groups():
    from verify_pcb2_focus import _position_groups
    # Four non-contiguous original leaves share parent 1. Two over-limit
    # rows at the same XY position count as a single affected location.
    parent = np.array([1, 0, 1, 1, 1])
    full = np.array([[0., 10., 1., 2., 3.], [2., 3., 1., 1., 1.]])
    focused = np.array([[10.125, 1.], [3., 1.25]])
    groups = _position_groups(full, focused, parent, np.array([0., 4.25]))
    assert (groups['merged_max_K'], groups['unmerged_max_K']) == (2., .125)
    assert (groups['parent_mean_max_K'], groups['original_span_max_K']) == (.5, 3.)
    assert groups['worst_layer'] == 1 and groups['worst_merged'] and groups['worst_source_gap_mm'] == 4.25
    counts = {entry['threshold_K']: entry for entry in groups['above']}
    assert counts[.5] == dict(threshold_K=.5, thermal_rows=4, xy_leaves=3, merged_xy_leaves=3,
                              merged_groups=1, merged_source_gap_mm=[4.25, 4.25])
    assert counts[2.]['thermal_rows'] == 0 and counts[1.]['thermal_rows'] == 1


def run(focus):
    d = fixture(focus)
    r = engine.run(d)
    e = r['electrical']
    meta = e['adaptive_mesh']
    plan = meta.get('load_focus', {})
    nodes = e['performance']['thermal_nodes']
    nets = e['networks']
    print(json.dumps(dict(
        focus=focus, plan=plan, board_nodes=nodes, engine_s=e['performance']['total_s'],
        port_cells={p['name']: p['cells'] for p in r['ports']},
        current_A=[n['current_A'] for n in nets], copper_W=[n['copper_W'] for n in nets],
        drop_mV=[n['max_drop_mV'] for n in nets], peak_C=e['peak_C'],
        pad_and_far_end_K=r['z'][-1][0], junction_end_K=r['aux'][-1][0],
        steady_probe_K=r['steady'][0], transient_balance_W=r['transient_balance_W']),
        allow_nan=False), flush=True)
    assert e['thermal_mesh'] == 'quadtree' and meta['solver'] == 'cg'
    assert 0 < nodes < 50_000 and meta['candidate_nodes'] == nodes
    assert plan.get('active', False) is focus, plan
    if focus:
        assert (plan['networks'], plan['sources'], plan['probes']) == (2, 2, 3)
        assert plan['relaxed_level_1'] > 0 and plan['relaxed_level_2'] > 0
    np.testing.assert_allclose(meta['minimum_pitch_mm'], [.15, .15], atol=1e-12, rtol=0)
    assert e['resolved'] and not e['exceeded'] and e['first_exceeded'] is None
    assert abs(e['sample_s'] - d['heat']) < 1e-12
    assert abs(r['transient_balance_W']) < 1e-8
    assert e['kcl_error_A'] < 1e-7 and e['power_error_W'] < 1e-9
    assert [n['current_A'] for n in nets] == [4., 1.5]
    for n in nets:
        amps = n['current_A']
        np.testing.assert_allclose([p['current_A'] for p in n['ports']], [amps, -amps],
                                   atol=1e-7, rtol=0)
        assert n['copper_W'] > 0 and n['max_drop_mV'] > 0
        np.testing.assert_allclose(n['projected_W'], n['copper_W'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(sum(n['copper_W'] for n in nets), e['projected_W'],
                               atol=1e-12, rtol=0)
    assert r['aux_names'] == ['Tj_Q1', 'Tj_Q2']
    # Each two-stage Cauer device has its own dissipated power and pad.
    tj_minus_pad = np.subtract(r['aux_steady'][0], r['steady'][0][:2])
    np.testing.assert_allclose(tj_minus_pad, [.04 * 2.5, .07 * 2.2], atol=1e-4, rtol=0)
    assert r['z'][-1][0][2] > .001  # A measurable remote response during the pulse.
    return r


def test_projection_buffers():
    from scipy.ndimage import distance_transform_edt
    # Cut through the middle of the first strip boundary, including the first
    # and last columns. Protecting any extra points would alter the mesh.
    seeds = np.zeros((1050, 1000), bool)
    seeds[[0, 997, 1000, 1003, 1049], [999, 42, 1, 450, 0]] = True
    blocked = np.zeros_like(seeds)
    radius = 32 + np.sqrt(2.)
    _include_disk_halo(blocked, seeds, radius)
    np.testing.assert_array_equal(blocked, distance_transform_edt(~seeds) <= radius)
    rng = np.random.default_rng(127)
    mask = rng.random((4, 71, 111)) < .4
    mask[1] = False
    member = SimpleNamespace(mask=mask, pixel_node=rng.integers(0, 120, mask.sum()))
    density = rng.random(120)
    high = np.zeros(mask.shape[1:], bool)
    _hot_fraction(member, density, high)
    ref = np.zeros(mask.shape)
    ref[mask] = density[member.pixel_node]
    ref = ref.sum(axis=0)
    np.testing.assert_array_equal(high, ref >= np.quantile(ref[ref > 0], .9))


def test_load_ranking():
    # Two nets at the same XY but on opposite faces. At 2 A the first
    # net contributes 8 W/mm², below 10 on its own and above it with 3 added.
    mask = np.zeros((2, 1, 10), bool)
    mask[0, 0, :] = mask[1, 0, -1] = True
    top, bottom = mask.copy(), mask.copy()
    top[1] = bottom[0] = False
    a = SimpleNamespace(mask=top, pixel_node=np.arange(10), cfg=dict(current_A=2.))
    b = SimpleNamespace(mask=bottom, pixel_node=np.array([0]), cfg=dict(current_A=1.))
    power = [(a, np.array([2.5]*9 + [2.])), (b, np.array([3.]))]
    selected = mask.any(0)
    status = {}
    core = _loaded_core(power, selected, status)
    np.testing.assert_array_equal(core, bottom.any(0))
    np.testing.assert_allclose(status['loss_p90_W_mm2'], 10.1)
    del b.cfg['current_A']
    status = {}
    np.testing.assert_array_equal(_loaded_core(power, selected, status), selected)
    assert status['loss_ranking'] == 'all_selected' and status['loss_warning']


def test_swap_loads():
    from electrical.coupling import probe_solver
    from verify_focus_limits import decode

    # Remove device and probe halos so the two identical rails differ
    # only in current. Compare the XY meshes from the full coupled solve.
    def project(lower, upper):
        d = fixture(True)
        d.update(sources=[], probes=[], packages={})
        cfg = d['electrical']
        cfg['adaptive_mesh']['protect_high_loss'] = True
        cfg['current_A'] = lower
        cfg['additional_networks'][0]['current_A'] = upper
        return d

    def half_counts(mesh):
        # Overlay units are 0.15 mm, and the board is 14.4 mm tall.
        return np.bincount(decode(mesh['overlay'])[:, 1] // 48)

    meshes = []
    for currents in ([4., 1.5], [1.5, 4.]):
        mesh = engine.run(project(*currents))['electrical']['adaptive_mesh']
        report = mesh['load_focus']
        assert report['active'] and report['loss_ranking'] == 'board_p90'
        assert report['peak_currents_A'] == currents
        meshes.append(mesh)
    first, second = meshes
    assert first['protect_high_loss']['active']
    assert first['protect_high_loss'] == second['protect_high_loss']
    counts = [half_counts(mesh) for mesh in meshes]
    assert counts[0][0] > counts[1][0] and counts[0][1] < counts[1][1]

    delayed = project(4., 8.)
    delayed['electrical']['additional_networks'][0]['current_profile'] = [
        dict(time_s=0., scale=0.), dict(time_s=.1, scale=1.5/8.)]
    preview = probe_solver(delayed)
    assert preview['load_focus'] == first['load_focus'] and preview['overlay'] == first['overlay']

    # With a central feed, the right-hand outlet is nearest the first slit.
    # More current in that branch keeps more of the slit halo at full detail.
    split = []
    for right in (.1, .9):
        d = project(4., 1.5)
        cfg = d['electrical']
        a, b = cfg['ports']
        cfg.update(return_mode='split', ports=[dict(a, x_mm=5.1), dict(a, share=1.-right),
                                               dict(b, share=right)])
        split.append(half_counts(probe_solver(d)))
    assert split[1][0] > split[0][0] and split[1][1] == split[0][1]

    # Hold both rail currents and pad footprints fixed, moving the stronger
    # heat load between two otherwise equivalent contacts on the backplane.
    pads = []
    for watts in ((.4, .04), (.04, .4)):
        d = project(4., 4.)
        d['sources'] = [[f'Q{i}', 2, 18., y, 1.2, 1.2, w]
                        for i, (y, w) in enumerate(zip((3., 11.4), watts), 1)]
        pads.append(half_counts(probe_solver(d)))
    assert pads[0][0] > pads[1][0] and pads[0][1] < pads[1][1]
    print('PASS swapped loads, return shares, independent protection and delayed pulse', counts, split, pads)


def test_high_loss_projection():
    # 0.24 mm fitted vertical pitch, fractional bottom row, 0.25 mm
    # horizontal pitch. The first hot pixel straddles four base cells.
    raw = np.zeros((2, 10, 10), bool)
    rt = SimpleNamespace(width=1., height=.96, pitch=.1, y_origin=-.04, nx=10, ny=10, foil=raw)
    board = SimpleNamespace(width=.001, height=.00096)

    def member(mask):
        return SimpleNamespace(topology=SimpleNamespace(raster_topology=rt), mask=mask,
                               pixel_node=np.arange(mask.sum()))

    first = raw.copy()
    first[0, 0, :9] = True
    first[:, 2, 2] = True
    second = raw.copy()
    second[1, 7, 5] = True
    raw[:] = first | second
    # Only the sum across layers ranks (2,2) above the nine other
    # positive pixels. The weak second network gets its own quantile.
    power = [(member(first), np.array([10.]*9 + [6., 5.])), (member(second), np.array([.001]))]
    status = {}
    marked = high_loss_targets(rt, board, (4, 4), power, status)
    # The second pixel starts exactly at x=.5. It must not mark column 1.
    expected = np.zeros_like(marked)
    expected[:3, :3] = expected[1:, 1:] = True
    np.testing.assert_array_equal(marked, expected)
    assert status == dict(networks=2, power_pixels=2, base_cells=6,
                          protected_cells=14, quantile=.9, halo=1)
    with np.testing.assert_raises_regex(ValueError, '正的冷态铜耗'):
        high_loss_targets(rt, board, (4, 4), [(member(second), np.zeros(1))], {})
    power[1][0].topology.raster_topology = SimpleNamespace(**vars(rt))
    with np.testing.assert_raises_regex(ValueError, '共用'):
        high_loss_targets(rt, board, (4, 4), power, {})


def test_high_loss_mesh():
    from adaptive import coupled
    from electrical.coupling import probe_solver
    from pcbthermal import memory

    # A uniform rail has no conventional hotspot seeds. Its P90 intersects
    # otherwise unrefined interiors even when load_focus is disabled.
    width, height = 12., 6.
    d = _base_payload(width=width, height=height, cu=[35, 35], cell=1.,
                      run_mode='pulse', steps=4, heat=.01, cool=0.)
    d.update(fields=False, rasterMM=.1,
             edge=dict(name='board.gko', text=_make_outline_gerber(
                 [(0., 0.), (width, 0.), (width, height), (0., height)])),
             files=[dict(name='top.gtl', text=_wrap_gerber([_gerber_rect(0., 1., width, 5.)])),
                    dict(name='bottom.gbl', text=_wrap_gerber([_gerber_rect(0., 0., width, height)]))])
    cfg = dict(max_level=2, max_extra_level=2, halo=2, solver='cg', load_focus=False)
    d['electrical'] = dict(enabled=True, action='coupled', thermal_mode='smart', transient_backend='cpu',
                           pixel_mm=.1, cell_mm=.2, maps=False, current_A=4., adaptive_mesh=cfg,
                           ports=[dict(layer=1, x_mm=x, y_mm=3., w_mm=.4, h_mm=4.) for x in (.5, 11.5)])
    captured = []

    def capture(*args, **kwargs):
        mesh = quadtree.build(*args, **kwargs)
        captured.append((args, kwargs, mesh))
        return mesh

    with patch.object(coupled, 'build', capture):
        plain = probe_solver(d)
        cfg['protect_high_loss'] = True
        guarded = probe_solver(d)
        d['electrical']['transient_backend'] = 'auto'
        auto = probe_solver(d)
    assert auto['overlay'] == plain['overlay'] and plain['cold_loss_W'] == guarded['cold_loss_W']
    assert all('protect_high_loss' not in captured[i][1] for i in (0, 2))
    args, kwargs, after = captured[1]
    before = captured[0][2]
    power, report = kwargs['protect_high_loss']
    assert report['active'] and not len(args[4]) and not kwargs['load_focus']
    assert len(after.size) > len(before.size)
    # Verify positive-area overlap on the 5:2 grid independently in
    # 0.05 mm integer units, for both base-only and locally finer trees.
    high = np.zeros((60, 120), bool)
    _hot_fraction(*power[0], high)
    touched = high.repeat(2, 0).repeat(2, 1).reshape(24, 5, 48, 5).any((1, 3))
    assert report['base_cells'] == int(touched.sum()) > 0
    from scipy.ndimage import binary_dilation
    marked = binary_dilation(touched, np.ones((3, 3), bool))

    def verify(mesh):
        assert quadtree.validate_mesh_topology(mesh)
        x, y = mesh.origin.T//mesh.base_size
        n = mesh.size//mesh.base_size
        for size in np.unique(n[n > 1]):
            rows = y[n == size, None, None] + np.arange(size)[:, None]
            cols = x[n == size, None, None] + np.arange(size)
            assert not marked[rows, cols].any()

    verify(after)

    def rebuild(**options):
        state = {}
        mesh = quadtree.build(*args, **(kwargs | dict(protect_high_loss=(power, state)) | options))
        return mesh, state

    # A rejected load-focus plan must not suppress the independent guard.
    focus = {}
    separate, report2 = rebuild(load_focus=(power[0][0], focus, power, d))
    assert focus['active'] is False and report2 == report
    np.testing.assert_array_equal(separate.origin, after.origin)
    np.testing.assert_array_equal(separate.size, after.size)

    local = dict(via_targets=((.006, .003, .0001),))
    original = quadtree.build(*args, **(kwargs | local | dict(protect_high_loss=None)))
    detailed, status = rebuild(**local)
    assert detailed.extra_level == 2 and status['active']
    verify(detailed)
    for name in ('origin', 'size'):
        a, b = [getattr(m, name)[m.size < m.base_size] for m in (original, detailed)]
        assert len(a) > 0
        np.testing.assert_array_equal(a, b)

    def check_retry(mesh, status):
        assert not status['active'] and '内存预算' in status['reason']
        for name in ('origin', 'size', 'faces', 'copper'):
            np.testing.assert_array_equal(getattr(mesh, name), getattr(before, name))

    check_retry(*rebuild(max_leaves=len(before.size)))
    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})):
        check_retry(*rebuild())
    print('PASS independent high-loss protection', report, 'leaves', len(before.size), len(after.size))


def test_steady_focus():
    def steady(enabled):
        return dict(fixture(enabled), runMode='steady')
    a, b = [engine.run(steady(enabled)) for enabled in (False, True)]
    plain, focused = a['electrical'], b['electrical']
    assert focused['adaptive_mesh']['load_focus']['active']
    nodes = [e['performance']['thermal_nodes'] for e in (plain, focused)]
    assert nodes[1] < nodes[0] and focused['resolved']
    np.testing.assert_allclose(b['steady'], a['steady'], atol=.01, rtol=0)
    np.testing.assert_allclose(focused['peak_C'], plain['peak_C'], atol=.01, rtol=0)
    np.testing.assert_allclose(focused['max_drop_mV'], plain['max_drop_mV'], rtol=.001)
    for net in focused['networks']:
        np.testing.assert_allclose(net['projected_W'], net['copper_W'], atol=1e-12, rtol=0)
    # The opt-in mesh must never decide a marginal temperature limit.
    marginal = steady(True)
    marginal['electrical']['rise_limit_K'] = focused['peak_C'] - marginal['ambient'] + .1
    checked = engine.run(marginal)['electrical']
    review = checked['adaptive_mesh']['load_focus']
    assert not review['active'] and review['review_s'] > 0
    np.testing.assert_allclose(checked['peak_C'], plain['peak_C'], atol=1e-8, rtol=0)
    print('PASS steady focus + limit review', nodes, 'peak difference K', abs(plain['peak_C']-focused['peak_C']))


def test_steady_fallback():
    from electrical.coupling import probe_solver
    from pcbthermal import memory
    request = dict(fixture(False), runMode='steady')
    options = request['electrical']['adaptive_mesh']
    options['source_edge_detail'] = True
    plain = probe_solver(request)
    options['load_focus'] = True
    original = memory.check_desktop_budget
    for failed in ('load_focus', 'load_focus_topology'):
        def guard(stage, required, **kwargs):
            return (False, {}) if stage == failed else original(stage, required, **kwargs)
        with patch.object(memory, 'check_desktop_budget', guard):
            retry = probe_solver(request)
        assert not retry['load_focus']['active'] and retry['load_focus']['reason']
        assert retry['overlay'] == plain['overlay'] and retry['nodes'] == plain['nodes']
    print('PASS steady fallback retains source-edge mesh', plain['nodes'])


def test_uniform_relaxation():
    # Each target starts at the same physical corner at all three levels.
    # Use layer two for the adversarial pixels: every layer must pass.
    n = 96
    raw = np.zeros((2, n, n), np.uint8)
    labels = np.zeros_like(raw, dtype=np.int32)
    cut = np.zeros_like(raw, dtype=bool)
    cases = ('bare', 'copper', 'straight edge', 'gray', 'two islands', 'removed copper', 'blocked')
    starts = np.arange(2, 2 + len(cases)) * 8
    for name, x in zip(cases, starts):
        block = np.s_[1, 32:40, x:x+8]
        if name == 'bare':
            continue
        raw[block] = 255
        labels[block] = 1
        if name == 'straight edge':
            raw[1, 32:40, x] = 0
            labels[1, 32:40, x] = 0
        elif name == 'gray':
            raw[block] = 254
        elif name == 'two islands':
            labels[1, 32, x] = 2
        elif name == 'removed copper':
            labels[block] = 0
        elif name == 'blocked':
            cut[1, 32, x] = True
    raw[0] = 255
    labels[0] = 3
    rt = SimpleNamespace(width=n, height=n, pitch=1., y_origin=0., nx=n, ny=n,
                         layers=2, raw=raw, foil=labels > 0, labels=labels, cut_pixels=cut,
                         unresolved_mask=np.zeros_like(cut), blocked_x=np.zeros_like(cut[:, :, 1:]),
                         blocked_y=np.zeros_like(cut[:, 1:, :]))
    circuit = SimpleNamespace(mask=np.zeros_like(cut), topology=SimpleNamespace(raster_topology=rt))
    circuit.mask[0, 0, 0] = True
    problem = Problem.new(n, n, 2)
    for level in (0, 1, 2):
        targets = np.zeros((n//4, n//4), dtype=np.uint8)
        targets[2, 2] = 2
        targets[8, starts//4] = level
        result = plan(rt, targets, problem, 4., circuit, (), (), {}, (), {}, 1)
        relaxed, retained = (-2, -1) if level == 0 else (level - 1, level)
        for name, x in zip(cases, starts):
            expected = relaxed if name in ('bare', 'copper') else retained
            assert result[16, x//2] == expected, (level, name, result[16, x//2])

    # One protected base cell takes precedence over all four proposed
    # quadrant relaxations. The independent uniform bank is still coarsened.
    protect = np.zeros_like(targets, dtype=bool)
    protect[8, starts[0]//4] = True
    status = {}
    result = plan(rt, targets, problem, 4., circuit, (), (), status, (), {}, 1,
                  keep_native=protect)
    assert status['active']
    assert np.all(result[16:18, starts[0]//2:starts[0]//2+2] == 2)
    assert result[16, starts[1]//2] == 1

    cut[:] = True
    status = {}
    member = SimpleNamespace(mask=circuit.mask, pixel_node=np.array([0]))
    result = plan(rt, targets, problem, 4., circuit, (), (), status,
                  [(member, np.array([0.]))], {}, 1)
    assert result is None and status['active'] is False and status['reason']
    assert [status[f'relaxed_level_{level}'] for level in (0, 1, 2)] == [0, 0, 0]
    assert status['networks'] == 1 and status['network_halo_mm'] == 8.


def test_rectangular_topology():
    """Check both validators against a non-square grid with hanging edges."""
    def make(shape, cells):
        a = np.asarray(cells, dtype=np.intp)
        faces = np.asarray(list(quadtree._neighbors(cells, 4)), dtype=np.intp).reshape(-1, 3)
        return SimpleNamespace(shape=shape, root_size=4, origin=a[:, :2], size=a[:, 2],
                               faces=faces, face_aperture=None, omitted_faces=None)

    cells = [(0, 0, 2), (2, 0, 2), (4, 0, 1), (4, 1, 1)] + [(x, 2, 1) for x in range(5)]
    grid = make((3, 5), cells)
    check = quadtree.validate_mesh_topology
    assert check(grid)

    def reject(mesh, **changes):
        bad = SimpleNamespace(**(vars(mesh) | changes))
        with np.testing.assert_raises(ValueError):
            check(bad, full_rectangle=True)

    with patch.object(quadtree, '_adjacent_faces_independent', side_effect=AssertionError):
        assert check(grid, full_rectangle=True)
        assert check(make((1, 1), [(0, 0, 1)]), full_rectangle=True)
        reject(grid, faces=grid.faces[1:])
        reject(grid, faces=np.vstack((grid.faces, grid.faces[:1])))
        for k in (0, 1):  # reverse equal and unequal pairs
            reverse = grid.faces.copy()
            reverse[k, :2] = reverse[k, 1::-1]
            reject(grid, faces=reverse)
        for bad_face in ((0, 1, 1), (0, 1, 2), (1, 1, 0), (0, 99, 0), (-1, 1, 0)):
            reject(grid, faces=np.vstack((bad_face, grid.faces[1:])))
        for xy in ((0, 0), (4, 1)):  # equal-area hole plus ancestor overlap or duplicate
            origin = grid.origin.copy()
            origin[-1] = xy
            reject(grid, origin=origin)
        reject(make(grid.shape, cells[:-1]))  # hole with otherwise correct faces
        reject(make((4, 5), [(0, 0, 4)] + [(4, y, 1) for y in range(4)]))

    # A sparse forest must not allocate memory proportional to finest area.
    with patch.object(quadtree, '_validate_rectangular_faces', side_effect=AssertionError):
        assert check(make((4, 4), [(0, 0, 4)]), full_rectangle=True)
        grid.face_aperture = np.ones(len(grid.faces))
        grid.omitted_faces = grid.faces[:0]
        assert check(grid, full_rectangle=True)
        reject(grid, faces=grid.faces[1:], face_aperture=grid.face_aperture[1:])


def test_protected_thermal_edges():
    from adaptive import coupled

    d = fixture(True)
    d['electrical']['adaptive_mesh']['source_edge_detail'] = True
    original = coupled.build
    checked = []

    def verify_mesh(*args, **kwargs):
        mesh = original(*args, **kwargs)
        assert mesh.source_edge_detail['active']
        x, y = mesh.origin.T
        marked = mesh.source_edge_mask[y//4, x//4]
        count = int(mesh.source_edge_mask.sum())
        assert count > 0 and marked.sum() == 16*count
        assert np.all(mesh.size[marked] == 1)
        checked.append(count)
        return mesh

    with patch.object(coupled, 'build', verify_mesh):
        meta = engine.run(d)['electrical']['adaptive_mesh']
    assert meta['load_focus']['active'] and meta['source_edge_detail']['active']
    assert checked and checked[-1] == meta['source_edge_detail']['selected_cells']
    print('Protected source cells', checked[-1], 'native leaves', 16*checked[-1])


def test_load_focus():
    base, candidate = run(False), run(True)
    a, b = base['electrical'], candidate['electrical']
    assert b['performance']['thermal_nodes'] < a['performance']['thermal_nodes']
    np.testing.assert_allclose(base['t'], candidate['t'], atol=1e-12, rtol=0)
    errors = {key: float(np.max(np.abs(np.subtract(base[key], candidate[key]))))
              for key in ('steady', 'aux_steady', 'z', 'aux')}
    errors.update({key: abs(a[key] - b[key]) for key in ('peak_C', 'board_peak_C')})
    print('Max absolute errors (K)', json.dumps(errors, allow_nan=False), flush=True)
    assert max(errors.values()) <= .01
    assert a['thermal_hotspot']['kind'] == b['thermal_hotspot']['kind'] == 'junction'
    assert a['thermal_hotspot']['name'] == b['thermal_hotspot']['name'] == 'Q1'
    for old, new in zip(a['networks'], b['networks']):
        assert (old['nodes'], old['branches']) == (new['nodes'], new['branches'])
        np.testing.assert_allclose(new['max_drop_mV'], old['max_drop_mV'], rtol=.001, atol=0)
        np.testing.assert_allclose(new['copper_W'], old['copper_W'], rtol=.005, atol=0)
    # A probe over the remote slit must retain its original integration cells,
    # even though it has no power of its own and is far from either rail.
    for key in ('name', 'role', 'area_mm2', 'cells'):
        assert [p[key] for p in base['ports']] == [p[key] for p in candidate['ports']], key

    # A small grid declines actual GPU work. The selected grid must still
    # match the CPU route, even when the extended request falls back at runtime.
    for extended, reference in ((False, a), (True, b)):
        data = fixture(True)
        data['electrical'].update(transient_backend='gpu', quadtree_gpu=True,
                                  quadtree_gpu_extended=extended)
        result = engine.run(data)
        actual = result['electrical']
        assert actual['adaptive_mesh']['load_focus']['active'] is extended
        assert actual['performance']['thermal_nodes'] == reference['performance']['thermal_nodes']
        np.testing.assert_allclose(actual['peak_C'], reference['peak_C'], atol=1e-8, rtol=0)
        assert result['nonlinear_log']['transient']['acceleration']['gpu_calls'] == 0

    # Exceed the supported 4 x 0.6 mm hotspot buffer. These uniform rails
    # have no hotspot seeds, so the original grid should be exactly restored.
    oversized = fixture(True)
    oversized['electrical']['adaptive_mesh']['refine_radius_mm'] = 2.5
    fallback = engine.run(oversized)['electrical']
    meta = fallback['adaptive_mesh']
    assert not meta['load_focus']['active'] and meta['load_focus']['reason']
    assert meta['hotspot_seeds'] == 0 and fallback['resolved']
    assert fallback['performance']['thermal_nodes'] == a['performance']['thermal_nodes']
    np.testing.assert_allclose(fallback['peak_C'], a['peak_C'], atol=1e-8, rtol=0)
    print('Oversized buffer restored original grid', meta['candidate_nodes'], flush=True)


if __name__ == '__main__':
    test_projection_buffers()
    test_load_ranking()
    test_swap_loads()
    test_high_loss_projection()
    test_high_loss_mesh()
    test_steady_focus()
    test_steady_fallback()
    test_uniform_relaxation()
    test_rectangular_topology()
    test_protected_thermal_edges()
    test_focus_ratio()
    test_balanced_protection()
    test_balanced_fallback()
    test_balanced_focus()
    test_position_groups()
    test_load_focus()
    print('PASS load-focused quadtree with two rails, two packages and a remote probe')
