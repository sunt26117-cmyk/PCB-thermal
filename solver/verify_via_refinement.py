"""Opt-in via disk refinement, small CPU-only pulse checks."""
import json
import numpy as np
from verify_adaptive import solve
from verify_submodel import _base_payload
from adaptive.quadtree import validate_mesh_topology
from adaptive.coupled import _via_targets


def check_case(mode='smart', **options):
    d = _base_payload(width=8, height=16, cu=[35]*4, cell=1.6, heat=.12, cool=0, steps=4)
    d['fields'] = False
    d['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode=mode, maps=False,
        current_A=4., pixel_mm=.1, cell_mm=.2, alpha_per_K=.00393, fine_cell_mm=.2,
        via_history_indices=[0], adaptive_mesh=dict(halo=1, max_extra_level=1, **options),
        rects=[dict(layer=k, x_mm=4, y_mm=8, w_mm=8, h_mm=1.6) for k in (1, 3)],
        ports=[dict(layer=k, x_mm=x, y_mm=8, w_mm=.2, h_mm=1.6) for k, x in ((1, .1), (3, 7.9))],
        via_arrays=[dict(nx=1, ny=1, x_mm=4, y_mm=8, w_mm=1, h_mm=1, diameter_mm=.4)])
    result, _, net, _ = solve(d)
    e = result['electrical']
    row, = e['vias']
    meta = e.get('adaptive_mesh') or {}
    out = dict(mesh=e['thermal_mesh'], nodes=net.C.size, peak_C=e['peak_C'],
               wall_C=row['barrel_layer_C'], segments_A=row['segments_A'],
               level=meta.get('via_refine_level'), pitch=meta.get('via_refine_pitch_mm'))

    assert e['resolved'] and e['kcl_error_A'] < 1e-8 and e['power_error_W'] < 1e-9
    assert abs(result['transient_balance_W']) < 1e-8
    assert e['via_history']['via_indices'] == [0]
    np.testing.assert_allclose(row['segments_A'], [4., 4., 0.], atol=1e-8, rtol=0.)
    if mode == 'smart':
        assert e['thermal_mesh'] == 'quadtree'
        m = net.mesh
        validate_mesh_topology(m)
        if options.get('via_refine_indices'):
            assert meta['via_refine_indices'] == [0] and meta['via_refine_radius_mm'] == 1.
            assert out['level'] == 1
            np.testing.assert_allclose(out['pitch'], [.2, .2])
            near = np.linalg.norm(m.centers * 1000. - [4., 8.], axis=1) <= 1.
            assert np.any(near) and np.all(m.size[near] == 1)
            assert np.any(m.size[~near] > 1)
        else:
            assert not any(k.startswith('via_refine_') for k in meta)
    else:
        assert e['thermal_mesh'] == 'full_fine'
    print(json.dumps(out, allow_nan=False))
    return out


def run():
    for ids, radius, extra in [
            (None, 1, 1), ([True], 1, 1), ([0.], 1, 1), ([-1], 1, 1),
            ([5], 1, 1), ([0, 0], 1, 1), (list(range(5)), 1, 1), ([0], 1, 0),
            ([0], 0, 1), ([0], 5.01, 1), ([0], True, 1), ([0], np.nan, 1)]:
        try:
            _via_targets(dict(via_refine_indices=ids, via_refine_radius_mm=radius), [None]*5, extra, {})
        except ValueError as exc:
            assert '过孔局部加密' in str(exc)
        else:
            raise AssertionError((ids, radius, extra))

    base = check_case()
    off = check_case(via_refine_indices=[], via_refine_radius_mm=0)
    assert off == base
    local = check_case(via_refine_indices=[0])
    fine = check_case('full_fine')
    assert base['nodes'] < local['nodes'] < fine['nodes']
    errors = []
    for case in (base, local):
        err = {k: float(np.max(np.abs(np.subtract(case[k], fine[k]))))
               for k in ('peak_C', 'wall_C', 'segments_A')}
        print('Max absolute differences vs full fine', json.dumps(err))
        assert err['peak_C'] < .04 and err['wall_C'] < .04 and err['segments_A'] < 1e-8
        errors.append(err)
    assert errors[1]['wall_C'] < errors[0]['wall_C']


if __name__ == '__main__':
    run()
