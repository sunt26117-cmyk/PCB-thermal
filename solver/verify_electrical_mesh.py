"""Electrical mesh policy: both entry points, ROI seeds, search and legacy behavior."""
import numpy as np
import engine
import submodel
from verify_adaptive import coupled_payload, solve


def setup(mode):
    d, e = coupled_payload(True)
    d['submodel'] = dict(enabled=True, fine_cell_mm=.5)
    if mode:
        e.update(thermal_mode=mode, fine_cell_mm=.4, region_mm=[16., 8., 2., 2.])
    return d


def run():
    expected = dict(board='board', smart='quadtree', region='quadtree', full_fine='full_fine')
    sizes = {}
    for mode, actual in expected.items():
        d = setup(mode)
        result, _, net, _ = solve(d)
        a = result['electrical']
        b = submodel.run_submodel_ui(setup(mode))['electrical']
        assert a['thermal_mesh'] == b['thermal_mesh'] == actual
        assert a['resolved'] and b['resolved'] and abs(a['peak_C']-b['peak_C']) < 1e-6
        assert abs(a['kcl_error_A']) < 1e-7 and abs(a['power_error_W']) < 1e-8
        if actual == 'quadtree':
            mesh = net.mesh
            inside = np.all(abs(mesh.centers*1000-[16., 8.]) < 1., axis=1)
            sizes[mode] = max(mesh.size[inside]*mesh.pitch[0])
            assert ('region_mm' in a['adaptive_mesh']) == (mode == 'region')
        else:
            assert a['thermal_cell_mm'] == (1. if mode == 'board' else .4)
        d = setup(mode)
        d['electrical'].update(action='ampacity', search=dict(max_A=8., tolerance_A=.5, max_trials=8))
        search = engine.run(d)['electrical']
        assert search['thermal_mesh'] == actual and search['thermal_cell_mm'] == a['thermal_cell_mm']
        assert search['performance']['trial_count'] > 1
        print(mode, actual, a['performance']['thermal_nodes'], a['copper_W'], search['ampacity']['status'])
    print('ROI max pitch m', sizes)
    assert sizes['region'] < sizes['smart']
    legacy = submodel.run_submodel_ui(setup(None))['electrical']
    assert legacy['thermal_mesh'] == 'full_fine' and legacy['thermal_cell_mm'] == .5
    assert engine.run(setup(None))['electrical']['thermal_mesh'] == 'quadtree'
    for invalid in ([0, 1, 5, 5], [1, 1, 0, 1], [1, 1, None, 1], [1, 1, np.nan, 1], None):
        d = setup('region')
        d['electrical']['region_mm'] = invalid
        try:
            engine.run(d)
        except ValueError as exc:
            assert '矩形' in str(exc), exc
        else:
            raise AssertionError(invalid)
    print('Electrical thermal mesh checks passed')


if __name__ == '__main__':
    run()
