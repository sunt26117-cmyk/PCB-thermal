"""Non-STEP smart mesh routing for electrothermal and ampacity runs."""
from unittest.mock import patch

import engine
from verify_adaptive import coupled_payload


def project(action, *, dense=False):
    data, cfg = coupled_payload(True, layers=1)
    data.update(fields=False, hybrid_primary=True)
    cfg.update(action=action, thermal_mode='smart', maps=False,
               search=dict(max_A=8., tolerance_A=.5, max_trials=8))
    if dense:
        # Force full-board refinement with a real heater, preserving the
        # production tree, density test, pitch calculation and budget checks.
        data.update(packages={}, sources=[['Q', 1, 10, 5, 20, 10, .01]])
    return data


def test_smart_routes():
    for action in ('coupled', 'ampacity'):
        for dense, expected in ((False, 'quadtree'), (True, 'full_fine')):
            data = project(action, dense=dense)
            with patch('adaptive.mixed_primary.run', side_effect=ValueError('mixed unavailable')):
                report = engine.run(data)['electrical']
            assert report['mixed_mesh']['reason'] == 'mixed unavailable'
            assert report['thermal_mesh'] == expected
            assert report['thermal_cell_mm'] == .25 < data['cell']
            if dense:
                assert report['adaptive_mesh']['reason'] == 'dense_refinement'


def test_fine_budget_rejection():
    for action in ('coupled', 'ampacity'):
        data = project(action, dense=True)
        with patch('adaptive.mixed_primary.run', side_effect=ValueError('mixed unavailable')), \
                patch('engine.check_budget', side_effect=ValueError('fine exceeds budget')) as check:
            try:
                engine.run(data)
            except ValueError as exc:
                assert 'fine exceeds budget' in str(exc) and 'mixed unavailable' in str(exc), exc
            else:
                raise AssertionError('smart solve continued after fine-grid budget rejection')
        # Every regular solve must pass this guard. The original 1 mm board
        # must never appear as a second attempt after the fine grid failed.
        assert [call.args[1]['cell'] for call in check.call_args_list] == [.25]


def test_dc_has_no_thermal_mesh():
    with patch('electrical.mixed_cold.run', side_effect=ValueError('mixed unavailable')), \
            patch('engine.prepare', side_effect=AssertionError('unexpected thermal solve')):
        report = engine.run(project('dc'))['electrical']
    assert report['mixed_mesh']['reason'] == 'mixed unavailable'
    assert report['nodes'] > 0 and 'thermal_mesh' not in report


if __name__ == '__main__':
    test_smart_routes()
    test_fine_budget_rejection()
    test_dc_has_no_thermal_mesh()
    print('PASS smart electrothermal and ampacity routes, fine budget rejection, cold DC')
