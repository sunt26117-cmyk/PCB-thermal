"""Check that the recommendation preflight stops before nonlinear solves."""
from copy import deepcopy
from unittest.mock import patch
import json
import math

import engine
from electrical.coupling import probe_solver
from verify_boundaries import boundary_payload, NONLINEAR
from verify_ecu_thermal import housing


def probe(d):
    saved = deepcopy(d)
    with patch.object(engine, 'solve_prepared', side_effect=AssertionError('unexpected thermal solve')):
        p = probe_solver(d)
    assert saved == d
    json.dumps(p, allow_nan=False)
    assert p['nnz'] >= p['nodes'] >= p['board_nodes'] > 0
    assert p['probe_s'] > 0 and p['estimated_bytes'] > 0 and p['cold_loss_W'] > 0
    assert p['amgcl_budget_ok'] == (p['amgcl_required_bytes'] <= p['budget_bytes'])
    return p


def run():
    for adaptive in (False, True):
        d = boundary_payload(adaptive, 'pulse')
        d['electrical']['thermal_mode'] = 'smart' if adaptive else 'board'
        p = probe(d)
        assert p['mesh'] == ('quadtree' if adaptive else 'board')
        assert p['fixed_boundary'] and not p['bordered']
        d['electrical']['current_A'] *= 2
        p2 = probe(d)
        assert math.isclose(p2['cold_loss_W'], 4*p['cold_loss_W'], rel_tol=1.e-9)
        print(p['mesh'], p['nodes'], p['nnz'], 'cold W', p['cold_loss_W'])
        d['nonlinear'] = dict(NONLINEAR)
        assert not probe(d)['fixed_boundary']
        d['nonlinear']['enabled'] = False
        assert probe(d)['fixed_boundary']
        d.update(ecu=housing(), environment=dict(mode='ecu'))
        case = probe(d)
        assert case['bordered'] and case['nodes'] > p['nodes']
        d['electrical']['action'] = 'ampacity'
        assert probe(d)['bordered']
    d['electrical']['action'] = 'dc'
    try:
        probe_solver(d)
    except ValueError:
        pass
    else:
        raise AssertionError('unexpected DC preflight')
    print('PASS preflight, copper loss, variable boundaries, ECU, ampacity and immutable input')


if __name__ == '__main__':
    run()
