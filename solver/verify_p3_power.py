"""P3 record validation, energy, state ownership and factor lifetime."""
from copy import deepcopy
from unittest.mock import patch
import json

import numpy as np
import engine
from adaptive.independent_board import validate
from adaptive.independent_power import compile_schedule
from verify_p3_enclosure_oracle import fixture


def project():
    d = fixture('bare')
    d.update(steps=4, fields=True, runMode='multistage', multistage=[
        dict(t=t, powers={'Q': p}) for t, p in [(0.,.25), (.5,0.), (1.,.75), (1.25,0.), (1.75,500.)]])
    return d


def invalid():
    d = project()
    wrong = [dict(multistage=s) for s in (None, {}, [], d['multistage'][:1],
             [dict(t=i,powers={'Q':0.}) for i in range(152)])]
    wrong += [dict(steps=v) for v in (True, 0, 3, 4.5, 61)]
    wrong += [dict(sources=[d['sources'][0]]*2), dict(runMode='periodic'),
              dict(mode='unit'), dict(nonlinear=dict(enabled=True)), dict(electrical=dict(enabled=True)),
              dict(waveform='V(out)'),dict(initialTemperature=70),dict(interpolation='linear')]
    rows = [None, {}, dict(t=.5), dict(t=.5,powers={}), dict(t=.5,powers={'Q':1,'Z':0}),
            dict(t=.5,powers={'Q':1},extra=0)]
    rows.extend(dict(t=.5,powers={'Q':v}) for v in
                (None,'5',False,-1.,1001.,float('nan'),float('inf')))
    rows.extend(dict(t=v,powers={'Q':.1}) for v in
                (None,False,'0.2',-1.,0.,1.,1.1,1.e-13,float('nan'),float('inf')))
    for r in rows:
        seq = deepcopy(d['multistage'])
        seq[1] = r
        wrong.append(dict(multistage=seq))
    for i,key,v in [(0,'t',.1),(-1,'t',100001.),(-1,'powers',{'Q':-1.}),
                    (-1,'powers',{'other':1.}),(-1,'t',1.25+1.e-13)]:
        seq = deepcopy(d['multistage'])
        seq[i][key] = v
        wrong.append(dict(multistage=seq))
    for change in wrong:
        try:
            validate(dict(d,**change))
        except ValueError:
            continue
        raise AssertionError(change)
    seq = [dict(t=i,powers={'Q':1}) for i in range(151)]
    assert len(compile_schedule(dict(d,multistage=seq)).intervals) == 600
    limit = [dict(t=t,powers={'Q':1000.}) for t in (0., .0013)]
    assert compile_schedule(dict(d,multistage=limit)).mean == (1000.,)
    print('PASS rejected',len(wrong),'malformed records or unsupported modes; 600 steps accepted')


def lifetime():
    d = project()
    untouched = deepcopy(d)
    result = engine.run(d)
    assert d == untouched
    json.dumps(result,allow_nan=False)
    stats = result['independent_thermal']
    assert stats['schedule']['total_J'] == .3125
    assert len(result['moment_labels']) == len(set(result['moment_labels'])) == 17
    assert result['moment_times_s'] == [None]+result['t'][1:]
    assert len(engine.LAST_FIELD_BYTES)==17*result['nx']*result['ny']*result['layers']*4
    for i,step in enumerate(stats['solves']):
        assert step['assembly_reused'] == (i != 0)
        assert step['matrix_reused'] == (i not in (0,1,9,13))
    assert result['residual_W'] < 1.e-8
    assert stats['solves'][-1]['watts'] == 0.
    assert stats['schedule']['steps'][-1]['input_J'] == .3125
    for time,step in zip(result['t'][1:],stats['schedule']['steps']):
        assert time == step['t_s']
        assert abs(step['input_J']-step['stored_J']-step['rejected_J']) < 1.e-8
    with patch('adaptive.independent_board.progress.update',side_effect=InterruptedError('cancel')):
        try:
            engine.run(d)
        except InterruptedError:
            assert engine.LAST_FIELD_BYTES is None
        else:
            raise AssertionError('cancellation ignored')
    fresh = engine.run(dict(d,fields=False))
    assert not fresh['independent_thermal']['solves'][0]['assembly_reused']
    assert not fresh['moment_times_s'] and engine.LAST_FIELD_BYTES is None
    np.testing.assert_allclose(fresh['z'],result['z'],rtol=1.e-9,atol=1.e-10)
    print('PASS cold restart, cancellation, reference residual, dt changes, energy and field alignment')


if __name__ == '__main__':
    invalid()
    lifetime()
