"""Resource, event and cold-retry checks of the complete thermal job."""
from copy import deepcopy
from unittest.mock import patch

from numpy.testing import assert_allclose

from adaptive import independent_dc as dc
from adaptive.independent_board import _validated_inputs
from verify_p3_current_ports import board
from verify_p3_multinet_guards import reject, solve


def budgets():
    d = board()
    net = d['independent_thermal']['dc']
    del net['additional_networks']
    net['waveform']['points'] = [[j/600,1.,0.,-1.] for j in range(601)]
    intervals, records = _validated_inputs(d)[-1]
    assert len(intervals)==600 and len(records[0])==601
    check = dc.memory.check_desktop_growth
    with patch.object(dc.memory,'check_desktop_growth',
                      side_effect=lambda tag,*a,**kw: (False,None) if tag=='p3_current_record'
                      else check(tag,*a,**kw)):
        reject(d,'记录与端口输出',MemoryError)
    d['steps'] = 7
    reject(d,'600 步')
    d['steps'] = 4
    net['waveform']['points'].insert(1,[1.e-6,1.,0.,-1.])
    reject(d,'601')
    print('PASS exact 600 intervals, over-budget and low-memory refusal')


def retry():
    d = board(.00393)
    d['packages'] = {'Q':[[1.,.01],[2.,.02]]}
    d['nonlinear'].update(powerModels={'Q':dict(kind='mos_split',pCond=.012,pOther=.003)},
                          copperK=dict(enabled=True,level=2),radiation=dict(enabled=True),
                          convectionInputMode='conv_only',relax=.5)
    d.update(runMode='multistage',multistage=[
        dict(t=t,powers={'Q':p}) for t,p in [(0.,.025),(.375,.0),(.875,.01),(1.,0.)]])
    calls = {}
    original = dc._Member.timed_load

    def stop(m,T,guard):
        calls[m.name] = m
        if m.name=='B' and m.moment.start is not None:
            assert all(x.c._factor is not None for x in calls.values())
            raise InterruptedError('cancel after steady')
        return original(m,T,guard)

    with patch.object(dc._Member,'timed_load',stop):
        reject(d,'cancel after steady',InterruptedError)
    assert len(calls)==2 and all(m.c._factor is None and m.c.wall is None for m in calls.values())
    r, frames = solve(d)
    stats = r['independent_thermal']
    s = stats['current_schedule']
    assert s['initial']=='ambient' and s['steps']==len(frames)-1
    assert_allclose(s['copper_J'],sum(n['energy_J'] for n in s['networks']),rtol=1.e-10)
    assert_allclose(s['device_J']+s['copper_J'],stats['schedule']['total_J'],rtol=1.e-10)
    for row in frames[1:]:
        assert_allclose(row['total_W'],row['terminal_W']+row['source_W'][0],atol=1.e-10)
        assert max(n['kcl_error_A'] for n in row['networks'])<1.e-7
    rev = deepcopy(d)
    a = rev['independent_thermal']['dc']
    for net in [a,*a['additional_networks']]:
        for p in net['waveform']['points']:
            p[1:] = [-x for x in p[1:]]
    rr, flipped = solve(rev)
    for key in ('z','steady','aux','aux_steady'):
        assert_allclose(rr[key],r[key],atol=1.e-10)
    for f,g in zip(frames,flipped,strict=True):
        for x,y in zip(f['networks'],g['networks'],strict=True):
            assert_allclose(x['port_V'],[-v for v in y['port_V']],atol=1.e-10)
    print('PASS canceled transient, cold retry, Cauer/MOS/radiation/P(t), all currents reversed',s)


if __name__=='__main__':
    budgets()
    retry()
