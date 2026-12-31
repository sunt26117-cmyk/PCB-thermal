"""Small fixed-clock experiment isolating nonlinear thermal factor reuse.

Run on a desktop with Shapely. Compare work counters within one solve, not
wall time or cross-run caches. The electrical network is active in all cases.
"""
import engine
from verify_slot_electrical import fixture


def trial(options):
    d = fixture()
    nl = dict(enabled=True, tolT=.02, tolP=.001, maxIter=50, relax=.5, tLimitC=175.)
    nl.update(options)
    d.update(fields=False, cell=1., runMode='pulse', heat=.03, cool=0., steps=4,
             submodel=dict(enabled=True, smart_mesh=True, reuse_cache=False),
             hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct',
             sources=[['Q', 1, 2., 4., .6, .6, .035]], nonlinear=nl)
    d['electrical'].update(auto_time_step=False, thermal_mode='smart', alpha_per_K=.00393)
    result = engine.run(d)
    m = result['mixed_mesh']
    assert m['active'], m
    log = result['nonlinear_log']
    assert log['converged'] and result['electrical']['resolved']
    tr = log['transient']
    heat = m['backend']['thermal']
    assert sum(tr['picard_step_counts'].values()) == tr['steps']
    return dict(nodes=m['thermal_nodes'], steady=log['iterations'], pulse=tr['iterations'],
                builds=tr['matrix_builds'], matches=tr.get('matrix_reuses', 0),
                factors=heat['factors'], reuses=heat['reuses'], method=heat['actual'],
                peak_C=result['transient_board_peak_C']), result['t']


def check():
    cases = {
        'joule': dict(enabled=False),
        'no_extra_law': {},
        'power_table': dict(powerModels={'Q': dict(kind='power_table', enabled=True, tempNode='Pad',
                                                  tRef=25., powerTable=[[25, .035], [50, .0385], [150, .0525]])}),
        'copper': dict(copperK=dict(enabled=True, level=1, kRef=398., aK=-.13, tRef=25.)),
        'natural': dict(autoNaturalConv=True, convectionInputMode='conv_only'),
        'radiation': dict(radiation=dict(enabled=True, emissivity=.9), convectionInputMode='conv_only'),
    }
    rows = {}
    times = None
    for name, settings in cases.items():
        row, t = trial(settings)
        if times is None:
            times = t
        assert times == t, name
        rows[name] = row
        print(name, row)
    print('Output times (s)', times)
    assert rows['joule'] == rows['no_extra_law']
    assert rows['power_table']['matches'] > 0 and rows['power_table']['reuses'] > 0
    assert rows['power_table']['peak_C'] > rows['joule']['peak_C']


if __name__ == '__main__':
    check()
