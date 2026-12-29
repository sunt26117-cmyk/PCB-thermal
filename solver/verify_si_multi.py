"""Multi-PWM checks with independent nodal integration and hand-tabulated inputs.

Run python -B solver/verify_si_multi.py. No imported board or SI fit is needed.
"""
from copy import deepcopy
import json
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq


# Shared 200 ns period. Each row is (t in ns, fraction of signed amplitude).
# The tabulation deliberately does not reuse any solver pulse/phase utilities.
# Voltage starts at 0, 180, 50 ns, current at -10, 197, -23 ns.
TABLES = [
    ([(0,0),(8,1),(80,1),(91,0),(200,0)],
     [(0,10/22),(12,1),(70,1),(77,0),(190,0),(200,10/22)]),
    ([(0,.8),(5,1),(40,1),(50,0),(180,0),(200,.8)],
     [(0,.25),(9,1),(57,1),(78,0),(197,0),(200,.25)]),
    ([(0,0),(50,0),(60,1),(160,1),(180,0),(200,0)],
     [(0,1),(87,1),(102,0),(177,0),(196,1),(200,1)])
]
AMPLITUDES = np.array([[24.,5.],[-12.,3.],[10.,-2.]])


def reference(times, receiver, links, baseline=False, active=None, tables=TABLES):
    """Solve KCL in node voltages, not partial fractions or receiver poles.

    Independently propagate three columns (capacitive, inductive, common).
    A voltage source held constant still contributes its capacitive load.
    """
    r, cin = receiver['receiver_ohm'], receiver['input_pF']
    rf, cf = (0.,0.) if baseline else (receiver['filter_ohm'],receiver['filter_pF'])
    cm = np.array([x['cm_pF'] for x in links])
    ma = cm*np.array([x['coupling_before_pct'] for x in links])/100.
    mb = cm-ma
    mutual = np.array([x['mutual_nH'] for x in links])
    transfer = np.array([x['transfer_mOhm'] for x in links])
    source_side = receiver['filter_cap_side'] == 'source'
    second = 0. if baseline else receiver.get('filter_extra_pF', 0.)
    ca = ma.sum() + (cf if source_side else second)
    cb = mb.sum() + cin + (second if source_side else cf)
    if rf and ca:
        # Conductance matrix in inverse ohms, capacitance in pF, time in ns.
        g = np.array([[1/r+1/rf,-1/rf],[-1/rf,1/rf]])
        cap = np.array([ca,cb])
        incident = np.stack((ma,mb))
        source_g = 1/r
    else:
        source_g = 1/(r+rf)
        g = np.array([[source_g]])
        cap = np.array([ca+cb])
        incident = cm[None,:]
    matrix = -1000*g/cap[:,None]
    breaks = sorted({t for pair in tables for shape in pair for t,_ in shape})
    data = np.array([[np.interp(breaks,*zip(*shape)) for shape in pair]
                     for pair in tables])*AMPLITUDES[:,:,None]
    if active is not None:
        data[np.arange(len(data)) != active] = 0.
    segments = []
    for j,(left,right) in enumerate(zip(breaks,breaks[1:])):
        dv,di = ((data[:,:,j+1]-data[:,:,j])/(right-left)).T
        current = data[:,1,j]
        constant = np.zeros((len(cap),3))
        slope = np.zeros_like(constant)
        constant[:,0] = incident@dv
        constant[0,1] = source_g*1000*(mutual@di)
        constant[0,2] = source_g*(transfer@current)
        slope[0,2] = source_g*(transfer@di)
        segments.append((left,right,1000*constant/cap[:,None],1000*slope/cap[:,None]))

    def cycle(state):
        solutions = []
        for left,right,f,h in segments:
            def ode(t,y):
                return (matrix@y.reshape(-1,3)+f+h*(t-left)).ravel()
            sol = solve_ivp(ode,(left,right),state.ravel(),method='DOP853',
                            rtol=1e-12,atol=2e-12,dense_output=True,max_step=(right-left)/6.)
            assert sol.success
            state = sol.y[:,-1].reshape(-1,3)
            solutions.append(sol)
        return state,solutions

    end,_ = cycle(np.zeros((len(cap),3)))
    start = np.linalg.solve(np.eye(len(cap))-expm(matrix*breaks[-1]),end)
    final,solutions = cycle(start)
    np.testing.assert_allclose(start,final,atol=1e-8,rtol=0.)
    samples = np.zeros((3,len(times)))
    levels = (-receiver['limit_mV'],receiver['limit_mV'])
    candidates,exceeded = [],[]
    for (left,right,f,h),sol in zip(segments,solutions):
        take = (times >= left) & (times <= right)
        if take.any():
            samples[:,take] = sol.sol(times[take])[-3:]

        def value(t):
            return float(sol.sol(t)[-3:].sum())

        def derivative(t):
            return float((matrix@sol.sol(t).reshape(-1,3)+f+h*(t-left))[-1].sum())

        extrema = {left,right}
        # Find interior turning points using only the independent adaptive mesh.
        for a,b in zip(sol.t,sol.t[1:]):
            if derivative(a)*derivative(b) < 0:
                extrema.add(brentq(derivative,a,b))
        for t in extrema:
            candidates.append((value(t),t))
        cuts = sorted(extrema)
        for a,b in zip(cuts,cuts[1:]):
            bounds = {a,b}
            for limit in levels:
                if (value(a)-limit)*(value(b)-limit) < 0:
                    bounds.add(brentq(lambda x:value(x)-limit,a,b))
            bounds = sorted(bounds)
            for u,v in zip(bounds,bounds[1:]):
                if abs(value((u+v)/2)) > levels[1]:
                    exceeded.append((u,v))
    peak,when = max(candidates,key=lambda p:abs(p[0]))
    return samples,dict(peak_mV=peak,peak_ns=when,over_limit_ns=sum(v-u for u,v in exceeded),
                        first_exceeded_ns=exceeded[0][0] if exceeded else None,
                        min_mV=min(candidates)[0],max_mV=max(candidates)[0])


def config():
    def source(name,phase,duty,v,i,tr,tf,ir,jf,delay):
        return dict(name=name,phase_deg=phase,duty_pct=duty,swing_V=v,current_A=i,
                    rise_ns=tr,fall_ns=tf,current_rise_ns=ir,current_fall_ns=jf,delay_ns=delay)

    def link(c,m,r,pct):
        return dict(cm_pF=c,mutual_nH=m,transfer_mOhm=r,coupling_before_pct=pct)

    return dict(action='waveform',frequency_kHz=5000.,periodic=True,
                sources=[source('U',0.,40.,24.,5.,8.,11.,22.,7.,-10.),
                         source('V',324.,30.,-12.,3.,25.,10.,12.,21.,17.),
                         source('W',90.,55.,10.,-2.,10.,20.,19.,15.,-73.)],
                receivers=[
                    dict(name='H_A',receiver_ohm=1200.,input_pF=45.,filter_ohm=370.,
                         filter_pF=110.,filter_cap_side='source',limit_mV=150.,sample_ns=199.5,
                         couplings=[link(1.5,.15,3.,90.),link(.41,-.2,5.,20.),link(.9,.3,-4.,65.)]),
                    dict(name='H_B',receiver_ohm=820.,input_pF=22.,filter_ohm=290.,
                         filter_pF=65.,filter_cap_side='input',limit_mV=90.,sample_ns=3.75,
                         couplings=[link(.35,-.7,-2.,90.),link(3.4,.6,1.,100.),link(1.1,-.7,6.,100.)])])


def solve(cfg):
    from signal_integrity.waveform import solve_waveform
    result = solve_waveform(deepcopy(cfg))
    assert result['multi'] is True and result['action'] == 'waveform'
    json.dumps(result,allow_nan=False)
    rows = result['receivers']
    assert [r['name'] for r in rows] == [r['name'] for r in cfg['receivers']]
    for row in rows:
        t = np.asarray(row['time_ns'])
        assert t[0] == 0 and t[-1] == row['period_ns'] and np.all(np.diff(t)>0)
        assert row['sample_ns'] in t and row['peak_ns'] in t
        assert [x['name'] for x in row['contributions']] == [s['name'] for s in cfg['sources']]
        traces = np.array([x['signal_mV'] for x in row['contributions']])
        np.testing.assert_allclose(traces.sum(axis=0),row['total_mV'],atol=1e-8,rtol=1e-10)
        for trace,item in zip(traces,row['contributions']):
            np.testing.assert_allclose(np.abs(trace).max(),item['peak_abs_mV'],rtol=1e-9,atol=1e-8)
        np.testing.assert_allclose(row['total_mV'][0],row['total_mV'][-1],atol=1e-7,rtol=1e-10)
    return rows


def compare_reference(cfg, rows, tables=TABLES):
    for r,out in zip(cfg['receivers'],rows):
        t = np.array(out['time_ns'])
        components,metrics = reference(t,r,r['couplings'],tables=tables)
        base,raw = reference(t,r,r['couplings'],True,tables=tables)
        for key,expected in zip(('capacitive_mV','inductive_mV','common_mV'),components):
            np.testing.assert_allclose(out[key],expected,atol=1e-7,rtol=1e-10)
        np.testing.assert_allclose(out['total_mV'],components.sum(axis=0),atol=1e-7,rtol=1e-10)
        np.testing.assert_allclose(out['baseline_mV'],base.sum(axis=0),atol=1e-7,rtol=1e-10)
        for index,source in enumerate(out['contributions']):
            single,branch = reference(t,r,r['couplings'],active=index,tables=tables)
            np.testing.assert_allclose(source['signal_mV'],single.sum(axis=0),atol=1e-7,rtol=1e-10)
            np.testing.assert_allclose(source['peak_abs_mV'],abs(branch['peak_mV']),atol=1e-7)
        metrics['sample_mV'] = components[:,t==r['sample_ns']].sum()
        metrics['baseline_peak_abs_mV'] = abs(raw['peak_mV'])
        metrics['baseline_over_limit_ns'] = raw['over_limit_ns']
        metrics['baseline_sample_mV'] = base[:,t==r['sample_ns']].sum()
        metrics['baseline_first_exceeded_ns'] = raw['first_exceeded_ns']
        for key,expected in metrics.items():
            if expected is None:
                assert out[key] is None
                continue
            np.testing.assert_allclose(out[key],expected,atol=1e-7,rtol=1e-9,err_msg=key)
        print(r['name'],'max nodal difference mV',np.max(np.abs(out['total_mV']-components.sum(axis=0))),
              'peak mV/ns',out['peak_mV'],out['peak_ns'],'over ns',out['over_limit_ns'])


def comparisons(cfg,rows):
    # A negative equivalent phase produces exactly the same wrapped waveform.
    negative = deepcopy(cfg)
    negative['sources'][1]['phase_deg'] = -36.
    reversed_order = deepcopy(cfg)
    reversed_order['sources'].reverse()
    for receiver in reversed_order['receivers']:
        receiver['couplings'].reverse()
    for case in (negative,reversed_order):
        for before,after in zip(rows,solve(case)):
            for key in ('peak_abs_mV','sample_mV','over_limit_ns','baseline_peak_abs_mV'):
                np.testing.assert_allclose(after[key],before[key],atol=1e-8)
    for j,receiver in enumerate(cfg['receivers']):
        isolated = solve(dict(cfg,receivers=[receiver]))[0]
        np.testing.assert_allclose(isolated['total_mV'],rows[j]['total_mV'],atol=1e-10)
    # Drive only U. V and W stay connected as shunt capacitance at both nodes.
    quiet = deepcopy(cfg)
    for src in quiet['sources'][1:]:
        src.update(swing_V=0.,current_A=0.)
    only = solve(quiet)
    for out,ref in zip(only,rows):
        contribution = ref['contributions'][0]
        np.testing.assert_allclose(out['peak_abs_mV'],contribution['peak_abs_mV'],atol=1e-7)
        i = ref['time_ns'].index(ref['sample_ns'])
        np.testing.assert_allclose(out['sample_mV'],contribution['signal_mV'][i],atol=1e-7)
        for x in out['contributions'][1:]:
            assert x['peak_abs_mV'] == 0.
    one = deepcopy(cfg)
    one['sources'] = one['sources'][:1]
    for r in one['receivers']:
        r['couplings'] = r['couplings'][:1]
    from signal_integrity.waveform import solve_waveform
    for r,out,loaded in zip(one['receivers'],solve(one),only):
        old = {**one['sources'][0],**r,**r['couplings'][0], 'action':'waveform',
               'periodic':True,'frequency_kHz':one['frequency_kHz']}
        for key in ('name','phase_deg','couplings'):
            old.pop(key)
        single = solve_waveform(old)
        for key in ('peak_abs_mV','sample_mV','over_limit_ns','baseline_peak_abs_mV','settling_1pct_ns'):
            np.testing.assert_allclose(out[key],single[key],atol=1e-8)
        assert abs(loaded['peak_abs_mV']-out['peak_abs_mV']) > .01
    print('wrapped phase, source reordering, receiver isolation, retained load and legacy equivalence OK')


def symmetry_and_limits():
    cfg = config()
    driver = cfg['sources'][0]
    cfg['sources'] = [driver,dict(driver,name='opposite',swing_V=-24.,current_A=-5.)]
    for row in cfg['receivers']:
        row['couplings'] = [dict(row['couplings'][0]) for _ in range(2)]
    for out in solve(cfg):
        assert out['contributions'][0]['peak_abs_mV'] > 1.
        assert out['peak_abs_mV'] < 1e-10 and out['over_limit_ns'] == 0
        assert out['first_exceeded_ns'] is None

    # At 50% duty, identical rise and fall, capacitive-only disturbance must
    # be antisymmetric every half cycle even when tau vastly exceeds T.
    cfg = config()
    cfg.update(frequency_kHz=1e5)
    for src in cfg['sources']:
        src.update(phase_deg=0.,swing_V=1.,current_A=0.,rise_ns=.001,fall_ns=.001,
                   current_rise_ns=.001,current_fall_ns=.001,delay_ns=0.,duty_pct=50.)
    for r in cfg['receivers']:
        r.update(sample_ns=0.,filter_ohm=0.,filter_pF=0.,input_pF=1e7,receiver_ohm=1e9)
        for link in r['couplings']:
            link.update(cm_pF=1e6)
    # The second receiver sees a short time constant and a subnormal Rf.
    cfg['receivers'][1].update(receiver_ohm=1e-4,input_pF=1e-5,filter_ohm=1e-310)
    for link in cfg['receivers'][1]['couplings']:
        link.update(cm_pF=1e-4)
    for r,row in zip(cfg['receivers'],solve(cfg)):
        cm = sum(x['cm_pF'] for x in r['couplings'])
        tau = r['receiver_ohm']*(cm+r['input_pF'])*.001
        target = (r['receiver_ohm']*cm/.001)*(-math.expm1(-.001/tau))/(1+math.exp(-5./tau))
        np.testing.assert_allclose([row['max_mV'],row['min_mV']],[target,-target],rtol=1e-8,atol=1e-9)
    print('signed cancellation, half-cycle antisymmetry and extreme RC OK')


def matrix_limits():
    # Exercise the largest supported 6 x 6 input, including defaults.
    cfg = config()
    for i in range(3):
        cfg['sources'].append(dict(cfg['sources'][i],name=f'PWM_{i}',phase_deg=-60.*(i+1)))
    for i in range(4):
        cfg['receivers'].append(dict(cfg['receivers'][i%2],name=f'ADC_{i}'))
    for row in cfg['receivers']:
        row['couplings'] = [dict(c) for c in row['couplings']*2]
        for link in row['couplings']:
            del link['coupling_before_pct']
        for key in ('filter_ohm','filter_pF','filter_cap_side'):
            del row[key]
    rows = solve(cfg)
    for row in cfg['receivers']:
        row.update(filter_ohm=0., filter_pF=0., filter_cap_side='input')
        for link in row['couplings']:
            link['coupling_before_pct'] = 100.
    for before,after in zip(rows,solve(cfg)):
        np.testing.assert_allclose(before['total_mV'],after['total_mV'],atol=1e-10)
    print('6 x 6 simultaneous sources/receivers and omitted filters OK')


def mixed_frequency():
    from signal_integrity.waveform import solve_waveform
    # V now repeats every 400 ns. Its 324 degree phase starts the voltage
    # edge at 360 ns and the delayed current edge at 377 ns, both wrapping.
    cfg = config()
    cfg['sources'][1]['frequency_kHz'] = 2500.
    def twice(pair):
        return [shape+[(t+200,v) for t,v in shape[1:]] for shape in pair]
    table_v = ([(0,1),(80,1),(90,0),(360,0),(385,1),(400,1)],
               [(0,1),(97,1),(118,0),(377,0),(389,1),(400,1)])
    tables = [twice(TABLES[0]),table_v,twice(TABLES[2])]
    for r in cfg['receivers']:
        r.update(sample_ns=391.25,filter_extra_pF=17.5)
    report = solve_waveform(cfg)
    assert report['mixed_frequency'] and report['period_ns']==400.
    assert [s['cycles'] for s in report['sources']]==[2,1,2]
    assert [s['period_ns'] for s in report['sources']]==[200.,400.,200.]
    rows = solve(cfg)
    compare_reference(cfg,rows,tables)
    for r in rows:
        assert r['period_ns']==400. and r['peak_ns']>200.
        assert all(all(branch[k]==v for k,v in source.items())
                   for branch,source in zip(r['contributions'],report['sources']))
    # Verify C-R-C side selection and the unchanged unfiltered reference.
    switched = deepcopy(cfg)
    for r in switched['receivers']:
        r['filter_pF'],r['filter_extra_pF'] = r['filter_extra_pF'],r['filter_pF']
        r['filter_cap_side'] = 'input' if r['filter_cap_side']=='source' else 'source'
    assert solve(switched) == rows
    bare = deepcopy(cfg)
    for r in bare['receivers']:
        for key in ('filter_ohm','filter_pF','filter_extra_pF','filter_cap_side'):
            del r[key]
    for raw,row in zip(solve(bare),rows):
        for metric in ('peak_abs_mV','sample_mV','first_exceeded_ns','over_limit_ns','settling_1pct_ns'):
            np.testing.assert_allclose(row['baseline_'+metric],raw[metric],atol=1e-8)
    print('Mixed 5 / 2.5 / 5 MHz, separate shunt capacitors, late peak and periodic sample OK')


def decimal_periods():
    from signal_integrity.waveform import solve_waveform
    cfg = config()
    assert solve_waveform(cfg)['mixed_frequency'] is False
    redundant = deepcopy(cfg)
    redundant['sources'][1]['frequency_kHz'] = 5000.
    assert solve_waveform(redundant)==solve_waveform(cfg)
    # Unused default must have no effect on the beat. 19.8/20 kHz repeat
    # after 99/100 cycles, respectively, and never just after a 20 kHz period.
    for src,f in zip(cfg['sources'],[19.8,20.,19.8]):
        src['frequency_kHz'] = f
    cfg['receivers'] = cfg['receivers'][:1]
    cfg['receivers'][0]['sample_ns'] = 5_000_000.
    r = solve_waveform(cfg)
    assert r['period_ns']==5_000_000. and [s['cycles'] for s in r['sources']]==[99,100,99]
    row = r['receivers'][0]
    np.testing.assert_allclose(row['sample_mV'],row['total_mV'][0],atol=1e-7)
    for src in cfg['sources']:
        src['frequency_kHz'] = 20.
    cfg['receivers'][0]['sample_ns'] = 50_000.
    r = solve_waveform(cfg)
    assert not r['mixed_frequency'] and r['period_ns']==50_000.
    print('Explicit same-rate sources and exact decimal beat OK')


def separated_timescales():
    # At 1 and 1.5 Hz the leading edges coincide at 0. The first falling edge
    # of the slower source is isolated. Subtracting absolute double times near t=2 s would lose
    # significant digits of the 1 ps ramps, biasing their integrated charge.
    from signal_integrity.waveform import solve_waveform
    cfg = config()
    cfg['sources'] = cfg['sources'][:2]
    for s,f in zip(cfg['sources'],(.001,.0015)):
        s.update(frequency_kHz=f,swing_V=24.,current_A=0.,rise_ns=.001,fall_ns=.001,
                 delay_ns=0.,phase_deg=0.,duty_pct=50.)
    cfg['receivers'] = cfg['receivers'][:1]
    link = dict(cm_pF=.2,mutual_nH=0.,transfer_mOhm=0.)
    cfg['receivers'][0].update(couplings=[link,link],receiver_ohm=1000.,input_pF=45.,
                               filter_ohm=0.,filter_pF=0.,sample_ns=500_000_000.001)
    out = solve_waveform(cfg)['receivers'][0]
    v = 1000*.2*24/.001*(-math.expm1(-.001/45.4))
    np.testing.assert_allclose([out['max_mV'],out['min_mV'],out['sample_mV']],
                               [2*v,-v,-v],rtol=1e-12)
    print('1 ps edges in a 2 s beat, induced mV',out['max_mV'],out['min_mV'])


def invalid():
    from signal_integrity.waveform import solve_waveform
    def reject(c):
        try:
            solve_waveform(c)
        except ValueError:
            return
        raise AssertionError('invalid multi configuration accepted')
    cfg = config()
    for bad in (dict(periodic=False),dict(periodic=1),dict(frequency_kHz=0.),
                dict(sources=[]),dict(receivers=[]),dict(sources=[None]),
                dict(receivers=[dict(name=str(i)) for i in range(7)])):
        reject(dict(cfg,**bad))
    for path,field,value in [
        (('sources',0),'phase_deg',361.),(('sources',1),'phase_deg',math.nan),
        (('sources',0),'frequency_kHz',False),(('sources',0),'frequency_kHz',math.nan),
        (('sources',0),'frequency_kHz',0.),(('sources',0),'frequency_kHz',100001.),
        (('sources',1),'frequency_kHz',4999.99),(('sources',1),'delay_ns',201.),
        (('sources',1),'frequency_kHz',20000.),  # current or voltage edge won't fit
        (('sources',0),'name',' V '),(('receivers',1),'name',''),
        (('receivers',0),'couplings',[]),(('receivers',0),'couplings',[{},None,{}]),
        (('receivers',0),'sample_ns',201.),(('receivers',0),'filter_pF',-1.),
        (('receivers',0),'filter_extra_pF',-1.),(('receivers',1),'filter_extra_pF',math.inf),
        (('receivers',1,'couplings',0),'coupling_before_pct',100.1),
        (('receivers',1,'couplings',2),'mutual_nH',True),
        (('receivers',0,'couplings',2),'transfer_mOhm',math.inf),
        (('receivers',0,'couplings',1),'cm_pF',-1.)]:
        test = deepcopy(cfg)
        obj = test
        for key in path:
            obj = obj[key]
        obj[field] = value
        reject(test)
    # 300 + 301 + 300 cycles fit the source budget but exceed the combined
    # edge/receiver budget. Reject explicitly, without cropping the trace.
    excessive = config()
    for s,f in zip(excessive['sources'],(300.,301.,300.)):
        s['frequency_kHz'] = f
    excessive['receivers'] = [dict(excessive['receivers'][0],name=str(j)) for j in range(6)]
    with np.testing.assert_raises_regex(ValueError,'分段数'):
        solve_waveform(excessive)
    print('invalid source, phase, frequency, receiver and coupling rejection OK')


def checks():
    cfg = config()
    rows = solve(cfg)
    compare_reference(cfg,rows)
    comparisons(cfg,rows)
    mixed_frequency()
    decimal_periods()
    separated_timescales()
    invalid()
    matrix_limits()
    symmetry_and_limits()
    print('PASS multi-PWM periodic nodal integration and regression')


if __name__ == '__main__':
    checks()
