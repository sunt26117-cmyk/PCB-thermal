"""Two electrically independent copper rails on one thermally coupled board."""
import base64
from copy import deepcopy
from types import SimpleNamespace as S
import numpy as np
from electrical.coupling import JouleLoad
from verify_electrical import fixture, run, rejects


def rails():
    d, cfg = fixture()
    cfg.update(maps=True, current_A=4., rects=[dict(cfg['rects'][0], y_mm=y) for y in (7.,3.)])
    cfg['ports'] = [dict(p, y_mm=7.) for p in cfg['ports']]
    cfg['additional_networks'] = [dict(name='第二路', current_A=8.,
                                    ports=[dict(p, y_mm=3.) for p in reversed(cfg['ports'])])]
    return d, cfg


def independent():
    d, cfg = rails()
    group = run(d)
    assert 'effective_mOhm' not in group and len(group['networks']) == 2
    assert group['kcl_error_A'] < 1e-8 and group['power_error_W'] < 1e-9
    for key in ('J_A_mm2','drop_mV','copper_W'):
        actual = np.frombuffer(base64.b64decode(group['fields'][key]), '<f4')
        assert np.isfinite(actual).all() and len(actual)==8000
        for i, amp in enumerate((4., 8.)):
            single = deepcopy(d)
            e = single['electrical']
            extra = e.pop('additional_networks')[0]
            if i:
                e.update(extra)
            ref = run(single)
            row = group['networks'][i]
            assert abs(row['ports'][0]['current_A']-amp) < 1e-8
            for value in ('copper_W','effective_mOhm','drop_mV'):
                np.testing.assert_allclose(row[value], ref[value], rtol=1e-8)
            expected = np.frombuffer(base64.b64decode(ref['fields'][key]), '<f4')
            # Main rail has higher y and therefore comes SECOND in decoded fields.
            np.testing.assert_allclose(actual.reshape(2,-1)[1-i],expected,rtol=1e-6,atol=1e-8)
    a,b = group['networks']
    np.testing.assert_allclose(group['copper_W'],5*a['copper_W'],rtol=1e-8)
    assert group['max_drop_mV']==b['drop_mV']
    print('DC total W, worst mV',group['copper_W'],group['max_drop_mV'])
    cfg['action']='ampacity'
    rejects(d,'多网络')
    cfg['action']='coupled'
    cfg['additional_networks'][0]['ports'] = cfg['ports']
    rejects(d,'同一连通网络')


def coupled():
    for mode in ('board','smart'):
        d,cfg=rails()
        d.update(runMode='pulse',heat=.35,cool=.15,steps=4,fields=False,height=20.)
        cfg.update(action='coupled',thermal_mode=mode,alpha_per_K=.00393,
                   drop_limit_mV=30.,adaptive_mesh=dict(max_level=2))
        e=run(d)
        assert e['thermal_mesh']==('quadtree' if mode=='smart' else 'board')
        assert e['resolved'] and e['exceeded'] and e['first_exceeded']['constraint']=='drop'
        assert e['first_exceeded']['time_s']==0.
        assert abs(e['sample_s']-.35)<1e-10
        assert e['networks'][0]['max_drop_mV']<30<e['networks'][1]['max_drop_mV']
        np.testing.assert_allclose(e['projected_W'],e['copper_W'],atol=1e-12,rtol=0.)
        assert abs(e['copper_W']-sum(x['copper_W'] for x in e['networks'])) < 1e-12
        print(mode,e['thermal_mesh'],e['peak_C'],e['max_drop_mV'],e['copper_W'])
    # Exact linear superposition on an identical regular mesh including the unpowered copper.
    d,cfg=rails()
    d['probes']=[['P',1,10.,7.,1.,1.]]
    d['nonlinear']=dict(enabled=True,relax=1.,tolT=1e-10,tolP=1e-10)
    cfg.update(action='coupled', thermal_mode='board', alpha_per_K=0.)
    import engine
    def probe(data):
        return engine.run(data)['steady'][0][0]
    both=probe(d)
    second=cfg.pop('additional_networks')[0]
    a=probe(d)
    cfg.update(second)
    b=probe(d)
    assert a>0 and b>0
    np.testing.assert_allclose(both,a+b,rtol=1e-8)
    print('probe K',both,a,b)


def midpoint():
    net=S(problem=S(board=S(layers=1)),nx=1,ny=1,dx=.001,dy=.001)
    for refine in (True,False):
        load=JouleLoad(S(cfg=dict(event_locator='high'),barrels=[]),dict(net=net),
                       dict(ambient=25.,fields=False,nonlinear=dict(tLimitC=30.)),1.,event_refine=refine)
        accept=load.attach_tracker({})
        def state(t):
            return np.array([4.+8.*t*(1.-t)])
        stub=S(probe_step=lambda before,t0,tau,*args,**kw:state(t0+tau))
        accept(stub,state(0),state(1),0.,1.,0.,.5)
        load.capture(state(1),1.,{},False)
        result=load.summary(dict(nonlinear_log=dict(converged=True,status='converged')))
        assert result['exceeded'] and result['margin_K']==-1 and result['peak_C']==31.
        assert result['first_exceeded'] and result['thermal_hotspot']['time_s']==.5
        print('midpoint', refine, result['first_exceeded']['time_s'])


def midpoint_drop():
    """Real DC response to a synthetic nonmonotone temperature pulse."""
    import engine
    from electrical.multinet import build_circuit
    from electrical.topology import Topology
    d,cfg=rails()
    cfg.update(action='coupled', alpha_per_K=.00393, event_locator='high',
               drop_limit_mV=40.75)
    d.update(nonlinear=dict(enabled=True, tLimitC=175.))
    ctx=engine.prepare(d,distributed=True)
    c=build_circuit(Topology(ctx['prob'],{},cfg),cfg)
    c.map_to_heat(ctx['net'])
    load=JouleLoad(c,ctx,d,4.)
    def state(t):
        return np.full(ctx['net'].K.shape[0],4.+8.*t*(1.-t))
    stub=S(probe_step=lambda before,t0,tau,*args,**kw:state(t0+tau))
    accept=load.attach_tracker({})
    accept(stub,state(0),state(1),0.,1.,1.,.5)
    assert c.probe_drop(4.,state(0),25.) < 40.75 < load.drop
    assert load.first['constraint']=='drop' and 0.<load.first['time_s']<.5
    print('midpoint drop mV',load.drop,load.first['time_s'])


def constant_and_delayed():
    import engine
    d, cfg = rails()
    ref = run(d)['networks']
    d.update(runMode='pulse', heat=.35, cool=.15, steps=4, height=20.)
    cfg.update(action='coupled', thermal_mode='board', current_profile=[dict(time_s=0., scale=.25)])
    result = run(d)
    assert [n['current_A'] for n in result['networks']] == [1.,8.]
    np.testing.assert_allclose(result['copper_W'], ref[0]['copper_W']/16 + ref[1]['copper_W'])
    for row in (cfg, cfg['additional_networks'][0]):
        row['current_profile'] = [dict(time_s=0., scale=0.), dict(time_s=.175, scale=1.)]
    d['probes'] = [['P',1,10.,7.,1.,1.]]
    cold = engine.run(d)
    assert abs(cold['steady'][0][0]) < 1e-12
    d['sources'] = [['Q1',1,10.,7.,2.,2.,1.]]
    warm = engine.run(d)
    assert warm['steady'][0][0] > 0.
    assert warm['electrical']['peak_C'] > cold['electrical']['peak_C']
    assert all(watts == drop == 0. for t,watts,drop in warm['electrical']['history'] if 0 < t < .175)
    print('constant scale and delayed turn-on with background heat passed')


def profiles():
    # Unaligned switching times deliberately do not coincide with a nominal time step.
    d, cfg = rails()
    ref = run(d)['networks']
    d.update(runMode='pulse', heat=.35, cool=.15, steps=4, height=20.)
    cfg.update(action='coupled', thermal_mode='board', drop_limit_mV=30.,
               current_profile=[dict(time_s=0., scale=.5), dict(time_s=.073, scale=0.)])
    b = cfg['additional_networks'][0]
    b['current_profile'] = [dict(time_s=0., scale=0.), dict(time_s=.123, scale=1.),
                            dict(time_s=.263, scale=0.)]
    for mode in ('board', 'smart'):
        cfg['thermal_mode'] = mode
        result = run(d)
        assert result['first_exceeded']['constraint'] == 'drop'
        np.testing.assert_allclose(result['first_exceeded']['time_s'], .123, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result['max_drop_mV'], ref[1]['max_drop_mV'])
        assert result['copper_W'] == result['projected_W'] == 0.
        assert all(r['current_A'] == r['max_drop_mV'] == 0. for r in result['networks'])
        assert all(not np.frombuffer(base64.b64decode(v), '<f4').any() for v in result['fields'].values())
        history = np.asarray(result['history'])
        assert len(history) and abs(history[-1,0]-.5) < 1e-12
        for edge in (.073, .123, .263, .35):
            assert min(abs(history[:,0]-edge)) < 1e-12
        energy = np.diff(np.r_[0., history[:,0]]) @ history[:,1]
        expected = ref[0]['copper_W']*.25*.073 + ref[1]['copper_W']*.14
        np.testing.assert_allclose(energy, expected, atol=1e-11, rtol=0.)
        print(mode, 'steps, first drop s, energy J', len(history), result['first_exceeded']['time_s'], energy)

    cfg.update(action='ampacity', thermal_mode='board', search=dict(fixed_ratio=True, max_A=6., tolerance_A=.02))
    d['fields'] = False
    for profile in (True, False):
        if not profile:
            d['runMode'] = 'steady'
            del cfg['current_profile'], b['current_profile']
        amp = run(d)['ampacity']
        assert amp['fixed_ratio'] and amp['status'] == 'bracketed'
        target = 30./ref[1]['max_drop_mV']*4.
        assert amp['lower_A'] <= target <= amp['upper_A'] <= amp['lower_A']+.02
        for key in ('lower_A', 'upper_A', 'allowable_A'):
            assert amp['networks'][1][key] == amp[key]*2
        print(d['runMode'], 'joint A', amp['lower_A'], amp['upper_A'], target)
    cfg['search']['max_A'] = 1.
    amp = run(d)['ampacity']
    assert amp['status'] == 'ceiling_reached' and all(n['allowable_A'] is None for n in amp['networks'])
    cfg['search']['max_A'] = 1e6
    rejects(d, '电流上限')
    cfg['search']['fixed_ratio'] = 'yes'
    rejects(d, '固定比例')
    cfg['action'] = 'coupled'
    cfg['current_profile'] = [dict(time_s=0., scale=1.)]
    rejects(d, '单脉冲')
    d.update(runMode='pulse')
    for points, reason in [([(0., 0.)], '关断'), ([(0., 2.)], '倍率'), ([(.1, 1.)], '递增'),
                           ([(0., 1.), (.35, 0.)], '递增'), ([(0.,1.), (1e-13,0.)], '过密')]:
        cfg['current_profile'] = [dict(time_s=t, scale=s) for t,s in points]
        rejects(d, reason)
    for i, row in enumerate((cfg, b)):
        row['current_profile'] = [dict(time_s=0., scale=1.)] + [
            dict(time_s=(i+2*k)*.01, scale=k%2) for k in range(1,10)]
    rejects(d, '合计')


if __name__ == '__main__':
    independent()
    coupled()
    midpoint()
    midpoint_drop()
    constant_and_delayed()
    profiles()
    print('Multi-network and midpoint checks passed')
