"""Directed DC return matrix regression. Run python -B solver/verify_si_returns.py."""
import json
import math
from unittest.mock import patch

import numpy as np
import shapely as s

import engine
from signal_integrity import ground
from signal_integrity.return_matrix import solve_returns
from verify_si_geometry import payload
from verify_si_ground import copper, point, reject


def drive(name,a,b,**kwargs):
    return dict(id=name,source=a,sink=b,**kwargs)


def probe(name,a,b):
    return dict(id=name,positive=a,negative=b)


def compare_columns(data,board,cfg):
    with patch.object(ground,'_unit',wraps=ground._unit) as unit:
        result=solve_returns(data,board,cfg)
        assert unit.call_count==len(cfg['drives'])
    json.dumps(result,allow_nan=False)
    assert result['drive_ids']==[v['id'] for v in cfg['drives']]
    assert result['probe_ids']==[v['id'] for v in cfg['probes']]
    ref=[]
    for p in cfg['probes']:
        row=[]
        for d in cfg['drives']:
            obj=dict(cfg,positive=p['positive'],negative=p['negative'],
                     source=d['source'],sink=d['sink'],current_A=1.)
            solved=ground.solve_ground(data,board,obj)
            col=result['drives'][len(row)]
            assert col['nodes']==solved['nodes'] and col['triangles']==solved['triangles']
            assert col['power_error_W'] < 1e-9 and col['kcl_error_A'] < 1e-7
            np.testing.assert_allclose(col['drive_mOhm'],solved['drive_mOhm'],atol=1e-10,rtol=1e-8)
            row.append(solved['transfer_mOhm'])
        ref.append(row)
    np.testing.assert_allclose(result['transfer_mOhm'],ref,atol=1e-10,rtol=1e-8)
    return result


def strip():
    data=dict(cu=[35],plate=20,thick=1.6)
    board=copper(s.box(0,4,20,6))
    left,right=[point(x,w_mm=.2,h_mm=2) for x in (.1,19.9)]
    pos,neg=point(6),point(14)
    probes=[probe('forward',pos,neg),probe('backward',neg,pos),
            probe('zero',pos,pos),probe('shorter',pos,point(8))]
    src=drive('forward',left,right,current_A=2)
    drives=[src,drive('opposite',right,left,current_A=-3),
            drive('early exit',left,point(4,w_mm=.2,h_mm=2),current_A=5)]
    cfg=dict(action='returns',net='GND',drives=drives,probes=probes)
    res=compare_columns(data,board,cfg)
    expected=np.outer([1.,-1.,0.,.25],[1.,-1.,0.])*1.724e-8*.008/(.002*35e-6)*1e3
    np.testing.assert_allclose(res['transfer_mOhm'],expected,atol=1e-10,rtol=1e-8)
    np.testing.assert_allclose(res['offset_mV'],expected @ [2.,-3.,5.],atol=1e-10,rtol=1e-8)
    def solve(**kw):
        return solve_returns(data,board,dict(cfg,**kw))
    assert solve(drives=[src,drive('unknown',right,left)])['offset_mV'] is None
    assert solve(drives=[dict(src,current_A=0.)])['offset_mV']==[0.]*4
    anti=solve(drives=[src,drive('reverse',right,left,current_A=2)])
    np.testing.assert_allclose(anti['offset_mV'],0.,atol=1e-10)
    np.testing.assert_allclose(solve(temperature_C=80)['transfer_mOhm'],
                               expected*(1+.00393*60),atol=1e-10,rtol=1e-8)
    for kw,message in [
        (dict(includes_return_impedance=True),'重复'),(dict(z_matrix=[]),'重复'),
        (dict(drives=[dict(src,includes_return_impedance=True)]),'重复'),
        (dict(current_A=5),'逐列'),(dict(drives=[src,src]),'编号'),
        (dict(drives=[dict(src,current_A=float('nan'))]),'回流变化'),
        (dict(drives=[dict(src,current_A=True)]),'回流变化'),
        (dict(drives=[dict(src,sink=left)]),'重叠'),
        (dict(drives=[]),'激励'),(dict(probes=[]),'探针'),
        (dict(probes=[dict(probes[0],negative='unknown')]),'唯一命中'),
        (dict(probes=[dict(probes[0],id=' ')]),'编号'),
        (dict(net='wrong'),'单一铜网')]:
        reject(lambda:solve(**kw),message)
    broken=copper(s.union_all([s.box(0,4,9.9,6),s.box(10.1,4,20,6)]))
    reject(lambda:solve_returns(data,broken,cfg),'未导通')
    print('PASS directed rows/columns, unit solves, passive probes, changed sink, sum, validation')


def through_hole():
    board=dict(payload(),cu=[35,35],plate=20,thick=1.6)
    cfg=dict(action='returns',net='A',drives=[drive('ab','J_1','K_1',current_A=2.)],
             probes=[probe('ab','J_1','K_1'),probe('ba','K_1','J_1')])
    def api(opts):
        return engine.run(dict(board,signal_integrity=opts))['signal_integrity']
    r=api(cfg)
    assert r['action']=='returns' and r['via_count']==1
    ref=1.724e-5*1.565/(math.pi*(.5-.02)*.02)*1000
    np.testing.assert_allclose(r['transfer_mOhm'],[[ref],[-ref]],rtol=1e-8)
    r['drives'][0]['source']['x']=-99
    r['transfer_mOhm'][0][0]=999
    again=api(dict(cfg,drives=[drive('inverted','K_1','J_1',current_A=3.)]))
    assert again['geometry_reused'] and again['drives'][0]['sink']['x']>=0
    np.testing.assert_allclose(again['offset_mV'],[-3.*ref,3.*ref],rtol=1e-8)
    reject(lambda:api(dict(cfg,drives=[drive('a','J_2','K_1')])), '唯一命中')
    print('PASS real API, plated barrel resistance and geometry-only cache')


if __name__=='__main__':
    strip()
    through_hole()
