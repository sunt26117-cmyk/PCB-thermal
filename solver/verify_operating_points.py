"""Small operating-point, surface flux and resource checks on both sides of the fixes."""
from unittest.mock import patch

import numpy as np

import engine
from electrical.topology import Topology
from nonlinear_step import solve_steady_picard
from physics_nonlinear import apply_nonlinear_state
from snapshot_times import bounded_times
from thermal_ports import extend
from verify_enclosure import METAL, NONLINEAR, SINK
from verify_source_pads import fixture, gerber


def check_limits():
    for limit,status in [(25.007,'converged'),(25.004,'limit_exceeded')]:
        r = solve_steady_picard(
            np.zeros(1),np.ones(1),dict(maxIter=1,relax=.5,tolT=.02,tLimitC=limit),
            25.,lambda t,i:dict(theta_new=np.array([.01]),powers=np.ones(1)))
        assert r['status']==status and r['peak_C']==25+r['theta'][0]==25.005
    # Give the accepted first backward-Euler half-step a hotter board
    # than the outer endpoint. No fictitious extra curve frames.
    d = fixture()
    d['nonlinear'] = dict(enabled=False,tLimitC=75)
    d['sources'][0][6] = .01
    real = engine.advance_linear_cn_step
    def observed(*a,**kw):
        end,mid,res=real(*a,**kw)
        if kw['startup']:
            mid=mid.copy()
            mid[0,0]=50.00001
        return end,mid,res
    with patch.object(engine,'advance_linear_cn_step',observed):
        r=engine.run(d)
        assert r['verdict']=='exceeded' and r['transient_board_peak_C']>75
        assert r['transient_board_peak_s'] == .5*r['t'][1]
    print('PASS accepted steady, injected startup half-step and unrounded limit')


def check_k():
    d=gerber()
    d['sources'][0][1]=2
    d['nonlinear']=dict(enabled=True,copperK=dict(enabled=True,level=2,kRef=398.,aK=-.13,tRef=25.))
    ctx=engine.prepare(d)
    net=ctx['net']
    state=ctx['base_state']
    values=[]
    for x in (0,12):
        temp=np.full((2,16,24),25.)
        temp[1,:,x:x+12]=125.
        apply_nonlinear_state(net,state,temp,d)
        values.append(net._imported_faces()[1][0][6,[4,-5]])
        symmetry=net.K-net.K.T
        assert not symmetry.nnz or abs(symmetry).max()<1.e-12*abs(net.K).max()
    np.testing.assert_allclose(values[0],values[1][::-1],rtol=1.e-10)
    assert values[0][0]<values[0][1]
    np.testing.assert_allclose(np.diff(values[0]),100*.13*35e-6,rtol=1.e-5)
    print('PASS swapped hot regions, imported bottom copper Gx',np.asarray(values).tolist())
    d=fixture()
    d.update(runMode='steady', nonlinear=dict(enabled=False,deductTimOcclusion=True))
    ref=engine.run(d)['steady']
    d['nonlinear'].update(autoNaturalConv=True,copperK=dict(enabled=True,level=2))
    result=engine.run(d)['steady']
    np.testing.assert_array_equal(result,ref)
    print('PASS inactive saved models',result)


def check_case_flux():
    d=fixture()
    d.update(heatsinkBlocks=[SINK],environment=dict(METAL,length=30.,width=22.),
             nonlinear=NONLINEAR,fields=True,runMode='steady')
    ctx=engine.prepare(d)
    net=ctx['net']
    apply_nonlinear_state(net,ctx['base_state'],np.full((2,16,24),40.),d,shell_in_C=30.,air_C=32.)
    info=dict(w=24.,h=16.,notes=[])
    K,C,_,_,idx,_=extend(net,d,ctx['Q_unit_board'].copy(),info)
    aux=dict(zip(info['aux_names'],idx))
    rise=np.full(len(C),7.)
    def read():
        return engine._compute_boundary_flux(net,rise,net.problem.board,25.,aux)
    keys=['top_W','bottom_W','side_W','heatsink_W']
    assert all(read()[key]==0 for key in keys)
    rise[aux['Air']]=3.
    rise[aux['Shell_in']]=5.
    rise[aux['HS_Shared']]=10.
    flux=read()
    assert flux['heatsink_W']<0
    # Compare against the actual matrix couplings, not a second use of
    # the face bookkeeping. Discard pinned rows and boundary capacitors.
    apply_nonlinear_state(net,ctx['base_state'],np.full((2,16,24),32.),d,shell_in_C=30.,air_C=28.)
    K,*_=extend(net,d,ctx['Q_unit_board'].copy(),info)
    ref=sum(float((-K[:net.C.size,j].sum())*(7.-rise[j])) for j in idx)
    assert abs(sum(flux[k] for k in keys)-ref)<2.1e-4
    print('PASS case air, inner wall and hot dynamic block',flux,'matrix',ref)
    assert engine.run(d)['boundary_flux']
    import submodel
    from verify_window_physics import payload
    runs=[]
    for mode in ('steady','pulse'):
        case=payload(mode)
        case.update(fields=True,nonlinear=NONLINEAR)
        runs.append(submodel.run_submodel_ui(case)['boundary_flux'][0][0])
    assert runs[0]==runs[1],runs
    print('PASS steady frame unchanged after a variable-film pulse', runs[1])


def check_bounds():
    times,cut=bounded_times(1e6,1e-310,{.123:'edge'},32)
    assert len(times)==32 and cut and .123 in times and times[-1]==1e6
    times,cut=bounded_times(.75,.25,{.5:'edge'},4)
    assert times==[0.,.25,.5,.75] and not cut
    # Ensure the first large allocation never takes place.
    net=engine.prepare(fixture())['net']
    with patch('electrical.topology.np.arange',side_effect=AssertionError('late budget guard')):
        try:
            Topology(net.problem,{},dict(pixel_mm=.00001))
        except ValueError as e:
            assert '预算' in str(e)
        else:
            raise AssertionError('missing budget guard')
    print('PASS bounded snapshot times and pre-allocation pixel guard')


if __name__=='__main__':
    check_limits()
    check_k()
    check_case_flux()
    check_bounds()
