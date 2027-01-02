"""Off-centre TIM on a nonuniformly heated full-foil Gerber pair."""
from copy import deepcopy

import numpy as np

import engine
from verify_p3_enclosure_oracle import fixture


def run(d, pitch, steps=8):
    case = dict(d,steps=steps)
    if pitch:
        case['independent_thermal'] = dict(pitch_mm=pitch)
    else:
        del case['independent_thermal']
    r = engine.run(case)
    if pitch:
        info = r['independent_thermal']
        assert not info['fallback']
        assert info['peak_energy_error_J'] < 1.e-7
        assert abs(info['boundary_frames'][0]['ambient_W']-.25) < 1.e-7
        assert len(info['boundary_frames'])==1+steps
        assert len(info['contacts'])==2
    assert r['aux_names']==['Tj_Q','HS_A','Air','Shell_in','Shell_out']
    values = np.array([r['aux_steady'][0][0],r['aux'][-1][0][0],r['z'][-1][0][0]])
    print(pitch or 'FVM',steps,values)
    return values


def check():
    d=fixture('metal',True)
    d['sources']=[['Q',1,4.,4.,3.,3.,.25]]
    d['packages']={'Q':[[1.5,.12]]}
    d['cell']=.2
    b=d['heatsinkBlocks'][0]
    b.update(tim_k=2.,tim_thick_mm=1.,tim_contact_r=125.,
             pads=[[1,8.3,4.,2.,4.,1600.],[1,5.9,4.,1.,3.,1600.]])
    grid = [run(d,p) for p in (1.2,.6,.4,.3)]
    reference = run(d,None)
    np.testing.assert_allclose(grid[-1],reference,rtol=.1)
    assert np.linalg.norm(grid[-1]-grid[-2]) < np.linalg.norm(grid[1]-grid[0])
    trace = np.array([run(d,.6,n) for n in (4,8,16,32)])
    assert np.all(np.diff(abs(np.diff(trace[:,1])))<0)
    for t,k,rc in [(1.,2.,1.e6),(.2,10.,0.),(1.,1.,125.)]:
        trial=deepcopy(d)
        blk=trial['heatsinkBlocks'][0]
        blk.update(tim_thick_mm=t,tim_k=k,tim_contact_r=rc)
        for pad in blk['pads']:
            pad[-1]=1.e6/(1000*t/k+rc)
        v=run(trial,.6)
        assert (v[0]>grid[1][0]) == (pad[-1]<1600.)
    print('PASS refinement, FVM comparison, high/low contact R and TIM t/k')


if __name__=='__main__':
    check()
