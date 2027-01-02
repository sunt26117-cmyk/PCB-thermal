"""Independent local native acceptance. No board or temperature files are uploaded."""
import argparse, json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import engine
from pcbthermal.memory import peak_rss_bytes
from verify_pcb2_large import payload

def physical_digest(view):
    h=sha256()
    for k in ('xy','tri','quad'):
        a=np.asarray(view[k])
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def pcb2(board, route, out):
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',
             mixed_backend='direct' if route=='cpu' else 'cudss',fields=True)
    d['electrical']['retain_cudss_slots']=(route=='retained')
    d['submodel']=dict(d.get('submodel') or {},reuse_cache=False)
    t=perf_counter(); r=engine.run(d); elapsed=perf_counter()-t
    ms=r['mixed_mesh']; er=r['electrical']; stats=ms['backend']; window=r['auto_hybrid']['windows'][0]['thermal']
    assert ms['active'] and er['resolved']
    actuals={}
    for kind in ('thermal','electric'):
        v=stats[kind]
        actuals[kind]={k:v.get(k) for k in ('actual','calls','factors','reuses','fallbacks','max_relative_residual','gpu')}
        assert v['calls']>0 and not v['fallbacks'], (kind,v)
        if route!='cpu':assert v['actual']=='cudss', (kind,v)
    row=dict(route=route,elapsed_s=elapsed,build_s=ms['build_s'],solve_s=ms['solve_s'],rss_mib=peak_rss_bytes()/2**20,
             nodes=r['nodes'],electric_nodes=er.get('electric_nodes'),mesh_sha=physical_digest(window),
             peak_C=r['peak_ref_C'],drop_mV=er['max_drop_mV'],balance_W=r['balance'],
             copper_W=er['copper_W'],power_error_W=er.get('power_error_W'),kcl_A=er.get('kcl_error_A'),
             probe_rise_K=r['steady'],backends=actuals,retained={k:v for k,v in stats.items() if k.startswith('retained_')})
    np.savez_compressed(out.with_suffix('.npz'),temperature=np.asarray(window['temperature_C']))
    out.write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf-8')
    # No private geometry or temperature field returned to the chat.
    print(json.dumps({k:v for k,v in row.items() if k not in ('probe_rise_K','backends','mesh_sha')},allow_nan=False),flush=True)
    print(json.dumps({kind:{k:v for k,v in b.items() if k!='gpu'} for kind,b in actuals.items()}),flush=True)

def public_probe(route,out):
    from benchmark_auto_hybrid import project
    d=project(False)
    d.update(hybrid_primary=False,auto_hybrid=False,fields=False,runMode='pulse',heat=2.,cool=0.,steps=12,
             snapshotStep=.1,sources=[['Q1',1,7.5,47.5,3.,3.,1.]],
             probes=[['P0',1,7.5,47.5,1.,1.],['P10',1,17.5,47.5,1.,1.]])
    d['submodel'].update(window_strategy='adaptive',margin_mm=100.,fine_cell_mm=.5,reuse_cache=False)
    if route!='cpu': d['pure_thermal_backend']='cudss_tree'
    if route=='retained':d['retain_cudss_slots']=True
    t=perf_counter();r=engine.run(d);elapsed=perf_counter()-t
    z=np.asarray(r['z']);times=np.asarray(r['t']);assert z.shape==(len(times),1,2),z.shape
    assert times[0]==0 and np.isclose(times[-1],2.)
    sample=[.1,.5,1.,2.]
    rises=np.interp(sample,times,z[:,0,1])
    row=dict(route=route,elapsed_s=elapsed,mesh=r['refinement_status'],nodes=r['nodes'],rss_mib=peak_rss_bytes()/2**20,
             probe='top-layer average over 1x1 mm, centre 10 mm from 1 W source centre',
             sample_s=sample,rise_K=rises.tolist(),time_s=times.tolist(),z_K=z.tolist(),peak_C=r['transient_board_peak_C'],
             balance_W=r.get('transient_balance_W'),gpu=r.get('pure_thermal_backend'))
    if route!='cpu':
        gpu=row['gpu']; assert gpu['eligible']
        st=gpu.get('tree_backend',gpu.get('backend',{}).get('thermal',{}))
        assert st.get('actual') in ('gpu','cudss') and not st.get('fallback') and not st.get('fallbacks'),st
    out.write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in row.items() if k not in ('time_s','z_K','gpu')},allow_nan=False),flush=True)
    if row['gpu']: print(json.dumps(row['gpu'],allow_nan=False),flush=True)

def ampacity(board, route, out):
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',
             mixed_backend='direct' if route=='cpu' else 'cudss',fields=False)
    d['submodel']=dict(d.get('submodel') or {},reuse_cache=False)
    d['nonlinear']['tLimitC']=150.
    d['electrical'].update(action='ampacity',drop_limit_mV=25.,
                           retain_cudss_slots=(route=='retained'),
                           search=dict(max_A=12.,tolerance_A=.5,max_trials=10,response_model=True))
    t=perf_counter();r=engine.run(d);elapsed=perf_counter()-t
    er=r['electrical']; ms=r['mixed_mesh']; b=er['ampacity']; stats=ms['backend']
    row=dict(route=route,elapsed_s=elapsed,build_s=ms['build_s'],solve_s=ms['solve_s'],
             rss_mib=peak_rss_bytes()/2**20,nodes=ms['thermal_nodes'],ampacity={k:b.get(k) for k in
             ('status','reason','lower_A','upper_A','allowable_A','trials','response_model')},
             backend=stats)
    out.write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in row.items() if k not in ('ampacity','backend')},allow_nan=False),flush=True)
    print(json.dumps({k:v for k,v in row['ampacity'].items() if k not in ('trials','response_model')},allow_nan=False),flush=True)
    for kind in ('thermal','electric'):
        v=stats[kind];print(kind,{k:v.get(k) for k in ('actual','calls','factors','reuses','fallbacks')},flush=True)
        assert v['calls']>0 and not v['fallbacks'], (kind,v)
        if route!='cpu':assert v['actual']=='cudss', (kind,v)
    print('shared VRAM diagnostics',{k:v for k,v in stats.items() if k.startswith('retained_')},flush=True)
    assert b['status']=='bracketed' and 0<b['upper_A']-b['lower_A']<=.5
    assert all(t['resolved'] for t in b['trials'])

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--case',choices=['pcb2','public','ampacity'],required=True)
    p.add_argument('--board',type=Path);p.add_argument('--route',choices=['cpu','gpu','retained'],required=True)
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if a.case=='pcb2': pcb2(a.board,a.route,a.out)
    elif a.case=='ampacity':ampacity(a.board,a.route,a.out)
    else: public_probe(a.route,a.out)

