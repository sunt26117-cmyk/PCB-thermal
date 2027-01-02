"""Native Windows integration acceptance; no fake CUDA, no admission overrides.
Use the desktop Python with PCB_THERMAL_NATIVE_64BIT=1 and trusted CUDA DLLs.
The synthetic slot board exercises the original conservative quadtree route.
--public-board exercises the repo BLDC smart-board regular-fine selection.
"""
import argparse
import json
from time import perf_counter
import numpy as np
import engine
from verify_thermal_board import small
from verify_submodel import _wrap_gerber, _gerber_rect, _make_outline_gerber


def project(mode):
    d=small(); w,h=80.,50.
    foil=_wrap_gerber([_gerber_rect(0,0,w,h)])
    d.update(width=w,height=h,cell=.5,rasterMM=.025,cu=[35]*4,gaps=[.45,.45,.56],
             files=[dict(name=n,text=foil) for n in ('top.gtl','inner1.g2','inner2.g3','bottom.gbl')],
             edge=dict(name='board.gko',text=_make_outline_gerber([(0,0),(w,0),(w,h),(0,h)])),
             environment={'mode':'bare'},fields=False,runMode=mode,hybrid_primary=False,
             sources=[['Q',1,40,25,2,2,.1]],probes=[['P',1,40,25,1,1],['P2',1,45,25,1,1]])
    d['submodel'].update(fine_cell_mm=.25,window_strategy='full_board',reuse_cache=False)
    return d


def compare(d, require_tree):
    t=perf_counter();a=engine.run(d);cpu=perf_counter()-t
    t=perf_counter();b=engine.run(dict(d,pure_thermal_backend='cudss_tree'));gpu=perf_counter()-t
    info=b['pure_thermal_backend'];stats=info.get('tree_backend',info.get('backend',{}).get('thermal',{}))
    actual=stats.get('actual');node_count=b['nodes']
    print(json.dumps(dict(mode=d['runMode'],cpu_s=cpu,gpu_s=gpu,nodes=node_count,
                          mesh=b['refinement_status'],gpu=info,peak_C=b['peak_ref_C'],
                          balance_W=b['balance'],transient_balance_W=b.get('transient_balance_W'))),flush=True)
    assert a['refinement_status']==b['refinement_status'] and a['nodes']==node_count
    if require_tree:assert b['refinement_status']=='quadtree'
    for key in ('steady','t','z'):
        np.testing.assert_allclose(a[key],b[key],rtol=1.e-7,atol=1.e-6)
    assert abs(a['peak_ref_C']-b['peak_ref_C'])<=.001
    assert info['eligible'] and actual in ('gpu','mixed','cudss') and not stats.get('fallback') and not stats.get('fallbacks'), info
    if require_tree:assert stats['gpu_calls']>0

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--public-board',action='store_true');cli.add_argument('--mode',choices=('steady','pulse','both'),default='both');args=cli.parse_args()
    for mode in (('steady','pulse') if args.mode=='both' else (args.mode,)):
        if args.public_board:
            from benchmark_auto_hybrid import project as bldc
            d=bldc(False);d.update(hybrid_primary=False,auto_hybrid=False,fields=False,runMode=mode,heat=.05,steps=4)
            d['submodel'].update(window_strategy='adaptive',margin_mm=100.,fine_cell_mm=.5,reuse_cache=False)
        else:d=project(mode)
        compare(d,not args.public_board)
