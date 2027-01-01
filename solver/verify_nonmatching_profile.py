"""Profile the accepted strict-circle P3 configuration without changing it."""
import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from threading import Event,Thread
from time import perf_counter
from unittest.mock import patch
import psutil
from adaptive import nonmatching_direct as direct,nonmatching_heat as overlap
from adaptive import nonmatching_repair as repair,mixed_board as mb,nonmatching_block as block
from verify_nonmatching_real import run

def profile(out):
    stats=defaultdict(lambda:dict(calls=0,seconds=0.))
    def timed(module,name,key=None):
        fn=getattr(module,name)
        label=key or name
        @wraps(fn)
        def measured(*args,**kwargs):
            start=perf_counter()
            try:return fn(*args,**kwargs)
            finally:
                stats[label]['calls']+=1
                stats[label]['seconds']+=perf_counter()-start
        return patch.object(module,name,measured)
    done=Event()
    proc=psutil.Process()
    rss=[proc.memory_info().rss]
    def sample():
        while not done.wait(.1):
            rss[0]=max(rss[0],proc.memory_info().rss)
    t=Thread(target=sample,daemon=True)
    t.start()
    start=perf_counter()
    try:
        with ExitStack() as stack:
            for mod,n in [(direct,'build_mesh'),(repair,'repair_collinear'),(direct,'operators'),
                          (direct,'copper_fill'),(direct,'assemble_overlap'),(overlap,'_quadrature'),
                          (overlap,'_basis'),(direct,'from_board'),(direct,'assemble_slots'),
                          (mb,'_control_mesh'),(direct,'compact_layer_arcs'),(block,'solve_block_cg')]:
                stack.enter_context(timed(mod,n))
            run(1.2,out,compact=True,block=True,controls=True,arcs=True,fast_match=True)
    finally:
        done.set();t.join()
        report=dict(elapsed_s=perf_counter()-start,peak_rss_MiB=rss[0]/2**20,
                    inclusive_function_times=dict(stats))
        outfile=out.with_name(out.stem+'_timings.json')
        if outfile.exists():raise ValueError('Refusing to overwrite prior profiling data')
        outfile.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if any(a.out.with_suffix(x).exists() for x in ('.png','.npz','.json')):p.error('use a new output path')
    profile(a.out)

