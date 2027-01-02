"""Native Windows pure-regular GPU acceptance; requires trusted cuDSS runtime."""
import json
import numpy as np
from time import perf_counter
import engine
from verify_submodel import _base_payload


def run():
    for mode in ('steady','pulse'):
        d=_base_payload(width=60,height=40,cell=.5,run_mode=mode,heat=.1,cool=.02,steps=4)
        d['sources']=[['Q',1,25.,20.,3.,3.,.25]]
        d['probes']=[['P',1,25.,20.,1.,1.],['P2',1,30.,20.,1.,1.]]
        d['fields']=False
        t=perf_counter();a=engine.run(d);cpu_time=perf_counter()-t
        t=perf_counter();b=engine.run(dict(d,pure_thermal_backend='cudss'));gpu_time=perf_counter()-t
        for key in ('steady','t','z'):
            np.testing.assert_allclose(a[key],b[key],rtol=1.e-7,atol=1.e-6)
        info=b['pure_thermal_backend']
        stats=info['backend']['thermal']
        print(json.dumps(dict(mode=mode,eligible=info['eligible'],reason=info['reason'],
                              actual=stats['actual'],fallbacks=stats['fallbacks'],
                              calls=stats['calls_by_backend'],cpu_s=cpu_time,gpu_s=gpu_time,
                              max_probe_delta_K=float(abs(np.asarray(a['steady'])-
                                                        np.asarray(b['steady'])).max()),
                              thermal_stats=stats)),flush=True)
        if not info['eligible'] or stats['actual']!='cudss' or stats['fallbacks']:
            raise RuntimeError('Native pure regular GPU route did not complete')


if __name__=='__main__':run()
