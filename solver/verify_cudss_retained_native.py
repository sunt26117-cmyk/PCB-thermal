"""Native Windows-only acceptance for opt-in retained mixed cuDSS slots.

This must be run on the user's actual GPU, not treated as a portable proof.
No PCB artwork is needed. The same fine operator is checked by both routes.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from time import perf_counter
import json
from adaptive.mixed_backend import Backend


def laplace(n, bump=0.):
    line = sp.diags([-1., 2.1+bump, -1.], [-1,0,1], shape=(n,n))
    return sp.kronsum(line,line,format='csr')


def run(retain):
    backend=Backend('cudss', {'retain_cudss_slots': retain})
    aa=laplace(64); bb=laplace(48); cc=laplace(48,.1)
    rows=[]
    try:
        total=perf_counter()
        for kind,a in [('thermal',aa),('electric',bb),('thermal',aa),
                       ('electric',cc),('thermal',aa),('electric',cc)]:
            true=np.linspace(.05,.5,a.shape[0])
            b=a@true
            t=perf_counter()
            factor=backend.factor(a,kind=kind)
            try:x=factor.solve(b)
            finally:factor.close()
            status=backend.stats[kind]
            # No inference from request or CUDA memory alone.
            if status['actual']!='cudss' or status['fallbacks']:
                raise RuntimeError(f'Native GPU not verified: {kind} {status["fallbacks"]}')
            np.testing.assert_allclose(x,true,rtol=1.e-7,atol=1.e-9)
            rows.append(dict(kind=kind,elapsed_s=perf_counter()-t,
                             max_delta=float(abs(x-true).max())))
        summary=dict(retain=retain,total_s=perf_counter()-total,
            thermal_factors=backend.stats['thermal']['factors'],
            electric_factors=backend.stats['electric']['factors'],
            thermal_reuses=backend.stats['thermal']['reuses'],
            electric_reuses=backend.stats['electric']['reuses'],
            retained_sessions=backend.stats.get('retained_gpu_sessions',0),
            retained_graph_hits=backend.stats.get('retained_gpu_graph_hits',0),
            retained_evictions=backend.stats.get('retained_gpu_evictions',0),
            rows=rows)
        print(json.dumps(summary),flush=True)
        return summary
    finally:backend.close()


if __name__=='__main__':
    baseline=run(False)
    retained=run(True)
    assert retained['retained_sessions']==1
    assert retained['thermal_factors']<baseline['thermal_factors']
    assert retained['electric_factors']<baseline['electric_factors']
