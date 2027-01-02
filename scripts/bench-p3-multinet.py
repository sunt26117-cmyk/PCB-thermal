"""Exercise signed constant networks on a packaged BLDC import. Synthetic drives only."""
from pathlib import Path
import json
import runpy
import time

import numpy as np

desktop = runpy.run_path(str(Path(__file__).with_name('bench-p3-feedback.py')))


def network(name, amps, start, end):
    return dict(name=name, current_A=amps, return_mode='shared', ports=[
        dict(layer=1, x_mm=x, y_mm=y, w_mm=.4, h_mm=.4) for x,y in (start,end)])


def benchmark(base, token, out):
    d, solve = desktop['bldc_case'](base, token)
    a = network('Test-A', 1.5, (26.75,41.15), (22.45,32.25))
    b = network('Test-B', -.75, (17.75,60.55), (13.75,51.25))
    a.update(additional_networks=[b], pixel_mm=.1, cell_mm=.2)
    d['independent_thermal']['dc'] = a
    d['nonlinear'].update(enabled=True, relax=.5, maxIter=60, powerModels={
        'U1':dict(kind='mos_split', tempNode='Junction', pCond=.8, pSw=.15,
                  pOther=.05, tRef=25., alpha=.004)})
    for n in [a,b]:
        p = n['ports'][0]
        d['probes'].append([n['name'],1,p['x_mm'],p['y_mm'],.5,.5])
    records = []
    for sign in (1,-1):
        a['current_A'], b['current_A'] = sign*1.5, -sign*.75
        start = time.perf_counter()
        r, fields = solve('run',d)
        wall = time.perf_counter()-start
        st = r['independent_thermal']
        assert not st['fallback'] and fields and st['display_mesh']['available']
        assert not any(st['job_cache'][k] for k in ('retained','mesh_reused','factor_reused'))
        assert len(st['layer_controls'])==4 and r['aux_names'][0]=='Tj_U1'
        f = st['feedback']['frames'][0]
        assert max(f['kcl_error_A'],f['balance_W'],f['residual_W'],f['power_error_W'])<1.e-7
        assert len(f['networks'])==2
        for cfg, row in zip([a,b],f['networks']):
            assert row['name']==cfg['name'] and row['joule_W']>0.
            np.testing.assert_allclose(row['port_A'], np.array([1.,-1.])*cfg['current_A'],atol=1.e-8)
            np.testing.assert_allclose(row['joule_W'],np.dot(row['port_A'],row['port_V']),rtol=1.e-8)
        np.testing.assert_allclose([f['terminal_W'],f['branch_W'],r['power_W'][0]-f['source_W'][0]],
                                   f['joule_W'],rtol=1.e-8)
        rise = np.r_[r['steady'][0],r['aux_steady'][0]]
        np.testing.assert_allclose(f['source_W'],[1.+.0032*rise[3]],rtol=1.e-8)
        mesh = [x['sha256'] for x in st['display_mesh']['layers']]
        if records:
            assert records[0]['layers_sha256']==mesh
            np.testing.assert_allclose(rise, records[0]['rise_K'],rtol=1.e-8,atol=1.e-9)
            for rev, normal in zip(f['networks'],records[0]['frame']['networks']):
                np.testing.assert_allclose(rev['port_V'],-np.array(normal['port_V']),atol=1.e-10)
                np.testing.assert_allclose(rev['joule_W'],normal['joule_W'],rtol=1.e-8)
        records.append(dict(wall_s=wall,backend=st['backend'],dofs=r['nodes'],layers_sha256=mesh,
                            rise_K=rise.tolist(),job=st['job_cache'],frame=f))
        (out/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
        print('PASS',sign,st['backend'],r['nodes'],wall,f['joule_W'],f['total_W'],rise,flush=True)


if __name__ == '__main__':
    desktop['run_desktop'](benchmark)
