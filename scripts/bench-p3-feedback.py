"""Packaged P3 source feedback on repository BLDC. Synthetic package and operating point."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time
from uuid import uuid4
from urllib.request import urlopen

import numpy as np


def bldc_case(base, token):
    api = runpy.run_path(str(Path(__file__).with_name('smoke-exe.py')))['solve']
    headers = {'X-Desktop-Token': token, 'X-Requested-With': 'BLDC-Thermal-Desktop',
               'Content-Type': 'application/json'}

    def solve(action, value):
        return api(base,headers,action,value,960)

    archive = Path(__file__).resolve().parents[1]/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    imported, _ = solve('archive', archive.read_bytes())
    d = {k: imported[k] for k in ('files','edge','drill')}
    d.update(width=100, height=100, thick=1.6, layers=4, cu=[70,35,35,70], gaps=[.1968,.9964,.1968],
             kcu=385, kxy=.35, kz=.3, rho=1850, cp=1100, rhoCu=8960, cpCu=385, vias=[], plate=20,
             top=8, bottom=5, side=6, ambient=25, cell=1.25, heat=1., cool=0., steps=4, mode='load',
             runMode='steady', focus=0, copperOnly=True, pth=True, fields=True, pads=[],
             sources=[['U1',1,50,50,6,5,1.]], probes=[['P1',1,50,50,1.5,1.5]],
             packages={'U1': [[.12,.0005],[.28,.0035],[.45,.025],[.55,.12]]},
             environment=dict(mode='metal', length=120, width=118, height=32, wall=2.5, density=2700,
                              specific=900, conductivity=150, inside=5, outside=10, base=0, grams=0,
                              topGap=12, botGap=8),
             heatsinkBlocks=[dict(name='HS1', dynamic=True, area_mm2=12, tim_thick_mm=1, tim_k=2,
                                  tim_contact_r=125, block_height_mm=5, block_k=200, mass_g=35,
                                  cp=900, r_sink_K_W=2.5, pads=[[4,50,50,4,3,1600]])],
             nonlinear=dict(enabled=False,deductTimOcclusion=True), independent_thermal=dict(pitch_mm=1.2))

    d['_thermal_cache_scope'] = str(uuid4())
    print('Gerber SHA256', hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
    return d, solve


def benchmark(base, token, out):
    d, solve = bldc_case(base,token)
    records = []
    for hot in (False,True):
        if hot:
            d['nonlinear'].update(enabled=True, relax=.5, maxIter=60,
                powerModels={'U1':dict(kind='mos_split',tempNode='Junction',pCond=.8,pSw=.15,
                                      pOther=.05,tRef=25.,alpha=.004)})
        start = time.perf_counter()
        r, fields = solve('run',d)
        seconds = time.perf_counter()-start
        s = r['independent_thermal']
        assert not s['fallback'] and fields and s['display_mesh']['available']
        assert len(s['layer_controls']) == 4 and s['max_residual'] < 1.e-7
        assert r['balance'] <= 1.e-7 and not s['job_cache']['mesh_reused']
        temperatures = np.r_[r['steady'][0], r['aux_steady'][0]]
        digest = [layer['sha256'] for layer in s['display_mesh']['layers']]
        rec = dict(wall_s=seconds, backend=s['backend'], dofs=r['nodes'], layers=s['layer_controls'],
                   temperatures_K=temperatures.tolist(), balance_W=r['balance'], job=s['job_cache'])
        if hot:
            # As K is fixed, the 1 W solution supplies the exact temperature
            # response to device power. Thermal feedback is affine at Tref.
            assert digest == mesh and not s['job_cache']['retained']
            factor = 1./(1.-.8*.004*linear[1])
            row = s['feedback']['frames'][0]
            np.testing.assert_allclose(row['source_W'], [factor],rtol=1.e-7)
            np.testing.assert_allclose(temperatures, linear*factor,rtol=1.e-7,atol=1.e-9)
            rec.update(frame=row, max_delta_K=float(np.max(abs(temperatures-linear*factor))))
        else:
            assert r['power_W']==[1.] and r['aux_names'][0]=='Tj_U1'
            linear,mesh = temperatures,digest
        records.append(rec)
        print(json.dumps(rec,ensure_ascii=False),flush=True)
        (out/'results.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf8')


def run_desktop(check):
    output = Path(sys.argv[1]).resolve()
    exe = Path(sys.argv[2]).resolve(strict=True)
    output.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PCB_THERMAL_','PYTHON','VIRTUAL_ENV'))}
    env['LOCALAPPDATA'] = str(output/'profile')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    proc = subprocess.Popen([exe,'--headless','--port',str(port)],env=env,cwd=output)
    try:
        for _ in range(150):
            try:
                with urlopen(url+'/api/native-info',timeout=4) as f:
                    info = json.load(f)
                break
            except OSError:
                assert proc.poll() is None
                time.sleep(.5)
        else:
            raise TimeoutError('desktop unavailable')
        check(url,info['token'],output)
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    run_desktop(benchmark)
