"""Three cold/warm pairs on the packaged Windows desktop API. No external models."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import socket
import statistics
import struct
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np


def video():
    # Dedicated process counters may be unavailable under WDDM.
    try:
        return subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                        '--format=csv,noheader,nounits'], timeout=6, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def benchmark(base, token, out):
    headers = {'X-Desktop-Token': token, 'X-Requested-With': 'BLDC-Thermal-Desktop',
               'Content-Type': 'application/json'}

    def call(action, body):
        with urlopen(Request(base+'/api/solve/'+action, body, headers), timeout=300) as response:
            frame = response.read()
            if response.headers.get('Content-Encoding') == 'gzip':
                frame = gzip.decompress(frame)
        n = 4+struct.unpack_from('<I', frame)[0]
        return json.loads(frame[4:n]), np.frombuffer(frame[n:], dtype='<f4')

    archive = Path(__file__).resolve().parents[1]/'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    imported, _ = call('archive', archive.read_bytes())
    d = {k: imported[k] for k in ('files','edge','drill')}
    d.update(width=100, height=100, thick=1.6, layers=4, cu=[70,35,35,70], gaps=[.1968,.9964,.1968],
             kcu=385, kxy=.35, kz=.3, rho=1850, cp=1100, rhoCu=8960, cpCu=385, vias=[], plate=20,
             top=8, bottom=5, side=6, ambient=25, cell=1.25, heat=1., cool=0., steps=4, mode='load',
             runMode='pulse', focus=0, copperOnly=True, pth=True, fields=True, pads=[],
             sources=[['U1',1,50,50,6,5,1.]], probes=[['P1',1,50,50,1.5,1.5]],
             packages={'U1': [[.12,.0005],[.28,.0035],[.45,.025],[.55,.12]]},
             environment=dict(mode='metal', length=120, width=118, height=32, wall=2.5, density=2700,
                              specific=900, conductivity=150, inside=5, outside=10, base=0, grams=0,
                              topGap=12, botGap=8),
             heatsinkBlocks=[dict(name='HS1', dynamic=True, area_mm2=12, tim_thick_mm=1, tim_k=2,
                                  tim_contact_r=125, block_height_mm=5, block_k=200, mass_g=35,
                                  cp=900, r_sink_K_W=2.5, pads=[[4,50,50,4,3,1600]])],
             nonlinear=dict(enabled=False,deductTimOcclusion=True), independent_thermal=dict(pitch_mm=.6))
    records = []
    print('archive SHA256', hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
    for i in range(3):
        scope = str(uuid4())
        for warm in (False, True):
            body = json.dumps(dict(d, _thermal_cache_scope=scope)).encode()
            before = video()
            t = time.perf_counter()
            r, pixels = call('run', body)
            wall = time.perf_counter()-t
            s = r['independent_thermal']
            c = s['job_cache']
            assert not s['fallback'] and c['mesh_reused'] == c['assembly_reused'] == warm, c
            assert c['retained'] and (not records or c['worker_pid'] == records[0]['worker_pid'])
            assert s['max_residual'] <= 1.e-7 and r['transient_balance_W'] <= 1.e-7
            assert s['peak_energy_error_J'] < 1.e-7 and pixels.size == 20*r['nx']*r['ny']
            assert len(s['layer_controls']) == 4 and np.isfinite(pixels).any()
            assert s['display_mesh']['available'] and len(s['display_mesh']['layers']) == 4
            mesh = hashlib.sha256(json.dumps(s['display_mesh'],sort_keys=True).encode()).hexdigest()
            values = np.concatenate([np.array(r[k]).ravel() for k in ('steady','aux_steady','z','aux','t')]
                                    + [np.array(s['frame_peak_C'])])
            if not records:
                baseline, field, mesh_hash = values, pixels, mesh
            np.testing.assert_allclose(values, baseline, rtol=1.e-9, atol=1.e-9)
            np.testing.assert_allclose(pixels, field, rtol=2.e-7, atol=1.e-8, equal_nan=True)
            assert mesh_hash == mesh
            rec = dict(c, cycle=i, warm=warm, wall_s=wall, video_board_MiB=[before,video()],
                       backend=s['backend'], nodes=r['nodes'], mesh_sha256=mesh, pixels=pixels.size,
                       max_field_diff_K=float(np.nanmax(abs(pixels-field))),
                       max_trace_diff_K=float(max(abs(values-baseline))), balance_W=r['transient_balance_W'],
                       error_J=s['peak_energy_error_J'], residual=s['max_residual'])
            records.append(rec)
            print(json.dumps(rec,ensure_ascii=False),flush=True)
            (out/'runs.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf8')
    for warm in (False, True):
        print('warm', warm, {k:statistics.median(r[k] for r in records if r['warm']==warm) for k in
                             ('wall_s','total_s','geometry_s','assembly_s','factor_s','prepare_s','solve_s')})


if __name__ == '__main__':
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
        benchmark(url,info['token'],output)
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL)
