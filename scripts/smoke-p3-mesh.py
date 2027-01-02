"""Drive layer-specific P3 mesh review on a generated four-layer Gerber.
Usage: python -B scripts/smoke-p3-mesh.py NEW_EVIDENCE_DIR [DESKTOP_EXE]
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import sleep
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)


def coupon():
    """24 x 18 mm board, solid top and 2, 4, 6 interior strips on L2–4."""
    hdr = '%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n'
    path = out/'four-layer.zip'
    with ZipFile(path,'x') as archive:
        archive.writestr('board.gko',hdr+'%ADD10C,0.10*%D10*G01*X0Y0D02*'
                         'X240000Y0D01*X240000Y180000D01*X0Y180000D01*X0Y0D01*M02*')
        for n,name in enumerate(('top.gtl','inner1.g2','inner2.g3','bottom.gbl'),1):
            count = max(1,2*n-2)
            width = 24/count - (1.55 if n > 1 else 0)
            text = hdr+f'%ADD10R,{width:.4f}X18*%D10*'
            text += ''.join(f'X{int((i+.5)*240000/count)}Y90000D03*' for i in range(count))
            archive.writestr(name,text+'M02*')
    return path


def geometry(data):
    info = data['independent_thermal']
    mesh = info['display_mesh']
    assert mesh['available'] and mesh['version']==1 and mesh['encoding']=='base64-le'
    assert mesh['units']=='mm' and len(mesh['layers'])==4
    layers = mesh['layers']
    for k,layer in enumerate(layers):
        assert layer['layer']==k+1
        assert layer['vertices']==info['layer_vertices'][k]
        assert layer['controls']==info['layer_controls'][k]
        digest = hashlib.sha256()
        arrays = {}
        for key,count,size,kind in [('xy','vertices',2,'<f8'), ('tri','triangles',3,'<u4'),
                                    ('quad','quads',4,'<u4'), ('control_xy','controls',2,'<f8')]:
            raw = base64.b64decode(layer[key],validate=True)
            digest.update(raw)
            values = np.frombuffer(raw,dtype=kind).reshape(layer[count],size)
            if kind=='<u4':
                assert np.all(values < layer['vertices'])
            else:
                assert np.isfinite(values).all() and np.all(values>=-1e-8) and np.all(values<=[24+1e-8,18+1e-8])
            arrays[key] = values
        assert digest.hexdigest()==layer['sha256']
        # The complete physical mesh tiles this unperforated rectangle on each layer.
        area = 0.
        for kind in ('tri','quad'):
            x,y = arrays['xy'][arrays[kind]].transpose(2,0,1)
            area += abs((x*np.roll(y,-1,axis=1)-y*np.roll(x,-1,axis=1)).sum(axis=1)).sum()/2
        assert abs(area-432)<1.e-6
        # Each buried strip has its own pair of exact copper-edge coordinates.
        for i in range(2*k):
            center = (i+.5)*24/(2*k)
            for side in (-1,1):
                x = center+side*(24/(2*k)-1.55)/2
                assert np.count_nonzero(abs(arrays['xy'][:,0]-x)<1.e-6)>=2
    assert len({row['sha256'] for row in layers})==4
    return layers


def test(page):
    jobs = []
    page.on('request',lambda req:jobs.append(req.url) if req.url.endswith(('/solve/run','/solve/submodel')) else None)
    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'",timeout=90000)
    page.set_input_files('#fileGerber',coupon())
    page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')",timeout=30000)
    page.click('[data-rail="devices"]')
    page.click('#btnAddSource')
    page.fill('.src-f[data-col="6"]','1')
    page.press('.src-f[data-col="6"]','Tab')
    page.click('#btnAddProbe')
    page.click('[data-rail="solve"]')

    def control(sel):
        el = page.locator(sel)
        for parent in el.locator('xpath=ancestor::details').all():
            if not parent.evaluate('e => e.open'):
                parent.locator(':scope > summary').click()
        return el

    for key,value in [('selSolveMode','load'),('selRunMode','pulse'),('selPureThermalMesh','p3'),('selP3Pitch','0.6')]:
        control('#'+key).select_option(value)
    for key,value in [('inHeatS','2'),('inCoolS','0'),('inSteps','4'),('inFocusMm','0')]:
        el = control('#'+key)
        el.fill(value)
        el.press('Tab')
    with page.expect_response('**/api/solve/run',timeout=90000) as response:
        page.click('#btnRunSolve')
    r = response.value
    body = r.body()
    assert r.ok, body[:500].decode(errors='replace')
    size = int.from_bytes(body[:4],'little')
    data = json.loads(body[4:4+size])
    (out/'result.json').write_text(json.dumps(data),encoding='utf8')
    layers = geometry(data)
    assert data['fields_meta']['moments']==5 and data['t'][-1]==2
    assert data['layers']==4 and data['independent_thermal']['pitch_mm']==.6
    peaks = data['independent_thermal']['frame_peak_C']
    def check_frame(i):
        page.wait_for_function("t=>Math.abs(parseFloat(document.querySelector('#kpiMaxBoard').textContent)-t)<.051",arg=peaks[i])
        assert page.input_value('#selMoment')==str(i)
    check_frame(4)

    toggle = page.locator('#chkThermalMesh')
    def canvas():
        page.mouse.move(5,5)
        page.evaluate('() => new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())) )')
        return page.eval_on_selector('#canvas2d','e=>e.toDataURL()')
    def verify_layer(k,stamp):
        page.click(f'#layerStrip [data-layer="{k}"]')
        assert page.get_attribute(f'#layerStrip [data-layer="{k}"]','aria-pressed')=='true'
        toggle.uncheck()
        before = canvas()
        toggle.check()
        after = canvas()
        assert before != after
        row = layers[k]
        hint = page.get_attribute('#thermalMeshToggle','title')
        print(stamp,hint,flush=True)
        label = page.locator('#solvedMeshLabel')
        assert label.is_visible()
        for summary in (hint,label.inner_text()):
            parts = summary.replace(',','').replace(' ','').split('·')
            assert f'L{k+1}' in parts,summary
            for name,field in [('节点','vertices'),('三角形','triangles'),('四边形','quads'),('控制量','controls')]:
                assert f"{name}{row[field]}" in parts,summary
        page.screenshot(path=out/(stamp+'.png'))
        check_frame(4)

    for i in range(4):
        verify_layer(i,f'L{i+1}')
    page.select_option('#selMoment','1')
    check_frame(1)
    assert toggle.is_checked()
    page.select_option('#selMoment','4')
    check_frame(4)
    page.click('#btnProjectMenu')
    with page.expect_download(timeout=30000) as download:
        page.click('#btnSaveProject')
    archive = out/'project.json'
    download.value.save_as(archive)
    saved = json.loads(archive.read_text(encoding='utf-8-sig'))['savedSimulation']['data']
    assert geometry(saved)==layers

    control('#selP3Pitch').select_option('0.8')
    assert not toggle.is_checked()
    assert '过期' in page.get_attribute('#thermalMeshToggle','title')
    page.screenshot(path=out/'stale.png')
    page.set_input_files('#fileOpenProject',archive)
    page.click('#plDiscard')
    page.wait_for_function("document.querySelector('#headerProjectName').textContent==='project'",timeout=30000)
    assert page.input_value('#selP3Pitch')=='0.6'
    check_frame(4)
    verify_layer(2,'reopened')
    assert len(jobs)==1,jobs
    # Cancelling a new calculation must leave the former overlay stale.
    control('#selP3Pitch').select_option('0.3')
    with page.expect_response('**/api/solve/cancel',timeout=15000) as stop:
        with page.expect_request('**/api/solve/run',timeout=15000) as second:
            page.click('#btnRunSolve')
        page.click('#cancelWork')
    job = second.value.headers['x-solver-job']
    assert stop.value.ok and stop.value.request.headers['x-solver-job']==job
    print('cancel sent',flush=True)
    page.wait_for_function("!document.querySelector('#btnRunSolve').disabled",timeout=12000)
    page.wait_for_function("async job => (await window.readDesktopStatus(undefined, job)).last_run?.status==='cancelled'",
                           arg=job,timeout=12000)
    print('cancelled worker verified',flush=True)
    assert not toggle.is_checked() and '过期' in page.get_attribute('#thermalMeshToggle','title')
    assert len(jobs)==2,jobs
    print('PASS four distinct layers, mesh geometry, frame readout, stale reopen with one solve and cancellation of second solve',flush=True)

cmd = [str(Path(sys.argv[2]).resolve(strict=True))] if len(sys.argv)>2 else [sys.executable,str(root/'desktop/app_desktop.py')]
env = dict(os.environ,LOCALAPPDATA=str(out/'profile'))
for key in list(env):
    if key.startswith('PCB_THERMAL_') or key in ('PYTHONPATH','PYPARDISO_MKL_RT'):
        del env[key]
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
base = f'http://127.0.0.1:{port}'
proc = subprocess.Popen(cmd+['--headless','--port',str(port)],env=env,cwd=out,
                        stdout=(out/'server.log').open('xb'),stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            with urlopen(base+'/health',timeout=2) as health:
                assert json.load(health)['ok']
            break
        except OSError:
            assert proc.poll() is None
            sleep(.5)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='msedge',headless=True)
        page = browser.new_page(viewport={'width':1600,'height':960})
        page.set_default_timeout(8000)
        errors = []
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('dialog',lambda d:d.accept())
        try:
            test(page)
            assert not errors,errors
        except Exception:
            print(errors,page.locator('body').inner_text()[-500:])
            page.screenshot(path=out/'failure.png')
            raise
        finally:
            browser.close()
finally:
    if proc.poll() is None:
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL)
