"""Check conditions-only mesh retention for P3 and mixed solves on a generated four-layer Gerber.
Usage: python -B scripts/smoke-mesh-stale.py NEW_EVIDENCE_DIR [DESKTOP_EXE]
"""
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

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=False)


def coupon(mode):
    """24 x 18 mm board, solid top and 2, 4, 6 interior strips on L2–4."""
    hdr = '%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n'
    path = out/(mode+'.zip')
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


def test(page,mode):
    jobs = []
    page.on('request',lambda req:jobs.append(req.url) if req.url.endswith(('/solve/run','/solve/submodel')) else None)
    page.add_init_script("""(() => {
        // Copy only the application's real mesh stroke into a separate canvas.
        // Exclude field colours, device labels and stale badges from comparisons.
        const stroke = CanvasRenderingContext2D.prototype.stroke;
        CanvasRenderingContext2D.prototype.stroke = function(...args) {
            const result = stroke.apply(this,args);
            if (this.canvas.id==='canvas2d' && args[0] instanceof Path2D &&
                String(this.strokeStyle).replaceAll(' ','').startsWith('rgba(209,246,255,')) {
                window.meshPath = args[0];
            }
            return result;
        };
        window.meshImage = () => {
            const canvas = document.createElement('canvas');
            canvas.width = document.querySelector('#canvas2d').width;
            canvas.height = document.querySelector('#canvas2d').height;
            const ctx = canvas.getContext('2d');
            ctx.stroke(window.meshPath);
            return canvas.toDataURL();
        };
    })()""")
    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'",timeout=90000)
    page.set_input_files('#fileGerber',coupon(mode))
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

    for key,value in [('selSolveMode','load'),('selRunMode','pulse'),('selPureThermalMesh',mode)]:
        control('#'+key).select_option(value)
    for key,value in [('inHeatS','2'),('inCoolS','0'),('inSteps','4'),('inFocusMm','0')]:
        el = control('#'+key)
        el.fill(value)
        el.press('Tab')
    if mode=='smart':
        control('#subAutoContinueMesh').check()
    else:
        control('#selP3Pitch').select_option('0.6')
    toggle=page.locator('#chkThermalMesh')
    def solve(tag):
        with page.expect_response(lambda r:r.url.endswith(('/solve/run','/solve/submodel')),timeout=90000) as response:
            page.click('#btnRunSolve')
        r = response.value
        body = r.body()
        assert r.ok,body[:480].decode(errors='replace')
        data = json.loads(body[4:4+int.from_bytes(body[:4],'little')])
        (out/(mode+'-'+tag+'.json')).write_text(json.dumps(data))
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled")
        label=page.locator('#solvedMeshLabel').inner_text()
        assert '上次' not in label and '实际热网格' in label,label
        if mode=='smart':
            assert data['mixed_mesh']['active'] and '整板混合网格' in label
        else:
            assert data['independent_thermal']['display_mesh']['available'] and 'P3' in label
        print(mode,tag,label,flush=True)
        return data,r.request.post_data_json

    data,draft=solve('initial')
    assert draft['sources'][0][-1]==1 and draft['ambient']==25 and draft['heat']==2
    toggle.check()
    stamps={}
    def inspect(k,stale):
        assert toggle.is_checked(),page.get_attribute('#thermalMeshToggle','title')
        page.click(f'#layerStrip [data-layer="{k}"]')
        assert toggle.is_checked(),page.get_attribute('#thermalMeshToggle','title')
        label=page.locator('#solvedMeshLabel')
        assert label.is_visible()
        hint=page.get_attribute('#thermalMeshToggle','title')
        for summary in (label.inner_text(),hint):
            assert ('上次实际网格 · 工况已修改，尚未重算' in summary)==stale,summary
            assert '基础网格预览' not in summary
            if mode=='p3':
                row=data['independent_thermal']['display_mesh']['layers'][k]
                assert f'L{k+1}' in summary and f"节点{row['vertices']}" in summary.replace(' ','').replace(',',''),summary
            else:
                assert '混合网格' in summary,summary
        toggle.uncheck()
        page.evaluate('window.meshPath=null')
        toggle.check()
        page.wait_for_function("window.meshPath instanceof Path2D",timeout=3000)
        return hashlib.sha256(page.evaluate('window.meshImage()').encode()).hexdigest()

    for k in range(4):
        stamps[k]=inspect(k,False)
    if mode=='p3':
        assert len(set(stamps.values()))==4
    print(mode,stamps,flush=True)
    edits=[('devices','.src-f[data-col="6"]','2'),('boundary','#inAmbient','27'),('solve','#inHeatS','1')]
    for rail,selector,value in edits:
        page.click(f'[data-rail="{rail}"]')
        el=control(selector)
        el.fill(value)
        el.press('Tab')
        page.wait_for_timeout(200)
        page.screenshot(path=out/(mode+'-'+rail+'.png'))
        print(mode,selector,page.get_attribute('#thermalMeshToggle','title'),flush=True)
        for k in range(4):
            assert inspect(k,True)==stamps[k],(mode,selector,k)
        assert len(jobs)==1,jobs
    page.click('#btnProjectMenu')
    with page.expect_download(timeout=30000) as download:
        page.click('#btnSaveProject')
    archive=out/(mode+'-condition.json')
    download.value.save_as(archive)
    saved=json.loads(archive.read_text(encoding='utf-8-sig'))['savedSimulation']
    assert saved['stale'] and saved['meshInputKey']
    # Invalidate first to ensure reopening actually restores the saved mesh.
    control('#selPureThermalMesh').select_option('board')
    page.set_input_files('#fileOpenProject',archive)
    page.click('#plDiscard')
    page.wait_for_function("name=>document.querySelector('#headerProjectName').textContent===name",arg=archive.stem,timeout=30000)
    print(mode,'reopen',page.get_attribute('#thermalMeshToggle','title'),flush=True)
    toggle.check()
    for k in range(4):
        assert inspect(k,True)==stamps[k],(mode,'reopen',k)
    assert len(jobs)==1,jobs
    page.screenshot(path=out/(mode+'-reopened.png'))
    # Exercise failure handling without invoking or altering the real worker.
    endpoint=jobs[0]
    page.route(endpoint,lambda route: route.fulfill(status=400,json={'error':'simulated mesh test failure'}),times=1)
    with page.expect_response(endpoint,timeout=15000) as rejected:
        page.click('#btnRunSolve')
    assert rejected.value.status==400
    page.wait_for_function("!document.querySelector('#btnRunSolve').disabled")
    for k in range(4):
        assert inspect(k,True)==stamps[k],(mode,'failure',k)
    assert len(jobs)==2,jobs
    print(mode,'simulated HTTP 400 retained historical mesh',flush=True)
    page.screenshot(path=out/(mode+'-failure.png'))
    updated,inputs=solve('recomputed')
    assert inputs['sources'][0][-1]==2 and inputs['ambient']==27 and inputs['heat']==1
    assert updated['peak_ref_C']!=data['peak_ref_C'] and updated['t'][-1]==1
    data=updated
    toggle.check()
    inspect(0,False)
    page.screenshot(path=out/(mode+'-fresh.png'))
    if mode=='smart':
        control('#selSubHybridQuality').select_option('fast')
    else:
        control('#selP3Pitch').select_option('0.8')
    page.wait_for_timeout(200)
    title=page.get_attribute('#thermalMeshToggle','title')
    print(mode,'invalidated',title,flush=True)
    assert not toggle.is_checked() and '失效' in title
    assert len(jobs)==3,jobs
    page.screenshot(path=out/(mode+'-invalid.png'))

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
            for mode in ("p3","smart"):
                test(page,mode)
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
