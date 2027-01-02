"""Check retained mixed meshes after a user stop on a generated four-layer Gerber.
Usage: python -B scripts/smoke-mesh-cancel.py NEW_EVIDENCE_DIR [DESKTOP_EXE]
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
    toggle = page.locator('#chkThermalMesh')
    label = page.locator('#solvedMeshLabel')
    inspect = page.locator('#btnCancelledMesh')
    expected = '本次已建网 · 仿真已取消，仅供网格检查'
    def done():
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled",timeout=30000)

    def stamp():
        page.wait_for_function("!!window.meshPath")
        return hashlib.sha256(page.evaluate('window.meshImage()').encode()).hexdigest()

    def launch_stop(tag):
        control('#subAutoContinueMesh').uncheck()
        with page.expect_response('**/api/mesh-preview?*',timeout=90000) as got:
            page.click('#btnRunSolve')
        current=got.value.json()
        raw=current['payload']['overlay']
        assert current['paused'] and raw['encoding']=='mixed_xy'
        page.wait_for_function("!document.querySelector('#continueThermalSolve').disabled && !document.querySelector('#continueThermalSolve').hidden")
        assert toggle.is_checked()
        original = page.get_attribute('#thermalMeshToggle','title')
        assert f"{raw['count']:,}" in original,original
        print(tag, current['job_id'], current['mesh_id'], raw['count'], hashlib.sha256(json.dumps(raw).encode()).hexdigest(),flush=True)
        page.screenshot(path=out/(tag+'-paused.png'))
        with page.expect_response('**/api/solve/resume') as resumed:
            page.click('#continueThermalSolve')
        assert resumed.value.json()['resumed']
        page.click('#btnSpStop')
        done()
        print(tag,label.inner_text(),page.inner_text('#hoverBadge2D'),page.inner_text('#statusToast'), flush=True)
        assert expected in label.inner_text()
        assert inspect.is_visible() and toggle.is_checked()
        assert page.is_disabled('#chkShowHeat2D') and not page.is_checked('#chkShowHeat2D')
        assert f"{raw['count']:,}" in page.get_attribute('#thermalMeshToggle','title')
        page.wait_for_timeout(400)
        page.screenshot(path=out/(tag+'-stopped.png'))
        toggle.uncheck()
        page.evaluate('window.meshPath=null')
        toggle.check()
        initial=stamp()
        for k in (1,2,3,0):
            page.evaluate('window.meshPath=null')
            page.click(f'#layerStrip [data-layer="{k}"]')
            assert expected in label.inner_text() and stamp()==initial
        canvas=page.locator('#canvas2d')
        canvas.hover()
        page.mouse.wheel(0,-170)
        page.wait_for_timeout(200)
        assert stamp()!=initial
        page.click('#btnZoomReset')
        page.wait_for_timeout(200)
        assert expected in label.inner_text()
        print(tag,'retained',initial,flush=True)
        return current

    def solve(tag):
        control('#subAutoContinueMesh').uncheck()
        with page.expect_response(lambda r:r.url.endswith(('/solve/run','/solve/submodel')),timeout=90000) as got:
            page.click('#btnRunSolve')
            page.click('#continueThermalSolve', timeout=90000)
        reply=got.value
        assert reply.ok
        body=reply.body()
        data=json.loads(body[4:4+int.from_bytes(body[:4],'little')])
        assert data['mixed_mesh']['active']
        done()
        assert '实际热网格' in label.inner_text() and inspect.is_hidden()
        assert page.is_enabled('#chkShowHeat2D')
        print(tag,label.inner_text(),flush=True)

    control('#subAutoContinueMesh').uncheck()
    page.click('#btnRunSolve')
    page.click('#btnSpStop')
    done()
    assert inspect.is_hidden()
    launch_stop('first')
    assert len(jobs)<=2
    inspect.click()
    assert expected not in label.inner_text()
    inspect.click()
    assert expected in label.inner_text()
    solve('accepted')
    previous = page.inner_text('#kpiTotalP')
    cancelled = launch_stop('prior')
    assert '上次结果' in page.inner_text('#kpiStatus')
    page.click('#btnProjectMenu')
    with page.expect_download() as download:
        page.click('#btnSaveProject')
    path = out/'archive.json'
    download.value.save_as(path)
    text = path.read_text(encoding='utf-8-sig')
    assert cancelled['mesh_id'] not in text and cancelled['job_id'] not in text
    assert json.loads(text)['savedSimulation']['data']['mixed_mesh']['active']
    assert '查看上次结果' in inspect.inner_text()
    inspect.click()
    assert page.is_enabled('#chkShowHeat2D') and page.inner_text('#kpiTotalP')==previous
    assert '上次结果' in label.inner_text() and '实际热网格' in label.inner_text(),label.inner_text()
    inspect.click()
    assert expected in label.inner_text()
    control('#selPureThermalMesh').select_option('board')
    assert inspect.is_hidden() and expected not in label.inner_text()
    print('PASS user stop before mesh, resume then stop, inspection, history, accepted replacement and invalidation',flush=True)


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
            for mode in ("smart",):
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
