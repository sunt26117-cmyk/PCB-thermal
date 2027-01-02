"""Import a synthetic macro ZIP and solve through the ordinary desktop Edge UI."""
import itertools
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
sys.path.insert(0, str(root/'solver'))
from verify_macro_integration import contact, project

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
cmd = [sys.argv[2]] if len(sys.argv) > 2 else [sys.executable, str(root/'desktop/app_desktop.py')]
env = dict(os.environ, LOCALAPPDATA=str(out/'profile'))
for key in list(env):
    if key.startswith('PCB_THERMAL_') or key in ('PYTHONPATH','PYPARDISO_MKL_RT'):
        del env[key]


def run(page, maker, macro):
    tag = maker.__name__ + ('-macro' if macro else '-standard')
    d = maker(macro)
    archive = out/(tag+'.zip')
    with ZipFile(archive, 'x') as z:
        for row in [*d['files'], d['edge']]:
            z.writestr(row['name'], row['text'])
    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'",timeout=90000)
    page.set_input_files('#fileGerber', archive)
    page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')",timeout=30000)
    page.click('[data-rail="devices"]')
    page.click('#btnAddSource')
    page.fill('.src-f[data-col="6"]','0.1')
    page.press('.src-f[data-col="6"]','Tab')
    page.check('#chkCopperOnly')
    page.click('#btnAddProbe')
    page.click('[data-rail="solve"]')
    for selector, value in [('#selSolveMode','load'), ('#selRunMode','steady'), ('#selPureThermalMesh','smart')]:
        control = page.locator(selector)
        for parent in control.locator('xpath=ancestor::details').all():
            if not parent.evaluate('e => e.open'):
                parent.locator(':scope > summary').click()
        control.select_option(value)
    page.check('#subAutoContinueMesh')
    with page.expect_response(lambda r:r.url.endswith(('/solve/run','/solve/submodel')),timeout=60000) as got:
        page.click('#btnRunSolve')
    r = got.value
    req = r.request.post_data_json
    assert req['auto_hybrid'] and req['hybrid_primary']
    assert ('%AM' in req['files'][0]['text']) == macro
    body = r.body()
    assert r.ok, body[:500].decode(errors='replace')
    size = int.from_bytes(body[:4],'little')
    res = json.loads(body[4:4+size])
    mesh = res['mixed_mesh']
    page.wait_for_function("document.querySelector('#kpiMaxBoard').textContent.includes('°C')")
    page.wait_for_timeout(300)
    label = page.locator('#solvedMeshLabel').inner_text()
    report = dict(route=r.url, label=label, active=mesh['active'], reason=mesh.get('reason'),
                  status=res['refinement_status'], peak=res['peak_ref_C'], probe=res['steady'],
                  backend=mesh.get('backend',{}).get('thermal',{}).get('actual'),
                  nodes=res['nodes'], balance=res['balance'])
    print(tag,report,flush=True)
    (out/(tag+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    page.screenshot(path=out/(tag+'.png'))
    assert mesh['active'] and res['refinement_status']=='mixed' and '整板混合网格' in label
    assert mesh['backend']['thermal']['calls']>0 and abs(res['balance'])<1.e-7
    return report


with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
base = f'http://127.0.0.1:{port}'
proc = subprocess.Popen(cmd+['--headless','--port',str(port)], env=env, cwd=out,
                        stdout=(out/'server.log').open('xb'), stderr=subprocess.STDOUT)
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
        records = {}
        for maker,macro in itertools.product((project,contact),(False,True)):
            page = browser.new_page(viewport={'width':1600,'height':960})
            page.set_default_timeout(8000)
            errors = []
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.on('dialog',lambda d:d.accept())
            try:
                records[maker,macro] = run(page,maker,macro)
                assert not errors,errors
            except Exception:
                print(errors,page.locator('body').inner_text()[-450:])
                page.screenshot(path=out/'failure.png')
                raise
            finally:
                page.close()
        for maker in (project,contact):
            standard, macro = records[maker,False], records[maker,True]
            assert abs(standard['peak']-macro['peak'])<.001
            assert abs(standard['probe'][0][0]-macro['probe'][0][0])<1.e-7
        browser.close()
finally:
    if proc.poll() is None:
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL)
        proc.wait(timeout=15)
