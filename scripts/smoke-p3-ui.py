"""Drive the normal desktop bridge from Edge with an isolated profile."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import sleep
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
cmd = [sys.argv[2]] if len(sys.argv) > 2 else [sys.executable, str(root/'desktop/app_desktop.py')]
env = dict(os.environ, LOCALAPPDATA=str(out/'profile'))
for k in list(env):
    if k.startswith('PCB_THERMAL_') or k in ('PYTHONPATH','PYPARDISO_MKL_RT'):
        del env[k]
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
base = f'http://127.0.0.1:{port}'
proc = subprocess.Popen(cmd+['--headless','--port',str(port)], env=env, cwd=out,
                        stdout=(out/'server.log').open('wb'), stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            with urlopen(base+'/health', timeout=2) as health:
                assert json.load(health)['ok']
            break
        except OSError:
            assert proc.poll() is None
            sleep(.5)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width':1600,'height':960})
        page.set_default_timeout(15000)
        # The large-board result includes all layer meshes. Chromium's default
        # inspector cache evicts these responses even though the app receives them.
        cdp = page.context.new_cdp_session(page)
        cdp.send('Network.enable',dict(maxTotalBufferSize=160<<20,maxResourceBufferSize=96<<20))
        replies = []
        cdp.on('Network.responseReceived', lambda event: replies.append(event['requestId'])
               if event['response']['url'].endswith('/api/solve/run') else None)
        errors = []
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.on('dialog',lambda d:d.accept())
        def control(sel):
            el = page.locator(sel)
            for parent in el.locator('xpath=ancestor::details').all():
                if not parent.evaluate('e => e.open'):
                    parent.locator(':scope > summary').click()
            return el
        def fill(sel,v):
            el = control(sel)
            el.fill(str(v))
            el.press('Tab')
        try:
            page.goto(base)
            page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'",timeout=90000)
            page.set_input_files('#fileGerber',root/('public/sample/BLDC.zip' if os.getenv('P3_SIMPLE') else 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'))
            page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')",timeout=30000)
            page.click('[data-rail="devices"]')
            control('#btnAddSource').click()
            fill('.src-f[data-col="6"]',1)
            package = os.getenv('P3_CAUER') == '1'
            if package:
                control('#chkCopperOnly').check()
                page.click('.edit-cauer-btn')
                page.click('#btnCauerPreset4')
                page.click('#btnSaveCauer')
            else:
                control('#chkCopperOnly').uncheck()
            control('#btnAddProbe').click()
            enclosure = os.getenv('P3_ENCLOSURE')
            if enclosure:
                page.click('[data-rail="boundary"]')
                control('#selEnvMode').select_option(enclosure)
                fill('#inEncH',32)
                fill('#inEncBotGap',8)
                control('#btnOpenHeatsinkWizard').click()
                for key, value in zip(('X','Y','W','H'), (30,20,4,3) if os.getenv('P3_SIMPLE') else (50,50,4,3)):
                    fill('#hs'+key,value)
                control('#hsLayer').select_option('bottom')
                control('#hsDynamic').select_option('dynamic')
                fill('#hsTimT',1)
                fill('#hsTimK',2)
                fill('#hsTimRc',125)
                page.click('#btnConfirmHeatsink')
            page.click('[data-rail="solve"]')
            control('#selSolveMode').select_option('load')
            control('#selPureThermalMesh').select_option('p3')
            control('#selP3Pitch').select_option('0.6')
            fill('#inFocusMm',0)
            def check_readings(data, d, mode):
                board = data['independent_thermal']['frame_peak_C'][-1]
                page.wait_for_function("t=>Math.abs(parseFloat(document.querySelector('#kpiMaxBoard').textContent)-t)<.051", arg=board)
                if not package:
                    assert page.locator('#kpiMaxTj').inner_text() == '—'
                    return
                assert data['aux_names'][0]=='Tj_U1' and len(d['packages']['U1'])==4
                if enclosure:
                    assert data['shell']['mode']==enclosure and data['aux_names'][1].startswith('HS_')
                    assert data['aux_names'][2:]==['Air','Shell_in','Shell_out']
                    assert data['independent_thermal']['contacts'][0]['coefficient_W_m2K']==1600
                    if mode=='pulse':
                        for i in range(1,5):
                            page.locator(f'.legend-item-btn[data-series-key="aux:{i}"]').wait_for()
                else:
                    assert len(data['aux_names'])==1
                tj = (data['aux'][-1] if mode=='pulse' else data['aux_steady'])[0][0]+d['ambient']
                probe = (data['z'][-1] if mode=='pulse' else data['steady'])[0][0]+d['ambient']
                page.wait_for_function("t=>Math.abs(parseFloat(document.querySelector('#kpiMaxTj').textContent)-t)<.051",arg=tj)
                if mode == 'pulse':
                    for key,name,rows in [('probe:0','P1',data['z']), ('aux:0','Tj_U1',data['aux'])]:
                        peak = max(row[0][0] for row in rows)+d['ambient']
                        legend = page.locator(f'.legend-item-btn[data-series-key="{key}"]')
                        legend.wait_for()
                        assert f'{name}: 峰 {peak:.1f}°C' in legend.inner_text()
                print('Tj °C',tj,'probe °C',probe,'board °C',board,flush=True)

            for mode in ('steady','pulse'):
                control('#selRunMode').select_option(mode)
                if mode == 'pulse':
                    fill('#inHeatS',2)
                    fill('#inCoolS',0)
                    fill('#inSteps',8)
                with page.expect_response('**/api/solve/run',timeout=240000) as got:
                    page.click('#btnRunSolve')
                    page.wait_for_timeout(2200)
                    print('state',page.locator('body').inner_text()[-250:],flush=True)
                r = got.value
                d = r.request.post_data_json
                (out/(mode+'-input.json')).write_text(json.dumps(d),encoding='utf8')
                import base64
                r.finished()
                response = cdp.send('Network.getResponseBody',{'requestId':replies[-1]})
                body = base64.b64decode(response['body']) if response['base64Encoded'] else response['body'].encode()
                del response
                assert r.ok, body[:500].decode(errors='replace')
                size = int.from_bytes(body[:4],'little')
                data = json.loads(body[4:4+size])
                (out/(mode+'.json')).write_text(json.dumps(data),encoding='utf8')
                assert d['sources'][0][-1]==1 and data['independent_thermal']['active']
                assert data['steady'][0][0]>0 and data['layers']==(2 if os.getenv('P3_SIMPLE') else 4)
                if mode=='pulse':
                    assert data['t'][-1]==2 and len(data['z'])==9
                check_readings(data, d, mode)
                if enclosure:
                    layers = data['independent_thermal']['display_mesh']['layers']
                    assert len(layers)==data['layers']
                    toggle = page.locator('#chkThermalMesh')
                    toggle.check()
                    for i,layer in enumerate(layers):
                        page.locator('#layerStrip .layer-btn').nth(i).click()
                        hint = page.get_attribute('#thermalMeshToggle','title')
                        assert toggle.is_checked() and f'L{i+1}' in hint and str(layer['vertices']) in hint, hint
                        print('Layer',i+1,layer['vertices'],layer['controls'],layer['sha256'],flush=True)
                    page.screenshot(path=out/(mode+'-mesh.png'))
                    toggle.uncheck()
                else:
                    page.locator('#layerStrip .layer-btn').nth(data['layers']-1).click()
                page.wait_for_timeout(500)
                page.screenshot(path=out/(mode+'.png'))
                print(mode,data['nodes'],data['peak_ref_C'],data['independent_thermal']['backend'],flush=True)
            if package:
                page.click('#btnProjectMenu')
                with page.expect_download(timeout=30000) as download:
                    page.click('#btnSaveProject')
                archive = out/'project.json'
                download.value.save_as(archive)
                saved = json.loads(archive.read_text(encoding='utf-8-sig'))
                assert saved['packages'][0]['stages']==d['packages']['U1']
                assert saved['savedSimulation']['data']['aux']==data['aux']
                if enclosure:
                    assert saved['savedSimulation']['data']['independent_thermal']['display_mesh']['layers']==layers
                control('#selPureThermalMesh').select_option('board')
                page.set_input_files('#fileOpenProject',archive)
                page.click('#plDiscard')
                page.wait_for_function("document.querySelector('#selPureThermalMesh').value==='p3'",timeout=30000)
                page.wait_for_function("document.querySelector('#headerProjectName').textContent==='project'",timeout=30000)
                check_readings(data,d,mode)
                assert not page.locator('#snapshotConfigBox').is_visible()
                assert not page.locator('#pureRegularGpuControl').is_visible()
                page.screenshot(path=out/'reopened.png')
                print('P3 Cauer project reopened',flush=True)
            assert not errors,errors
        finally:
            print(errors,page.locator('body').inner_text()[-400:])
            page.screenshot(path=out/'last.png')
            browser.close()
finally:
    if proc.poll() is None:
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL)
