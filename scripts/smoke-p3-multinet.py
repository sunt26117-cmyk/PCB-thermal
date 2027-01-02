"""Exercise P3 signed multi-network feedback in Edge against a real isolated desktop server.
Usage: python -B scripts/smoke-p3-multinet.py NEW_EVIDENCE_DIR [DESKTOP_EXE]
"""
import json
from math import isclose
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import sleep
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf8")
root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)


def coupon():
    from zipfile import ZipFile
    board = out/'coupon.zip'
    head = '%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n'
    with ZipFile(board,'x') as z:
        z.writestr('edge.gko', head+'%ADD10C,0.10*%D10*G01*X0Y0D02*X240000Y0D01*'
                   'X240000Y180000D01*X0Y180000D01*X0Y0D01*M02*')
        for name in ('top.gtl','bottom.gbl'):
            z.writestr(name, head+'%ADD10R,24X18*%D10*X120000Y90000D03*M02*')
    return board


def test(page):
    jobs = []
    page.on('dialog',lambda d:d.accept())
    page.on('request', lambda r: jobs.append(r.url) if r.url.endswith('/solve/run') else None)

    def control(selector):
        el = page.locator(selector)
        for parent in el.locator('xpath=ancestor::details').all():
            if not parent.evaluate('e => e.open'):
                parent.locator(':scope > summary').click()
        return el

    def fill(selector, value):
        el = control(selector)
        el.fill(str(value))
        el.press('Tab')

    def rail(name):
        page.click(f'[data-rail="{name}"]')

    def capture(name):
        page.wait_for_selector('#statusToast.visible',state='detached',timeout=13000)
        page.screenshot(path=out/(name+'.png'),animations='disabled')

    def solve(tag, amps):
        with page.expect_response('**/api/solve/run', timeout=120000) as got:
            page.click('#btnRunSolve')
        reply = got.value
        body = reply.body()
        assert reply.ok, body[:800].decode(errors='replace')
        data = json.loads(body[4:4+int.from_bytes(body[:4], 'little')])
        draft = reply.request.post_data_json
        for name, obj in [(tag,data),(tag+'-request',draft)]:
            (out/(name+'.json')).write_text(json.dumps(obj),encoding='utf8')
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled")
        stats = data['independent_thermal']
        assert stats['active'] and not stats['fallback'] and stats['display_mesh']['available']
        assert data['nonlinearMode'] and not stats.get('job_cache',{}).get('retained')
        cfg = draft['independent_thermal'].get('dc')
        assert cfg and 'electrical' not in draft
        assert [cfg['current_A'],cfg['additional_networks'][0]['current_A']] == amps
        assert [p['layer'] for p in cfg['ports']]==[1,1]
        assert [p['layer'] for p in cfg['additional_networks'][0]['ports']]==[2,2,2]
        feedback = stats['feedback']
        frames = feedback['frames']
        assert len(frames) == data['fields_meta']['moments']
        assert isclose(data['power_W'][0],frames[0]['total_W'],abs_tol=1e-9)
        for i,f in enumerate(frames):
            assert f['iterations'] > 0 and max(abs(f['balance_W']),abs(f['residual_W'])) < 1e-7
            assert isclose(f['total_W'],sum(f['source_W'])+f['joule_W'],abs_tol=1e-9)
            assert [n['current_A'] for n in f['networks']] == amps
            assert [n['name'] for n in f['networks']] == ['TOP','BOTTOM']
            assert isclose(sum(n['joule_W'] for n in f['networks']), f['joule_W'], abs_tol=1e-9)
            for n in f['networks']:
                assert abs(sum(n['port_A'])) < 1e-7 and abs(n['power_error_W']) < 1e-7
                assert isclose(sum(a*v for a,v in zip(n['port_A'],n['port_V'])),n['joule_W'],abs_tol=1e-8)
                assert (n['joule_W']>0) == bool(n['current_A'])
            if draft['packages']:
                rise = data['aux'][i][0][0] if i else data['aux_steady'][0][0]
                assert isclose(f['temperatures_C'][0], draft['ambient']+rise,abs_tol=1.e-8)
        page.click('#kpiTotalP')
        page.locator('#p3FeedbackResult').wait_for()
        for i in (0,len(frames)-1):
            if len(frames)>1:
                page.select_option('#selMoment',str(i))
            text = page.inner_text('#p3FeedbackResult')
            assert 'Picard' in text and '热平衡差' in text and '已过期' not in text, text
            for name, current in zip(('TOP','BOTTOM'),amps):
                assert f'{name} · 恒流 {current} A' in text, text
            assert 'OUT2' in text and '总铜损' in text and 'KCL' in text
            if amps[1] < 0:
                assert '压降 -' in text
            if draft['packages']:
                assert '结温反馈' in text and page.inner_text('#kpiMaxTj') != '—', text
            assert page.inner_text('#kpiPowerLabel') == ('本步功率' if i else '稳态功率')
            label = page.inner_text('#kpiTotalP')
            val, unit = label.split()
            assert abs(float(val)*{'W':1,'mW':.001,'µW':1e-6}[unit]-frames[i]['total_W']) < .000051
        print(tag,stats['backend'],data['nodes'],len(frames),frames[-1]['total_W'],flush=True)
        return data

    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'", timeout=90000)
    page.set_input_files('#fileGerber',coupon())
    page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')",timeout=30000)
    rail('devices')
    control('#btnAddSource').click()
    fill('.src-f[data-col="6"]',.35)
    control('#chkCopperOnly').check()
    page.click('.edit-cauer-btn')
    page.click('#btnCauerPreset4')
    page.click('#btnSaveCauer')
    control('#btnAddProbe').click()
    rail('solve')
    for field, value in [('selSolveMode','load'),('selRunMode','steady'),('selPureThermalMesh','p3'),('selP3Pitch','0.8')]:
        control('#'+field).select_option(value)
    fill('#inFocusMm',0)
    rail('devices')
    control('#btnImportPowerCsv').click()
    page.click('#pmSingleTab')
    page.select_option('#pmKind','mos_split')
    page.select_option('#pmNode','Junction')
    for field,value in [('pmTRef',25),('pmPCond',.08),('pmPSw',.01),('pmPOther',.01)]:
        fill('#'+field,value)
    page.fill('#pmKrTable','0,0.9\n25,1\n200,1.7')
    assert '停止求解' in page.inner_text('#pmKrHint')
    page.click('#btnSaveSinglePm')
    assert '已保存' in page.inner_text('#pmStatus')
    page.click('#dlgPowerModel .modal-foot .modal-close')
    rail('boundary')
    assert control('#chkNonlinear').is_checked()
    control('#chkCopperK').check()
    control('#selKLevel').select_option('2')
    control('#selConvInputMode').select_option('conv_only')
    control('#chkRadiation').check()
    fill('#inRelax',1)
    rail('solve')
    assert control('#chkP3Dc').is_enabled() and not page.is_visible('#thermalReuseControl')
    control('#selRunMode').select_option('pulse')
    fill('#inHeatS',1)
    fill('#inCoolS',0)
    fill('#inSteps',4)
    page.click('[data-solve-mode="dc"]')
    for idx,name,amps in [(0,'TOP',6),(1,'BOTTOM',3)]:
        if idx:
            control('#elNetAdd').click()
        fill('#elNetName',name)
        fill('#inElCurrent',amps)
        page.click(f'#layerStrip [data-layer="{idx}"]')
        ports = [('el_in',-140,0),('el_out',140,0)]
        if idx:
            ports = [('el_in',-140,0),('el_out',140,-75),('el_out',140,75)]
        for role,dx,dy in ports:
            control(f'[data-el-tool="{role}"]').click()
            box = page.locator('#canvas2d').bounding_box()
            x,y = box['x']+box['width']/2+dx,box['y']+box['height']/2+dy
            page.mouse.move(x-22,y-28)
            page.mouse.down()
            page.mouse.move(x+22,y+28,steps=5)
            page.mouse.up()
        assert page.locator('#tbodyElPorts [data-field="role"]').count()==len(ports)
    page.click('[data-solve-mode="thermal"]')
    rail('solve')
    control('#chkP3Dc').check()
    control('#p3Direction1').select_option('reverse')
    assert '恒流 -3 A' in page.inner_text('#p3DcRails'),page.inner_text('#p3DcRails')
    capture('setup')
    combined = solve('combined', [6,-3])
    page.locator('#chkThermalMesh').check()
    for i in (1,0):
        page.click(f'#layerStrip [data-layer="{i}"]')
        assert f'L{i+1}' in page.get_attribute('#thermalMeshToggle','title')
        capture(f'combined-L{i+1}')
    page.click('#btnDockExpand')
    page.locator('#p3FeedbackResult').scroll_into_view_if_needed()
    capture('diagnostics')
    page.click('#btnDockNormal')
    archive=out/'project.json'
    page.click('#btnProjectMenu')
    with page.expect_download(timeout=30000) as download:
        page.click('#btnSaveProject')
    download.value.save_as(archive)
    saved = json.loads(archive.read_text(encoding='utf-8-sig'))
    assert saved['independent_dc'] and saved['savedSimulation']['data']['independent_thermal']['feedback']==combined['independent_thermal']['feedback']
    control('#chkP3Dc').uncheck()
    assert '已过期' in page.inner_text('#p3FeedbackResult')
    page.set_input_files('#fileOpenProject',archive)
    page.click('#plDiscard')
    page.wait_for_function("document.querySelector('#headerProjectName').textContent==='project'", timeout=30000)
    rail('solve')
    assert control('#chkP3Dc').is_checked()
    page.click('#kpiTotalP')
    assert 'BOTTOM · 恒流 -3 A' in page.inner_text('#p3FeedbackResult')
    assert control('#p3Direction1').input_value()=='reverse'
    control('#p3Direction0').select_option('off')
    control('#p3Direction1').select_option('off')
    page.click('#btnRunSolve')
    assert len(jobs)==1 and '非零' in page.inner_text('#statusToast')
    control('#p3Direction1').select_option('forward')
    with page.expect_request('**/api/solve/run'):
        page.click('#btnRunSolve')
    page.click('#cancelWork')
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('仿真已停止')")
    page.wait_for_function("!document.querySelector('#btnRunSolve').disabled", timeout=30000)
    assert '已过期' in page.inner_text('#p3FeedbackResult')
    assert 'BOTTOM · 恒流 -3 A' in page.inner_text('#p3FeedbackResult')
    control('#selRunMode').select_option('steady')
    solve('restarted',[0,3])
    capture('restarted')
    page.click('[data-solve-mode="dc"]')
    assert '在此无效' in control('#elNetInfo').inner_text()
    assert page.input_value('#inElCurrent') in ('3','6')
    print('PASS signed multi-network P3, shared returns, junction, mesh layers, restore, cancellation, restart',flush=True)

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
