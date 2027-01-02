"""Exercise P3 signed current imports and feedback in Edge against a real isolated desktop server.
Usage: python -B scripts/smoke-p3-current.py NEW_EVIDENCE_DIR [DESKTOP_EXE]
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
    prompts = []
    def confirm(dialog):
        prompts.append(dialog.message)
        if '板铜' in dialog.message and sum('板铜' in m for m in prompts)==1:
            dialog.dismiss()
        else:
            dialog.accept()
    page.on('dialog',confirm)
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

    def solve(tag, power=False):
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
        cfg = draft['independent_thermal']['dc']
        second = cfg['additional_networks'][0]
        assert not any('current_A' in x or 'binding' in x for x in [cfg,second])
        assert 'electrical' not in draft and cfg['waveform']==dict(mode='total',interpolation='linear',
            points=[[0,6],[.5,-6],[1,6]])
        assert second['waveform']==dict(mode='ports',interpolation='left_hold',
            points=[[0,0,2,-2],[.3,-3,1,2],[.3001,3,-1,-2],[1,0,0,0]])
        feedback = stats['feedback']
        frames = feedback['frames']
        clock=stats['current_schedule']
        assert isclose(clock['total_J'],clock['device_J']+clock['copper_J'])
        assert isclose(clock['copper_J'],sum(row['energy_J'] for row in clock['networks']))
        assert len(frames) == data['fields_meta']['moments'] == stats['current_schedule']['steps']+1
        assert .3001 in data['t'] and .3 in data['t']
        assert isclose(frames[0]['networks'][0]['current_A'],0,abs_tol=1e-12)
        assert isclose(frames[0]['networks'][0]['rms_A'],6/3**.5)
        assert frames[1]['networks'][1]['rms_A']==0 and frames[1]['networks'][1]['joule_W']>0
        for i,f in enumerate(frames):
            assert f['iterations'] > 0 and max(abs(f['balance_W']),abs(f['residual_W'])) < 1e-7
            assert isclose(f['total_W'],sum(f['source_W'])+f['joule_W'],abs_tol=1e-9)
            assert [n['name'] for n in f['networks']] == ['TOP','BOTTOM']
            assert isclose(sum(n['joule_W'] for n in f['networks']), f['joule_W'], abs_tol=1e-9)
            for n in f['networks']:
                assert abs(sum(n['port_A'])) < 1e-7 and abs(n['power_error_W']) < 1e-7
                assert isclose(n['terminal_W'],n['joule_W'],abs_tol=1e-8) and n['joule_W']>0
                if i: assert f['t_s']==data['t'][i]
        if power:
            schedule=stats['schedule']
            assert isclose(schedule['device_J']+schedule['copper_J'],schedule['total_J'])
            assert isclose(schedule['copper_J'],sum(row['energy_J'] for row in stats['current_schedule']['networks']))
        page.click('#kpiTotalP')
        page.locator('#p3FeedbackResult').wait_for()
        for i in (0,1,len(frames)-1):
            page.select_option('#selMoment',str(i))
            text = page.inner_text('#p3FeedbackResult')
            for token in ('Picard','热平衡差','TOP · I(t)','BOTTOM · I(t)','RMS','OUT2','总铜损','KCL','结温反馈','全程铜损',
                          '步初→步末左限' if i else '全记录平均损耗稳态参考'):
                assert token in text,text
            assert '已过期' not in text and '已关断' not in text
        print(tag,stats['backend'],data['nodes'],len(frames),stats['current_schedule'],flush=True)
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
    control('#selElReturnMode').select_option('split')
    page.click('[data-solve-mode="thermal"]')
    rail('solve')
    control('#chkP3Dc').check()
    control('#p3Direction1').select_option('reverse')
    assert '恒流 -3 A' in page.inner_text('#p3DcRails'),page.inner_text('#p3DcRails')

    def start(i, content, name):
        control('#p3Import'+str(i)).click()
        page.set_input_files('#p3CurrentFile',dict(name=name,mimeType='text/plain',buffer=content.encode()))
        page.locator('#p3CurrentInterpolation:enabled').wait_for()
    def column(i, col, unit=None):
        row=page.locator('#p3CurrentMapping > div').nth(i)
        fields=row.locator('select')
        fields.nth(0).select_option(str(col))
        if unit: fields.nth(1).select_option(unit)

    start(0,'time\tV(x)\tI(R1)\n0\t2\t6\n.5\t2\t-6\n1\t2\t6','top.txt')
    page.select_option('#p3CurrentInterpolation','linear')
    column(0,0,'s')
    assert not page.locator('#p3CurrentMapping option[value="1"]').count()
    column(1,2,'A')
    assert page.is_enabled('#applyP3Current'),page.inner_text('#p3CurrentStatus')
    capture('top')
    page.click('#applyP3Current')
    bottom='OUT2_A,time_ms,IN_A,OUT1_mA\n-2,0,0,2000\n2,300,-3,1000\n-2,300.1,3,-1000\n0,1000,0,0'
    start(1,bottom,'bottom.csv')
    page.select_option('#p3CurrentMode','ports')
    page.select_option('#p3CurrentInterpolation','left_hold')
    column(1,2)
    column(2,3)
    column(3,3)
    assert page.is_disabled('#applyP3Current') and '同一列' in page.inner_text('#p3CurrentStatus')
    column(3,0)
    assert page.is_enabled('#applyP3Current'),page.inner_text('#p3CurrentStatus')
    capture('bottom')
    page.click('#applyP3Current')
    assert '逐端口' in page.inner_text('#p3DcRails')
    assert not page.locator('#p3Direction1').count()
    start(1,bottom.replace('2000','3000'),'invalid.csv')
    page.select_option('#p3CurrentInterpolation','left_hold')
    for i,j in enumerate([2,3,0],1): column(i,j)
    assert page.is_disabled('#applyP3Current') and 'KCL' in page.inner_text('#p3CurrentStatus')
    page.click('#dlgP3Current .modal-foot .modal-close')
    fill('#inHeatS',0.0001)
    assert float(page.input_value('#inHeatS'))==0.0001
    page.click('#btnRunSolve')
    assert not jobs and '外推' in page.inner_text('#statusToast')
    fill('#inHeatS',1)
    page.click('#btnRunSolve')
    assert not jobs and any('板铜' in m for m in prompts), (prompts,page.inner_text('#statusToast'))
    solve('pulse')
    rail('solve')
    with page.expect_file_chooser() as picker:
        control('#btnImportProfileQuick').click()
    picker.value.set_files(dict(name='devices.csv',mimeType='text/plain',
        buffer=b'time_s,U1(W)\n0,0.1\n0.4,0.05\n1,0\n'))
    page.click('#btnConfirmProfileImport')
    assert page.input_value('#selRunMode')=='multistage'
    combined=solve('combined',True)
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
    assert 'bottom.csv' not in archive.read_text(encoding='utf-8-sig')
    assert 'p3_direction' not in saved['electrical']['additional_networks'][0]
    assert saved['independent_dc'] and saved['savedSimulation']['data']['independent_thermal']['feedback']==combined['independent_thermal']['feedback']
    control('#chkP3Dc').uncheck()
    assert '已过期' in page.inner_text('#p3FeedbackResult')
    page.set_input_files('#fileOpenProject',archive)
    page.click('#plDiscard')
    page.wait_for_function("document.querySelector('#headerProjectName').textContent==='project'", timeout=30000)
    rail('solve')
    assert control('#chkP3Dc').is_checked()
    page.click('#kpiTotalP')
    assert 'BOTTOM · I(t)' in page.inner_text('#p3FeedbackResult')
    control('#p3Import1').click()
    assert '0.3001' in page.inner_text('#p3CurrentPreview')
    page.keyboard.press('Escape')
    fill('#inSteps',5)
    with page.expect_request('**/api/solve/run') as got:
        page.click('#btnRunSolve')
    assert got.value.post_data_json['independent_thermal']['dc']['waveform']['points'][1]==[.5,-6]
    page.click('#cancelWork')
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('仿真已停止')")
    page.wait_for_function("!document.querySelector('#btnRunSolve').disabled", timeout=30000)
    assert '已过期' in page.inner_text('#p3FeedbackResult')
    assert 'BOTTOM · I(t)' in page.inner_text('#p3FeedbackResult')
    solve('restarted',True)
    capture('restarted')
    page.click('[data-solve-mode="dc"]')
    assert '在此无效' in control('#elNetInfo').inner_text()
    assert page.input_value('#inElCurrent') in ('3','6')
    fill('#elNetName','OTHER')
    page.click('[data-solve-mode="thermal"]')
    rail('solve')
    assert '重新导入' in control('#p3DcHint').inner_text()
    page.click('#btnRunSolve')
    assert len(jobs)==4 and '重新导入' in page.inner_text('#statusToast')
    print('PASS P3 total PWL + simultaneous signed ports, LTspice TXT and CSV, P(t), junction, thermal mesh, reopen, cancellation, mapping guard',flush=True)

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
