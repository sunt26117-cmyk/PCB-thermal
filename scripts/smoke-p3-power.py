"""Exercise P3 imported dissipation in Edge against a real isolated desktop server.
Usage: python -B scripts/smoke-p3-power.py NEW_EVIDENCE_DIR [DESKTOP_EXE]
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


def test(page):
    jobs = []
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

    def solve(tag):
        with page.expect_response('**/api/solve/run', timeout=90000) as got:
            page.click('#btnRunSolve')
        r = got.value
        body = r.body()
        assert r.ok, body[:500].decode(errors='replace')
        data = json.loads(body[4:4+int.from_bytes(body[:4], 'little')])
        draft = r.request.post_data_json
        for name, obj in [(tag, data), (tag+'-request', draft)]:
            (out/(name+'.json')).write_text(json.dumps(obj), encoding='utf8')
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled")
        stats = data['independent_thermal']
        assert stats['active'] and not stats['fallback'] and stats['display_mesh']['available']
        assert data['shell']['mode'] == 'metal' and data['aux_names'] == ['Tj_U1','Air','Shell_in','Shell_out']
        assert len(draft['packages']['U1']) == 4 and data['layers'] == 2
        print(tag, stats['backend'], data['nodes'], data['aux_steady'], flush=True)
        return data, draft

    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'", timeout=90000)
    page.set_input_files('#fileGerber', root/'public/sample/BLDC.zip')
    page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')", timeout=30000)
    page.click('[data-rail="devices"]')
    control('#btnAddSource').click()
    fill('.src-f[data-col="6"]', .5)
    control('#chkCopperOnly').check()
    page.click('.edit-cauer-btn')
    page.click('#btnCauerPreset4')
    page.click('#btnSaveCauer')
    control('#btnAddSource').click()
    fill('tr[data-idx="1"] .src-f[data-col="1"]', 2)
    fill('tr[data-idx="1"] .src-f[data-col="6"]', .25)
    control('#btnAddProbe').click()
    page.click('[data-rail="boundary"]')
    control('#selEnvMode').select_option('metal')
    fill('#inEncH', 32)
    fill('#inEncBotGap', 8)
    page.click('[data-rail="solve"]')
    control('#selSolveMode').select_option('load')
    control('#selRunMode').select_option('steady')
    control('#selPureThermalMesh').select_option('p3')
    control('#selP3Pitch').select_option('0.6')
    fill('#inFocusMm', 0)
    ref, initial = solve('constant')
    assert [(s[0], s[1], s[-1]) for s in initial['sources']] == [('U1',1,.5),('U2',2,.25)]
    # Decouple the nameplate watts from the schedule mean before the second solve.
    page.click('[data-rail="devices"]')
    fill('tr[data-idx="0"] .src-f[data-col="6"]', 3)
    fill('tr[data-idx="1"] .src-f[data-col="6"]', 4)
    page.click('[data-rail="solve"]')
    control('#selRunMode').select_option('pulse')
    fill('#inSteps', 4)

    # Independent time axes, reversed file order. Terminal values must contribute no joules.
    txt, csv = out/'second.txt', out/'first.csv'
    txt.write_text('time_ms\tU2(mW)\n0\t0\n500\t1000\n1000\t0\n2000\t9000\n')
    csv.write_text('time_s,U1(W)\n0,1\n1,0\n2,8\n')
    with page.expect_file_chooser() as picker:
        control('#btnImportProfileQuick').click()
    picker.value.set_files([txt, csv])
    page.locator('#dlgProfileImport').wait_for()
    preview = page.inner_text('#profilePreviewStats')
    assert '1.5 J' in preview and '2 W' in preview and '12 步' in page.inner_text('#profileStatus')
    page.screenshot(path=out/'import.png', animations='disabled')
    page.click('#btnConfirmProfileImport')
    page.locator('#dlgProfileImport').wait_for(state='hidden')
    assert page.input_value('#selRunMode') == 'multistage'
    data, draft = solve('multistage')
    assert draft['runMode'] == 'multistage' and draft['steps'] == 4
    expected = [dict(t=t, powers=dict(U1=a,U2=b)) for t,a,b in
                [(0,1,0),(.5,1,1),(1,0,0),(2,8,9)]]
    assert [s[-1] for s in draft['sources']] == [3,4]
    assert draft['multistage'] == expected, draft['multistage']
    stats = data['independent_thermal']
    schedule = stats['schedule']
    assert schedule['names'] == ['U1','U2'] and schedule['total_J'] == 1.5
    assert schedule['mean_W'] == [.5,.25] and schedule['energy_J'] == [1,.5]
    assert len(data['t']) == len(data['aux']) == len(data['z']) == 13
    assert data['t'][::4] == [0,.5,1,2] and len(schedule['steps']) == 12
    for key in ('steady','aux_steady'):
        assert len(ref[key][0]) == len(data[key][0])
        for a,b in zip(ref[key][0], data[key][0]):
            assert isclose(a,b,rel_tol=1e-7,abs_tol=1e-9), (a,b)
    for i,step in enumerate(schedule['steps'], 1):
        t = data['t'][i]
        assert step['t_s'] == t and step['dt_s'] == t-data['t'][i-1]
        assert step['source_W'] == [int(t <= 1), int(.5 < t <= 1)]
        energy = min(t,1)+min(.5,max(0,t-.5))
        assert isclose(step['input_J'],energy,abs_tol=1e-12)
        assert isclose(step['stored_J']+step['rejected_J'], energy, abs_tol=1e-7)
    tj = [row[0][0] for row in data['aux']]
    assert tj[0] == 0 and tj[8] > tj[-1] > 0
    print('Tj rise K',tj,'energy J',schedule['steps'][-1],flush=True)

    def readings(stale, capture=False):
        for key,name,rows in [('probe:0','P1',data['z']), ('aux:0','Tj_U1',data['aux'])]:
            peak = max(row[0][0] for row in rows)+draft['ambient']
            legend = page.locator(f'.legend-item-btn[data-series-key="{key}"]')
            legend.wait_for()
            assert f'{name}: 峰 {peak:.1f}°C' in legend.inner_text(), legend.inner_text()
        for i, watts in [(0,.75),(4,1),(5,2),(8,2),(9,0),(12,0)]:
            page.select_option('#selMoment', str(i))
            label = '本步功率' if i else '平均功率'
            assert page.inner_text('#kpiPowerLabel') == label
            assert float(page.inner_text('#kpiTotalP').split('W')[0]) == watts
            value = (tj[i] if i else ref['aux_steady'][0][0])+draft['ambient']
            assert abs(float(page.inner_text('#kpiMaxTj').split('°')[0])-value) <= .051
        page.click('#kpiTotalP')
        page.locator('#p3ScheduleResult').wait_for()
        log = page.inner_text('#p3ScheduleResult')
        assert ('结果已过期' in log) == stale and '1.5 J' in log and log.count('0 W') == 2, log
        if capture:
            page.wait_for_selector('#statusToast.visible',state='detached')
            page.screenshot(path=out/'power-log.png',animations='disabled')
        page.click('[data-kpi-tab="curves"]')
        toggle = page.locator('#chkThermalMesh')
        toggle.check()
        layers = stats['display_mesh']['layers']
        assert len({layer['sha256'] for layer in layers}) == 2
        for k,layer in enumerate(layers):
            page.click(f'#layerStrip [data-layer="{k}"]')
            hint = page.get_attribute('#thermalMeshToggle','title')
            assert toggle.is_checked() and f'L{k+1}' in hint and str(layer['vertices']) in hint, hint
            assert ('上次实际网格' in hint) == stale, hint

    readings(False, capture=True)
    page.mouse.move(0,0)
    page.screenshot(path=out/'solved.png', animations='disabled')
    # An incomplete replacement must leave both the schedule and the solved data intact.
    with page.expect_file_chooser() as picker:
        control('#btnImportProfileQuick').click()
    picker.value.set_files(csv)
    page.locator('#dlgProfileImport').wait_for()
    assert page.is_disabled('#btnConfirmProfileImport')
    assert 'U2' in page.inner_text('#profileImportWarnings')
    page.click('#dlgProfileImport .modal-foot .modal-close')
    page.locator('#dlgProfileImport').wait_for(state='hidden')

    def save(name):
        page.click('#btnProjectMenu')
        with page.expect_download(timeout=30000) as download:
            page.click('#btnSaveProject')
        archive = out/(name+'.json')
        download.value.save_as(archive)
        saved = json.loads(archive.read_text(encoding='utf-8-sig'))
        old = saved['savedSimulation']['data']
        assert old['aux'] == data['aux'] and old['z'] == data['z']
        assert old['independent_thermal']['schedule'] == schedule
        assert old['independent_thermal']['display_mesh'] == stats['display_mesh']
        return archive,saved

    archive,saved = save('project')
    assert saved['multistage'] == expected and not saved['savedSimulation'].get('stale')
    control('#selPureThermalMesh').select_option('board')
    page.set_input_files('#fileOpenProject',archive)
    page.click('#plDiscard')
    page.wait_for_function("document.querySelector('#headerProjectName').textContent==='project'",timeout=30000)
    assert page.input_value('#selRunMode') == 'multistage'
    readings(False)
    page.screenshot(path=out/'reopened.png')
    fill('.ms-watts[data-idx="0"][data-source="0"]', 2)
    readings(True)
    assert len(jobs) == 2
    with page.expect_request('**/api/solve/run') as pending:
        page.click('#btnRunSolve')
    assert pending.value.post_data_json['multistage'][0]['powers']['U1'] == 2
    page.click('#cancelWork')
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('仿真已停止')")
    page.wait_for_function("!document.querySelector('#btnRunSolve').disabled", timeout=30000)
    readings(True)
    page.screenshot(path=out/'cancelled.png')
    _,edited = save('edited')
    assert edited['multistage'][0]['powers']['U1'] == 2 and edited['savedSimulation']['stale']
    assert len(jobs) == 3
    fresh, inputs = solve('restarted')
    assert len(jobs) == 4 and inputs['multistage'] == edited['multistage']
    assert fresh['independent_thermal']['schedule']['total_J'] == 2
    assert fresh['aux'][0] == data['aux'][0] and fresh['aux'][1][0][0] > tj[1]
    assert '上次实际网格' not in page.inner_text('#solvedMeshLabel')
    page.click('[data-kpi-tab="verify"]')
    for action in ('#btnVerifySteps','#btnVerifyMesh'):
        page.click(action)
        assert '不支持 P3' in page.inner_text('#verifyHost')
    assert len(jobs) == 4
    print('P3 multistage import, steady reference, transient, layers, reopen, cancellation and retry passed',flush=True)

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
