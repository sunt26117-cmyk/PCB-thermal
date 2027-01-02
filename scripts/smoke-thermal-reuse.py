"""Run Edge against the desktop server. Usage: -B scripts/smoke-thermal-reuse.py NEW_DIR [EXE]"""
import json
from math import isclose
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter, sleep
from urllib.request import urlopen
from zipfile import ZipFile

from playwright.sync_api import sync_playwright


root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
sys.stdout.reconfigure(encoding='utf8')


def coupon():
    """Synthetic four-layer 24 x 18 mm board with a different copper pattern on each layer."""
    path = out/'coupon.zip'
    head = '%MOMM*%\n%FSLAX44Y44*%\n%LPD*%\n'
    with ZipFile(path, 'x') as z:
        z.writestr('board.gko', head+'%ADD10C,0.10*%D10*G01*X0Y0D02*X240000Y0D01*'
                   'X240000Y180000D01*X0Y180000D01*X0Y0D01*M02*')
        for n, name in zip((1, 2, 4, 6), ('top.gtl', 'inner1.g2', 'inner2.g3', 'bottom.gbl')):
            width = 24/n - (1.55 if n > 1 else 0)
            strips = ''.join(f'X{int((i+.5)*240000/n)}Y90000D03*' for i in range(n))
            z.writestr(name, head+f'%ADD10R,{width:.4f}X18*%D10*'+strips+'M02*')
    return path


def test(page, board, mode):
    p3 = mode == 'p3'
    key = 'independent_thermal' if p3 else 'mixed_mesh'
    token = '_thermal_cache_scope'
    jobs, previews, history = [], [], []
    endpoint = '/api/solve/run' if p3 else '/api/solve/submodel'

    def observe(req):
        if req.url.endswith(('/solve/run', '/solve/submodel')):
            jobs.append(req.url)
        elif req.url.endswith('/solve/preview'):
            previews.append(req.post_data_json.get(token))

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

    def solve(tag, hit, *, enabled=True, rotate=False):
        count = len(jobs)
        start = perf_counter()
        with page.expect_response('**'+endpoint, timeout=90000) as got:
            page.click('#btnRunSolve')
        r = got.value
        body = r.body()
        assert r.ok, body[:512].decode(errors='replace')
        data = json.loads(body[4:4+int.from_bytes(body[:4], 'little')])
        draft = r.request.post_data_json
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled")
        elapsed = perf_counter()-start
        assert len(jobs) == count+1 and draft['submodel']['reuse_cache'] is enabled
        assert token in draft and bool(draft[token]) == enabled and previews[-1] == draft[token]
        if history:
            assert (draft[token] != history[-1]) == rotate, (mode, tag)
        history.append(draft[token])
        stats = data[key]
        assert stats['active'] and data['layers'] == 4
        if p3:
            assert stats['display_mesh']['available'] and not stats['fallback']
        c = stats['job_cache']
        assert c['mesh_reused'] is hit and c['retained'] is enabled, (mode, tag, c)
        assert c['assembly_reused'] == (p3 and hit), (mode, tag, c)
        steady_lu = tag == 'steady-repeat' and stats['backend']['thermal']['actual'] == 'superlu'
        assert c['factor_reused'] == ((p3 and hit) or steady_lu), (mode, tag, c)
        if p3 and hit:
            assert c['steady_factor_reused'] and c['transient_factor_reused'] == (tag != 'dt'), c
        report = dict(mode=mode, tag=tag, duration_s=elapsed, cache=c, backend=stats['backend'],
                      kcu=draft['kcu'], watts=draft['sources'][0][-1], heat=draft['heat'],
                      steps=draft['steps'], probe=data['z'], peak=data['peak_ref_C'], nodes=data['nodes'])
        (out/f'{mode}-{tag}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(mode, tag, round(elapsed, 3), c['reason'], c['factor_detail'], flush=True)
        summary = page.locator('#thermalReuseSummary')
        summary.wait_for()
        text = summary.inner_text()
        assert '已过期' not in text and ('网格复用' if hit else '网格重建') in text, text
        assert ('矩阵复用' if c['assembly_reused'] else '矩阵重新组装') in text, text
        expected = '分解部分复用' if p3 and tag == 'dt' else '分解复用' if c['factor_reused'] else '分解未复用'
        assert expected in text, text
        summary.click()
        log = page.locator('#thermalReuseLog')
        log.wait_for()
        detail = log.inner_text()
        assert c['reason'] in detail and c['factor_detail'] in detail and '结果已过期' not in detail, detail
        title = page.inner_text('#logHost .sp-archive-box:not(#thermalReuseLog) .sub-box-title')
        assert ('P3 独立分层' if p3 else '整板混合网格') in title and '已完成' in title, title
        if not p3:
            assert c['board_operator_reused'] is hit
            assert ('板级热离散矩阵复用' if hit else '板级热离散矩阵重建') in detail, detail
            assert '热网络矩阵重新组装' in detail and c['assembly_s'] >= c['network_s'] > 0
        if tag in ('power', 'dt' if p3 else 'regraded'):
            page.wait_for_selector('#statusToast.visible', state='detached')
            page.mouse.move(0, 0)
            reuse.scroll_into_view_if_needed()
            page.screenshot(path=out/f'{mode}-{tag}.png', animations='disabled')
        page.click('[data-rtab="curves"]')
        return report

    page.on('request', observe)
    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'", timeout=90000)
    page.set_input_files('#fileGerber', board)
    page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')", timeout=30000)
    rail('devices')
    page.click('#btnAddSource')
    fill('.src-f[data-col="6"]', 1)
    page.click('#btnAddProbe')
    rail('solve')
    for key_id, value in [('selSolveMode','load'), ('selRunMode','pulse'), ('selPureThermalMesh',mode)]:
        control('#'+key_id).select_option(value)
    if p3:
        control('#selP3Pitch').select_option('0.6')
    else:
        control('#selSubHybridQuality').select_option('fast')
        control('#selSubMixedBackend').select_option('direct')
        control('#subAutoContinueMesh').check()
    for key_id, value in [('inHeatS',2), ('inCoolS',0), ('inSteps',4), ('inFocusMm',0)]:
        fill('#'+key_id, value)
    reuse = control('#chkSubReuseCache')
    assert reuse.is_visible() and reuse.is_checked() and reuse.is_enabled()
    cold = solve('cold', False)
    warm = solve('warm', True)
    assert cold['probe'] == warm['probe'] and cold['peak'] == warm['peak']
    rail('devices')
    watts = 2 if p3 else 1.01
    fill('.src-f[data-col="6"]', watts)
    page.locator('#chkThermalMesh').check()
    page.click('#layerStrip [data-layer="1"]')
    assert '上次实际网格' in page.inner_text('#solvedMeshLabel')
    assert '已过期' in page.inner_text('#thermalReuseSummary')
    page.click('#thermalReuseSummary')
    assert '结果已过期' in page.inner_text('#thermalReuseLog') and len(jobs) == 2
    page.click('[data-rtab="curves"]')
    rail('solve')
    adjusted = solve('power', True)
    assert adjusted['watts'] == watts and adjusted['nodes'] == cold['nodes']
    for a,b in zip(cold['probe'], adjusted['probe'], strict=True):
        assert isclose(watts*a[0][0], b[0][0], rel_tol=1e-6, abs_tol=1e-8), (a,b)
    if not p3:
        # On this coupon the higher heat flux changes the adaptive grading.
        rail('devices')
        fill('.src-f[data-col="6"]', 2)
        rail('solve')
        adjusted = solve('regraded', False)
        assert adjusted['nodes'] != cold['nodes'] and '加密计划' in adjusted['cache']['reason']
    fill('#inHeatS', 1)
    dt = solve('dt', True)
    assert dt['heat'] == 1 and dt['probe'][-1][0][0] < adjusted['probe'][-1][0][0]
    rail('boundary')
    fill('#inKCu', 380)
    rail('solve')
    changed = solve('material', False)
    assert changed['kcu'] == 380 and changed['probe'] != dt['probe']
    page.click('#btnProjectMenu')
    with page.expect_download(timeout=30000) as download:
        page.click('#btnSaveProject')
    path = out/f'{mode}-project.json'
    download.value.save_as(path)
    raw = path.read_text(encoding='utf-8-sig')
    assert token not in raw and history[-1] not in raw
    assert json.loads(raw)['savedSimulation']['data'][key]['job_cache'] == changed['cache']
    page.set_input_files('#fileOpenProject', path)
    page.click('#plDiscard')
    page.wait_for_function("name => document.querySelector('#headerProjectName').textContent === name", arg=path.stem)
    assert len(jobs) == (5 if p3 else 6)
    assert solve('reopened', False, rotate=True)['probe'] == changed['probe']
    reuse.uncheck()
    off = solve('disabled', False, enabled=False, rotate=True)
    assert off['probe'] == changed['probe']
    reuse.check()
    assert solve('enabled', False, rotate=True)['probe'] == off['probe']
    if p3:
        rail('devices')
        fill('.src-f[data-col="6"]', 0)
        rail('solve')
        with page.expect_response('**'+endpoint) as failed:
            page.click('#btnRunSolve')
        assert failed.value.status == 400 and '正功率' in failed.value.json()['error']
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled")
        rail('devices')
        fill('.src-f[data-col="6"]', 2)
        rail('solve')
        assert solve('after-failure', False, rotate=True)['probe'] == off['probe']
        # Exercise a real cancellation while rebuilding a different, finer mesh.
        control('#selP3Pitch').select_option('0.3')
        with page.expect_request('**'+endpoint) as pending:
            page.click('#btnRunSolve')
        assert pending.value.post_data_json[token] == history[-1]
        page.click('#cancelWork')
        page.wait_for_function("document.querySelector('#statusToast').textContent.includes('仿真已停止')")
        page.wait_for_function("!document.querySelector('#btnRunSolve').disabled", timeout=30000)
        assert '结果已过期' in page.inner_text('#thermalReuseLog')
        control('#selP3Pitch').select_option('0.6')
        assert solve('retry', False, rotate=True)['probe'] == off['probe']
    else:
        control('#selRunMode').select_option('steady')
        steady = solve('steady', False)
        repeated = solve('steady-repeat', True)
        assert steady['peak'] == repeated['peak']


cmd = [str(Path(sys.argv[2]).resolve(strict=True))] if len(sys.argv)>2 else [sys.executable, '-B', str(root/'desktop/app_desktop.py')]
env = dict(os.environ, LOCALAPPDATA=str(out/'profile'))
for key in list(env):
    if key.startswith('PCB_THERMAL_') or key in ('PYTHONPATH','PYPARDISO_MKL_RT'):
        del env[key]
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
base = f'http://127.0.0.1:{port}'
proc = subprocess.Popen(cmd+['--headless','--port',str(port)], env=env, cwd=out,
                        stdout=(out/'server.log').open('xb'), stderr=subprocess.STDOUT)
try:
    board = coupon()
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
        try:
            for mode in ('p3', 'smart'):
                page = browser.new_page(viewport={'width':1600, 'height':960})
                page.set_default_timeout(10000)
                errors = []
                page.on('pageerror', lambda e:errors.append(str(e)))
                page.on('dialog', lambda d:d.accept())
                test(page, board, mode)
                assert not errors, errors
                page.close()
        except Exception:
            print(errors, page.locator('body').inner_text()[-500:], flush=True)
            page.screenshot(path=out/'failure.png')
            raise
        finally:
            browser.close()
finally:
    if proc.poll() is None:
        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL)
