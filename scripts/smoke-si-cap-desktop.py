"""Exercise SI through a local desktop server. Supply a NEW output directory and optional frozen EXE.

For source runs include pinned GroundTruth src in PYTHONPATH. The frozen process
runs with no PYTHONPATH or PCB_THERMAL_* overrides and an isolated profile.
"""
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
from time import sleep
from urllib.request import urlopen
from zipfile import ZipFile

from playwright.sync_api import sync_playwright


def coupon(out):
    fixture = runpy.run_path(str(Path(__file__).with_name('smoke-si-board.py')))['distributed_artwork']()
    board = out/'coupon.zip'
    with ZipFile(board, 'x') as z:
        z.writestr('edge.gko', fixture['edge']['text'])
        for item in [*fixture['files'], fixture['drill']]:
            z.writestr(item['name'], item['text'])
    return board


def test(page, base, out):
    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'", timeout=90000)
    page.set_input_files('#fileGerber', coupon(out))
    page.wait_for_function("document.querySelector('#gerberReportItems').textContent.includes('铜厚暂按')", timeout=30000)
    page.click('#btnSignalIntegrity')
    for role, net in [('sources', 'A'), ('receivers', 'B'), ('reference', 'R')]:
        control = page.locator(f'[data-net-role="{role}"]:enabled')
        control.fill(net)
        control.press('Enter')
    for role, net in [('sources', 'A'), ('receivers', 'B')]:
        for key, pad in zip(('start', 'end', 'ref_start', 'ref_end'), (f'J{net}_1', f'J{net}_2', 'JR_1', 'JR_2')):
            page.select_option(f'[data-pad="{role}.{key}"]', pad)
    page.click('#si-tab-conditions')
    page.fill('[data-setting="er"]', '4.2')
    page.get_by_label('仅计算已知项，保留缺项提示').check()

    def solve(tag):
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        with page.expect_response('**/api/solve/run', timeout=90000) as got:
            page.click('#si-transient-run')
        reply = got.value
        raw = reply.body()
        assert reply.ok, raw[:800].decode(errors='replace')
        data = json.loads(raw if raw.startswith(b'{') else raw[4:4+int.from_bytes(raw[:4], 'little')])['signal_integrity']
        draft = reply.request.post_data_json
        assert draft['signal_integrity']['action'] == 'board_transient'
        for name, obj in [(tag, data), (tag+'-request', draft)]:
            (out/(name+'.json')).write_text(json.dumps(obj, allow_nan=False), encoding='utf8')
        page.locator('#si-tab-results[aria-selected=true]').wait_for()
        if tag != 'baseline':
            report = data['peec']
            assert report['status'] == 'estimated' and not report['applied'], report['warnings']
            assert report['distributed']['total_pF'] > 0
            assert data['waveform'] == old['waveform'] and data['matrix'] == old['matrix']
            print(tag, report['backend'], 'ΣC pF', report['distributed']['total_pF'], 'mesh mm', report['mesh_mm'])
        return data

    old = solve('baseline')
    page.click('#si-tab-conditions')
    page.locator('.si-peec-settings > summary').click()
    page.select_option('#si-peec-mode', 'distributed')
    page.fill('#si-peec-mesh', '.1')
    page.fill('#si-distributed-mhz', '0,20,140')
    result = solve('distributed')
    frames = result['peec']['drives'][0]['frequencies']
    assert [f['frequency_Hz'] for f in frames] == [0, 20e6, 140e6]
    assert frames[0]['cap_abs_A'] == 0 and frames[-1]['cap_abs_A'] > 0
    for frame in frames:
        cut = frame['cut']
        current = sum(complex(r['cut_real_A'], r['cut_imag_A']) for r in frame['layers'])
        current += sum(complex(cut[k+'_real_A'], cut[k+'_imag_A']) for k in ('branch', 'displacement'))
        assert abs(current - 1) < 1e-4 and frame['kcl_error_A'] < 1e-4
    page.select_option('#si-peec-frequency', '2')
    page.check('#si-peec-overlay')
    page.select_option('#si-peec-layer', '1')
    assert '140 MHz' in page.inner_text('#si-return-legend')
    panel = page.locator('.si-peec-results')
    panel.get_by_text('位移净电流', exact=True).scroll_into_view_if_needed()
    page.screenshot(path=out/'distributed.png')
    page.click('#si-tab-conditions')
    page.select_option('#si-peec-mode', 'pair')
    page.select_option('#si-pair-order', '0')
    for key, value in dict(mhz='0,115,175', rs_p='10', rs_n='10', rl_p='1000', rl_n='1000', rd='120').items():
        page.fill(f'[data-pair-field="{key}"]', value)
    page.check('#si-pair-distributed')
    pair = solve('pair')
    assert [r['frequency_Hz'] for r in pair['peec']['matrices']] == [0, 115e6, 175e6]
    assert '含分布电容' in page.inner_text('#si-peec-status')
    assert page.locator('#si-peec-overlay').is_hidden()
    panel.get_by_text('Hdc 共→差', exact=True).scroll_into_view_if_needed()
    page.screenshot(path=out/'pair.png')
    print('PASS desktop Gerber ZIP, independent unit-current sweep, signed current balance, loaded pair, unchanged transient')


def main():
    root = Path(__file__).resolve().parents[1]
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    frozen = len(sys.argv) > 2
    cmd = [str(Path(sys.argv[2]).resolve(strict=True))] if frozen else [sys.executable, '-B', str(root/'desktop/app_desktop.py')]
    env = dict(os.environ, LOCALAPPDATA=str(out/'profile'))
    for key in list(env):
        if key.startswith('PCB_THERMAL_') or key == 'PYPARDISO_MKL_RT' or (frozen and key == 'PYTHONPATH'):
            del env[key]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    print(cmd)
    with (out/'server.log').open('xb') as log:
        proc = subprocess.Popen(cmd+['--headless', '--port', str(port)], env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                with urlopen(base+'/health', timeout=2) as health:
                    assert json.load(health)['ok']
                break
            except OSError:
                assert proc.poll() is None
                sleep(.5)
        else:
            raise TimeoutError('Desktop /health unavailable')
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='msedge', headless=True)
            page = browser.new_page(viewport={'width': 1600, 'height': 960})
            page.set_default_timeout(15000)
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            try:
                test(page, base, out)
                assert not errors, errors
            except Exception:
                print(errors, page.locator('body').inner_text()[-500:])
                page.screenshot(path=out/'failure.png')
                raise
            finally:
                browser.close()
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
