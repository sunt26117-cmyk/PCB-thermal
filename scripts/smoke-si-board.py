"""Offline integration test for the SI panel, exact picks, extraction and saved inputs.

Uses the same optional Playwright installation as smoke-full-ui.py. The browser
runs project sources in memory and calls the real Python engine for every solve.
"""
import argparse
import math
import re
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))
from verify_si_board_transient import artwork
import engine

HTML = """<!doctype html><meta charset="UTF-8">
<link rel="stylesheet" href="/web/styles.css">
<link rel="stylesheet" href="/web/signal-integrity.css">
<link rel="stylesheet" href="/web/modal.css">
<button id="launch">Open</button>
<script type="module">
import {initSignalIntegrity} from './web/signal-integrity.js';
window.panel = initSignalIntegrity({
  button: document.getElementById('launch'), request: cfg => window.solve(cfg),
  getProject: () => window.stack, hasBoard: () => true,
  getBoard: () => window.preview
});
</script>"""


def check_spice_download(page, spice_dir, filename, result, ngspice):
    with page.expect_download() as pending:
        page.locator('[data-si-spice]:visible').click()
    download = pending.value
    assert Path(download.suggested_filename).suffix.lower() == '.cir', download.suggested_filename
    lines = download.path().read_bytes().decode('ascii').splitlines()
    assert lines and lines[0].startswith('PCB Thermal'), lines[:1]
    cards = [line.lower().split() for line in lines[1:] if line.strip()]
    assert any(card[0] == '.tran' and len(card) >= 3 for card in cards), 'Missing .tran analysis'
    assert cards and cards[-1] == ['.end'], 'Missing final .end'
    if spice_dir:
        download.save_as(spice_dir / filename)
    if ngspice:
        # Only these two fixed, locally generated test circuits are run.
        completed = subprocess.run([ngspice, '-n', '-b', str(download.path())], timeout=90,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors='replace', check=True)
        for node, key in [('out', 'waveform'), ('raw', 'baseline')]:
            expected = result[key]['receivers'][0]
            for suffix, target in [('peak_mv', expected['peak_abs_mV']),
                                   ('sample_v', expected['sample_mV'] * .001)]:
                name = node + '_' + suffix
                match = re.search(rf'(?m)^{name}\s*=\s*(\S+)', completed.stdout)
                assert match, completed.stdout[-1500:]
                value = float(match[1])
                print(filename, name, 'ngspice', value, 'solver', target)
                assert math.isclose(value, target, rel_tol=.002, abs_tol=1e-10), (name, value, target)



def smoke(page, screenshots, bldc, spice_dir=None, ngspice=None):
    if bldc:
        from verify_si_board_caps import bldc_input
        from verify_submodel import _base_payload
        payload = bldc_input()
        preview = engine.run(dict(_base_payload(), **payload, rasterMM=.1), preview=True)
    else:
        payload = artwork(with_series=True)
        preview = None
    calls = []
    failures = []

    def route(request):
        relative = request.request.url.removeprefix('http://si.local/')
        if not relative:
            return request.fulfill(body=HTML, content_type='text/html')
        item = (ROOT / 'public' / relative).resolve()
        if not item.is_relative_to(ROOT / 'public/web') or item.suffix not in ('.css', '.js'):
            return request.abort()
        request.fulfill(path=item, content_type='text/css' if item.suffix == '.css' else 'text/javascript')

    def solve(cfg):
        result = engine.run(dict(payload, signal_integrity=cfg))['signal_integrity']
        calls.append((cfg, result))
        return result

    page.on('pageerror', lambda error: failures.append(str(error)))
    page.set_default_timeout(10000)
    page.route('**/*', route)
    page.expose_function('solve', solve)
    page.goto('http://si.local/')
    page.evaluate('data => Object.assign(window, data)', dict(
        stack=dict(cu=payload['cu'], gaps=payload.get('gaps'), thick=1.6, viaWall=payload['plate']),
        preview=preview))
    page.click('#launch')
    page.click('#si-tab-wave')
    page.locator('#si-view-wave').get_by_text('从当前板计算').click()
    page.wait_for_selector('#si-transient-run:enabled', timeout=60000)
    canvas = page.locator('#si-board-canvas')

    def pick(role, x, y):
        page.locator(f'[data-target="{role}"]').click()
        box = canvas.bounding_box()
        scale = (min(box['width'], box['height']) - 44) / 10
        canvas.click(position=dict(x=box['width']/2 + (x-5)*scale, y=box['height']/2 + (5-y)*scale))
        page.wait_for_selector('#si-transient-run:enabled')
        assert calls[-1][0]['action'] == 'board_pick' and calls[-1][1]['net'], calls[-1][0]

    def net(role, name):
        field = page.locator(f'[data-net-role="{role}"]')
        field.fill(name)
        field.press('Enter')
        page.wait_for_selector('#si-transient-run:enabled')

    def pair(role, first, last):
        for key, pad in [('start', first), ('end', last), ('ref_start', 'JR_1'), ('ref_end', 'JR_2')]:
            page.select_option(f'[data-pad="{role}.{key}"]', pad)

    if bldc:
        from verify_si_board_transient import settings
        cfg = settings()
        net('reference', 'GND')
        net('sources', 'W')
        net('receivers', 'H_A')
        page.select_option('[data-component="series"]', 'R3')
        page.fill('[data-setting="value_ohm"]', '100')
        page.select_option('[data-component="shunt"]', 'C6')
        page.fill('[data-setting="value_pF"]', '1000')
        for role, terminals in [('sources', ('P7_1', 'Q6_4', 'P4_2', 'R2_1')),
                                ('receivers', ('P1_1', 'P5_1', 'C11_1', 'C6_1'))]:
            for key, value in zip(('start', 'end', 'ref_start', 'ref_end'), terminals):
                page.select_option(f'[data-pad="{role}.{key}"]', value)
            box = page.locator(f'.si-tr-{role} details')
            box.locator('summary').click()
            for key, value in cfg[role][0].items():
                if key not in ('name', 'port'):
                    box.locator(f'[data-setting="{key}"]').fill(str(value))
            box.locator('summary').click()
        page.fill('[data-setting="er"]', '4.2')
        page.locator('.si-tr-physics summary').click()
        page.fill('[data-setting="temperature_C"]', '55')
        page.locator('.si-tr-physics summary').click()
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        page.locator('.si-tr-setup').evaluate('el => el.scrollTop = el.scrollHeight')
        if screenshots:
            page.screenshot(path=screenshots / 'bldc-ports.png')
        page.click('#si-transient-run')
        page.wait_for_selector('.si-board-results .si-grid-cell', timeout=180000)
        req, res = calls[-1]
        assert req['receivers'][0]['series']['other_net'] == '$1N3189'
        assert req['receivers'][0]['component']['side'] == 'source'
        assert not res['omitted'] and not failures, failures
        peak = res['waveform']['receivers'][0]['peak_abs_mV']
        assert 0 < peak < res['baseline']['receivers'][0]['peak_abs_mV']
        check_spice_download(page, spice_dir, 'bldc.cir', res, ngspice)
        if screenshots:
            page.screenshot(path=screenshots / 'bldc-result.png')
            page.locator('.si-tr-view').evaluate('el => el.scrollTop = el.scrollHeight')
            page.screenshot(path=screenshots / 'bldc-wave.png')
        print('PASS BLDC W → H_A → R3, C6 on source side, peak mV', peak)
        return

    pick('sources.name', 4, 1)
    assert page.input_value('[data-net-role="sources"]') == 'A'
    net('receivers', 'B')
    net('reference', 'R')
    pair('sources', 'JA_1', 'JA_2')
    pair('receivers', 'JB_1', 'JB_2')
    pick('sources.start', 1.5, 1.)
    pick('receivers.component', 5., 2.8)
    assert page.input_value('[data-component="shunt"]') == 'C7'
    page.fill('[data-setting="value_pF"]', '470')
    page.fill('[data-setting="er"]', '4.2')
    if screenshots:
        page.screenshot(path=screenshots / 'ports.png')

    def run():
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        page.click('#si-transient-run')
        page.wait_for_selector('.si-board-results .si-grid-cell', timeout=30000)
        assert calls[-1][0]['action'] == 'board_transient'
        return calls[-1]

    cfg, result = run()
    assert cfg['receivers'][0]['component']['pad'] == 'C7_1'
    assert result['baseline'] and result['matrix'][0][0]['cm_pF'] > 0
    if screenshots:
        page.screenshot(path=screenshots / 'results.png')
    page.locator('.si-grid-cell:visible').first.click()
    page.wait_for_selector('#si-board-canvas:visible')
    page.fill('[data-setting="value_pF"]', '220')
    assert not page.locator('.si-tr-submit input').last.is_checked()
    _, changed = run()
    assert changed['extraction_reused']
    assert result['waveform'] != changed['waveform']
    page.locator('.si-grid-cell:visible').first.click()
    # Select resistor R7 on the actual board, then put C8 on the input side.
    page.click('#si-board-fit')
    pick('receivers.series', 4.1, 2.8)
    assert page.input_value('[data-component="series"]') == 'R7'
    page.fill('[data-setting="value_ohm"]', '330')
    page.select_option('[data-pad="receivers.end"]', 'JE_2')
    page.select_option('[data-component="shunt"]', 'C8')
    page.fill('[data-setting="value_pF"]', '220')
    cfg, rc = run()
    receiver = cfg['receivers'][0]
    assert receiver['component']['side'] == 'input' and receiver['series']['other_net'] == 'E'
    assert rc['matrix'][0][0]['cm_input_pF'] > 0 and rc['matrix'][0][0]['cm_source_pF'] > 0
    page.locator('.si-grid-cell:visible').first.click()
    page.locator('.si-tr-receivers').get_by_text('反向').click()
    assert page.input_value('[data-net-role="receivers"]') == 'E'
    assert page.input_value('[data-pad="receivers.end"]') == 'JB_1'
    page.locator('.si-tr-receivers').get_by_text('反向').click()
    page.select_option('[data-component="series"]', '')
    page.select_option('[data-pad="receivers.end"]', 'JB_2')
    page.select_option('[data-component="shunt"]', '@virtual')
    page.select_option('[data-pad="receivers.pad"]', 'C7_1')
    page.select_option('[data-pad="receivers.ground_pad"]', 'C7_2')
    page.fill('[data-setting="value_pF"]', '220')
    page.locator('.si-tr-sources').get_by_text('＋ 施扰').click()
    net('sources', 'D')
    pair('sources', 'JD_1', 'JD_2')
    page.locator('.si-tr-receivers').get_by_text('＋ 受扰').click()
    net('receivers', 'E')
    pair('receivers', 'JE_1', 'JE_2')
    _, multi = run()
    assert len(multi['matrix']) == len(multi['matrix'][0]) == 2
    assert not multi['omitted'], multi['omitted']
    check_spice_download(page, spice_dir, 'demo.cir', multi, ngspice)
    page.locator('.si-grid-cell:visible').first.click()
    draft = page.evaluate('panel.getDraft()')
    page.evaluate('draft => panel.restoreDraft(draft)', draft)
    page.wait_for_selector('#si-transient-run:enabled')
    assert page.input_value('[data-setting="value_pF"]') == '220'
    assert not page.locator('.si-tr-submit input').last.is_checked()
    assert not page.locator('.si-board-results canvas').is_visible()
    page.click('#si-tab-board')
    page.click('#si-open-screen')
    page.click('#si-tab-multi')
    page.locator('#si-view-multi').get_by_text('从当前板计算').click()
    assert canvas.is_visible()
    assert not failures, failures
    print('PASS Gerber SI pick, board capacitor, recalculation, 2x2, draft restore and tab navigation')


if __name__ == '__main__':
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', help='Local Chromium executable, defaults to Microsoft Edge')
    parser.add_argument('--screenshots', type=Path)
    parser.add_argument('--ngspice', help='Optional external ngspice executable to compare peak and sample')
    parser.add_argument('--spice-dir', type=Path, help='Save the checked ngspice download to this directory')
    parser.add_argument('--bldc', action='store_true', help='Use the repository BLDC archive and trial RC conditions')
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    if args.spice_dir:
        args.spice_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**(dict(executable_path=args.browser) if args.browser else dict(channel='msedge')))
        page = browser.new_page(viewport=dict(width=1366, height=850))
        try:
            smoke(page, args.screenshots, args.bldc, args.spice_dir, args.ngspice)
        except Exception:
            print(page.locator('body').inner_text()[-750:])
            if args.screenshots:
                page.screenshot(path=args.screenshots/'failure.png')
            raise
        finally:
            browser.close()
