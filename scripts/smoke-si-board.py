"""Offline integration test for the SI panel, exact picks, extraction and saved inputs.

Uses the same optional Playwright installation as smoke-full-ui.py. The browser
runs project sources in memory and calls the real Python engine for every solve.
"""
import argparse
import base64
import json
import struct
import math
import re
import subprocess
from pathlib import Path
import sys
from unittest.mock import patch

AUDIT_DIR = None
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
  button: document.getElementById('launch'),
  async request(cfg) {
    const result = await window.solve(cfg);
    if (cfg.action === 'board_transient' && window.deferSiResult) {
      await new Promise(resolve => { window.releaseSiSolve = resolve; });
    }
    return result;
  },
  async onSave() {
    window.savedSiDrafts ??= [];
    window.savedSiDrafts.push(window.panel.getDraft());
    return {name: 'SI smoke fixture'};
  },
  getProject: () => window.stack, hasBoard: () => window.boardImported,
  getBoard: () => window.preview
});
</script>"""


def tab(page, name):
    control = page.locator('#si-tab-' + name)
    control.click()
    assert control.get_attribute('aria-selected') == 'true'


def wait_ready(page, timeout=10000):
    page.locator('#si-transient-run:enabled').wait_for(state='attached', timeout=timeout)


def board_view(page):
    canvas = page.locator('#si-board-canvas')
    box = canvas.bounding_box()
    assert box and box['width'] > 200 and box['height'] > 200, box
    probes = []
    for x, y in ((.32, .39), (.66, .58)):
        # Read the board coordinates at fixed screen positions. Two positions
        # detect both camera translation and scale through the public readout.
        canvas.dispatch_event('pointermove', {
            'clientX': box['x'] + x * box['width'], 'clientY': box['y'] + y * box['height'],
        })
        probes.append(page.locator('#si-board-coordinate').inner_text())
    assert all('mm' in value for value in probes) and probes[0] != probes[1], probes
    assert canvas.evaluate('el => window.originalSiCanvas === el')
    return box, page.input_value('#si-layer'), probes


def canvas_image(page):
    return page.locator('#si-board-canvas').evaluate('el => el.toDataURL()')


def check_form_footer(page):
    scroll = page.locator('.si-tr-scroll').bounding_box()
    footer = page.locator('.si-tr-submit').bounding_box()
    assert scroll and footer and scroll['y'] + scroll['height'] <= footer['y'] + 1, (scroll, footer)


def check_workspace(page, screenshots):
    canvas = page.locator('#si-board-canvas')
    canvas.evaluate('el => window.originalSiCanvas = el')
    assert page.get_by_role('tab').all_text_contents() == ['选网与回流', '工况与滤波', '结果']
    assert page.locator('#si-tab-board').get_attribute('aria-selected') == 'true'
    initial = board_view(page)
    page.click('#si-board-in')
    page.click('#si-board-in')
    zoomed = board_view(page)
    assert zoomed[0] == initial[0] and zoomed[2] != initial[2]
    box = zoomed[0]
    x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 40, y - 32, steps=5)
    page.mouse.up()
    assert board_view(page)[2] != zoomed[2]
    layer = page.locator('#si-layer')
    layer.select_option(index=1)
    before = board_view(page)
    assert before[1] != initial[1]
    draft = page.evaluate('panel.getDraft().board.transient')
    image = canvas_image(page)
    right = page.locator('.si-tr-scroll')
    check_form_footer(page)
    board_scroll = right.evaluate('el => { el.scrollTop = 96; return el.scrollTop; }')
    assert board_scroll > 0
    conditions_scroll = 0
    for name in ('conditions', 'results', 'board'):
        tab(page, name)
        assert board_view(page) == before, name
        assert canvas_image(page) == image, name
        assert page.evaluate('panel.getDraft().board.transient') == draft, name
        if name == 'conditions':
            check_form_footer(page)
            conditions_scroll = right.evaluate('el => { el.scrollTop = 120; return el.scrollTop; }')
            assert conditions_scroll > 0
        if screenshots:
            page.screenshot(path=screenshots / f'bldc-workspace-{name}.png')
    assert right.evaluate('el => el.scrollTop') == board_scroll
    tab(page, 'conditions')
    assert right.evaluate('el => el.scrollTop') == conditions_scroll
    tab(page, 'board')
    page.click('#si-open-screen')
    page.locator('#si-back-map').wait_for()
    assert board_view(page) == before
    assert canvas_image(page) == image
    assert page.evaluate('panel.getDraft().board.transient') == draft
    if screenshots:
        page.screenshot(path=screenshots / 'bldc-workspace-screen.png')
    page.click('#si-expand')
    assert page.locator('#si-expand').get_attribute('aria-pressed') == 'true'
    page.click('#si-expand')
    assert page.locator('#si-expand').get_attribute('aria-pressed') == 'false'
    assert board_view(page) == before
    page.click('#si-back-map')
    assert board_view(page) == before
    assert canvas_image(page) == image
    assert page.evaluate('panel.getDraft().board.transient') == draft
    print('PASS BLDC zoom, pan, layer, canvas placement, painted selection and draft across tabs and screening')
    return before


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



def audit(page, name, target):
    """Optional reproducible viewport checks on the live dialog, including its inner scroll areas."""
    if not AUDIT_DIR:
        return
    target.wait_for()
    initial = page.viewport_size
    session = page.context.new_cdp_session(page)
    for width, height, theme in [(1366, 768, 'dark'), (1920, 1080, 'dark'), (1100, 700, 'dark'),
                                 (1366, 768, 'light'), (1093, 614, 'light')]:
        # Approximate 1366 × 768 at 125% without changing Windows settings.
        scale = 1.25 if width == 1093 else 1
        session.send('Emulation.setDeviceMetricsOverride', dict(
            width=width, height=height, deviceScaleFactor=scale, mobile=False))
        page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
        target.evaluate("el => el.scrollIntoView({block:'center',inline:'nearest'})")
        page.evaluate("() => document.fonts.ready.then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))")
        metrics = page.evaluate("""() => [...document.querySelectorAll(
            'dialog.si-modal, .si-tr-view, .si-tr-scroll, .si-tr-submit, .si-grid-scroll, .si-result-scroll, .si-board-results, .si-tr-component, .si-peec-results'
        )].filter(el => el.clientWidth).map(el => [el.id || el.className, el.clientWidth, el.scrollWidth,
            el.clientHeight, el.scrollHeight, getComputedStyle(el).overflowY])""")
        stem = AUDIT_DIR / f'{name}-{width}x{height}-{theme}'
        if scale > 1:
            stem = stem.with_name(stem.name + '-125pct')
        # Playwright's screenshot helper can restore its cached viewport on CDP overrides.
        image = base64.b64decode(session.send('Page.captureScreenshot', {'format': 'png'})['data'])
        size = struct.unpack('>II', image[16:24])
        assert all(abs(actual - css * scale) < 1 for actual, css in zip(size, (width, height))), (stem, size)
        stem.with_suffix('.png').write_bytes(image)
        stem.with_suffix('.json').write_text(json.dumps(metrics), encoding='utf8')
        for label, w, content, h, total, overflow in metrics:
            # These fixtures fit horizontally. Longer user matrices may scroll locally.
            assert content <= w + 1, (stem, label, w, content)
            if label in ('si-tr-view', 'si-tr-scroll') and total > h:
                assert overflow in ('auto', 'scroll'), (stem, label, overflow)
    session.send('Emulation.clearDeviceMetricsOverride')
    session.detach()
    page.evaluate("delete document.documentElement.dataset.theme")
    page.set_viewport_size(initial)


def check_advice(page, net, calls):
    net('sources', 'W')
    page.click('#si-recommend-victim')
    pick = page.locator('[data-victim="H_B"]')
    pick.wait_for(timeout=30000)
    report = next(r for c, r in reversed(calls) if c['action'] == 'board_candidates')
    assert report['scope'] == 'geometry_only' and len(report['rows']) <= 24
    assert '同层' in page.locator('.si-candidate-list').inner_text()
    audit(page, 'nets', pick)
    pick.click()
    assert page.input_value('[data-net-role="receivers"]') == 'H_B'
    refs = page.locator('.si-tr-reference')
    assert refs.filter(has_text='PGND').count()
    refs.filter(has=page.get_by_text('GND', exact=True)).get_by_text('设为默认').click()
    audit(page, 'reference', refs.filter(has=page.get_by_text('GND', exact=True)))
    for role, direction in [('sources', 'P7_1 → U1_12'), ('receivers', 'P2_1 → R4_1')]:
        box = page.locator(f'.si-tr-{role} .si-port-advice')
        box.locator('summary').click()
        select = box.locator('select')
        value = select.locator('option').filter(has_text=direction).get_attribute('value')
        select.select_option(value)
        box.get_by_text('确认方向并补齐空位').click()
    assert page.input_value('[data-pad="receivers.ref_start"]') == 'C5_1'
    assert page.input_value('[data-pad="receivers.ref_end"]') == 'C4_1'
    assert page.input_value('[data-pad="sources.ref_end"]') == 'U1_8'
    tab(page, 'conditions')
    page.fill('[data-setting="er"]', '4.2')
    page.fill('[data-setting="frequency_kHz"]', '20')
    page.get_by_label('仅计算已知项，保留缺项提示').check()
    confirm = page.locator('.si-tr-submit input[type=checkbox]').last
    assert not confirm.is_checked()
    confirm.check()
    page.click('#si-transient-run')
    page.wait_for_selector('.si-board-results .si-grid-cell', timeout=180000)
    cfg, result = calls[-1]
    assert cfg['reference'] == 'GND' and cfg['receivers'][0]['name'] == 'H_B'
    print('PASS BLDC W shortlist -> H_B, GND, user-directed pads and transient',
          result['waveform']['receivers'][0]['peak_abs_mV'], 'mV, omitted', result['omitted'])


def distributed_artwork():
    # Shared outer reference contacts with two vias to the lower plate under A/B.
    from verify_si_peec import coupon
    from verify_si_peec_pair import sample
    data = coupon()
    data['files'][0] = sample(True)['files'][0]
    data['files'][1]['text'] = data['files'][1]['text'].replace('Y288000', 'Y220000').replace('8.4X0.9', '8.4X4.0')
    data['drill']['text'] = data['drill']['text'].replace('Y28.80000', 'Y22.00000')
    return data


def check_distributed(page, run, calls):
    page.get_by_label('仅计算已知项，保留缺项提示').check()
    _, old = run()
    tab(page, 'conditions')
    page.locator('.si-peec-settings > summary').click()
    page.select_option('#si-peec-mode', 'distributed')
    page.fill('#si-peec-mesh', '.1')
    page.fill('#si-distributed-mhz', '0,20,115.123')
    draft = page.evaluate('panel.getDraft()')
    assert 'confirmed' not in draft['board']['transient']['peec']
    page.evaluate('draft => panel.restoreDraft(draft)', draft)
    wait_ready(page)
    tab(page, 'conditions')
    assert page.input_value('#si-distributed-mhz') == '0,20,115.123'
    assert not page.locator('.si-tr-submit input').last.is_checked()
    assert '确认介电常数 Dk' in page.locator('.si-tr-consent').inner_text()
    page.get_by_label('仅计算已知项，保留缺项提示').check()
    cfg, result = run()
    assert cfg['peec']['confirmed'] and cfg['peec']['hz'] == [0, 20000000, 115123000]
    report = result['peec']
    assert report['status'] == 'estimated' and not report['applied'], report['warnings']
    assert result['waveform'] == old['waveform'] and result['matrix'] == old['matrix']
    assert report['distributed']['total_pF'] > 0 and report['distributed']['er'] == 4.2
    before = len(calls)
    summary = page.locator('#si-peec-capacitance')
    summary.locator('summary').click()
    assert all(s in summary.inner_text() for s in ('L1–L2', 'L1 A', 'L1 B', 'L2 R'))
    audit(page, 'distributed-capacitance', summary.locator('summary'))
    freq = page.locator('#si-peec-frequency')
    assert freq.locator('option').all_text_contents() == ['0 Hz', '20 MHz', '115.123 MHz']
    freq.select_option('2')
    assert freq.get_attribute('title') == '115123000 Hz'
    page.locator('#si-peec-overlay').check()
    page.select_option('#si-peec-layer', '1')
    assert page.locator('#si-return-legend').is_visible() and len(calls) == before
    host = page.locator('.si-peec-results')
    assert all(s in host.inner_text() for s in ('位移净电流', '最大节点 KCL', '开路感应 Zt', '施扰 Z'))
    assert report['drives'][0]['frequencies'][2]['cap_abs_A'] > 0
    audit(page, 'distributed', host.get_by_text('导电 / 位移', exact=True))
    from signal_integrity import peec_model
    with patch.object(peec_model, 'backend', side_effect=ImportError('missing GroundTruth')):
        _, fallback = run()
    assert fallback['peec']['status'] == 'fallback' and fallback['waveform'] == old['waveform']
    assert '已降级' in host.inner_text() and 'missing GroundTruth' in host.inner_text()
    assert summary.is_hidden() and freq.is_hidden() and page.locator('#si-return-legend').is_hidden()
    tab(page, 'conditions')
    page.select_option('#si-peec-mode', 'pair')
    page.select_option('#si-pair-order', '0')
    for key, value in dict(mhz='0,115,175', rs_p='10', rs_n='10', rl_p='1000', rl_n='1000', rd='120').items():
        page.fill(f'[data-pair-field="{key}"]', value)
    page.check('#si-pair-distributed')
    assert not page.locator('.si-tr-submit input').last.is_checked()
    cfg, result = run()
    assert cfg['peec']['distributed'] and cfg['peec']['pair']['confirmed']
    report = result['peec']
    assert report['status'] == 'estimated' and not report['applied'], report['warnings']
    assert result['waveform'] == old['waveform'] and result['matrix'] == old['matrix']
    assert '含分布电容' in page.locator('#si-peec-status').inner_text()
    assert 'Hdc 共→差' in host.inner_text() and summary.is_visible() and freq.is_hidden()
    audit(page, 'distributed-pair', host.get_by_text('Hdc 共→差', exact=True))
    print('PASS Edge distributed sweep and loaded pair, saved inputs, frequency and layer selection, original transient')


def check_pair(page, run):
    page.get_by_label('仅计算已知项，保留缺项提示').check()
    _, old = run()
    tab(page, 'conditions')
    page.locator('.si-peec-settings > summary').click()
    page.select_option('#si-peec-mode', 'pair')
    page.fill('#si-peec-mesh', '.1')
    page.select_option('#si-pair-order', '0')
    for key, value in dict(mhz='0,115,175', rs_p='10', rs_n='10', rl_p='1000', rl_n='1000', rd='120').items():
        page.fill(f'[data-pair-field="{key}"]', value)
    assert not page.locator('.si-tr-submit input').last.is_checked()
    assert '共用参考脚' in page.locator('.si-tr-consent').inner_text()
    cfg, result = run()
    report = result['peec']
    assert report['status'] == 'estimated' and not report['applied'], report['warnings']
    assert result['waveform'] == old['waveform'] and result['omitted'] == old['omitted']
    assert cfg['peec']['pair']['hz'] == [0, 115000000, 175000000]
    host = page.locator('#si-peec-matrices')
    assert 'Hdc 共→差' in host.inner_text() and 'Hcd 差→共' in host.inner_text()
    assert '175 MHz' in host.inner_text() and 'P A' in host.inner_text()
    host.locator('summary').nth(1).click()
    audit(page, 'mixed', host.locator('summary').nth(1))
    assert host.get_by_text('175 MHz', exact=True).get_attribute('title') == '175000000 Hz'
    assert 'Z (Ω) PN' in host.inner_text() and '互易差' in host.inner_text()
    assert page.locator('#si-peec-overlay').is_hidden()
    tab(page, 'conditions')
    page.select_option('#si-pair-order', '1')
    assert not page.locator('.si-tr-submit input').last.is_checked()
    _, swapped = run()
    assert 'P B' in host.inner_text()
    assert swapped['peec']['matrices'][1]['h_mixed'][0][1][1]*report['matrices'][1]['h_mixed'][0][1][1] < 0
    print('PASS Edge explicit P/N assignment, independent loads, actual frequency rows, sign swap, original transient')


def check_record(page, run):
    source = page.locator('.si-tr-sources .si-tr-conditions')
    if source.get_attribute('open') is None:
        source.locator('summary').click()
    source.locator('[data-stimulus-mode]').select_option('custom')
    # Synthetic tab-delimited LTspice-style export, one common time column.
    lines = ['time\tV(out)\tI(L1)']
    for k in range(2001):
        t = k*.5e-9
        a = math.cos(2*math.pi*115e6*t+.3)
        b = math.cos(2*math.pi*175e6*t-.7)
        lines.append(f'{t:.12e}\t{3+a+2*b:.12e}\t{-.25-.8*a+.6*b:.12e}')
    for channel, col in [('voltage', '2'), ('current', '3')]:
        selector = source.locator(f'[data-stimulus-channel="{channel}"]')
        selector.select_option('pwl')
        panel = source.locator('.si-tr-component').filter(has=page.locator(f'[data-stimulus-channel="{channel}"]'))
        panel.get_by_label('原始时间单位').select_option('s')
        panel.locator('[data-stimulus-field="valueColumn"]').fill(col)
        panel.locator('input[type=file]').set_input_files(
            dict(name='synthetic.txt', mimeType='text/plain', buffer='\n'.join(lines).encode()))
        panel.get_by_text('2001 点', exact=False).wait_for()
    page.fill('[data-setting="duration_ns"]', '1000')
    page.fill('[data-setting="step_ns"]', '0.1')
    audit(page, 'txt', panel.get_by_label('原始时间单位'))
    _, old = run()
    tab(page, 'conditions')
    page.locator('.si-peec-settings > summary').click()
    assert page.locator('#si-peec-mode option[value=replace]').is_disabled()
    page.select_option('#si-peec-mode', 'preview')
    page.fill('#si-peec-mesh', '.2')
    cfg, result = run()
    preview = result['peec']
    assert cfg['engine'] == 'ngspice' and result['waveform'] == old['waveform']
    assert preview['status'] == 'estimated' and not preview['applied'], preview['warnings']
    frames = preview['drives'][0]['frequencies']
    assert [row['frequency_Hz'] for row in frames] == [0., 115e6, 175e6]
    page.check('#si-peec-overlay')
    page.locator('#si-return-legend').wait_for()
    for index in (1, 2):
        page.select_option('#si-peec-frequency', index=index)
        option = page.locator('#si-peec-frequency option:checked')
        assert ('115 MHz' if index == 1 else '175 MHz') in option.inner_text()
        assert option.get_attribute('title') == str(int(frames[index]['frequency_Hz'])) + ' Hz'
        text = page.locator('.si-peec-results').inner_text()
        assert '实际截面净流' in text and '∠' in text and '实际面电流' in text
        assert '1 A 激励' in page.locator('#si-return-legend').inner_text()
    audit(page, 'peec', page.locator('#si-peec-frequency'))
    print('PASS synthetic LTspice TXT V/I -> DC, 115 and 175 MHz, unit overlay, signed cut, unchanged ngspice')


def check_advanced(page, run, screenshots, spice_dir, calls):
    # Isolate the virtual ladder at B's outlet so that the baseline measures
    # precisely the effect of the ordered R and C added in the editor.
    page.select_option('[data-component="shunt"]', '')
    source = page.locator('.si-tr-sources .si-tr-conditions')
    if source.get_attribute('open') is None:
        source.locator('summary').click()
    source.locator('[data-stimulus-mode]').select_option('custom')
    source.locator('[data-stimulus-channel="voltage"]').select_option('pwl')
    csv = 'Time(ns),Probe(mV)\n0,0\n12,0\n32,5000\n312,5000\n332,0\n980,0'
    source.get_by_label('原始幅值单位').select_option('mV')
    bad_csv = '0e+,2e-\n12,5000\n32,0'
    source.locator('input[type=file]').set_input_files(
        {'name': 'malformed-voltage.csv', 'mimeType': 'text/csv', 'buffer': bad_csv.encode()})
    preview = source.get_by_role('status')
    preview.filter(has_text=re.compile(r'\S')).wait_for()
    assert '第 1 行' in preview.inner_text(), preview.inner_text()
    calls_before = len(calls)
    page.locator('.si-tr-submit input[type=checkbox]').last.check()
    page.click('#si-transient-run')
    status = page.locator('#si-transient-status').inner_text()
    assert '电压激励' in status and '第 1 行' in status, status
    assert len(calls) == calls_before
    if screenshots:
        preview.scroll_into_view_if_needed()
        page.screenshot(path=screenshots / 'advanced-invalid-csv.png')
    source.locator('input[type=file]').set_input_files(
        {'name': 'scope-voltage.csv', 'mimeType': 'text/csv', 'buffer': csv.encode()})
    source.get_by_text('6 点 · 0 至 980 ns').wait_for()
    source.locator('[data-stimulus-channel="current"]').select_option('sine')
    source.locator('[data-stimulus-field="frequency_kHz"]').fill('2000')
    source.locator('[data-stimulus-field="amplitude"]').fill('0.4')
    source.locator('summary').click()
    ladder = page.locator('.si-ladder')
    ladder.locator(':scope > summary').click()
    ladder.locator('[data-add-part="R"]').click()
    ladder.locator('[data-ladder-field="ohm"]').fill('220')
    for kind in ('L', 'FB'):
        ladder.locator(f'[data-add-part="{kind}"]').click()
        item = ladder.locator('.si-ladder-item').last
        item.get_by_text('导入阻抗曲线并拟合').click()
        data = ['GHz,R(ohm),X(ohm)']
        for i in range(1, 101):
            x = 2j*math.pi*i*1e7*220e-9
            z = .08 + (x if kind == 'L' else x*330/(330+x))
            data.append(f'{i/100},{z.real},{z.imag}')
        item.locator('input[type=file]').set_input_files(
            dict(name='part.txt', mimeType='text/plain', buffer='\n'.join(data).encode()))
        item.get_by_label('固定 DCR', exact=False).fill('0.08')
        item.get_by_text('预览拟合').click()
        audit(page, 'fit-' + kind, item.get_by_text('确认应用到此元件').locator('..'))
        item.get_by_text('确认应用到此元件').click()
        for field, expected in [('nH', 220), ('dcr_ohm', .08), ('ohm', 330)]:
            if field != 'ohm' or kind == 'FB':
                assert math.isclose(float(item.locator(f'[data-ladder-field="{field}"]').input_value()), expected)
        assert '固定 DCR 0.08 Ω' in item.locator('.si-fit-note').inner_text()
        item.locator('[data-ladder-field="nH"]').fill('221')
        assert item.locator('.si-fit-note').count() == 0
        assert 'fit' not in page.evaluate('panel.getDraft().board.transient.receivers[0].ladder.at(-1)')
        item.get_by_text('移除', exact=True).click()
    ladder.locator('[data-add-part="C"]').click()
    ladder.get_by_text('导入阻抗曲线并拟合').click()
    upload = ladder.locator('input[type=file]')
    upload.set_input_files(dict(name='single.txt', mimeType='text/plain', buffer=b'Hz,Z(ohm)\n1e8,600'))
    ladder.get_by_text('预览拟合').click()
    ladder.get_by_text('单点无法拟合', exact=False).wait_for()
    data = ['MHz,R(ohm),X(ohm)']
    for mhz in range(10, 601, 10):
        w = 2*math.pi*mhz*1e6
        data.append(f'{mhz},0.12,{w*2e-9-1/(w*330e-12)}')
    upload.set_input_files(dict(name='part.csv', mimeType='text/csv', buffer='\n'.join(data).encode()))
    ladder.get_by_label('起频 Hz', exact=False).fill('15000000')
    ladder.get_by_text('预览拟合').click()
    ladder.get_by_text('59 点 · 复阻抗', exact=False).wait_for()
    audit(page, 'fit-C', ladder.get_by_text('59 点 · 复阻抗', exact=False))
    ladder.get_by_text('取消', exact=True).click()
    assert ladder.locator('[data-ladder-field="pF"]').input_value() == '1000'
    ladder.get_by_text('导入阻抗曲线并拟合').click()
    ladder.get_by_text('预览拟合').click()
    ladder.get_by_text('确认应用到此元件').click()
    assert math.isclose(float(ladder.locator('[data-ladder-field="pF"]').input_value()), 330)
    assert math.isclose(float(ladder.locator('[data-ladder-field="esl_nH"]').input_value()), 2)
    note = ladder.locator('.si-fit-note')
    assert '20 MHz 至 600 MHz · 59 点' in note.inner_text()
    assert 'PWM 基频不能代表边沿频谱' in note.inner_text()
    part_expr = 'panel.getDraft().board.transient.receivers[0].ladder.at(-1)'
    previous = page.evaluate(part_expr)
    ladder.get_by_text('导入阻抗曲线并拟合').click()
    upload.set_input_files(dict(name='bad.txt', mimeType='text/plain', buffer=b'Hz,Z(ohm)\n1e8,600'))
    ladder.get_by_text('预览拟合').click()
    ladder.get_by_text('单点无法拟合', exact=False).wait_for()
    assert page.evaluate(part_expr) == previous
    replacement = '\n'.join(data).replace(',0.12,', ',0.15,')
    upload.set_input_files(dict(name='new.csv', mimeType='text/csv', buffer=replacement.encode()))
    ladder.get_by_label('止频 Hz', exact=False).fill('555000000')
    ladder.get_by_text('预览拟合').click()
    ladder.get_by_text('确认应用到此元件').wait_for()
    ladder.get_by_text('取消', exact=True).click()
    assert page.evaluate(part_expr) == previous
    ladder.get_by_text('导入阻抗曲线并拟合').click()
    ladder.get_by_text('预览拟合').click()
    ladder.get_by_text('确认应用到此元件').click()
    assert '10 MHz 至 550 MHz · 55 点' in note.inner_text()
    applied_note = note.inner_text()
    page.fill('[data-setting="duration_ns"]', '1000')
    page.fill('[data-setting="step_ns"]', '1')
    assert page.input_value('[data-si-engine]') == 'auto'
    if screenshots:
        page.screenshot(path=screenshots / 'advanced-ports.png')

    with patch.dict('os.environ', {'PCB_THERMAL_NGSPICE': str(Path(__file__).with_suffix('.no-ngspice'))}):
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        page.click('#si-transient-run')
        page.get_by_text('未找到 ngspice', exact=False).wait_for(timeout=30000)
        wait_ready(page)
        assert page.locator('#si-tab-conditions').get_attribute('aria-selected') == 'true'
        assert not page.locator('.si-board-results .si-grid-cell').count()
        if screenshots:
            page.screenshot(path=screenshots / 'advanced-missing-ngspice.png')
    cfg, result = run()
    assert cfg['engine'] == 'ngspice' and not cfg['periodic']
    stimulus = cfg['sources'][0]['stimulus']
    assert stimulus['voltage']['points'] == [[0, 0], [12, 0], [32, 5], [312, 5], [332, 0], [980, 0]]
    assert stimulus['current']['kind'] == 'sine' and stimulus['current']['amplitude'] == .4
    r, c = cfg['receivers'][0]['ladder']
    assert (r['kind'], r['connection'], r['ohm']) == ('R', 'series', 220)
    assert (c['kind'], c['connection']) == ('C', 'shunt') and math.isclose(c['pF'], 330)
    assert 'fit' not in c
    assert math.isclose(c['esr_ohm'], .15) and math.isclose(c['esl_nH'], 2)
    wave = result['waveform']
    assert wave['engine'] == 'ngspice' and wave['raw_points'] > 20 and wave['duration_ns'] == 1000
    active, baseline = [result[key]['receivers'][0] for key in ('waveform', 'baseline')]
    for row in (active, baseline):
        assert row['time_ns'][0] == 0 and row['time_ns'][-1] == 1000
        assert len(row['time_ns']) == len(row['total_mV']) and all(map(math.isfinite, row['total_mV']))
    assert 0 < active['peak_abs_mV'] < baseline['peak_abs_mV']
    view = page.locator('.si-board-results:visible')
    assert view.locator('canvas').is_visible() and view.get_by_text('滤波对照', exact=True).is_visible()
    baseline_toggle = view.get_by_label('未滤波基线', exact=True)
    assert baseline_toggle.is_checked()
    baseline_toggle.uncheck()
    baseline_toggle.check()
    with page.expect_download() as pending:
        view.get_by_role('button', name='导出波形 CSV').click()
    download = pending.value
    lines = download.path().read_text(encoding='utf-8-sig').splitlines()
    assert lines[0] == 'time_ns,total_mV,baseline_mV'
    samples = [[float(value) for value in line.split(',')] for line in lines[1:]]
    assert [sample[0] for sample in samples] == active['time_ns']
    assert math.isclose(max(abs(sample[1]) for sample in samples), active['peak_abs_mV'])
    assert math.isclose(max(abs(sample[2]) for sample in samples), baseline['peak_abs_mV'])
    spectrum = active['spectrum']
    assert spectrum['available'] and spectrum['dominant_mV'] > 0
    view.locator('.si-spectrum summary').click()
    chart = view.locator('.si-spectrum svg')
    audit(page, 'spectrum', chart)
    audit(page, 'table', view.locator('.si-results-table').first)
    audit(page, 'wave', view.locator('canvas'))
    audit(page, 'compare', view.locator('.si-results-table').filter(has_text='滤波对照'))
    chart.hover()
    assert 'mV' in view.locator('.si-spectrum p').first.inner_text()
    view.get_by_role('button', name='查看全频带').click()
    view.get_by_role('button', name='放大低频段').click()
    with page.expect_download() as pending:
        view.get_by_role('button', name='导出频谱 CSV').click()
    lines = pending.value.path().read_text(encoding='utf-8-sig').splitlines()
    assert lines[0] == 'frequency_kHz,amplitude_mV'
    pairs = [tuple(map(float, line.split(','))) for line in lines[1:]]
    assert pairs == list(zip(spectrum['frequency_kHz'], spectrum['amplitude_mV']))
    assert (spectrum['dominant_kHz'], spectrum['dominant_mV']) in pairs
    assert chart.locator('path').count() == 2
    assert 'MHz' in view.locator('.si-spectrum-axis').inner_text()
    assert '13.43 mV' in view.inner_text() and '86.02 mV' in view.inner_text()
    with page.expect_download() as pending:
        view.get_by_role('button', name='导出前后同频 CSV').click()
    lines = pending.value.path().read_text(encoding='utf-8-sig').splitlines()
    assert lines[0] == 'frequency_kHz,baseline_mV,filtered_mV'
    assert [tuple(map(float, line.split(','))) for line in lines[1:]] == list(zip(
        spectrum['frequency_kHz'], baseline['spectrum']['amplitude_mV'], spectrum['amplitude_mV'], strict=True))
    with page.expect_download() as pending:
        view.locator('[data-si-spice]').click()
    download = pending.value
    assert download.suggested_filename == 'SI-board.cir'
    assert download.path().read_text(encoding='utf-8-sig') == wave['deck']
    if spice_dir:
        download.save_as(spice_dir / 'advanced.cir')
    if screenshots:
        baseline_toggle.scroll_into_view_if_needed()
        page.screenshot(path=screenshots / 'advanced-result.png')

    view.locator('.si-grid-cell').first.click()
    draft = page.evaluate('panel.getDraft()')
    page.evaluate('saved => panel.restoreDraft(saved)', draft)
    wait_ready(page)
    tab(page, 'conditions')
    saved = page.evaluate('panel.getDraft().board.transient')
    assert saved == draft['board']['transient']
    assert saved['receivers'][0]['ladder'][-1]['fit']['points'] == 55
    assert saved['sources'][0]['stimulus']['voltage']['text'] == csv
    assert not page.locator('.si-tr-submit input').last.is_checked()
    if source.get_attribute('open') is None:
        source.locator('summary').click()
    assert source.locator('textarea').input_value() == csv
    assert source.locator('[data-stimulus-channel="current"]').input_value() == 'sine'
    if ladder.get_attribute('open') is None:
        ladder.locator(':scope > summary').click()
    assert ladder.locator('[data-ladder-field="ohm"]').input_value() == '220'
    assert math.isclose(float(ladder.locator('[data-ladder-field="pF"]').input_value()), 330)
    assert note.inner_text() == applied_note
    restored_cfg, restored = run()
    assert restored_cfg == cfg
    assert math.isclose(restored['waveform']['receivers'][0]['peak_abs_mV'], active['peak_abs_mV'], rel_tol=1e-9)
    stamp = page.locator('#si-tr-snapshot')
    assert '已过期' not in stamp.inner_text()
    tab(page, 'conditions')
    ladder.locator('[data-ladder-field="ohm"]').fill('270')
    edited = page.evaluate('panel.getDraft().board.transient')
    assert edited['receivers'][0]['ladder'][0]['ohm'] == '270'
    page.get_by_text('查看上次结果（已过期）').click()
    audit(page, 'stale', view.locator('.si-results-table').first)
    assert '已过期' in stamp.inner_text() and '220' in view.locator('[data-detail]').inner_text()
    assert view.locator('.si-grid-cell').first.is_disabled()
    assert view.locator('[data-si-spice]').is_disabled()
    assert view.get_by_role('button', name='导出波形 CSV').is_disabled()
    assert page.evaluate('panel.getDraft().board.transient') == edited
    tab(page, 'conditions')
    with patch.dict('os.environ', {'PCB_THERMAL_NGSPICE': str(Path(__file__).with_suffix('.no-ngspice'))}):
        page.locator('.si-tr-submit input').last.check()
        page.click('#si-transient-run')
        page.get_by_text('未找到 ngspice', exact=False).first.wait_for(timeout=30000)
        wait_ready(page)
    tab(page, 'results')
    assert '未找到 ngspice' in stamp.inner_text()
    tab(page, 'conditions')
    page.evaluate('window.deferSiResult = true')
    page.click('#si-transient-run')
    page.wait_for_function('typeof window.releaseSiSolve === "function"', timeout=30000)
    page.click('#si-cancel')
    page.evaluate('window.releaseSiSolve(); window.deferSiResult = false')
    wait_ready(page)
    tab(page, 'results')
    assert '已取消' in stamp.inner_text() and '220' in view.locator('[data-detail]').inner_text()
    assert page.evaluate('panel.getDraft().board.transient') == edited
    run()
    assert '已过期' not in stamp.inner_text() and '270' in view.locator('[data-detail]').inner_text()
    page.evaluate('saved => panel.restoreDraft(saved)', draft)
    wait_ready(page)
    assert not page.locator('.si-board-results .si-grid-cell').count() and stamp.is_hidden()
    print('PASS common-bin CSV, stale snapshot, failed and cancelled re-run, late response, replace, restore isolation')
    print('PASS board UI, L/FB/C fit and apply, malformed CSV rejected at line 1 before solve, measured voltage CSV,',
          'sinusoidal current, virtual RC, missing ngspice,',
          'ngspice recovery, baseline and draft re-run;',
          'peak mV', active['peak_abs_mV'], 'baseline mV', baseline['peak_abs_mV'])


def check_routes(page, run, screenshots):
    # All four rails and contact IDs come from the synthetic X2 artwork.
    # Give both loops the same single physical return jumper R ↔ D.
    tab(page, 'board')
    for role in ('sources', 'receivers'):
        group = page.locator('.si-tr-' + role)
        group.locator('.si-tr-route summary').click()
        group.locator('[data-route-field="end_reference"]').select_option('D')
        assert page.input_value(f'[data-pad="{role}.ref_end"]') == ''
        page.select_option(f'[data-pad="{role}.ref_end"]', 'JD_2')
    source = page.locator('.si-tr-sources .si-tr-route')
    assert source.get_by_text('切换参考网', exact=False).is_visible()
    assert not page.locator('[data-target*="harness"], [data-waypoint], .si-tr-legacy-closure').count()
    tab(page, 'conditions')
    assert page.input_value('[data-component="shunt"]') == ''
    page.locator('.si-tr-physics summary').click()
    assert page.get_by_text('按 1 mm 等效高度直连闭合', exact=False).is_visible()
    assert not page.locator('[data-setting="closure_mm"]').count()
    page.fill('[data-setting="mesh_mm"]', '.5')
    page.fill('[data-setting="contact_mm"]', '.3')
    page.locator('.si-tr-submit input').last.check()
    page.click('#si-transient-run')
    assert '单点跨接' in page.locator('#si-transient-status').inner_text()
    tab(page, 'board')
    link = page.locator('.si-tr-link')
    link.locator('summary').click()
    link.get_by_role('button', name='指定跨接').click()
    for key, value in [('net', 'R'), ('pad', 'JR_2'), ('other_net', 'D'), ('other_pad', 'JD_1')]:
        link.locator(f'[data-route-field="{key}"]').select_option(value)
    link.locator('[data-setting="resistance_mOhm"]').fill('12.5')
    if screenshots:
        page.click('#si-board-out')
        page.locator('.si-tr-sources').evaluate('el => el.scrollIntoView({block: "start"})')
        assert source.evaluate('el => el.scrollWidth <= el.clientWidth + 1')
        assert source.locator('label,button').evaluate_all(
            'items => items.every(el => el.scrollWidth <= el.clientWidth + 1)')
        page.screenshot(path=screenshots / 'linked-ports.png')
        link.scroll_into_view_if_needed()
        assert link.evaluate('el => el.scrollWidth <= el.clientWidth + 1')
        page.screenshot(path=screenshots / 'linked-jumper.png')
    cfg, res = run()
    assert not res['omitted'], res['omitted']
    cell = res['matrix'][0][0]
    assert cell['source_end_reference'] == cell['receiver_end_reference'] == 'D'
    assert cell['transfer_mOhm'] < -12.5 and cell['mutual_nH'] > 0
    assert 'harness_sensitivity' not in cell and 'harness' not in cfg['sources'][0]
    assert cfg['closure_mm'] == 1
    assert cfg['reference_link']['resistance_mOhm'] == 12.5
    view = page.locator('.si-board-results:visible')
    assert 'D / JD_2' in view.locator('.si-screen-table').inner_text()
    assert 'PCBA 端点等效直连' in view.inner_text()
    assert '线束 ΔM' not in view.locator('.si-screen-table').inner_text()
    assert '单点跨接 R / JR_2 → D / JD_1' in view.inner_text()
    if screenshots:
        assert view.evaluate('el => el.scrollWidth <= el.clientWidth + 1')
        assert view.locator('.si-grid-cell, [data-wave-tools] button').evaluate_all(
            'items => items.every(el => el.scrollWidth <= el.clientWidth + 1)')
        page.screenshot(path=screenshots / 'linked-result.png')
        view.locator('[data-wave-tools]').evaluate('el => el.scrollIntoView({block: "start"})')
        page.screenshot(path=screenshots / 'linked-waveform.png')
    view.locator('.si-grid-cell').first.click()
    saved = page.evaluate('panel.getDraft()')
    saved['board']['transient']['sources'][0]['harness'] = {'start': [[-1, 1], [0, 8]]}
    saved['board']['transient']['closure_mm'] = 1.5
    page.evaluate('saved => panel.restoreDraft(saved)', saved)
    wait_ready(page)
    tab(page, 'conditions')
    notice = page.locator('.si-tr-legacy-closure:visible')
    assert '1.5 mm' in notice.inner_text() and 'A 的已保存折线' in notice.inner_text()
    assert page.evaluate('panel.getDraft().board.transient') == saved['board']['transient']
    assert not page.locator('.si-tr-submit input').last.is_checked()
    old_cfg, old_result = run()
    old_cell = old_result['matrix'][0][0]
    sensitivity = old_cell['harness_sensitivity']
    assert old_cfg['sources'][0]['harness']['start'] == [[-1, 1], [0, 8]] and old_cfg['closure_mm'] == 1.5
    assert math.isclose(old_cell['mutual_nH'] - sensitivity['direct_mutual_nH'], sensitivity['delta_nH'])
    assert '线束 ΔM' in view.locator('.si-screen-table').inner_text()
    tab(page, 'conditions')
    notice.get_by_role('button', name='改用 PCBA 默认闭合').click()
    assert not page.locator('.si-tr-legacy-closure').count()
    assert not page.locator('.si-tr-submit input').last.is_checked()
    reset = page.evaluate('panel.getDraft().board.transient')
    assert reset['closure_mm'] == 1 and 'harness' not in reset['sources'][0]
    again_cfg, again = run()
    assert cfg == again_cfg and again['matrix'][0][0]['mutual_nH'] == cell['mutual_nH']
    print('PASS PCBA endpoint closure, two reference nets, star jumper, preserved legacy routes and one-click reset',
          'M nH', cell['mutual_nH'], 'legacy M nH', old_cell['mutual_nH'], 'Rt mOhm', cell['transfer_mOhm'])


def check_save_controls(page, net, screenshots):
    net('reference', 'R')
    net('sources', 'B')
    source = page.locator('[data-net-role="sources"]')
    for index, (previous, name) in enumerate((('B', 'A'), ('A', 'AD')), start=1):
        source.fill(name)
        assert source.evaluate('el => el === document.activeElement')
        assert page.evaluate('panel.getDraft().board.transient.sources[0].name') == previous
        source.press('Control+s')
        page.wait_for_function('count => window.savedSiDrafts?.length === count', arg=index)
        assert page.evaluate('window.savedSiDrafts.at(-1).board.transient.sources[0].name') == name

    pair_ports = {'source': 'JD_1', 'sink': 'JD_2', 'positive': 'JD_1', 'negative': 'JD_2'}
    page.click('#si-pair-mode')
    page.select_option('#si-net-ground', 'AD')
    for role, pad in pair_ports.items():
        page.select_option('#si-port-' + role, pad)

    page.click('#si-path-mode')
    assert page.input_value('[data-net-role="reference"]') == 'R'
    net('reference', 'E')
    page.click('#si-matrix-returns')
    page.select_option('#si-returns-net', 'R')
    matrix_ports = {'D1 入口': 'JR_1', 'D1 出口': 'JR_2', 'P1 正探针': 'JR_1', 'P1 负探针': 'JR_2'}
    for label, pad in matrix_ports.items():
        page.get_by_label(label, exact=True).select_option(pad)
    page.click('#si-pair-mode')
    assert page.input_value('#si-net-ground') == 'AD'
    assert all(page.input_value('#si-port-' + role) == pad for role, pad in pair_ports.items())
    page.select_option('#si-net-ground', 'B')
    page.click('#si-matrix-returns')
    assert page.input_value('#si-returns-net') == 'R'
    assert all(page.get_by_label(label, exact=True).input_value() == pad for label, pad in matrix_ports.items())
    page.click('#si-path-mode')
    assert page.input_value('[data-net-role="reference"]') == 'E'
    page.click('#si-save-project')
    page.wait_for_function('window.savedSiDrafts.length === 3')
    state = page.evaluate('window.savedSiDrafts.at(-1).board')
    assert (state['transient']['reference'], state['selection']['ground'], state['returns']['net']) == ('E', 'B', 'R')
    assert state['returns']['drives'][0]['source'] == 'JR_1' and state['returns']['probes'][0]['negative'] == 'JR_2'
    if screenshots:
        page.screenshot(path=screenshots / 'saved-exact-net-and-references.png')
    print('PASS focused exact net names A and AD through Ctrl+S and independent reference, common ground and return matrix')


def check_peec(page, screenshots, calls, baseline):
    assert 'peec' not in calls[-1][0]
    tab(page, 'board')
    page.click('#si-pair-mode')
    assert float(page.input_value('#si-distance')) != 1.5
    page.fill('#si-distance', '2.3')
    assert page.input_value('#si-distance') == '2.3'
    page.click('#si-distance-auto')
    assert float(page.input_value('#si-distance')) != 2.3
    page.select_option('#si-reference', 'GND')
    page.click('#si-pair')
    page.locator('#si-pair-output .si-metrics').first.wait_for(timeout=30000)
    coverage = calls[-1][1]['coverage']
    assert coverage and any(row['gap_mm2'] > 0 for row in coverage)
    assert '同网跨层过孔' in page.locator('#si-pair-output').inner_text()
    page.click('#si-open-screen')
    assert '估算，缺板厂数据' in page.locator('#si-screen-er-advice').inner_text()
    page.fill('#si-screen-distance', '2.4')
    assert page.input_value('#si-screen-distance') == '2.4'
    page.click('#si-screen-distance-auto')
    assert page.input_value('#si-screen-distance') != '2.4'

    def run(mode, mesh):
        tab(page, 'conditions')
        section = page.locator('.si-peec-settings')
        if section.get_attribute('open') is None:
            section.locator('summary').click()
        page.select_option('#si-peec-mode', mode)
        page.fill('#si-peec-mesh', mesh)
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        page.click('#si-transient-run')
        page.wait_for_selector('.si-board-results .si-grid-cell', timeout=180000)
        req, result = calls[-1]
        assert req['peec']['mode'] == mode and req['peec']['mesh_mm'] == float(mesh)
        return result

    preview = run('preview', '.6')
    assert preview['peec']['status'] == 'estimated', preview['peec']['warnings']
    assert not preview['peec']['applied'] and preview['waveform'] == baseline['waveform']
    assert page.locator('#si-return-legend').is_hidden()
    canvas = page.locator('#si-board-canvas')
    camera = page.evaluate('panel.getDraft().board.camera')
    layer = max(preview['peec']['drives'][0]['frequencies'][0]['layers'], key=lambda row: row['share_pct'])['index']
    page.select_option('#si-peec-layer', str(layer))
    before = canvas_image(page)
    page.check('#si-peec-overlay')
    page.locator('#si-return-legend').wait_for()
    assert '1 A 激励' in page.locator('#si-return-legend').inner_text()
    assert canvas_image(page) != before
    assert page.evaluate('panel.getDraft().board.camera') == camera
    count = len(calls)
    quick = page.locator('#si-peec-scan button')
    quick.nth(1).click()
    assert page.input_value('#si-peec-frequency') == '1'
    quick.filter(has_text=re.compile('^L2$')).click()
    assert page.input_value('#si-layer') == '1'
    assert len(calls) == count
    hz = preview['peec']['drives'][0]['frequencies'][1]['frequency_Hz']
    frequency_text = page.locator('#si-return-legend').inner_text().split(' · ')[1]
    number, unit = frequency_text.split()
    assert math.isclose(float(number) * {'Hz': 1, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}[unit], hz, rel_tol=1e-5)
    assert page.input_value('#si-layer') == page.input_value('#si-peec-layer')
    page.get_by_text('复转移阻抗 Zt（mΩ）', exact=True).click()
    assert page.locator('.si-peec-results details table').get_by_text('H_A', exact=True).is_visible()
    assert '截面' in page.locator('.si-peec-results').inner_text()
    if screenshots:
        page.screenshot(path=screenshots / 'bldc-peec-return.png')
    assert canvas.evaluate('el => window.originalSiCanvas === el')
    applied = run('replace', '.6')
    assert applied['peec']['status'] == 'estimated' and applied['peec']['applied'], applied['peec']['warnings']
    assert 'peec_mV' in applied['waveform']['receivers'][0]
    assert page.input_value('#si-peec-frequency') == '1' and page.input_value('#si-peec-layer') == '1'
    assert page.get_by_text('PEEC 转移阻抗分量', exact=True).is_visible()
    assert page.locator('[data-si-spice]').is_disabled()
    assert page.evaluate('panel.getDraft().board.transient.peec.mode') == 'replace'
    fallback = run('replace', '.05')
    assert fallback['peec']['status'] == 'fallback' and fallback['waveform'] == baseline['waveform']
    assert '已降级' in page.locator('#si-peec-status').inner_text()
    assert page.locator('#si-peec-overlay').is_hidden() and page.locator('#si-return-legend').is_hidden()
    print('PASS BLDC Edge dielectric and distance advice, preview overlay, frequency/layer, Zt, replacement and fallback')


def smoke(page, screenshots, bldc, spice_dir=None, ngspice=None, advanced=False, routes=False, metadata=False,
          bldc_pwm=False, save_controls=False, peec=False, record=False, paired=False, advice=False, distributed=False):
    if bldc or bldc_pwm:
        from verify_si_board_caps import bldc_input
        from verify_submodel import _base_payload
        payload = bldc_input()
        preview = engine.run(dict(_base_payload(), **payload, rasterMM=.1), preview=True)
    else:
        payload = artwork(with_series=True)
        if paired:
            from verify_si_peec_pair import sample
            payload = sample(True)
        if distributed:
            payload = distributed_artwork()
        if metadata:
            payload['files'][0]['text'] = re.sub(r'%TO\.[NP],[^%]+%', '', payload['files'][0]['text'])
        if save_controls:
            payload['files'][0]['text'] = payload['files'][0]['text'].replace('%TO.N,D*%', '%TO.N,AD*%')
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
        preview=preview, boardImported=not metadata))
    page.click('#launch')
    if metadata:
        page.locator('#si-board-empty').get_by_text('尚未导入 PCB', exact=False).wait_for()
        assert page.locator('#si-inspect').is_disabled() and not calls
        page.evaluate('window.boardImported = true; panel.reset()')
        page.locator('#si-transient-status').get_by_text('当前板没有可定位的可信铜网', exact=False).wait_for()
        assert page.locator('#si-transient-run').is_disabled()
        assert 'FlyingProbeTesting.json' in page.locator('#si-transient-status').inner_text()
        assert calls[-1][1]['nets'] == [] and not failures, failures
        # The next revision supplies X2 net names but A still lacks its second pin ID.
        full = artwork(with_series=True)
        payload.update(full)
        original = full['files'][0]['text']
        payload['files'][0]['text'] = original.replace('%TO.P,JA,2*%', '%TD.P*%')
        page.click('#si-inspect')
        wait_ready(page)
        field = page.locator('[data-net-role="sources"]')
        field.fill('A')
        field.press('Enter')
        page.locator('.si-tr-pin-note').get_by_text('A 仅有 1 个已核实焊盘', exact=False).wait_for()
        assert page.locator('[data-pad="sources.end"] option[value="JA_2"]').count() == 0
        payload['files'][0]['text'] = original
        page.click('#si-inspect')
        wait_ready(page)
        assert field.input_value() == 'A'
        assert page.locator('[data-pad="sources.end"] option[value="JA_2"]').count() == 1
        assert not page.locator('.si-tr-pin-note').count()
        assert not page.locator('.si-tr-submit input').last.is_checked()
        print('PASS import prompt, unnamed artwork disables extraction, incomplete pins show guidance,',
              'and rereading repaired X2 restores the verified pad')
        return
    wait_ready(page, 60000)
    canvas = page.locator('#si-board-canvas')

    def pick(role, x, y):
        page.locator(f'[data-target="{role}"]').click()
        box = canvas.bounding_box()
        scale = (min(box['width'], box['height']) - 44) / 10
        canvas.click(position=dict(x=box['width']/2 + (x-5)*scale, y=box['height']/2 + (5-y)*scale))
        wait_ready(page)
        assert calls[-1][0]['action'] == 'board_pick' and calls[-1][1]['net'], calls[-1][0]

    def net(role, name):
        field = page.locator(f'[data-net-role="{role}"]')
        field.fill(name)
        field.press('Enter')
        wait_ready(page)

    def pair(role, first, last):
        for key, pad in [('start', first), ('end', last), ('ref_start', 'JR_1'), ('ref_end', 'JR_2')]:
            page.select_option(f'[data-pad="{role}.{key}"]', pad)

    if save_controls:
        check_save_controls(page, net, screenshots)
        assert not failures, failures
        return

    if bldc_pwm:
        net('reference', 'GND')
        net('sources', 'PWMUH')
        net('receivers', 'H_A')
        for role, terminals in [('sources', ('H4_1', 'U10_1', 'H4_7', 'U10_4')),
                                ('receivers', ('P1_1', 'R3_1', 'C11_1', 'C6_1'))]:
            for key, value in zip(('start', 'end', 'ref_start', 'ref_end'), terminals):
                page.select_option(f'[data-pad="{role}.{key}"]', value)
        tab(page, 'conditions')
        page.select_option('[data-component="shunt"]', 'C6')
        page.fill('[data-setting="value_pF"]', '1000')
        page.fill('[data-setting="frequency_kHz"]', '20')
        page.fill('[data-setting="er"]', '4.2')
        page.locator('.si-tr-physics summary').click()
        page.fill('[data-setting="mesh_mm"]', '1')
        page.fill('[data-setting="contact_mm"]', '.35')
        page.get_by_label('仅计算已知项，保留缺项提示').check()
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        page.click('#si-transient-run')
        page.wait_for_selector('.si-board-results .si-grid-cell', timeout=180000)
        req, res = calls[-1]
        assert req['known_terms_only'] and res['known_terms_only']
        assert [item['term'] for item in res['omitted']] == ['cm_pF'], res['omitted']
        assert res['matrix'][0][0]['cm_pF'] is None
        assert page.locator('.si-board-results .si-board-result-missing').first.is_visible()
        assert not failures, failures
        if screenshots:
            page.screenshot(path=screenshots / 'bldc-pwm-partial.png')
        print('PASS BLDC PWMUH → H_A, verified return pins, missing capacitance and explicit known-terms-only result')
        return

    if advice:
        check_advice(page, net, calls)
        assert not failures, failures
        return
    if bldc:
        from verify_si_board_transient import settings
        cfg = settings()
        net('reference', 'GND')
        before_selection = canvas_image(page)
        net('sources', 'W')
        page.wait_for_function("image => document.querySelector('#si-board-canvas').toDataURL() !== image",
                               arg=before_selection)
        legend = page.locator('#si-net-legend')
        chip = legend.get_by_role('button', name='施扰 · W', exact=True)
        chip.wait_for()
        assert chip.evaluate('''el => {
            const color = getComputedStyle(el).getPropertyValue('--dot').trim();
            const [r, g, b] = color.slice(1).match(/../g).map(hex => parseInt(hex, 16));
            const canvas = document.querySelector('#si-board-canvas');
            const {data} = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
            for (let i = 0; i < data.length; i += 4) {
                if (data[i] === r && data[i + 1] === g && data[i + 2] === b && data[i + 3] === 255) return true;
            }
            return false;
        }''')
        if screenshots:
            page.screenshot(path=screenshots / 'bldc-source-highlight.png')
        net('receivers', 'H_A')
        page.select_option('[data-component="series"]', 'R3')
        assert 'R3_1 · L1' in page.locator('[data-component="series"] option:checked').inner_text()
        for role, terminals in [('sources', ('P7_1', 'Q6_4', 'P4_2', 'R2_1')),
                                ('receivers', ('P1_1', 'P5_1', 'C11_1', 'C6_1'))]:
            for key, value in zip(('start', 'end', 'ref_start', 'ref_end'), terminals):
                page.select_option(f'[data-pad="{role}.{key}"]', value)
        tab(page, 'conditions')
        page.fill('[data-setting="value_ohm"]', '100')
        page.select_option('[data-component="shunt"]', 'C6')
        assert '串阻前' in page.locator('[data-component="shunt"] option:checked').inner_text()
        assert page.get_by_role('button', name='板上定位 C6').is_visible()
        page.fill('[data-setting="value_pF"]', '1000')
        for role in ('sources', 'receivers'):
            box = page.locator(f'.si-tr-{role} .si-tr-conditions')
            if box.get_attribute('open') is None:
                box.locator('summary').click()
            for key, value in cfg[role][0].items():
                if key not in ('name', 'port'):
                    box.locator(f'[data-setting="{key}"]').fill(str(value))
            box.locator('summary').click()
        page.fill('[data-setting="er"]', '4.2')
        page.locator('.si-tr-physics summary').click()
        page.fill('[data-setting="temperature_C"]', '55')
        page.locator('.si-tr-physics summary').click()
        tab(page, 'board')
        page.select_option('#si-layer', index=0)
        page.click('#si-board-fit')
        page.locator('.si-tr-scroll').evaluate('el => el.scrollTop = 0')
        for label in ('施扰 · W', '受扰 · H_A', '参考 · GND'):
            assert legend.get_by_role('button', name=label, exact=True).is_visible(), label
        if screenshots:
            page.locator('dialog.si-modal').screenshot(path=screenshots / 'bldc-fit-l1.png')
        before = check_workspace(page, screenshots)
        tab(page, 'conditions')
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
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
        assert page.locator('#si-tab-results').get_attribute('aria-selected') == 'true'
        assert board_view(page) == before
        page.locator('.si-board-results').get_by_role('button', name=re.compile(r'^H_A.*\$1N3189$')).click()
        assert page.locator('#si-tab-results').get_attribute('aria-selected') == 'true'
        assert board_view(page) == before
        check_spice_download(page, spice_dir, 'bldc.cir', res, ngspice)
        if screenshots:
            page.locator('.si-tr-view').evaluate('el => el.scrollTop = 0')
            page.screenshot(path=screenshots / 'bldc-result.png')
            page.locator('.si-board-results canvas').evaluate('el => el.scrollIntoView({block: "center"})')
            page.screenshot(path=screenshots / 'bldc-wave.png')
        page.click('#si-expand')
        assert page.locator('#si-expand').get_attribute('aria-pressed') == 'true'
        page.get_by_role('button', name='← 返回工况与滤波', exact=True).click()
        assert page.locator('#si-tab-conditions').get_attribute('aria-selected') == 'true'
        assert page.input_value('[data-setting="value_pF"]') == '1000'
        assert board_view(page) == before
        tab(page, 'results')
        page.locator('.si-grid-cell:visible').first.click()
        located = board_view(page)
        assert located[0] == before[0] and located[1:] != before[1:]
        if screenshots:
            page.screenshot(path=screenshots / 'bldc-result-located.png')
        print('PASS BLDC W → H_A → R3, C6 on source side, peak mV', peak)
        if peec:
            check_peec(page, screenshots, calls, res)
            assert not failures, failures
        return

    pick('sources.name', 4, 1)
    assert page.input_value('[data-net-role="sources"]') == 'A'
    net('receivers', 'B')
    net('reference', 'R')
    pair('sources', 'JA_1', 'JA_2')
    pair('receivers', 'JB_1', 'JB_2')
    pick('sources.start', 1.5, 1.)
    tab(page, 'conditions')
    if not paired and not distributed:
        pick('receivers.component', 5., 2.8)
        assert page.input_value('[data-component="shunt"]') == 'C7'
        page.fill('[data-setting="value_pF"]', '470')
    page.fill('[data-setting="er"]', '4.2')
    if screenshots:
        page.screenshot(path=screenshots / 'ports.png')

    def run():
        tab(page, 'conditions')
        page.locator('.si-tr-submit input[type=checkbox]').last.check()
        page.click('#si-transient-run')
        page.wait_for_selector('.si-board-results .si-grid-cell', timeout=30000)
        assert page.locator('#si-tab-results').get_attribute('aria-selected') == 'true'
        assert calls[-1][0]['action'] == 'board_transient'
        return calls[-1]

    if routes:
        check_routes(page, run, screenshots)
        assert not failures, failures
        return

    if distributed:
        check_distributed(page, run, calls)
        assert not failures, failures
        return
    if paired:
        check_pair(page, run)
        assert not failures, failures
        return
    if record:
        check_record(page, run)
        assert not failures, failures
        return
    if advanced:
        check_advanced(page, run, screenshots, spice_dir, calls)
        assert not failures, failures
        return

    cfg, result = run()
    assert cfg['receivers'][0]['component']['pad'] == 'C7_1'
    assert result['baseline'] and result['matrix'][0][0]['cm_pF'] > 0
    if screenshots:
        page.screenshot(path=screenshots / 'results.png')
    page.locator('.si-grid-cell:visible').first.click()
    tab(page, 'conditions')
    page.fill('[data-setting="value_pF"]', '220')
    assert not page.locator('.si-tr-submit input').last.is_checked()
    _, changed = run()
    assert changed['extraction_reused']
    assert result['waveform'] != changed['waveform']
    page.locator('.si-grid-cell:visible').first.click()
    # Select resistor R7 on the actual board, then put C8 on the input side.
    tab(page, 'board')
    page.click('#si-board-fit')
    pick('receivers.series', 4.1, 2.8)
    assert page.input_value('[data-component="series"]') == 'R7'
    page.select_option('[data-pad="receivers.end"]', 'JE_2')
    tab(page, 'conditions')
    page.fill('[data-setting="value_ohm"]', '330')
    page.select_option('[data-component="shunt"]', 'C8')
    page.fill('[data-setting="value_pF"]', '220')
    cfg, rc = run()
    receiver = cfg['receivers'][0]
    assert receiver['component']['side'] == 'input' and receiver['series']['other_net'] == 'E'
    assert rc['matrix'][0][0]['cm_input_pF'] > 0 and rc['matrix'][0][0]['cm_source_pF'] > 0
    tab(page, 'conditions')
    second = page.locator('[data-component="extra_shunt"]')
    assert not second.locator('option[value="C8"]').count()
    second.select_option('C7')
    page.fill('[data-setting="extra_value_pF"]', '100')
    cfg, pi = run()
    first, second = (cfg['receivers'][0][key] for key in ('component', 'extra_component'))
    assert (first['ref'], first['side'], first['pad'], first['ground_pad']) == ('C8', 'input', 'C8_1', 'C8_2')
    assert (second['ref'], second['side'], second['pad'], second['ground_pad']) == ('C7', 'source', 'C7_1', 'C7_2')
    assert second['value_pF'] == 100
    assert not pi['omitted'] and pi['waveform'] != rc['waveform']
    assert math.isclose(pi['baseline']['receivers'][0]['peak_abs_mV'],
                        rc['baseline']['receivers'][0]['peak_abs_mV'], rel_tol=1e-9)
    check_spice_download(page, spice_dir, 'pi.cir', pi, ngspice)
    if screenshots:
        page.screenshot(path=screenshots / 'pi-result.png')
    print('PASS physical π filter with R7, C8 input and C7 source side, including SPICE export')
    page.locator('.si-grid-cell:visible').first.click()
    tab(page, 'board')
    page.locator('.si-tr-receivers').get_by_text('反向').click()
    assert page.input_value('[data-net-role="receivers"]') == 'E'
    assert page.input_value('[data-pad="receivers.end"]') == 'JB_1'
    page.locator('.si-tr-receivers').get_by_text('反向').click()
    page.select_option('[data-component="series"]', '')
    page.select_option('[data-pad="receivers.end"]', 'JB_2')
    tab(page, 'conditions')
    page.select_option('[data-component="shunt"]', '@virtual')
    page.select_option('[data-pad="receivers.pad"]', 'C7_1')
    page.select_option('[data-pad="receivers.ground_pad"]', 'C7_2')
    page.fill('[data-setting="value_pF"]', '220')
    tab(page, 'board')
    page.locator('.si-tr-sources').get_by_text('＋ 施扰').click()
    net('sources', 'D')
    pair('sources', 'JD_1', 'JD_2')
    page.locator('.si-tr-receivers').get_by_text('＋ 受扰').click()
    net('receivers', 'E')
    pair('receivers', 'JE_1', 'JE_2')
    _, multi = run()
    assert len(multi['matrix']) == len(multi['matrix'][0]) == 2
    assert not multi['omitted'], multi['omitted']
    page.locator('.si-board-results').get_by_role('button', name='B', exact=True).click()
    check_spice_download(page, spice_dir, 'demo.cir', multi, ngspice)
    page.locator('.si-grid-cell:visible').first.click()
    draft = page.evaluate('panel.getDraft()')
    draft.update(tab='wave', summary='单路 PWM · 峰值 1 mV',
                 wave={'frequency_kHz': '33', 'filter_enabled': True, 'filter_pF': '220'},
                 multi={'frequency': 33, 'sources': [{'name': 'PWM'}],
                        'receivers': [{'name': 'ADC', 'couplings': [{}]}]})
    page.evaluate('draft => panel.restoreDraft(draft)', draft)
    wait_ready(page)
    assert page.locator('#si-tab-board').get_attribute('aria-selected') == 'true'
    legacy = page.evaluate('panel.getDraft()')
    assert legacy['stale'] and '旧独立试算' in legacy['summary']
    assert all(legacy[key] == draft[key] for key in ('wave', 'multi'))
    tab(page, 'conditions')
    assert page.input_value('[data-setting="value_pF"]') == '220'
    assert not page.locator('.si-tr-submit input').last.is_checked()
    assert not page.locator('.si-board-results canvas').is_visible()
    tab(page, 'board')
    page.locator('.si-tr-sources [data-path-index="1"]').click()
    tab(page, 'conditions')
    source = page.locator('.si-tr-sources .si-tr-conditions')
    if source.get_attribute('open') is None:
        source.locator('summary').click()
    frequency = float(page.input_value('[data-setting="frequency_kHz"]'))
    source.locator('[data-setting="source_frequency_kHz"]').fill(str(frequency * 2))
    page.evaluate('window.deferSiResult = true')
    page.locator('.si-tr-submit input[type=checkbox]').last.check()
    page.click('#si-transient-run')
    page.wait_for_function('typeof window.releaseSiSolve === "function"', timeout=30000)
    tab(page, 'board')
    page.evaluate('window.releaseSiSolve()')
    wait_ready(page)
    assert page.locator('#si-tab-board').get_attribute('aria-selected') == 'true'
    mixed_cfg, mixed = calls[-1]
    assert mixed_cfg['sources'][1]['frequency_kHz'] == frequency * 2
    assert mixed['waveform']['mixed_frequency'] and not mixed['omitted']
    for receiver in mixed['waveform']['receivers']:
        assert [row['frequency_kHz'] for row in receiver['contributions']] == [frequency, frequency * 2]
    tab(page, 'board')
    page.click('#si-open-screen')
    page.locator('#si-back-map').wait_for()
    assert canvas.is_visible()
    page.click('#si-back-map')
    assert canvas.is_visible()
    payload['files'][0]['text'] = re.sub(r'%TO\.[NP],[^%]+%', '', payload['files'][0]['text'])
    page.evaluate('panel.reset()')
    page.locator('#si-transient-status').get_by_text('当前板没有可定位的可信铜网', exact=False).wait_for()
    assert page.locator('#si-transient-run').is_disabled()
    tab(page, 'results')
    assert not page.locator('.si-board-results .si-grid-cell').count()
    assert not failures, failures
    print('PASS Gerber SI pick, board capacitor, recalculation, 2x2, mixed frequencies, draft restore and tab navigation',
          'including a delayed result and board replacement')


if __name__ == '__main__':
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', help='Local Chromium executable, defaults to Microsoft Edge')
    parser.add_argument('--audit', type=Path, help='Save layout audit screenshots and viewport measurements')
    parser.add_argument('--screenshots', type=Path)
    parser.add_argument('--ngspice', help='Optional external ngspice executable to compare peak and sample')
    parser.add_argument('--spice-dir', type=Path, help='Save the checked ngspice download to this directory')
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument('--metadata', action='store_true', help='Check a board exported without net or pin metadata')
    scenario.add_argument('--routes', action='store_true', help='Check PCBA reference jumper, legacy path retention and one-click reset')
    scenario.add_argument('--advice', action='store_true', help='BLDC candidate networks and directed pad confirmation')
    scenario.add_argument('--distributed', action='store_true', help='Distributed capacitance and mixed-mode frequency previews')
    scenario.add_argument('--paired', action='store_true', help='Shared two-loop Z and loaded mixed-mode preview')
    scenario.add_argument('--record', action='store_true', help='Synthetic LTspice TXT preview using ngspice and GroundTruth')
    scenario.add_argument('--advanced', action='store_true', help='Run synthetic board with a custom source and virtual RC in ngspice')
    scenario.add_argument('--bldc', action='store_true', help='Use the repository BLDC archive and trial RC conditions')
    scenario.add_argument('--bldc-pwm', action='store_true', help='Check the real BLDC PWMUH partial extraction')
    scenario.add_argument('--peec', action='store_true', help='Check live PEEC preview, replacement and fallback on the BLDC board')
    scenario.add_argument('--save-controls', action='store_true', help='Check saving focused net names and ground independence')
    args = parser.parse_args()
    if args.audit:
        AUDIT_DIR = args.audit
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    if args.spice_dir:
        args.spice_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**(dict(executable_path=args.browser) if args.browser else dict(channel='msedge')))
        page = browser.new_page(viewport=dict(width=1366, height=768 if args.routes else 850))
        try:
            smoke(page, args.screenshots, args.bldc or args.peec or args.advice, args.spice_dir, args.ngspice,
                  args.advanced, args.routes, args.metadata, args.bldc_pwm, args.save_controls, args.peec, args.record, args.paired, args.advice, args.distributed)
        except Exception:
            print(page.locator('body').inner_text()[-750:])
            if args.screenshots:
                page.screenshot(path=args.screenshots/'failure.png')
            raise
        finally:
            browser.close()
