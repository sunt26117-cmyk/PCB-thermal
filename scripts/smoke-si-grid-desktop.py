"""Use the desktop SI coupon in source or packaged mode. Pass a NEW output folder and optional EXE."""
import json
from pathlib import Path
import runpy
from unittest.mock import patch

desktop = runpy.run_path(str(Path(__file__).with_name('smoke-si-cap-desktop.py')))


def test(page, base, out):
    page.goto(base)
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state==='ready'", timeout=90000)
    page.set_input_files('#fileGerber', desktop['coupon'](out))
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
    confirm = page.locator('.si-tr-submit input[type=checkbox]').last
    confirm.check()
    page.click('#si-transient-run')
    page.locator('#si-tab-results[aria-selected=true]').wait_for(timeout=90000)
    old = page.locator('.si-tr-output').text_content()
    assert old
    page.click('#si-tab-conditions')
    page.locator('.si-peec-settings > summary').click()
    panel = page.locator('.si-grid-check')
    records = panel.locator('> div > details')
    for mode in ('preview', 'distributed'):
        page.select_option('#si-peec-mode', mode)
        if mode == 'preview':
            panel.locator('> summary').click()
            page.fill('#si-grid-pitches', '.12,.10')
            page.fill('#si-grid-mhz', '0,140')
            old = page.locator('.si-tr-output').text_content()
        confirm.check()
        with page.expect_response('**/api/solve/run', timeout=90000) as got:
            page.click('#si-grid-run')
        reply = got.value
        raw = reply.body()
        assert reply.ok, raw[:900].decode(errors='replace')
        data = json.loads(raw if raw.startswith(b'{') else raw[4:4+int.from_bytes(raw[:4], 'little')])['signal_integrity']
        draft = reply.request.post_data_json
        assert draft['signal_integrity']['action'] == 'peec_convergence'
        for name, obj in [(mode, data), (mode+'-request', draft)]:
            (out/(name+'.json')).write_text(json.dumps(obj, allow_nan=False), encoding='utf8')
        assert data['mode'] == mode and len(data['comparisons']) == 2, data['warnings']
        assert all(s['status'] == 'ok' and s['nodes'] > 0 for s in data['samples']), data['warnings']
        page.locator('#si-grid-run:enabled').wait_for()
        assert '140 MHz' in panel.inner_text() and not records.first.get_attribute('data-stale'), panel.inner_text()
        if data['status'] == 'disagreement':
            assert panel.locator('td.si-grid-exceeded').count() >= 3 and '超标' in records.first.inner_text()
        records.first.evaluate("el => el.scrollIntoView({block:'start'})")
        page.screenshot(path=out/(mode+'-summary.png'))
        diff = records.first.locator('details').first
        diff.locator('summary').click()
        assert 'ΔRe' in diff.inner_text() and 'ΔIm' in diff.inner_text()
        assert diff.locator('tbody tr').count() == 4
        diff.evaluate("el => el.scrollIntoView({block:'start'})")
        page.screenshot(path=out/(mode+'-delta.png'))
        diff.locator('summary').click()
        detail = records.first.locator('details').nth(1)
        detail.locator('summary').click()
        assert '实体接触弧映射' in detail.inner_text() and '板外闭合' in detail.inner_text()
        assert ('CAD 端点' if mode == 'distributed' else '原网格节点闭合') in detail.inner_text()
        assert 'KCL' in detail.inner_text() and '有向截面' in detail.inner_text(), detail.inner_text()
        detail.evaluate("el => el.scrollIntoView({block:'start'})")
        page.screenshot(path=out/(mode+'.png'))
        print(mode, data['status'], data['warnings'])
    page.fill('#si-grid-pitches', '1.5,.1')
    with page.expect_response('**/api/solve/run', timeout=90000) as got:
        page.click('#si-grid-run')
    assert got.value.ok
    page.locator('#si-grid-run:enabled').wait_for(timeout=90000)
    print('coarse mesh', records.first.inner_text())
    assert '上次完整验证' in panel.inner_text() and records.count() == 2
    records.first.evaluate("el => el.scrollIntoView({block:'start'})")
    page.screenshot(path=out/'incomplete.png')
    page.fill('#si-grid-pitches', '.1,.1')
    page.click('#si-grid-run')
    assert '已过期' in panel.inner_text() and '不同的网格' in panel.inner_text()
    page.fill('#si-grid-pitches', '.12,.1')
    # Simulate a delayed transport, after the real desktop requests above.
    page.evaluate("""() => {
        const original = window.fetch;
        window.fetch = async (...args) => {
          if (String(args[0]).includes('/api/solve/run')) {
            const result = await original(...args);
            const copy = new Response(await result.arrayBuffer(), {headers: result.headers});
            await new Promise(resolve => { window.releaseGrid = resolve; });
            return copy;
          }
          return original(...args);
        };
    }""")
    page.click('#si-grid-run')
    page.wait_for_function("!!window.releaseGrid", timeout=90000)
    page.click('#si-cancel')
    page.evaluate('window.releaseGrid()')
    page.locator('#si-grid-run:enabled').wait_for()
    assert '已取消' in panel.inner_text() and records.first.get_attribute('data-stale')
    page.evaluate("""() => {
        const original = window.fetch;
        window.fetch = (...args) => String(args[0]).includes('/api/solve/run')
          ? Promise.resolve(new Response(JSON.stringify({error:'模拟传输失败'}), {status:503}))
          : original(...args);
    }""")
    page.click('#si-grid-run')
    page.locator('#si-grid-run:enabled').wait_for()
    assert '模拟传输失败' in panel.inner_text() and records.first.get_attribute('data-stale')
    page.click('#si-tab-results')
    assert '已过期' in page.inner_text('#si-tr-snapshot') and old == page.locator('.si-tr-output').text_content()
    print('PASS real Gerber ZIP, preview + distributed checks, stale records, cancellation and late response, incomplete sweep, simulated failure, preserved transient')


if __name__ == '__main__':
    # Reuse the same isolated process/profile, Edge launch and cleanup as the capacitor smoke.
    with patch.dict(desktop['main'].__globals__, test=test):
        desktop['main']()
