"""Exercise automatic thermal and electrothermal hybrid meshes in the native desktop UI."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from app_desktop import start_server


def rectangle(name, x0, y0, x1, y1, *, outline=False):
    lines = ['%MOMM*%', '%FSLAX44Y44*%']
    lines += ['%ADD10C,0.1000*%'] if outline else ['%LPD*%', '%ADD10C,0.2000*%']
    lines += ['G01*', 'D10*']
    if not outline:
        lines.append('G36*')
    points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for index, (x, y) in enumerate(points):
        lines.append(f'X{round(x*10000)}Y{round(y*10000)}D{1 if index else 2:02d}*')
    if not outline:
        lines.append('G37*')
    return dict(name=name, text='\n'.join(lines + ['M02*', '']))


def project(coupled):
    ports = [dict(role=role, layer=1, x_mm=x, y_mm=6, w_mm=.4, h_mm=.4)
             for role, x in [('in', 6.5), ('out', 9.5)]]
    return dict(w=16, h=12, layers=2, thick=1.6, cu=[35, 35], gaps=[1.53], cell=.8,
                files=[rectangle('top.gtl', 1, 5.1, 15, 6.9), rectangle('bottom.gbl', .5, .5, 15.5, 11.5)],
                edge=rectangle('board.gko', 0, 0, 16, 12, outline=True),
                sources=[['U1', 1, 8, 6, 1, 1, .025], ['U2', 2, 5, 2, 1, 1, .01]],
                probes=[], pads=[], vias=[], packages=[], runMode='steady', mode='load',
                submodel=dict(enabled=True, smart_mesh=True, fine_cell_mm=.4),
                electrical=dict(enabled=coupled, action='coupled', thermal_mode='smart', current_A=4,
                                pixel_mm=.1, cell_mm=.2, ports=ports))


def select_quality(page, coupled):
    thermal = page.locator('#selSubHybridQuality')
    electrical = page.locator('#selElHybridQuality')

    def reveal(mode, section):
        page.locator(f'[data-solve-mode={mode}]').click()
        page.locator(f'[data-rail={section}]').click()
        details = page.locator(f'details[data-nav-group={section}]')
        if details.get_attribute('open') is None:
            details.locator('summary').first.click()

    reveal('thermal', 'solve')
    assert thermal.input_value() == 'balanced'
    assert '最小方格步长 / 三角短边目标' in page.locator('#subHybridQualityHint').inner_text()
    assert all(' / ' in option for option in thermal.locator('option').all_text_contents())
    thermal.select_option('fast')
    page.locator('#selSubMixedBackend').select_option('direct')
    reveal('coupled', 'electrical')
    assert electrical.input_value() == 'fast'
    assert page.locator('#selElMixedBackend').input_value() == 'direct'
    if coupled:
        electrical.select_option('fine')
        reveal('thermal', 'solve')
        assert thermal.input_value() == 'fine'
        reveal('coupled', 'electrical')
    else:
        reveal('thermal', 'solve')

    preset = 'fine' if coupled else 'fast'
    page.locator('#btnProjectMenu').click()
    with page.expect_download() as pending:
        page.locator('#btnSaveProject').click()
    saved = json.loads(pending.value.path().read_text(encoding='utf-8'))
    assert saved['hybrid_quality'] == preset
    assert saved['mixed_backend'] == 'direct' and saved['hybrid_primary']
    return preset


def exercise(page, out, coupled):
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state === 'ready'")
    page.locator('#fileOpenProject').set_input_files(dict(name='auto-hybrid.json', mimeType='application/json',
                                                          buffer=json.dumps(project(coupled)).encode()))
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('已打开工程')")
    preset = select_quality(page, coupled)
    path = '**/api/solve/' + ('run' if coupled else 'submodel')
    with page.expect_response(path) as pending:
        page.locator('#btnRunSolve').click()
    response = pending.value
    assert response.ok, response.text()
    payload = response.request.post_data_json
    assert payload['hybrid_primary'] is True and payload['auto_hybrid'] is True and payload['hybrid_quality'] == preset
    if coupled:
        assert payload['electrical']['thermal_mode'] == 'smart' and payload['electrical']['current_A'] == 4
    else:
        assert payload['submodel']['smart_mesh'] is True and payload['submodel']['target_names'] == []
    frame = response.body()
    start = 4 + int.from_bytes(frame[:4], 'little')
    assert start < len(frame) and (len(frame)-start) % 4 == 0, 'Missing packed board field'
    result = json.loads(frame[4:start])
    assert result['mixed_mesh']['active'], result['mixed_mesh']
    assert result['mixed_mesh']['heat_flow']['phase'] == 'steady'
    assert result['mixed_mesh']['backend']['requested'] == 'direct'
    page.wait_for_function("document.querySelector('#thermalMeshToggle').title.includes('整板混合网格')")
    page.locator('#chkThermalMesh').evaluate("el => { if (!el.checked) el.click(); }")
    automatic = result['auto_hybrid']
    assert automatic['scope'] == 'board'
    assert automatic['active'], automatic.get('reason')
    assert all(window['quality']['preset'] == preset for window in automatic['windows'])

    page.locator('#btnAutoHybrid').click()
    dialog = page.locator('#dlgAutoHybrid')
    assert '本次整板最高温度' in dialog.locator('.hp-board-peak').inner_text()
    report = dialog.locator('.hp-report')
    text = report.inner_text()
    assert '整板峰温' in text and '热求解' in text and '三角短边目标' in text
    canvas = dialog.locator('canvas')
    assert canvas.evaluate('el => el.width > 100 && el.height > 100')
    windows, view = dialog.locator('[name=window]'), dialog.locator('[name=view]')
    assert windows.locator('option').count() == len(automatic['windows'])
    if coupled:
        index = next(i for i, window in enumerate(automatic['windows']) if window.get('electric'))
        assert index == 0
        assert '功率投影误差' in report.inner_text()
        assert '铜颈与拥挤' in text
        assert automatic['windows'][0]['current_sections']['checked'] > 0
        modes = ('temperature', 'thermalMesh', 'voltage', 'electricMesh')
    else:
        layer = dialog.locator('[name=layer]')
        before = canvas.evaluate('el => el.toDataURL()')
        layer.select_option('1' if layer.input_value() == '0' else '0')
        assert canvas.evaluate('el => el.toDataURL()') != before
        modes = ('temperature', 'thermalMesh')
    drawings = set()
    for mode in modes:
        view.select_option(mode)
        drawings.add(canvas.evaluate('el => el.toDataURL()'))
    assert len(drawings) == len(modes)
    dialog.screenshot(path=out / ('coupled.png' if coupled else 'thermal.png'))
    dialog.locator('.modal-dismiss').click()
    page.locator('#inCellMm').evaluate("el => { el.value = '1'; el.dispatchEvent(new Event('change', { bubbles:true })); }")
    assert page.locator('#autoHybridResult').is_hidden()


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--browser')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LOCALAPPDATA=root):
        options = {'executable_path': args.browser} if args.browser else {'channel': 'msedge'}
        browser = pw.chromium.launch(headless=True, args=['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
                                    **options)
        server, port, _ = start_server()
        try:
            for coupled in (False, True):
                page = browser.new_page(viewport={'width': 1440, 'height': 1000})
                page.set_default_timeout(120000)
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                mode = 'coupled' if coupled else 'thermal'
                try:
                    page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
                    exercise(page, args.out, coupled)
                    assert not errors, errors
                    print(f'PASS automatic {mode} hybrid mesh', flush=True)
                except Exception:
                    page.screenshot(path=args.out / f'{mode}-failure.png')
                    print(errors, page.locator('#statusToast').inner_text(), flush=True)
                    raise
                finally:
                    page.close()
        finally:
            browser.close()
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    main()
