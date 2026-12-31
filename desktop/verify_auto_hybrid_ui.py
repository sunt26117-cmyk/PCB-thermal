"""Exercise thermal, coupled, cold DC and ampacity hybrid meshes in the native desktop UI."""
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
                                search=dict(max_A=6, tolerance_A=.5, max_trials=6),
                                pixel_mm=.1, cell_mm=.2, ports=ports))


def reveal(page, mode, section):
    page.locator(f'[data-solve-mode={mode}]').click()
    page.locator(f'[data-rail={section}]').click()
    details = page.locator(f'details[data-nav-group={section}]')
    if details.get_attribute('open') is None:
        details.locator('summary').first.click()


def select_quality(page, coupled):
    thermal = page.locator('#selSubHybridQuality')
    electrical = page.locator('#selElHybridQuality')

    reveal(page, 'thermal', 'solve')
    assert thermal.input_value() == 'balanced'
    assert '最小方格步长 / 三角短边目标' in page.locator('#subHybridQualityHint').inner_text()
    assert all(' / ' in option for option in thermal.locator('option').all_text_contents())
    thermal.select_option('fast')
    page.locator('#selSubMixedBackend').select_option('direct')
    reveal(page, 'coupled', 'electrical')
    page.locator('#elThermalMode').select_option('smart')
    assert electrical.input_value() == 'fast'
    assert page.locator('#selElMixedBackend').input_value() == 'direct'
    if coupled:
        electrical.select_option('fine')
        reveal(page, 'thermal', 'solve')
        assert thermal.input_value() == 'fine'
        reveal(page, 'coupled', 'electrical')
    else:
        reveal(page, 'thermal', 'solve')

    preset = 'fine' if coupled else 'fast'
    page.locator('#btnProjectMenu').click()
    with page.expect_download() as pending:
        page.locator('#btnSaveProject').click()
    saved = json.loads(pending.value.path().read_text(encoding='utf-8'))
    assert saved['hybrid_quality'] == preset
    assert saved['mixed_backend'] == 'direct' and saved['hybrid_primary']
    return preset


def check_board_mesh(page, out, action, window):
    """Check the completed solve's own geometry and its visible 2D strokes."""
    mesh = window['electric' if action == 'dc' else 'thermal']
    count = len(mesh['tri']) + len(mesh['quad'])
    assert mesh['tri'] and mesh['quad']
    label = {'dc': '冷态直流', 'ampacity': '载流反推'}.get(action, '整板混合网格')
    title = page.locator('#thermalMeshToggle').get_attribute('title')
    assert label in title and f'{count} 个平面格' in title.replace(',', ''), (title, count)
    toggle, canvas = page.locator('#chkThermalMesh'), page.locator('#canvas2d')
    assert toggle.is_checked(), f'{action}: mesh was not shown on completion'
    assert canvas.is_visible()
    toggle.uncheck()
    hidden = canvas.evaluate('el => el.toDataURL()')
    toggle.check()
    assert canvas.evaluate('el => el.toDataURL()') != hidden, f'{action}: mesh has no visible edges'
    page.screenshot(path=out / f'{action}-board.png')


def standalone(page, out, action, preset, previous):
    """Run from the electrical sidebar without reopening or editing the coupled project."""
    cold = action == 'dc'
    reveal(page, action, 'electrical')
    assert page.locator('#selElAction').input_value() == action
    mesh = page.locator('#elThermalMode')
    assert mesh.is_visible() and mesh.input_value() == 'smart'
    quality = page.locator('#selElHybridQuality')
    assert quality.is_visible() and quality.input_value() == preset
    with page.expect_response('**/api/solve/run') as pending:
        page.locator('#btnRunElDc' if cold else '#btnRunElAmpacity').click()
    response = pending.value
    assert response.ok, response.text()
    payload = response.request.post_data_json
    assert payload['electrical']['action'] == action
    assert payload['hybrid_primary'] and payload['auto_hybrid'] and payload['hybrid_quality'] == preset
    frame = response.body()
    end = 4 + int.from_bytes(frame[:4], 'little')
    assert end == len(frame), 'Standalone electrical solve leaked a packed board temperature field'
    result = json.loads(frame[4:end])
    mixed = result['mixed_mesh']
    assert mixed['active'] and mixed['backend']['requested'] == 'direct', mixed
    assert result['electrical']['mixed_mesh'] == mixed
    automatic = result['auto_hybrid']
    assert automatic['active'] and automatic['scope'] == 'board'
    window, = automatic['windows']
    assert window['scope'] == 'board' and window['quality']['preset'] == preset

    label = '冷态直流' if cold else '载流反推'
    page.locator('#autoHybridSummary').filter(has_text=label).wait_for(state='visible')
    assert label in page.locator('#kpiStatus').inner_text()
    for metric in ('MaxBoard', 'MaxTj', 'Margin', 'Balance'):
        assert page.locator(f'#kpi{metric}').inner_text() == '—'
    watts = f"{result['electrical']['copper_W']:.4f} W" if cold else '—'
    assert page.locator('#kpiTotalP').inner_text() == watts
    overlay = page.locator('#selFieldOverlayMode')
    assert overlay.locator('option[value="temperature"]').is_disabled()
    if cold:
        assert overlay.input_value() == 'J_A_mm2'
    else:
        heat = page.locator('#chkShowHeat2D')
        assert heat.is_disabled() and not heat.is_checked()
        assert overlay.is_disabled() and page.locator('#colorbarUnit').is_hidden()
    page.locator('#canvas2d').hover()
    readout = page.locator('#hoverBadge2D').inner_text()
    assert ' mm' in readout and '°C' not in readout, readout
    assert ('J =' in readout) == cold, readout
    check_board_mesh(page, out, action, window)
    page.locator('#btnAutoHybrid').click()
    dialog = page.locator('#dlgAutoHybrid')
    text = dialog.locator('.hp-report').inner_text()
    assert '本次整板最高温度' not in dialog.locator('.hp-board-peak').inner_text()
    if cold:
        assert 'thermal' not in window and '整板峰温' not in text
        assert label in text and f"{len(window['electric']['xy'])} 电节点" in text
        modes = ['voltage', 'electricMesh']
    else:
        assert payload['electrical']['thermal_mode'] == 'smart'
        trials = result['electrical']['ampacity']['trials']
        last = next(t for t in reversed(trials) if t['resolved'])
        assert window['sample_current_A'] == last['current_A'] == 6
        assert 'electric' not in window and '载流反推试算场' in text and '首路 6 A' in text
        assert window['thermal']['temperature_C'] != previous['thermal']['temperature_C']
        assert abs(window['peak_C']-last['board_peak_C']) < 1.e-8
        assert f"{window['peak_C']:.3f} °C" in text
        modes = ['temperature', 'thermalMesh']
    view, canvas = dialog.locator('[name=view]'), dialog.locator('canvas')
    assert view.locator('option').evaluate_all('options => options.map(o => o.value)') == modes
    assert canvas.evaluate('el => el.width > 100 && el.height > 100')
    view.select_option(modes[0])
    field = canvas.evaluate('el => el.toDataURL()')
    view.select_option(modes[1])
    assert canvas.evaluate('el => el.toDataURL()') != field
    dialog.screenshot(path=out / f'{action}.png')
    dialog.locator('.modal-dismiss').click()
    print(f'PASS automatic {action} hybrid mesh', flush=True)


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
    page.locator('#btnAutoHybrid').wait_for(state='visible')
    automatic = result['auto_hybrid']
    assert automatic['scope'] == 'board'
    assert automatic['active'], automatic.get('reason')
    assert all(window['quality']['preset'] == preset for window in automatic['windows'])
    assert '°C' in page.locator('#kpiMaxBoard').inner_text()
    check_board_mesh(page, out, 'coupled' if coupled else 'thermal', automatic['windows'][0])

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
    if coupled:
        # Keep the original thermal result alive across both independent solves.
        for action in ('dc', 'ampacity'):
            standalone(page, out, action, preset, automatic['windows'][0])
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
        browser = pw.chromium.launch(headless=True, args=['--enable-unsafe-swiftshader', '--use-angle=swiftshader',
                                                         '--disable-gpu-compositing'],
                                    **options)
        server, port, _ = start_server()
        try:
            for coupled in (False, True):
                page = browser.new_page(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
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
