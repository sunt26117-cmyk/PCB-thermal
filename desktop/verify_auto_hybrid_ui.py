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
    selector = page.locator('#selPureThermalMesh')
    assert selector.input_value() == 'smart' and thermal.is_visible()
    selector.select_option('board')
    assert thermal.is_hidden() and page.locator('#submodelFields').is_hidden()
    selector.select_option('local')
    assert thermal.is_hidden() and page.locator('#submodelFields').is_visible()
    selector.select_option('smart')
    assert page.locator('#subAutoContinueMesh').is_checked()
    if not coupled:
        page.locator('#subAutoContinueMesh').uncheck()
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
        if not coupled:
            page.locator('#continueThermalSolve').wait_for(state='visible', timeout=30000)
            assert '整板混合网格' in page.locator('#meshReviewInfo').inner_text()
            page.locator('#continueThermalSolve').click()
    response = pending.value
    assert response.ok, response.text()
    payload = response.request.post_data_json
    assert payload['hybrid_primary'] is True and payload['auto_hybrid'] is True and payload['hybrid_quality'] == preset
    if coupled:
        assert payload['electrical']['thermal_mode'] == 'smart' and payload['electrical']['current_A'] == 4
    else:
        assert payload['submodel']['smart_mesh'] is True and payload['submodel']['target_names'] == []
        assert payload['pause_after_mesh'] is True
    frame = response.body()
    start = 4 + int.from_bytes(frame[:4], 'little')
    assert start < len(frame) and (len(frame)-start) % 4 == 0, 'Missing packed board field'
    result = json.loads(frame[4:start])
    assert result['mixed_mesh']['active'], result['mixed_mesh']
    assert result['mixed_mesh']['heat_flow']['phase'] == 'steady'
    assert result['mixed_mesh']['backend']['requested'] == 'direct'
    page.locator('#btnAutoHybrid').wait_for(state='visible')
    with page.expect_download(timeout=6000) as pending_report:
        page.locator('#btnExportReport').evaluate('button => button.click()')
    report = json.loads(pending_report.value.path().read_text(encoding='utf-8-sig'))
    assert report['meshSource'] == 'mixed' and '整板混合网格' in report['meshLabel']
    for key in ('thermal_nodes', 'thermal_xy_tri', 'thermal_xy_quad', 'pitch_mm'):
        assert report['meshDetails'][key] == result['mixed_mesh'][key]
    with page.expect_popup(timeout=6000) as popup:
        page.locator('#btnPrintReport').evaluate('button => button.click()')
    printed = popup.value.locator('body').inner_text()
    assert report['meshLabel'] in printed and '温度来源：整板粗网格' not in printed, printed[:400]
    popup.value.close()
    print('PASS exported and printed mesh', report['meshDetails'], flush=True)
    assert report['time_kind'] == 'steady' and not any((report['time_s'], report['probeRise_K'], report['auxiliaryRise_K']))
    assert not page.locator('#chartHost svg').count()
    with page.expect_download(timeout=6000) as exported:
        page.locator('#btnExportCsv').evaluate('button => button.click()')
    rows = exported.value.path().read_text(encoding='utf-8-sig').splitlines()
    assert len(rows) == 2 and 'time_s' not in rows[0] and rows[1].startswith('"steady",'), rows[:3]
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


def exercise_single_mos(page):
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state === 'ready'")
    d = project(False)
    d.update(sources=[['Q1', 1, 8, 6, 1, 1, 2.]], probes=[['P1', 1, 8, 6, 1, 1]],
             pads=[[1, 8., 6., 8., 5., 8000.]],
             ambient=25., runMode='pulse', heat=.5, cool=2., steps=6,
             nonlinear=dict(enabled=False, tLimitC=40.), submodel=dict(enabled=False))
    page.locator('#fileOpenProject').set_input_files(dict(name='one-mos.json', mimeType='application/json',
                                                          buffer=json.dumps(d).encode()))
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('已打开工程')", timeout=10000)
    reveal(page, 'thermal', 'solve')
    if not page.locator('#selSolveMode').is_visible():
        page.locator('details.sub-details:has(#selSolveMode) > summary').click(timeout=5000)
    rises = []
    for mode in ('load', 'unit'):
        page.locator('#selSolveMode').select_option(mode, timeout=5000)
        with page.expect_response('**/api/solve/run', timeout=16000) as pending:
            page.locator('#btnRunSolve').click()
        response = pending.value
        assert response.ok and response.request.post_data_json['mode'] == mode
        frame = response.body()
        result = json.loads(frame[4:4+int.from_bytes(frame[:4], 'little')])
        assert not result['nonlinearMode']
        rises.append(result['steady'][0][0])
        page.locator('#tabViewMatrix').click()
        matrix = page.locator('#matrixHost').inner_text()
        mix = page.locator('#mixHost').text_content()
        if mode == 'load':
            assert result['verdict'] == 'exceeded', (result['peak_ref_C'],result['t_limit_C'])
            margin = page.locator('#kpiMargin').text_content()
            page.locator('#selMoment').select_option(str(len(result['moment_labels'])-1), force=True, timeout=5000)
            cooled = float(page.locator('#kpiMaxBoard').text_content().split()[0])
            assert cooled < result['t_limit_C']
            assert '全程超限' in page.locator('#kpiStatus').text_content()
            assert page.locator('#kpiMargin').text_content() == margin and margin.startswith('-')
            print('PASS cooldown stays exceeded', result['peak_ref_C'], cooled, margin, flush=True)
            assert 'ΔT K' in matrix and 'K/W' not in matrix and '快速叠加已停用' in mix, (matrix, mix)
            assert f'{25+rises[0]:.2f}' in page.locator('#tbodyProbeSummary').text_content()
            page.locator('#selSolveMode').select_option('unit')
            assert '快速叠加已停用' in page.locator('#mixHost').text_content()
        else:
            assert 'K/W' in matrix and f'{25+rises[0]:.1f}°C' in mix, (matrix, mix)
    assert abs(rises[0]-2*rises[1]) < 1.e-7
    print('PASS single MOS 2 W load vs 1 W unit, K:', rises, flush=True)
    legend = page.locator('#chartHost [data-series-key]')
    peak_c = 25 + max(frame[0][0] for frame in result['z'])
    expected = [f'P1: 峰 {peak_c:.1f}°C']
    assert legend.all_text_contents() == expected, legend.all_text_contents()
    page.locator('#inAmbient').evaluate("el => { el.value = '60'; el.dispatchEvent(new Event('change', {bubbles:true})); }")
    page.locator('#btnAddProbe').evaluate('el => el.click()')
    assert page.locator('#inAmbient').input_value() == '60'
    assert legend.all_text_contents() == expected, legend.all_text_contents()
    assert 'P2' not in page.locator('#tbodyProbeSummary').text_content()
    print('PASS stale chart, ambient 25 -> 60, added P2, original legend', expected, flush=True)
    for content, msg in [(b'time_s,temp_C\n0,0\n0.5,\n,32\n0.4,33', '已叠加 2 个实测温度点，跳过 2 行'),
                         (b'0.5,\n,32', '未找到有效实测温度点，已保留原有实测数据')]:
        page.locator('#fileMeasuredCsv').set_input_files(
            dict(name='measured.csv', mimeType='text/csv', buffer=content))
        page.wait_for_function("msg => document.querySelector('#verifyHost').textContent.includes(msg)", arg=msg, timeout=4000)
        assert page.locator('#chartHost svg circle[r="3"]').count() == 2
    print('PASS measured CSV skips blanks and keeps previous points', flush=True)


def exercise_import_and_drop(page):
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state === 'ready'")
    d = project(True)
    d['electrical'].update(thermal_mode='board', drop_limit_mV=.01)
    d.update(ambient=25., submodel=dict(enabled=False))
    page.locator('#fileOpenProject').set_input_files(dict(name='two-sources.json', mimeType='application/json',
                                                          buffer=json.dumps(d).encode()))
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('已打开工程')")
    reveal(page, 'coupled', 'electrical')
    with page.expect_response('**/api/solve/run', timeout=20000) as pending:
        page.locator('#btnRunSolve').click()
    frame = pending.value.body()
    result = json.loads(frame[4:4+int.from_bytes(frame[:4], 'little')])
    assert result['verdict'] == 'exceeded' and result['design_margin_K'] > 0
    assert result['electrical']['max_drop_mV'] > .01
    page.wait_for_function("document.querySelector('#kpiStatus').textContent.includes('压降超限')", timeout=5000)
    print('PASS drop-only failure', page.locator('#kpiMargin').text_content(),
          page.locator('#kpiDropMargin').text_content(), flush=True)
    reveal(page, 'thermal', 'solve')
    def upload(text):
        page.locator('#fileProfile').set_input_files(dict(name='load.csv',mimeType='text/csv',buffer=text.encode()))
        page.locator('#dlgProfileImport').wait_for(state='visible', timeout=5000)

    upload('time_ms,unknown,U1(mW)\n0,2,500\n1000,0,0')
    assert page.locator('#selProfileTimeUnit').input_value() == 'ms'
    assert page.locator('#btnConfirmProfileImport').is_disabled()
    selects = page.locator('#profileMappingList select')
    assert selects.nth(1).input_value() == 'U1'
    selects.first.select_option('U2', timeout=4000)
    assert '2.5 J' in page.locator('#profilePreviewStats').text_content()
    page.locator('#btnConfirmProfileImport').click()
    assert '2.5 J' in page.locator('#multistageSummary').text_content()
    upload('time_ms,U1(mW)\n' + '\n'.join(f'{i*100},{1000*(i%2)}' for i in range(41)))
    assert page.locator('#selProfileTwoColMode').input_value() == 'target:U1'
    assert not page.locator('#chkProfileDecimate').is_checked()
    page.locator('#chkProfileDecimate').check()
    assert '2 J' in page.locator('#profilePreviewStats').text_content()
    assert '峰温' in page.locator('#profileImportWarnings').text_content()
    page.locator('#btnConfirmProfileImport').click()
    with page.expect_response('**/api/solve/run',timeout=18000) as pending:
        page.locator('#btnRunSolve').click()
    sent = pending.value.request.post_data_json
    rows = sent['multistage']
    assert len(rows) == 40 and sent['runMode'] == 'multistage'
    energy = sum((b['t']-a['t'])*a['powers']['U1'] for a,b in zip(rows,rows[1:]))
    assert abs(energy-2.) < 1.e-12 and all(row['powers']['U2'] == 0 for row in rows)
    assert pending.value.ok, pending.value.text()
    print('PASS named mW, manual remap, solver received 40 rows and', energy, 'J', flush=True)


def exercise_mesh_fallback(page, out, coupled, package=False):
    data = project(coupled)
    if package:
        data['sourcePads'] = {'U1': [dict(path=path, dx=dx, dy=0, w=.3, h=.5)
                                    for path, dx in [('D', -.3), ('S', .3)]]}
        data['packagePaths'] = {'U1': dict(junction_J_K=.012, paths={'D': dict(r_K_W=1.25), 'S': dict(r_K_W=3.)})}
        cause = '多热路封装'
    else:
        data['heatsinkBlocks'] = [dict(name='B', dynamic=True, mass_g=2., cp=900.,
                                     r_sink_K_W=8., pads=[[1, 8., 6., 1., 1., 1400.]])]
        cause = '动态散热块'
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state === 'ready'")
    page.locator('#fileOpenProject').set_input_files(dict(name='mesh-fallback.json', mimeType='application/json',
                                                        buffer=json.dumps(data).encode()))
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('已打开工程')")
    reveal(page, 'coupled' if coupled else 'thermal', 'electrical' if coupled else 'solve')
    with page.expect_response('**/api/solve/' + ('run' if coupled else 'submodel')) as pending:
        page.locator('#btnRunSolve').click()
    response = pending.value
    assert response.ok, response.text()
    assert response.request.post_data_json['hybrid_primary'] is True
    frame = response.body()
    result = json.loads(frame[4:4+int.from_bytes(frame[:4], 'little')])
    fallback = result['mixed_mesh']
    assert not fallback['active'] and cause in fallback['reason'], fallback
    label = {'quadtree': '整板四叉树网格', 'full_fine': '整板均匀细网格', 'board': '整板规则网格'}
    actual = result.get('electrical', {}).get('thermal_mesh') or result.get('adaptive_mesh', {}).get('mode')
    expected = '整板粗网格 + 局部细网格' if result.get('submodel') else label.get(actual, '整板基础网格')
    banner = page.locator('#autoHybridResult')
    banner.wait_for(state='visible')
    text = banner.inner_text()
    assert f'实际热网格 · {expected}' in text and '回退原因' in text and fallback['reason'] in text, text
    assert banner.get_by_text('自动混合网格', exact=True).count() == 0
    if coupled:
        page.locator('[data-rtab=electrical]').click()
        result_grid = page.locator('#electricalResultHost')
        assert expected in result_grid.get_by_text('实际热网格', exact=True).locator('..').inner_text()
        assert fallback['reason'] in result_grid.get_by_text('网格回退原因', exact=True).locator('..').inner_text()
    case = 'package' if package else 'coupled' if coupled else 'thermal'
    page.screenshot(path=out / f'{case}-mesh-fallback.png')
    print(f'PASS {case} fallback shows {expected} and {fallback["reason"]}', flush=True)


def exercise_step(page, out, variant):
    # Use an explicitly synthetic, already-imported two-part STEP equivalent.
    # This UI test does not require OCCT or a STEP file on the machine.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solver'))
    from verify_ecu_thermal import housing
    data = project(False)
    data.update(ecu=housing(), pads=[[1, 8., 6., 1., 1., 500.]])
    if variant == 'step_fallback':
        data['heatsinkBlocks'] = [dict(name='B', dynamic=True, mass_g=2., cp=900.,
                                     r_sink_K_W=8., pads=[[1, 3., 3., 1., 1., 1400.]])]
    page.wait_for_function("window.__NATIVE_DESKTOP__ && document.querySelector('#offline').dataset.state === 'ready'")
    page.locator('#fileOpenProject').set_input_files(dict(name='step-coarse.json', mimeType='application/json',
                                                          buffer=json.dumps(data).encode()))
    page.wait_for_function("document.querySelector('#statusToast').textContent.includes('已打开工程')", timeout=12000)
    reveal(page, 'thermal', 'solve')
    assert page.locator('#selPureThermalMesh').input_value() == 'board'
    assert page.locator('#subHybridQuality').is_hidden()
    page.locator('#selPureThermalMesh').select_option('smart')
    assert page.locator('#subHybridQuality').is_visible() and page.locator('#submodelFields').is_hidden()
    primary = page.locator('#subHybridQuality [data-primary]')
    assert primary.is_checked() and page.locator('#stepPcbFineLabel').inner_text() == 'PCB 回退细格'
    if variant == 'step_legacy':
        primary.uncheck()
        assert page.locator('#stepPcbFineLabel').inner_text() == 'PCB 目标细格'
    assert '4 mm' in page.locator('#subSmartHint').inner_text()
    page.locator('#stepPcbFineMm').select_option('0.4')
    page.locator('#subAutoContinueMesh').uncheck()
    with page.expect_response('**/api/solve/run') as pending:
        page.locator('#btnRunSolve').click()
        page.locator('#continueThermalSolve').click(timeout=18000)
    response = pending.value
    assert response.ok, response.text()
    request = response.request.post_data_json
    (out / f'{variant}-request.json').write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding='utf-8')
    assert request['thermal_smart_board'] and request['pause_after_mesh'] and not request['submodel']['enabled']
    assert request['submodel']['fine_cell_mm'] == .4 and request['ecu']['pitch_mm'] == 4.
    frame = response.body()
    result = json.loads(frame[4:4+int.from_bytes(frame[:4], 'little')])
    (out / f'{variant}-result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    assert result['balance'] < 1.e-7
    page.locator('#autoHybridResult').wait_for(state='visible', timeout=6000)
    banner = page.locator('#autoHybridResult').inner_text()
    assert 'STEP 外壳独立网格 4 mm' in banner, banner
    if variant == 'step':
        assert request['hybrid_primary'] is True and request['auto_hybrid'] is True
        mixed = result['mixed_mesh']
        assert mixed['active'], mixed
        enclosure = mixed['enclosure']
        assert enclosure['model'] == 'distributed' and enclosure['mode'] == 'ecu', enclosure
        assert enclosure['nodes'] == 193 and enclosure['pitch_mm'] == 4
        assert '实际热网格 · 整板混合网格' in banner and '193 个节点' in banner
        window, = result['auto_hybrid']['windows']
        check_board_mesh(page, out, 'step', window)
        with page.expect_download(timeout=6000) as pending_report:
            page.locator('#btnExportReport').evaluate('button => button.click()')
        report = json.loads(pending_report.value.path().read_text(encoding='utf-8-sig'))
        assert report['meshSource'] == 'mixed' and report['enclosureModel'] == enclosure
        assert report['meshDetails']['ecu_pitch_mm'] == 4 and report['meshDetails']['ecu_nodes'] == 193
        actual = 'mixed'
    else:
        meta = result['adaptive_mesh']
        actual = meta['mode']
        assert actual in ('quadtree', 'full_fine'), meta.get('reason')
        assert meta['ecu_pitch_mm'] == 4 and meta['ecu_nodes'] == 193
        label = '整板四叉树网格' if actual == 'quadtree' else '整板均匀细网格'
        assert f'实际热网格 · {label}' in banner, banner
        if variant == 'step_legacy':
            assert not request.get('hybrid_primary') and not request.get('auto_hybrid')
            assert result['window_decision']['reason'] in banner, banner
        else:
            assert request['hybrid_primary'] is True and request['auto_hybrid'] is True
            mixed = result['mixed_mesh']
            assert not mixed['active'] and '动态散热块' in mixed['reason'], mixed
            assert '回退原因' in banner and mixed['reason'] in banner, banner
    page.screenshot(path=out / f'{variant}-result.png')
    print('PASS', variant, 'PCB mesh', actual,
          'size mm', request['width'], request['height'], 'layers', request['layers'],
          'PCB step mm', request['submodel']['fine_cell_mm'], 'STEP step mm', request['ecu']['pitch_mm'],
          'STEP nodes', 193, 'balance W', result['balance'], flush=True)


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--browser')
    parser.add_argument('--mesh-fallback', action='store_true', help='Run thermal and coupled mesh fallback and STEP checks')
    parser.add_argument('--step-only', action='store_true', help='Run only the STEP enclosure checks')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LOCALAPPDATA=root):
        options = {'executable_path': args.browser} if args.browser else {'channel': 'msedge'}
        browser = pw.chromium.launch(headless=True, args=['--enable-unsafe-swiftshader', '--use-angle=swiftshader',
                                                         '--disable-gpu-compositing'],
                                    **options)
        server, port, _ = start_server()
        try:
            step_modes = ('step', 'step_legacy', 'step_fallback')
            fallback_modes = ('fallback_thermal', 'fallback_coupled', 'fallback_package', *step_modes)
            modes = step_modes if args.step_only else fallback_modes if args.mesh_fallback else (
                'import', 'single', False, True, *fallback_modes)
            for coupled in modes:
                page = browser.new_page(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
                page.set_default_timeout(120000)
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                mode = coupled if isinstance(coupled, str) else 'coupled' if coupled else 'thermal'
                try:
                    page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
                    if mode == 'import':
                        exercise_import_and_drop(page)
                    elif mode == 'single':
                        exercise_single_mos(page)
                    elif mode.startswith('fallback_'):
                        exercise_mesh_fallback(page, args.out, mode == 'fallback_coupled', mode == 'fallback_package')
                    elif mode in step_modes:
                        exercise_step(page, args.out, mode)
                    else:
                        exercise(page, args.out, coupled)
                    assert not errors, errors
                    if mode in ('thermal', 'coupled'):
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
