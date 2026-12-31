"""Drive the native desktop UI with simulated capability responses, no GPU required."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import app_desktop as app


def reveal_options(page):
    page.locator('[data-rail=electrical]').click()
    page.locator('#elSolverAdvanced').evaluate("""el => {
        document.getElementById('secElectrical').open = true;
        el.open = true;
        document.getElementById('elAutoStepPanel').open = true;
    }""")


def check_pulse(page, response, current, precision, fast_cpu):
    assert response.ok, response.text()
    page.wait_for_function("document.getElementById('workProgress').hidden", timeout=30000)
    payload = response.request.post_data_json
    cfg = payload['electrical']
    assert payload['runMode'] == 'pulse' and payload['heat'] == 2 and cfg['current_A'] == current
    assert cfg['thermal_mode'] == 'smart' and cfg['transient_backend'] == 'cpu'
    assert cfg['large_board_cpu'] is True and cfg['auto_time_step'] is True
    assert cfg.get('fast_pulse_cpu', False) is fast_cpu, cfg
    assert cfg['adaptive_mesh'].get('solver', 'auto') == ('cg' if fast_cpu else 'auto'), cfg
    assert cfg.get('fast_auto_step', False) is (precision != 'standard'), cfg
    assert cfg.get('quick_estimate', False) is (precision == 'estimate'), cfg
    # Match the desktop bridge's uint32LE length and JSON, excluding field data.
    frame = response.body()
    result = json.loads(frame[4:4 + int.from_bytes(frame[:4], 'little')])
    assert result['electrical']['thermal_mesh'] == 'quadtree'
    assert result['electrical']['adaptive_mesh']['solver'] == ('cg' if fast_cpu else 'direct')
    clock = result['nonlinear_log']['transient']['auto_time_step']
    target_k = {'standard': 0.01, 'fast': 0.025, 'estimate': 0.075}[precision]
    assert clock['steps'] > 0 and clock['target_K'] == target_k, clock
    for host in ('#electricalResultHost', '#logHost'):
        text = page.locator(host).text_content()
        assert '自动时间步' in text and f'{target_k} K' in text and '超目标' in text, text[:500]


def cold_request(page, url):
    """Hold desktop discovery until a saved project has already started a solve."""
    pending, requests = [], []
    page.route('**/api/native-info', lambda route: pending.append(route))
    page.on('request', lambda request: requests.append(request.post_data_json)
            if request.url.endswith('/api/solve/run') else None)
    page.goto(url, wait_until='domcontentloaded')
    page.wait_for_function('window.__DESKTOP_HOST__ && !window.__NATIVE_DESKTOP__')
    # No solver or acceleration keys. Restored projects should keep automatic
    # selection and the standard time target even on a capable desktop.
    # This test targets the raster quadtree's direct / CG selector. The
    # default whole-board mixed route has a separate end-to-end test.
    board = dict(w=48, h=32, layers=2, sources=[], probes=[], pads=[], cell=2, hybrid_primary=False,
                 runMode='pulse', heat=2, cool=0, steps=4,
                 electrical=dict(enabled=True, action='coupled', current_A=7,
                     thermal_mode='smart', transient_backend='cpu', auto_time_step=True, pixel_mm=.25, cell_mm=.5,
                     rects=[dict(layer=1, x_mm=24, y_mm=16, w_mm=24, h_mm=2)],
                     ports=[dict(role=role, layer=1, x_mm=x, y_mm=16, w_mm=1, h_mm=1)
                            for role, x in [('in', 13), ('out', 35)]]))
    page.locator('#fileOpenProject').set_input_files(dict(
        name='old-cpu.json', mimeType='application/json', buffer=json.dumps(board).encode()))
    page.wait_for_function("document.getElementById('inElCurrent').value === '7'")
    start = page.locator('#btnRunSolve')
    idle = "document.getElementById('workProgress').hidden"
    start.click()
    page.locator('#cancelWork').click()
    page.wait_for_function(idle)
    start.click()
    page.locator('#inElCurrent').evaluate("""el => {
        el.value = '8';
        el.dispatchEvent(new Event('change', {bubbles:true}));
    }""")
    page.wait_for_function(idle)
    assert len(pending) == 1 and not requests
    start.click()
    assert start.is_disabled()
    with page.expect_response('**/api/solve/run', timeout=120000) as call:
        pending.pop().continue_()
    page.unroute('**/api/native-info')
    check_pulse(page, call.value, 8, 'standard', False)
    assert len(requests) == 1, len(requests)
    assert page.locator('#elLargeBoardCpu').is_checked()
    assert page.locator('#elAdaptiveSolver').input_value() == 'auto'
    assert page.locator('#elFastAutoStep').input_value() == 'standard'
    print('PASS cold solve waits for capabilities, cancels superseded inputs and preserves auto and standard defaults')

    # The pre-selector boolean still means fast; estimate needs a separate
    # choice. Run both through the real solve endpoint and the result views.
    board['electrical'].update(fast_pulse_cpu=True, fast_auto_step=True)
    page.locator('#fileOpenProject').set_input_files(dict(
        name='old-fast.json', mimeType='application/json', buffer=json.dumps(board).encode()))
    page.locator('#plDiscard').click()  # discard the unsaved change from 7 A to 8 A
    page.wait_for_function("document.getElementById('inElCurrent').value === '7'")
    reveal_options(page)
    precision = page.locator('#elFastAutoStep')
    assert precision.input_value() == 'fast'
    for mode in ('fast', 'estimate'):
        if mode == 'estimate':
            precision.select_option(mode)
        with page.expect_response('**/api/solve/run', timeout=120000) as call:
            start.click()
        check_pulse(page, call.value, 7, mode, True)
    print('PASS restored fast and selected estimate requests and reported time targets')


def exercise(page, out):
    def control(name):
        return page.locator('#' + name)

    def change(name, value):
        control(name).evaluate("""(el, value) => {
            el.value = value;
            el.dispatchEvent(new Event('change', {bubbles:true}));
        }""", str(value))

    page.wait_for_function("window.__NATIVE_DESKTOP__ && !document.getElementById('btnEcu').disabled")
    change('selRunMode', 'pulse')
    change('inHeatS', 2)
    page.locator('[data-solve-mode=coupled]').click()
    change('elThermalMode', 'smart')
    reveal_options(page)
    assert control('elSolverPolicy').input_value() == 'auto_fast'
    assert not control('elSolverAdvanced').is_visible()
    assert not control('elTransientBackend').is_visible()
    control('elSolverPolicy').select_option('manual')
    control('elTransientBackend').select_option('cpu')
    assert control('elLargeBoardCpu').is_checked() and control('elFastPulseCpu').is_checked()
    control('elAutoStep').check()
    precision = control('elFastAutoStep')
    assert precision.input_value() == 'standard' and '0.01 K' in control('elTimeStepHint').inner_text()
    for mode, target in [('fast', '0.025 K'), ('estimate', '0.075 K')]:
        precision.select_option(mode)
        assert target in control('elTimeStepHint').inner_text()
    control('elRejectStep').check()
    assert precision.is_disabled() and precision.input_value() == 'standard'
    control('elRejectStep').uncheck()
    assert precision.is_enabled() and precision.input_value() == 'standard'
    control('elLargeBoardCpu').uncheck()
    control('elLargeBoardCpu').check()
    control('elLargeBoardPanel').scroll_into_view_if_needed()
    control('elNativeBackend').screenshot(path=out / 'cpu-options.png')
    control('elSolverPolicy').select_option('auto_fast')
    assert not control('elFastPulseCpu').is_visible()
    control('elSolverPolicy').select_option('manual')
    assert control('elTransientBackend').input_value() == 'cpu' and control('elFastPulseCpu').is_checked()
    control('elTransientBackend').select_option('gpu')
    assert not control('elFastAutoStep').is_visible()
    control('elTreeGpu').check()
    assert not control('elGpuSolverPanel').is_visible()
    control('elTreeGpuExtended').check()
    page.wait_for_function("window.__SOLVER_CAPS__.amgx_status === 'no_memory'")
    assert control('elAmgxOption').evaluate('el => el.disabled')
    assert control('elGpuSolver').input_value() == 'cudss'
    control('elRetryAmgx').click()
    page.wait_for_function("window.__SOLVER_CAPS__.amgx === true")
    assert control('elGpuSolver').input_value() == 'cudss'
    control('elGpuSolver').select_option('amgx')
    assert control('elLargeAmgx').is_visible() and not control('elLargeAmgx').is_checked()
    control('elLargeAmgx').check()
    control('elGpuSolverPanel').screenshot(path=out / 'gpu-options.png')
    control('elTransientBackend').select_option('cpu')
    control('elTransientBackend').select_option('gpu')
    control('elTreeGpu').check()
    control('elTreeGpuExtended').check()
    assert control('elGpuSolver').input_value() == 'cudss'
    assert not control('elLargeAmgxPanel').is_visible()
    page.locator('[data-solve-mode=ampacity]').click()
    reveal_options(page)
    assert not control('elLargeBoardPanel').is_visible()
    assert not control('elTreeGpuPanel').is_visible()


def run(browser, out):
    page = browser.new_page(viewport={'width': 1480, 'height': 1040})
    errors = []
    page.on('pageerror', lambda exc: errors.append(str(exc)))
    page.set_default_timeout(12000)
    hw = dict(app.cpu_profile(), threads=8, native_threads=8, available=8)
    with patch.object(app, 'cpu_profile', return_value=hw), patch.object(app, '_amgcl_status', return_value='ready'), \
            patch.object(app.amgx_runtime, 'initial_status', return_value='pending'), \
            patch.object(app.amgx_runtime, '_isolated_probe', side_effect=['no_memory', 'ready']) as probe:
        server, port, runtime = app.start_server()
        try:
            runtime.ensure_loaded()
            url = f'http://127.0.0.1:{port}/'
            cold_request(page, url)
            page.goto(url, wait_until='domcontentloaded')
            exercise(page, out)
            assert not errors, errors
            assert probe.call_count == 2
        except Exception:
            print('Page errors', errors)
            page.screenshot(path=out / 'failure.png')
            raise
        finally:
            page.close()
            server.shutdown()
    print('PASS desktop controls, default CPU opt-in, fast vs strict, AMGX retry and switch isolation (simulated hardware)')


if __name__ == '__main__':
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    kwargs = dict(executable_path=args.browser) if args.browser else dict(channel='msedge')
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root:
        browser = pw.chromium.launch(headless=True, args=['--enable-unsafe-swiftshader'], **kwargs)
        try:
            with patch.dict(os.environ, LOCALAPPDATA=root):
                run(browser, args.out)
        finally:
            browser.close()
