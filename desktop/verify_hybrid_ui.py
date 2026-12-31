"""Desktop end-to-end smoke, including actual BLDC import and local solves."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from app_desktop import start_server


def exercise(page, out):
    board = Path(__file__).resolve().parents[1] / 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    page.wait_for_function('window.__NATIVE_DESKTOP__ && !document.getElementById("btnEcu").disabled')
    page.locator('#fileGerber').set_input_files(board)
    page.wait_for_function('document.getElementById("gerberStatus").textContent.includes("已导入")')
    page.evaluate('document.fonts.ready')
    page.screenshot(path=out/'bldc-board.png')
    page.locator('[data-rail=solve]').click()
    group = page.locator('details[data-nav-group=solve]').filter(has=page.locator('#btnHybridPatch'))
    if group.get_attribute('open') is None:
        group.locator('summary').first.click()
    page.locator('#btnHybridPatch').click()
    status = page.locator('#dlgHybrid .modal-status')
    report = page.locator('#dlgHybrid .hp-report')
    adaptive = page.locator('#hpForm [name=loadAdaptive]')
    minimum_edge = page.locator('#hpForm [name=minEdge]')
    assert not adaptive.is_checked()
    assert minimum_edge.is_hidden() and minimum_edge.is_disabled()
    page.locator('#hpRead').click()
    page.locator('#hpRun:enabled').wait_for()
    assert '已识别' in status.inner_text(), status.inner_text()

    def fill(**values):
        for name, value in values.items():
            page.locator(f'#hpForm [name={name}]').fill(str(value))

    def solve():
        page.locator('#hpRun').click()
        page.locator('#hpRun:enabled').wait_for()
        assert '复核完成' in status.inner_text(), status.inner_text()
        print(page.locator('.hp-report').inner_text()[:320], flush=True)
        canvas = page.locator('#dlgHybrid canvas')
        assert canvas.evaluate('el=>el.width>100 && el.height>100')
        return canvas.evaluate('el=>el.toDataURL()')

    fill(xmin=14, ymin=27, xmax=28, ymax=34, pitch=.25, cut=25, h=10)
    page.locator('#hpForm [name=heater]').check()
    fill(heatxmin=15.5, heatymin=30, heatxmax=18, heatymax=32.5, watts=1)
    solve()
    assert '负载驱动分级加密' not in report.inner_text()
    layer = page.locator('#hpLayer')
    assert layer.locator('option').count() == 4
    fill(net='U', source='Q1_3', sink='Q2_4', amps=8, diameter=.8, ep=.25)
    top = solve()
    assert layer.locator('option').count() == 5
    page.locator('#dlgHybrid').screenshot(path=out/'thermal.png')
    layer.select_option('3')
    bottom = page.locator('#dlgHybrid canvas').evaluate('el=>el.toDataURL()')
    layer.select_option('electric')
    electric = page.locator('#dlgHybrid canvas').evaluate('el=>el.toDataURL()')
    assert len({top, bottom, electric}) == 3
    page.locator('#dlgHybrid').screenshot(path=out/'electric.png')
    page.locator('#hpForm [name=transient]').check()
    assert layer.is_disabled()
    fill(dt=.1, steps=20)
    solve()
    assert '2 s' in page.locator('.hp-report').inner_text()
    page.locator('#dlgHybrid').screenshot(path=out/'transient.png')

    page.locator('#hpForm [name=transient]').uncheck()
    adaptive.check()
    assert minimum_edge.is_visible() and minimum_edge.is_enabled()
    assert minimum_edge.input_value() == ''
    assert '最小步长' in page.locator('#hpPitchLabel').inner_text()
    assert '最小步长' in page.locator('#hpElectricPitchLabel').inner_text()
    fill(pitch=.125, ep=.125, minEdge=.05)
    page.locator('#hpRun').click()
    page.locator('#hpRun:enabled').wait_for()
    assert '三角形最短边' in status.inner_text() and layer.is_disabled(), status.inner_text()
    fill(minEdge=.01)
    adaptive_thermal = solve()
    summary = report.inner_text()
    for label in ('预解', '热网格目标步长', '电网格目标步长', '三角形最短边', '孔边界点'):
        assert label in summary, summary
    page.locator('#dlgHybrid').screenshot(path=out/'adaptive-thermal.png')
    layer.select_option('electric')
    assert page.locator('#dlgHybrid canvas').evaluate('el=>el.toDataURL()') != adaptive_thermal
    page.locator('#dlgHybrid').screenshot(path=out/'adaptive-electric.png')

    fill(amps=30, minEdge=0)
    heavier = solve()
    assert heavier != adaptive_thermal
    page.locator('#dlgHybrid').screenshot(path=out/'30A-thermal.png')
    layer.select_option('electric')
    page.locator('#dlgHybrid').screenshot(path=out/'30A-electric.png')

    page.set_viewport_size({'width': 390, 'height': 750})
    content = page.locator('#dlgHybrid .modal-content')
    assert content.evaluate('el=>el.scrollWidth === el.clientWidth')
    run_box = page.locator('#hpRun').bounding_box()
    assert run_box and run_box['x'] >= 0 and run_box['x'] + run_box['width'] <= 390
    assert run_box['y'] >= 0 and run_box['y'] + run_box['height'] <= 750
    adaptive.uncheck()
    assert minimum_edge.is_hidden() and minimum_edge.is_disabled()
    assert layer.is_disabled()
    assert page.locator('#hpPitchLabel').inner_text() == '热网格 mm'
    page.set_viewport_size({'width': 1500, 'height': 1260})

    # The 32-hole window is a pure thermal test, independent of the U terminals.
    fill(net='', xmin=3, ymin=43, xmax=13, ymax=53,
         pitch=.08, heatxmin=6, heatymin=46, heatxmax=9, heatymax=49, watts=1)
    for graded, name in ((False, 'dense-thermal'), (True, 'dense-graded-thermal')):
        adaptive.set_checked(graded)
        solve()
        assert '32 个导热孔' in report.inner_text()
        assert ('负载驱动分级加密' in report.inner_text()) == graded
        assert layer.locator('option').count() == 4 and layer.input_value() == '0'
        page.locator('#dlgHybrid').screenshot(path=out/(name+'.png'))
    adaptive.uncheck()

    # A new global solution makes its layer-resolved trace available.
    page.locator('#dlgHybrid .modal-dismiss').click()
    page.locator('[data-rail=devices]').click()
    page.locator('#btnAddSource').click()
    page.locator('[data-rail=solve]').click()
    page.select_option('#selRunMode', 'steady')
    page.locator('#btnRunSolve').click()
    page.wait_for_function('document.getElementById("hoverBadge2D").textContent.includes("仿真完成")')
    page.locator('[data-rail=solve]').click()
    page.locator('#btnHybridPatch').click()
    fill(xmin=14, ymin=27, xmax=28, ymax=34)
    page.locator('#hpForm [name=mapped]').check()
    assert page.locator('#hpForm [name=cut]').is_disabled()
    solve()
    assert '逐层切边' in page.locator('.hp-report').inner_text()
    page.locator('#dlgHybrid').screenshot(path=out/'mapped.png')


def main():
    from playwright.sync_api import sync_playwright
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--browser')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LOCALAPPDATA=root):
        options = {'executable_path': args.browser} if args.browser else {'channel': 'msedge'}
        browser = pw.chromium.launch(headless=True, args=[
            '--enable-unsafe-swiftshader', '--use-angle=swiftshader'], **options)
        page = browser.new_page(viewport={'width': 1500, 'height': 1260}, device_scale_factor=1.5)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.set_default_timeout(120000)
        server, port, _ = start_server()
        try:
            page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
            exercise(page, args.out)
            assert not errors, errors
            print('PASS BLDC local thermal and electrothermal desktop')
        except Exception:
            page.screenshot(path=args.out/'failure.png')
            print(errors, page.locator('#statusToast').inner_text())
            raise
        finally:
            browser.close()
            server.shutdown()


if __name__ == '__main__':
    main()
