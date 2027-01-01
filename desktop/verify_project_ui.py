"""Exercise the desktop server and a real Edge/Chromium with an isolated project library.

Playwright is only needed for this test. The installed Windows Edge is used by
default. Pass --browser PATH to run against another local Chromium executable.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
from time import monotonic
from unittest.mock import patch

from app_desktop import start_server


def exercise(page, out, restart):
    def control(name):
        return page.locator('#' + name)

    def click(name):
        control(name).click()

    def change(name, value):
        # Inputs in collapsed sections still go through the app's change handler.
        control(name).evaluate("""(el, v) => {
            el.value = v;
            el.dispatchEvent(new Event('change', {bubbles: true}));
        }""", str(value))

    def solve(button):
        # The real BLDC PWM case includes board extraction on a shared CPU runner.
        # Bound the UI wait separately from the smaller thermal project checks.
        timeout_ms = 300000 if button == 'si-transient-run' else 120000
        started = monotonic()
        try:
            with page.expect_response(lambda r: r.url.endswith('/api/solve/run'), timeout=timeout_ms) as call:
                click(button)
        finally:
            print(f'{button} response wait {monotonic()-started:.2f} s (limit {timeout_ms//1000} s)', flush=True)
        assert call.value.ok, call.value.status
        if button == 'btnRunSolve':
            page.wait_for_function("document.querySelector('#workProgress').hidden", timeout=120000)
            page.locator('[data-rtab=log]').click()

    def wait_list():
        page.wait_for_function("""document.querySelector('#dlgProjectLibrary[open]:not([aria-busy])')
                               && document.querySelector('#plLocation').title""")

    def library():
        click('btnProjectMenu')
        click('btnProjectLibrary')
        wait_list()

    def named(name):
        control('plName').fill(name)
        click('plSubmit')

    def check_theme(dialog, scheme, filename):
        page.wait_for_function("s => document.documentElement.dataset.theme === s", arg=scheme)
        check = control(dialog).evaluate("""el => {
            const style = getComputedStyle(el);
            return [style.colorScheme, style.opacity, style.animationName,
                    ...[el, ...el.querySelectorAll('.modal-head,.modal-content,.modal-foot')]
                       .map(e => getComputedStyle(e).backgroundColor)];
        }""")
        assert check[:3] == [scheme, '1', 'none'], check
        assert all(color.startswith('rgb(') for color in check[3:]), check
        control(dialog).screenshot(path=out / filename)

    def saved(name):
        page.wait_for_function("""name => document.title.startsWith(name)
                               && !document.querySelector('#btnSaveLocalProject').disabled""", arg=name)

    def choose(name):
        page.locator('#plRows tr').filter(has_text=name).first.click()

    def load(name):
        choose(name)
        click('plOpen')
        control('dlgProjectLibrary').wait_for(state='hidden')

    def open_power():
        control('btnImportPowerCsv').evaluate('el => el.click()')
        control('dlgPowerModel').wait_for(state='visible')

    def close_power():
        page.locator('#dlgPowerModel .modal-foot .modal-close').click()

    transient = control('si-view-transient')
    nets = {'reference': 'GND', 'sources': 'W', 'receivers': 'H_A'}
    terminals = {'sources': ('P7_1', 'Q6_4', 'P4_2', 'R2_1'),
                 'receivers': ('P1_1', 'R3_1', 'C11_1', 'C6_1')}

    def board_paths(restore=False):
        click('si-tab-board')
        transient.locator('[data-net-role="reference"]:enabled').wait_for()
        for role, name in nets.items():
            field = transient.locator(f'[data-net-role="{role}"]')
            if not restore:
                field.fill(name)
                field.press('Enter')
            assert field.input_value() == name
        for role, pads in terminals.items():
            for key, pad in zip(('start', 'end', 'ref_start', 'ref_end'), pads):
                field = transient.locator(f'[data-pad="{role}.{key}"]')
                if not restore:
                    field.select_option(pad)
                assert field.input_value() == pad
        click('si-tab-conditions')
        shunt = transient.locator('[data-component="shunt"]')
        if not restore:
            shunt.select_option('C6')
        assert shunt.input_value() == 'C6'
        for key, value in [('frequency_kHz', '27'), ('er', '4.2'), ('current_A', '0.08'), ('value_pF', '1000')]:
            field = transient.locator(f'[data-setting="{key}"]').first
            if not restore:
                field.fill(value)
            assert field.input_value() == value
        consent = transient.locator('.si-tr-submit input[type=checkbox]').last
        assert not consent.is_checked()
        if not restore:
            consent.check()

    if not restart:
        change('selRunMode', 'steady')
        change('inAmbient', 32)
        for i in range(7):
            page.locator('.src-f[data-col="6"]').nth(i).evaluate("""el => {
                el.value = '0.7';
                el.dispatchEvent(new Event('change', {bubbles: true}));
            }""")
        open_power()
        assert control('pmMeasuredMode').input_value() == 'table'
        name = control('pmSrcSelect').input_value()
        control('filePowerCsv').set_input_files(str(Path(__file__).resolve().parents[1] /
                                                   'docs' / 'device-power-example.csv'))
        page.wait_for_function("document.querySelector('#txtPowerCsv').value.includes('125,1.1')")
        click('btnApplyPowerCsv')
        assert control('pmKind').input_value() == 'power_table' and control('pmNode').input_value() == 'Pad'
        assert control('pmTablePreview').inner_text().startswith('0.9125 W')
        control('dlgPowerModel').screenshot(path=out / 'power.png')
        control('pmTestTemperature').fill('145')
        assert '表外' in control('pmTablePreview').inner_text()
        click('btnSaveSinglePm')
        close_power()
        solve('btnRunSolve')
        row = page.locator('#powerTableResult tbody tr').first.locator('td').all_inner_texts()
        print('STEADY', row)
        assert row[:2] == [name, '焊盘'] and '表内' in row
        t = float(row[2])
        assert 85 < t < 125 and abs(float(row[3]) - (.8 + (t-85)*.3/40)) < 1.e-5
        control('powerTableResult').screenshot(path=out / 'result.png')
        page.keyboard.press('Control+s')
        control('plCategory').fill('无刷驱动')
        control('plNotes').fill('四层板 · 环境 32 °C')
        named('驱动板 热稳态')
        saved('驱动板 热稳态')
        library()
        preview = control('plPreview').inner_text()
        print('SAVED', preview.replace('\n', ' '))
        assert '含云图' in preview
        click('plCopy')
        named('驱动板 载流工况')
        wait_list()
        load('载流工况')
        page.locator('[data-solve-mode=ampacity]').click()
        change('inElCurrent', 17.5)
        page.keyboard.press('Control+s')
        click('plConfirm')
        saved('驱动板 载流工况')
        library()
        click('plNew')
        named('PWM 干扰')
        saved('PWM 干扰')
        control('dlgProjectLibrary').wait_for(state='hidden')
        board = Path(__file__).resolve().parents[1] / 'fixtures' / 'gerber' / 'Gerber_无刷驱动_2026-12-25.zip'
        control('fileGerber').set_input_files(str(board))
        page.wait_for_function("name => document.querySelector('#gerberStatus').textContent.includes(name)", arg=board.name)
        click('btnSignalIntegrity')
        board_paths()
        solve('si-transient-run')
        click('si-tab-results')
        output = transient.locator('.si-tr-output').filter(has_text='mV')
        output.wait_for()
        print('PWM', output.inner_text()[:100])
        click('btnQuickSave')
        control('plSaveCopy').wait_for()
        check_theme('dlgProjectConfirm', 'light', 'save-gerber-light.png')
        page.emulate_media(color_scheme='dark')
        check_theme('dlgProjectConfirm', 'dark', 'save-gerber-dark.png')
        click('plConfirm')
        saved('PWM 干扰')
        click('si-close')
        library()
        choose('热稳态')
        page.screenshot(path=out / 'library.png')
        print('PASS steady heat, CSV, Ctrl+S, copy, ampacity setup and PWM')
        return

    library()
    assert page.locator('#plRows tr').count() == 3
    load('PWM 干扰')
    control('si-close').wait_for()
    board_paths(restore=True)
    click('si-close')
    library()
    load('载流工况')
    assert control('inElCurrent').input_value() == '17.5'
    assert page.locator('[data-solve-mode=ampacity]').get_attribute('aria-selected') == 'true'
    click('btnSignalIntegrity')
    control('si-close').wait_for()
    assert '导入' in control('si-close').locator('xpath=ancestor::dialog').inner_text()
    assert not transient.locator('[data-net-role="sources"]:enabled').count()
    click('si-close')
    change('inAmbient', 42)
    library()
    choose('热稳态')
    click('plOpen')
    click('plDismiss')
    wait_list()
    assert control('inAmbient').input_value() == '42'
    click('plOpen')
    click('plDiscard')
    control('dlgProjectLibrary').wait_for(state='hidden')
    assert control('inAmbient').input_value() == '32'
    assert '焊盘' in control('powerTableResult').text_content()
    open_power()
    assert control('pmKind').input_value() == 'power_table'
    assert '125, 1.1' in control('pmPowerTable').input_value()
    close_power()
    library()
    choose('热稳态')
    click('plEdit')
    control('plNotes').fill('保留结果')
    click('plSubmit')
    wait_list()
    with page.expect_download() as download:
        click('plExport')
    raw = json.loads(download.value.path().read_text(encoding='utf-8-sig'))
    assert raw['savedSimulation']['temperatureGzip']['gzip'] and raw['workspace']['info']['notes'] == '保留结果'
    assert not raw['savedSimulation']['stale']
    with page.expect_file_chooser() as chooser:
        click('plImport')
    chooser.value.set_files({'name': '备份.json', 'mimeType': 'application/json', 'buffer': json.dumps(raw).encode()})
    named('备份导入')
    saved('备份导入')
    library()
    choose('载流工况')
    click('plDelete')
    click('plConfirm')
    wait_list()
    click('plTrash')
    choose('载流工况')
    click('plRestore')
    wait_list()
    choose('PWM 干扰')
    click('plDelete')
    click('plConfirm')
    wait_list()
    click('plTrash')
    choose('PWM 干扰')
    click('plPurge')
    click('plConfirm')
    wait_list()
    assert not page.locator('#plRows tr').count()
    click('plAll')
    assert page.locator('#plRows tr').count() == 3
    print('PASS restart, input isolation, undo open, JSON roundtrip, trash, restore and purge')
    load('热稳态')
    for key, value in [('inCellMm', 4), ('selRunMode', 'pulse'), ('inHeatS', .1),
                       ('inCoolS', .1), ('inSteps', 4)]:
        change(key, value)
    solve('btnRunSolve')
    row = page.locator('#powerTablePeaks tbody tr').first.locator('td').all_inner_texts()
    print('PULSE', row)
    assert 0 < float(row[1]) <= .10000001 and .6 < float(row[3]) < .8
    control('powerTablePeaks').screenshot(path=out / 'pulse.png')
    print('PASS peak at accepted transient step and cooldown')
    page.emulate_media(color_scheme='dark')
    page.wait_for_function("document.documentElement.dataset.theme === 'dark'")
    click('btnThemeToggle')
    page.keyboard.press('Control+s')
    control('plSaveCopy').wait_for()
    assert '驱动板 热稳态' in control('plConfirmMessage').inner_text()
    check_theme('dlgProjectConfirm', 'light', 'save-manual-light.png')
    click('plDismiss')
    control('btnThemeToggle').click(modifiers=['Shift'])
    page.keyboard.press('Control+s')
    control('plSaveCopy').wait_for()
    check_theme('dlgProjectConfirm', 'dark', 'save-choice-dark.png')
    page.screenshot(path=out / 'save-choice.png')
    click('plSaveCopy')
    control('plName').wait_for()
    check_theme('dlgProjectEdit', 'dark', 'save-as-dark.png')
    page.emulate_media(color_scheme='light')
    check_theme('dlgProjectEdit', 'light', 'save-as-light.png')
    print('PASS opaque save dialogs, system light/dark updates, manual selection and reset')
    named('新工况副本')
    saved('新工况副本')
    library()
    assert page.locator('#plRows tr').count() == 4
    old = control('plLocation').inner_text()
    click('plFolder')
    click('plConfirm')
    wait_list()
    assert control('plLocation').inner_text() != old
    assert not page.locator('#plRows tr').count()
    click('plSaveAs')
    named('另一个库')
    wait_list()
    assert page.locator('#plRows tr').count() == 1
    click('plDefaultFolder')
    click('plConfirm')
    wait_list()
    assert control('plLocation').inner_text() == old
    assert page.locator('#plRows tr').count() == 4
    print('PASS save as, switch library, save, return to original library')


def session(browser, out, restart):
    errors = []
    page = browser.new_page(viewport={'width': 1460, 'height': 920}, color_scheme='light')
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('response', lambda r: errors.append(f'{r.status} {r.url}') if r.status >= 400 else None)
    page.set_default_timeout(45000)
    server, port, runtime = start_server()
    folder = Path(os.environ['LOCALAPPDATA']) / '另一个存储目录'
    folder.mkdir(parents=True, exist_ok=True)
    runtime.library.pick = lambda: str(folder)  # Only the native picker is replaced in Edge.
    try:
        runtime.ensure_loaded()
        page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
        page.wait_for_function("""window.__NATIVE_DESKTOP__ && document.querySelector('#dlgProjectLibrary')
                               && !document.getElementById('btnEcu').disabled""")
        exercise(page, out, restart)
        assert not errors, errors
    except Exception:
        print('Page errors', errors, 'title', page.title())
        page.screenshot(path=out / 'failure.png')
        raise
    finally:
        page.close()
        server.shutdown()


if __name__ == '__main__':
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    kwargs = dict(executable_path=args.browser) if args.browser else dict(channel='msedge')
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root:
        browser = pw.chromium.launch(headless=True, args=['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
                                     **kwargs)
        print('Browser', args.browser or 'msedge', browser.version)
        try:
            with patch.dict(os.environ, LOCALAPPDATA=str(Path(root).resolve() / '中文工程')):
                session(browser, args.out, False)
                session(browser, args.out, True)
        finally:
            browser.close()
