"""Exercise the desktop electrical network editor with installed Edge and Playwright."""

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

from app_desktop import start_server


def edit(field, value):
    field.fill(value)
    field.press('Tab')


def export_project(page):
    page.locator('#btnProjectMenu').click()
    with page.expect_download() as download:
        page.locator('#btnSaveProject').click()
    return json.loads(download.value.path().read_text(encoding='utf-8-sig'))


def import_current_table(page, filename, data, mime_type='text/csv'):
    with page.expect_file_chooser() as chooser:
        page.locator('#elCurrentTableImport').click()
    chooser.value.set_files({'name': filename, 'mimeType': mime_type, 'buffer': data})


def open_project(page, project, filename):
    page.locator('#fileOpenProject').set_input_files({
        'name': filename,
        'mimeType': 'application/json',
        'buffer': json.dumps(project).encode(),
    })
    page.wait_for_function("""() => {
        const discard = document.querySelector('#plDiscard');
        return discard?.getClientRects().length ||
            document.querySelector('#statusToast').textContent.includes('已打开工程');
    }""")
    discard = page.locator('#plDiscard')
    if discard.is_visible():
        discard.click()
    page.wait_for_function("""name => document.querySelector('#statusToast')
        .textContent.includes('已打开工程 ' + name)""", arg=filename)


def show_editor(page):
    page.locator('[data-rail=electrical]').click()
    section = page.locator('#secElectrical')
    if section.get_attribute('open') is None:
        section.locator(':scope > summary').click()
    page.locator('#chkElectrical').check()


def save_and_restore(page, current):
    from playwright.sync_api import expect

    saved_name = '独立电流桌面回归'
    page.keyboard.press('Control+s')
    page.locator('#plName').fill(saved_name)
    page.locator('#plSubmit').click()
    expect(page).to_have_title(re.compile('^' + saved_name))
    edit(current, '22')
    expect(current).to_have_value('22')
    page.locator('#btnProjectMenu').click()
    page.locator('#btnProjectLibrary').click()
    page.locator('#plRows tr').filter(has_text=saved_name).click()
    page.locator('#plOpen').click()
    page.locator('#plDiscard').click()
    expect(page.locator('#dlgProjectLibrary')).to_be_hidden()


def exercise(page, out):
    from playwright.sync_api import expect

    show_editor(page)
    network = page.locator('#elNetwork')
    name = page.locator('#elNetName')
    current = page.locator('#inElCurrent')
    add = page.locator('#elNetAdd')
    remove = page.locator('#elNetRemove')
    mesh = page.locator('#elThermalMode')
    legacy = mesh.locator('option[value=legacy]')
    ports = page.locator('#tbodyElPorts > tr')

    expect(network.locator('option')).to_have_count(1)
    expect(network.locator('option:checked')).to_have_text(re.compile(r'^网络 1(?:\s|$)'))
    expect(network.locator('option:checked')).not_to_contain_text(' A')
    expect(name).to_be_visible()
    expect(name).to_have_value('网络 1')
    expect(current).to_have_count(1)
    expect(current).to_have_value('')
    expect(current).to_be_visible()
    expect(remove).to_be_disabled()
    expect(legacy).to_have_count(0)
    analysis_heading = page.get_by_text('分析工况', exact=True)
    assert current.bounding_box()['y'] < analysis_heading.bounding_box()['y']
    network.scroll_into_view_if_needed()
    page.screenshot(path=out / 'editor-fresh.png')

    edit(name, '驱动母线')
    edit(current, '17.5')
    expect(network.locator('option:checked')).to_have_text(re.compile(r'^驱动母线.*17\.5\s*A'))
    main_port_count = ports.count()

    add.click()
    expect(network).to_have_value('1')
    expect(network.locator('option:checked')).to_have_text(re.compile(r'^网络 2(?:\s|$)'))
    expect(network.locator('option:checked')).not_to_contain_text(' A')
    expect(current).to_have_value('')
    expect(remove).to_be_enabled()
    edit(name, '辅助供电')
    edit(current, '4.25')
    edit(name, '驱动母线')
    expect(name).to_have_value('辅助供电')
    expected_networks = [re.compile(r'^驱动母线'), re.compile(r'^辅助供电')]
    expect(network.locator('option')).to_have_text(expected_networks)
    page.screenshot(path=out / 'editor-second-network.png')

    network.select_option('0')
    expect(current).to_have_value('17.5')
    expect(ports).to_have_count(main_port_count)
    edit(current, '')
    expect(current).to_have_value('')
    network.select_option('1')
    expect(current).to_have_value('4.25')

    saved = export_project(page)
    electrical = saved['electrical']
    assert electrical['name'] == '驱动母线', electrical
    assert electrical.get('current_A') is None, electrical
    assert [(item['name'], item['current_A']) for item in electrical['additional_networks']] == [('辅助供电', 4.25)]
    open_project(page, saved, 'editor-saved.json')
    show_editor(page)
    expect(network.locator('option')).to_have_text(expected_networks)
    network.select_option('0')
    expect(name).to_have_value('驱动母线')
    expect(current).to_have_value('')
    network.select_option('1')
    expect(name).to_have_value('辅助供电')
    expect(current).to_have_value('4.25')
    save_and_restore(page, current)
    show_editor(page)
    expect(network.locator('option')).to_have_text(expected_networks)
    network.select_option('0')
    expect(current).to_have_value('')
    network.select_option('1')
    expect(current).to_have_value('4.25')
    remove.click()
    expect(network.locator('option')).to_have_text(expected_networks[:1])
    expect(remove).to_be_disabled()
    expect(current).to_have_value('')
    print('PASS network names, independent currents, blank editing, addition/removal, JSON and local library round trips')

    old_project = {
        'w': 48, 'h': 32, 'layers': 2, 'sources': [], 'probes': [], 'pads': [],
        'runMode': 'steady',
        'electrical': {
            'enabled': True, 'current_A': 20,
            'rects': [{'layer': 1, 'x_mm': 24, 'y_mm': 16, 'w_mm': 24, 'h_mm': 2}],
            'ports': [{'role': role, 'layer': 1, 'x_mm': x, 'y_mm': 16, 'w_mm': 1, 'h_mm': 1}
                      for role, x in [('in', 13), ('out', 35)]],
        },
    }
    open_project(page, old_project, 'editor-legacy.json')
    show_editor(page)
    expect(network.locator('option:checked')).to_have_text(re.compile(r'^网络 1(?:\s|$)'))
    expect(current).to_have_value('20')
    expect(ports).to_have_count(2)
    expect(mesh).to_have_value('legacy')
    expect(legacy).to_be_disabled()
    assert export_project(page)['electrical']['thermal_mode'] == 'legacy'
    mesh.scroll_into_view_if_needed()
    page.screenshot(path=out / 'editor-legacy.png')
    mesh.select_option('board')
    expect(legacy).to_have_count(0)
    expect(current).to_have_value('20')
    assert export_project(page)['electrical']['thermal_mode'] == 'board'
    print('PASS legacy imports preserve stored current and mesh compatibility until a new mesh is selected')

    old_project.update(runMode='pulse', heat=0.5, cool=0)
    electrical = old_project['electrical']
    electrical.update(thermal_mode='board', current_A=None)
    electrical['ports'].append({'role': 'out', 'layer': 1, 'x_mm': 33, 'y_mm': 16, 'w_mm': 1, 'h_mm': 1})
    open_project(page, old_project, 'editor-three-ports.json')
    show_editor(page)
    return_mode = page.locator('#selElReturnMode')
    return_mode.select_option('amps')
    outlets = page.locator('#tbodyElPorts [data-field=outlet_A]')
    expect(outlets).to_have_count(2)
    edit(outlets.nth(0), '3.5')
    edit(outlets.nth(1), '1.75')
    expect(current).to_have_value('5.25')
    expect(current).not_to_be_editable()
    page.screenshot(path=out / 'editor-outlet-amps.png')
    saved = export_project(page)
    open_project(page, saved, 'editor-amps-saved.json')
    show_editor(page)
    expect(return_mode).to_have_value('amps')
    expect(outlets.nth(0)).to_have_value('3.5')
    expect(outlets.nth(1)).to_have_value('1.75')
    expect(current).to_have_value('5.25')
    print('PASS shared inlet totals the specified outlet currents and restores both values')

    return_mode.select_option('split')
    expect(current).to_have_value('5.25')
    shares = page.locator('#tbodyElPorts [data-field=share]')
    expect(shares).to_have_count(2)
    first, second = [float(field.input_value()) for field in shares.all()]
    assert abs(first + second - 1) < 1e-6 and abs(first - 2 * second) < 1e-6, (first, second)
    profile = page.locator('#elProfileBox')
    expect(profile).to_be_visible()
    assert profile.bounding_box()['y'] < analysis_heading.bounding_box()['y']
    page.locator('#elCurrentTable').click()
    table = page.locator('#elCurrentTableText')
    apply = page.locator('#elCurrentTableApply')
    error = page.locator('#elCurrentTableError')
    table.fill('0,1.25\n0.12,4.5')
    apply.click()
    expect(current).to_have_value('4.5')
    expect(current).not_to_be_editable()

    page.locator('#elCurrentTable').click()
    table.fill('0,8\n0.12,9')
    import_current_table(page, 'currents-broken.xlsx', b'PK\x03\x04broken',
                         'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    expect(error).not_to_be_empty()
    expect(apply).to_be_disabled()
    expect(current).to_have_value('4.5')
    page.screenshot(path=out / 'editor-current-table-error.png')

    csv = 'time_s,current_A\n0,1.25\n0.12,4.5\n'
    import_current_table(page, 'currents.csv', csv.encode())
    expect(table).to_have_value(csv)
    expect(error).to_be_empty()
    page.screenshot(path=out / 'editor-current-table-import.png')
    apply.click()
    expect(current).to_have_value('4.5')
    current.scroll_into_view_if_needed()
    page.screenshot(path=out / 'editor-current-table.png')
    saved = export_project(page)
    electrical = saved['electrical']
    assert electrical['current_A'] == 4.5, electrical
    assert electrical['return_mode'] == 'split', electrical
    first, second = [port['share'] for port in electrical['ports'] if port['role'] == 'out']
    assert abs(first + second - 1) < 1e-9 and abs(first - 2 * second) < 1e-9, (first, second)
    points = electrical['current_profile']
    assert [point['time_s'] for point in points] == [0, 0.12], points
    assert abs(points[0]['scale'] * electrical['current_A'] - 1.25) < 1e-9, points
    assert points[1]['scale'] == 1, points
    open_project(page, saved, 'editor-table-saved.json')
    show_editor(page)
    expect(current).to_have_value('4.5')
    expect(current).not_to_be_editable()
    expect(return_mode).to_have_value('split')
    print('PASS 2:1 outlet shares survive applying, importing and restoring the inlet current table, and a broken import blocks apply')

    add.click()
    network.select_option('0')
    page.locator('#elCurrentTable').click()
    table.fill('0,8\n0.12,9')
    # Delay only this file read so the network change happens while import is pending.
    page.evaluate("""() => {
        const arrayBuffer = File.prototype.arrayBuffer;
        File.prototype.arrayBuffer = function () {
            if (this.name !== 'currents-delayed.csv') return arrayBuffer.call(this);
            File.prototype.arrayBuffer = arrayBuffer;
            return new Promise(resolve => {
                window.releaseCurrentTableRead = async () => resolve(await arrayBuffer.call(this));
            });
        };
    }""")
    import_current_table(page, 'currents-delayed.csv', b'0,7\n0.12,8\n')
    page.wait_for_function('typeof window.releaseCurrentTableRead === "function"')
    expect(apply).to_be_disabled()
    network.select_option('1')
    expect(table).to_be_hidden()
    expect(current).to_have_value('')
    page.locator('#elCurrentTable').click()
    expect(table).to_have_value('')
    page.evaluate("""async () => {
        await window.releaseCurrentTableRead();
        delete window.releaseCurrentTableRead;
        await new Promise(requestAnimationFrame);
    }""")
    expect(table).to_have_value('')
    expect(error).to_be_empty()
    table.fill('0,0.5\n0.2,2.5')
    apply.click()
    expect(current).to_have_value('2.5')
    network.select_option('0')
    expect(current).to_have_value('4.5')
    saved = export_project(page)['electrical']
    assert saved['current_profile'] == points, saved
    secondary = saved['additional_networks'][0]
    assert secondary['current_profile'] == [{'time_s': 0, 'scale': 0.2}, {'time_s': 0.2, 'scale': 1}], secondary
    print('PASS switching networks isolates unapplied edits, in-flight imports, and saved current tables')


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--browser', help='Optional local Chromium executable. Defaults to Microsoft Edge.')
    parser.add_argument('--video', action='store_true', help='Record the UI using Playwright FFmpeg.')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    browser_options = {'executable_path': args.browser} if args.browser else {'channel': 'msedge'}

    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root:
        browser = pw.chromium.launch(headless=True, **browser_options)
        context_options = {'viewport': {'width': 1520, 'height': 1100}}
        if args.video:
            context_options['record_video_dir'] = root
            context_options['record_video_size'] = context_options['viewport']
        context = browser.new_context(**context_options)
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.set_default_timeout(20000)
        with patch.dict(os.environ, LOCALAPPDATA=str(Path(root) / 'isolated-project-library')):
            server, port, _ = start_server()
            try:
                page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
                page.wait_for_function('window.__NATIVE_DESKTOP__ && !document.getElementById("btnEcu").disabled')
                exercise(page, args.out)
                assert not errors, errors
            except Exception:
                page.screenshot(path=args.out / 'editor-failure.png')
                print('Page errors:', errors)
                raise
            finally:
                context.close()
                if page.video:
                    page.video.save_as(args.out / 'editor-workflow.webm')
                browser.close()
                server.shutdown()


if __name__ == '__main__':
    main()
