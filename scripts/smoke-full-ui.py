"""Exercise the packaged Windows UI, STEP import and project persistence in Edge."""
import argparse
from base64 import b64decode
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import urlopen


def make_step(path, cad_root):
    # Only the fixture writer uses the build tree. The EXE imports the bytes
    # with the CAD wheel inside its own frozen worker.
    sys.path.insert(0, str(cad_root))
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    if writer.Transfer(BRepPrimAPI_MakeBox(12., 8., 3.).Shape(), STEPControl_AsIs) != IFSelect_RetDone:
        raise RuntimeError('Could not create the STEP test solid')
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError('Could not write the STEP test solid')


@contextmanager
def launcher(exe, directory, evidence, *, restart=False):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    env = dict(os.environ, LOCALAPPDATA=str(directory / 'appdata'), PCB_THERMAL_DISABLE_GPU='1')
    for key in ('PCB_THERMAL_AMGCL_ROOT', 'PCB_THERMAL_AMGX_ROOT', 'PCB_THERMAL_CUDA_ROOT',
                'PCB_THERMAL_CAD_ROOT', 'PYPARDISO_MKL_RT', 'PYTHONPATH'):
        env.pop(key, None)
    with (evidence / ('ui-restart.txt' if restart else 'ui-launcher.txt')).open('xb') as log:
        proc = subprocess.Popen([str(exe), '--headless', '--port', str(port)],
                                cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 100
            while True:
                try:
                    # /api/native-info waits for the solver process. Let the
                    # actual UI make that first request, even on slow hosts.
                    with urlopen(base + '/health', timeout=3) as response:
                        health = json.load(response)
                    assert health.get('ok') and health.get('service') == 'bldc-pcb-thermal-desktop'
                    break
                except OSError as exc:
                    if proc.poll() is not None or monotonic() > deadline:
                        raise RuntimeError(f'Packaged launcher did not start, exit {proc.poll()}') from exc
                    sleep(.5)
            yield base
        finally:
            if proc.poll() is None:
                subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            proc.wait(timeout=15)


def open_viewer(page):
    # Observe the real Three.js objects without shipping a test API in the app.
    page.evaluate("""async () => {
        const { PCBViewer3D } = await import('/web/viewer3d.js');
        const apply = PCBViewer3D.prototype.applyViewOptions;
        PCBViewer3D.prototype.applyViewOptions = function(view) {
            window.viewer = this;
            PCBViewer3D.prototype.applyViewOptions = apply;
            return apply.call(this, view);
        };
    }""")
    page.locator('#tabView3D').click()
    page.wait_for_function("window.viewer?.resultRef?.fieldData?.length && viewer.layerEntries.length === 4")


def check_layers(page, evidence):
    open_viewer(page)
    page.locator('#btnColorbarCfg').click()
    page.locator('#selScaleMode').select_option('layer')
    page.keyboard.press('Escape')
    ticks = {}
    for index in (1, 3, -1):
        button = page.locator(f'#layerStrip [data-layer="{index}"]')
        button.click()
        assert button.get_attribute('aria-pressed') == 'true'
        assert page.locator('#selSoloLayer').input_value() == str(index)
        visible = page.evaluate('viewer.layerEntries.filter(e => e.mesh.visible).map(e => e.layerIdx)')
        assert visible == ([0, 1, 2, 3] if index < 0 else [index]), visible
        if index < 0:
            break
        layer = f'L{index + 1}'
        assert page.locator('#colorbarScope').inner_text() == layer
        high, low = page.evaluate("""i => {
            const u = viewer.layerEntries[i].shaderMat.uniforms;
            if (viewer.resultRef.stale || u.uHasField.value !== 1 || !u.uTempTex.value.image.data.length
                    || viewer.renderer.getContext().isContextLost()) throw Error('Missing 3D thermal field');
            const amb = viewer.resultRef.snapshotAmbient;
            return [u.uMaxRise.value + amb, u.uMinRise.value + amb];
        }""", index)
        labels = page.locator('#colorbarTicks span').all_inner_texts()
        assert high > low and len(set(labels)) == len(labels) == 5, (layer, labels)
        for i, label in enumerate(labels):
            tol = .501 * 10 ** -len(label.partition('.')[2])
            expected = high - i * (high - low) / 4
            assert abs(float(label) - expected) <= tol, (layer, label, expected)
        ticks[layer] = labels
        if index == 3:
            page.locator('#viewer3dHost canvas').first.click()
            badge = page.locator('#pickBadge3D').inner_text()
            match = re.search(r'L4 .*?T = (-?\d+\.\d+) °C', badge)
            assert match and low - .01 <= float(match[1]) <= high + .01, badge
            pick = float(match[1])
            page.screenshot(path=evidence / 'layer-L4.png')
    return dict(software_webgl=page.evaluate('viewer.isSoftwareGl'), layer_ticks_C=ticks,
                layer_L4_pick_C=pick, all_layers_restored=True)


PROJECT = '成品自检 · 四层板稳态'


def open_library(page, directory):
    page.locator('#btnProjectMenu').click()
    with page.expect_response('**/api/projects/list') as call:
        page.locator('#btnProjectLibrary').click()
    assert call.value.ok
    page.locator('#dlgProjectLibrary[open]:not([aria-busy])').wait_for()
    data = call.value.json()
    # Never write into, or remove anything from, an existing user catalogue.
    expected = directory / 'appdata' / 'PCB-Thermal'
    assert expected.samefile(data['location']) and (expected / 'projects.sqlite3').is_file()
    assert expected.samefile(page.locator('#plLocation').get_attribute('title'))
    return data['items']


def preview(page, key):
    row = page.locator('#plRows tr')
    assert row.count() == 1 and row.get_attribute('data-id') == key
    row.locator('.pl-name').click()
    assert page.locator('#plPreview h3').inner_text() == PROJECT
    assert page.locator('#plPreview .pl-field').inner_text() == '含云图'
    assert '4 层' in page.locator('#plPreview').inner_text()


def viewer_field_hash(page):
    return page.evaluate("""async () => {
        const {fieldData, stale} = viewer.resultRef;
        if (stale || !(fieldData instanceof Float32Array) || !fieldData.length)
            throw Error('Missing or stale project temperature field');
        const digest = await crypto.subtle.digest('SHA-256', fieldData);
        return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
    }""")


def document_hash(project):
    return sha256(json.dumps(project, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save_project(page, directory, evidence):
    assert open_library(page, directory) == []
    page.locator('#plSaveAs').click()
    page.locator('#plName').fill(PROJECT)
    with page.expect_response('**/api/projects/save') as call:
        page.locator('#plSubmit').click()
    assert call.value.ok
    item = call.value.json()['item']
    assert item['name'] == PROJECT and item['revision'] == 1 and item['summary']['status'] == 'field'
    project = call.value.request.post_data_json['project']
    saved = project['savedSimulation']
    assert not saved['stale'] and project['cell'] == 4 and project['runMode'] == 'steady'
    field = b64decode(saved['fieldDataB64'], validate=True)
    digest = sha256(field).hexdigest()
    assert field and digest == viewer_field_hash(page)
    page.locator('#dlgProjectLibrary[open]:not([aria-busy])').wait_for()
    preview(page, item['id'])
    page.screenshot(path=evidence / 'project-library.png', mask=[page.locator('#plLocation')])
    return dict(id=item['id'], isolated=True, preview_with_field=True, size_bytes=item['sizeBytes'],
                document_sha256=document_hash(project), field_bytes=len(field), field_sha256=digest)


def reopen_project(page, directory, metrics):
    saved = metrics['project_library']
    items = open_library(page, directory)
    assert len(items) == 1 and items[0]['id'] == saved['id'] and items[0]['sizeBytes'] == saved['size_bytes']
    preview(page, saved['id'])
    with page.expect_response('**/api/projects/get') as call:
        page.locator('#plOpen').click()
    assert call.value.ok
    data = call.value.json()
    assert data['item']['id'] == saved['id'] and document_hash(data['project']) == saved['document_sha256']
    page.locator('#dlgProjectLibrary').wait_for(state='hidden')
    assert page.title().startswith(PROJECT)
    assert float(page.locator('#inCellMm').input_value()) == 4
    assert page.locator('#selRunMode').input_value() == 'steady'
    peak = float(page.locator('#kpiMaxBoard').inner_text().split()[0])
    assert peak == metrics['peak_C'] and not page.locator('#staleBanner.visible').count()
    open_viewer(page)
    assert viewer_field_hash(page) == saved['field_sha256']

    # Every change in the dialog reloads the catalogue from SQLite.
    def change(button, operation):
        with page.expect_response('**/api/projects/list') as refresh:
            with page.expect_response('**/api/projects/' + operation) as mutation:
                page.locator('#' + button).click()
                if operation != 'restore':
                    page.locator('#plConfirm').click()
        assert mutation.value.ok and mutation.value.request.post_data_json['id'] == saved['id']
        assert refresh.value.ok
        page.locator('#dlgProjectLibrary[open]:not([aria-busy])').wait_for()
        return refresh.value.json()['items']

    open_library(page, directory)
    for action in ('restore', 'purge'):
        preview(page, saved['id'])
        deleted, = change('plDelete', 'trash')
        assert deleted['id'] == saved['id'] and deleted['deletedAt']
        page.locator('#plTrash').click()
        preview(page, saved['id'])
        if action == 'restore':
            restored, = change('plRestore', action)
            assert restored['id'] == saved['id'] and restored['deletedAt'] is None
        else:
            assert change('plPurge', action) == []
    assert page.locator('#plRows tr').count() == 0
    page.locator('#plAll').click()
    assert page.locator('#plRows tr').count() == 0
    saved.update(restarted=True, document_match=True, viewer_field_match=True, restored_peak_C=peak,
                 trash_restore=True, purged=True, remaining_projects=0)


def exercise(page, base, step, evidence, directory, previous=None):
    errors = []
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('response', lambda r: errors.append(f'{r.status} {r.url}') if r.status >= 400 else None)
    if previous is not None:
        page.on('request', lambda r: errors.append('Unexpected solve on restart')
                if r.url.endswith('/api/solve/run') else None)
    page.set_default_timeout(30000)
    try:
        started = monotonic()
        with page.expect_response(lambda r: r.url == base.rstrip('/') + '/api/native-info' and r.ok,
                                  timeout=120000) as request:
            page.goto(base, wait_until='domcontentloaded')
        info = request.value.json()
        ready_s = monotonic() - started
        assert info['native'] and info['capabilities']['cad'] is True
        assert info['capabilities'].get('block_border_cpu') is True, 'Missing frozen AMGCL enclosure solver'
        page.wait_for_function("""window.__NATIVE_DESKTOP__ && window.__SOLVER_CAPS__?.cad === true
                                && !document.querySelector('#btnEcu').disabled""", timeout=120000)
        block = page.evaluate("window.__SOLVER_CAPS__.block_border_cpu")
        assert block is True, 'The UI did not receive the native enclosure solver capability'
        assert info['build_label'] == 'v1.0 L6 · 完整版'
        assert page.locator('.header-brand .ver-tag').text_content() == info['build_label']
        if previous is not None:
            reopen_project(page, directory, previous)
            assert not errors, errors
            previous['project_library'].update(restart_ready_s=ready_s, recomputed=False)
            return previous
        page.locator('[data-rail=boundary]').click()
        page.locator('#btnEcu').click()
        with page.expect_response(lambda r: r.url.endswith('/api/solve/ecu-step'), timeout=120000) as call:
            page.locator('#ecuFile').set_input_files(step)
        assert call.value.ok, f'STEP returned HTTP {call.value.status}'
        solids = page.locator('#ecuParts tbody tr')
        solids.first.wait_for()
        assert solids.count() == 1, 'Expected one STEP solid'
        assert solids.first.locator('small').inner_text() == '288.0', 'STEP volume or units changed'
        # Keep STEP and 2D solve evidence if WebGL is blocked by client policy.
        step_preview = page.locator('#ecuCanvas canvas').is_visible()
        page.screenshot(path=evidence / 'step-ui.png')
        page.locator('#ecuClose').click()

        page.locator('#layerStrip [data-layer="3"]').click()
        assert page.locator('#layerStrip [data-layer="3"]').get_attribute('aria-pressed') == 'true'
        for control, value in (('inCellMm', '4'), ('selRunMode', 'steady')):
            page.locator('#' + control).evaluate("""(el, value) => {
                el.value = value;
                el.dispatchEvent(new Event('change', {bubbles: true}));
            }""", value)
        with page.expect_response(lambda r: r.url.endswith('/api/solve/run'), timeout=120000) as call:
            page.locator('#btnRunSolve').click()
        assert call.value.ok, f'Thermal solve returned HTTP {call.value.status}'
        page.wait_for_function("document.querySelector('#workProgress').hidden", timeout=120000)
        peak = float(page.locator('#kpiMaxBoard').inner_text().split()[0])
        assert math.isfinite(peak) and not page.locator('#staleBanner.visible').count()
        page.locator('[data-rtab=log]').click()
        page.screenshot(path=evidence / 'thermal-ui.png')
        if not step_preview:
            raise RuntimeError('STEP import and 2D solve succeeded, but the STEP WebGL preview is unavailable')
        layers = check_layers(page, evidence)
        library = save_project(page, directory, evidence)
        assert not errors, errors
        return dict(backend=info['backend'], bundled_amgcl=info['capabilities']['amgcl'],
                    build_label=info['build_label'], project_library=library,
                    amgcl_status=info['capabilities']['amgcl_status'], block_border_cpu=block,
                    ui_native_ready_s=ready_s, peak_C=peak, **layers)
    except Exception:
        print('Browser errors', errors)
        page.screenshot(path=evidence / 'ui-failure.png')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--cad-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'win32' or not __debug__:
        parser.error('Use native Windows without -O')
    from playwright.sync_api import sync_playwright

    exe = args.exe.resolve(strict=True)
    evidence = args.out.resolve(strict=True)
    with TemporaryDirectory(prefix='pcb-full-') as temp:
        directory = Path(temp)
        step = directory / 'step-box.step'
        make_step(step, args.cad_root.resolve(strict=True))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='msedge', headless=True,
                                         args=['--enable-unsafe-swiftshader', '--use-angle=swiftshader'])
            try:
                metrics = None
                for restart in (False, True):
                    # A fresh process and browser context share only the temporary library.
                    with launcher(exe, directory, evidence, restart=restart) as base:
                        page = browser.new_page(viewport={'width': 1460, 'height': 920})
                        try:
                            metrics = exercise(page, base, step, evidence, directory, metrics)
                        finally:
                            page.close()
                assert 'Intel MKL Pardiso' in metrics['backend'] and metrics['bundled_amgcl'] is True, metrics
                assert metrics['amgcl_status'] == 'ready', metrics
                report = dict(status='passed', browser=browser.version, **metrics,
                              step_solids=1, step_volume_mm3=288.,
                              step_sha256=sha256(step.read_bytes()).hexdigest(), ui_solve=True)
                (evidence / 'ui-step.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
                print(json.dumps(report), flush=True)
            finally:
                browser.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
