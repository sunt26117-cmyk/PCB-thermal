"""Exercise the packaged Windows desktop UI and native STEP importer in Edge."""
import argparse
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
def launcher(exe, directory, evidence):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    env = dict(os.environ, LOCALAPPDATA=str(directory / 'appdata'), PCB_THERMAL_DISABLE_GPU='1')
    for key in ('PCB_THERMAL_AMGCL_ROOT', 'PCB_THERMAL_AMGX_ROOT', 'PCB_THERMAL_CUDA_ROOT',
                'PCB_THERMAL_CAD_ROOT', 'PYPARDISO_MKL_RT', 'PYTHONPATH'):
        env.pop(key, None)
    with (evidence / 'ui-launcher.txt').open('xb') as log:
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


def check_layers(page, evidence):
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


def exercise(page, base, step, evidence):
    errors = []
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('response', lambda r: errors.append(f'{r.status} {r.url}') if r.status >= 400 else None)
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
        assert info['build_label'] == 'v1.0 L · 完整版'
        assert page.locator('.header-brand .ver-tag').text_content() == info['build_label']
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
        assert not errors, errors
        return dict(backend=info['backend'], bundled_amgcl=info['capabilities']['amgcl'],
                    build_label=info['build_label'],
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
                page = browser.new_page(viewport={'width': 1460, 'height': 920})
                with launcher(exe, directory, evidence) as base:
                    metrics = exercise(page, base, step, evidence)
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
