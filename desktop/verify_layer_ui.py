"""Check the 3D layer strip against real mesh visibility and solved thermal data."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from app_desktop import start_server


def exercise(page, out):
    def control(name):
        return page.locator('#' + name)

    def change(name, value):
        control(name).evaluate("""(el, v) => {
            el.value = v;
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""", str(value))

    def layer(index):
        return page.locator(f'#layerStrip [data-layer="{index}"]')

    def check(index, count=4):
        assert control('selSoloLayer').input_value() == str(index)
        assert page.locator('#layerStrip .active[aria-pressed=true]').count() == 1
        assert layer(index).get_attribute('aria-pressed') == 'true'
        expected = list(range(count)) if index < 0 else [index]
        visible = page.evaluate('viewer.layerEntries.filter(e => e.mesh.visible).map(e => e.layerIdx)')
        assert visible == expected, (visible, expected)

    # Observe the real viewer without exposing any test hooks in production.
    page.evaluate("""async () => {
        const { PCBViewer3D } = await import('/web/viewer3d.js');
        const apply = PCBViewer3D.prototype.applyViewOptions;
        PCBViewer3D.prototype.applyViewOptions = function(view) {
            window.viewer = this;
            return apply.call(this, view);
        };
    }""")
    assert control('selLayers').input_value() == '4' and not layer(-1).count()
    layer(3).click()
    control('tabView3D').click()
    check(-1)
    layer(1).click()
    check(1)
    control('selSoloLayer').select_option('2')
    check(2)
    control('tabView2D').click()
    assert not layer(-1).count() and layer(2).get_attribute('aria-pressed') == 'true'
    layer(0).click()
    control('tabView3D').click()
    check(0)
    page.keyboard.press('4')
    check(3)
    page.keyboard.press('5')
    check(3)
    page.keyboard.press('0')
    check(-1)
    control('tabViewMatrix').click()
    assert not layer(-1).count()
    control('tabView2D').click()
    assert layer(3).get_attribute('aria-pressed') == 'true'
    print('PASS unsolved preview, solo selector, layer shortcuts, 2D and matrix')

    for key, value in [('inCellMm', 4), ('selRunMode', 'pulse'), ('inHeatS', .1),
                       ('inCoolS', .1), ('inSteps', 4)]:
        change(key, value)
    with page.expect_response(lambda r: r.url.endswith('/api/solve/run'), timeout=120000) as call:
        control('btnRunSolve').click()
    assert call.value.ok, call.value.status
    page.wait_for_function("document.querySelector('#workProgress').hidden", timeout=120000)
    control('tabView3D').click()
    change('selScaleMode', 'layer')
    page.wait_for_function("viewer.resultRef?.fieldData?.length && viewer.layerEntries.length === 4")
    page.evaluate("""() => {
        window.saved = { frame: viewer.viewRef.momentIdx, data: viewer.resultRef.fieldData,
            camera: viewer.camera.position.clone(), target: viewer.controls.target.clone(),
            mesh: viewer.layerEntries.map(e => e.mesh), textures: viewer.layerEntries.map(e => e.tempTex) };
    }""")
    for i in (0, 1, 2, 3):
        layer(i).click()
        check(i)
        assert control('colorbarScope').inner_text() == f'L{i + 1}'
        assert page.evaluate("""i => {
            const e = viewer.layerEntries[i], u = e.shaderMat.uniforms;
            return viewer.resultRef.fieldData === saved.data && !viewer.resultRef.stale
                && viewer.viewRef.momentIdx === saved.frame && viewer.viewRef.activeLayer === i
                && e.mesh === saved.mesh[i] && u.uHasField.value === 1
                && u.uTempTex.value === saved.textures[i] && u.uTempTex.value.image.data.length > 0
                && viewer.camera.position.distanceTo(saved.camera) < 1e-6
                && viewer.controls.target.distanceTo(saved.target) < 1e-6;
        }""", i)
    labels = page.locator('#colorbarTicks span').all_inner_texts()
    bounds = page.evaluate("""() => {
        const u = viewer.layerEntries[3].shaderMat.uniforms;
        const amb = viewer.resultRef.snapshotAmbient;
        return [u.uMaxRise.value + amb, u.uMinRise.value + amb];
    }""")
    print('L4 °C', bounds, labels)
    assert len(set(labels)) == len(labels) == 5
    for label, value in zip((labels[0], labels[-1]), bounds):
        assert abs(float(label) - value) < 0.501 * 10 ** -len(label.split('.')[1])
    assert control('colorbarTicks').evaluate('(el) => el.getBoundingClientRect().right <= innerWidth')
    control('pane3D').locator('#viewer3dHost canvas').first.click()
    assert 'L4' in control('pickBadge3D').inner_text(), control('pickBadge3D').inner_text()
    assert page.evaluate('viewer.pickGroup.visible')
    page.locator('.right-stage').screenshot(path=out / 'solo-L4.png')
    layer(1).click()
    assert not page.evaluate('viewer.pickGroup.visible')
    layer(-1).click()
    check(-1)
    assert page.evaluate('viewer.pickGroup.visible')
    page.locator('.right-stage').screenshot(path=out / 'all-layers.png')
    assert not page.locator('#staleBanner.visible').count()
    control('btnFrameNext').click()
    assert page.evaluate("""viewer.viewRef.momentIdx !== saved.frame &&
        viewer.layerEntries.every((e, i) => e.tempTex !== saved.textures[i])""")
    print('PASS solved pulse, same camera, mesh, textures, field and frame, live L4 pick, next frame')
    layer(3).click()
    change('selLayers', 2)
    page.wait_for_function('viewer.layerEntries.length === 2')
    check(-1, 2)
    assert not layer(2).count()
    print('PASS shrinking the board stack from four layers to two')


def run(browser, out):
    errors = []
    page = browser.new_page(viewport={'width': 1460, 'height': 920})
    page.on('pageerror', lambda err: errors.append(str(err)))
    page.on('response', lambda r: errors.append(f'{r.status} {r.url}') if r.status >= 400 else None)
    page.set_default_timeout(30000)
    server, port, runtime = start_server()
    try:
        runtime.ensure_loaded()
        page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
        page.wait_for_function("window.__NATIVE_DESKTOP__ && !document.getElementById('btnEcu').disabled")
        exercise(page, out)
        assert not errors, errors
    except Exception:
        print('Page errors', errors)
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
        try:
            with patch.dict(os.environ, LOCALAPPDATA=root):
                run(browser, args.out)
        finally:
            browser.close()
