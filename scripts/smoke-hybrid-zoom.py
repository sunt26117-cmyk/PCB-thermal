"""Offline whole-board mesh viewer test for coupled thermal and cold DC results.

Uses the same optional Playwright installation as smoke-si-board.py. No build,
web server or private board files are needed. Use --screenshots DIR for evidence.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))
import engine
from verify_slot_electrical import fixture


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><link rel="icon" href="data:,">
<link rel="stylesheet" href="/web/styles.css">
<link rel="stylesheet" href="/web/signal-integrity.css">
<link rel="stylesheet" href="/web/modal.css">
<div id="banner"><span id="summary"></span><button id="launch">Mesh</button></div>
<script type="module">
import { initAutomaticHybrid } from '/web/hybrid-patch.js';
const {coupled, dc} = await (await fetch('/fixture')).json();
const state = {result: {data: coupled}, busy: false};
const sync = initAutomaticHybrid({banner: document.querySelector('#banner'),
  summary: document.querySelector('#summary'), button: document.querySelector('#launch'), state});
sync();
window.showCold = () => { state.electricalRuntime = {meshView: {data: dc}}; sync(); };
</script>"""


def solve(action):
    d = fixture()
    d.update(hybrid_primary=True, hybrid_quality='fast', mixed_backend='direct', fields=True,
             nonlinear=dict(enabled=True, relax=1., tolT=1.e-6, tolP=1.e-6))
    d['electrical'].update(action=action, thermal_mode='smart', maps=True)
    result = engine.run(d)
    assert result['mixed_mesh']['active'], result['mixed_mesh']
    assert result['electrical']['slot_W'] > 0
    window, = result['auto_hybrid']['windows']
    assert window['electric']['tri'] and window['electric']['quad']
    assert ('thermal' in window) == (action == 'coupled')
    return dict(auto_hybrid=result['auto_hybrid'])


# Find the transparent plated opening between two runs of opaque board pixels.
# Measuring the rendered slot checks the camera independently of the zoom label.
MEASURE = """canvas => {
  const {width:w, height:h} = canvas;
  const img = canvas.getContext('2d').getImageData(0, 0, w, h).data;
  let left = w, right = 0, top = h, bottom = 0;
  for (let y = 0; y < h-30; y++) {
    let x = 0;
    while (x < w) {
      while (x < w && img[4*(y*w+x)+3] > 0) x++;
      const start = x;
      while (x < w && img[4*(y*w+x)+3] === 0) x++;
      if (start > 0 && x < w && x-start > 25) {
        left = Math.min(left, start); right = Math.max(right, x);
        top = Math.min(top, y); bottom = Math.max(bottom, y+1);
      }
    }
  }
  const ramp = img.slice(4*w*(h-12));
  window.referenceRamp ??= ramp;
  return {x:(left+right)/2, y:(top+bottom)/2, span:right-left, height:bottom-top,
    fixedRamp:ramp.some(x=>x) && ramp.every((x,i)=>x===window.referenceRamp[i])};
}"""


def same_slot(a, b):
    assert all(abs(a[k]-b[k]) <= 1 for k in ('x', 'y', 'span', 'height')), (a, b)


def check(page, screenshots, cold):
    if cold:
        page.evaluate('() => { window.referenceRamp = null; window.showCold(); }')
    page.click('#launch')
    dialog = page.locator('#dlgAutoHybrid')
    canvas = dialog.locator('canvas')
    view = dialog.locator('[name=view]')
    layer = dialog.locator('[name=layer]')
    zoom = dialog.locator('.hp-zoom')
    if cold:
        assert view.locator('option').count() == 2
        view.select_option('voltage')
    else:
        assert view.input_value() == 'temperature'

    def measure(ramp=True):
        # Camera paints are coalesced into animation frames.
        page.evaluate('() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())))')
        slot = canvas.evaluate(MEASURE)
        assert slot['span'] > 50 and slot['height'] > 10, slot
        assert not ramp or slot['fixedRamp'], ('Color ramp moved', slot)
        return slot

    def percent():
        return int(zoom.locator('output').text_content().removesuffix('%'))

    initial = measure()
    assert percent() == 100
    if screenshots and not cold:
        dialog.screenshot(path=screenshots/'zoom-fit.png')
    box = canvas.bounding_box()
    px, py = round(initial['x']+122), round(initial['y']-66)
    page.mouse.move(box['x']+px, box['y']+py)
    page.mouse.wheel(0, -180)
    page.wait_for_function("document.querySelector('.hp-zoom output').value !== '100%'")
    wheel = measure()
    ratio = wheel['span']/initial['span']
    assert ratio > 1.04 and abs(percent()-100*ratio) < 3
    # Off-centre zoom must leave the board point beneath the pointer fixed.
    error = max(abs(wheel[k]-(pivot+(initial[k]-pivot)*ratio)) for k, pivot in [('x', px), ('y', py)])
    assert error < 2.5, (initial, wheel)
    x, y = box['x']+wheel['x'], box['y']+wheel['y']
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x+59, y-21, steps=5)
    page.mouse.up()
    drag = measure()
    same_slot(drag, dict(wheel, x=wheel['x']+59, y=wheel['y']-21))
    original = layer.input_value()
    layer.select_option('0' if original != '0' else '1')
    same_slot(drag, measure(ramp=False))
    layer.select_option(original)
    same_slot(drag, measure())
    page.mouse.dblclick(x, y)
    same_slot(initial, measure())
    assert percent() == 100
    canvas.press('=')
    key = measure()
    assert percent() == 150
    canvas.press('ArrowRight')
    same_slot(dict(key, x=key['x']-48), measure())
    canvas.press('0')
    same_slot(initial, measure())
    plus = zoom.locator('[data-zoom=in]')
    plus.click()
    same_slot(key, measure())
    plus.click()
    assert measure()['span'] > key['span']
    zoom.locator('[data-zoom=out]').click()
    same_slot(key, measure())
    zoom.locator('[data-zoom=fit]').click()
    same_slot(initial, measure())
    for _ in range(3):
        plus.click()
    enlarged = measure()
    assert enlarged['span'] > 3*initial['span']
    if screenshots:
        dialog.screenshot(path=screenshots/('zoom-cold.png' if cold else 'zoom-smoke.png'))
    for kind in (['electricMesh', 'voltage'] if cold else ['thermalMesh', 'voltage', 'electricMesh']):
        view.select_option(kind)
        same_slot(enlarged, measure(ramp=False))
    dialog.locator('.modal-dismiss').click()
    dialog.wait_for(state='hidden')
    print('PASS', 'cold DC' if cold else 'coupled', f'anchor error {error:.2f} px,',
          f"slot width {initial['span']} -> {enlarged['span']} px")


def smoke(page, screenshots):
    results = {action: solve(action) for action in ('coupled', 'dc')}
    failures = []

    def route(request):
        relative = request.request.url.removeprefix('http://127.0.0.1/')
        if not relative:
            return request.fulfill(body=HTML, content_type='text/html')
        if relative == 'fixture':
            return request.fulfill(json=results)
        item = (ROOT / 'public' / relative).resolve()
        if not item.is_relative_to(ROOT / 'public/web') or item.suffix not in ('.css', '.js'):
            return request.abort()
        request.fulfill(path=item, content_type='text/css' if item.suffix == '.css' else 'text/javascript')

    page.on('pageerror', lambda error: failures.append(str(error)))
    page.on('console', lambda msg: failures.append(msg.text) if msg.type == 'error' else None)
    page.set_default_timeout(10000)
    page.route('**/*', route)
    page.goto('http://127.0.0.1/')
    page.wait_for_function("typeof window.showCold === 'function'")
    for cold in (False, True):
        check(page, screenshots, cold)
    assert not failures, failures


if __name__ == '__main__':
    from playwright.sync_api import sync_playwright
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', help='Local Chromium executable, defaults to Microsoft Edge')
    parser.add_argument('--screenshots', type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(**(dict(executable_path=args.browser) if args.browser else dict(channel='msedge')))
        try:
            smoke(browser.new_page(viewport=dict(width=1340, height=1090), locale='zh-CN'), args.screenshots)
        finally:
            browser.close()
