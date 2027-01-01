"""Smoke test the real native PCBA import and Chromium WebGL, with user-supplied inputs."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

from playwright.sync_api import sync_playwright


def exercise(page, args):
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('console', lambda m: print('browser', m.text[:280]) if m.type == 'error' else None)
    page.set_default_timeout(30000)
    page.goto(args.url, wait_until='domcontentloaded')
    page.wait_for_function("window.__NATIVE_DESKTOP__ && !pcbaCard.hidden && !pcbaPick.disabled")
    page.evaluate("""async () => {
        const { PCBViewer3D } = await import('/web/viewer3d.js');
        const apply = PCBViewer3D.prototype.applyViewOptions;
        PCBViewer3D.prototype.applyViewOptions = function(view) {
            window.viewer = this;
            return apply.call(this, view);
        };
    }""")
    if args.gerber:
        page.set_input_files('#fileGerber', str(args.gerber))
        page.wait_for_function("gerberStatus.textContent.includes('已导入') && !pcbaPick.disabled")
    print('board', page.locator('#gerberStatus').inner_text(),flush=True)
    page.set_input_files('#pcbaFile', str(args.step))
    page.wait_for_function("pcbaDialog.open && !pcbaPick.disabled")
    print('import',page.locator('#pcbaMetrics').inner_text(),page.locator('#pcbaStatus').inner_text(),flush=True)
    def snap(name):
        page.wait_for_timeout(400)
        page.screenshot(path=args.out / (name+'.png'))
    snap('alignment')
    page.click('#pcbaOrbit')
    page.wait_for_selector('#pcbaOrbitHost canvas')
    assert not page.is_visible('#pcbaOverlay')
    snap('assembly')
    if not args.gerber:
        page.click('#pcbaKeep')
        page.click('#pcbaEdit')
        page.wait_for_selector('#pcbaOrbitHost canvas')
        page.click('#pcbaCancel')
        assert not errors, errors
        print('PASS standalone PCBA')
        return
    page.click('#pcbaPlan')
    assert page.is_visible('#pcbaOverlay') and not page.is_visible('#pcbaOrbitHost canvas')
    if page.is_visible('#pcbaConfirm'):
        page.check('#pcbaConfirm')
    assert not page.is_disabled('#pcbaApply'), page.locator('#pcbaStatus').inner_text()
    page.click('#pcbaApply')
    page.wait_for_function('window.viewer?.pcbaAssembly?.group.visible && viewer.pcbaAssembly.parts.size > 0')
    counts = page.evaluate("""() => {
        const a = viewer.projectRef.pcba, v=viewer.pcbaAssembly;
        return [a.parts.length, v.parts.size, a.board_ids?.length || 1, a.matrix];
    }""")
    assert counts[0] == counts[1]+counts[2], counts
    print('overlay', counts,flush=True)
    restored = page.evaluate("""async () => {
        const { StateStore } = await import('/web/state.js');
        const { registrationFits } = await import('/web/pcba-fit.js');
        const s = new StateStore(), t = new StateStore();
        s.state.project = viewer.projectRef;
        t.loadProject(JSON.parse(s.serializeProject()));
        const p = t.state.project, a = p.pcba, v = viewer.pcbaAssembly;
        const shifted = Object.keys(a.matches).filter(k=>Math.abs(a.matches[k].mount_shift_mm)>1e-6);
        return { matrix:a.matrix, refs:new Set(a.parts.map(p=>p.ref).filter(Boolean)).size,
            fit:registrationFits(a,viewer.boardMeta,p), shifted:shifted.length,
            top:shifted.filter(k=>v.parts.get(k).userData.onTop).length };
    }""")
    print('reloaded', restored,flush=True)
    assert restored['matrix']==counts[3] and restored['fit'], restored
    snap('board-3d')
    if args.export:
        with page.expect_download() as download:
            page.evaluate('btnSaveProject.click()')
        download.value.save_as(args.export)
        fresh = page.context.browser.new_page(viewport=page.viewport_size)
        fresh.on('pageerror', lambda e: errors.append(str(e)))
        try:
            fresh.goto(args.url, wait_until='domcontentloaded')
            fresh.wait_for_function("window.__NATIVE_DESKTOP__ && !pcbaCard.hidden && !pcbaPick.disabled")
            fresh.set_input_files('#fileOpenProject', str(args.export))
            fresh.wait_for_function("gerberStatus.textContent.includes('工程含') && !pcbaLoaded.hidden && !pcbaPick.disabled")
            fresh.click('#pcbaEdit')
            fresh.wait_for_selector('#pcbaDialog[open]')
            before = page.locator('#pcbaMetrics').text_content()
            after = fresh.locator('#pcbaMetrics').text_content()
            assert after == before, (before,after,fresh.locator('#pcbaStatus').text_content())
            assert fresh.is_checked('#pcbaShow')
            print('PASS project JSON export and reopen',flush=True)
        finally:
            fresh.close()
    page.uncheck('#pcbaShow')
    assert not page.evaluate('viewer.pcbaAssembly.group.visible')
    page.check('#pcbaShow')
    if args.ref:
        page.fill('#pcbaSearch',args.ref)
        page.select_option('#pcbaPart', index=1)
        page.click('#pcbaLocate')
        page.wait_for_function('viewer.projectRef.pcba.selected_id')
        assert page.evaluate('viewer.pcbaAssembly.selection(viewer.projectRef.pcba.selected_id).length') >= 1
        snap('part-3d')
        point = page.evaluate("""() => {
            const a=viewer.pcbaAssembly, id=viewer.projectRef.pcba.selected_id;
            const mesh=a.parts.get(id);
            const p=mesh.geometry.boundingBox.getCenter(mesh.position.clone());
            mesh.localToWorld(p);
            p.project(viewer.camera);
            const r=viewer.renderer.domElement.getBoundingClientRect();
            window.testHits=[];
            window.addEventListener('pcba-pick', e=>window.testHits.push(e.detail.id));
            return [r.x+(1+p.x)*r.width/2,r.y+(1-p.y)*r.height/2,a.selection(id).map(m=>m.userData.id)];
        }""")
        page.mouse.click(*point[:2])
        hits=page.evaluate('window.testHits')
        assert hits and hits[-1] in point[2], (hits,point)
        print('picked',hits[-1],flush=True)
    page.click('#pcbaEdit')
    page.locator('#pcbaAdjust summary').click()
    page.fill('#pcbaX','5')
    assert page.is_disabled('#pcbaApply')
    page.click('#pcbaCancel')
    assert page.evaluate('viewer.projectRef.pcba.matrix') == counts[3]
    page.click('#pcbaEdit')
    page.click('#pcbaRemove')
    assert page.evaluate('!viewer.pcbaAssembly.group.visible && !viewer.projectRef.pcba')
    assert not errors, errors
    print('PASS native PCBA on board, 3D, visibility, adjustment guard, cancel and remove')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step',type=Path)
    parser.add_argument('--gerber',type=Path)
    parser.add_argument('--ref')
    parser.add_argument('--out',required=True,type=Path)
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument('--url',help='Existing local desktop test server')
    entry.add_argument('--exe',type=Path,help='Start a private headless instance of this Windows build')
    parser.add_argument('--export',type=Path,help='Export this geometry example to a new JSON file and reopen')
    args = parser.parse_args()
    if args.export and (args.export.exists() or not args.gerber):
        parser.error('--export requires a new path and --gerber')
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch, sync_playwright() as pw:
        server = proc = None
        if args.exe:
            with socket.socket() as listener:
                listener.bind(('127.0.0.1',0))
                port = listener.getsockname()[1]
            args.url = f'http://127.0.0.1:{port}/'
            env = dict(os.environ, LOCALAPPDATA=scratch)
            env.pop('PYTHONPATH',None)
            proc = subprocess.Popen([str(args.exe),'--headless','--port',str(port)],env=env,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        elif not args.url:
            os.environ['LOCALAPPDATA'] = scratch
            from app_desktop import start_server
            server, port, _ = start_server()
            args.url = f'http://127.0.0.1:{port}/'
        try:
            if proc:
                deadline = time.monotonic()+85
                while proc.poll() is None:
                    try:
                        with urllib.request.urlopen(args.url+'api/native-info',timeout=5):
                            break
                    except OSError:
                        if time.monotonic()>deadline:
                            raise
                        time.sleep(.3)
                else:
                    raise RuntimeError('Native EXE exited during startup')
            browser = pw.chromium.launch(channel='chrome', headless=True,
                args=['--enable-unsafe-swiftshader','--disable-background-networking'])
            page = browser.new_page(viewport={'width':1480,'height':960})
            try:
                exercise(page,args)
            except Exception:
                print('toast',page.locator('#statusToast').text_content())
                page.screenshot(path=args.out / 'failure.png')
                raise
            finally:
                browser.close()
        finally:
            if proc and proc.poll() is None:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],
                               creationflags=subprocess.CREATE_NO_WINDOW,stdout=subprocess.DEVNULL)
                proc.wait(timeout=10)
            if server:
                server.shutdown()


if __name__ == '__main__':
    main()
