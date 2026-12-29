"""Check AMGX discovery, desktop token gating and GPU job isolation.

No driver or AMGX DLL is needed unless --native is explicitly requested.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import app_desktop as app
import amgx_runtime as discovery
from electrical import amgx_backend
from electrical.cudss_backend import NoRoom
from verify_amgx_backend import emulate


def check_cpu_diagnostics():
    from adaptive import native_amg
    with TemporaryDirectory() as folder:
        root = Path(folder)
        assert app.desktop_edition(root, True) == '轻量版'
        marker = root / 'nvidia/cu12/bin/cudss64_0.dll'
        marker.parent.mkdir(parents=True)
        marker.touch()
        assert app.desktop_edition(root, True) == '完整版'
        assert app.desktop_edition(root, False) == '源码版'
    current = SimpleNamespace(solve_current=object(), solve_diagonal_short=object(), last_kernel_threads=object())
    with_block = SimpleNamespace(**vars(current), solve_border_current=object())
    profiles = [dict(threads=2, available=4, native_threads=0, raster_threads=2),
                dict(threads=1, available=4, native_threads=0, raster_threads=1)]
    for idx, profile in enumerate(profiles):
        for lib in (current, with_block):
            with patch.object(app, 'cpu_profile', return_value=profile), \
                    patch.object(native_amg, '_load_library', return_value=lib) as load:
                caps = json.loads(json.dumps(app.solver_capabilities()))
                load.assert_called_once_with()
                assert caps['amgcl'] and caps['amgcl_status'] == 'ready' and caps['large_board_cpu'] == (idx == 0)
                assert caps['block_border_cpu'] is (idx == 0 and lib is with_block)
    with patch.object(native_amg, '_load_library', return_value=SimpleNamespace(solve_current=object())):
        caps = app.solver_capabilities()
        assert caps['amgcl'] and caps['amgcl_status'] == 'legacy' and not caps['large_board_cpu']
        assert caps['block_border_cpu'] is False
    for code in (126, 127, 193, 1114):
        dependency = OSError('Windows DLL loader error')
        dependency.winerror = code
        frozen = OSError('PyInstallerImportError')
        frozen.__cause__ = dependency
        for error in (dependency, frozen):
            with patch.object(native_amg, '_load_library', side_effect=error), patch.object(app.Path, 'is_file') as exists:
                exists.return_value = False
                assert app._amgcl_status() == ('openmp_missing' if code == 126 else 'load_failed')
                exists.return_value = True
                assert app._amgcl_status() == 'load_failed'
    with patch.object(native_amg, '_load_library', side_effect=OSError('no library')):
        assert app._amgcl_status() == 'missing'
        assert app.solver_capabilities()['block_border_cpu'] is False


def check_webview():
    url = 'http://127.0.0.1:4567/'
    sample = dict(native=True, layer='L4', peak_C=36.5, webgl2=False, edge_version='135.0')
    for renderer, origin, data, valid in (
            ('edgechromium', url, sample, True),
            ('mshtml', url, sample, False),
            ('edgechromium', 'http://localhost:4567/', sample, False),
            ('edgechromium', url, dict(sample, native=False), False),
            ('edgechromium', url, dict(sample, layer='L1'), False),
            ('edgechromium', url, dict(sample, peak_C=float('nan')), False)):
        gui = Mock(settings={})
        gui.start.side_effect = lambda check, **kwargs: check()
        window = gui.create_window.return_value
        window.gui.renderer = renderer
        window.events.loaded.wait.return_value = True
        window.get_current_url.return_value = origin
        window.evaluate_js.return_value = data
        report = app._check_webview_window(gui, url)
        assert (report['status'] == 'passed') == valid, report
        assert report['renderer'] == renderer and gui.start.call_args.kwargs['gui'] == 'edgechromium'
        window.destroy.assert_called_once()
        if origin != url or renderer != 'edgechromium':
            window.evaluate_js.assert_not_called()

    with TemporaryDirectory() as root, patch.object(app, 'sys', SimpleNamespace(platform='win32')), \
            patch.object(app.multiprocessing, 'get_context') as get_context, \
            patch.object(app.webbrowser, 'open') as browser:
        ctx = get_context.return_value
        ctx.Pipe.return_value = (Mock(), Mock())
        child = ctx.Process.return_value
        child.is_alive.side_effect = [True, False]
        report = Path(root) / 'webview.json'
        assert app._webview_check(report, timeout=.01) == 1
        assert json.loads(report.read_bytes())['status'] == 'timeout'
        child.kill.assert_called_once()
        child.close.assert_called_once()
        browser.assert_not_called()


def check_probe():
    with patch.dict(os.environ, PCB_THERMAL_AMGX_ROOT=''), patch.object(discovery, '_isolated_probe') as probe:
        assert discovery.RuntimeCheck().check() == dict(amgx=False, amgx_status='unconfigured')
        probe.assert_not_called()
    with patch.dict(os.environ, PCB_THERMAL_AMGX_ROOT='relative', PCB_THERMAL_DISABLE_GPU='1'):
        assert discovery.RuntimeCheck().check()['amgx_status'] == 'disabled'
        # A real spawn must reject even an accessible-looking relative path.
        assert discovery._isolated_probe() == 'invalid_runtime'
    with patch.object(discovery, 'initial_status', return_value='pending'), \
            patch.object(discovery, '_isolated_probe', return_value='ready') as probe:
        check = discovery.RuntimeCheck()
        with ThreadPoolExecutor(6) as pool:
            assert all(row['amgx'] for row in pool.map(lambda _: check.check(), range(12)))
        probe.assert_called_once()
    for code, expected in ((0, 'ready'), (10, 'invalid_runtime'), (11, 'no_memory'),
                           (12, 'failed'), (-9, 'failed'), (None, 'timeout')):
        with patch.object(discovery.multiprocessing, 'get_context') as ctx:
            worker = ctx.return_value.Process.return_value
            worker.exitcode = code
            worker.is_alive.side_effect = [code is None, False, False]
            assert discovery._isolated_probe(.01) == expected
            assert worker.terminate.called == (code is None)
            worker.close.assert_called_once()
    with emulate():
        discovery._self_test()
    for failure, code in ((NoRoom('not enough VRAM'), 11), (RuntimeError('ABI mismatch'), 12)):
        with patch.object(amgx_backend, 'libraries', return_value=[]), \
                patch.object(discovery, '_self_test', side_effect=failure):
            try:
                discovery._probe_child()
            except SystemExit as exc:
                assert exc.code == code
            else:
                raise AssertionError('incompatible runtime accepted')


def check_worker():
    with patch.dict(os.environ, PCB_THERMAL_AMGX_ROOT='explicit'):
        for backend, ready, amgx, fail, retire in (
                ('gpu', False, True, False, False), ('gpu', True, True, False, True),
                ('gpu', True, False, True, True), ('auto', False, False, False, True),
                ('cpu', True, False, False, False)):
            runtime = app._SolverRuntime()
            runtime._loaded = True
            import progress
            runtime._progress = progress
            seen = []

            def run(data, preview):
                seen.append(data['electrical'])
                if fail:
                    raise ValueError('expected error')
                return {}

            runtime._engine = SimpleNamespace(run=run)
            cfg = dict(transient_backend=backend, quadtree_amgx=amgx, quadtree_gpu=backend == 'gpu',
                       quadtree_gpu_extended=backend == 'gpu', amgx_ready=True)
            body = json.dumps(dict(electrical=cfg)).encode()
            pipe, resume = Mock(), Mock()
            pipe.recv.side_effect = [('test', 'run', body, ready), EOFError()]
            with patch.object(app, '_SolverRuntime', return_value=runtime):
                app._solver_child(pipe, resume)
            status = pipe.send.call_args.args[0][0]
            assert status == ('retire_' if retire else '') + ('error' if fail else 'result'), status
            assert pipe.recv.call_count == (1 if retire else 2)
            if amgx and not ready:
                assert seen[0]['transient_backend'] == 'cpu' and 'quadtree_gpu' not in seen[0]
            else:
                assert seen == [cfg]


def check_http():
    with patch.object(discovery, 'initial_status', return_value='pending'), \
            patch.object(discovery, '_isolated_probe', return_value='ready') as probe:
        server, port, runtime = app.start_server()
        base = f'http://127.0.0.1:{port}/api/'
        try:
            with urlopen(base + 'native-info', timeout=30) as res:
                info = json.load(res)
            assert not info['capabilities']['amgx'] and info['capabilities']['amgx_status'] == 'pending'
            for headers in ({}, {'X-Desktop-Token': 'wrong'},
                            {'X-Desktop-Token': info['token'], 'Origin': 'https://untrusted.invalid'}):
                try:
                    urlopen(Request(base + 'amgx-status', headers=headers), timeout=5)
                except HTTPError as exc:
                    assert exc.code == 403
                    exc.close()
                else:
                    raise AssertionError('unauthorized probe')
            headers = {'X-Desktop-Token': info['token']}
            req = Request(base + 'amgx-status', headers=headers)
            with runtime.serial, urlopen(req, timeout=5) as res:
                assert json.load(res)['amgx_status'] == 'busy'
            probe.assert_not_called()
            for _ in range(2):
                with urlopen(req, timeout=5) as res:
                    assert json.load(res) == dict(amgx=True, amgx_status='ready')
            probe.assert_called_once()
            with urlopen(base + 'native-info', timeout=5) as res:
                assert json.load(res)['capabilities']['amgx'] is True
            with patch.dict(os.environ, PCB_THERMAL_AMGX_ROOT='explicit'):
                # Start a clean worker inheriting the environment for an invalid
                # GPU job. It must retire even on error, the next CPU run works.
                with runtime.state:
                    runtime._discard()
                try:
                    runtime.dispatch('run', b'{"electrical":{"transient_backend":"gpu"}}')
                except ValueError:
                    pass
                assert runtime.worker is None
                runtime.dispatch('_backend', b'')
                assert runtime.worker.is_alive()
        finally:
            server.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    check_cpu_diagnostics()
    check_webview()
    check_probe()
    check_worker()
    check_http()
    print('PASS desktop discovery, emulated FP64 update, auth, timeout, job isolation and recovery')
    if args.native:
        status = discovery.RuntimeCheck().check()
        if not status['amgx']:
            raise SystemExit('Native AMGX check failed: ' + status['amgx_status'])
        print('PASS native AMGX FP64 in a clean Windows x64 worker')
