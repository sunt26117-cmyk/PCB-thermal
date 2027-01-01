"""Launch a Windows build and make a real native request on loopback."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

# Small board checks the API. The 102,400-row run below exercises the large-matrix path.
PAYLOAD = dict(width=12., height=8., cu=[35, 35], thick=1.6, cell=.5,
               top=12., bottom=10., side=8., ambient=25., plate=25.,
               kz=.3, kxy=.35, rho=1850., cp=1100., kcu=398., gaps=[], vias=[],
               sources=[['Q1', 1, 6., 4., 3., 3., 1.]], probes=[['P1', 1, 6., 4., 1., 1.]],
               pads=[], heatsinkBlocks=[], packages={}, files=[], mode='load',
               runMode='steady', heat=1., cool=0., steps=4)


def gpu_payload():
    # 102,400 regular-grid unknowns exercise the supported cuDSS size range.
    return dict(PAYLOAD, width=40., height=40., cell=.25, cu=[35] * 4,
                runMode='pulse', heat=.008, fields=False, sources=[],
                electrical=dict(enabled=True, action='coupled', current_A=2., pixel_mm=.2,
                                cell_mm=.25, maps=False, thermal_mode='board',
                                transient_backend='gpu', rise_limit_K=15.,
                                rects=[dict(layer=1, x_mm=20., y_mm=16., w_mm=40., h_mm=2.)],
                                ports=[dict(layer=1, x_mm=x, y_mm=16., w_mm=.2, h_mm=2.)
                                       for x in (.1, 39.9)]))


def solve(base, headers, action, payload, timeout):
    body = payload if action == 'archive' else json.dumps(payload).encode()
    req = urllib.request.Request(base + '/api/solve/' + action, body, headers)
    try:
        reply = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(4096).decode('utf-8', errors='replace')
        raise RuntimeError(f'{action} returned HTTP {exc.code} {detail}') from exc
    with reply as response:
        frame = response.read()
        if response.headers.get('Content-Encoding') == 'gzip':
            frame = gzip.decompress(frame)
    length, = struct.unpack_from('<I', frame)
    return json.loads(frame[4:4 + length]), len(frame) > 4 + length


def bldc_si(base, headers):
    # Use the EXE importer and its bundled solver, with no host numerical packages.
    board = Path(__file__).resolve().parents[1] / 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    payload, _ = solve(base, headers, 'archive', board.read_bytes(), 90)
    payload.update(cu=[70, 35, 35, 70], gaps=[.1968, .9964, .1968], thick=1.6, plate=20)
    payload['signal_integrity'] = dict(
        action='loop', reference='GND', assume_closure=True, mesh_mm=1., contact_mm=.35,
        source=dict(net='W', start='P7_1', end='Q6_4', return_start='R2_1', return_end='P4_2'),
        victim=dict(net='W_AD', start='U8_7', end='P8_1', return_start='C33_1', return_end='U8_4'))
    result, _ = solve(base, headers, 'run', payload, 240)
    loop = result['signal_integrity']
    study = loop['closure_sensitivity']
    values = [case['mutual_nH'] for case in study['cases']]
    assert len(values) == 9 and all(v is not None and v > 0 for v in values) and not study['sign_change']
    assert abs(loop['mutual_nH'] - .02432029231) < 1e-6
    assert min(values) < loop['mutual_nH'] < max(values)
    print('BLDC W -> W_AD (nH)', loop['mutual_nH'], 'range', min(values), max(values), flush=True)

    # Exercise the packaged console and Windows Job Object via the real server.
    payload['signal_integrity'] = dict(
        action='board_transient', engine='ngspice', periodic=False, confirmed=True,
        reference='GND', er=4.2, pitch_mm=.16, mesh_mm=1., contact_mm=.35, temperature_C=55.,
        closure_mm=1., frequency_kHz=20., duration_ns=50000., step_ns=.75,
        sources=[dict(name='W', port=dict(start='P7_1', end='Q6_4', ref_start='P4_2', ref_end='R2_1'),
                      swing_V=12., current_A=.08, phase_deg=0., delay_ns=3., duty_pct=50.,
                      rise_ns=15., fall_ns=22., current_rise_ns=19., current_fall_ns=27.)],
        receivers=[dict(name='H_A', port=dict(start='P1_1', end='P5_1', ref_start='C11_1', ref_end='C6_1'),
                        receiver_ohm=200., input_pF=10., limit_mV=20., sample_ns=22.,
                        series=dict(kind='R', ref='R3', pad='R3_1', other_pad='R3_2', other_net='$1N3189',
                                    value_ohm=100.),
                        component=dict(kind='C', ref='C6', pad='C6_2', ground_pad='C6_1', value_pF=1000.,
                                       side='source'))])
    si = solve(base, headers, 'run', payload, 300)[0]['signal_integrity']
    assert not si['omitted'] and si['waveform']['engine'] == 'ngspice'
    rx = si['waveform']['receivers'][0]
    reference = si['baseline']['receivers'][0]['peak_abs_mV']
    assert math.isclose(rx['peak_abs_mV'], .01613884, rel_tol=.01)
    assert math.isclose(reference, .19230578, rel_tol=.01) and rx['spectrum']['available']
    print('Bundled ngspice BLDC W -> H_A filtered / baseline (mV)', rx['peak_abs_mV'], reference, flush=True)


def large_cpu_payload(archive):
    # Public 100 mm BLDC fixture. Retain the full VIN path and automatic
    # stepping, with no GPU, external accelerator or customer files. Omit
    # fast_pulse_cpu like a restored job relying on the automatic CPU route.
    ports = [dict(name=name, layer=1, x_mm=x, y_mm=y, w_mm=.8, h_mm=.8)
             for name, x, y in [('VIN_A', 37.49, 31.60), ('VIN_B', 33.22, 87.06)]]
    data = dict(PAYLOAD, width=100., height=100., cu=[35]*4, cell=1.8, layers=4,
                runMode='pulse', heat=2., cool=0., steps=4, fields=True, probes=[], sources=[],
                rasterMM=.15, environment=dict(mode='bare'), nonlinear=dict(enabled=False),
                snapshotStep=.2, snapshotMaxFrames=120, copperOnly=False)
    data.update(archive)
    data['electrical'] = dict(enabled=True, action='coupled', thermal_mode='smart',
                              current_A=8., pixel_mm=.15, cell_mm=2., ports=ports, maps=True,
                              alpha_per_K=.00393, transient_backend='cpu',
                              large_board_cpu=True, auto_time_step=True,
                              adaptive_mesh=dict(solver='auto', max_level=1, max_extra_level=2))
    return data


def dense_cpu_payload(archive):
    """Public test above both legacy limits, including a fractional raster ratio."""
    data = large_cpu_payload(archive)
    data['cell'] = 1.5  # 0.375 mm nominal base cell over 0.15 mm copper pixels
    data['electrical']['adaptive_mesh'].update(max_level=2, halo=2, source_edge_detail=True)
    for i in range(1, 7):
        name = f'Q{i}'
        part = data['parts'][name]
        data['sources'].append([name, 1, part['x'], part['y'], 4.5, 4., 1.])
        data['probes'].append(['P_'+name, 1, part['x'], part['y'], 1., 1.])
    return data


def large_cpu(base, headers, info, destination, *, dense=False):
    board = Path(__file__).resolve().parents[1] / 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
    caps = info['capabilities']
    if caps.get('large_board_cpu') is not True:
        raise RuntimeError('No multi-threaded native CPU team available')
    if caps.get('block_border_cpu') is not True:
        raise RuntimeError('Frozen launcher did not detect the AMGCL solve_border_current entry point')
    archive, _ = solve(base, headers, 'archive', board.read_bytes(), 90)
    payload = dense_cpu_payload(archive) if dense else large_cpu_payload(archive)
    requested = payload['electrical']
    assert 'fast_pulse_cpu' not in requested and requested['adaptive_mesh']['solver'] == 'auto'
    start = time.monotonic()
    result, fields = solve(base, headers, 'run', payload, 1800)
    elapsed = time.monotonic()-start
    electrical = result['electrical']
    log = result['nonlinear_log']['transient']
    stats = log.get('native_amg') or {}
    acceleration = log['acceleration']
    mesh = electrical['adaptive_mesh']
    summary = dict(case='BLDC 100 mm VIN 8 A', heat_s=payload['heat'], wall_s=elapsed,
                   large_board_cpu=caps['large_board_cpu'], block_border_cpu=caps['block_border_cpu'],
                   request=dict(solver=requested['adaptive_mesh']['solver'], step_auto=requested['auto_time_step'],
                                backend=requested['transient_backend'], grid=requested['thermal_mode'],
                                fast_pulse_cpu_present='fast_pulse_cpu' in requested),
                   selection={k: mesh.get(k) for k in ('solver', 'auto_reason', 'budget_fallback',
                                                        'auto_cpu_skip', 'auto_cpu_limit')},
                   native_amg=stats, acceleration=acceleration, clock=log['auto_time_step'],
                   resolved=electrical['resolved'], steps=electrical['substeps_accepted'],
                   peak_C=electrical['board_peak_C'], drop_mV=electrical['max_drop_mV'],
                   copper_W=electrical['copper_W'], projected_W=electrical['projected_W'],
                   max_step_balance_W=log['max_balance_W'], field_output=fields)
    if dense:
        summary.update(case='BLDC 100 mm VIN 8 A, six 1 W loads', cell_mm=payload['cell'],
                       pixel_mm=requested['pixel_mm'], source_edge_detail=mesh.get('source_edge_detail'),
                       requested_mesh=requested['adaptive_mesh'])
    destination.write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    assert fields and summary['resolved'] and summary['steps'] > 1 and math.isfinite(summary['peak_C'])
    assert abs(summary['projected_W']-summary['copper_W']) <= 1.e-10 and abs(summary['max_step_balance_W']) <= 1.e-6
    assert stats.get('large_board') and stats['rows'] >= 650000 and not stats.get('fallback')
    assert mesh.get('solver') == 'cg' and (mesh.get('auto_reason') == 'large_pulse_amgcl'
                                          or mesh.get('budget_fallback') == 'cg')
    assert stats['min_observed_threads'] >= 2 and stats['team_source'] == 'preconditioner'
    assert stats['team_samples'] == stats['steady_team_samples'] + stats['main_team_samples']
    assert stats['main_team_samples'] > 0 and stats['main_min_observed_threads'] >= 2
    assert stats['calls'] > stats['steady_calls'] and not stats.get('memory_pauses')
    assert acceleration['actual'] == 'cpu' and not acceleration['gpu_calls']
    if dense:
        detail = summary['source_edge_detail']
        assert detail['active'] and detail['method'] == 'overlap' and detail['promoted_cells'] > 0
        assert stats['rows'] > 700000 and stats['nnz'] > 6000000
        assert stats['steady_team_samples'] == stats['steady_calls'] > 0
        assert stats['steady_min_observed_threads'] >= 2
        main = stats['calls'] + stats.get('short_calls', 0) + stats.get('diagonal_calls', 0) - stats['steady_calls']
        assert stats['main_team_samples'] == main and summary['peak_C'] > payload['ambient']
        assert abs(summary['projected_W']-summary['copper_W']) <= 1.e-12


def shared_contour_probe(base, headers):
    """Feed both versions of the two-rail Gerber fixture through the packaged API."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solver'))
    try:
        from verify_shared_contour_physics import _project, RESISTANCE, CURRENTS
    finally:
        sys.path.pop(0)
    for mode in ('dc', 'coupled'):
        peaks = []
        for enabled in (False, True):
            result, _ = solve(base, headers, 'run', _project(enabled, mode), 40)
            mesh, dc = result['mixed_mesh'], result['electrical']
            geo = mesh['geometry']
            assert mesh['active'] and geo.get('shared_fits', 0) == int(enabled)
            assert not enabled or geo['shared_integrated'] > 0
            assert len(dc['networks']) == len(CURRENTS)
            assert abs(dc['copper_W'] - RESISTANCE * sum(i*i for i in CURRENTS)) < 1.e-9
            for rail, amps in zip(dc['networks'], CURRENTS):
                assert math.isclose(rail['drop_mV'], amps * 1000 * RESISTANCE, rel_tol=1.e-9)
            if mode == 'coupled':
                assert dc['resolved'] and abs(result['balance']) < 1.e-8
                peaks.append(result['peak_ref_C'])
            print('shared contours', enabled, mode, 'arcs', geo.get('shared_integrated', 0),
                  'copper W', dc['copper_W'], 'mV', [n['drop_mV'] for n in dc['networks']],
                  'peak C', result.get('peak_ref_C'))
        if mode == 'coupled':
            assert len(peaks) == 2 and abs(peaks[0] - peaks[1]) < .01, peaks


def run(exe, gpu_test=None, cuda_root=None, check_si=False, cpu_report=None, dense_report=None,
        check_contours=False):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    env = os.environ.copy()
    if gpu_test:
        env.pop('PCB_THERMAL_DISABLE_GPU', None)
        env.pop('PCB_THERMAL_CUDA_ROOT', None)
    if gpu_test == 'hidden':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    if cuda_root is not None:
        env['PCB_THERMAL_CUDA_ROOT'] = str(cuda_root)
    proc = subprocess.Popen([str(exe), '--headless', '--port', str(port)], env=env)
    base = f'http://127.0.0.1:{port}'
    try:
        deadline = time.monotonic() + 85
        while True:
            try:
                with urllib.request.urlopen(base + '/api/native-info', timeout=8) as response:
                    info = json.load(response)
                break
            except (OSError, TimeoutError) as exc:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Windows EXE did not start the native solver') from exc
                time.sleep(.5)
        assert info['native'] and 'Intel MKL Pardiso' in info['backend'], info['backend']
        headers = {'X-Desktop-Token': info['token'], 'X-Requested-With': 'BLDC-Thermal-Desktop',
                   'Content-Type': 'application/json'}
        for action in ('preview', 'run'):
            result, has_fields = solve(base, headers, action, PAYLOAD, 30)
            assert result['w'] == 12. and result['layers'] == 2
            if action == 'run':
                assert result['steady'][0][0] > 0 and has_fields
        req = urllib.request.Request(base + '/api/runtime-status', headers=headers)
        with urllib.request.urlopen(req, timeout=15) as response:
            status = json.load(response)
        assert status['solver']['current'] > 0 and status['launcher']['current'] > 0
        print(f'Windows EXE solved the small board. Available backend: {info["backend"]}. Process memory is available.')
        if check_si:
            bldc_si(base, headers)
        if check_contours:
            shared_contour_probe(base, headers)
        if cpu_report:
            large_cpu(base, headers, info, cpu_report)
        if dense_report:
            large_cpu(base, headers, info, dense_report, dense=True)
        if gpu_test:
            result, _ = solve(base, headers, 'run', gpu_payload(), 180)
            electrical = result['electrical']
            acceleration = result['nonlinear_log']['transient']['acceleration']
            assert electrical['resolved'] and 'cleanup_error' not in acceleration, acceleration
            if gpu_test == 'available':
                assert acceleration['gpu_calls'] > 0 and acceleration['actual'] in ('gpu', 'mixed'), acceleration
                assert 'fallback' not in acceleration, acceleration
            else:
                assert acceleration['actual'] == 'cpu' and acceleration['gpu_calls'] == 0, acceleration
                reason = 'CUDA_VISIBLE_DEVICES' if gpu_test == 'hidden' else 'cuDSS runtime not installed'
                assert reason in acceleration.get('fallback', ''), acceleration
                if gpu_test == 'hidden':
                    assert info['capabilities']['cudss'] is False
                    assert acceleration['cpu_calls'] > 0
                    cpu = gpu_payload()
                    cpu['electrical']['transient_backend'] = 'cpu'
                    reference, _ = solve(base, headers, 'run', cpu, 180)
                    assert reference['electrical']['resolved']
                    for key in ('board_peak_C', 'max_drop_mV', 'copper_W', 'projected_W'):
                        a, b = electrical[key], reference['electrical'][key]
                        assert math.isfinite(a) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (key, a, b)
                    print('No-visible-device fallback matches CPU temperature, voltage and power.')
            print(json.dumps(acceleration, ensure_ascii=False, sort_keys=True))
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        proc.wait(timeout=15)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('EXE verification requires Python assertions enabled')
    # A redirected Windows stdout may be cp1252 even when native-info is
    # UTF-8. Do not turn a successful solve into a log encoding failure.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    parser.add_argument('--bldc-si', action='store_true', help='Run the repository BLDC mutual-inductance case')
    parser.add_argument('--shared-contours', action='store_true',
                        help='Check cross-layer arc matching with the desktop Python test dependencies')
    parser.add_argument('--large-cpu', type=Path, metavar='REPORT', help='Check bundled multicore on a 2 s BLDC pulse')
    parser.add_argument('--dense-cpu', type=Path, metavar='REPORT',
                        help='Check auto CPU and source edges beyond the old row and nonzero limits')
    parser.add_argument('--gpu', choices=('available', 'missing', 'hidden'))
    parser.add_argument('--cuda-root', type=Path, help='External runtime to use with --gpu available')
    args = parser.parse_args()
    if args.cuda_root is not None and args.gpu != 'available':
        parser.error('--cuda-root requires --gpu available')
    root = args.cuda_root.resolve(strict=True) if args.cuda_root is not None else None
    run(args.exe.resolve(strict=True), args.gpu, root, args.bldc_si, args.large_cpu, args.dense_cpu,
        args.shared_contours)
