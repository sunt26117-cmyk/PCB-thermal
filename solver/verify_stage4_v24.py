"""Real BLDC acceptance. Each case has a fresh RSS high-water mark and deadline."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

BOARD = Path(__file__).resolve().parents[1] / 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'
MOS = tuple(f'Q{i}' for i in range(1, 7))


def ports(net):
    xy = {'VIN': [(37.49, 31.60), (33.22, 87.06)], 'U': [(26.91, 29.06), (16.69, 31.20)]}
    return [dict(name=net+suffix, layer=1, x_mm=x, y_mm=y, w_mm=.8, h_mm=.8)
            for suffix, (x, y) in zip(('_A', '_B'), xy[net])]


def check_preconditioner():
    import numpy as np
    import scipy.sparse as sp
    from adaptive.boundaries import FrozenFactor
    from adaptive.coupled import JacobiCG
    from pcbthermal import memory

    a = sp.diags([-1., 2.1, -1.], [-1, 0, 1], shape=(512, 512), format='csr')
    b = np.linspace(0., 1., 512)
    factor = FrozenFactor(SimpleNamespace(iterative=True), None)
    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})):
        factor._setup_amg(a)
    assert factor.cg_info['fallback'] == 'budget' and factor.preconditioner is None
    x = factor.solve(a, b, None)
    assert np.linalg.norm(a@x-b) < 1e-9
    factor.close()
    try:
        import pyamg
    except ModuleNotFoundError as exc:
        if exc.name != 'pyamg':
            raise
        return
    factor._setup_amg(a)
    cached = factor.preconditioner
    assert cached is not None, factor.cg_info
    for matrix in (a, a + .2*sp.eye(len(b))):
        x = factor.solve(matrix, b, None, initial=x)
        assert factor.preconditioner is cached and np.linalg.norm(matrix@x-b) < 1e-9
        np.testing.assert_allclose(x, JacobiCG(matrix).solve(b), atol=1e-8, rtol=0)
    factor.close()
    assert factor.preconditioner is None


def electrical(d, problem, artwork):
    import engine
    from electrical.dc import Circuit
    from electrical.topology import Topology
    topo = Topology(problem, artwork, dict(pixel_mm=.1))
    reports = {}
    for net, ref in [('VIN', 2.6769), ('U', 1.0766)]:
        cfg = dict(pixel_mm=.1, cell_mm=1., ports=ports(net), alpha_per_K=0.)
        r = Circuit(topo, cfg).report(10., 20., False)
        assert abs(r['effective_mOhm']-ref) < .05
        assert abs(r['kcl_error_A']) < 1e-7 and abs(r['power_error_W']) < 1e-8
        if net == 'U':
            assert any('2 处' in w and 'subpixel_gap' in w for w in r['topology_warnings'])
        reports[net] = {k: r.get(k) for k in ('effective_mOhm', 'kcl_error_A', 'power_error_W', 'topology_warnings')}
    del topo
    d['electrical'] = dict(enabled=True, action='ampacity', current_A=10., pixel_mm=.1, cell_mm=1.,
                           ports=ports('VIN'), maps=False, alpha_per_K=.00393, rise_limit_K=15.,
                           search=dict(max_A=40., tolerance_A=1., max_trials=10))
    a = engine.run(d)['electrical']['ampacity']
    lo, hi = a['lower_A'], a['upper_A']
    assert a['status'] == 'bracketed' and lo == a['allowable_A'] and 0 < hi-lo <= 1
    trials = {t['current_A']: t for t in a['trials'] if t['resolved']}
    assert not trials[lo]['exceeded'] and trials[hi]['exceeded']
    assert a['first_exceeded']['constraint'] == 'temperature' and trials[lo]['peak_C'] <= 40 < trials[hi]['peak_C']
    return dict(reports, bracket_A=[lo, hi], first=a['first_exceeded'])


def windows(d, fine, single):
    import submodel
    names = ['Q3'] if single else list(MOS)
    d['submodel'] = dict(enabled=True, multi_window=not single, adaptive=False, max_margin_trials=1,
                         seam_tol_K=1., flux_tol_pct=5.)
    first = submodel.run_submodel(d, margin_mm=4., fine_cell_mm=fine, target_names=names, bidirectional_power=False)
    rows = [first, *first.pop('_additional_windows', [])]
    result = {}
    for row in rows:
        name, = row['source_pad_steady_rise_K']
        q, energy = row['quality'], row['energy']['steady']
        seam, cut = q['seam_max_K'], q['cut_pct_of_steady_power']
        assert math.isclose(energy['input_W'], 1.) and abs(energy['error_W']) < 1e-6
        assert math.isfinite(seam) and seam >= 0 and 0 <= cut < 5
        if seam > 1:
            assert q['rating'] == 'review' and 'seam_temperature' in q['reasons']
        result[name] = dict(seam_K=seam, cut_pct=cut, error_W=energy['error_W'], rating=q['rating'],
                            rise_K=row['probe_steady_rise_K']['P_'+name])
    assert len(rows) == len(names) and set(result) == set(names)
    return result


def case(kind, cell):
    import engine
    import verify_gerber
    from pcbthermal import memory
    pixel = .15 if kind in ('adaptive', 'regular') else (.05 if kind == 'fvm' and cell == .5 else .1)
    d, problem, artwork, _ = verify_gerber.fixture(BOARD.read_bytes(), pixel)
    assert problem.board.layers == 4 and len(problem.vias) == 307 and d['pth']
    assert all(math.isclose(v, .1, abs_tol=1e-6) for v in (problem.board.width, problem.board.height))
    d.update(width=100., height=100., layers=4, cell=cell, runMode='steady', heat=1., cool=0.,
             steps=2, mode='load', fields=False)
    if kind == 'electrical':
        check_preconditioner()
        return electrical(d, problem, artwork)
    if kind in ('adaptive', 'regular'):
        d['electrical'] = dict(enabled=True, action='coupled', current_A=10., pixel_mm=pixel, cell_mm=2.,
                               ports=ports('VIN'), maps=False, alpha_per_K=.00393,
                               adaptive_mesh=dict(enabled=kind == 'adaptive', max_level=1, max_extra_level=2))
        from adaptive.boundaries import FrozenFactor
        start = time.monotonic()
        solve = FrozenFactor.solve

        def timed(factor, *args, **kwargs):
            result = solve(factor, *args, **kwargs)
            print(f'{kind}: {time.monotonic()-start:.1f}s, CG iterations {factor.cg_iterations}',
                  file=sys.stderr, flush=True)
            return result

        print('fixture ready; solving', kind, file=sys.stderr, flush=True)
        with patch.object(FrozenFactor, 'solve', timed):
            r = engine.run(d)
        e = r['electrical']
        assert e['resolved'] and e['thermal_mesh'] == ('quadtree' if kind == 'adaptive' else 'board')
        meta = e.get('adaptive_mesh', {})
        if kind == 'adaptive':
            assert 0 < meta['dof_ratio'] < 1
        return dict(peak_C=e['peak_C'], drop_mV=e['drop_mV'], ratio=meta.get('dof_ratio'),
                    solver=meta.get('solver'), cg=r.get('cg_preconditioner'), iterations=r.get('cg_iterations'))
    for name in MOS:
        part = d['parts'][name]
        d['sources'].append([name, 1, part['x'], part['y'], 4.5, 4., 1.])
        d['probes'].append(['P_'+name, 1, part['x'], part['y'], 1., 1.])
    if kind == 'fvm':
        if cell == 2:
            with patch.object(memory, 'available_bytes', return_value=2*1024**3):
                try:
                    engine.check_budget(problem, dict(d, cell=.25), 7, 400, 400)
                except ValueError as exc:
                    assert '1120000' in str(exc) and '超出预算' in str(exc)
                else:
                    raise AssertionError('0.25 mm should exceed constrained budget')
        r = engine.run(d)
        assert r['nodes'] == 7*round(100/cell)**2 and abs(r['balance']) < 1e-6 and r['power_W'] == [6.]
        probes = [25+v for v in r['steady'][0]]
        assert len(probes) == 6 and all(75 < v < 100 for v in probes)
        return dict(probes=probes, balance=r['balance'], nodes=r['nodes'], estimate=r['estimated_bytes'])
    d.update(cell=1. if kind == 'q3' else 2., rasterMM=.1)
    return windows(d, cell, kind == 'q3')


def child(kind, cell):
    from pcbthermal import memory
    start = time.monotonic()
    try:
        result = case(kind, cell)
    except ValueError as exc:
        if not (str(exc).startswith('预计 ') and '超出预算' in str(exc) or
                str(exc).endswith(('超出桌面内存预算', '超出内存预算'))):
            raise
        print('UNVERIFIED', exc)
        return 2
    print('RESULT', json.dumps(dict(result, peak_bytes=memory.peak_rss_bytes(), seconds=time.monotonic()-start),
                               ensure_ascii=False, allow_nan=False))
    return 0


def main(full):
    cases = [('fvm', 2), ('fvm', 1), ('electrical', 1), ('window', .5)]
    if full:
        cases += [('regular', 2), ('adaptive', 2), ('fvm', .5), ('window', .25), ('window', .125), ('q3', .125)]
    results = {}
    for kind, cell in cases:
        print('V24', kind, cell, flush=True)
        cmd = [sys.executable, '-B', '-X', 'utf8', __file__, '--child', kind, str(cell)]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, encoding='utf8', timeout=360)
        except subprocess.TimeoutExpired as exc:
            print('UNVERIFIED timeout', exc.stdout, flush=True)
            continue
        print(proc.stdout, flush=True)
        if proc.returncode == 2 and 'UNVERIFIED' in proc.stdout:
            continue
        proc.check_returncode()
        result = results[kind, cell] = json.loads(proc.stdout.rsplit('RESULT ', 1)[1])
        if kind in ('fvm', 'window') and (kind, 2*cell) in results:
            previous = results[kind, 2*cell]
            if kind == 'fvm':
                delta = max(abs(a-b) for a, b in zip(previous['probes'], result['probes']))
            else:
                delta = max(abs(previous[q]['rise_K']-result[q]['rise_K']) for q in MOS)
            print('adjacent probe delta K', delta, flush=True)
            assert delta <= 4
        if kind == 'adaptive' and ('regular', 2) in results:
            coarse = results['regular', 2]
            assert abs(result['peak_C']-coarse['peak_C']) < 4
            assert math.isclose(result['drop_mV'], coarse['drop_mV'], rel_tol=.02)
    if len(results) != len(cases):
        print('UNVERIFIED', set(cases)-results.keys())
        return 2
    print('V24 regression PASS', 'full' if full else 'smoke')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--child', nargs=2)
    args = parser.parse_args()
    sys.exit(child(args.child[0], float(args.child[1])) if args.child else main(args.full))
