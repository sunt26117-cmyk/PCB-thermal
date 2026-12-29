"""Real BLDC acceptance. Each case has a fresh RSS high-water mark and deadline."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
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
    assert 19 < lo < hi < 21, (lo, hi)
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


def seam_study(d, kind, margin):
    import submodel
    auto = kind == 'expand'
    names = list(MOS) if auto else ['Q3']
    d.update(cell=2., submodel=dict(window_strategy='adaptive' if auto else 'fixed',
                                   multi_window=auto, max_margin_trials=2))
    first = submodel.run_submodel(d, margin_mm=margin, fine_cell_mm=.5 if auto else .125,
                                  target_names=names, bidirectional_power=False)
    trials = first['margin_trials']
    for trial in trials:
        if trial['skipped']:
            continue
        groups = trial['sources']
        assert sorted(q for group in groups for q in group) == names, groups
        for group, power, error, quality in zip(groups, trial['input_W'], trial['error_W'],
                                                 trial['quality'], strict=True):
            assert math.isclose(power, len(group)) and abs(error) < 1e-6
            assert 0 <= quality['cut_pct_of_steady_power'] < 5
            seam = quality['seam_max_K']
            assert math.isfinite(seam) and seam >= 0
            assert set(quality['reasons']) <= {'seam_temperature'}
            if seam > 1:
                assert quality['rating'] == 'review' and 'seam_temperature' in quality['reasons']
        trial['worst_K'] = max(q['seam_max_K'] for q in trial['quality'])
    if auto:
        assert len(trials) == 2 and not trials[-1]['skipped']
    return dict(trials=trials, stop=first['stop_reason'], probes=first['probe_steady_rise_K'])


def case(kind, cell, require_amg=False):
    import engine
    import verify_gerber
    from pcbthermal import memory
    if kind == 'reference':
        from verify_accuracy_reference import run
        return run()
    pixel = .15 if kind in ('adaptive', 'regular') else (.05 if kind == 'fvm' else .1)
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
        if require_amg and kind == 'adaptive':
            d['electrical']['adaptive_mesh']['solver'] = 'cg'
        from adaptive.boundaries import FrozenFactor
        start = time.monotonic()
        solve = FrozenFactor.solve
        setup = FrozenFactor._setup_amg

        def checked_setup(factor, matrix):
            setup(factor, matrix)
            if require_amg and factor.cg_info.get('fallback') == 'budget':
                raise memory.MemoryGuardError(f"AMG setup refused: {factor.cg_info['budget']}")
            if require_amg and factor.preconditioner is None:
                raise RuntimeError(f'AMG unavailable: {factor.cg_info}')

        def timed(factor, *args, **kwargs):
            result = solve(factor, *args, **kwargs)
            print(f'{kind}: {time.monotonic()-start:.1f}s, CG iterations {factor.cg_iterations}',
                  file=sys.stderr, flush=True)
            return result

        print('fixture ready; solving', kind, file=sys.stderr, flush=True)
        with patch.object(FrozenFactor, 'solve', timed), patch.object(FrozenFactor, '_setup_amg', checked_setup):
            r = engine.run(d)
        e = r['electrical']
        assert e['resolved'] and e['thermal_mesh'] == ('quadtree' if kind == 'adaptive' else 'board')
        meta = e.get('adaptive_mesh', {})
        if kind == 'adaptive':
            assert 0 < meta['dof_ratio'] < 1
            if require_amg:
                assert meta['solver'] == 'cg' and r['cg_preconditioner']['method'] == 'amg', r['cg_preconditioner']
                assert r['cg_iterations'] > 0
        return dict(peak_C=e['peak_C'], drop_mV=e['drop_mV'], ratio=meta.get('dof_ratio'),
                    nodes=meta.get('candidate_nodes'), solve_s=time.monotonic()-start,
                    solver=meta.get('solver'), cg=r.get('cg_preconditioner'), iterations=r.get('cg_iterations'))
    for name in MOS:
        part = d['parts'][name]
        d['sources'].append([name, 1, part['x'], part['y'], 4.5, 4., 1.])
        d['probes'].append(['P_'+name, 1, part['x'], part['y'], 1., 1.])
    if kind in ('expand', 'margin'):
        return seam_study(d, kind, cell)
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
        assert r['nodes'] == 7*round(100/cell)**2, (cell, r['nodes'])
        assert abs(r['balance']) < 1e-6, (cell, r['balance'])
        # Normalized fractional pad overlaps need not sum to bit-exact 6 W.
        # Keep the single load case and check its absolute power independently.
        assert len(r['power_W']) == 1, r['power_W']
        injected, = r['power_W']
        assert math.isclose(injected, 6., rel_tol=0., abs_tol=1e-12), (cell, injected)
        probes = [25+v for v in r['steady'][0]]
        assert len(probes) == 6 and all(75 < v < 100 for v in probes)
        assert math.isclose(r['pixel_um'], 50., abs_tol=.01)
        return dict(probes=probes, pixel_um=r['pixel_um'], balance=r['balance'], nodes=r['nodes'],
                    power_W=injected, power_error_W=abs(injected-6.), estimate=r['estimated_bytes'])
    d.update(cell=1. if kind == 'q3' else 2., rasterMM=.1)
    return windows(d, cell, kind == 'q3')


def budget_refusal(exc):
    from pcbthermal.memory import MemoryGuardError
    msg = str(exc)
    return (isinstance(exc, MemoryGuardError) or
            (msg.startswith('预计 ') and '个矩阵节点，内存' in msg and '超出预算' in msg) or
            msg.split('，')[0] in {'电气掩膜超出预算', '电网络超出内存预算', '电热网络超出可用内存', '包含介质节点后局部矩阵超限',
                                  '电路网络组装超出桌面内存预算', '结果打包超出桌面内存预算',
                                  '四叉树矩阵超出内存预算', '四叉树平衡加密超出内存预算', '四叉树加密超出内存预算'})


def child(kind, cell, require_amg=False):
    from pcbthermal import memory
    start = time.monotonic()
    try:
        result = case(kind, cell, require_amg)
    except ValueError as exc:
        if not budget_refusal(exc):
            raise
        print('UNVERIFIED', exc)
        return 2
    print('RESULT', json.dumps(dict(result, peak_bytes=memory.peak_rss_bytes(), seconds=time.monotonic()-start),
                               ensure_ascii=False, allow_nan=False))
    return 0


def main(full, require_amg, output, seams_only=False):
    from pcbthermal.memory import MemoryGuardError
    assert budget_refusal(MemoryGuardError('import'))
    for msg in ('电气掩膜超出预算，请增大 pixel_mm 或减小模型', '电网络超出内存预算，请调整电网格或缩小选中网络', '电热网络超出可用内存'):
        assert budget_refusal(ValueError(msg))
    assert not budget_refusal(ValueError('CG 未收敛'))
    cases = [('fvm', 2), ('fvm', 1), ('electrical', 1), ('window', .5)]
    cases.append(('reference', .125))
    seams = [('margin', 4), ('margin', 5), ('expand', 4)]
    if seams_only:
        cases = seams
    elif full:
        cases += seams + [('fvm', .5), ('window', .25),
                  ('window', .125), ('q3', .125), ('regular', 2), ('adaptive', 2)]
    versions = {}
    for name in ('numpy', 'scipy', 'shapely', 'pyamg', 'pypardiso', 'mkl', 'threadpoolctl'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    root = BOARD.parents[2]
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True).stdout.strip()
    digest = hashlib.sha256()
    for path in sorted((root/'solver').rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    report = dict(status='running', revision=revision, solver_sha256=digest.hexdigest(),
                  board_sha256=hashlib.sha256(BOARD.read_bytes()).hexdigest(), python=platform.python_version(),
                  platform=platform.platform(), cpu=platform.processor(), versions=versions,
                  native_limits=os.environ.get('PCB_THERMAL_NATIVE_64BIT') == '1',
                  full=full, require_amg=require_amg, seams_only=seams_only, cases=[])

    def save(status):
        report['status'] = status
        if output:
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')

    results = {}
    for kind, cell in cases:
        print('V24', kind, cell, flush=True)
        cmd = [sys.executable, '-B', '-X', 'utf8', __file__, '--child', kind, str(cell)]
        if require_amg:
            cmd.append('--require-amg')
        record = dict(case=kind, parameter_mm=cell, status='running')
        report['cases'].append(record)
        save('running')
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, encoding='utf8', timeout=360)
        except subprocess.TimeoutExpired as exc:
            record.update(status='timeout', wall_s=time.monotonic()-start)
            print('UNVERIFIED timeout', exc.stdout, flush=True)
            continue
        record.update(wall_s=time.monotonic()-start, exit_code=proc.returncode)
        print(proc.stdout, flush=True)
        if proc.returncode == 2 and 'UNVERIFIED' in proc.stdout:
            record.update(status='budget', reason=proc.stdout.strip())
            continue
        if proc.returncode:
            record['status'] = 'failed'
            save('failed')
            proc.check_returncode()
        result = results[kind, cell] = json.loads(proc.stdout.rsplit('RESULT ', 1)[1])
        record['result'] = result
        if kind in ('fvm', 'window') and (kind, 2*cell) in results:
            previous = results[kind, 2*cell]
            if kind == 'fvm':
                delta = max(abs(a-b) for a, b in zip(previous['probes'], result['probes']))
            else:
                delta = max(abs(previous[q]['rise_K']-result[q]['rise_K']) for q in MOS)
            print('adjacent probe delta K', delta, flush=True)
            record['adjacent_delta_K'] = delta
            if not delta <= 4:
                record['status'] = 'failed'
                save('failed')
                raise AssertionError(record)
        if kind == 'adaptive' and ('regular', 2) in results:
            coarse = results['regular', 2]
            record['peak_delta_K'] = abs(result['peak_C']-coarse['peak_C'])
            record['drop_rel'] = abs(result['drop_mV']/coarse['drop_mV']-1)
            if not (record['peak_delta_K'] < 4 and record['drop_rel'] <= .02):
                record['status'] = 'failed'
                save('failed')
                raise AssertionError(record)
        record['status'] = 'pass'
        save('running')
    if len(results) != len(cases):
        save('unverified')
        print('UNVERIFIED', set(cases)-results.keys())
        return 2
    save('pass')
    print('V24 regression PASS', 'seams' if seams_only else 'full' if full else 'smoke')
    return 0


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('V24 requires assertions; disable Python optimization')
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--require-amg', action='store_true')
    parser.add_argument('--seams-only', action='store_true')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--child', nargs=2)
    args = parser.parse_args()
    if args.seams_only and (args.full or args.require_amg):
        parser.error('--seams-only cannot replace a full run')
    if args.report and (args.report.suffix != '.json' or args.report.exists()):
        parser.error('--report requires a new .json path')
    if args.child:
        sys.exit(child(args.child[0], float(args.child[1]), args.require_amg))
    sys.exit(main(args.full or args.require_amg, args.require_amg, args.report, args.seams_only))
