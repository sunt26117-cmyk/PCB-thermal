"""Audit the V24 150 °C board-current search, including every cold start.

--archive docs/handoff/desktop/ampacity-150C.json   read historical trials only
--engineering --report E.json                     dense patch vs patch (100 µm DC)
--engineering --candidate edge --report E.json    original vs edge (100 µm shared)
--engineering-grid fine --report E.json           one audited search only, no certification
--formal --preflight --report P.json              check both mesh budgets
--formal --rated-only --report R.json             10 A uniform diagnostics only
--checkpoints DIR [--grid coarse|fine]            save/reuse audited 10 A stages
--formal --report F.json                          50 µm DC, 25 µm thermal, edge
--self-test                                       small generated Gerbers only
--self-test --candidate patch                     include both mixed-raster searches

Only the formal study can certify the numerical comparison. Engineering pairs
use the same artwork within each pair and have no stable uniform reference.
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

import verify_v24_accuracy as v24
import verify_v24_reference as reference
from electrical.coupling import _run_electrical_impl
from pcbthermal import fvm, memory
from verify_v24_accuracy import GATES, Unverified, require


def check_summary(t, limit, width, height, layers):
    """Check even intermediate trials, including ones outside the final bracket."""
    require(t['resolved'] is True and t['status'] in ('converged', 'limit_exceeded'),
            'Unresolved current trial')
    peak = t['peak_C']
    hot = t['thermal_hotspot']
    over = peak > limit
    require(math.isfinite(peak) and t['limit_C'] == limit and t['board_peak_C'] == peak
            and t['exceeded'] is over and (t['status'] == 'limit_exceeded') == over
            and math.isclose(t['margin_K'], limit-peak, abs_tol=1e-10),
            'Wrong temperature limit, peak or verdict')
    require(isinstance(hot, dict) and hot['kind'] == 'board' and hot['temperature_C'] == peak
            and hot['time_s'] is None and math.isfinite(t['max_drop_mV']) and t['max_drop_mV'] >= 0.
            and 1 <= hot['layer'] <= layers and 0 <= hot['x_mm'] <= width and 0 <= hot['y_mm'] <= height,
            'Invalid steady PCB hotspot')
    event = t['first_exceeded']
    if over:
        require(event and event['constraint'] == 'temperature' and event['limit_C'] == limit
                and event['method'] == 'steady'
                and all(event[k] == hot[k] for k in ('kind', 'layer', 'x_mm', 'y_mm', 'temperature_C')),
                'Wrong exceedance constraint or location')
    else:
        require(event is None, 'Unexpected constraint on passing trial')


def checked_interval(bounds, limit=150., width=100., height=100., layers=4):
    result = v24.interval(bounds)
    trials = bounds['trials']
    currents = [t['current_A'] for t in trials]
    require(currents[:2] == [0., 10.] and trials[0]['max_drop_mV'] == 0. and len(set(currents)) == len(currents)
            and all(0 <= i <= 100. for i in currents), 'Missing background/rated trial or invalid current')
    for t in trials:
        check_summary(t, limit, width, height, layers)
    lo, hi = result['lower_A'], result['upper_A']
    require(all(t['current_A'] >= hi if t['exceeded'] else t['current_A'] <= lo for t in trials),
            'Inconsistent or non-monotonic bracket')
    a, b = (trials[currents.index(i)] for i in (lo, hi))
    require(result['upper_event'] == b['first_exceeded'], 'Wrong upper endpoint event')
    return dict(result, width_A=hi-lo, lower_C=a['peak_C'], upper_C=b['peak_C'])


def archive(path, report):
    raw = path.read_bytes()
    data = json.loads(raw)
    report.update(archive_sha256=hashlib.sha256(raw).hexdigest(),
                  reason='No independent reference, native fields or per-trial source, balance and projection audit')
    require(isinstance(data, dict) and isinstance(data.get('ampacity'), dict),
            'An isolated current point is not a search')
    bounds = data['ampacity']
    interval = checked_interval(bounds)
    trials = bounds['trials']
    report.update(ampacity=interval, trial_count=len(trials), trials=trials)
    return 'diagnostic_only'


def request(kind, *, engineering=False, candidate='edge', rated=False, tiny=False):
    limit = 40. if tiny else 150.
    mesh = 'smart' if engineering else kind
    d = v24.payload('full', mesh, None if rated else limit, tiny=tiny)
    d['copperOnly'] = False
    d['nonlinear']['tLimitC'] = limit
    cfg = d['electrical']
    cfg['search']['max_A'] = 100.
    if engineering:
        cfg['pixel_mm'] = d['rasterMM'] = .1
        # Only used as a common display pitch for the two smart fields.
        cfg['fine_cell_mm'] = .1
    # The tiny split-raster strip has no copper edge near its sources.
    detail = mesh == 'smart' and (engineering or not tiny) and (kind == 'smart' or candidate == 'patch')
    cfg['adaptive_mesh'].update(halo=2, load_focus=False, source_edge_detail=detail)
    if engineering and candidate == 'patch':
        cfg['adaptive_mesh'].update(source_patch_detail=True, source_patch_dense=kind == 'baseline')
        if tiny:
            # Leave an unrefined margin around the six overlapping windows.
            from verify_submodel import _make_outline_gerber
            d['width'] = d['height'] = 16.
            d['edge']['text'] = _make_outline_gerber([(0, 0), (16, 0), (16, 16), (0, 16)])
    return d


class TrialAudit(v24.Audit):
    """Use the production search and the V24 projection/energy checks unchanged."""

    components = None
    on_trial = None

    def dc_input(self, d):
        return d if d['rasterMM'] == .1 else super().dc_input(d)

    def before_mesh(self, d, circuit):
        if d['rasterMM'] != .1:
            return super().before_mesh(d, circuit)
        dc = circuit.topology
        require(math.isclose(dc.pitch, .1) and circuit.net_tier == 'power' and not circuit.topology_conflicts,
                'Expected 100 µm VIN network')
        cost = v24.smart_minimum(dc.problem, self.d, circuit, dc.raster_topology)
        self.out.update(dc_pixel_mm=dc.pitch, dc_topology=dc.raster_topology.signature,
                        thermal_topology=dc.raster_topology.signature,
                        required_extra_level=cost['required_extra_level'],
                        dc_nodes=circuit.dofs, dc_branches=len(circuit.u), trials=[],
                        dc_sha256=v24.fingerprint(circuit.mask, circuit.pixel_node, circuit.groups, circuit.u,
                                                 circuit.v, circuit.r0, circuit.terminals, circuit.injection,
                                                 circuit.selected))

    def prepared(self, ctx, circuit):
        cfg = self.d['electrical']['adaptive_mesh']
        meta = ctx['info'].get('adaptive_mesh') or {}
        if self.smart:
            patch = meta.get('source_patch_detail', {})
            if cfg.get('source_patch_detail'):
                self.out['patch'] = patch
                require(patch.get('active') and patch.get('artwork_sha256')
                        and patch.get('dense') is cfg['source_patch_dense'],
                        f'Patch was not applied: {patch}')
                self.out['thermal_topology'] = ctx['net'].mesh.raster_topology.signature
                self.d = dict(self.d, rasterMM=.025)
            else:
                edge = meta.get('source_edge_detail', {})
                require(not patch.get('active') and bool(edge.get('active')) == cfg['source_edge_detail'],
                        f'Unexpected edge or patch fallback: {edge}')
        super().prepared(ctx, circuit)
        if self.components is not None:
            # Capture the accepted endpoint projection, including the final
            # JouleLoad.capture call. Do not perform a second DC solve.
            scatter = circuit.load

            def capture(*args):
                self.last_heat, watts = scatter(*args)
                return self.last_heat, watts

            circuit.load = capture
        self.projections = 0
        self.worst_projection = 0.

    def trial(self, ctx, load, result, summary):
        d, out = self.d, self.out
        out['checking_current_A'] = load.current
        check_summary(summary, d['nonlinear']['tLimitC'], d['width'], d['height'], len(d['cu']))
        net = ctx['net']
        n = len(net.mesh.size) if self.smart else net.nx*net.ny
        theta = load.powered_state[:n*len(d['cu'])]
        i = int(theta.argmax())
        layer, cell = divmod(i, n)
        if self.smart:
            mesh = net.mesh
            x, y = (mesh.origin[cell]+.5*mesh.size[cell])*mesh.pitch*1000
            if d['electrical']['adaptive_mesh'].get('aggregate_steady'):
                preconditioner = result.get('cg_preconditioner') or {}
                out['preconditioner'] = preconditioner
                require(net.aggregate_steady and preconditioner.get('smoother') == 'aggregation'
                        and preconditioner.get('method') == 'amg' and not preconditioner.get('fallback'),
                        'Required fixed aggregation preconditioner was not used')
        else:
            row, col = divmod(cell, net.nx)
            x, y = (col+.5)*net.dx*1000, (row+.5)*net.dy*1000
        hot = summary['thermal_hotspot']
        require(np.isfinite(theta).all() and theta[i]+load.ambient == summary['peak_C']
                and layer+1 == hot['layer'] and abs(x-hot['x_mm']) < 1e-9 and abs(y-hot['y_mm']) < 1e-9,
                'Reported hotspot differs from the native PCB field')
        super().trial(ctx, load, result, summary)
        row = out['trials'][-1]
        row.update(summary, projections=out['projections']-self.projections,
                   source_powers_W=result['nonlinear_log']['final_powers_W'][:-1],
                   max_projection_error_W=out['max_projection_error_W'],
                   deferred_change_W=result.get('deferred_change_W', 0.))
        self.projections = out['projections']
        self.worst_projection = max(self.worst_projection, out['max_projection_error_W'])
        out['max_projection_error_W'] = 0.
        require(row['projections'] > 0 and abs(row['residual_W']) <= GATES['balance_W']
                and abs(row['deferred_change_W']) <= GATES['balance_W']
                and row['source_powers_W'] == [s[-1] for s in d['sources']],
                'Missing projection, changed device powers or excessive steady residual')
        if load.current == 0.:
            require(abs(row['copper_W']) <= GATES['projection_W']
                    and abs(row['input_W']-out['sources_W']) <= GATES['projection_W'],
                    'Zero-current trial changed background dissipation')
        if self.components is not None:
            reference.decompose(self, ctx, load, self.components)
        del out['checking_current_A']
        if self.on_trial is not None:
            self.on_trial()


def solve(d, kind, out, *, components=None, on_trial=None):
    cfg = d['electrical']
    require(len(d['sources']) == 6 and (d['width'] != 100. or all(s[-1] == 1. for s in d['sources'])),
            'Expected six fixed MOS sources')
    out.update(requested_mesh=kind, conditions=v24.conditions(d), sources_W=sum(s[-1] for s in d['sources']),
               requested_adaptive=cfg['adaptive_mesh'])
    audit = TrialAudit(d, out, iterative=True)
    audit.components = components
    audit.on_trial = on_trial
    e = _run_electrical_impl(d, _verification=audit)['electrical']
    require(not fvm.pardiso_stats()['fallbacks'], 'Unexpected Pardiso fallback')
    out['max_projection_error_W'] = audit.worst_projection
    if cfg['action'] == 'ampacity':
        bounds = e['ampacity']
        out.update(search_status=bounds['status'], search_trials=len(bounds['trials']))
        out['ampacity'] = checked_interval(bounds, d['nonlinear']['tLimitC'], d['width'], d['height'], len(d['cu']))
        require([t['current_A'] for t in out['trials']] == [t['current_A'] for t in bounds['trials']],
                'A trial was not audited')
    require(audit.field is not None and np.isfinite(audit.field).all(), 'Missing 10 A field')
    out['status'] = 'complete'
    return audit.field


def single_search(grid, report, save, *, tiny=False):
    """Audit one engineering grid in isolation, outside the formal decision path."""
    require(grid in ('coarse', 'fine', 'edge', 'patch'), 'Unknown engineering grid')
    uniform = grid in ('coarse', 'fine')
    kind = grid if uniform else 'smart'
    d = request(kind, engineering=not uniform, candidate='edge' if uniform else grid, tiny=tiny)
    digest = v24.solver_digest()
    row = dict(status='running', request_sha256=v24.request_digest(d))
    report.update(suite='single_engineering_grid', engineering_grid=grid, cases={grid: row},
                  formal_pass=False, ampacity_verified=False, reference_stable=None,
                  solver_sha256=digest, board_sha256=None if tiny else v24.BOARD_SHA,
                  max_A=d['electrical']['search']['max_A'], limit_C=d['nonlinear']['tLimitC'], gates=GATES,
                  reason='Single-grid engineering estimate only. No reference or candidate acceptance.')
    save()
    start = time.monotonic()

    def progress():
        row['seconds'] = time.monotonic()-start
        save()

    try:
        solve(d, kind, row, on_trial=progress)
        require(v24.solver_digest() == digest, 'Solver changed during engineering search')
    except Exception:
        row['status'] = 'incomplete'
        raise
    finally:
        progress()
    return 'diagnostic_only'


def engineering_metrics(cases, fields, candidate):
    baseline, test = cases['baseline'], cases['smart']
    if candidate == 'patch':
        reference, trial = baseline['patch'], test['patch']
        require(reference['artwork_sha256'] == trial['artwork_sha256']
                and reference['dense'] and not trial['dense'], 'Different patch artwork or wrong density')
    require(baseline['mesh_sha256'] != test['mesh_sha256'], 'Identical meshes cannot test refinement')
    # Both native meshes are adaptive. v24.compare needs the common sampling
    # pitch to locate the maximum on the projected board fields.
    return v24.compare(test, dict(baseline, cell_mm=[.1, .1]), fields['smart'], fields['baseline'])


def study(report, save, *, engineering=False, candidate='edge', preflight=False, tiny=False,
          rated_only=False, checkpoints=None, grid=None):
    """Stop before the long searches when budget or reference stability fails."""
    start_digest = None if tiny else v24.solver_digest()
    report.update(solver_sha256=start_digest, suite='engineering' if engineering else 'full',
                  candidate=candidate, board_sha256=None if tiny else v24.BOARD_SHA,
                  reference_stable=None, gates=GATES, cases={}, max_A=100., limit_C=40. if tiny else 150.)
    blocked = None
    if not engineering:
        report.update(rated_only=rated_only, checkpoints=str(checkpoints) if checkpoints else None)
    if not engineering and not rated_only:
        report.update(stage='preflight', preflight={})
        d = request('fine', tiny=tiny)
        if tiny or preflight:
            v24.preflight(d, report['preflight'], iterative=True)
        else:
            reference.preflight(d, report['preflight'], start_digest)
        cost = report['preflight']['smart_minimum']
        report['uniform_preflight'] = 'complete'
        report['smart_budget_refused'] = cost['min_estimated_bytes'] >= cost['budget_bytes']
        if report['smart_budget_refused']:
            blocked = 'Adaptive mesh exceeds budget before halo and balancing'
            report['smart_budget_reason'] = blocked
        if preflight:
            if blocked:
                raise memory.MemoryGuardError(blocked)
            return 'preflight_only'
        save()

    def run_case(kind):
        gc.collect()
        report['stage'] = kind
        row = report['cases'][kind] = dict(status='running')
        save()
        begin = time.monotonic()
        d = request(kind, engineering=engineering, candidate=candidate, tiny=tiny)
        try:
            values = solve(d, kind, row)
            require(tiny or start_digest == v24.solver_digest(), 'Solver code changed during the study')
            return values
        except Exception:
            row['status'] = 'incomplete'
            raise
        finally:
            row['seconds'] = time.monotonic()-begin
            save()

    cases = report['cases']
    if engineering:
        fields = {kind: run_case(kind) for kind in ('baseline', 'smart')}
        metrics = report['candidate_vs_baseline'] = engineering_metrics(cases, fields, candidate)
        report.update(engineering_pass=all(metrics[k] <= GATES[k] for k in
                      ('maximum_K', 'native_peak_K', 'capacity_relative', 'current_worst_relative')),
                      reason='Engineering raster pair only, no independent uniform reference')
        return 'diagnostic_only'

    rated_cases = report['rated_cases'] = {}
    refs = ('coarse', 'fine')
    rated = {}
    for kind in ((grid,) if grid else refs):
        gc.collect()
        report['stage'] = 'rated_'+kind
        rated_cases[kind] = dict(status='running')
        save()
        d = request(kind, rated=True, tiny=tiny)
        try:
            if tiny:
                values = {}
                values['rise_K'] = solve(d, kind, rated_cases[kind], components=values)
            else:
                rated_cases[kind], values = reference.run_case(kind, d, start_digest, checkpoints, check_summary)
                require(v24.solver_digest() == start_digest, 'Solver changed during the study')
            rated[kind] = values
        except Exception:
            rated_cases[kind]['status'] = 'incomplete'
            raise
        finally:
            save()
    if grid:
        report['reason'] = 'Single uniform grid only. Reference convergence not evaluated'
        return 'diagnostic_only'
    report['stage'] = 'rated_comparison'
    rated_report = report['rated'] = dict(suite='full', rated_only=True)
    status = v24.evaluate(rated_cases, {k: v['rise_K'] for k, v in rated.items()}, rated_report)
    rated_report['attribution'] = reference.attribution(rated)
    del rated, values
    report['reference_stable'] = rated_report['reference_stable']
    if rated_only:
        return status
    if not report['reference_stable']:
        raise Unverified('10 A uniform references exceed the V24 limits. Ampacity search skipped')
    if blocked:
        report['stage'] = 'smart_budget'
        raise memory.MemoryGuardError(blocked)
    fields = {kind: run_case(kind) for kind in refs}
    report['references_only'] = True
    require(v24.evaluate(cases, fields, report) == 'references_only', 'Uniform search failed')
    report['references_only'] = False
    fields['smart'] = run_case('smart')
    status = v24.evaluate(cases, fields, report)
    if tiny and status == 'pass':
        return 'self_test'
    return status


def execute(args):
    report = dict(status='running', formal_pass=False, ampacity_verified=False)

    def save(mode='w'):
        if args.report:
            content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            with args.report.open(mode, encoding='utf8') as stream:
                stream.write(content+'\n')

    save('x')
    try:
        if args.archive:
            status = archive(args.archive, report)
        elif getattr(args, 'engineering_grid', None):
            status = single_search(args.engineering_grid, report, save)
        else:
            status = study(report, save, engineering=args.engineering, candidate=args.candidate,
                           preflight=args.preflight, rated_only=args.rated_only,
                           checkpoints=args.checkpoints, grid=args.grid)
    except (Unverified, ValueError, MemoryError, KeyError, TypeError, OSError) as exc:
        budget = isinstance(exc, MemoryError) or v24.budget_refusal(exc)
        report.update(reason=str(exc) or type(exc).__name__, budget_refused=budget or report.get('smart_budget_refused', False))
        status = 'unverified' if budget or isinstance(exc, Unverified) or args.archive else 'failed'
    peaks = [row.get('peak_rss_bytes') for row in report.get('rated_cases', {}).values() if not row.get('resumed')]
    peaks.extend((memory.peak_rss_bytes(), report.get('preflight', {}).get('peak_rss_bytes')))
    report.update(status=status, formal_pass=status == 'pass', ampacity_verified=status == 'pass',
                  peak_rss_bytes=max((p for p in peaks if p is not None), default=None))
    save()
    print(status, args.report or report.get('ampacity', ''), report.get('reason', ''))
    return {'failed': 1, 'unverified': 2}.get(status, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--archive', type=Path)
    group.add_argument('--formal', action='store_true')
    group.add_argument('--engineering', action='store_true')
    group.add_argument('--engineering-grid', choices=('coarse', 'fine', 'edge', 'patch'),
                       help='Independent 150 °C engineering search on one grid. Cannot certify V24.')
    group.add_argument('--self-test', action='store_true')
    parser.add_argument('--report', type=Path)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--preflight', action='store_true')
    phase.add_argument('--rated-only', action='store_true', help='Only 10 A uniform grids, no adaptive preflight or search')
    parser.add_argument('--checkpoints', type=Path, help='Directory for validated 10 A grid checkpoints')
    parser.add_argument('--grid', choices=('coarse', 'fine'), help='One 10 A stage, requires --rated-only and --checkpoints')
    parser.add_argument('--candidate', choices=('patch', 'edge'))
    args = parser.parse_args()
    if (args.candidate and not (args.engineering or args.self_test)) or (args.preflight and not args.formal):
        parser.error('--candidate is for --engineering or --self-test, --preflight is for --formal')
    if (args.rated_only or args.checkpoints or args.grid) and (not args.formal or args.preflight):
        parser.error('Reference stages require --formal without --preflight')
    if args.grid and not (args.rated_only and args.checkpoints):
        parser.error('--grid requires --rated-only and --checkpoints')
    if args.self_test:
        from verify_v24_ampacity_tests import self_test
        self_test(include_patch=args.candidate == 'patch')
        return 0
    if args.report is None and not args.archive:
        parser.error('A report is required for a new study')
    if args.report and (args.report.suffix != '.json' or args.report.exists() or not args.report.parent.is_dir()):
        parser.error('Supply a new .json report path in an existing directory')
    args.candidate = args.candidate or ('patch' if args.engineering else 'edge')
    return execute(args)


if __name__ == '__main__':
    sys.exit(main())
