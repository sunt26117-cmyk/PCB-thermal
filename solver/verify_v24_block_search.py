"""Research-only ampacity search on one V24 rectangular block discretization.

Run without options for a tiny cold-vs-Krylov-history comparison. The solver
starts every nonlinear trial at ambient. An optional history only proposes
initial guesses for the fixed linear thermal operator. This program cannot
certify uniform-grid convergence, production accuracy, or ampacity.
"""
import argparse
from contextlib import closing
import gc
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace as NS

import numpy as np

from electrical.ampacity import search
from electrical.coupling import JouleLoad
from pcbthermal import memory
import verify_v24_accuracy as v24
from verify_v24_accuracy import require, GATES
from verify_v24_ampacity import check_summary, checked_interval, request
from verify_v24_block_cg import BlockCG
from verify_v24_blocks import STEPS, cold_trial, fixed_inputs, pilot, prepare_level, refinement, rectangle_grid, block_parent


class History:
    """Recycled load space. Every returned solution is checked against K and b."""
    def __init__(self, solver, *, capacity=12):
        self.solver = solver
        self.report = solver.report
        self.K = solver.K
        self.vectors = []
        self.capacity = capacity
        self.background = self.previous = None
        self.current = None
        if capacity:
            # Each stored pair holds an FP64 load and response. Include space
            # for background, prior state, proposals, Picard, CG and true residuals.
            self.report['history_budget'] = v24.check_room(
                'block_search_history', self.K.shape[0]*(16*capacity+224))
        self.report.update(history_capacity=capacity, improved_starts=0)
        self.fingerprint = self.signature()

    def signature(self):
        return v24.fingerprint(self.K.indptr, self.K.indices, self.K.data)

    def begin(self, current):
        require(self.current is None and self.signature() == self.fingerprint,
                'Changed block operator or interrupted previous trial')
        self.current = current
        self.first = self.report['solves']
        self.iterations = self.report['iterations']
        self.improved = self.report['improved_starts']

    def accept(self, theta, row):
        require(self.signature() == self.fingerprint and self.current == row['current_A'],
                'Block operator or trial changed before acceptance')
        if self.capacity:
            if not self.current:
                self.background = theta.copy()
            else:
                self.previous = self.current, theta.copy()
        row.update(linear_solves=self.report['solves']-self.first,
                   linear_iterations=self.report['iterations']-self.iterations,
                   improved_starts=self.report['improved_starts']-self.improved,
                   history_vectors=len(self.vectors))
        self.current = None

    def solve(self, rhs, initial):
        """Cold nonlinear state, measured linear-residual reduction only."""
        require(self.current is not None, 'Not in a trial')
        first = self.first == self.report['solves']
        if first:
            require(not np.any(initial), 'Nonlinear trial did not start at ambient')
        if not self.capacity:
            return self.solver.solve(rhs, initial)
        residual = rhs-self.K @ initial
        best = float(np.linalg.norm(residual))
        before = best
        choice = 'picard'
        if first and self.background is not None:
            guess = self.background
            if self.previous is not None:
                amps, state = self.previous
                guess = guess+(self.current/amps)**2*(state-guess)
            error = rhs-self.K @ guess
            norm = float(np.linalg.norm(error))
            if norm < best:
                initial, residual, best, choice = guess, error, norm, 'fixed_background'
        if self.vectors:
            # Least squares in load space. Compare the actual residual of the
            # reconstructed temperature; do not trust the projected residual.
            guess = initial.copy()
            for load, response in self.vectors:
                guess += (load @ residual)*response
            norm = float(np.linalg.norm(rhs-self.K @ guess))
            if norm < best:
                initial, best, choice = guess, norm, 'projected'
        x = self.solver.solve(rhs, initial)
        self.report['history'][-1].update(start=choice, before_W=before, start_W=best)
        self.report['improved_starts'] += int(best < before)
        # Reserve basis slots for independent Joule responses. Reorthogonalize
        # measured Kx, not the requested RHS, to reject spurious directions.
        limit = self.capacity//3 if not self.current else (2*self.capacity//3 if self.previous is None else self.capacity)
        if len(self.vectors) < limit:
            load = self.K @ x
            response = x.copy()
            for _ in range(2):
                for u, v in self.vectors:
                    coefficient = u @ load
                    load -= coefficient*u
                    response -= coefficient*v
            norm = float(np.linalg.norm(load))
            if norm > 1.e-7*np.linalg.norm(rhs):
                load /= norm
                response /= norm
                self.vectors.append((load, response))
        return x


class EndpointLoad(JouleLoad):
    """Use the accepted-state scatter both for endpoint checks and heat balance."""
    def __call__(self, theta, scale):
        heat, power = super().__call__(theta, scale)
        self.heat = heat
        return heat, power


def tracked_network(mesh, net, circuit):
    """Adapt original JouleLoad location reporting to rectangular cells."""
    def location(index, barrels):
        layer, cell = divmod(index, mesh.n)
        x, y = mesh.centers[cell]*mesh.pitch*1000
        x0, y0, x1, y1 = mesh.bounds[cell]*mesh.pitch
        inside = [int(i) for i, via, _ in barrels if x0 <= via.x < x1 and y0 <= via.y < y1]
        return dict(kind='board', layer=layer+1, x_mm=float(x), y_mm=float(y), via_indices_in_cell=inside)

    return NS(problem=circuit.topology.problem, mesh=mesh, ny=mesh.shape[0], nx=mesh.shape[1],
              board_size=mesh.n*net.n_board, location=location)


def run_search(d, circuit, mesh, net, out, save, *, history=True, inspect=None, labels=None):
    """Use the production cold-start current search, voltage and thermal events."""
    cfg = d['electrical']
    require(cfg['action'] == 'ampacity' and len(d['sources']) == 6 and d['runMode'] == 'steady'
            and cfg['current_A'] == 10. and cfg['search']['tolerance_A'] == GATES['current_width_A']
            and (d['width'] != 100. or all(p[-1] == 1. for p in d['sources'])), 'Wrong ampacity fixture')
    fixed = fixed_inputs(d, mesh, net, labels=labels, report=out)
    tracker = tracked_network(mesh, net, circuit)
    out.update(limit_C=d['nonlinear']['tLimitC'], settings=cfg['search'], trials=[], linear={},
               fixed_device_W=float(fixed.source.sum()), history_enabled=history)
    started = perf_counter()

    def evaluate(current):
        row = {}
        out['checking_current_A'] = current
        save()
        t0 = perf_counter()
        solver.begin(current)
        load = EndpointLoad(circuit, dict(net=tracker), d, current, event_refine=False)
        state, q = cold_trial(d, circuit, mesh, net, row, fixed, solver, current, endpoint=load)
        summary = load.summary(dict(nonlinear_log=dict(converged=True, status=row['status'])))
        check_summary(summary, out['limit_C'], d['width'], d['height'], len(d['cu']))
        require(row['peak_C'] == summary['peak_C'] and all(
            row['hot'][k] == summary['thermal_hotspot'][k] for k in row['hot']), 'Wrong hotspot or peak')
        row['endpoint_projection_W'] = float(abs(q.sum()-load.last_power))
        require(row['endpoint_projection_W'] <= GATES['projection_W']
                and math.isclose(load.last_power, current*load.last_drop/1000., abs_tol=1.e-12, rel_tol=1.e-7)
                and row['drop_mV'] == load.last_drop, 'Power or drop changed at the accepted state')
        if not current:
            require(row['copper_W'] == row['drop_mV'] == 0., 'Background changed at 0 A')
        row.update(summary, seconds=perf_counter()-t0, source_powers_W=fixed.powers.tolist())
        if inspect is not None:
            inspect(state.copy())
        solver.accept(state, row)
        require(row['linear_solves'] == row['iterations'], 'Incorrect Picard or CG accounting')
        out['trials'].append(row)
        del out['checking_current_A']
        out.update(search_seconds=perf_counter()-started, peak_rss_bytes=memory.peak_rss_bytes())
        save()
        if mesh.n > 50000:
            print(f"{current:.8f} A: {row['peak_C']:.7f} C, {row['linear_iterations']} CG", flush=True)
        return summary

    gc.collect()
    out['rss_before_cg_bytes'] = memory.process_rss_bytes()
    with closing(BlockCG(net.K, fixed.owner, report=out['linear'])) as linear:
        solver = History(linear, capacity=12 if history else 0)
        bounds = search(evaluate, cfg['search'], cfg['current_A'], circuit=circuit, allow_response=False)
    out['search_status'] = bounds['status']
    out['ampacity'] = checked_interval(bounds, out['limit_C'], d['width'], d['height'], len(d['cu']))
    require([t['current_A'] for t in bounds['trials']] == [t['current_A'] for t in out['trials']],
            'An unaudited current entered the bracket')


def study(uniform, kind, out, save, *, refine_from=None, history=True):
    digest = v24.solver_digest()
    out.update(solver_sha256=digest, grid=kind, board_sha256=v24.BOARD_SHA,
               method='One nested block mesh. Independent engineering estimate only.', gates=GATES)
    labels, baseline, info = pilot(uniform)
    out['pilot'] = info
    split = None
    if refine_from is not None:
        labels, split, _, out['refinement'] = refinement(refine_from, labels, baseline, info, False, .8)
    d, circuit, mesh, net, out['mesh'] = prepare_level(labels, baseline[kind], kind, split=split, search=True)
    out['request_sha256'] = v24.request_digest(d)
    run_search(d, circuit, mesh, net, out, save, history=history, labels=labels)
    require(digest == v24.solver_digest(), 'Solver changed during search')
    out.update(status='diagnostic_only')


def self_test():
    from verify_v24_ampacity import solve
    d = request('coarse', rated=True, tiny=True)
    base = {}
    solve(d, 'coarse', base)
    labels = np.ones((8, 16), dtype=np.int32)
    labels[2:6, 2:6] = 2
    labels[3:5, 3:5] = 3
    d, circuit, mesh, net, _ = prepare_level(labels, base, 'coarse', True, search=True)
    dense = np.full(labels.shape, 5, dtype=np.int32)
    dense[3:5, 3:5] = 10
    split = np.array([[39, 40], [41, 39]], dtype=np.int32)
    fine = rectangle_grid(dense, 'fine', split)
    grouped = block_parent(fine, net, dense, {})
    require(np.all(np.bincount(grouped) == 4), 'Incorrect nested PCG grouping')
    outputs, states = [{}, {}], [[], []]
    for history, out in enumerate(outputs):
        run_search(d, circuit, mesh, net, out, lambda: None, history=bool(history), inspect=states[history].append, labels=labels)
        json.dumps(out, allow_nan=False)
        print(out['ampacity'], out['linear']['iterations'], flush=True)
    cold, warm = outputs
    require(warm['linear']['improved_starts'] > 0 and warm['linear']['iterations'] < cold['linear']['iterations'],
            'No linear solve improvement')
    require(len(cold['trials']) == len(warm['trials']), 'Search sequence changed')
    # On this symmetric strip, two equally hot mirror cells can exchange
    # rank at machine precision. Compare every control volume in every trial.
    error = float(abs(np.subtract(*states)).max())
    print('Full native trial comparison', error, 'K', flush=True)
    require(error < 1.e-6, 'Native thermal fields changed')
    for a, b in zip(cold['trials'], warm['trials']):
        require(abs(a['current_A']-b['current_A']) < 1.e-5 and abs(a['peak_C']-b['peak_C']) < 1.e-4
                and a['exceeded'] == b['exceeded'], 'Nonlinear trial changed')
    print('Two-via thermal search and CG initial-guess checks passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--refine-from', type=Path, nargs='+')
    parser.add_argument('--grid', choices=STEPS)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--no-history', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test or len(sys.argv) == 1:
        self_test()
        return
    if not (args.pilot and args.grid and args.report):
        parser.error('Requires --pilot, --grid and --report')
    out = dict(status='unverified', formal_pass=False, ampacity_verified=False, reference_stable=None)
    with args.report.open('x', encoding='utf-8') as stream:
        def save():
            content = json.dumps(out, indent=2, allow_nan=False, ensure_ascii=False)
            stream.seek(0)
            stream.write(content+'\n')
            stream.truncate()
            stream.flush()
        try:
            save()
            study(args.pilot, args.grid, out, save, refine_from=args.refine_from, history=not args.no_history)
        except (v24.Unverified, memory.MemoryGuardError, MemoryError, ValueError) as exc:
            out.update(status='unverified', reason=str(exc) or type(exc).__name__,
                       budget_refused=isinstance(exc, (memory.MemoryGuardError, MemoryError)))
            print(out['reason'], file=sys.stderr)
            sys.exit(2)
        finally:
            save()


if __name__ == '__main__':
    main()
