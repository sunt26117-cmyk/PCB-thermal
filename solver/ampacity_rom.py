"""Opt-in, fixed-operator ampacity search with independent full-order endpoints."""

import math

import numpy as np

from coupled_rom import _Session, _current, _eligible, _ERRORS
from electrical.ampacity_proposal import propose
from thermal_rom_cache import operator_key


class _Trial(_Session):
    """Keep projection/clock state local to one cold-start Picard trajectory."""

    def __init__(self, owner, full):
        super().__init__()
        self.owner, self.full = owner, full
        self.attempted = False

    def start(self, K, C):
        owner = self.owner
        if not owner.started:
            owner.started = True
            owner.start(K, C)
        elif owner.model is not None and owner.op != operator_key(K, C):
            owner.model = None
            owner.diag['reason'] = '试算热算子发生变化，已停用降阶'
        self.model = owner.model
        self.warm = not self.full

    def predict(self, *args, **kwargs):
        if self.full or self.model is None or not self.model.rank:
            return None
        self.attempted = True
        return super().predict(*args, **kwargs)


def _consistent(row, drop_limit):
    try:
        if not all(math.isfinite(row[k]) for k in ('peak_C', 'limit_C', 'margin_K', 'max_drop_mV')):
            return False
        failed = (row['margin_K'] < 0 or (drop_limit is not None and row['max_drop_mV'] > drop_limit)
                  or row.get('first_exceeded') is not None)
        return (row['max_drop_mV'] >= 0 and isinstance(row['exceeded'], (bool, np.bool_))
                and bool(row['exceeded']) == failed)
    except (KeyError, TypeError, ValueError):
        return False


def _bounds(rows):
    lo = max((r['current_A'] for r in rows if not r['exceeded']), default=None)
    hi = min((r['current_A'] for r in rows if r['exceeded']), default=None)
    return lo, hi


def _next(rows, rated, ceiling, tol, drop_limit, remaining):
    """Pick a scouting point or one side of a narrow verification interval."""
    lo, hi = _bounds(rows)
    if len(rows) == 1:
        return min(ceiling, rated or ceiling/10), False
    if hi is not None and hi-lo <= tol:
        # A projected point cannot serve as an endpoint. Replay in full.
        for row in rows:
            if row['method'] == 'reduced' and row['current_A'] in (lo, hi):
                return row['current_A'], True
    pred = propose(rows, ceiling, tol, drop_limit)
    if pred:
        center, kind = pred
        if center == ceiling and hi is None:
            return ceiling, True
        if len(rows) == 2 and kind == 'temperature' and remaining > 2 and lo < center < (hi or ceiling):
            # The initial I² estimate ignores temperature-dependent losses.
            return center, False
        # Avoid a sequence of lower proposals asymptotic to the same
        # current. Once one verified side is nearby, test the opposite side
        # within tolerance of that exact sample.
        if center-lo <= .65*tol and any(r['current_A'] == lo and r['method'] == 'full' for r in rows):
            return min(lo+.95*tol, ceiling), True
        if hi is not None and hi-center <= .65*tol and any(
                r['current_A'] == hi and r['method'] == 'full' for r in rows):
            return hi-.95*tol, True
        pair = (center-.45*tol, center+.45*tol)
        if all(r['method'] == 'full' and not r['exceeded'] for r in rows[-2:]):
            pair = pair[::-1]
        for candidate in pair:
            if lo+.05*tol < candidate < (hi or ceiling)-.05*tol:
                return candidate, True
    return (.5*(lo+hi) if hi is not None else min(ceiling, 2*lo)), remaining <= 2


class Search(_Session):
    """Only the basis is shared. Keep provisional rows out of certified bounds."""

    def __init__(self, project, net, budget):
        super().__init__()
        reason = _eligible(project, net, None)
        if budget < 5:
            reason = reason or '试算预算较小，沿用全阶搜索'
        self.enabled = not reason
        self.budget = budget
        self.started = False
        self.mixed = hasattr(net, 'mixed_backend')
        self.diag.update(kind='ampacity', verified_bounds=False, reason=reason or '',
                         full_trials=0, reduced_trials=0, discarded=0)

    def trial(self, evaluate, current, full):
        session = _Trial(self, full)
        token = _current.set(session)
        try:
            result = evaluate(current)
        except (ArithmeticError, ValueError) as exc:
            if not session.attempted:
                raise
            if self.mixed:
                from electrical.mixed_dc import ConnectivityError
                if isinstance(exc, ConnectivityError):
                    raise
            result = dict(resolved=False, exceeded=None, status='降阶试算异常')
        finally:
            _current.reset(token)
        diag, part = self.diag, session.diag
        if not getattr(session, 'steady_converged', True):
            # Pulse verdicts use their own time trajectory. An incomplete
            # reference must not train this or any subsequent search.
            self.model = None
            diag['reason'] = '脉冲前置稳态未收敛，已停用降阶且不写缓存'
            if session.attempted:
                result = dict(resolved=False, exceeded=None, status=diag['reason'])
        for key in ('full_solves', 'reduced_solves', 'rejected', 'build_s', 'solve_s'):
            diag[key] += part[key]
        for key in ('max_relative_residual', 'max_diagonal_correction_K'):
            diag[key] = max(diag[key], part[key])
        if 'setup_reused' in part:
            diag['setup_reused'] = part['setup_reused']
        if session.model is None:
            self.model = None
            diag['reason'] = diag['reason'] or part['reason']
        return dict(result, current_A=current, method='reduced' if session.attempted else 'full')

    def run(self, evaluate, trials, ceiling, tolerance, rated, drop_limit):
        # Keep all attempts in the audit log. Only the most recent result per
        # current participates in proposals, and only full results certify.
        samples = {}
        lo = hi = None
        current, full = 0., True
        suspect = None
        for step in range(self.budget):
            row = self.trial(evaluate, current, full or current == ceiling)
            invalid = row['resolved'] and not _consistent(row, drop_limit)
            if invalid:
                row = dict(current_A=current, method=row['method'], resolved=False, exceeded=None,
                           status='限值或热响应数据无效')
            trials.append(row)
            if not row['resolved']:
                self.model = None
                self.diag['reason'] = '试算未收敛，未写入降阶缓存'
                if row['method'] == 'reduced':
                    full = True
                    continue
                # If the initial drive is far above the physical range,
                # back off like the legacy solver. A failed verification of
                # an existing proposal cannot certify a boundary.
                if (not invalid and lo is not None and hi is None and current-lo > tolerance
                        and all(r['method'] == 'full' for r in samples.values())):
                    suspect = current
                    current, full = .5*(lo+suspect), True
                    continue
                return 'undetermined', '全阶试算数据无效、未收敛或触发熔断', lo, hi

            old = samples.get(current)
            samples[current] = row
            confirmed = {i: r for i, r in samples.items() if r['method'] == 'full'}
            lo, hi = _bounds(confirmed.values())
            if hi == 0.:
                return 'background_exceeded', '零电流背景已超限', None, hi
            if hi is not None and lo >= hi:
                return 'undetermined', '发现非单调响应', None, None
            a, b = _bounds(samples.values())
            if ((old and old['exceeded'] != row['exceeded']) or (b is not None and a >= b)):
                # A projected decision disagreed with a replay or another
                # observation. Discard *all* provisional bounds, not just one.
                self.diag['discarded'] += len(samples)-len(confirmed) + int(old is not None)
                samples = confirmed
                self.model = None
                self.diag['reason'] = '预测与复核不一致，已丢弃预测并改为全阶搜索'
            if lo == ceiling:
                return 'ceiling_reached', '搜索上界内尚未超限', lo, None
            if hi is not None and hi-lo <= tolerance:
                return 'bracketed', '全阶复核通过，已满足电流容差', lo, hi
            if suspect is not None and hi is None:
                if suspect-lo <= tolerance:
                    return 'undetermined', '试算未收敛，无法确认超限上界', lo, hi
                current, full = .5*(lo+suspect), True
            else:
                current, full = _next(list(samples.values()), rated, ceiling, tolerance,
                                      drop_limit, self.budget-step-1)
        return 'undetermined', '已达到试算次数上限，未取得全阶通过和超限区间', lo, hi

    def finish(self, bounds):
        diag = self.diag
        for row in bounds['trials']:
            diag[row.setdefault('method', 'full') + '_trials'] += 1
        diag['verified_bounds'] = bounds['status'] == 'bracketed'
        if self.model is not None and bounds['status'] in ('bracketed', 'ceiling_reached'):
            try:
                self.publish()
            except _ERRORS:
                diag['reason'] = '未能保存热基底，保留全阶复核结果'
        if not diag['active'] and not diag['reason']:
            diag['reason'] = '搜索未取得可复用的降阶结果'
        bounds['thermal_rom'] = diag
