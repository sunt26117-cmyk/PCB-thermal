"""Optional next-step control for a single continuous thermal load segment."""
import math

import numpy as np


class RetryStep(Exception):
    """A tentative Picard step needs a shorter interval."""


def _dc_snapshot(load):
    if hasattr(load.circuit, 'snapshot_trial'):
        return load.circuit.snapshot_trial(load)
    # Circuit.unit_voltage replaces these arrays/factors, never edits them
    # in place. A NetworkGroup shares its members even after a shallow copy.
    circuits = getattr(load.circuit, 'members', (load.circuit,))
    saved = [(c, c._factor, c._last_voltage, c._last_resistance, c._fixed) for c in circuits]
    power, drop = load.last_power, load.last_drop

    def restore():
        for c, factor, voltage, resistance, fixed in saved:
            c._factor, c._last_voltage, c._last_resistance, c._fixed = factor, voltage, resistance, fixed
        load.last_power, load.last_drop = power, drop

    return restore


class ThermalClock:
    # Curvature indicator, not an upper bound on Crank-Nicolson truncation error.
    target = .01

    max_halvings = 20
    max_attempts = 20000

    def __init__(self, log, reject=False, *, fast=False, estimate=False):
        # Explicit exploratory mode changes only the time-grid indicator.
        # Reject/retry mode, physical equations and linear tolerances stay fixed.
        self.fast = bool(fast and not reject)
        if self.fast:
            self.target = .075 if estimate is True else .025
        self.stats = log.setdefault('auto_time_step', dict(
            target_K=self.target, max_indicator_K=0., over_target=0, floor_hits=0, steps=0))
        self.slope = self.previous_dt = self.suggested = None
        self.subdivided = False
        self.reject = reject
        if reject and 'attempts' not in self.stats:
            self.stats.update(reject_over_target=True, indicator='temperature_curvature',
                              attempts=0, rejected=0, rejected_picard=0, rejected_iterations=0,
                              max_rejected_indicator_K=0., startup_checks=0)

    def intervals(self, start, end, base, snapshot_cap):
        limit = min(4*base, snapshot_cap if snapshot_cap is not None else math.inf)
        t = start
        while t < end:
            # The recommendation already includes growth from the last accepted
            # step. Do not multiply it again when the stage spacing doubles.
            h = self.suggested if self.suggested is not None else base
            if not self.reject and not self.subdivided and h < base/8:
                self.stats['floor_hits'] += 1
                h = base/8
            h = min(h, limit)
            remaining = end-t
            # An accepted stage tail can accumulate several hundred ulps when
            # the following quantised steps descend from that tail. Never grow
            # a proposal beyond the current segment or move a load switch.
            tol = 8*math.ulp(end)
            if self.fast:
                tol = max(tol, h*1.e-8)
                if h + 8*math.ulp(end) < remaining <= h + tol:
                    self.stats['rounded_stage_tails'] = self.stats.get('rounded_stage_tails', 0) + 1
            if remaining <= h + tol:
                h = remaining
            if not math.isfinite(h) or t+h <= t or self.stats['steps'] >= 20000:
                raise ValueError('自动时间步无法推进或超过 20000 步')
            yield h
            if self.reject:
                # advance() may have halved the proposal several times.
                h = self.previous_dt
            t = end if h == remaining else t+h

    def _measure(self, before, after, dt, midpoint=None):
        # Includes every thermal DOF (board, junctions and auxiliary nodes).
        slope = (after-before)/dt
        if midpoint is not None:
            # At a switch the old slope is discontinuous. Two BE half-steps
            # give a second difference on spacing dt/2. Multiply by two to
            # match the dt^2/2 curvature scale of successive equal full steps.
            indicator = 2.*float(np.max(np.abs((after-midpoint)-(midpoint-before))))
        elif self.slope is not None:
            indicator = float(np.max(np.abs(slope-self.slope))) * dt**2/(dt+self.previous_dt)
        else:
            indicator = None
        if indicator is not None and not math.isfinite(indicator):
            raise ValueError('自动时间步曲率指标非有限')
        return slope, indicator

    def accepted(self, before, after, dt, subdivided, *, projected=False):
        slope, indicator = self._measure(before, after, dt)
        if (projected and self.slope is not None and not subdivided
                and dt <= 1.e-9*self.previous_dt):
            # A floating-point stage tail may be ~1e-14 s. Dividing the
            # projected state error by that tail poisons the NEXT curvature.
            # Keep this step, its original indicator and recommendation. Use
            # the secant over both intervals for the next slope comparison.
            # A new load segment has a fresh clock, never span a switch.
            slope = (self.previous_dt*self.slope + (after-before))/(self.previous_dt+dt)
            self.stats['projected_tail_secants'] = self.stats.get('projected_tail_secants', 0) + 1
        self._commit(dt, subdivided, slope, indicator)

    def _commit(self, dt, subdivided, slope, indicator):
        factor = 1.
        if indicator is not None:
            self.stats['max_indicator_K'] = max(self.stats['max_indicator_K'], indicator)
            self.stats['over_target'] += int(indicator > self.target)
            # Quantize 0.8 * sqrt(target/indicator) for operator reuse.
            if self.slope is not None and indicator <= .16*self.target:
                factor = 2.
            elif indicator > self.target:
                factor = .5
        self.subdivided = subdivided
        self.suggested = dt * (.5 if subdivided else factor)
        self.slope, self.previous_dt = slope, dt
        self.stats['steps'] += 1

    def advance(self, stepper, before, start, dt, scale, startup):
        """Commit a CPU quadtree trial only after checking temperature curvature.

        This is a step-size heuristic, not a local truncation error bound.
        Logs of computational work include retries. Physical maxima, events,
        histories and accepted Picard iterations describe accepted steps only.
        """
        if startup:
            from pcbthermal import memory
            # One saved DC factor per rail and vector scratch for the two BE
            # half-steps and indicator. No extra thermal factor is retained.
            required = memory.process_rss_bytes() + stepper.joule.circuit.budget_bytes + 8*before.nbytes
            if not memory.check_desktop_budget('time_rollback', required)[0]:
                raise ValueError('自动时间步回滚超出内存预算')
        stats = self.stats
        for retry in range(self.max_halvings + 1):
            if stats['attempts'] >= self.max_attempts:
                raise ValueError('自动时间步含拒步达到试算次数上限')
            if start+dt <= start or (startup and not start < start+dt/2 < start+dt):
                raise ValueError('自动时间步拒步后无法推进')
            stats['attempts'] += 1
            outcome, reason = self._attempt(stepper, before, start, dt, scale, startup)
            if outcome is not None:
                return outcome
            stats['rejected'] += 1
            if retry == self.max_halvings:
                raise ValueError(f'{reason}，t={start:.9g} s，自动时间步连续减半仍未通过')
            dt *= .5

    def _attempt(self, stepper, before, start, dt, scale, startup):
        log = stepper.log
        # The clock, native and backend dictionaries track actual work. Only
        # top-level physical fields and worst_step are replaced during _step.
        trial = log.copy()
        restore = _dc_snapshot(stepper.joule)
        pending = []
        stepper.log = trial
        stepper._pending_accept = pending
        accepted = False
        try:
            try:
                after, power, _ = stepper.advance(before, start, dt, scale, startup)
            except RetryStep as exc:
                self.stats['rejected_picard'] += 1
                return None, str(exc)
            midpoint = pending[0][1] if startup else None
            slope, indicator = self._measure(before, after, dt, midpoint)
            if startup:
                self.stats['startup_checks'] += 1
            if indicator > self.target:
                self.stats['max_rejected_indicator_K'] = max(self.stats['max_rejected_indicator_K'], indicator)
                return None, f'温度曲率指标 {indicator:.6g} K 超标'
            accepted = True
        finally:
            stepper.log = log
            stepper._pending_accept = None
            if not accepted:
                restore()
                stepper._warm = None
                self.stats['rejected_iterations'] += trial['iterations'] - log['iterations']
                for key in ('factorizations', 'factor_retries', 'cg_iterations', 'cpu_linear_s',
                            'amg_setup_s', 'amg_setups', 'matrix_builds', 'matrix_reuses',
                            'fixed_flux_reuses', 'warm_starts', 'warm_retries'):
                    if key in trial:
                        log[key] = trial[key]
        del restore
        log.update(trial)
        self._commit(dt, False, slope, indicator)
        if stepper.on_accept is not None:
            # Event refinement can call probe_step, including a new DC solve.
            # Never allow a probe's cache to replace the accepted load state.
            restore = _dc_snapshot(stepper.joule)
            try:
                for args in pending:
                    stepper.on_accept(stepper, *args)
            finally:
                restore()
        return (after, power, dt), None
