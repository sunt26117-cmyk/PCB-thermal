"""Accepted-substep event detection and safeguarded Brent rollback for exact limit-crossing time."""
import math
import numpy as np
from scipy.optimize import brentq


EVENT_PRESETS = {
    'off': dict(enabled=False, time_tol_s=1e-2, temp_tol_K=0.5, max_evals=0, midpoint_check=False),
    'fast': dict(enabled=True, time_tol_s=1e-2, temp_tol_K=0.5, max_evals=5, midpoint_check=True),
    'engineering': dict(enabled=True, time_tol_s=1e-3, temp_tol_K=0.1, max_evals=12, midpoint_check=True),
    'high': dict(enabled=True, time_tol_s=1e-4, temp_tol_K=0.02, max_evals=20, midpoint_check=True),
}


def resolve_event_config(cfg, default_mode='engineering'):
    """Normalize event locator configuration from project['electrical']."""
    raw = (cfg or {}).get('event_locator')
    if raw is False:
        mode = 'off'
        overrides = {}
    elif isinstance(raw, str):
        mode = raw.lower()
        overrides = {}
    elif isinstance(raw, dict):
        if raw.get('enabled') is False:
            mode = 'off'
        else:
            mode = str(raw.get('mode', default_mode)).lower()
        overrides = raw
    else:
        mode = str((cfg or {}).get('event_mode', default_mode)).lower()
        overrides = {}
    if mode not in EVENT_PRESETS:
        mode = default_mode
    out = dict(EVENT_PRESETS[mode], mode=mode)
    if 'time_tol_s' in overrides and overrides['time_tol_s'] is not None:
        out['time_tol_s'] = max(1e-6, float(overrides['time_tol_s']))
    if 'temp_tol_K' in overrides and overrides['temp_tol_K'] is not None:
        out['temp_tol_K'] = max(1e-4, float(overrides['temp_tol_K']))
    if 'max_evals' in overrides and overrides['max_evals'] is not None:
        out['max_evals'] = max(0, min(40, int(overrides['max_evals'])))
    if 'midpoint_check' in overrides:
        out['midpoint_check'] = bool(overrides['midpoint_check'])
    if out['max_evals'] == 0:
        out['enabled'] = False
    return out


class _BrentEarlyStop(Exception):
    """Internal control-flow signal when tolerance or evaluation budget is met."""


class ExceedanceTracker:
    """Monitors every accepted substep and refines the earliest limit crossing via local rollback."""

    def __init__(self, load, aux_map, config=None):
        self.load = load
        self.aux_map = aux_map or {}
        self.cfg = resolve_event_config(config)
        self.net = load.net
        self.board_size = getattr(self.net, 'board_size',
                                  self.net.problem.board.layers * self.net.ny * self.net.nx)
        self.tj_nodes = [
            (name[3:], int(idx), float(load.tj_limits.get(name[3:], load.limit)))
            for name, idx in self.aux_map.items()
            if name.startswith('Tj_')
        ]
        self.substeps_accepted = 0
        self.first = None

    def _board_location(self, idx):
        n = self.net
        if hasattr(n, 'mesh'):
            return n.location(idx, self.load.circuit.barrels)
        layer, row, col = np.unravel_index(int(idx), (n.problem.board.layers, n.ny, n.nx))
        vias = [
            i for i, via, _ in self.load.circuit.barrels
            if min(n.nx - 1, int(via.x / n.dx)) == col and min(n.ny - 1, int(via.y / n.dy)) == row
        ]
        return dict(
            kind='board',
            layer=int(layer) + 1,
            x_mm=float((col + 0.5) * n.dx * 1000.0),
            y_mm=float((row + 0.5) * n.dy * 1000.0),
            via_indices_in_cell=vias,
        )

    def evaluate_thermal(self, state):
        """Return (min_margin_K, info_dict) across all board nodes and Cauer junctions."""
        amb = self.load.ambient
        limit = self.load.limit
        board_t = state[:self.board_size] + amb
        idx = int(np.argmax(board_t))
        temp = float(board_t[idx])
        margin = limit - temp
        info = dict(
            constraint='temperature',
            kind='board',
            node_idx=idx,
            temperature_C=temp,
            limit_C=limit,
            margin_K=margin,
        )
        for name, k, tj_lim in self.tj_nodes:
            tj = float(state[k] + amb)
            tj_margin = tj_lim - tj
            if tj_margin < margin:
                margin = tj_margin
                info = dict(
                    constraint='temperature',
                    kind='junction',
                    name=name,
                    node_idx=k,
                    temperature_C=tj,
                    limit_C=tj_lim,
                    margin_K=tj_margin,
                )
        return margin, info

    def evaluate_drop(self, state, scale):
        """Return (margin_mV, drop_mV) without mutating JouleLoad history or last-step cache."""
        if not scale or self.load.drop_limit >= 1e11:
            return math.inf, 0.0
        current = self.load.current * float(scale)
        if not current:
            return math.inf, 0.0
        drop = self.load.circuit.probe_drop(current, state, self.load.ambient)
        return self.load.drop_limit - drop, drop

    def _finalize_record(self, info, time_s, bracket_s, linear_s, method, evals):
        rec = dict(
            constraint=info['constraint'],
            time_s=float(time_s),
            bracket_s=[float(bracket_s[0]), float(bracket_s[1])],
            linear_estimate_s=None if linear_s is None else float(linear_s),
            method=method,
            mode=self.cfg['mode'],
            evaluations=int(evals),
            time_tol_s=float(self.cfg['time_tol_s']),
        )
        if info['constraint'] == 'temperature':
            if info['kind'] == 'board':
                rec.update(self._board_location(info['node_idx']))
            else:
                rec.update(kind='junction', name=info['name'])
            rec['temperature_C'] = float(info['temperature_C'])
            rec['limit_C'] = float(info['limit_C'])
        else:
            rec['drop_mV'] = float(info['drop_mV'])
            rec['drop_limit_mV'] = float(self.load.drop_limit)
        return rec

    def _predict_earliest_thermal_crossing(self, before, after, t0, dt):
        """Vectorized per-node & per-junction crossing scan to handle hotspot switching."""
        amb = self.load.ambient
        limit = self.load.limit
        m0 = limit - (before[:self.board_size] + amb)
        m1 = limit - (after[:self.board_size] + amb)
        crossed = (m0 >= 0.0) & (m1 < 0.0)
        best_frac = math.inf
        best_info = None
        if np.any(crossed):
            denom = m0[crossed] - m1[crossed]
            fracs = np.where(denom > 0.0, m0[crossed] / denom, 0.0)
            local_min = int(np.argmin(fracs))
            node_idx = int(np.flatnonzero(crossed)[local_min])
            best_frac = float(fracs[local_min])
            best_info = dict(
                constraint='temperature',
                kind='board',
                node_idx=node_idx,
                temperature_C=float(after[node_idx] + amb),
                limit_C=limit,
                margin_K=float(m1[node_idx]),
            )
        for name, k, tj_lim in self.tj_nodes:
            jm0 = tj_lim - float(before[k] + amb)
            jm1 = tj_lim - float(after[k] + amb)
            if jm0 >= 0.0 and jm1 < 0.0:
                frac = jm0 / (jm0 - jm1) if (jm0 - jm1) > 0.0 else 0.0
                if frac < best_frac:
                    best_frac = float(frac)
                    best_info = dict(
                        constraint='temperature',
                        kind='junction',
                        name=name,
                        node_idx=k,
                        temperature_C=float(after[k] + amb),
                        limit_C=tj_lim,
                        margin_K=float(jm1),
                    )
        if best_info is None:
            return None, None
        return t0 + max(0.0, min(1.0, best_frac)) * dt, best_info

    def _refine_interval(self, stepper, before, t0, dt, scale, weight, boundary_at, forced,
                         kind, m0, m1, end_info, linear_t):
        """Safeguarded Brent root-finding via read-only stepper.probe_step rollback."""
        time_tol = self.cfg['time_tol_s']
        val_tol = self.cfg['temp_tol_K'] if kind == 'temperature' else max(1e-3, 1e-4 * self.load.drop_limit)
        max_evals = self.cfg['max_evals']
        if not self.cfg['enabled'] or dt <= time_tol or max_evals <= 0:
            return self._finalize_record(end_info, t0 + dt, (t0, t0 + dt), linear_t, 'substep_sample', 0)

        # Keep tightest verified bracket [lo_tau, hi_tau] with margin(lo) >= 0 and margin(hi) < 0.
        state = dict(
            evals=0,
            lo_tau=0.0,
            hi_tau=float(dt),
            lo_val=float(m0),
            hi_val=float(m1),
            best_tau=float(dt),
            best_abs=abs(float(m1)),
            best_info=end_info,
            hi_info=end_info,
        )

        def eval_at(tau):
            if tau <= 0.0:
                return float(m0)
            if tau >= dt:
                return float(m1)
            if state['evals'] >= max_evals:
                raise _BrentEarlyStop()
            state['evals'] += 1
            trial = stepper.probe_step(before, t0, tau, scale, weight, boundary_at=boundary_at, forced=forced)
            if kind == 'temperature':
                val, info = self.evaluate_thermal(trial)
            else:
                val, drop = self.evaluate_drop(trial, scale)
                info = dict(constraint='drop', drop_mV=drop)
            if val >= 0.0:
                if tau > state['lo_tau']:
                    state['lo_tau'] = float(tau)
                    state['lo_val'] = float(val)
            else:
                if tau < state['hi_tau']:
                    state['hi_tau'] = float(tau)
                    state['hi_val'] = float(val)
                    state['hi_info'] = info
            if abs(val) < state['best_abs']:
                state['best_abs'] = abs(val)
                state['best_tau'] = float(tau)
                state['best_info'] = info
            if (state['hi_tau'] - state['lo_tau']) <= time_tol:
                raise _BrentEarlyStop()
            if abs(val) <= val_tol and state['evals'] < max_evals:
                step = max(0.5 * time_tol, 1e-9 * dt)
                other_tau = min(dt, tau + step) if val >= 0.0 else max(0.0, tau - step)
                if 0.0 < other_tau < dt and abs(other_tau - tau) > 0.0:
                    state['evals'] += 1
                    trial2 = stepper.probe_step(before, t0, other_tau, scale, weight,
                                                boundary_at=boundary_at, forced=forced)
                    if kind == 'temperature':
                        val2, info2 = self.evaluate_thermal(trial2)
                    else:
                        val2, drop2 = self.evaluate_drop(trial2, scale)
                        info2 = dict(constraint='drop', drop_mV=drop2)
                    if val2 >= 0.0:
                        if other_tau > state['lo_tau']:
                            state['lo_tau'] = float(other_tau)
                            state['lo_val'] = float(val2)
                    else:
                        if other_tau < state['hi_tau']:
                            state['hi_tau'] = float(other_tau)
                            state['hi_val'] = float(val2)
                            state['hi_info'] = info2
                    if abs(val2) < state['best_abs']:
                        state['best_abs'] = abs(val2)
                        state['best_tau'] = float(other_tau)
                        state['best_info'] = info2
                    if (state['hi_tau'] - state['lo_tau']) <= time_tol:
                        raise _BrentEarlyStop()
            return float(val)

        # Probe the Level-2 linear estimate first to immediately shrink the bracket.
        if linear_t is not None:
            guess_tau = max(1e-9 * dt, min((1.0 - 1e-9) * dt, linear_t - t0))
            try:
                eval_at(guess_tau)
            except _BrentEarlyStop:
                pass

        # Run scipy.optimize.brentq strictly inside the shrunken verified bracket.
        if (state['hi_tau'] - state['lo_tau']) > time_tol and state['evals'] < max_evals:
            try:
                brentq(
                    eval_at,
                    state['lo_tau'],
                    state['hi_tau'],
                    xtol=time_tol,
                    rtol=1e-9,
                    maxiter=max_evals,
                )
            except (_BrentEarlyStop, ValueError):
                pass

        # Report crossing time inside the verified bracket, preferring the tightest root estimate.
        if state['best_abs'] <= val_tol:
            tau_star = state['best_tau']
            info_star = state['best_info']
        else:
            # Linear interpolation inside the final tight verified bracket [lo_tau, hi_tau].
            denom = state['lo_val'] - state['hi_val']
            frac = state['lo_val'] / denom if denom > 0.0 else 0.5
            tau_star = state['lo_tau'] + max(0.0, min(1.0, frac)) * (state['hi_tau'] - state['lo_tau'])
            info_star = state['hi_info']
        return self._finalize_record(
            info_star,
            t0 + tau_star,
            (t0 + state['lo_tau'], t0 + state['hi_tau']),
            linear_t,
            'brentq_rollback',
            state['evals'],
        )

    def on_accept(self, stepper, before, after, t0, dt, scale, weight, boundary_at=None, forced=None):
        """Called by PicardStepper._step() ONLY when a substep converges and is accepted."""
        self.substeps_accepted += 1
        powered = bool(scale)

        # Update load peak/margin across every accepted substep (not just outer steps).
        m1_t, info1_t = self.evaluate_thermal(after)
        self.load._record_substep_thermal(after, t0 + dt, m1_t, info1_t)

        m1_v, drop1 = self.evaluate_drop(after, scale)
        self.load.drop = max(self.load.drop, drop1)
        if self.first is not None:
            return

        m0_t, info0_t = self.evaluate_thermal(before)
        self.load._record_substep_thermal(before, t0, m0_t, info0_t)
        m0_v, drop0 = self.evaluate_drop(before, scale)
        self.load.drop = max(self.load.drop, drop0)

        candidates = []
        midpoint = None
        check_mid = self.cfg['enabled'] and self.cfg['midpoint_check'] and dt > 2.*self.cfg['time_tol_s']
        mid_dt = .5 * dt
        # Other steppers may only implement the original probe protocol.
        # The accepted endpoint is never supplied to a Brent root trial.
        mid_options = dict(boundary_at=boundary_at, forced=forced)
        if getattr(stepper, '_tree_probe_cache', False):
            mid_options['midpoint_end'] = after

        # Case 1: Already exceeded at start of substep (e.g. step-change voltage drop or hot IC).
        if m0_t < 0.0:
            candidates.append((t0, self._finalize_record(info0_t, t0, (t0, t0), t0, 'step_start', 0)))
        elif m1_t < 0.0:
            linear_t, _ = self._predict_earliest_thermal_crossing(before, after, t0, dt)
            rec_t = self._refine_interval(
                stepper, before, t0, dt, scale, weight, boundary_at, forced,
                'temperature', m0_t, m1_t, info1_t, linear_t,
            )
            candidates.append((rec_t['time_s'], rec_t))
        elif check_mid:
            # Level-3 non-monotonic guard: check midpoint when near the limit or cooling back down.
            near_band = max(10.0, 0.25 * max(1.0, self.load.limit - self.load.ambient))
            if (min(m0_t, m1_t) <= near_band or m1_t > m0_t or
                    (powered and self.load.drop_limit < 1e11 and min(m0_v, m1_v) >= 0.)):
                midpoint = stepper.probe_step(before, t0, mid_dt, scale, weight, **mid_options)
                mm_t, infom_t = self.evaluate_thermal(midpoint)
                self.load._record_substep_thermal(midpoint, t0 + mid_dt, mm_t, infom_t)
                if mm_t < 0.0:
                    linear_t, _ = self._predict_earliest_thermal_crossing(before, midpoint, t0, mid_dt)
                    rec_t = self._refine_interval(
                        stepper, before, t0, mid_dt, scale, weight, boundary_at, forced,
                        'temperature', m0_t, mm_t, infom_t, linear_t,
                    )
                    candidates.append((rec_t['time_s'], rec_t))

        if powered and self.load.drop_limit < 1e11:
            drop_dt = dt
            if check_mid and min(m0_v, m1_v) >= 0.:
                if midpoint is None:
                    midpoint = stepper.probe_step(before, t0, mid_dt, scale, weight, **mid_options)
                mm_v, drop_mid = self.evaluate_drop(midpoint, scale)
                self.load.drop = max(self.load.drop, drop_mid)
                if mm_v < 0.:
                    m1_v, drop1, drop_dt = mm_v, drop_mid, mid_dt
            if m0_v < 0.0:
                info0_v = dict(constraint='drop', drop_mV=drop0)
                candidates.append((t0, self._finalize_record(info0_v, t0, (t0, t0), t0, 'step_start', 0)))
            elif m1_v < 0.0:
                info1_v = dict(constraint='drop', drop_mV=drop1)
                denom = m0_v - m1_v
                linear_v = t0 + (m0_v / denom if denom > 0.0 else 0.5) * drop_dt
                rec_v = self._refine_interval(
                    stepper, before, t0, drop_dt, scale, weight, boundary_at, forced,
                    'drop', m0_v, m1_v, info1_v, linear_v,
                )
                candidates.append((rec_v['time_s'], rec_v))

        if candidates:
            candidates.sort(key=lambda pair: pair[0])
            self.first = candidates[0][1]
            self.load.first = self.first
