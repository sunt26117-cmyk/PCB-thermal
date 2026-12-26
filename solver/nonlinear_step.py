"""Implicit midpoint and backward Euler integration for PCB electrothermal networks."""
import numpy as np
import scipy.sparse as sp

from pcbthermal import fvm
from physics_nonlinear import apply_nonlinear_state, eval_component_powers
from thermal_ports import Bordered, extend


def thermal_status(peak_C, config):
    limit = float(config.get('tLimitC', 175.0))
    if not np.isfinite(peak_C):
        raise ValueError('温度出现非有限值，已停止求解，请检查热失控风险')
    if peak_C > limit + 50:
        return 'thermal_runaway_risk'
    if peak_C > limit:
        return 'limit_exceeded'
    return None


class SteadyGuard:
    """Shared steady-state damping and positive-feedback stop criterion."""

    def __init__(self, config, base_power):
        self.config = config
        self.base_power = base_power
        self.relax = float(config.get('relax', 0.5))
        self.previous = np.inf
        self.growth = 0

    def check(self, iteration, delta, power, peak):
        status = thermal_status(peak, self.config)
        # The first radiation estimate uses cold surfaces. A temperature
        # overshoot alone does not establish positive power feedback.
        if status == 'thermal_runaway_risk' and not np.any(power > self.base_power):
            status = 'limit_exceeded'
        if iteration > 3 and delta > 1.15 * self.previous:
            self.growth += 1
            self.relax = max(0.15, 0.7 * self.relax)
        else:
            self.growth = 0
        self.previous = delta
        if self.growth >= 6 and np.any(power > 1.5 * self.base_power):
            return 'thermal_runaway_risk'
        return status


def _energy_meter(ground, idx_I, idx_B, K_IB, board_size):
    """Count each crossing link once, positive out of I. Shared nodes store no energy in I."""
    ambient = ground[idx_I]
    links = K_IB.tocoo()
    cut = idx_B[links.col] < board_size

    def measure(source, interior, boundary, storage=0.0):
        flows = -links.data * (interior[links.row] - boundary[links.col])
        q_cut = float(flows[cut].sum())
        shared = float(flows[~cut].sum())
        loss = float(ambient @ interior)
        power = float(source.sum())
        return dict(input_W=power, ambient_W=loss, cut_W=q_cut, shared_W=shared,
                    storage_W=float(storage), error_W=power - loss - q_cut - shared - float(storage))

    return measure


class PicardStepper:
    """One instance per transient pass. Internal retries preserve requested output times."""

    def __init__(self, net, base, data, unit, aux, interior=None, boundary=None, master=None):
        self.net = net
        self.base = base
        self.data = data
        self.cfg = data['nonlinear']
        self.ambient = float(data['ambient'])
        self.unit = unit
        self.aux = aux
        self.interior = interior
        self.boundary = boundary
        self.master = master
        self.fixed_matrix = not (self.cfg.get('autoNaturalConv')
                                 or (self.cfg.get('copperK') or {}).get('enabled')
                                 or (self.cfg.get('radiation') or {}).get('enabled'))
        self.system = None
        self.factor = None
        self.factor_scale = None
        self.log = dict(steps=0, iterations=0, max_iterations=0, subdivisions=0,
                        factorizations=0, peak_C=self.ambient, peak_time_s=0.0,
                        max_dT_K=0., max_dP_pct=0., max_residual_W=0., max_balance_W=0.)

    def _assemble(self, state, scale, forced):
        temp = state + self.ambient
        net = self.net
        layers = temp[:self.unit.shape[0]].reshape(net.nl, net.ny, net.nx)[:net.problem.board.layers]
        if self.system is None or not self.fixed_matrix:
            apply_nonlinear_state(
                net, self.base, layers, self.data, master_board=self.master,
                shell_in_C=temp[self.aux['Shell_in']] if 'Shell_in' in self.aux else None,
                air_C=temp[self.aux['Air']] if 'Air' in self.aux else None)
            info = dict(w=net.problem.board.width * 1000, h=net.problem.board.height * 1000, notes=[])
            K, C, Q, ground, _, border = extend(net, self.data, self.unit.copy(), info)
            cross = None
            if self.interior is not None:
                rows = K.tocsr()[self.interior]
                K = rows[:, self.interior]
                cross = rows[:, self.boundary]
                C = C[self.interior]
                Q = Q[self.interior]
                border = 0
            self.system = K, C, Q, ground, border, cross
        power, _, _ = eval_component_powers(self.data['sources'], self.cfg.get('powerModels'),
                                            temp, self.unit, self.aux, self.ambient)
        power *= scale
        if forced is not None:
            indices, values = forced
            power[indices] = values
        K, C, Q, ground, border, cross = self.system
        return K, C, Q @ power, ground, border, power, cross

    def _solve(self, matrix, rhs, border, factor_scale):
        # Reuse a nearby factor only as a preconditioner. Check the current system.
        if self.factor is not None and self.factor_scale == factor_scale:
            solution = np.zeros_like(rhs)
            residual = rhs
            for _ in range(6):
                solution += self.factor.solve(residual[:, None])[:, 0]
                residual = rhs - matrix @ solution
                if np.linalg.norm(residual, 1) < 1e-10:
                    return solution
        self.factor = None
        self.factor = Bordered(matrix, border) if border else fvm.lu_factor(matrix)
        self.factor_scale = factor_scale
        self.log['factorizations'] += 1
        return self.factor.solve(rhs[:, None])[:, 0]

    def advance(self, before, start, dt, scale, startup=False, boundary_at=None, forced=None):
        if startup:
            return self._split(before, start, dt, scale, boundary_at, forced, 0, 1.)
        return self._step(before, start, dt, scale, boundary_at, forced, 0, 0.5)

    def _split(self, before, start, dt, scale, boundary_at, forced, depth, weight):
        mid, p1, first = self._step(before, start, dt/2, scale, boundary_at, forced, depth, weight)
        end, p2, second = self._step(mid, start + dt/2, dt/2, scale, boundary_at, forced, depth, weight)
        return end, (p1 + p2) / 2, {k: (first[k] + second[k]) / 2 for k in first}

    def _step(self, before, start, dt, scale, boundary_at, forced, depth, weight):
        cfg = self.cfg
        idx = slice(None) if self.interior is None else self.interior
        guess = before.copy()
        if boundary_at is not None:
            guess[self.boundary] = boundary_at(start + dt)
        previous_power = None
        previous_delta = np.inf
        for iteration in range(1, max(1, int(cfg.get('maxIter', 50))) + 1):
            self.log['iterations'] += 1
            film_state = (1 - weight) * before + weight * guess
            K, C, source, ground, border, power, cross = self._assemble(film_state, scale, forced)
            # Solve for the temperature increment to avoid cancellation at very small dt.
            rhs = source - K @ before[idx]
            if cross is not None:
                rhs -= cross @ film_state[self.boundary]
            matrix = (sp.diags(C / dt) + weight * K).tocsc()
            increment = self._solve(matrix, rhs, border, dt * weight)
            candidate = before[idx] + increment
            peak = float(candidate.max()) + self.ambient
            status = thermal_status(peak, cfg)
            delta = float(np.max(np.abs(candidate - guess[idx])))
            dp = (np.inf if previous_power is None else
                  float(np.max(np.abs(power - previous_power) / np.maximum(np.abs(power), 1e-6))))
            if status == 'thermal_runaway_risk':
                break
            if not np.isfinite(delta) or not np.isfinite(power).all():
                raise ValueError('瞬态迭代出现非有限温度或功耗，已停止求解')
            if delta <= float(cfg.get('tolT', 0.02)) and dp <= float(cfg.get('tolP', 0.001)):
                guess[idx] = candidate
                average = before[idx] + weight * increment
                storage = float(C @ increment / dt)
                if cross is None:
                    loss = float(ground @ average)
                    budget = dict(input_W=float(source.sum()), ambient_W=loss, storage_W=storage,
                                  error_W=float(source.sum()) - loss - storage)
                else:
                    meter = _energy_meter(ground, idx, self.boundary, cross, self.unit.shape[0])
                    budget = meter(source, average, film_state[self.boundary], storage)
                log = self.log
                log['steps'] += 1
                log['max_iterations'] = max(log['max_iterations'], iteration)
                log['max_dT_K'] = max(log['max_dT_K'], delta)
                log['max_dP_pct'] = max(log['max_dP_pct'], 100 * dp)
                log['max_residual_W'] = max(log['max_residual_W'], float(np.max(abs(matrix @ increment - rhs))))
                if 'worst_step' not in log or abs(budget['error_W']) > log['max_balance_W']:
                    log['max_balance_W'] = abs(budget['error_W'])
                    log['worst_step'] = dict(t_s=start + dt, **budget)
                if peak > log['peak_C']:
                    log.update(peak_C=peak, peak_time_s=start + dt)
                return guess, power, budget
            relax = float(cfg.get('relax', 0.5)) if delta > previous_delta else 1.
            guess[idx] += relax * (candidate - guess[idx])
            previous_delta, previous_power = delta, power
        if depth >= 3 or int(cfg.get('maxIter', 50)) < 2:
            reason = '热失控风险' if status == 'thermal_runaway_risk' else '瞬态 Picard 未收敛'
            power_change = f'{100 * dp:.4g}%' if np.isfinite(dp) else '尚无相邻迭代'
            raise ValueError(f'{reason}，t={start + dt:.8g} s，峰值 {peak:.3f} °C，'
                             f'ΔT={delta:.4g} K，ΔP={power_change}')
        self.log['subdivisions'] += 1
        return self._split(before, start, dt, scale, boundary_at, forced, depth + 1, weight)
