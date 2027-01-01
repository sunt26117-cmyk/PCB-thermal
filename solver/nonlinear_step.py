"""Implicit midpoint and backward Euler integration for PCB electrothermal networks."""
import os

import numpy as np
import scipy.sparse as sp

from pcbthermal import fvm, memory
import progress
from physics_nonlinear import apply_nonlinear_state, eval_component_powers, table_feedback
from thermal_ports import Bordered, extend


EXTREME_TEMP_DEFAULT_C = 350.0


def fuse_temp_limit(config):
    limit = float((config or {}).get('tLimitC', 175.0))
    custom = (config or {}).get('runawayTempC')
    if custom is not None:
        val = float(custom)
        if np.isfinite(val):
            return val
    return max(EXTREME_TEMP_DEFAULT_C, limit + 100.0)


def is_fuse_status(status):
    return status in ('thermal_runaway_risk', 'extreme_temp_fuse')


def thermal_status(peak_C, config):
    cfg = config or {}
    limit = float(cfg.get('tLimitC', 175.0))
    fuse_limit = fuse_temp_limit(cfg)
    if not np.isfinite(peak_C):
        raise ValueError('温度出现非有限值，已触发熔断停止求解')
    if peak_C > fuse_limit:
        return 'extreme_temp_fuse'
    if peak_C > limit:
        return 'limit_exceeded'
    return None


def evaluate_verdict(peak_C, t_limit_C=175.0, converged=True, stop_reason='completed',
                     has_cauer_tj=False, fuse=False):
    limit = float(t_limit_C)
    tj_conclusion = 'available' if has_cauer_tj else '无结温结论'
    if peak_C is None or not np.isfinite(peak_C) or fuse or not converged:
        return dict(
            verdict='undetermined',
            verdict_label='无法判定',
            t_limit_C=round(limit, 2),
            peak_ref_C=None if (peak_C is None or not np.isfinite(peak_C)) else round(float(peak_C), 3),
            design_margin_K=None if (peak_C is None or not np.isfinite(peak_C)) else round(limit - float(peak_C), 3),
            stop_reason=stop_reason or ('extreme_temp_fuse' if fuse else 'not_converged'),
            has_cauer_tj=bool(has_cauer_tj),
            tj_conclusion=tj_conclusion,
        )
    peak = float(peak_C)
    margin = limit - peak
    exceeded = peak > limit
    return dict(
        verdict='exceeded' if exceeded else 'pass',
        verdict_label='超限' if exceeded else '通过',
        t_limit_C=round(limit, 2),
        peak_ref_C=round(peak, 3),
        design_margin_K=round(margin, 3),
        stop_reason=stop_reason or 'completed',
        has_cauer_tj=bool(has_cauer_tj),
        tj_conclusion=tj_conclusion,
    )


class SteadyGuard:
    """Shared steady-state damping and extreme-distortion / positive-feedback fuse."""

    def __init__(self, config, base_power):
        self.config = config or {}
        self.base_power = base_power
        self.relax = float(self.config.get('relax', 0.5))
        self.previous = np.inf
        self.growth = 0

    def check(self, iteration, delta, power, peak):
        status = thermal_status(peak, self.config)
        # Mere temperature overshoot above tLimitC (even > limit+50) never stops solving.
        # Only extreme unphysical overheating (sustained past iteration 1 or with power growth)
        # or confirmed positive-feedback divergence trips the early-stop fuse.
        if status == 'extreme_temp_fuse' and iteration <= 1 and not np.any(power > self.base_power):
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


def solve_steady_picard(initial_theta, base_power, nl_cfg, amb, step_fn, check_conv_fn=None, *, accept_candidate=False):
    """Shared steady-state Picard solver loop for both global board and local submodels.

    `step_fn(theta, iteration)` must return a dict with:
        theta_new (ndarray), powers (ndarray), meta (dict, optional)
    `check_conv_fn(theta, powers, dT, dP, step_info)` returns bool if extra balance check is needed.
    """
    cfg = nl_cfg or {}
    tol_T = float(cfg.get('tolT', 0.02))
    tol_P = float(cfg.get('tolP', 0.001))
    max_iter = max(1, int(cfg.get('maxIter', 50)))
    t_limit = float(cfg.get('tLimitC', 175.0))

    theta = initial_theta.copy()
    prev_p = np.asarray(base_power, dtype=float).copy()
    guard = SteadyGuard(cfg, prev_p)

    converged = False
    status = 'not_converged'
    last_dT = 0.0
    last_dP = 0.0
    max_T_C = float(np.max(theta) + amb) if theta.size else float(amb)
    iter_used = 0
    step_info = {}

    with fvm.factor_reuse():
        for it in range(1, max_iter + 1):
            iter_used = it
            step_info = step_fn(theta, it)
            theta_new = step_info['theta_new']
            powers = np.asarray(step_info['powers'], dtype=float)
            if not np.isfinite(theta_new).all() or not np.isfinite(powers).all():
                raise ValueError('稳态迭代出现非有限温度或功耗，已触发熔断停止求解')

            dT = float(np.max(np.abs(theta_new - theta)))
            dP = float(np.max(np.abs(powers - prev_p)) / max(float(np.max(np.abs(powers))), 1e-6))
            max_T_C = float(np.max(theta_new) + amb)
            last_dT, last_dP = dT, dP

            risk = guard.check(it, dT, powers, max_T_C)
            prev_p = powers

            if is_fuse_status(risk):
                # Keep the un-relaxed iterate that triggered the fuse so the
                # returned steady temperature field matches peak_C consistently.
                theta = theta_new
                status = risk
                converged = False
                break

            relax = guard.relax
            theta = relax * theta_new + (1.0 - relax) * theta
            # The fuse protects against the raw candidate. All normal reports
            # and limit decisions must describe the returned, relaxed state.
            max_T_C = float(np.max(theta) + amb)

            tol_ok = dT <= tol_T and dP <= tol_P
            extra_ok = True if check_conv_fn is None else bool(check_conv_fn(theta, powers, dT, dP, step_info))
            if tol_ok and extra_ok:
                # A conforming system has no deferred flux. Its last raw
                # iterate solves the accepted K and Q to linear tolerance.
                # Retain damping on every step before convergence.
                if accept_candidate:
                    if check_conv_fn is not None and not check_conv_fn(theta_new, powers, dT, dP, step_info):
                        continue
                    theta = theta_new
                    max_T_C = float(np.max(theta) + amb)
                converged = True
                status = 'limit_exceeded' if max_T_C > t_limit else 'converged'
                break

    return dict(
        theta=theta,
        powers=prev_p,
        iterations=iter_used,
        converged=converged,
        status=status,
        peak_C=max_T_C,
        max_dT_K=last_dT,
        rel_dP=last_dP,
        info=step_info,
    )


def advance_linear_cn_step(lu, C_vec, x_prev, Q_step, dt, startup=False,
                           B_mat=None, K_IB=None, b_prev=None, b_mid=None, b_next=None,
                           A_mat=None):
    """Shared linear Rannacher-2-half-step (startup) and Crank-Nicolson step for global/local systems."""
    is_col = x_prev.ndim == 2
    if is_col:
        c_over_dt = (C_vec / dt)[:, None]
        if startup:
            rhs_mid = c_over_dt * x_prev + 0.5 * Q_step
            mid = lu.solve(rhs_mid)
            rhs_end = c_over_dt * mid + 0.5 * Q_step
            x_next = lu.solve(rhs_end)
            res = 0.0
            if A_mat is not None:
                res = max(float(np.max(np.abs(A_mat @ mid - rhs_mid))),
                          float(np.max(np.abs(A_mat @ x_next - rhs_end))))
            return x_next, mid, res
        rhs = B_mat @ x_prev + Q_step
        x_next = lu.solve(rhs)
        res = float(np.max(np.abs(A_mat @ x_next - rhs))) if A_mat is not None else 0.0
        return x_next, x_prev, res

    c_over_dt = C_vec / dt
    if startup:
        rhs_mid = c_over_dt * x_prev + 0.5 * Q_step
        if K_IB is not None and b_mid is not None:
            rhs_mid = rhs_mid - 0.5 * (K_IB @ b_mid)
        mid = lu.solve(rhs_mid)
        rhs_end = c_over_dt * mid + 0.5 * Q_step
        if K_IB is not None and b_next is not None:
            rhs_end = rhs_end - 0.5 * (K_IB @ b_next)
        x_next = lu.solve(rhs_end)
        res = 0.0
        if A_mat is not None:
            res = max(float(np.max(np.abs(A_mat @ mid - rhs_mid))),
                      float(np.max(np.abs(A_mat @ x_next - rhs_end))))
        return x_next, mid, res

    rhs = B_mat @ x_prev + Q_step
    if K_IB is not None and b_prev is not None and b_next is not None:
        rhs = rhs - 0.5 * (K_IB @ (b_prev + b_next))
    x_next = lu.solve(rhs)
    res = float(np.max(np.abs(A_mat @ x_next - rhs))) if A_mat is not None else 0.0
    return x_next, x_prev, res


def _fixed_stage(K, C, dt, weight):
    """Share the canonical graph, never a previous step's numerical values."""
    if not sp.isspmatrix_csr(K) or K.dtype != np.float64 or not K.has_canonical_format:
        return None
    diag = K.diagonal()
    if not np.all(diag > 0):
        # setdiag would have to insert a missing entry into the shared graph.
        return None
    indices, indptr = K.indices.view(), K.indptr.view()
    indices.flags.writeable = indptr.flags.writeable = False
    matrix = sp.csr_matrix((weight * K.data, indices, indptr), shape=K.shape, copy=False)
    matrix.has_canonical_format = True
    diag *= weight
    diag += C / dt
    matrix.setdiag(diag)
    return matrix


def _copper_stage(K, C, dt, weight):
    """Build a new operator from this iteration's conductances, including both faces."""
    matrix = K.tocsr(copy=True)
    matrix.data *= weight
    matrix.setdiag(matrix.diagonal() + C / dt)
    return matrix


def _increment_prediction(history, iteration, initial):
    """Use the same Picard round of each accepted step for extrapolation."""
    latest = history[-1]
    if iteration == 1:
        if len(history) < 2:
            return None
        return 2.*latest[0] - history[0][0]
    if len(latest) < iteration:
        return None
    correction = latest[iteration-1] - latest[iteration-2]
    if len(history) == 2 and len(history[0]) >= iteration:
        older = history[0]
        correction += correction - (older[iteration-1] - older[iteration-2])
    return initial + correction


def _fixed_seed(matrix, rhs, initial, history, iteration):
    """Keep the existing seed unless extrapolation cuts the true residual by 15%."""
    try:
        candidate = _increment_prediction(history, iteration, initial)
        if candidate is not None:
            base = np.linalg.norm(rhs - matrix @ initial)
            if np.isfinite(base) and np.linalg.norm(rhs - matrix @ candidate) < .85*base:
                return candidate
    except (MemoryError, FloatingPointError):
        pass
    return None


def _midpoint_seed(matrix, rhs, before, after):
    """Fit a fraction of the accepted temperature change to the probe's own operator."""
    if after is None or after.shape != before.shape or rhs.shape != before.shape:
        return None
    try:
        change = after - before
        image = matrix @ change
        size = image @ image
        if size > 0. and np.isfinite(size):
            scale = np.clip((rhs @ image)/size, .5, 1.)
            if np.linalg.norm(rhs-scale*image) < .85*np.linalg.norm(rhs):
                return scale*change
    except (MemoryError, FloatingPointError):
        pass
    return None


def _probe_counts(stats):
    """One probe may reuse a private factor with counters from earlier probes."""
    return {k: stats.get(k, 0) for k in (
        'setups', 'calls', 'short_calls', 'diagonal_calls', 'team_samples',
    )}


def _record_probe_cpu(info, stats, before):
    # AMG, the short Jacobi trial and low-memory Jacobi have disjoint
    # acceptance counters. A rejected trial does not increment any of them.
    delta = {k: stats.get(k, 0) - old for k, old in before.items()}
    info['cpu_probe_factors'] += delta['setups']
    calls = delta['calls'] + delta['short_calls'] + delta['diagonal_calls']
    info['cpu_probe_native_calls'] = info.get('cpu_probe_native_calls', 0) + calls
    for key in ('short_calls', 'diagonal_calls'):
        if delta[key]:
            name = 'cpu_probe_' + key
            info[name] = info.get(name, 0) + delta[key]
    if delta['team_samples']:
        # Inner Schur setup columns, rejected solves and exact initial
        # guesses do not provide evidence for a physical Krylov solve.
        used = stats['min_observed_threads']
        info['cpu_probe_min_threads'] = min(info.get('cpu_probe_min_threads', used), used)
        info['cpu_probe_team_samples'] = info.get('cpu_probe_team_samples', 0) + delta['team_samples']
    if stats.get('fallback'):
        info['cpu_probe_fallback'] = stats.get('fallback_code', 'cpu')


class PicardStepper:
    """One instance per transient pass. Internal retries preserve requested output times."""

    def __init__(self, net, base, data, unit, aux, interior=None, boundary=None, master=None, joule=None,
                 on_accept=None, tree_backend=None, allow_warm_start=False, window_operator=None):
        self.joule = joule
        self.on_accept = on_accept
        self.net = net
        self.base = base
        self.data = data
        self.cfg = data['nonlinear']
        self.ambient = float(data['ambient'])
        self.unit = unit
        self.aux = aux
        self.interior = interior
        self.window_operator = window_operator
        self.interior_solve = self.interior_projection = None
        self.boundary = boundary
        self.master = master
        self.fixed_matrix = hasattr(net, 'mesh') or not (self.cfg.get('autoNaturalConv')
                                 or (self.cfg.get('copperK') or {}).get('enabled')
                                 or (self.cfg.get('radiation') or {}).get('enabled'))
        self.system = None
        # Only the RHS changes with Joule heating on a fixed regular network.
        # Adaptive boundary.system may change K even when fixed_matrix is true.
        # Fixed conforming FEM has no deferred flux and owns a separate
        # backend. Cache the exact stage only, never a probe or variable K.
        self._cache_mixed = (hasattr(net, 'mixed_backend') and interior is None
                             and not net.boundary.variable and net.boundary.law is None)
        mixed_copper = hasattr(net, 'mixed_backend') and interior is None and net.boundary.law is not None
        self._reuse_mixed_increment = mixed_copper and os.getenv('PCB_THERMAL_INCREMENT_REUSE') != '0'
        self._reuse_mixed_symbolic = mixed_copper and os.getenv('PCB_THERMAL_STAGE_SYMBOLIC_REUSE') != '0'
        self._cache_stage = joule is not None and self.fixed_matrix and not hasattr(net, 'mesh')
        # A local P(T) table changes only the load when the heat-transfer
        # coefficients are fixed. The Dirichlet boundary is sampled anew
        # even when the interior matrix and old-state flux can be reused.
        self._cache_local = (interior is not None and joule is None
                             and self.fixed_matrix and not hasattr(net, 'mesh'))
        if window_operator is not None:
            self._cache_local = window_operator.fixed
        # Separate from GPU eligibility and probe-factor caching. Adaptive
        # boundary.system returns the original K only under these conditions.
        self._cache_adaptive_matrix = (
            joule is not None and hasattr(net, 'mesh') and net.iterative
            and interior is None and not net.boundary.variable and net.boundary.law is None)
        el = data.get('electrical') or {}
        # The layer-averaged raster path also admits a Krylov initial guess,
        # but it must always rebuild the operator at the current temperature.
        self._warm_copper = (
            joule is not None and interior is None and hasattr(net, 'mesh') and net.iterative
            and getattr(net.boundary.law, 'raster_k0', None) is not None)
        large_cpu = False
        if el.get('large_board_cpu') is True and self._cache_adaptive_matrix:
            from adaptive.native_amg import large_requested, large_rows_requested
            # Once extend() owns the fixed shell matrix, the redundant board K
            # may have been released. C still has exactly one entry per PCB row.
            if net.K is None and getattr(net, '_fixed_faces', None) is not None:
                large_cpu = large_rows_requested(data, net.C.size)
            else:
                large_cpu = large_requested(data, net.K)
        # The engine still owns a declined GPU session for reporting. Only
        # the validated fixed-shell handover permits CPU warm/probe state.
        self._enclosure_cpu = bool(getattr(tree_backend, 'enclosure_cpu', False) and not tree_backend.enabled)
        self._warm_enabled = (
            allow_warm_start and (self._cache_adaptive_matrix or self._warm_copper)
            and (tree_backend is None or self._enclosure_cpu or getattr(tree_backend, 'wait_for_native', False))
            and data.get('runMode') == 'pulse' and el.get('action', 'coupled') == 'coupled'
            and el.get('thermal_mode') == 'smart'
            and (large_cpu or (el.get('fast_pulse_cpu') is True
                 and el.get('transient_backend', 'cpu') == 'cpu' and not el.get('quadtree_gpu'))))
        self._warm = None
        self._copper_history = ()
        self._fixed_history = ()
        self._probe_slot = None
        # Only a fixed system may cache a complete probe matrix. Enclosures
        # must pass their own block or Schur admission checks.
        # A changing system may keep a separate native preconditioner only.
        self._tree_probe_cache = (large_cpu and self._warm_enabled
                                  and (self._enclosure_cpu or el.get('transient_backend', 'cpu') == 'cpu'))
        self._probe_cpu = None
        self._history_step = None
        self._probing = False
        self._pending_accept = None
        self._power_warnings = ()
        self._table_models = {name: m for name, m in (self.cfg.get('powerModels') or {}).items()
                              if m.get('kind') == 'power_table' and m.get('enabled', True)}
        self._accelerator = None
        self._owns_accelerator = tree_backend is None
        self._last_backend_sig = None
        self._refine_stage = None
        self._pattern = None
        self._try_pattern = (not hasattr(net, 'mixed_backend') and joule is not None
                             and el.get('reuse_thermal_pattern') is True
                             and interior is None and hasattr(net, 'mesh'))
        if tree_backend is not None:
            self._accelerator = tree_backend
        elif joule is not None and not hasattr(net, 'mixed_backend'):
            from electrical.transient_backend import TransientBackend
            self._accelerator = TransientBackend(data, self._cache_stage and interior is None)
        self._stage = None
        self.factor = None
        self.factor_scale = None
        self.log = dict(steps=0, iterations=0, max_iterations=0, subdivisions=0,
                        factorizations=0, factor_retries=0, peak_C=self.ambient, peak_time_s=0.0,
                        max_dT_K=0., max_dP_pct=0., max_residual_W=0., max_balance_W=0.)
        if self._try_pattern:
            self.log['pattern_reuse'] = dict(active=False, builds=0, updates=0)
        if self._warm_enabled:
            self.log.update(warm_starts=0, warm_retries=0, cpu_linear_s=0., amg_setup_s=0., amg_setups=0)
        if self._accelerator is not None:
            self.log['acceleration'] = self._accelerator.stats

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        """Release cached sparse LU factor and assembled system matrices."""
        if self._accelerator is not None and self._owns_accelerator:
            self._accelerator.close()
        self._drop_probe()
        self._warm = None
        self._copper_history = ()
        self._fixed_history = ()
        if (getattr(self.factor, 'native', None) is not None or
                getattr(self.factor, 'diagonal_workspace', None) is not None):
            self.factor.close()
        self.factor = None
        self.factor_scale = None
        self.system = None
        self._stage = None
        self._pattern = None

    def _discard_pattern(self, exc):
        self._pattern = None
        self._try_pattern = False
        self.log['pattern_reuse'].update(active=False,
                                         fallback='memory' if isinstance(exc, MemoryError) else str(exc))

    def _pattern_system(self, matrix, state, border):
        """Keep all changes local to this stepper. Probes use the original assembly."""
        from adaptive.pulse_pattern import PatternUnavailable, PulsePattern
        stats = self.log['pattern_reuse']
        try:
            if border:
                raise PatternUnavailable('bordered_operator')
            if self._pattern is None:
                self._pattern = PulsePattern(self.net, matrix, self.data, stats)
            return self._pattern.assemble(matrix, state)
        except (PatternUnavailable, MemoryError) as exc:
            self._discard_pattern(exc)
            return None

    def _assemble(self, state, scale, forced):
        temp = state + self.ambient
        net = self.net
        if self.system is None or not self.fixed_matrix:
            if not hasattr(net, 'mesh'):
                layers = temp[:self.unit.shape[0]].reshape(net.nl, net.ny, net.nx)
                apply_nonlinear_state(
                    net, self.base, layers, self.data, master_board=self.master, state_C=temp,
                    shell_in_C=(net.ecu.mean_inside(temp) if hasattr(net, 'ecu') else
                                temp[self.aux['Shell_in']] if 'Shell_in' in self.aux else None),
                    air_C=temp[self.aux['Air']] if 'Air' in self.aux else None)
            info = dict(w=net.problem.board.width * 1000, h=net.problem.board.height * 1000, notes=[])
            K, C, Q, ground, _, border = extend(net, self.data, self.unit.copy(), info)
            cross = None
            if self.interior is not None and self.window_operator is None:
                rows = K.tocsr()[self.interior]
                K = rows[:, self.interior]
                cross = rows[:, self.boundary]
                C = C[self.interior]
                Q = Q[self.interior]
                border = 0
            self.system = K, C, Q, ground, border, cross
        # Multistage tables specify absolute W. Pulse and PWM scale the full model.
        absolute = self.data.get('runMode') == 'multistage'
        power, feedback, warnings = eval_component_powers(self.data['sources'], self.cfg.get('powerModels'),
                                            temp, self.unit, self.aux, self.ambient,
                                            scheduled_W=scale if absolute else None, transient=True)
        if not absolute:
            power *= scale
        if forced is not None:
            indices, values = forced
            power[indices] = values
        self._power_warnings = warnings if warnings and np.any(scale) else ()
        hanging = signature = None
        K, C, Q, ground, border, cross = self.system
        rhs = Q @ power
        if self.window_operator is not None:
            # A temperature-dependent boundary can change both II and IB.
            K, cross, ground, _ = self.window_operator.blocks(state)
            return (K, C[self.interior], rhs[self.interior], ground, 0, power,
                    cross, None, None, feedback)
        if hasattr(net, 'mesh'):
            assembled = (self._pattern_system(K, state, border)
                         if self._try_pattern and not self._probing else None)
            if assembled is None:
                K, ground, _, hanging, signature = net.boundary.system(K, ground, state)
            else:
                K, hanging = assembled
                signature = net.boundary.initial
            # Evaluate both R(T) and the tangential flux at the implicit stage.
            rhs[:net.C.size] += net.correction_rhs(state, hanging)
        if self.joule is not None:
            heat, watts = self.joule(state, scale)
            rhs[:len(heat)] += heat
            power = np.append(power, watts)
        return K, C, rhs, ground, border, power, cross, hanging, signature, feedback

    def _drop_probe(self):
        if self._probe_slot is not None:
            fvm._close_factor(self._probe_slot[2])
            self._probe_slot = None

    def _keep_tree_probe(self, matrix, work_bytes=0, *, border=0, reusing=False):
        import os
        if os.environ.get('PCB_THERMAL_DISABLE_PROBE_CACHE') == '1':
            return False
        # Both hierarchies are already resident. Allow one new stage CSR,
        # residual/iteration vectors and current-operator validation scratch.
        if matrix is not None:
            work_bytes = 40*matrix.nnz + (144 + 16*border)*matrix.shape[0]
        if work_bytes <= 0:
            return False
        if not memory.check_desktop_growth('tree_probe_cache', work_bytes)[0]:
            self._accelerator.stats['probe_cache_limited'] = True
            # Declining to retain an already successful solve is not a
            # fallback. A refusal before solving this probe is.
            if reusing:
                self._accelerator.stats['cpu_probe_fallback'] = 'budget'
            return False
        return True

    def _start_tree_probe(self, main, key):
        # The pause count is lifetime telemetry, not the current state.
        # After a successful main recovery the probe still has to pass all
        # its own headroom checks, including a second hierarchy if needed.
        if main and main.get('large_board') and (main.get('memory_paused') or main.get('memory_retry')):
            self._drop_probe()
            self._accelerator.stats['cpu_probe_fallback'] = 'budget'
            return
        if not main or not main.get('large_board') or main.get('fallback'):
            if self._probe_slot is not None and not self._cache_stage:
                self._drop_probe()
            return
        changing = main.get('variable_copper') or main.get('changing_boundary')
        border = 0
        block = main.get('fixed_block') is True
        if changing:
            cfg = self.data.get('electrical') or {}
            if (self.interior is not None or not self._owns_accelerator
                    or cfg.get('transient_backend') != 'cpu' or not main.get('calls')
                    or cfg.get('reject_over_target')):
                self._drop_probe()
                return
        elif not self._tree_probe_cache or not self.system:
            return
        elif self.system[4]:
            border = self.system[4]
            # Admit only after a verified physical main solve. Steady calls
            # and Schur setup columns do not qualify an enclosure probe.
            if block:
                active = (main.get('block_border') == border
                          and main.get('block_calls', 0) + main.get('short_calls', 0) > 0)
            else:
                active = (main.get('schur_border') == border
                          and main.get('schur_calls', 0) > main.get('steady_calls', 0))
            if border not in (1, 3) or not active or not (self._owns_accelerator or self._enclosure_cpu):
                self._drop_probe()
                return
        slot = self._probe_slot
        if slot is not None:
            saved = slot[2].native_stats
            matches = (slot[0] == key and bool(changing) == (slot[1] is None)
                       and bool(saved.get('fixed_block')) == block
                       and saved.get('block_border' if block else 'schur_border', 0) == border)
            if matches and self._keep_tree_probe(
                    slot[1], saved.get('probe_work_bytes', 0), border=border, reusing=True):
                self._probe_slot = None
                self.factor_scale, matrix, self.factor = slot
                if matrix is not None:
                    self._stage = key, matrix
                self._probe_cpu = self.factor.native_stats
                self._accelerator.stats['cpu_probe_hits'] += 1
                return
            self._drop_probe()
            if matches:
                # Reuse was denied. Do not attempt an even larger fresh setup.
                return
        # Use a fresh stats object even when a probe misses or retries in SciPy.
        self._probe_cpu = dict(large_board=True, threads=main['threads'], calls=0,
                               setups=0, chebyshev=bool(main.get('chebyshev')))
        if block and border:
            self._probe_cpu.update(fixed_block=True, block_border=border, block_calls=0, step_reuse=True)
        elif border:
            self._probe_cpu['schur_border'] = border
        if changing:
            for option in ('variable_copper', 'changing_boundary', 'block_border'):
                if option in main:
                    self._probe_cpu[option] = main[option]

    def _report_backend(self):
        if not progress.is_active():
            return
        accel = self._accelerator
        if accel is not None:
            stats = accel.stats
            req = stats.get('requested')
            # History may remain mixed after a permanent fallback. Live
            # status reports only the available backend for the next solve.
            actual = stats.get('actual', 'cpu') if accel.enabled else 'cpu'
            fallback = stats.get('fallback') or stats.get('probe_fallback') or None
            sig = (req, actual, fallback)
            if sig != self._last_backend_sig:
                self._last_backend_sig = sig
                progress.emit_now(
                    requested_backend=req,
                    actual_backend=actual,
                    fallback_reason=fallback,
                )
        elif hasattr(self.net, 'mesh'):
            sig = (None, 'cpu', None, 'quadtree')
            if sig != self._last_backend_sig:
                self._last_backend_sig = sig
                progress.emit_now(actual_backend='cpu', thermal_mesh='quadtree', fallback_reason=None)

    def _solve(self, matrix, rhs, border, factor_scale, signature, initial, *, frozen_increment=None):
        if self.interior_solve is not None and not self._probing:
            return self.interior_solve(matrix, rhs)
        accel = self._accelerator
        if accel is not None:
            if self._refine_stage is not None and not self._probing:
                solution = accel.try_gpu(matrix, rhs, border, False, stage=self._refine_stage)
            else:
                solution = accel.try_gpu(matrix, rhs, border, self._probing)
            self._report_backend()
            if solution is not None:
                return solution
            if (not self._probing and not border and 'native_amg' not in self.log
                    and getattr(accel, 'cpu_fallback', None) is not None):
                # Event probes never activate the optional main CPU fallback.
                stats = accel.fallback_stats()
                if stats is not None:
                    self.log['native_amg'] = stats
        if not self._probing or not self._cache_stage or border or self.interior is not None:
            if not self._probing and self.factor_scale != factor_scale:
                self._drop_probe()
            if frozen_increment is not None:
                return self._cpu_solve(matrix, rhs, border, factor_scale, signature, initial,
                                       frozen_increment=frozen_increment)
            return self._cpu_solve(matrix, rhs, border, factor_scale, signature, initial)

        # Borrow only the separate probe factor; the main factor is held by
        # probe_step's finally block. A failed solve never publishes a factor.
        if self.factor is None and self._probe_slot is not None:
            if (self._probe_slot[0] == factor_scale and self._probe_slot[1].shape == matrix.shape
                    and (self._probe_slot[1] != matrix).nnz == 0):
                self.factor, self.factor_scale = self._probe_slot[2], factor_scale
                self._probe_slot = None
                accel.stats['cpu_probe_hits'] += 1
            else:
                self._drop_probe()
        before = self.log['factorizations']
        solution = self._cpu_solve(matrix, rhs, border, factor_scale, signature, initial)
        accel.stats['cpu_probe_factors'] += self.log['factorizations'] - before
        return solution

    def _cpu_solve(self, matrix, rhs, border, factor_scale, signature, initial, *, frozen_increment=None):
        if hasattr(self.net, 'mesh'):
            from adaptive.boundaries import FrozenFactor
            if self.factor is None or self.factor_scale != factor_scale:
                dt, weight = factor_scale
                scale = dt * weight
                stats = self.log.get('native_amg') if not self._probing else self._probe_cpu
                # A large C/dt can leave no AMG coarse level. The bounded
                # trial checks strict diagonal dominance of the entire CSR,
                # including every enclosure row, before doing any Jacobi work.
                fixed_block = bool(border and stats and stats.get('fixed_block')
                                   and stats.get('block_border') == border and not stats.get('fallback'))
                short = (self._cache_adaptive_matrix and (not self._probing or self._probe_cpu is not None)
                         and (fixed_block or (not border and matrix.shape[0] >= 100000))
                         and np.dtype(np.intp).itemsize == 8 and 0 < scale <= 5e-4)
                factor = self.factor
                # Up to an irrelevant scalar, A = C + (dt*weight) K. For
                # fixed C,K >= 0 and ratios in [1/2,2], the relative spread
                # versus the original operator is bounded by 2. Keep just
                # its SPD preconditioner. solve_current always sees today's A.
                reference = getattr(factor, 'mass_reference', 0.)
                # A short trial may already have failed on the BE half-step.
                # At the following midpoint dt doubles and weight halves:
                # today's operator is a scalar multiple of that same system.
                # Stage endpoints can differ by a few ulps. The tolerance
                # applies only to preconditioning, never to dt or matrix values.
                reuse = (stats and stats.get('step_reuse')
                         and (not short or (not border and abs(scale-reference) <= 1.e-12*reference))
                         and (not border or (stats.get('fixed_block') and stats.get('block_border') == border))
                         and self._cache_adaptive_matrix and factor is not None
                         and factor.native_stats is stats and getattr(factor.native, 'changing', False)
                         and reference > 0 and reference*.5 <= scale <= reference*2.
                         and not stats.get('fallback'))
                mixed_reuse = (getattr(self, '_cache_mixed', False) and not self._probing and factor is not None
                               and reference > 0 and reference*.5 <= scale <= reference*2.
                               and getattr(factor.factor, 'route', None) in ('amgcl', 'pyamg'))
                # A new dt changes C/dt. Invalidate the signature so the first
                # solve MUST go through Backend.factor and its exact matrix
                # checks. PARDISO can retain phase 11 for an unchanged graph,
                # but cannot use the old numerical inverse for this new stage.
                mixed_symbolic = (getattr(self, '_reuse_mixed_symbolic', False)
                                  and not self._probing and not border and factor is not None
                                  and isinstance(getattr(factor.factor, 'solver', None), fvm._PardisoFactor))
                if mixed_reuse or mixed_symbolic:
                    factor.reference = None
                    if mixed_symbolic:
                        factor.mass_reference = scale
                elif reuse:
                    if short:
                        stats['short_amg_reuses'] = stats.get('short_amg_reuses', 0) + 1
                    stats['reused_time_steps'] = stats.get('reused_time_steps', 0) + 1
                else:
                    if getattr(factor, 'native', None) is not None:
                        factor.close()
                    self.factor = FrozenFactor(self.net, border)
                    self.factor.is_probe = self._probing
                    self.factor.short_step = short
                    self.factor.mass_reference = scale
                    # A new time step needs its own factor and convergence
                    # state. Transfer only uninitialized vector storage within
                    # this main solve. Event probes have independent lifetimes.
                    if getattr(factor, 'diagonal_workspace', None) is not None:
                        if (not self._probing and not factor.is_probe and
                                stats is factor.native_stats and factor.border == border):
                            self.factor.diagonal_workspace, factor.diagonal_workspace = factor.diagonal_workspace, None
                        else:
                            factor._free_scratch()
                    if (stats and (not short or stats.get('large_board'))
                            and (not border or stats.get('schur_border') == border
                                 or stats.get('block_border') == border)):
                        self.factor.native_stats = stats
                        self.factor.transient_copper = bool(not border and
                            (stats.get('variable_copper') or stats.get('large_board')))
                self.factor_scale = factor_scale
            iterations = self.factor.cg_iterations
            if self._probing and self._probe_cpu is not None:
                self._probe_cpu['probe_work_bytes'] = 40*matrix.nnz + 144*matrix.shape[0]
            count, retries = self.factor.count, self.factor.retries
            measure = 'cpu_linear_s' in self.log and not self._probing
            if measure:
                from time import perf_counter
                had_setup = 'setup_s' in self.factor.cg_info
                t0 = perf_counter()
            try:
                if (self.log.get('native_amg') or {}).get('krylov_history'):
                    self.factor.history_step = self._history_step
                if frozen_increment is not None:
                    solution = self.factor.solve(matrix, rhs[:, None], signature,
                                                 frozen_increment=frozen_increment[:, None])
                else:
                    solution = self.factor.solve(matrix, rhs[:, None], signature, None if initial is None else initial[:, None])
                if not self._probing and getattr(self.net, '_stage_capture', False):
                    from stage_archive import current
                    archive = current()
                    if archive is not None:
                        archive.linear('transient', matrix, rhs, initial, solution, border, factor_scale)
            finally:
                self.log['cg_iterations'] = self.log.get('cg_iterations', 0) + self.factor.cg_iterations-iterations
                if measure:
                    self.log['cpu_linear_s'] += perf_counter() - t0
                    if not had_setup and 'setup_s' in self.factor.cg_info:
                        self.log['amg_setup_s'] += self.factor.cg_info['setup_s']
                        self.log['amg_setups'] += 1
            self.log['cg_max_residual_W'] = max(self.log.get('cg_max_residual_W', 0.), self.factor.cg_residual)
            self.log['factorizations'] += self.factor.count-count
            self.log['factor_retries'] += self.factor.retries-retries
            return solution[:, 0]
        # Reuse a nearby factor only as a preconditioner; fall back cleanly on failure.
        if self.factor is not None and self.factor_scale == factor_scale:
            try:
                solution = np.zeros_like(rhs)
                residual = rhs
                for _ in range(6):
                    solution += self.factor.solve(residual[:, None])[:, 0]
                    residual = rhs - matrix @ solution
                    if np.linalg.norm(residual, 1) < 1e-10 and np.isfinite(solution).all():
                        return solution
            except (RuntimeError, ValueError):
                self.log['factor_retries'] += 1
        prev = self.factor
        self.factor = None
        factor = getattr(self.net, 'factor', fvm.lu_factor)
        if border:
            # Do not keep an old Pardiso factor while building a bordered one.
            prev = None
            self.factor = Bordered(matrix, border)
        elif (not self._probing and factor is fvm.lu_factor
              and isinstance(prev, fvm._PardisoFactor)):
            # Symbolic analysis is reusable when the sparsity structure is
            # unchanged even if dt/weight or nonlinear values changed. The
            # default factor validates structure and closes `reuse` safely on
            # any fallback; probe factors remain independent.
            self.factor = factor(matrix, reuse=prev)
        else:
            prev = None
            self.factor = factor(matrix)
        self.factor_scale = factor_scale
        self.log['factorizations'] += 1
        return self.factor.solve(rhs[:, None])[:, 0]

    def advance(self, before, start, dt, scale, startup=False, boundary_at=None, forced=None):
        self._report_backend()
        if startup:
            return self._split(before, start, dt, scale, boundary_at, forced, 0, 1.)
        return self._step(before, start, dt, scale, boundary_at, forced, 0, 0.5)

    def probe_step(self, before, start, dt, scale, weight=0.5, boundary_at=None, forced=None,
                   *, midpoint_end=None):
        """Trial advance with independent factors; restore main log, factor and load state."""
        if dt <= 0.0:
            return before.copy()
        with progress.sub_state_scope('越限探测 / 局部回退复核', solver_probe=True):
            return self._probe_step_inner(before, start, dt, scale, weight, boundary_at, forced,
                                          midpoint_end=midpoint_end)

    def _probe_step_inner(self, before, start, dt, scale, weight=0.5, boundary_at=None, forced=None,
                          *, midpoint_end=None):
        if hasattr(self.joule, 'probe_calls'):
            self.joule.probe_calls += 1
        saved_log = self.log
        saved_warnings = self._power_warnings
        saved_on_accept = self.on_accept
        saved_factor = self.factor
        saved_factor_scale = self.factor_scale
        saved_system = self.system
        saved_stage = self._stage
        saved_probing = self._probing
        saved_probe_cpu = self._probe_cpu
        restore_dc = None
        circuit = getattr(self.joule, 'circuit', None)
        if hasattr(circuit, 'snapshot_probe'):
            # Probes always roll back. Keep the main LU separate even if a
            # probe refactorizes in place on the same sparse graph.
            restore_dc = circuit.snapshot_probe(self.joule)
        elif (hasattr(circuit, 'members') or hasattr(circuit, '_last_voltage')
              or hasattr(circuit, 'snapshot_trial')):
            from adaptive_time import _dc_snapshot
            restore_dc = _dc_snapshot(self.joule)
        saved_j_power = getattr(self.joule, 'last_power', None) if self.joule is not None else None
        saved_j_drop = getattr(self.joule, 'last_drop', None) if self.joule is not None else None
        try:
            self.log = dict(steps=0, iterations=0, max_iterations=0, subdivisions=0,
                            factorizations=0, factor_retries=0, peak_C=self.ambient, peak_time_s=0.0,
                            max_dT_K=0., max_dP_pct=0., max_residual_W=0., max_balance_W=0.)
            self.on_accept = None
            self._probing = True
            self._stage = None
            self.factor = None
            self.factor_scale = None
            self._probe_cpu = None
            if not saved_probing:
                self._start_tree_probe(saved_log.get('native_amg'), (dt, weight))
            counters = _probe_counts(self._probe_cpu) if self._probe_cpu is not None else None
            options = {}
            if (self._probe_cpu is not None and midpoint_end is not None and weight == .5
                    and boundary_at is None and forced is None
                    and saved_log['native_amg'].get('step_reuse')
                    and saved_log['native_amg'].get('predict_increment')
                    and memory.check_desktop_growth('probe_prediction', 5*before.nbytes)[0]):
                options['midpoint_end'] = midpoint_end
            trial, _, _ = self._step(before, start, dt, scale, boundary_at, forced, 0, weight, **options)
            if self._probe_cpu is not None:
                info = self._accelerator.stats
                info['cpu_probe_iterations'] = info.get('cpu_probe_iterations', 0) + self.log.get('cg_iterations', 0)
                if options and self.log.get('warm_starts') and not self.log.get('warm_retries'):
                    info['cpu_probe_predictions'] = info.get('cpu_probe_predictions', 0) + 1
                _record_probe_cpu(info, self._probe_cpu, counters)
                if (self._probe_cpu.get('variable_copper') or self._probe_cpu.get('changing_boundary')):
                    # No CSR values, load, state or main-step vector survive a
                    # changing probe. Only the SPD preconditioner is reusable.
                    if (self.factor is not None and self.factor_scale == (dt, weight)
                            and self.factor.native_stats is self._probe_cpu and self.factor.native is not None
                            and self.factor.native.changing and not self._probe_cpu.get('fallback')
                            and not self.log['subdivisions']
                            and self._keep_tree_probe(None, self._probe_cpu.get('probe_work_bytes', 0))):
                        self._drop_probe()
                        self._probe_slot = self.factor_scale, None, self.factor
                elif (self.factor is not None and self._stage is not None
                        and self.factor_scale == self._stage[0] == (dt, weight)
                        and self.factor.native_stats is self._probe_cpu
                        and not self._probe_cpu.get('fallback') and not self.log['subdivisions']
                        and self._keep_tree_probe(self._stage[1], border=self.factor.border)):
                    self._drop_probe()
                    self._probe_slot = self.factor_scale, self._stage[1], self.factor
            if (self._cache_stage and self.interior is None and self._stage is not None
                    and self.factor is not None and not self.system[4] and self.factor_scale == self._stage[0]
                    and self._accelerator.can_keep_probe(self._stage[1])):
                self._drop_probe()
                self._probe_slot = self.factor_scale, self._stage[1], self.factor
            return trial
        finally:
            # A failed probe must not leak a borrowed/new Pardiso factor. A
            # successful probe either owns _probe_slot or is intentionally
            # dropped when the memory budget is too tight.
            if self.factor is not None and self.factor is not saved_factor:
                if self._probe_slot is None or self._probe_slot[2] is not self.factor:
                    fvm._close_factor(self.factor)
            self._probing = saved_probing
            self._probe_cpu = saved_probe_cpu
            self.log = saved_log
            self._power_warnings = saved_warnings
            self.on_accept = saved_on_accept
            self.factor = saved_factor
            self.factor_scale = saved_factor_scale
            self._stage = saved_stage
            if not self.fixed_matrix:
                self.system = saved_system
            if restore_dc is not None:
                restore_dc()
            elif self.joule is not None:
                if saved_j_power is not None:
                    self.joule.last_power = saved_j_power
                if saved_j_drop is not None:
                    self.joule.last_drop = saved_j_drop

    def _split(self, before, start, dt, scale, boundary_at, forced, depth, weight):
        mid, p1, first = self._step(before, start, dt/2, scale, boundary_at, forced, depth, weight)
        end, p2, second = self._step(mid, start + dt/2, dt/2, scale, boundary_at, forced, depth, weight)
        return end, (p1 + p2) / 2, {k: (first[k] + second[k]) / 2 for k in first}

    def _take_seed(self, start, dt, scale, weight, eligible):
        saved, self._warm = self._warm, None
        if eligible and saved is not None:
            end, last_scale, stage, increment = saved
            # A changing K(T) has no cached stage matrix. The live factor
            # owns an immutable (dt, weight) key for this preconditioner.
            if self._warm_copper:
                valid = stage is self.factor_scale and stage == (dt, weight)
            else:
                valid = stage is self._stage and stage[0] == (dt, weight)
            if valid and end == start and last_scale == scale:
                return increment
        return None

    def _copper_seed(self, matrix, rhs, history, iteration, initial):
        # The projected vector is only a PCG seed. In particular, re-evaluate
        # both residuals against the new K(T) even at the same dt.
        base = np.sum(np.abs(rhs - matrix @ initial))
        if iteration == 1 and not base < np.sum(np.abs(rhs)):
            self.log['warm_skips'] = self.log.get('warm_skips', 0) + 1
            return None
        if history:
            try:
                trial = _increment_prediction(history, iteration, initial)
                if trial is not None and np.sum(np.abs(rhs - matrix @ trial)) < base:
                    key = 'warm_predictions' if iteration == 1 else 'warm_corrections'
                    self.log[key] = self.log.get(key, 0) + 1
                    return trial
            except (MemoryError, FloatingPointError):
                pass
        return initial if iteration == 1 else None

    def _step(self, before, start, dt, scale, boundary_at, forced, depth, weight, *, midpoint_end=None):
        cfg = self.cfg
        circuit = getattr(self.joule, 'circuit', None)
        restore_electric = (circuit.snapshot_step(self.joule)
                            if not self._probing and hasattr(circuit, 'snapshot_step') else None)
        # A one-off tail may borrow a hierarchy built up to 2x away. If the
        # altered step persists, a single refresh amortizes better than many
        # extra PCG iterations. The current stage CSR and warm seed are valid.
        stats = self.log.get('native_amg')
        if (not self._probing and self._cache_adaptive_matrix and stats
                and stats.get('step_reuse') and not stats.get('fallback')
                and self.factor_scale == (dt, weight) and getattr(self.factor, 'native', None) is not None):
            built = getattr(self.factor, 'mass_reference', 0.)
            if built > 0 and not built*.8 <= dt*weight <= built*1.25:
                refresh = True
                if (stats.get('large_board') and not self.factor.border
                        and self.factor.native_stats is stats and getattr(self.factor.native, 'changing', False)
                        and built*.5 <= dt*weight <= built*2.
                        and self._stage is not None and self._stage[0] == self.factor_scale):
                    from adaptive.native_amg import LARGE_MIN_ROWS, setup_growth
                    matrix = self._stage[1]
                    if matrix.shape[0] >= LARGE_MIN_ROWS:
                        # This replacement is optional. Count the live hierarchy
                        # in RSS and reserve eight FP64 vectors for the upcoming
                        # Picard assembly. Recheck on each repeated step. Both
                        # actual paths retain their own setup/reuse checks.
                        extra = setup_growth(matrix) + 64*matrix.shape[0]
                        refresh, budget = memory.check_desktop_growth('amg_refresh', extra)
                        if not refresh:
                            stats['stage_refresh_deferrals'] = stats.get('stage_refresh_deferrals', 0) + 1
                            stats['last_deferred_refresh'] = budget
                if refresh:
                    self.factor.close()
                    self.factor = self.factor_scale = None
                    stats['stage_refreshes'] = stats.get('stage_refreshes', 0) + 1
        # Only the Krylov initial vector changes. Never predict the Picard state
        # or let an event probe consume the accepted main-step increment.
        main = self._warm_enabled and not self._probing
        eligible = main and depth == 0 and weight == .5 and forced is None and boundary_at is None
        seed = self._take_seed(start, dt, scale, weight, eligible) if main else None
        history = ()
        increments = ()
        predict = (eligible and self._tree_probe_cache and self._pending_accept is None
                   and stats is not None and stats.get('predict_increment')
                   and not stats.get('fallback') and not stats.get('krylov_history')
                   and not stats.get('fixed_block') and not stats.get('memory_pauses'))
        if main:
            if predict and seed is not None and self._fixed_history:
                # Current RSS already includes the two retained steps. Ensure
                # there is still room to form guesses and test both residuals.
                if memory.check_desktop_growth('increment_prediction', 6*before.nbytes)[0]:
                    history = self._fixed_history
            # A change of dt, operator, load or time origin breaks the chain.
            self._fixed_history = ()
        if main and self._warm_copper:
            if seed is not None:
                history = self._copper_history
            self._copper_history = ()
        idx = slice(None) if self.interior is None else self.interior
        guess = before.copy()
        if boundary_at is not None:
            guess[self.boundary] = boundary_at(start + dt)
        previous_power = None
        previous_delta = np.inf
        fixed_flux = None
        # Private to this attempt. Never carry a hint into a probe or subdivision.
        frozen_increment = None
        for iteration in range(1, max(1, int(cfg.get('maxIter', 50))) + 1):
            self.log['iterations'] += 1
            film_state = (1 - weight) * before + weight * guess
            K, C, source, ground, border, power, cross, hanging, signature, feedback = self._assemble(film_state, scale, forced)
            # Solve for the temperature increment to avoid cancellation at very small dt.
            # The old temperature and conductances do not change during
            # this Picard loop. Never carry their product to another step,
            # rollback, event probe or temperature-dependent assembly.
            if ((self._cache_adaptive_matrix or self._cache_local or self._cache_mixed)
                    and self.system is not None and K is self.system[0]):
                if fixed_flux is None:
                    fixed_flux = K @ before[idx]
                else:
                    self.log['fixed_flux_reuses'] = self.log.get('fixed_flux_reuses', 0) + 1
                rhs = source - fixed_flux
            else:
                rhs = source - K @ before[idx]
            if cross is not None:
                rhs -= cross @ film_state[self.boundary]
            key = (dt, weight)
            if self._stage is not None and self._stage[0] == key:
                matrix = self._stage[1]
                self.log['matrix_reuses'] = self.log.get('matrix_reuses', 0) + 1
            else:
                self._stage = None
                adaptive_cache = self._cache_adaptive_matrix and (not self._probing or self._probe_cpu is not None)
                cpu = (self._probe_cpu if self._probing else self.log.get('native_amg')) or {}
                if (adaptive_cache and border and self.factor_scale != key
                        and cpu.get('schur_border') == border
                        and getattr(self.factor, 'native', None) is not None):
                    # The old hierarchy, two snapshots and Schur columns are
                    # invalid for the new step. Release before allocating it.
                    old, self.factor, self.factor_scale = self.factor, None, None
                    old.close()
                    del old
                if adaptive_cache and self._probing and border:
                    # The main hierarchy remains resident. Reserve stage
                    # assembly and full-system work in addition to a complete
                    # probe hierarchy, including subdivisions after a retry.
                    if cpu.get('fixed_block'):
                        from adaptive.native_amg import setup_growth
                        required, budget_key = setup_growth(K, block=True), 'block_probe_setup'
                    else:
                        from adaptive.bordered_amg import setup_growth
                        required, budget_key = setup_growth(K, border), 'schur_probe_setup'
                    reserve = required + 40*K.nnz + (144 + 16*border)*K.shape[0]
                    if not memory.check_desktop_growth(budget_key, reserve)[0]:
                        self._accelerator.stats['probe_cache_limited'] = True
                        cpu.update(fallback='enclosure probe budget', fallback_code='budget')
                        adaptive_cache = False
                # Only the sparsity pattern can persist for K(T). Build fresh
                # numerical values even at the same dt and Picard weight.
                accel = self._accelerator
                gpu_copper = (not self._probing and not border and getattr(accel, 'extended', False)
                              and accel.enabled and accel.stats.get('variable_copper'))
                current_csr = gpu_copper or cpu.get('variable_copper') or cpu.get('changing_boundary')
                matrix = None
                if self._pattern is not None and not self._probing:
                    from adaptive.pulse_pattern import PatternUnavailable
                    try:
                        matrix = self._pattern.stage(K, C, dt, weight)
                    except (PatternUnavailable, MemoryError) as exc:
                        self._discard_pattern(exc)
                if (matrix is None and adaptive_cache and not border and not self._probing
                        and cpu.get('compact_pulse') and self.system is not None and K is self.system[0]):
                    matrix = _fixed_stage(K, C, dt, weight)
                    if matrix is not None:
                        cpu['shared_graph_stages'] = cpu.get('shared_graph_stages', 0) + 1
                if matrix is None:
                    if current_csr and (gpu_copper or self._warm_copper) and K.has_canonical_format:
                        matrix = _copper_stage(K, C, dt, weight)
                    else:
                        matrix = sp.diags(C / dt) + weight * K
                        matrix = matrix.tocsr() if adaptive_cache or current_csr else matrix.tocsc()
                if self._cache_stage or self._cache_local or adaptive_cache or self._cache_mixed:
                    self._stage = key, matrix
                self.log['matrix_builds'] = self.log.get('matrix_builds', 0) + 1
            self._refine_stage = None
            accel = self._accelerator
            if (accel is not None and accel.enabled and accel.stats.get('cudss_refine_reuse')
                    and not self._probing and not border and not depth and self.interior is None
                    and boundary_at is None and forced is None and np.isscalar(scale)
                    and not self.data.get('sources') and not self.data.get('ecu')
                    and not self.data.get('heatsinkBlocks')
                    and not self.data['electrical'].get('additional_networks')
                    and not getattr(getattr(self.joule, 'circuit', None), 'profile_times', ())
                    and not self.data['electrical'].get('auto_time_step')):
                # Only transient, unbordered graph operators have a strictly
                # positive heat-capacity floor. Steady and probe solves omit it.
                floor = float(np.min(C)) / dt
                if np.isfinite(floor) and floor > 0:
                    self._refine_stage = (dt, weight, float(scale), floor)
            if (self.log.get('native_amg') or {}).get('krylov_history'):
                # A missing warm seed invalidates the previous accepted-step
                # history (e.g. rollback). Never share it with an event probe.
                self._history_step = (dict(stage='transient', iteration=iteration, start=start,
                                           dt=dt, weight=weight, scale=scale,
                                           reset=iteration == 1 and seed is None)
                                      if eligible and iteration <= 2 else None)
            if (iteration == 1 and midpoint_end is not None and self._probe_cpu is not None
                    and (not border or self._probe_cpu.get('fixed_block'))):
                # This hint is local to a single midpoint, never a Brent trial.
                # It does not replace the intermediate Picard solve or state.
                seed = _midpoint_seed(matrix, rhs, before, midpoint_end)
            elif predict and history and iteration <= 3 and not border:
                initial = seed if iteration == 1 else guess[idx]-before[idx]
                proposed = _fixed_seed(matrix, rhs, initial, history, iteration)
                if proposed is not None:
                    seed = proposed
                    key_stat = ('predicted_increments', 'predicted_corrections', 'predicted_third')[iteration-1]
                    stats[key_stat] = stats.get(key_stat, 0) + 1
                del proposed, initial
            elif iteration == 1 and seed is not None and self._warm_copper:
                seed = self._copper_seed(matrix, rhs, history, iteration, seed)
                if seed is None:
                    history = ()
            elif iteration == 2 and history:
                seed = self._copper_seed(matrix, rhs, history, iteration, guess[idx]-before[idx])
            reduced = getattr(self, 'coupled_rom', None) if not self._probing else None
            projected = reduced.predict(matrix, rhs, dt, weight) if reduced is not None else None
            if projected is not None:
                increment = projected
            elif frozen_increment is not None:
                increment = self._solve(matrix, rhs, border, key, signature, None,
                                        frozen_increment=frozen_increment)
                frozen_increment = None
            elif self.window_operator is not None:
                increment, rhs = self.window_operator.solve(
                    matrix, rhs, film_state[self.boundary], before=before[idx],
                    weight=weight, initial=guess[idx]-before[idx])
            elif seed is not None and (not border or getattr(self.factor, 'native', None) is not None
                                     or (self._probe_cpu or {}).get('fixed_block')):
                from adaptive.coupled import CGNotConverged
                if iteration == 1:
                    self.log['warm_starts'] = self.log.get('warm_starts', 0) + 1
                try:
                    increment = self._solve(matrix, rhs, border, key, signature, seed)
                except CGNotConverged:
                    self.log['warm_retries'] = self.log.get('warm_retries', 0) + 1
                    history = ()
                    predict = False
                    increment = None
                # Drop the seed and any failed CG traceback before the retry.
                seed = None
                if increment is None:
                    fallback = None if iteration == 1 else guess[idx]-before[idx]
                    increment = self._solve(matrix, rhs, border, key, signature, fallback)
            else:
                seed = None
                initial = (guess[idx]-before[idx] if getattr(self.net, 'iterative', False)
                           or (iteration > 1 and self._cache_mixed and not self._probing
                               and self.factor is not None
                               and getattr(self.factor.factor, 'route', None) in ('amgcl', 'cg', 'pyamg')) else None)
                increment = self._solve(matrix, rhs, border, key, signature, initial)
            if reduced is not None and projected is None:
                reduced.learn(increment)
            if predict:
                if iteration > 3 or stats.get('fallback') or getattr(self.factor, 'native', None) is None:
                    # A short Jacobi step or a fallback breaks this native sequence.
                    predict = False
                    history = increments = ()
                else:
                    increments += (increment,)
            if iteration == 1 and eligible and self._warm_copper:
                first = increment
            candidate = before[idx] + increment
            peak = float(candidate.max()) + self.ambient
            status = thermal_status(peak, cfg)
            delta = float(np.max(np.abs(candidate - guess[idx])))
            dp = (np.inf if previous_power is None else
                  float(np.max(np.abs(power - previous_power) / np.maximum(np.abs(power), 1e-6))))
            if is_fuse_status(status):
                self.log['stop_reason'] = status
                break
            if not np.isfinite(delta) or not np.isfinite(power).all():
                self.log['stop_reason'] = 'non_finite'
                raise ValueError('瞬态迭代出现非有限温度或功耗，已触发熔断停止求解')
            if (iteration == 1 and self._reuse_mixed_increment and not self._probing
                    and self.factor is not None and self.factor_scale == key
                    and getattr(self.factor.factor, 'route', None) == 'direct'):
                # Use the checked linear increment, before any Picard damping or
                # cancellation from subtracting two nearly equal temperatures.
                try:
                    frozen_increment = increment.copy()
                except MemoryError:
                    pass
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
                # New dict for each accepted step. The automatic clock snapshots
                # the trial log shallowly and can discard a rejected attempt.
                if not self._probing:
                    counts = log.get('picard_step_counts', {})
                    key = str(iteration)
                    log['picard_step_counts'] = {**counts, key: counts.get(key, 0) + 1}
                log['steps'] += 1
                if self._table_models and not self._probing and np.any(scale):
                    # Keep O(devices) data. Replacing the dict also lets the
                    # adaptive clock roll back a rejected step by shallow copy.
                    peaks = log.get('table_peaks', {})
                    readings = table_feedback(self.data['sources'], self._table_models, feedback, power, self.aux)
                    updates = {name: dict(row, sample_s=float(start + weight * dt))
                               for name, row in readings.items()
                               if row['power_W'] > peaks.get(name, {}).get('power_W', 0.)}
                    if updates:
                        log['table_peaks'] = {**peaks, **updates}
                if self._power_warnings and not self._probing:
                    # The adaptive clock snapshots log with a shallow copy.
                    # Replace, never append to a list shared with a rejected step.
                    seen = log.get('power_warnings', ())
                    log['power_warnings'] = list(dict.fromkeys((*seen, *self._power_warnings)))
                log['max_iterations'] = max(log['max_iterations'], iteration)
                log['max_dT_K'] = max(log['max_dT_K'], delta)
                log['max_dP_pct'] = max(log['max_dP_pct'], 100 * dp)
                residual = matrix @ increment - rhs
                if self.interior_projection is not None:
                    log['max_fine_defect_W'] = max(log.get('max_fine_defect_W', 0.), float(np.max(abs(residual))))
                    residual = self.interior_projection.T @ residual
                if hasattr(self.net, 'mesh') and self.window_operator is None:
                    change = self.net.correction_rhs(average - film_state, hanging)
                    residual[:len(change)] -= change
                    log['max_deferred_change_W'] = max(log.get('max_deferred_change_W', 0.),
                                                       float(np.max(abs(change))))
                log['max_residual_W'] = max(log['max_residual_W'], float(np.max(abs(residual))))
                if 'worst_step' not in log or abs(budget['error_W']) > log['max_balance_W']:
                    log['max_balance_W'] = abs(budget['error_W'])
                    log['worst_step'] = dict(t_s=start + dt, **budget)
                if peak > log['peak_C']:
                    log.update(peak_C=peak, peak_time_s=start + dt)
                if self._pending_accept is None and not self._probing and progress.is_active():
                    progress.update(
                        sim_time_s=float(start + dt),
                        accepted_steps=int(log['steps']),
                        picard_iteration=int(iteration),
                    )
                if self._pending_accept is not None:
                    self._pending_accept.append((before, guess, start, dt, scale, weight, boundary_at, forced))
                elif self.on_accept is not None:
                    self.on_accept(self, before, guess, start, dt, scale, weight, boundary_at, forced)
                stamp = self.factor_scale if self._warm_copper else self._stage
                if (eligible and stamp is not None and self.factor is not None
                        and (not border or self.factor.native is not None)
                        and not self.factor.short_step and (self.factor.preconditioner is not None
                                                           or self.factor.native is not None)):
                    self._warm = (start + dt, scale, stamp, increment)
                    if (predict and iteration in (2, 3) and not border and self.factor.native is not None
                            and not stats.get('fallback') and not stats.get('memory_pauses')):
                        # Two accepted steps plus projection and residual scratch.
                        if memory.check_desktop_growth('increment_history', 12*increment.nbytes)[0]:
                            self._fixed_history = history[-1:] + (increments,)
                            if iteration == 3:
                                stats['three_round_steps'] = stats.get('three_round_steps', 0) + 1
                    # Only the Python AMG path retains two accepted pairs. Bound
                    # the vectors and projection scratch independently of setup.
                    if self._warm_copper and iteration == 2 and self.factor.preconditioner is not None:
                        if memory.check_desktop_growth('copper_history', 10*increment.nbytes)[0]:
                            self._copper_history = history[-1:] + ((first, increment),)
                return guess, power, budget
            relax = float(cfg.get('relax', 0.5)) if delta > previous_delta else 1.
            guess[idx] += relax * (candidate - guess[idx])
            previous_delta, previous_power = delta, power
        if restore_electric is not None:
            restore_electric()
        if self._pending_accept is not None and int(cfg.get('maxIter', 50)) >= 2:
            # Retry the entire outer interval. Never queue a recursive tree of
            # tentative states or publish half of a failed startup interval.
            from adaptive_time import RetryStep
            raise RetryStep('极端高温熔断' if is_fuse_status(status) else '瞬态 Picard 未收敛')
        if depth >= 3 or int(cfg.get('maxIter', 50)) < 2:
            if status == 'extreme_temp_fuse':
                reason = f'极端高温熔断（>{fuse_temp_limit(cfg):.0f} °C）'
            elif status == 'thermal_runaway_risk':
                reason = '正反馈热失控熔断'
            else:
                reason = '瞬态 Picard 未收敛'
            power_change = f'{100 * dp:.4g}%' if np.isfinite(dp) else '尚无相邻迭代'
            raise ValueError(f'{reason}，t={start + dt:.8g} s，峰值 {peak:.3f} °C，'
                             f'ΔT={delta:.4g} K，ΔP={power_change}')
        self.log['subdivisions'] += 1
        return self._split(before, start, dt, scale, boundary_at, forced, depth + 1, weight)
