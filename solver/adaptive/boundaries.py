"""Bare-board and enclosed films and rectangular TIM contacts on a shared XY mesh."""
import re
import time
import numpy as np
import scipy.sparse as sp
import progress

from pcbthermal import fvm, memory
from physics_nonlinear import film_coefficients, local_radiation_h
from thermal_ports import Bordered, contacts
from .materials import CopperLaw
from .native_amg import InvalidThermalOperator, ThreadLimitChanged
from .projection import rectangle_area


class Boundary:
    def __init__(self, net, data, pads):
        self.board = net.problem.board
        self.config = data['nonlinear']
        self.area = net.mesh.area
        self.bottom = self.board.layers-1 if self.board.layers > 1 else -1
        self.open = np.stack((self.area, self.area))
        self.sink = np.zeros_like(net.C)
        self.blocks = {}
        for owner, layer, x, y, w, h, coefficient in pads:
            area = rectangle_area(net.mesh, x, y, w, h)
            if not np.isclose(area.sum(), w*h*1e-6, rtol=1e-8, atol=1e-18):
                raise ValueError('导热垫超出有效板框')
            if data.get('ecu') or self.config.get('deductTimOcclusion', True):
                self.open[int(layer != 0)] -= area
            if owner is None:
                self.sink[layer] += coefficient*area
            else:
                ids = np.flatnonzero(area)
                self.blocks.setdefault(owner, []).append((layer*len(area)+ids, coefficient*area[ids]))
        np.maximum(self.open, 0., out=self.open)
        if net.mesh.edge_length is not None:
            length = net.mesh.edge_length
        else:
            cell, normal, _ = net.links.sides.T
            length = np.bincount(cell, net.mesh.size[cell]*net.mesh.pitch[1-normal],
                                 minlength=len(self.area))
        self.side = getattr(net, 'window_slab', net.links.slab[:, None])*length
        self.local_radiation = bool(self.config.get('convectionInputMode') == 'conv_only' and
                                    (self.config.get('radiation') or {}).get('enabled'))
        self.variable = bool(self.config.get('autoNaturalConv') or self.local_radiation)

        self.enclosed = (data.get('environment') or {}).get('mode', 'bare') != 'bare'
        cfg = self.config.get('copperK') or {}
        self.law = None
        if cfg.get('enabled'):
            # Limit the equivalent assembly to opt-in CPU pulses. It neither
            # selects a solver nor changes the native matrix admission checks.
            el = data.get('electrical') or {}
            scale_raster = (el.get('variable_copper_amg') is True and el.get('fast_pulse_cpu') is True
                            and el.get('transient_backend', 'cpu') == 'cpu' and not el.get('quadtree_gpu')
                            and el.get('action') == 'coupled' and el.get('thermal_mode') == 'smart'
                            and data.get('runMode') == 'pulse' and net.iterative
                            and not self.variable and not self.enclosed and not data.get('ecu')
                            and not data.get('heatsinkBlocks') and not data.get('sources')
                            and not el.get('additional_networks') and not el.get('auto_time_step'))
            self.law = CopperLaw(net, cfg, scale_raster=scale_raster)
        self.initial = self.coefficients(np.zeros(net.C.size+3))
        self.air = self.conductance(self.initial[:3])
        self.radiation = self.conductance(self.initial[3:])
        self.ground = self.air + self.radiation + self.sink

    def means(self, rise):
        fields = rise[:self.sink.size].reshape(self.sink.shape)
        return self.board.ambient + fields[[0, self.bottom]] @ self.area / self.area.sum()

    def coefficients(self, rise):
        top, bottom = self.means(rise)
        air, wall = rise[-3:-1] if self.enclosed else (0., 0.)
        if hasattr(self, 'ecu'):
            air, wall = rise[-1], self.ecu.mean_inside(rise)
        ambient = self.board.ambient
        return np.asarray(film_coefficients(self.board, self.config, top, bottom,
                                            ambient+air, ambient+wall, getattr(self, "master", None)))

    def _wall(self, rise):
        if hasattr(self, 'ecu') and self.ecu.radiation is not None:
            return rise[self.ecu.radiation].reshape(self.sink.shape)
        return rise[-2] if self.enclosed else 0.

    def _radiative_films(self, fields, wall):
        ambient = self.board.ambient
        h = local_radiation_h(fields+ambient, wall+ambient, self.config)
        return h[0], h[self.bottom], h

    def conductance(self, coeff):
        top, bottom, side = coeff
        g = self.side*side
        g[0] += self.open[0]*top
        g[self.bottom] += self.open[1]*bottom
        if not np.all(np.isfinite(g) & (g >= 0)):
            raise ValueError('边界热导无效')
        return g

    def system(self, matrix, ground, rise):
        """Rebuild changes from the same reference, including both ends of each link."""
        coeff = self.coefficients(rise) if self.variable else self.initial
        films = coeff[3:]
        if self.local_radiation:
            fields = rise[:self.sink.size].reshape(self.sink.shape)
            films = self._radiative_films(fields, self._wall(rise))
            # These area means are diagnostics only. Each link uses its local h.
            for j, area in enumerate((*self.open, self.side)):
                total = area.sum()
                coeff[j+3] = area.ravel() @ films[j].ravel()/total if total else 0.
        top, bottom, side = coeff[:3]+coeff[3:]
        info = dict(h_top_eff=top, h_bot_eff=bottom, h_side_eff=side,
                    h_rad_top=coeff[3], h_rad_bot=coeff[4])
        hanging = None
        if self.law is not None:
            delta, hanging = self.law.update(rise)
            delta.resize(matrix.shape)
            matrix = matrix + delta
        if self.variable:
            conv = (self.conductance(coeff[:3])-self.air).ravel()
            rad = (self.conductance(films)-self.radiation).ravel()
            if hasattr(self, 'ecu'):
                from ecu_thermal import film_delta
                matrix = matrix + film_delta(len(ground), conv, rad, self.ecu.radiation)
                return matrix, ground, info, hanging, coeff
            diag = np.zeros_like(ground)
            diag[:self.sink.size] = conv + rad
            if self.enclosed:
                # Air, inner wall and outer wall follow the package and block nodes.
                diag[-3:-1] = conv.sum(), rad.sum()
                for target, g in ((len(diag)-3, conv), (len(diag)-2, rad)):
                    ids = np.flatnonzero(g)
                    col = sp.csc_matrix((-g[ids], (ids, np.full_like(ids, target))),
                                        shape=matrix.shape)
                    matrix = matrix + (col + col.T)
            else:
                ground = ground + diag
            matrix = matrix + sp.diags(diag, format='csc')
        return matrix, ground, info, hanging, coeff

    def flux(self, rise):
        fields = rise[:self.sink.size].reshape(self.sink.shape)
        top, bottom = self.means(rise)
        coeff = self.coefficients(rise)
        wall = self._wall(rise)
        if hasattr(self, 'ecu'):
            air = rise[-1]
            sink = self.ecu.sink(rise)
        else:
            air = rise[-3] if self.enclosed else 0.
            sink = self.sink.ravel() @ (fields.ravel()-wall)
            end = len(rise) - (3 if self.enclosed else 0)
            for pads, temp in zip(self.blocks.values(), rise[end-len(self.blocks):end]):
                for ids, g in pads:
                    sink += g @ (rise[ids]-temp)

        def flows(delta):
            return np.array([self.open[0] @ delta[0], self.open[1] @ delta[self.bottom],
                             self.side.ravel() @ delta.ravel()])

        conv = coeff[:3]*flows(fields-air)
        rad = np.zeros(3)
        if self.local_radiation:
            _, _, h = self._radiative_films(fields, wall)
            rad = flows((fields-wall)*h)
        up, down, side = conv + rad
        return dict(top_W=float(up), bottom_W=float(down), side_W=float(side),
                    convection_W=float(conv.sum()), radiation_W=float(rad.sum()),
                    heatsink_W=float(sink), T_top_mean_C=float(top), T_bot_mean_C=float(bottom))


def _native_reason(exc):
    """Retain short legacy diagnostics without DLL paths or OS error text."""
    text = str(exc)
    if isinstance(exc, (OSError, ImportError, AttributeError)):
        if text in ('missing DLL', 'AMGCL not bundled', 'AMGCL current operator unavailable'):
            return text
        return 'native library unavailable'
    if re.fullmatch(r'[A-Za-z][A-Za-z0-9 _-]{0,119}', text) or re.fullmatch(
            r'(?:AMGCL|diagonal CG) (?:solve |solution |trial )?rejected '
            r'\(-?[0-9]+(?:, (?:[0-9.eE+-]+|inf|nan) W)?\)', text):
        return text
    return type(exc).__name__


def _amgcl_code(exc):
    """Classify known failures for both live progress and saved results."""
    if isinstance(exc, ThreadLimitChanged):
        return 'thread_limit_changed'
    if isinstance(exc, MemoryError):
        return 'memory_budget' if 'budget' in str(exc).lower() else 'allocation'
    if isinstance(exc, (OSError, ImportError, AttributeError)):
        return 'native_library'
    text = str(exc)
    if text.startswith('AMGCL solution rejected'):
        return 'solution_rejected'
    return {
        'AMGCL solve rejected (-2)': 'convergence',
        'AMGCL solve rejected (-4)': 'operator_changed',
        'AMGCL solve rejected (-6)': 'true_residual',
        'AMGCL solve rejected (-7)': 'handle_busy',
        'AMGCL operator changed': 'operator_changed',
        'current operator layout changed': 'operator_changed',
        'AMGCL hierarchy rejected': 'hierarchy',
        'unsupported enclosure operator size': 'schur_size',
        'enclosure full residual or balance rejected': 'schur_residual',
    }.get(text, 'native_error')


def _amgcl_failure(exc):
    """Keep exception text out of live status, including possible DLL paths."""
    if isinstance(exc, ThreadLimitChanged):
        return (f'AMGCL 回退，请求 {exc.requested} 线程，当前上限 {exc.available} 线程。'
                '本次改用常规 CPU，检查线程限制后可重新计算')
    code = _amgcl_code(exc)
    reason = {
        'memory_budget': '内存预算不足',
        'allocation': '内存分配失败',
        'native_library': '原生库或其依赖不可用，请检查完整版和 VC++ 运行库',
        'hierarchy': '多重网格建层失败',
        'solution_rejected': '求解结果未通过迭代次数或残差校验',
        'convergence': '达到迭代上限或出现非有限数值',
        'true_residual': '当前矩阵的真实残差未通过校验',
        'operator_changed': '热矩阵结构或固定系数发生变化',
        'handle_busy': '原生求解器正在使用中',
        'schur_size': '外壳矩阵规模超出 Schur 补范围',
        'schur_residual': '全矩阵残差或热平衡未通过校验',
    }.get(code)
    if code in ('memory_budget', 'allocation', 'hierarchy'):
        # The guarded multicore diagonal retry may still succeed.
        return f'AMGCL 回退，{reason}'
    if reason:
        return f'AMGCL 回退，{reason}。改用常规 CPU 重算当前步'
    return f'AMGCL 回退，运行异常（{type(exc).__name__}）'


def _fixed_v_cycle(hierarchy):
    """Apply exactly one zero-start PyAMG V-cycle as a PCG preconditioner.

    PyAMG 5.4.1's general solve(maxiter=1) measures the finest residual
    before and after the cycle. Neither can change the number of cycles.
    Keep the residual used for restriction at *every* level and let outer
    CG check convergence against the current (possibly updated) operator.
    """
    from scipy.sparse.linalg import LinearOperator

    levels = hierarchy.levels
    fine = levels[0].A
    if (fine.dtype != np.float64 or len(levels) < 2 or
            not callable(getattr(hierarchy, 'coarse_solver', None)) or
            any(not all(hasattr(level, key) for key in ('R', 'P', 'presmoother', 'postsmoother'))
                for level in levels[:-1])):
        return hierarchy.aspreconditioner(cycle='V')

    def apply(rhs):
        # Keep no work vectors between calls: a failed step or a probe
        # must not change the linear map seen by a subsequent iteration.
        b = np.asarray(rhs, dtype=np.float64).ravel()
        stack = []
        for level in levels[:-1]:
            x = np.zeros_like(b)
            level.presmoother(level.A, x, b)
            stack.append((level, x, b))
            b = level.R @ (b - level.A @ x)
        correction = hierarchy.coarse_solver(levels[-1].A, b)
        for level, x, b in reversed(stack):
            x += level.P @ correction
            level.postsmoother(level.A, x, b)
            correction = x
        return correction

    return LinearOperator(fine.shape, matvec=apply, dtype=fine.dtype)


class FrozenFactor:
    """Use a reference direct factor for defect correction with the current operator."""
    def __init__(self, net, border):
        self.net = net
        self.border = border
        self.factor = None
        self.count = 0
        self.retries = 0
        self.cg_iterations = 0
        self.cg_residual = 0.
        self.budget_fallback = None
        self.is_probe = False
        self.short_step = False
        self.preconditioner = None
        self.cg_info = {}
        self._progress_signature = None
        self.native_stats = None
        self.pre_steady = False
        self.transient_copper = False
        self.steady_sweeps = False
        self._recycle = False
        self._history = None
        self.history_step = None
        self.native = None
        self.diagonal_workspace = None

    def _scratch(self):
        from .native_amg import DiagonalWorkspace
        if self.diagonal_workspace is None:
            self.diagonal_workspace = DiagonalWorkspace()
        return self.diagonal_workspace

    def _free_scratch(self):
        if self.diagonal_workspace is not None:
            self.diagonal_workspace.close()
            self.diagonal_workspace = None

    def begin_fixed_steady(self):
        """One independent Picard trial, even when ampacity reuses the AMG hierarchy."""
        self._history = None
        self._recycle = self.net.iterative and not self.border and not self.retries
        if self._recycle:
            self.steady_sweeps = True

    def close(self):
        self._free_scratch()
        self._recycle = False
        self._history = None
        if self.native is not None:
            self.native.close()
            self.native = None
        self.preconditioner = None
        self.cg_info = {}
        factor = getattr(self, 'factor', None)
        self.factor = None
        if factor is not None:
            close_fn = getattr(factor, 'close', None)
            if close_fn is not None:
                try:
                    close_fn()
                except Exception:
                    pass
            inner = getattr(factor, 'lu', None)
            inner_close = getattr(inner, 'close', None) if inner is not None else None
            if inner_close is not None:
                try:
                    inner_close()
                except Exception:
                    pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _guard_border_jacobi(self, matrix):
        # JacobiCG borrows CSR but must convert CSC, including during a probe.
        n, nnz = int(matrix.shape[0]), int(matrix.nnz)
        convert = 16*nnz + 8*(n+1) if matrix.format != 'csr' else 0
        safe, check = memory.check_desktop_growth('border_jacobi', 112*n + convert, reclaim=True)
        if not safe:
            self.close()
            mib = 1 << 20
            detail = (f"（新增需 {check['growth_bytes']/mib:.1f} MiB，"
                      f"可新增 {check['growth_budget_bytes']/mib:.1f} MiB，"
                      f"已驻留 {check['rss_bytes']/mib:.1f} MiB）") if 'growth_bytes' in check else ''
            raise memory.MemoryGuardError('附加边界节点的对角 CG 超出内存预算'+detail)
        return check

    def _setup_amg(self, matrix):
        if not self.border and getattr(self.net, 'aggregate_steady', False):
            # Guard the live footprint at every phase of the reduced setup.
            # An unavailable or invalid coarse operator cannot change K.
            from .aggregation import build
            report = self.cg_info['aggregation'] = {}
            try:
                self.preconditioner = build(self.net, matrix, report)
                self.cg_info.update(method='amg', smoother='aggregation',
                                    setup_s=report['setup_s'], setup_peak_bytes=report['setup_peak_bytes'])
            except InvalidThermalOperator:
                self.close()
                raise
            except (ImportError, MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                self.preconditioner = None
                self.cg_info['fallback'] = 'aggregation_unavailable'
                report['reason'] = str(exc)[:200]
            if self.preconditioner is None:
                safe, check = memory.check_desktop_growth(
                    'aggregation_jacobi', 112*matrix.shape[0], reclaim=True)
                report['jacobi_budget'] = check
                if not safe:
                    self.close()
                    raise memory.MemoryGuardError('聚合与对角 CG 均超出内存预算')
            return
        # Reserve hierarchy, setup workspaces and the retained finest operator.
        n, nnz = int(matrix.shape[0]), int(matrix.nnz)
        required = 160*nnz + 192*n
        fill = 0
        if self.border and matrix.format in ('csr', 'csc'):
            # Several macro rows may induce disjoint fill in PyAMG's R @ A @ P.
            # Square Python ints, not the CSR/CSC index dtype. Reserve this
            # workspace alongside the hierarchy, including on isolated probes.
            degrees = [int(d) for d in np.diff(matrix.indptr[-self.border-1:])]
            fill = 12 * sum(d*d for d in degrees)
            self.cg_info.update(border_degree=max(degrees), border_fill_bytes=fill)
        ok, check = memory.check_desktop_growth('amg_setup', required + fill)
        self.cg_info.update(budget=check)
        if not ok:
            self.cg_info['fallback'] = ('high_degree_border' if fill and required <= check.get('growth_budget_bytes',0)
                                        else 'budget')
            if self.border:
                self.cg_info['jacobi_budget'] = self._guard_border_jacobi(matrix)
            return
        start = time.perf_counter()
        try:
            from pyamg import ruge_stuben_solver
            # Never use the default dense coarse inverse, even if coarsening stalls.
            sweep = ('gauss_seidel', dict(sweep='symmetric', iterations=2))
            smoothers = {}
            if self.steady_sweeps:
                # One adjoint pair per level retains a symmetric V-cycle for
                # PCG. Use the original symmetric coarse solver in both cases.
                smoothers.update(presmoother=('gauss_seidel', dict(sweep='forward')),
                                 postsmoother=('gauss_seidel', dict(sweep='backward')))
            hierarchy = ruge_stuben_solver(matrix.tocsr(copy=True), max_levels=12,
                                           max_coarse=32, coarse_solver=sweep, **smoothers)
            if len(hierarchy.levels) < 2 or hierarchy.operator_complexity() > 4:
                self.cg_info['fallback'] = 'complexity'
                return
            self.preconditioner = _fixed_v_cycle(hierarchy)
            if self.steady_sweeps:
                self.cg_info['smoother'] = 'forward_backward'
            self.cg_info['method'] = 'amg'
        except (ImportError, MemoryError, RuntimeError, ValueError) as exc:
            self.cg_info['fallback'] = type(exc).__name__
        finally:
            self.cg_info.update(setup_s=time.perf_counter()-start, setup_peak_bytes=memory.peak_rss_bytes())

    def _resume_after_pressure(self, matrix, bordered):
        """Only retry memory failures, at a fresh linear solve, never mid-CG."""
        stats = self.native_stats
        if not stats.get('memory_paused'):
            return
        if self.border and stats.get('block_border') == self.border:
            from .native_amg import setup_growth
            extra = setup_growth(matrix, block=True)
        elif bordered:
            from .bordered_amg import setup_growth
            extra = setup_growth(matrix, self.border)
        else:
            from .native_amg import setup_growth
            extra = setup_growth(matrix)
        # Include the live fallback preconditioner. Do not credit hypothetical
        # releases, and never have two active hierarchies during reconstruction.
        margin = max(64 << 20, int((memory.process_rss_bytes()+extra) * .05))
        if not memory.check_desktop_growth('amg_recovery', extra + margin)[0]:
            stats['memory_ready'] = 0
            return
        stats['memory_ready'] = stats.get('memory_ready', 0) + 1
        # Two good snapshots, increasing to four/eight on recurrent pressure.
        if stats['memory_ready'] < min(8, 2 * stats['memory_pauses']):
            return
        self.close()
        if stats.get('steady'):
            self.begin_fixed_steady()
        self._progress_signature = None
        stats.pop('diagonal_active', None)
        stats.pop('fallback', None)
        stats.pop('fallback_code', None)
        stats.pop('memory_ready', None)
        stats.pop('memory_paused', None)
        stats['memory_retry'] = True
        # The appropriate native constructor repeats the full admission check.

    def _short_parallel(self, matrix, rhs, initial, stats):
        """Try the existing 40-iteration shortcut on the current solve's own team."""
        from .native_amg import solve_diagonal
        try:
            with fvm.mkl_threads(1):
                x, it, residual = solve_diagonal(matrix, rhs, initial, stats['threads'],
                                                 large=True, short=True, stats=stats, workspace=self._scratch())
        except InvalidThermalOperator:
            raise
        except AttributeError:
            # Existing DLLs have a 5000-iteration diagonal solve, which would
            # defeat this bounded trial. Keep the original SciPy trial instead.
            stats['short_unavailable'] = True
        except (OSError, RuntimeError, ValueError, MemoryError, FloatingPointError) as exc:
            self.short_step = False
            stats['short_retries'] = stats.get('short_retries', 0) + 1
            stats['last_short_rejection'] = _native_reason(exc)
        else:
            stats['short_calls'] = stats.get('short_calls', 0) + 1
            stats['short_iterations'] = stats.get('short_iterations', 0) + it
            self.cg_iterations += it
            self.cg_residual = max(self.cg_residual, residual)
            if progress.is_active():
                progress.emit_now(adaptive_solver='cg+short_omp', native_threads=stats.get('actual_threads'),
                                  adaptive_fallback=None, cg_iterations=self.cg_iterations, cg_residual_W=residual)
            return x

    def _fixed_pulse_solve(self, matrix, rhs, initial, stats):
        """Project the initial guess only within one fixed large-board stage."""
        from .krylov_history import KrylovHistory
        meta, self.history_step = self.history_step, None
        if (meta is None or initial is None or rhs.shape != initial.shape
                or rhs.shape not in ((matrix.shape[0],), (matrix.shape[0], 1))
                or stats.get('krylov_disabled')):
            self._history = None
            return self.native.solve(matrix, rhs, initial)
        # A neighboring dt may reuse the AMG preconditioner but not these Ax
        # pairs. Do not retain the old sparse matrix after the stage changes.
        if self._history is not None and self._history.A is not matrix:
            self._history = None
        errors = (ArithmeticError, RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError)
        if self._history is None:
            if not memory.check_desktop_growth('pulse_history', 24 * rhs.nbytes)[0]:
                stats['krylov_disabled'] = 'budget'
                return self.native.solve(matrix, rhs, initial)
        try:
            if self._history is None:
                self._history = KrylovHistory(matrix, stats)
            if meta.get('reset'):
                self._history.clear()
            seed = initial.ravel()
            predicted = self._history.before(rhs.ravel(), seed, meta)
        except errors as exc:
            self._history = None
            stats['krylov_disabled'] = type(exc).__name__
            return self.native.solve(matrix, rhs, initial)
        try:
            x, it, residual, ax = self.native.solve_with_image(matrix, rhs, predicted.reshape(rhs.shape))
        except errors as exc:
            if predicted is seed:
                raise
            # Throw away the prediction and retry the original RHS/guess
            # before allowing the normal same-step fallback.
            self._history = None
            stats['krylov_disabled'] = type(exc).__name__
            stats['krylov_retries'] = stats.get('krylov_retries', 0) + 1
        else:
            try:
                # solve_with_image checks the true FP64 residual on today's A.
                self._history.after(x.ravel(), ax.ravel(), meta)
            except errors as exc:
                self._history = None
                stats['krylov_disabled'] = type(exc).__name__
            return x, it, residual
        return self.native.solve(matrix, rhs, initial)

    def _cg(self, matrix, rhs, initial):
        from .coupled import CGNotConverged
        stats = self.native_stats
        bordered = bool(self.border and stats and stats.get('schur_border') == self.border)
        block = bool(self.border and stats and stats.get('block_border') == self.border)
        if (self.short_step and stats and stats.get('large_board')
                and (not self.border or (block and stats.get('fixed_block')))
                and not stats.get('short_unavailable') and not stats.get('fallback')):
            result = self._short_parallel(matrix, rhs, initial, stats)
            if result is not None:
                return result
        if self.short_step and self.border:
            # The old DLL may lack the bounded full-matrix kernel. A
            # generic short SciPy trial would bypass the block solver.
            self.short_step = False
        candidate = stats is not None and not self.short_step and (bordered or block or not self.border)
        if candidate:
            from .native_amg import supported_size as native_size
            candidate = native_size(matrix, large=bool(stats.get('large_board')))
        # Positive C/dt is available only on the transient operator. A
        # previous failed steady setup or an event probe cannot opt us in.
        scale = getattr(self, 'mass_reference', 0.)
        fixed_shell = (candidate and self.border in (1, 3) and stats.get('large_board')
                       and (bordered or (block and stats.get('fixed_block')))
                       and not stats.get('variable_copper') and not stats.get('changing_boundary')
                       and 'steady_calls' in stats and 0 < scale < np.inf and matrix.format == 'csr')
        if (fixed_shell and stats.get('fallback_code') == 'hierarchy'
                and scale >= 2 * stats.get('hierarchy_failed_scale', np.inf)):
            # A larger dt can restore a usable AMG hierarchy. Do not rebuild
            # on every Picard RHS, or on a rejected step that halves dt.
            self.close()
            self._progress_signature = None
            stats['hierarchy_retries'] = stats.get('hierarchy_retries', 0) + 1
            for field in ('fallback', 'fallback_code', 'diagonal_active', 'hierarchy_failed_scale'):
                stats.pop(field, None)
        if (candidate and self.pre_steady and getattr(self.net, 'auto_diagonal', False)
                and not self.is_probe and not scale and not stats.get('memory_pauses')
                and 'fallback' not in stats and 'steady_calls' not in stats):
            # The fully assembled auto plan already denied AMG setup.
            # Use the normal recovery policy on subsequent linear solves.
            stats.update(fallback='AMGCL setup budget', fallback_code='memory_budget',
                         memory_paused=True, memory_ready=0, memory_pauses=1)
        elif candidate and stats.get('memory_paused'):
            self._resume_after_pressure(matrix, bordered)
        if candidate and 'fallback' not in stats:
            self._free_scratch()
            try:
                from .native_amg import FixedAMG
                if self.native is not None:
                    # The live hierarchy is already in RSS. Only reserve work
                    # vectors for this solve, not a second copy of the setup.
                    reuse_bytes = 64 * matrix.shape[0]
                    if stats.get('variable_copper') or stats.get('changing_boundary') or stats.get('step_reuse'):
                        # CSR conversion and symmetry check for the current K(T).
                        reuse_bytes += 40*matrix.nnz + 16*matrix.shape[0]
                    if not memory.check_desktop_growth('amg_reuse', reuse_bytes)[0]:
                        raise MemoryError('AMGCL reuse budget')
                with fvm.mkl_threads(1):
                    if self.native is None:
                        if bordered:
                            from .bordered_amg import FixedBorderedAMG, supported_size
                            if not supported_size(matrix, self.border, large=bool(stats.get('large_board'))):
                                raise ValueError('unsupported enclosure operator size')
                            self.native = FixedBorderedAMG(matrix, stats, self.border)
                        elif block:
                            self.native = FixedAMG(matrix, stats, border=self.border)
                        else:
                            self.native = FixedAMG(matrix, stats)
                        method = 'amgcl+schur' if bordered else 'amgcl+block' if block else 'amgcl'
                        self.cg_info.update(method=method,
                                            requested_threads=stats['threads'], setup_s=self.native.setup_s)
                    if bordered and stats.get('krylov_history'):
                        meta, self.history_step = self.history_step, None
                        x, it, residual = self.native.solve(matrix, rhs, initial, history_step=meta)
                    elif (stats.get('large_board') and (stats.get('krylov_history')
                          or (stats.get('steady_history') and self.history_step is not None
                              and self.history_step.get('stage') == 'steady'))
                          and not stats.get('variable_copper') and not stats.get('changing_boundary')
                          and not self.border and not stats.get('steady')):
                        x, it, residual = self._fixed_pulse_solve(matrix, rhs, initial, stats)
                    elif (stats.get('steady') and self._recycle and initial is not None
                          and rhs.shape == initial.shape and rhs.shape in ((matrix.shape[0],), (matrix.shape[0], 1))):
                        # The native verifier already computed Ax on this exact
                        # matrix. Keep its checked image as the next history pair.
                        seed = self._steady_seed(matrix, rhs.ravel(), initial)
                        x, it, residual, ax = self.native.solve_with_image(matrix, rhs, seed)
                        if self._history is not None:
                            try:
                                self._history.after(x.ravel(), ax.ravel(), self._steady_meta)
                            except MemoryError:
                                self._drop_history('allocation')
                    else:
                        x, it, residual = self.native.solve(matrix, rhs, initial)
            except InvalidThermalOperator:
                self.close()
                raise
            except (OSError, ImportError, AttributeError, RuntimeError, ValueError, MemoryError,
                    np.linalg.LinAlgError, FloatingPointError) as exc:
                # Rebuild on CPU, including the ordinary PyAMG memory check.
                stats.update(fallback=_native_reason(exc), fallback_code=_amgcl_code(exc))
                if fixed_shell and stats['fallback_code'] == 'hierarchy':
                    stats['hierarchy_failed_scale'] = float(scale)
                if isinstance(exc, ThreadLimitChanged):
                    stats['thread_limit'] = dict(requested=exc.requested, available=exc.available,
                                                 reason=exc.reason)
                stats.pop('memory_retry', None)
                if isinstance(exc, MemoryError):
                    stats['memory_paused'] = True
                    stats['memory_ready'] = 0
                    stats['memory_pauses'] = stats.get('memory_pauses', 0) + 1
                self.close()
                if stats.get('steady'):
                    # Retry from the original Picard state with a fresh CPU
                    # history. A rejected native result is never recycled.
                    self.begin_fixed_steady()
                self._progress_signature = None
                self.history_step = None
                if progress.is_active():
                    progress.emit_now(adaptive_solver='cg', adaptive_fallback=None,
                                      native_threads=None, amgcl_reason=_amgcl_failure(exc))
                backup = getattr(self.net, 'gpu_retry', None)
                if backup is not None and not self.is_probe and not self.border:
                    recovered = backup.retry_after_native(matrix, rhs, stats['fallback_code'])
                    if recovered is not None:
                        stats['gpu_recovery'] = True
                        return recovered.reshape(rhs.shape)
            else:
                if stats.pop('memory_retry', False):
                    stats['memory_resumes'] = stats.get('memory_resumes', 0) + 1
                stats['calls'] += 1
                self.cg_info['threads'] = stats.get('actual_threads')
                self.cg_iterations += it
                self.cg_residual = max(self.cg_residual, residual)
                if progress.is_active():
                    progress.emit_now(adaptive_solver='cg+' + self.cg_info['method'], adaptive_fallback=None,
                                      native_threads=self.cg_info['threads'],
                                      amgcl_reason=None,
                                      cg_iterations=self.cg_iterations, cg_residual_W=residual)
                return x
        elif (stats is not None and 'fallback' not in stats and not self.short_step
              and (bordered or block or not self.border) and not self.cg_info and progress.is_active()):
            # The only remaining gate above is the actual assembled matrix size.
            progress.update(amgcl_reason=f'AMGCL 未启用，矩阵规模不适用（{matrix.shape[0]} 行，{matrix.nnz} 非零元）')
        if self.short_step:
            try:
                return self._cg_once(matrix, rhs, initial, trial=True)
            except CGNotConverged:
                # Only retry once per (dt, weight). Leave cg_info empty so the
                # normal AMG budget and complexity checks run on the retry.
                self.short_step = False
        shell_retry = fixed_shell and (stats.get('memory_paused') or
                       (stats.get('fallback_code') == 'hierarchy' and 'hierarchy_failed_scale' in stats))
        bare_retry = (candidate and self.transient_copper and not self.border
                      and (stats.get('variable_copper') or stats.get('large_board')) and stats.get('memory_paused'))
        steady_retry = (candidate and self.pre_steady and not self.is_probe and not scale
                        and stats.get('memory_paused') and 'steady_calls' not in stats
                        and (not self.border or self.border in (1, 3)))
        counter = 'pre_steady_diagonal' if steady_retry else 'diagonal'
        if ((steady_retry or shell_retry or bare_retry) and not stats.get(counter+'_disabled')
                and self.preconditioner is None):
            # Keep the hierarchy suspended. The pre-pulse reference has its
            # own SPD check and counters, independent of transient mass terms.
            from .native_amg import solve_diagonal
            reason = 'hierarchy' if stats.get('fallback_code') == 'hierarchy' else 'budget'
            if progress.is_active():
                progress.emit_now(adaptive_solver='cg+diagonal_omp', native_threads=None, adaptive_fallback=reason)
            try:
                with fvm.mkl_threads(1):
                    options = dict(large=bool(stats.get('large_board')), stats=stats, workspace=self._scratch())
                    if steady_retry:
                        options['steady'] = True
                    elif shell_retry:
                        options['enclosure'] = True
                    x, it, residual = solve_diagonal(matrix, rhs, initial, stats['threads'], **options)
            except (InvalidThermalOperator, memory.MemoryGuardError):
                raise
            except (OSError, AttributeError, RuntimeError, ValueError, MemoryError,
                    FloatingPointError) as exc:
                if isinstance(exc, MemoryError):
                    stats[counter+'_budget_skips'] = stats.get(counter+'_budget_skips', 0) + 1
                else:
                    stats[counter+'_disabled'] = type(exc).__name__
                if not steady_retry:
                    stats.pop('diagonal_active', None)
                if self.cg_info.get('method') == 'diagonal_omp':
                    self.cg_info = {}
                self._progress_signature = None
            else:
                stats[counter+'_calls'] = stats.get(counter+'_calls', 0) + 1
                used = stats.get('actual_threads')
                if not steady_retry:
                    stats['diagonal_active'] = True
                self.cg_info.update(method='diagonal_omp', threads=used, fallback=reason)
                self.cg_iterations += it
                self.cg_residual = max(self.cg_residual, residual)
                if progress.is_active():
                    progress.emit_now(adaptive_solver='cg+diagonal_omp', native_threads=used, adaptive_fallback=reason,
                                      cg_iterations=self.cg_iterations, cg_residual_W=residual)
                return x
        try:
            return self._cg_once(matrix, rhs, initial, trial=False)
        except CGNotConverged:
            if self.cg_info.get('smoother') != 'forward_backward':
                raise
        # Release the failed solve (including its traceback) before rebuilding.
        # The retry still uses the same physical operator and residual gate.
        self.close()
        self.steady_sweeps = False
        self._progress_signature = None
        self.retries += 1
        return self._cg_once(matrix, rhs, initial, trial=False)

    def _cg_once(self, matrix, rhs, initial, *, trial):
        from .coupled import JacobiCG
        self._free_scratch()
        large = matrix.shape[0] >= 100000 and np.dtype(np.intp).itemsize == 8
        # Sparse CG/AMG work is effectively single-threaded here; the
        # 1/2/4/8-thread benchmark on an adaptive case showed 1 thread fastest
        # (1.51 s vs 1.88/2.25/2.58 s) because MKL/OpenMP pool overhead adds
        # without parallelizing SciPy's sparse matvec.
        with fvm.mkl_threads(1):
            checked_border = False
            if not trial and not self.cg_info:
                self.cg_info['method'] = 'jacobi'
                if large or getattr(self.net, 'aggregate_steady', False):
                    self._setup_amg(matrix)
                    checked_border = 'jacobi_budget' in self.cg_info
                if self.preconditioner is None:
                    self.cg_info['method'] = 'jacobi'
                else:
                    self.cg_info['method'] = 'amg'
            # Picard changes the operator: reuse only the fixed SPD preconditioner.
            if self.border and self.preconditioner is None and not checked_border:
                budget = self._guard_border_jacobi(matrix)
                if not trial:
                    self.cg_info['jacobi_budget'] = budget
            method = 'cg+amg' if self.preconditioner is not None else 'cg+jacobi'
            fallback = self.cg_info.get('fallback')
            active = progress.is_active()
            signature = (method, fallback)
            if active and signature != self._progress_signature:
                self._progress_signature = signature
                progress.emit_now(adaptive_solver=method, adaptive_fallback=fallback, native_threads=None)

            # Engine Q is (n, 1); avoid broadcasting a 1-D CG vector against
            # a 2-D RHS into a dense (n, n) temporary while sampling residuals.
            rhs_flat = None
            if np.ndim(rhs) == 1:
                rhs_flat = rhs
            elif np.ndim(rhs) == 2 and rhs.shape[1] == 1:
                rhs_flat = rhs[:, 0]

            def _report(iteration, xk):
                fields = dict(
                    adaptive_solver=method,
                    adaptive_fallback=fallback,
                    cg_iterations=self.cg_iterations + iteration,
                )
                # Residual evaluation costs one extra matvec; sample it sparsely
                # so the iteration counter remains live without slowing CG.
                if rhs_flat is not None and (iteration == 1 or iteration % 50 == 0):
                    fields['cg_residual_W'] = float(np.linalg.norm(rhs_flat - matrix @ xk))
                progress.update(**fields)

            # Reuse *only* a CG initial guess. Never change the physical RHS,
            # Picard relaxation, residual tolerances or accepted temperature.
            recycle = (self._recycle and self.preconditioner is not None
                       and not trial and rhs_flat is not None and initial is not None)
            if recycle:
                seed = self._steady_seed(matrix, rhs_flat, initial)
            else:
                seed = initial
            solver = JacobiCG(matrix, self.preconditioner,
                              maxiter=40 if trial else 5000,
                              on_iteration=_report if active else None)
            try:
                solution = solver.solve(rhs, seed)
            finally:
                self.cg_iterations += solver.iterations
            if recycle and self._history is not None:
                try:
                    x = solution.ravel()
                    self._history.after(x, matrix @ x, self._steady_meta)
                except MemoryError:
                    self._drop_history('allocation')
            self.cg_residual = max(self.cg_residual, solver.residual)
            if active:
                progress.emit_now(
                    adaptive_solver=method,
                    adaptive_fallback=fallback,
                    cg_iterations=self.cg_iterations,
                    cg_residual_W=solver.residual,
                )
            return solution

    def _drop_history(self, reason):
        self._history = None
        self._recycle = False
        self.cg_info['history_skip'] = reason

    def _steady_seed(self, matrix, rhs, initial):
        """Project recent solutions of this *same* fixed SPD system only."""
        from .krylov_history import KrylovHistory
        try:
            if self._history is None:
                # Ten persistent FP64 vectors, plus CG and projection workspaces.
                if not memory.check_desktop_growth('steady_history', 24 * rhs.nbytes)[0]:
                    self._drop_history('budget')
                    return initial
                self._history = KrylovHistory(matrix, self.cg_info)
                self._steady_meta = dict(stage='steady', iteration=0, dt=None,
                                         weight=None, scale=None, start=None)
            elif self._history.A is not matrix:
                self._drop_history('matrix_changed')
                return initial
            self._steady_meta['iteration'] += 1
            x0 = initial.ravel()
            guess = self._history.before(rhs, x0, self._steady_meta)
            return guess.reshape(initial.shape)
        except MemoryError:
            self._drop_history('allocation')
            return initial

    def solve(self, matrix, rhs, signature, initial=None, *, frozen_increment=None):
        if hasattr(self.net, 'mixed_backend'):
            return self._mixed(matrix, rhs, signature, initial, frozen_increment)
        if self.net.iterative or self.budget_fallback == 'cg':
            return self._cg(matrix, rhs, initial)
        if not getattr(self.net, 'auto_direct_retry', False):
            return self._direct(matrix, rhs, signature, initial)
        try:
            return self._direct(matrix, rhs, signature, initial)
        except (MemoryError, OSError, ImportError):
            # Only retry resource/library failures. Invalid or singular
            # physics and user cancellation must still reach the caller.
            if self.budget_fallback == 'cg':
                raise
        # Drop the exception traceback and any temporary factor before CG.
        return self._retry_cg(matrix, rhs, initial)

    def _mixed(self, matrix, rhs, signature, initial, frozen_increment=None):
        # PicardStepper owns a separate direct factor per (dt, weight), and
        # isolates event probes from both the main stage and steady solve.
        backend = self.net.mixed_backend
        old = self.factor
        if ((self.border == 3 and getattr(self.net.boundary, 'enclosed', False))
                or (self.border == 1 and getattr(self.net.boundary, 'distributed', False))):
            from .mixed_backend import MixedShellFactor
            if old is None:
                self.factor = MixedShellFactor(backend, self.border)
            before = backend.stats['thermal']['factors']
            # Film averages cannot capture changing wall or air masses.
            self.factor.prepare(matrix)
            result = self.factor.solve(rhs, initial)
            self.count += backend.stats['thermal']['factors'] - before
            return result
        if old is not None:
            same = np.array_equal(signature, self.reference)
            # A moving hotspot can preserve every scalar face average.
            # Let the backend compare the actual matrix for local radiation.
            if same and signature.size == 6 and not getattr(self.net.boundary, 'local_radiation', False):
                return old.solve(rhs, initial=initial)
            # The first six entries are films. Compare every copper value
            # against the *factored* state, never the last successful trial.
            if (not same and not self.is_probe and old.route == 'direct'
                    and signature.size > 6 and self.reference is not None):
                ref = self.reference[6:]
                if (signature.shape == self.reference.shape
                        and np.array_equal(signature[:6], self.reference[:6])
                        and np.all(ref > 0.) and np.isfinite(ref).all()
                        and np.all(abs(signature[6:]-ref) <= .05*ref)):
                    # This hint belongs only to the same-step LU correction.
                    # Keep it separate from Krylov seeds, including on fallback.
                    if frozen_increment is None:
                        result = old.try_frozen(matrix, rhs)
                    else:
                        result = old.try_frozen(matrix, rhs, initial=frozen_increment)
                    if result is not None:
                        return result
                old.stats['frozen_rejections'] += 1
                self.retries += 1
        # Even an identical k(T) signature must not hide a different stage
        # matrix. The backend checks both graph and values before exact reuse.
        self.factor = backend.factor(matrix, reuse=old)
        self.reference = signature.copy()
        before = self.factor.stats['factors']
        result = self.factor.solve(rhs, initial=initial)
        # The ordinary physical solve above retains its library defaults.
        # Only subsequent defect solves for a transient stage can opt in.
        self.factor.transient_reference = (
            getattr(self, 'mass_reference', 0.) > 0. and not self.is_probe and signature.size > 6)
        self.count += self.factor.stats['factors'] - before
        return result

    def _retry_cg(self, matrix, rhs, initial):
        self.close()
        self.budget_fallback = 'cg'
        if not self.is_probe and getattr(self.net, 'auto_direct_retry', False):
            # All later main-step factors should skip the rejected route.
            from .coupled import JacobiCG
            self.net.iterative, self.net.factor = True, JacobiCG
            self.net.auto_solver_meta.update(solver='cg', budget_fallback='cg', auto_reason='direct_unavailable')
        return self._cg(matrix, rhs, initial)

    def _direct(self, matrix, rhs, signature, initial):
        if self.factor is not None:
            change = abs(signature-self.reference)
            if np.all(change <= .25*np.maximum(self.reference, 1e-18)):
                if (not change.any() and self.net.boundary.law is None
                        and not getattr(self.net.boundary, 'local_radiation', False)):
                    return self.factor.solve(rhs)
                solution = np.zeros_like(rhs) if initial is None else initial.copy()
                previous = np.inf
                for _ in range(6):
                    residual = rhs-matrix @ solution
                    norm = np.sum(abs(residual))
                    if norm <= 1e-11 + 1e-11*np.sum(abs(rhs)):
                        return solution
                    if norm >= .9*previous:
                        break
                    previous = norm
                    solution += self.factor.solve(residual)
            self.retries += 1
        # Guard 4: check memory before reusing OR replacing a direct factor.
        prev = self.factor
        n_est = matrix.shape[0]
        nl_est = max(1, int(getattr(self.net, 'nl', 1)))
        est = memory.estimate_bytes('fvm', n_est, max(1, n_est // nl_est))
        ok_cache, _ = memory.check_desktop_budget('factor_cache', est)
        can_reuse = (not self.border and isinstance(prev, fvm._PardisoFactor)
                     and prev.same_structure(matrix))
        if not ok_cache:
            return self._retry_cg(matrix, rhs, initial)
        if can_reuse:
            self.factor = fvm.lu_factor(matrix, reuse=prev)
            self.reference = signature.copy()
            self.count += 1
            return self.factor.solve(rhs)
        self.close()
        self.factor = Bordered(matrix, self.border) if self.border else self.net.factor(matrix)
        self.reference = signature.copy()
        self.count += 1
        return self.factor.solve(rhs)
