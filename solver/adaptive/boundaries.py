"""Bare-board and enclosed films and rectangular TIM contacts on a shared XY mesh."""
import time
import numpy as np
import scipy.sparse as sp
import progress

from pcbthermal import fvm, memory
from physics_nonlinear import film_coefficients
from thermal_ports import Bordered
from .materials import CopperLaw
from .projection import rectangle_area


def contacts(data, board):
    """Yield validated, non-overlapping contacts and their dynamic block index."""
    groups = [(None, data.get('pads', []))]
    for index, block in enumerate(data.get('heatsinkBlocks', [])):
        groups.append((index if block.get('dynamic') else None, block.get('pads', [])))
    seen = []
    for owner, rows in groups:
        for pad in rows:
            layer, x, y, w, h, coefficient = map(float, pad)
            if (not np.isfinite([layer, x, y, w, h, coefficient]).all()
                    or layer not in (1, board.layers) or min(w, h, coefficient) <= 0
                    or x < w/2 or x+w/2 > board.width*1000+1e-8
                    or y < h/2 or y+h/2 > board.height*1000+1e-8):
                raise ValueError('散热接触区尺寸、层号或换热系数无效')
            for k, u, v, a, b in seen:
                if k == layer and abs(x-u) < (w+a)/2-1e-7 and abs(y-v) < (h+b)/2-1e-7:
                    raise ValueError('同层散热接触区重叠')
            seen.append((layer, x, y, w, h))
            yield owner, int(layer)-1, x, y, w, h, coefficient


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
            if self.config.get('deductTimOcclusion', True):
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
        self.side = net.links.slab[:, None]*length
        self.variable = bool(self.config.get('autoNaturalConv') or (
            self.config.get('convectionInputMode') == 'conv_only' and
            (self.config.get('radiation') or {}).get('enabled')))

        self.enclosed = (data.get('environment') or {}).get('mode', 'bare') != 'bare'
        cfg = self.config.get('copperK') or {}
        self.law = CopperLaw(net, cfg) if cfg.get('enabled') else None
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
        ambient = self.board.ambient
        return np.asarray(film_coefficients(self.board, self.config, top, bottom,
                                            ambient+air, ambient+wall))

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
            rad = (self.conductance(coeff[3:])-self.radiation).ravel()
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
        air, wall = rise[-3:-1] if self.enclosed else (0., 0.)
        sink = self.sink.ravel() @ (fields.ravel()-wall)
        end = len(rise) - (3 if self.enclosed else 0)
        for (owner, pads), temp in zip(self.blocks.items(), rise[end-len(self.blocks):end]):
            for ids, g in pads:
                sink += g @ (rise[ids]-temp)

        def flows(target, h):
            return h * np.array([self.open[0] @ (fields[0]-target),
                                 self.open[1] @ (fields[self.bottom]-target),
                                 self.side.ravel() @ (fields.ravel()-target)])

        conv = flows(air, coeff[:3])
        rad = flows(wall, coeff[3:])
        up, down, side = conv + rad
        return dict(top_W=float(up), bottom_W=float(down), side_W=float(side),
                    convection_W=float(conv.sum()), radiation_W=float(rad.sum()),
                    heatsink_W=float(sink), T_top_mean_C=float(top), T_bot_mean_C=float(bottom))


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
        self.short_step = False
        self.preconditioner = None
        self.cg_info = {}
        self._progress_signature = None

    def close(self):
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

    def _setup_amg(self, matrix):
        # Reserve hierarchy, setup workspaces and the retained finest operator.
        required = memory.process_rss_bytes() + 160*matrix.nnz + 192*matrix.shape[0]
        ok, check = memory.check_desktop_budget('amg_setup', required)
        self.cg_info.update(budget=check)
        if not ok:
            self.cg_info['fallback'] = 'budget'
            return
        start = time.perf_counter()
        try:
            from pyamg import ruge_stuben_solver
            # Never use the default dense coarse inverse, even if coarsening stalls.
            sweep = ('gauss_seidel', dict(sweep='symmetric', iterations=2))
            hierarchy = ruge_stuben_solver(matrix.tocsr(copy=True), max_levels=12,
                                           max_coarse=32, coarse_solver=sweep)
            if len(hierarchy.levels) < 2 or hierarchy.operator_complexity() > 4:
                self.cg_info['fallback'] = 'complexity'
                return
            self.preconditioner = hierarchy.aspreconditioner(cycle='V')
            self.cg_info['method'] = 'amg'
        except (ImportError, MemoryError, RuntimeError, ValueError) as exc:
            self.cg_info['fallback'] = type(exc).__name__
        finally:
            self.cg_info.update(setup_s=time.perf_counter()-start, setup_peak_bytes=memory.peak_rss_bytes())

    def _cg(self, matrix, rhs, initial):
        from .coupled import CGNotConverged
        if self.short_step:
            try:
                return self._cg_once(matrix, rhs, initial, trial=True)
            except CGNotConverged:
                # Only retry once per (dt, weight). Leave cg_info empty so the
                # normal AMG budget and complexity checks run on the retry.
                self.short_step = False
        return self._cg_once(matrix, rhs, initial, trial=False)

    def _cg_once(self, matrix, rhs, initial, *, trial):
        from .coupled import JacobiCG
        large = matrix.shape[0] >= 100000 and np.dtype(np.intp).itemsize == 8
        # Sparse CG/AMG work is effectively single-threaded here; the
        # 1/2/4/8-thread benchmark on an adaptive case showed 1 thread fastest
        # (1.51 s vs 1.88/2.25/2.58 s) because MKL/OpenMP pool overhead adds
        # without parallelizing SciPy's sparse matvec.
        with fvm.mkl_threads(1):
            if not trial and not self.cg_info:
                self.cg_info['method'] = 'jacobi'
                if large:
                    self._setup_amg(matrix)
                if self.preconditioner is None:
                    self.cg_info['method'] = 'jacobi'
                else:
                    self.cg_info['method'] = 'amg'
            # Picard changes the operator: reuse only the fixed SPD preconditioner.
            method = 'cg+amg' if self.preconditioner is not None else 'cg+jacobi'
            fallback = self.cg_info.get('fallback')
            active = progress.is_active()
            signature = (method, fallback)
            if active and signature != self._progress_signature:
                self._progress_signature = signature
                progress.emit_now(adaptive_solver=method, adaptive_fallback=fallback)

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

            solver = JacobiCG(matrix, self.preconditioner,
                              maxiter=40 if trial else 5000,
                              on_iteration=_report if active else None)
            try:
                solution = solver.solve(rhs, initial)
            finally:
                self.cg_iterations += solver.iterations
            self.cg_residual = max(self.cg_residual, solver.residual)
            if active:
                progress.emit_now(
                    adaptive_solver=method,
                    adaptive_fallback=fallback,
                    cg_iterations=self.cg_iterations,
                    cg_residual_W=solver.residual,
                )
            return solution

    def solve(self, matrix, rhs, signature, initial=None):
        if self.net.iterative or self.budget_fallback == 'cg':
            return self._cg(matrix, rhs, initial)
        if self.factor is not None:
            change = abs(signature-self.reference)
            if np.all(change <= .25*np.maximum(self.reference, 1e-18)):
                if not change.any() and self.net.boundary.law is None:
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
            self.close()
            self.budget_fallback = 'cg'
            return self._cg(matrix, rhs, initial)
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
