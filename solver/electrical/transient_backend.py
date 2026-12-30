"""Per-pass backend policy. CPU remains authoritative on any rejected GPU solve."""
import os
import sys
from time import perf_counter

import numpy as np
from pcbthermal import memory


def _session(stats):
    if stats.get('gpu_solver') == 'amgx':
        from .amgx_backend import Session
    else:
        from .cudss_backend import Session
    return Session(stats)


def extended_quadtree_requested(data):
    """The experimental route must never be selected by 'auto' or an old project."""
    cfg = data.get('electrical') or {}
    return (cfg.get('transient_backend') == 'gpu' and cfg.get('quadtree_gpu') is True
            and cfg.get('quadtree_gpu_extended') is True and cfg.get('thermal_mode') == 'smart'
            and cfg.get('action', 'coupled') == 'coupled' and data.get('runMode') == 'pulse')


def _verify_extended(matrix, rhs, result, main):
    # Recheck the returned vector against the caller's actual full operator.
    # In particular, neither an old factor nor its upper triangle is a reference.
    if (not isinstance(result, np.ndarray) or result.shape != rhs.shape
            or result.dtype != np.float64 or not np.isfinite(result).all()):
        raise RuntimeError('invalid extended GPU result')
    residual = matrix @ result - rhs
    error = float(np.linalg.norm(residual, 1))
    balance = abs(float(residual.sum()))
    scaled = float(np.linalg.norm(residual) / (1. + np.linalg.norm(rhs)))
    if not (error < 1e-10 and balance < 1e-10 and scaled < 1e-10):
        raise RuntimeError('extended GPU residual rejected')
    main['max_l1_W'] = max(main['max_l1_W'], error)
    main['max_balance_W'] = max(main['max_balance_W'], balance)
    main['max_scaled_residual'] = max(main['max_scaled_residual'], scaled)


class TransientBackend:
    def __init__(self, data, eligible, *, quadtree=False):
        cfg = data.get('electrical') or {}
        requested = cfg.get('transient_backend', 'cpu')
        self.quadtree = bool(quadtree)
        self.stats = dict(requested=requested, actual='cpu', gpu_calls=0, cpu_calls=0,
                          cpu_probe_hits=0, cpu_probe_factors=0, gpu_seconds=0.,
                          main=dict(factors=0, reuse=0, max_l1_W=0.),
                          probe=dict(factors=0, reuse=0, max_l1_W=0.))
        self.session = None
        self.cpu_fallback = None
        self.wait_for_native = False
        self.enclosure_cpu = False
        self.extended = self.quadtree and extended_quadtree_requested(data)
        self.max_nodes = 700000 if self.extended else 500000
        self.max_nnz = 6000000
        copper = (data.get('nonlinear') or {}).get('copperK') or {}
        if self.quadtree and copper.get('enabled') and (not self.extended or copper.get('level', 1) != 1):
            eligible = False
        if self.extended:
            self.stats.update(experimental_extended=True, max_nodes=self.max_nodes,
                              variable_copper=bool(copper.get('enabled')))
            self.stats['main'].update(refactors=0, max_scaled_residual=0., max_balance_W=0.)
        self.enabled = requested in ('auto', 'gpu')
        # Neither experiment can promote a CPU / auto request or override the
        # existing desktop, board, numeric, memory or device admission checks.
        amgx = cfg.get('quadtree_amgx') is True
        refine = cfg.get('cudss_refine_reuse') is True
        if self.enabled and (amgx or refine):
            if not self.extended or (amgx and refine):
                self.disable('invalid_experimental_gpu_route')
            elif amgx:
                mode = cfg.get('amgx_reuse', 'resetup')
                if mode not in ('resetup', 'rebuild'):
                    self.disable('invalid_amgx_reuse')
                else:
                    self.stats.update(gpu_solver='amgx', amgx_reuse=mode)
                    if cfg.get('large_board_amgx') is True:
                        from .amgx_backend import LARGE_BOARD_LIMITS
                        self.max_nodes, self.max_nnz = LARGE_BOARD_LIMITS
                        self.stats.update(large_board_amgx=True, amgx_large_board_active=False,
                                          max_nodes=self.max_nodes, max_nnz=self.max_nnz)
            elif copper.get('enabled'):
                self.stats['cudss_refine_reuse'] = True
        if self.enabled and self.extended and cfg.get('cache_gpu_symmetry') is True:
            self.stats['cache_gpu_symmetry'] = True
        if self.enabled and self.quadtree:
            if not eligible:
                self.disable('quadtree_ineligible')
            elif sys.platform != 'win32' or np.dtype(np.intp).itemsize != 8 or os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1':
                self.disable('native_windows_x64_required')
            elif os.getenv('PCB_THERMAL_DISABLE_GPU') == '1':
                self.disable('disabled_by_environment')
        elif self.enabled:
            if not eligible:
                self.disable('adaptive_or_variable_matrix')
            elif sys.platform != 'win32' or np.dtype(np.intp).itemsize != 8 or os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1':
                self.disable('native_windows_x64_required')
            elif os.getenv('PCB_THERMAL_DISABLE_GPU') == '1':
                self.disable('disabled_by_environment')

        # Match the desktop capability probe even for saved GPU projects.
        # Explicitly hidden devices must not trigger DLL loading or CUDA init.
        if self.enabled and os.getenv('CUDA_VISIBLE_DEVICES', 'auto').strip() in ('', '-1'):
            self.disable('no visible CUDA device (CUDA_VISIBLE_DEVICES)')

    def fallback_stats(self):
        if self.enabled or self.cpu_fallback is None:
            return None
        self.cpu_fallback['gpu_fallback'] = self.stats.get('fallback')
        return self.cpu_fallback

    def prepare_enclosure_cpu(self, matrix, border):
        """Hand a fixed enclosure to its native CPU solver before the first RHS."""
        if not self.quadtree or not border:
            return None
        if self.enabled:
            self.disable('bordered_matrix')
        # Only the large-pulse policy can nominate a known shell. Recheck the
        # extended operator, not just the unbordered PCB used for admission.
        stats = self.cpu_fallback
        if (not stats or not stats.get('large_board') or stats.get('fallback')
                or stats.get('schur_border') != border
                or stats.get('variable_copper') or stats.get('changing_boundary')):
            return None
        from adaptive.bordered_amg import supported_size
        if not supported_size(matrix, border, large=True):
            return None
        self.enclosure_cpu = True
        return self.fallback_stats()

    def can_keep_probe(self, matrix):
        if sys.platform == 'emscripten' or os.getenv('PCB_THERMAL_DISABLE_PROBE_CACHE') == '1':
            return False
        # At this point both factors already exist. Require capacity for another
        # regular solve before retaining the probe across accepted steps.
        n = matrix.shape[0]
        required = memory.estimate_bytes('fvm', n, n, base=0.) + matrix.nnz*24
        if not memory.check_desktop_budget('probe_cache', required)[0]:
            self.stats['probe_cache_limited'] = True
            return False
        return True

    def close(self):
        session, self.session = self.session, None
        if session is not None:
            try:
                session.close()
            except Exception as exc:
                self.stats['cleanup_error'] = str(exc)[:160]

    def disable(self, reason):
        self.enabled = False
        self.stats['fallback'] = reason
        self.close()
        if self.quadtree:
            try:
                import progress
                if progress.is_active():
                    progress.emit_now(adaptive_solver=None, actual_backend='cpu', fallback_reason=reason)
            except Exception:
                pass

    def retry_after_native(self, matrix, rhs, code):
        """Promote the reserve GPU once, after discarding a rejected CPU factor."""
        if not self.enabled or not self.wait_for_native:
            return None
        self.wait_for_native = False
        self.stats['native_rejected'] = code
        # try_gpu already counted the pending main solve as CPU. Reclassify
        # this same RHS on acceptance, without double-counting a GPU refusal.
        self.stats['cpu_calls'] -= 1
        return self.try_gpu(matrix, rhs, 0, False)

    def try_gpu(self, matrix, rhs, border, probe, *, stage=None):
        s = self.stats
        if self.quadtree:
            # An adaptive probe must stay on the authoritative CPU factor and
            # must not disable a healthy main session.
            if probe or self.wait_for_native:
                s['cpu_calls'] += 1
                if s['gpu_calls']:
                    s['actual'] = 'mixed'
                return None
            n = matrix.shape[0]
            if self.enabled and border:
                self.disable('bordered_matrix')
            if self.enabled and not (100000 <= n <= self.max_nodes and 0 < matrix.nnz <= self.max_nnz):
                if s.get('large_board_amgx'):
                    s['size_rejection'] = dict(nodes=n, nnz=matrix.nnz)
                    self.disable('outside_amgx_large_board_range')
                else:
                    self.disable('outside_validated_size_range')
            if self.enabled:
                rhs = np.asarray(rhs)
                if rhs.ndim == 2 and rhs.shape[1] == 1:
                    rhs = rhs[:, 0]
                if rhs.ndim != 1 or rhs.shape[0] != n:
                    self.disable('invalid_rhs')
                elif self.extended and (matrix.shape != (n, n) or matrix.dtype != np.float64
                                        or rhs.dtype != np.float64):
                    self.disable('invalid FP64 operands')
            if self.enabled:
                large_amgx = False
                try:
                    required = 512*2**20 + 160*(matrix.nnz+n)
                    if s.get('large_board_amgx'):
                        from .amgx_backend import large_board_host_bytes, large_board_size
                        large_amgx = large_board_size(n, matrix.nnz)
                        if large_amgx:
                            required = large_board_host_bytes(n, matrix.nnz)
                    if self.extended:
                        # Both the live CPU assembly and the last GPU snapshot
                        # may still be resident during numerical refactorization.
                        required += memory.process_rss_bytes()
                        s['host_required_bytes'] = max(s.get('host_required_bytes', 0), int(required))
                    ok_host, snapshot = memory.check_desktop_budget('quadtree_gpu_host', required)
                    if not ok_host:
                        # Keep the rejected step, not a maximum from a different
                        # Picard iteration or a new reading after freeing cuDSS.
                        s['host_rejection'] = dict(snapshot, required_bytes=int(required),
                                                   accepted_gpu_calls=s['gpu_calls'])
                    reason = 'quadtree_host_budget'
                except Exception as exc:
                    ok_host = False
                    reason = f'{type(exc).__name__}: {exc}'[:160]
                if not ok_host:
                    self.disable(reason)
            if self.enabled:
                start = perf_counter()
                try:
                    if self.session is None:
                        self.session = _session(s)
                    b = np.ascontiguousarray(rhs)
                    if stage is not None and s.get('cudss_refine_reuse'):
                        result = self.session.solve(matrix, b, False, stage=stage)
                    else:
                        result = self.session.solve(matrix, b, False)
                    if self.extended:
                        _verify_extended(matrix, rhs, result, s['main'])
                    if result is not None:
                        s['gpu_calls'] += 1
                        if large_amgx:
                            s['amgx_large_board_active'] = True
                        s['actual'] = 'mixed' if s['cpu_calls'] else 'gpu'
                        try:
                            import progress
                            if progress.is_active():
                                hardware = {}
                                if s.get('gpu_solver') == 'amgx':
                                    hardware = dict(gpu_solver='amgx', gpu_pci_bus_id=s['device_pci_bus_id'],
                                                    gpu_device_name=s['device_name'])
                                progress.emit_now(adaptive_solver='gpu', actual_backend=s['actual'],
                                                  fallback_reason=None, **hardware)
                        except Exception:
                            pass
                        return result
                except Exception as exc:
                    self.disable(f'{type(exc).__name__}: {exc}'[:200])
                finally:
                    s['gpu_seconds'] += perf_counter() - start
            s['cpu_calls'] += 1
            if s['gpu_calls']:
                s['actual'] = 'mixed'
            return None
        if self.enabled and border:
            self.disable('bordered_matrix')
        if self.enabled and not (100000 <= matrix.shape[0] <= 500000 and matrix.nnz <= 6000000):
            self.disable('outside_validated_size_range')
        if self.enabled:
            start = perf_counter()
            try:
                if self.session is None:
                    if not memory.check_desktop_budget('gpu_host_buffers', 256*2**20 + matrix.nnz*96)[0]:
                        raise MemoryError('GPU host buffer budget')
                    self.session = _session(s)
                factors = s['probe' if probe else 'main']['factors']
                result = self.session.solve(matrix, rhs, probe)
                if result is not None:
                    s['gpu_calls'] += 1
                    s['actual'] = 'mixed' if s['cpu_calls'] else 'gpu'
                    if probe and s['probe']['factors'] == factors:
                        s['gpu_probe_reuses'] = s.get('gpu_probe_reuses', 0) + 1
                    return result
            except Exception as exc:
                self.disable(f'{type(exc).__name__}: {exc}'[:200])
            finally:
                s['gpu_seconds'] += perf_counter() - start
        s['cpu_calls'] += 1
        if s['gpu_calls']:
            s['actual'] = 'mixed'
        return None
