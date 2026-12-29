"""Check installed desktop solver paths with no downloads or builds.

Run python -B desktop/verify_hardware.py in the repository or
python -B verify_hardware.py in the Windows source kit.
Use --gpu to request a real cuDSS solve. Pass only trusted local DLL directories.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import sys
import sysconfig
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch


DESKTOP = Path(__file__).resolve().parent
NODES = 100_000
MAX_ERROR_K = 1e-7


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def exception_message(exc):
    return f'{type(exc).__name__}: {exc}'


def library_inventory():
    modules = ('numpy', 'scipy', 'shapely', 'psutil', 'threadpoolctl', 'pyamg', 'pypardiso')
    out = {}
    for name in (*modules, 'mkl'):
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        out[name] = dict(version=installed, module_found=find_spec(name) is not None if name in modules else None)
    return out


def thread_pools():
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return None
    return threadpool_info()


def local_directory(path):
    path = Path(path)
    require(path.is_absolute() and not path.as_posix().startswith('//'),
            'DLL root must be an absolute local directory')
    resolved = path.resolve()
    require(not resolved.as_posix().startswith('//'), 'DLL root resolves to a network path')
    return resolved


def local_dll(root, relative):
    path = root / relative
    if not path.is_file():
        return None
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(root), f'DLL resolves outside its trusted root: {path}')
    return resolved


def windows_system_directory():
    kernel = ctypes.WinDLL('kernel32.dll', winmode=0x800)
    read = kernel.GetSystemDirectoryW
    read.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
    read.restype = ctypes.c_uint
    name = ctypes.create_unicode_buffer(32768)
    require(0 < read(name, len(name)) < len(name), 'Windows system directory unavailable')
    return local_directory(name.value)


def mkl_runtime():
    path = os.environ.get('PYPARDISO_MKL_RT')
    if path:
        config = Path(path)
        require(config.name.lower().startswith('mkl_rt') and config.suffix.lower() == '.dll',
                'Expected PYPARDISO_MKL_RT to identify an MKL runtime DLL')
        return local_dll(local_directory(config.parent), config.name)
    root = local_directory(Path(sys.prefix) / 'Library' / 'bin')
    for name in ('mkl_rt.2.dll', 'mkl_rt.dll'):
        if runtime := local_dll(root, name):
            return runtime
    return None


def verify_solution(matrix, rhs, solution, expected):
    import numpy as np

    require(solution.shape == expected.shape and np.isfinite(solution).all(), 'Invalid solution vector')
    delta = matrix @ solution - rhs
    scaled = float(np.linalg.norm(delta) / (1 + np.linalg.norm(rhs)))
    error = float(np.max(np.abs(solution - expected)))
    require(scaled <= 1e-10 and error <= MAX_ERROR_K,
            f'Solution rejected, scaled residual {scaled:.4g}, maximum error {error:.4g} K')
    return dict(residual_l1_W=float(np.linalg.norm(delta, 1)), residual_scaled=scaled, max_error_K=error)


def check_cpu(matrix, rhs, expected, fvm, report):
    start = perf_counter()
    fallbacks = fvm.pardiso_stats()['fallbacks']
    factor = fvm.lu_factor(matrix)
    try:
        solution = factor.solve(rhs)
        actual = 'pardiso' if isinstance(factor, fvm._PardisoFactor) else 'superlu'
    finally:
        fvm._close_factor(factor)
    report.update(status='passed', executed=True, backend=actual, wall_s=perf_counter()-start,
                  pardiso_fallbacks=fvm.pardiso_stats()['fallbacks'] - fallbacks,
                  **verify_solution(matrix, rhs, solution, expected))
    return solution


def check_cpu_fallback(matrix, rhs, expected):
    from adaptive.boundaries import FrozenFactor
    from electrical.transient_backend import TransientBackend

    # Force the production admission guard to choose CPU without opening CUDA.
    backend = TransientBackend(dict(electrical=dict(transient_backend='gpu')), False, quadtree=True)
    factor = FrozenFactor(SimpleNamespace(iterative=True), 0)
    try:
        require(backend.try_gpu(matrix, rhs, 0, False) is None and backend.stats['cpu_calls'] == 1
                and backend.stats.get('actual') == 'cpu' and not backend.stats['gpu_calls'],
                'Ineligible request did not select CPU')
        solution = factor.solve(matrix, rhs, None)
        return dict(status='passed', executed=True, test='controlled_admission_rejection',
                    backend=factor.cg_info.get('method'), preconditioner_fallback=factor.cg_info.get('fallback'),
                    iterations=factor.cg_iterations, acceleration=backend.stats,
                    **verify_solution(matrix, rhs, solution, expected))
    finally:
        factor.close()
        backend.close()


def check_amgcl(root, threads, matrix, rhs, expected):
    from adaptive import native_amg

    path = local_dll(root, 'amg_cpu.dll')
    if path is None or not threads:
        return dict(status='skipped', executed=False, file=str(path) if path else None,
                    reason='CPU policy disabled native AMGCL' if path else 'AMGCL DLL unavailable')
    stats = dict(threads=threads, setups=0)
    setup = dict(file=str(path), requested_threads=threads, executed=False)
    try:
        factor = native_amg.FixedAMG(matrix, stats)
        try:
            setup['executed'] = True
            solution, iterations, _ = factor.solve(matrix, rhs, None)
        finally:
            factor.close()
        return dict(setup, status='passed', iterations=iterations, setups=stats['setups'],
                    **verify_solution(matrix, rhs, solution, expected))
    except Exception as exc:
        return dict(setup, status='failed', reason=exception_message(exc), setups=stats['setups'])


def check_raster(root, threads):
    import numpy as np
    from pcbthermal.native_raster import desktop_kernels

    path = local_dll(root, 'raster_cpu.dll')
    if path is None:
        return dict(status='skipped', executed=False, reason='Raster DLL unavailable')
    raster = desktop_kernels()
    require(raster is not None, f'Raster DLL or a dependency could not be loaded: {path}')
    require(raster.threads == threads, 'Raster DLL thread policy differs from CPU profile')
    topo = SimpleNamespace(layers=1, ny=2, nx=2, pitch=.1, y_origin=0.,
                           labels=np.ones((1, 2, 2), dtype=np.int32),
                           blocked_x=np.zeros((1, 2, 1), dtype=bool),
                           blocked_y=np.zeros((1, 1, 2), dtype=bool))
    mesh = SimpleNamespace(origin=np.array([[0, 0], [1, 0]], dtype=np.int64),
                           size=np.array([1, 1], dtype=np.int64),
                           faces=np.array([[0, 1, 0]], dtype=np.int64), pitch=np.full(2, .0001))
    mixed = raster.islands(topo, mesh)
    width = raster.widths(topo, mesh)
    require(mixed == 0 and np.allclose(width, [[.0001]], rtol=0., atol=1e-14),
            'Native raster result differs from the analytic fixture')
    return dict(status='passed', executed=True, file=str(path), requested_threads=threads,
                calls=raster.log, mixed_islands=mixed, width_m=float(width[0, 0]))


def check_gpu(root, matrix, rhs, expected, cpu, fvm):
    import numpy as np
    from electrical import cudss_backend
    from electrical.transient_backend import TransientBackend

    named = {name: local_dll(root, name) for name in cudss_backend.LIBS}
    if os.environ.get('PCB_THERMAL_DISABLE_GPU') == '1':
        return dict(status='skipped', executed=False, reason='GPU disabled by environment')
    missing = [name for name, path in named.items() if path is None]
    system = windows_system_directory()
    if local_dll(system, 'nvml.dll') is None:
        missing.append('System32/nvml.dll')
    if missing:
        return dict(status='skipped', executed=False, missing=missing, reason='GPU runtime unavailable')

    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_CUDA_ROOT=str(root)):
        backend = TransientBackend(dict(electrical=dict(transient_backend='gpu')), True, quadtree=True)
        try:
            solution = backend.try_gpu(matrix, rhs, 0, False)
        finally:
            backend.close()
    stats = backend.stats
    info = dict(attempted=True, executed=bool(stats['gpu_calls']), acceleration=stats,
                libraries={name: str(path) for name, path in named.items()})
    if solution is None:
        reason = stats.get('fallback') or 'GPU produced no solution'
        unavailable = (reason in {'quadtree_host_budget', 'RuntimeError: no visible CUDA device',
                                 'RuntimeError: cudaGetDeviceCount: 100'}
                       or reason.startswith('NoRoom:'))
        fallback = {}
        check_cpu(matrix, rhs, expected, fvm, fallback)
        return dict(info, status='skipped' if unavailable else 'failed', reason=reason, cpu_fallback=fallback)
    try:
        errors = verify_solution(matrix, rhs, solution, expected)
        delta = float(np.max(np.abs(solution - cpu)))
        require(delta <= MAX_ERROR_K, f'CPU/GPU difference {delta:.4g} K')
        require(not stats.get('cleanup_error'), stats.get('cleanup_error'))
        return dict(info, status='passed', max_cpu_delta_K=delta, **errors)
    except Exception as exc:
        return dict(info, status='failed', reason=exception_message(exc))


def run(args):
    windows_x64 = (sys.platform == 'win32' and ctypes.sizeof(ctypes.c_void_p) == 8
                   and sysconfig.get_platform() == 'win-amd64')
    report = dict(platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                  source_mode=True, windows_x64=windows_x64, checks={})
    checks = report['checks']

    def check(name, fn):
        try:
            checks[name] = fn()
        except Exception as exc:
            checks[name] = dict(status='failed', reason=exception_message(exc))

    try:
        import numpy as np
        import scipy.sparse as sp
        from pcbthermal import memory
        from pcbthermal.cpu_policy import cpu_profile

        report['libraries'] = library_inventory()
        report['cpu_profile'] = profile = cpu_profile()
        report['memory'] = dict(ram_bytes=memory.ram_bytes(), os_available_ram_bytes=memory.desktop_available_bytes(False),
                                available_with_commit_bytes=memory.desktop_available_bytes(True),
                                solver_budget_bytes=memory.desktop_budget_bytes())
        require(1 <= profile['threads'] <= profile['available'] and profile['native_threads'] in (0, 4, 8)
                and profile['raster_threads'] in (1, 2, 4, 8)
                and max(profile['native_threads'], profile['raster_threads']) <= profile['threads'],
                'CPU policy reported inconsistent thread limits')
        allowed, budget = memory.check_desktop_budget('hardware_self_check', memory.process_rss_bytes() + (128 << 20))
        report['host_budget'] = budget
        require(allowed, 'Host memory budget too small for the numerical fixture')

        matrix = sp.diags((-.5, 4., -.5), (-1, 0, 1), shape=(NODES, NODES), format='csr')
        exact = ((np.arange(NODES) % 17) - 8) / 16.
        rhs = matrix @ exact
        report['matrix'] = dict(nodes=NODES, nnz=matrix.nnz, dtype=str(matrix.dtype), max_error_K=MAX_ERROR_K)
        with ExitStack() as stack:
            runtime = None
            reason = 'Requires Windows x64'
            if windows_x64:
                reason = 'Disabled by environment'
                if os.environ.get('PCB_THERMAL_DISABLE_PARDISO') != '1':
                    reason = 'No trusted MKL runtime DLL found'
                    try:
                        runtime = mkl_runtime()
                        if runtime:
                            stack.enter_context(os.add_dll_directory(str(runtime.parent)))
                    except (OSError, RuntimeError, ValueError) as exc:
                        reason = exception_message(exc)
                        runtime = None
            if runtime:
                stack.enter_context(patch.dict(os.environ, PYPARDISO_MKL_RT=str(runtime)))
            else:
                # Remove implicit pypardiso DLL discovery for this source-only check.
                stack.enter_context(patch.dict(sys.modules, pypardiso=None))
            from pcbthermal import fvm

            report['pardiso'] = dict(runtime_file=str(runtime) if runtime else None, enabled=fvm.USE_PARDISO,
                                     reason=None if fvm.USE_PARDISO else
                                     'Pardiso import or runtime initialization failed' if runtime else reason)
            report['thread_pools_loaded'] = thread_pools()
            stack.enter_context(fvm.mkl_threads(profile['threads']))
            report['thread_pools_during_check'] = thread_pools()
            checks['cpu'] = {}
            cpu = check_cpu(matrix, rhs, exact, fvm, checks['cpu'])
            check('cpu_fallback', lambda: check_cpu_fallback(matrix, rhs, exact))

            amgcl_root = args.amgcl_dir or os.environ.get('PCB_THERMAL_AMGCL_ROOT')
            if windows_x64 and amgcl_root:
                amgcl = local_directory(amgcl_root)
                with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_AMGCL_ROOT=str(amgcl)):
                    check('amgcl', lambda: check_amgcl(amgcl, profile['native_threads'], matrix, rhs, exact))
                    check('raster', lambda: check_raster(amgcl, profile['raster_threads']))
            else:
                reason = 'No trusted AMGCL directory configured' if windows_x64 else 'Requires Windows x64'
                for name in ('amgcl', 'raster'):
                    checks[name] = dict(status='skipped', executed=False, reason=reason)
            if not args.gpu or not windows_x64:
                reason = 'Use --gpu to request a live CUDA solve' if windows_x64 else 'Requires Windows x64'
                checks['gpu'] = dict(status='skipped', executed=False, reason=reason)
            else:
                cuda = local_directory(args.cuda_root or os.environ.get('PCB_THERMAL_CUDA_ROOT')
                                       or Path(sys.prefix)/'Lib'/'site-packages')
                check('gpu', lambda: check_gpu(cuda, matrix, rhs, exact, cpu, fvm))
    except Exception as exc:
        report['error'] = exception_message(exc)
    report['status'] = 'failed' if 'error' in report or any(c.get('status') == 'failed' for c in checks.values()) else 'passed'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='Write a new JSON report')
    parser.add_argument('--gpu', action='store_true', help='Attempt a live cuDSS solve if the runtime is available')
    parser.add_argument('--amgcl-dir', type=Path, help='Trusted local absolute directory of built AMGCL and raster DLLs')
    parser.add_argument('--cuda-root', type=Path, help='Trusted local absolute directory of installed CUDA packages')
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Use a new report path')
    solver = DESKTOP/'solver'
    if not solver.is_dir():
        solver = DESKTOP.parent/'solver'
    sys.path.insert(0, str(solver))
    report = run(args)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        with args.report.open('x', encoding='utf-8') as out:
            out.write(result + '\n')
    print(result)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
