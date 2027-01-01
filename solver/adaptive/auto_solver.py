"""Admission and ordering for desktop smart solves. Never change the mesh or clock."""
import math
import os
import sys

from pcbthermal import memory
from pcbthermal.cpu_policy import large_board_threads
from . import native_amg as native
from . import bordered_amg as shell


def requested(data):
    cfg = data.get('electrical') or {}
    return (cfg.get('solver_policy') == 'auto_fast' and cfg.get('thermal_mode') == 'smart'
            and cfg.get('action') == 'coupled' and data.get('runMode') in ('steady', 'pulse')
            and cfg.get('transient_backend') == 'cpu' and not cfg.get('quadtree_gpu')
            and (data.get('adaptive_mesh') or {}).get('solver', 'auto') == 'auto'
            and sys.platform == 'win32' and sys.maxsize > 2**32
            and os.getenv('PCB_THERMAL_NATIVE_64BIT') == '1')


def _native_candidate(data, net, matrix, border, fixed, plan, *, direct_ok):
    cfg = data['electrical']
    disabled = cfg.get('cpu_opt_out') or ()
    large = native.large_requested(data, net.K)
    pulse = data['runMode'] == 'pulse'
    if ('fast_pulse_cpu' in disabled or not (large or (pulse and cfg.get('fast_pulse_cpu') is True))
            or not native.supported_size(matrix, large=large)):
        return None
    if not pulse and (not fixed or border or not large):
        return None
    if border:
        if (border != shell.enclosure_border(data) or 'bordered_amg_cpu' in disabled
                or cfg.get('bordered_amg_cpu') is False or not (large or cfg.get('bordered_amg_cpu'))
                or not shell.supported_size(matrix, border, large=large)):
            return None
        if not fixed and shell.variable_border(data, net.K) != border:
            return None
    elif not fixed and not large:
        # This matches the existing one-net layer-mean K(T) path only.
        if not (cfg.get('variable_copper_amg') is True and not net.boundary.variable
                and net.boundary.law is not None and not net.boundary.law.local
                and not cfg.get('additional_networks') and not cfg.get('auto_time_step')
                and not data.get('heatsinkBlocks') and not data.get('sources')):
            return None
    profile = native.cpu_profile()
    threads = large_board_threads(profile) if large else profile['native_threads']
    if not threads:
        plan['cpu_skip'] = 'cpu_thread_limit'
        return None
    if border:
        cost = shell.setup_growth(matrix, border) if fixed else native.setup_growth(matrix, block=True)
    else:
        cost = native.setup_growth(matrix)
    ready, check = memory.check_desktop_growth('amg_auto', cost)
    plan['native_bytes'] = check.get('required_bytes', cost)
    low_memory = not ready
    if low_memory:
        plan['cpu_skip'] = 'memory_budget'
        # Leave a viable direct solve alone. When CG is required, budget
        # the much smaller pre-pulse kernel separately from the hierarchy.
        if not pulse or direct_ok:
            return None
        ready, check = memory.check_desktop_growth('diagonal_cg', native._diagonal_growth(matrix), reclaim=True)
        plan['diagonal_bytes'] = check.get('required_bytes', native._diagonal_growth(matrix))
        if not ready:
            return None
    try:
        lib = native._load_library()
    except (ImportError, OSError, AttributeError, ValueError):
        plan['cpu_skip'] = 'load_failed'
        return None
    if ((low_memory and not all(hasattr(lib, key) for key in ('solve_diagonal_steady', 'last_kernel_threads')))
            or (large and not all(hasattr(lib, key) for key in
                           ('solve_current', 'solve_diagonal_short', 'last_kernel_threads')))
            or (not fixed and not hasattr(lib, 'solve_border_current' if border else 'solve_current'))):
        plan['cpu_skip'] = 'old_library'
        return None
    plan['threads'] = int(threads)
    if low_memory:
        plan['amg_skip'] = plan.pop('cpu_skip')
        return 'diagonal_omp'
    return ('schur' if fixed else 'block_pcg') if border else 'amgcl'


def _prefer_gpu(data, plan):
    # Estimate only the nominal work in the existing fixed heating schedule.
    # Exclude cooling, adaptive substeps and extra output frames. These two
    # crossover hints affect order only, never admission, dt or a tolerance.
    steps, heat = data.get('steps'), data.get('heat')
    if not (isinstance(steps, (int, float)) and 4 <= steps <= 60
            and isinstance(heat, (int, float)) and .001 <= heat <= 1e6):
        return False
    stages = max(2, math.ceil(math.log2(heat / .01 + 1)))
    plan['nominal_heating_steps'] = int(steps) * stages
    # Each new dt needs a factor. Reuse within a stage has to pay for setup
    # and CUDA startup. See docs/desktop-automatic-solver.md for paired runs.
    return steps >= 12 and plan['nnz'] * plan['nominal_heating_steps'] >= 200_000_000


def choose(data, net, matrix, border, *, cg_ok, direct_ok):
    """Return the expected priority, not a claim about measured hardware speed."""
    cfg = data['electrical']
    mesh = data['adaptive_mesh']
    fixed = not net.boundary.variable and net.boundary.law is None
    plan = dict(routes=[], rows=int(matrix.shape[0]), nnz=int(matrix.nnz), border=int(border))
    routes = plan['routes']
    if cg_ok:
        # GPU time-step changes require new numeric factors. Only the ordinary
        # fixed-step, fixed-matrix envelope has a validated automatic GPU path.
        # Leave all extended, AMGX and CPU-only mesh options under manual control.
        if (data['runMode'] == 'pulse' and cfg.get('auto_cudss') is True
                and fixed and not border and not cfg.get('auto_time_step')
                and not any(cfg.get(k) for k in ('quadtree_gpu_extended', 'quadtree_amgx',
                        'large_board_amgx', 'cudss_refine_reuse', 'reject_over_target',
                        'fast_auto_step', 'quick_estimate', 'fast_pulse_reference'))
                and not any(mesh.get(k) for k in ('net_coarsen', 'load_focus', 'balanced_focus',
                                                   'protect_high_loss', 'source_patch_detail'))
                and not any(data.get(k) for k in ('packages', 'packagePaths', 'ecu', 'heatsinkBlocks'))
                and 100_000 <= matrix.shape[0] <= 500_000 and matrix.nnz <= 6_000_000
                and os.getenv('PCB_THERMAL_DISABLE_GPU') != '1'
                and os.getenv('CUDA_VISIBLE_DEVICES', 'auto').strip() not in ('', '-1')):
            routes.append('cudss')
        cpu = _native_candidate(data, net, matrix, border, fixed, plan, direct_ok=direct_ok)
        if cpu:
            if routes and (cpu == 'diagonal_omp' or _prefer_gpu(data, plan)):
                routes.append(cpu)
            else:
                routes.insert(0, cpu)
    if not routes and direct_ok:
        routes.append('direct')
    if cg_ok:
        routes.append('cpu_cg')
    return plan
