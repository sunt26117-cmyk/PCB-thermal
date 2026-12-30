"""Fresh-process calibration of the native FVM/Pardiso memory law.

Each grid runs in its own interpreter so `peak_rss_bytes` is a true process
peak, not the residue of an earlier solve.  The estimate is evaluated after
the real Gerber project is imported and before the FVM network exists. This
isolated factor includes the physical via couplings. The full engine also
budgets a via surcharge, ports and output fields separately.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'fixtures' / 'gerber' / 'Gerber_无刷驱动_2026-12-25.zip'
CASES = (
    # cell mm, active unknowns (reported), dense layered unknowns, grid, measured peak MiB
    (2.0, 17227, 17500, 2500, 170.6),
    (1.0, 65601, 70000, 10000, 283.9),
    (0.5, 245235, 280000, 40000, 805.7),
)


def report(name, **values):
    print(name, json.dumps(values, ensure_ascii=False, allow_nan=False), flush=True)


def verify_law(fvm, memory):
    """Exercise the guards and calibration on every platform without a solve."""
    mib = 1024**2
    static = 108_000_000 + 94_000_000

    def estimate(n, **kwargs):
        return memory.estimate_bytes('fvm', n, n / 7, base=static, **kwargs)

    with patch.object(fvm, 'USE_PARDISO', True), patch.object(sys, 'maxsize', 2**63 - 1):
        assert memory.FVM_PARDISO == (613., 1.374, .79, 1.15)
        assert memory.FVM_PARDISO_ISOLATED[2:] == (.79, 1.15)
        lo = 613 * 7**.79 * 70_000 * (70_000 / 500_000)**.374
        hi = 725 * mib - static
        exponent = math.log(hi / lo) / math.log(4)
        previous = 0
        for n in (17_500, 69_999, 70_000, 70_001, 140_000, 279_999, 280_000, 280_001, 500_000):
            old = estimate(n)
            actual = estimate(n, isolated_fvm=True)
            if 70_000 < n <= 280_000:
                target = static + 1.15 * lo * (n / 70_000)**exponent
                assert math.isclose(actual, target, rel_tol=1e-12) and actual < old
            else:
                assert actual == old
            assert actual > previous
            previous = actual
        assert int(estimate(280_000, isolated_fvm=True)) >= static + 1.15 * hi
        for options in (dict(factor=1.3), dict(factor=memory.TRANSIENT_FACTOR),
                        dict(via_footprint_cells=1), dict(via_footprint_cells=1218 + 1/3)):
            assert estimate(280_000, isolated_fvm=True, **options) == estimate(280_000, **options)
        with patch.object(sys, 'maxsize', 2**31 - 1):
            assert estimate(280_000, isolated_fvm=True) == estimate(280_000)
        with patch.object(fvm, 'USE_PARDISO', False):
            assert memory._fvm_law(280_000, isolated_fvm=True) == memory.CONTINUOUS['fvm']
        for (_, _, n, _, _), historical in zip(CASES, (155.7, 242.1, 724.8)):
            predicted = int(estimate(n, isolated_fvm=True))
            assert 1 <= predicted / (historical * mib) <= 1.5
            assert predicted >= static + 1.15 * max(0., historical * mib - static)


def verify_serial_copper(memory):
    """Align budgets with the actual rows of one serial face construction."""
    from pcbthermal import copper, fvm
    import verify_gerber
    _, problem, _, _ = verify_gerber.fixture(FIXTURE.read_bytes(), .1)
    ordinary = memory.copper_run_bytes(problem)
    assert ordinary == 94_000_000
    # Each 50x50 batch includes two rows of at most 50 windows of 20² pixels.
    # 100x100 includes five rows of 100 windows of 10² pixels. The 200x200
    # case resamples to 1200x1200 and retains the previous allowance.
    expected = (56_000_000, 66_000_000, ordinary)
    with patch.object(fvm, 'USE_PARDISO', True), patch.object(sys, 'maxsize', 2**63 - 1):
        for (_, _, n, cells, _), actual, old_peak in zip(CASES, expected, (155.7, 242.1, 724.8)):
            nx = math.isqrt(cells)
            budget = memory.copper_run_bytes(problem, serial_grid=(nx, nx))
            assert budget == actual, (nx, budget)
            total = budget + memory.estimate_bytes('fvm', n, cells, base=108_000_000, isolated_fvm=True)
            assert 1 <= total / (old_peak * 1024**2) <= 1.5
    with copper.face_workers(2):
        assert memory.copper_run_bytes(problem, serial_grid=(50, 50)) == ordinary


def verify_production_budget(memory):
    """Stop at the real engine's first budget request, before building a mesh."""
    import engine
    from verify_submodel import _base_payload

    class AtBudget(Exception):
        pass

    data = _base_payload(cell=.5, run_mode='steady')
    data['sources'] = [['Q', 1, 12, 12, 4, 4, 2]]

    def isolated(entry, **changes):
        with patch.object(memory, 'estimate_bytes', side_effect=AtBudget) as request:
            try:
                entry(dict(data, **changes))
            except AtBudget:
                return request.call_args.kwargs.get('isolated_fvm', False)
        raise AssertionError('missing FVM budget check')

    assert isolated(engine.run)
    assert not isolated(engine.prepare)  # other callers retain the full budget
    for changes in (dict(runMode='pulse'), dict(mode='unit'), dict(focus=1),
                    dict(nonlinear=dict(enabled=True)), dict(packages={'Q': [[1., .1]]}),
                    dict(vias=[[12., 12., .3]])):
        assert not isolated(engine.run, **changes), changes


def measure(cell):
    sys.path.insert(0, str(ROOT / 'solver'))
    import verify_gerber
    from pcbthermal import fvm, memory
    import psutil

    raw = FIXTURE.read_bytes()
    data, problem, artwork, notes = verify_gerber.fixture(raw, 0.1)
    active, layers, nx, ny = fvm.unknowns(problem, cell)
    dense = int(layers) * nx * ny
    cells = nx * ny
    network_estimate = memory.estimate_bytes('fvm', dense, cells, isolated_fvm=True)
    copper = memory.copper_run_bytes(problem, serial_grid=(nx, ny))
    estimate = network_estimate + copper
    process = psutil.Process()
    before_network = process.memory_info()
    net = fvm.Network(problem, nx, ny)
    assert net.K.shape[0] == dense, (net.K.shape, dense)
    rhs = np.linspace(0.2, 2.0, dense)
    before_factor = process.memory_info()
    factor = fvm.lu_factor(net.K)
    solution = factor.solve(rhs)
    residual = float(np.linalg.norm(net.K @ solution - rhs) / max(np.linalg.norm(rhs), 1e-300))
    peak = memory.peak_rss_bytes()
    peak_psutil = float(process.memory_info().peak_wset)
    kind = type(factor).__name__
    # MKL's one-based IPARM(15:17) are symbolic peak, retained symbolic
    # and numeric factorization memory in KiB. Read them before phase -1.
    iparm = getattr(getattr(factor, '_solver', None), 'iparm', ())
    pardiso_kib = [int(value) for value in iparm[14:17]]
    factor.close()

    # Keep optional package and thread-pool discovery outside the measured peak.
    from importlib import metadata
    versions = {}
    for package in ('numpy', 'scipy', 'shapely', 'pypardiso', 'mkl', 'intel-openmp', 'psutil'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    base = memory.baseline_bytes()
    # engine.check_budget also charges a via multiplier. Report it for
    # comparisons with whole-engine peaks without changing this FVM-only run.
    spacing = 1000 * min(problem.board.width / nx, problem.board.height / ny)
    footprint = memory.via_cells(problem, spacing)
    report('MemoryMeasurement', cell_mm=cell, active_unknowns=int(active),
           dense_unknowns=dense, cells=cells, nnz=int(net.K.nnz),
           base_bytes=int(base), copper_bytes=int(copper),
           growth_bytes=int(network_estimate - base), law=memory._fvm_law(dense, isolated_fvm=True),
           via_footprint_cells=footprint, engine_via_gain=memory.via_gain('fvm', footprint),
           pre_network_rss_bytes=before_network.rss, pre_network_peak_bytes=before_network.peak_wset,
           pre_factor_rss_bytes=before_factor.rss, pre_factor_peak_bytes=before_factor.peak_wset,
           estimate_bytes=int(estimate), peak_bytes=int(peak) if peak is not None else None,
           peak_psutil_bytes=int(peak_psutil), factor=kind,
           pardiso_iparm_15_17_kib=pardiso_kib, mkl_thread_limit=fvm.current_mkl_threads(),
           logical_cpus=psutil.cpu_count(), python=sys.version.split()[0], packages=versions,
           use_pardiso=bool(fvm.USE_PARDISO), residual=residual)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--child', type=float)
    args = parser.parse_args()
    if args.child is not None:
        measure(args.child)
        return

    sys.path.insert(0, str(ROOT / 'solver'))
    from pcbthermal import fvm, memory

    verify_law(fvm, memory)
    verify_production_budget(memory)
    verify_serial_copper(memory)
    print('PASS MEMORY_PARDISO_LAW')
    if not fvm.USE_PARDISO:
        print('SKIP MEMORY_PARDISO (Intel MKL Pardiso is not active)')
        return
    assert memory._fvm_law(14000.0) == memory.CONTINUOUS['fvm']
    assert memory._fvm_law(70000.0) == memory.FVM_PARDISO
    with patch.object(fvm, 'USE_PARDISO', False):
        assert memory._fvm_law(70000.0) == memory.CONTINUOUS['fvm']

    records = []
    for cell, active_expected, dense_expected, cells_expected, measured_mib in CASES:
        completed = subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()),
             '--child', str(cell)],
            cwd=str(ROOT), capture_output=True, text=True, encoding='utf-8',
            timeout=240,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f'memory child failed for cell={cell}: {completed.stderr[-2000:]}')
        last_line = completed.stdout.strip().splitlines()[-1]
        prefix = 'MemoryMeasurement '
        assert last_line.startswith(prefix), last_line
        row = json.loads(last_line[len(prefix):])
        # Keep raw calibration evidence in CI even if a later assertion fails.
        report('MemoryMeasurement', **row)
        assert row['factor'] == '_PardisoFactor', row
        assert row['use_pardiso'] and row['dense_unknowns'] == dense_expected, row
        assert row['cells'] == cells_expected, row
        assert row['active_unknowns'] == active_expected, row
        assert row['residual'] < 1e-8, row
        peak = float(row['peak_bytes'])
        psutil_peak = float(row['peak_psutil_bytes'])
        assert math.isfinite(peak) and peak > 64 * 1024 ** 2, row
        assert abs(peak - psutil_peak) <= max(8 * 1024 ** 2, 0.02 * peak), (peak, psutil_peak)
        estimate = float(row['estimate_bytes'])
        ratio = estimate / peak
        # The calibrated law must cover the fresh-process peak and must not
        # keep the old SuperLU law's 1.5-2x overestimate at the large grids.
        assert estimate >= peak, (cell, estimate, peak)
        assert ratio <= 1.5, (cell, ratio)
        records.append(dict(cell_mm=cell, dense_unknowns=dense_expected,
                            estimate_MiB=round(estimate / 1024 ** 2, 1),
                            peak_MiB=round(peak / 1024 ** 2, 1),
                            ratio=round(ratio, 3),
                            reference_peak_MiB=measured_mib))
    report('MEMORY_PARDISO', cases=records)
    print('PASS MEMORY_PARDISO')


if __name__ == '__main__':
    main()
