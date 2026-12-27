"""Fresh-process calibration of the native FVM/Pardiso memory law.

Each grid runs in its own interpreter so `peak_rss_bytes` is a true process
peak, not the residue of an earlier solve.  The estimate is evaluated after
the real Gerber project is imported and before the FVM network exists, which
matches `engine.prepare`'s pre-network budget check.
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
    estimate = memory.estimate_bytes('fvm', dense, cells) + memory.copper_run_bytes(problem)
    net = fvm.Network(problem, nx, ny)
    assert net.K.shape[0] == dense, (net.K.shape, dense)
    rhs = np.linspace(0.2, 2.0, dense)
    factor = fvm.lu_factor(net.K)
    solution = factor.solve(rhs)
    residual = float(np.linalg.norm(net.K @ solution - rhs) / max(np.linalg.norm(rhs), 1e-300))
    peak = memory.peak_rss_bytes()
    peak_psutil = float(psutil.Process().memory_info().peak_wset)
    kind = type(factor).__name__
    factor.close()
    report('MemoryMeasurement', cell_mm=cell, active_unknowns=int(active),
           dense_unknowns=dense, cells=cells,
           estimate_bytes=int(estimate), peak_bytes=int(peak) if peak is not None else None,
           peak_psutil_bytes=int(peak_psutil), factor=kind,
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
