"""Isolated uniform-grid stages for verify_v24_ampacity.py.

Only complete 10 A trials are checkpointed. Temperature rises are native
float64 copper fields. The MOS response is a diagnostic on the same frozen
operator and is never supplied to Picard or the current search.
"""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import verify_v24_accuracy as v24
from pcbthermal import memory
from verify_v24_accuracy import GATES, Unverified, require


def decompose(audit, ctx, load, fields):
    """Separate fixed-source and Joule contributions after the last accepted trial."""
    net = ctx['net']
    ref = audit.steady_reference
    matrix = ref.operator
    state = load.powered_state
    # Allow for a fresh CG solve, the independent RHS and the exported fields.
    v24.check_room('v24_reference_components', 192*state.size)
    mos = ctx['Q_unit_board'] @ np.array([s[-1] for s in audit.d['sources']])
    joule = audit.last_heat
    require(mos.shape == joule.shape == state.shape == (matrix.shape[0],),
            'Unexpected uniform reference operator or load shape')
    iterations = ref.factor.cg_iterations
    rise = ref.factor.solve(matrix, mos, None)
    if state.size >= 100000:
        ref._check_amg()
    mos_residual = float(np.linalg.norm(matrix @ rise - mos))
    joule_residual = float(abs(matrix @ (state-rise) - joule).max())
    require(mos_residual <= 1e-10*(1+np.linalg.norm(mos)) and joule_residual <= GATES['balance_W'],
            'Fixed-operator heat decomposition residual failed')
    shape = net.nl, net.ny, net.nx
    layers = []
    for k in range(net.nl):
        layers.append(dict(index=k+1, kind='copper' if k < net.n_board else 'dielectric',
                           mos_W=float(mos.reshape(shape)[k].sum()),
                           joule_W=float(joule.reshape(shape)[k].sum()),
                           ambient_W=float((net.g_amb[k]*state.reshape(shape)[k]).sum())))
    require(abs(sum(r['mos_W']+r['joule_W']-r['ambient_W'] for r in layers)) <= GATES['balance_W'],
            'Layer totals do not balance at the accepted state')
    audit.out['decomposition'] = dict(mos_residual_l2_W=mos_residual, joule_residual_max_W=joule_residual,
                                      extra_cg_iterations=ref.factor.cg_iterations-iterations, layers=layers)
    for key, value in (('mos_K', rise), ('mos_W', mos), ('joule_W', joule)):
        fields[key] = value.reshape(shape)[:net.n_board].copy()


def attribution(fields):
    """Restrict intensive quantities by area and extensive quantities by sum."""
    coarse, fine = fields['coarse'], fields['fine']
    shape = coarse['rise_K'].shape

    total = v24.restrict_uniform(fine['rise_K'], shape)
    fixed = v24.restrict_uniform(fine['mos_K'], shape)
    delta = coarse['rise_K']-total
    fixed_delta = coarse['mos_K']-fixed
    i = np.unravel_index(abs(delta).argmax(), shape)
    result = dict(coarse_rise_K=float(coarse['rise_K'][i]), fine_mean_rise_K=float(total[i]))
    for name, diff in (('mos', fixed_delta), ('joule', delta-fixed_delta)):
        key = name+'_W'
        power = coarse[key]-v24.restrict_uniform(fine[key], shape, extensive=True)
        result[name] = dict(signed_at_worst_K=float(diff[i]), maximum_K=float(abs(diff).max()),
                            input_at_worst_W=float(power[i]), max_input_difference_W=float(abs(power).max()))
    return result


def identity(kind, d, digest):
    versions = {}
    for pkg in ('numpy', 'scipy', 'pyamg', 'pypardiso', 'mkl'):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return dict(kind=kind, solver_sha256=digest, board_sha256=v24.BOARD_SHA, gates=GATES, versions=versions,
                request_sha256=v24.request_digest(d))


def write_case(path, row, fields):
    metadata = np.frombuffer(json.dumps(row, allow_nan=False, sort_keys=True).encode(), dtype='u1')
    digest = v24.fingerprint(metadata, *(fields[k] for k in sorted(fields)))
    with path.open('xb') as stream:
        np.savez(stream, metadata=metadata, digest=digest, **fields)


def read_case(path, expected, d, check_summary):
    from zipfile import BadZipFile
    try:
        with np.load(path, allow_pickle=False) as data:
            fields = {k: data[k] for k in ('rise_K', 'mos_K', 'mos_W', 'joule_W')}
            metadata = data['metadata']
            digest = v24.fingerprint(metadata, *(fields[k] for k in sorted(fields)))
            require(data['digest'].item() == digest, 'Reference checkpoint checksum mismatch')
            row = json.loads(metadata.tobytes())
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
        raise Unverified(f'Invalid reference checkpoint {path}: {exc}') from exc
    require(row['identity'] == expected and row['status'] == 'complete'
            and row['requested_mesh'] == expected['kind'] and row['conditions'] == v24.conditions(d),
            'Stale or incompatible reference checkpoint')
    pitch = d['electrical']['fine_cell_mm']
    shape = (len(d['cu']), round(d['height']/pitch), round(d['width']/pitch))
    require(all(v.shape == shape and v.dtype == np.float64 and np.isfinite(v).all() for v in fields.values())
            and row['mesh'] == 'full_fine' and np.allclose(row['cell_mm'], pitch, atol=1e-10, rtol=0)
            and row['thermal_pixel_mm'] == d['rasterMM'] and row['dc_pixel_mm'] == v24.DC_MM,
            'Wrong reference field shape, precision or grid')
    require(len(row['trials']) == 1 and row['reference_symmetry'] <= 1e-12
            and row['mapping_error'] <= 1e-10 and not row['reference_cg'].get('fallback')
            and (row['thermal_rows'] < 100000 or row['reference_cg']['method'] == 'amg'),
            'Invalid reference trial count, matrix, projection or fallback')
    trial, = row['trials']
    check_summary(trial, d['nonlinear']['tLimitC'], d['width'], d['height'], len(d['cu']))
    require(trial['current_A'] == 10. and 'ampacity' not in row and trial['projections'] > 0
            and trial['source_powers_W'] == [s[-1] for s in d['sources']]
            and trial['max_projection_error_W'] <= GATES['projection_W']
            and max(abs(trial[k]) for k in ('balance_W', 'residual_W', 'deferred_change_W')) <= GATES['balance_W']
            and row['peak_C'] == trial['peak_C'] == fields['rise_K'].max()+d['ambient'],
            'Reference checkpoint does not meet trial gates')
    return row, fields


def _launch(kind, path):
    cmd = [sys.executable, '-B', '-X', 'utf8', __file__, kind, str(path)]
    proc = subprocess.run(cmd, capture_output=True, encoding='utf8', errors='replace')
    if proc.returncode:
        reason = proc.stderr.strip()[-2000:] or f'Worker exited with code {proc.returncode}'
        if proc.returncode == 3:
            raise memory.MemoryGuardError(reason)
        if proc.returncode == 2:
            raise Unverified(reason)
        raise ValueError(reason)


def preflight(d, out, digest):
    """Release the preflight's imported artwork and topology before solving."""
    with tempfile.TemporaryDirectory(prefix='v24-preflight-') as tmp:
        path = Path(tmp)/'preflight.json'
        _launch('preflight', path)
        row = json.loads(path.read_bytes())
        require(row['identity'] == identity('preflight', d, digest), 'Preflight inputs changed')
        out.update(row['preflight'], peak_rss_bytes=row['peak_rss_bytes'])


def run_case(kind, d, digest, folder, check_summary):
    """Use one subprocess per grid, releasing the entire AMG hierarchy on exit."""
    expected = identity(kind, d, digest)
    if folder is not None:
        folder.mkdir(exist_ok=True)
        path = folder / (kind+'.npz')
        if path.exists():
            row, fields = read_case(path, expected, d, check_summary)
            return dict(row, resumed=True), fields
    with tempfile.TemporaryDirectory(prefix='v24-', dir=folder) as tmp:
        path = Path(tmp)/(kind+'.npz')
        _launch(kind, path)
        row, fields = read_case(path, expected, d, check_summary)
        if folder is not None:
            # Keep incomplete or concurrently generated results out of the cache.
            if (folder/path.name).exists():
                raise Unverified('Reference stage appeared during solve, re-run with the same directory')
            path.rename(folder/path.name)
        return dict(row, resumed=False), fields


def worker(kind, path):
    from verify_v24_ampacity import request, solve
    require(kind in ('preflight', 'coarse', 'fine'), 'Unsupported reference stage')
    start = time.monotonic()
    digest = v24.solver_digest()
    d = request('fine') if kind == 'preflight' else request(kind, rated=True)
    row = dict(identity=identity(kind, d, digest))
    if kind == 'preflight':
        row['preflight'] = {}
        v24.preflight(d, row['preflight'], iterative=True)
    else:
        fields = {}
        fields['rise_K'] = solve(d, kind, row, components=fields)
    require(digest == v24.solver_digest(), 'Solver changed during reference stage')
    row.update(seconds=time.monotonic()-start, peak_rss_bytes=memory.peak_rss_bytes())
    if kind == 'preflight':
        with path.open('x', encoding='utf8') as stream:
            json.dump(row, stream, allow_nan=False)
    else:
        write_case(path, row, fields)


if __name__ == '__main__':
    try:
        worker(sys.argv[1], Path(sys.argv[2]))
    except (Unverified, ValueError, MemoryError) as exc:
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        sys.exit(3 if isinstance(exc, MemoryError) or v24.budget_refusal(exc)
                 else 2 if isinstance(exc, Unverified) else 1)
