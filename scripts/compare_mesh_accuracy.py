"""Compare two full BLDC smart-mesh reports, baseline first.

Exit 0 for a passing comparison, 1 for a failed gate and 2 for invalid inputs.
Use --require-speedup to gate on elapsed time and board-node reduction as well.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = 'fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def field(obj, path):
    for key in path.split('.'):
        require(isinstance(obj, dict) and key in obj, f'missing field {path}')
        obj = obj[key]
    return obj


def number(obj, path):
    value = field(obj, path)
    require(type(value) in (int, float) and math.isfinite(value), f'{path} must be a finite number')
    return value


def positive_int(obj, path):
    value = field(obj, path)
    require(type(value) is int and value > 0, f'{path} must be a positive integer')
    return value


def read_report(path, candidate, digest):
    report = json.loads(path.read_text(encoding='utf-8-sig'))
    require(field(report, 'fixture') == FIXTURE and field(report, 'sha256') == digest,
            'fixture or SHA-256 differs from the local BLDC Gerber')
    require(field(report, 'route') == 'smart' and field(report, 'probe') is False,
            'a full smart route solve is required')
    require(isinstance(field(report, 'units'), str) and report['units'], 'missing units')
    params = field(report, 'parameters')
    mesh = field(params, 'electrical.adaptive_mesh')
    require(isinstance(mesh, dict) and mesh.get('enabled') is True, 'adaptive_mesh must be enabled')
    require(mesh.pop('net_coarsen', False) is candidate,
            f'requested net_coarsen must be {candidate}')
    require(field(report, 'auto_time_step') is params['electrical'].get('auto_time_step', False),
            'auto_time_step disagrees with request')
    result = field(report, 'result')
    require(field(result, 'mesh') == 'quadtree', 'expected an actual quadtree solve')
    if candidate:
        require(type(field(result, 'net_coarsen.active')) is bool, 'invalid net_coarsen.active')
    elif result.get('net_coarsen') is not None:
        require(field(result, 'net_coarsen.active') is False, 'baseline used coarsening')
    for key in ('board_nodes', 'nodes', 'electrical_nodes', 'accepted_steps', 'steady_iterations'):
        positive_int(result, key)
    aux = field(result, 'aux_names')
    require(isinstance(aux, list) and result['nodes'] == result['board_nodes'] + len(aux),
            'node counts disagree with aux_names')
    for key in ('thermal_setup_s', 'pre_transient_s', 'transient_and_pack_s'):
        require(number(result, key) >= 0, f'{key} must be nonnegative')
    require(number(report, 'elapsed_s') > 0, 'elapsed_s must be positive')
    require(number(result, 'thermal_cell_mm') > 0, 'invalid thermal_cell_mm')
    rows = field(params, 'probes')
    require(isinstance(rows, list) and rows, 'requested probes must be nonempty')
    require(all(isinstance(row, list) and len(row) == 6 and isinstance(row[0], str) for row in rows),
            'invalid requested probe specification')
    names = [row[0] for row in rows]
    readings = field(result, 'endpoint_probes_C')
    require(isinstance(readings, dict) and len(set(names)) == len(names) and set(names) == readings.keys(),
            'endpoint probe names differ from requested probes')
    for name in names:
        require(type(readings[name]) in (int, float) and math.isfinite(readings[name]),
                f'invalid reading for probe {name}')
    if set(names) == {'trace', 'strip', 'upper'} or 'geometry' in report:
        centres = field(report, 'geometry.probe_centres')
        require(isinstance(centres, dict) and set(centres) == set(names) and all(centres.values()),
                'missing or unresolved probe centres')
    require(math.isclose(number(result, 'endpoint.sample_s'), number(params, 'heat'),
                         rel_tol=0, abs_tol=1e-9), 'electrical sample differs from end of heat pulse')
    require(number(params, 'electrical.current_A') > 0, 'invalid BLDC load current')
    for key in ('verdict', 'first_exceeded', 'resolved', 'exceeded'):
        field(result, key)
    for key in ('transient_board_peak_C', 'peak_C', 'max_balance_W', 'max_drop_mV',
                'endpoint.drop_mV', 'endpoint.effective_mOhm', 'endpoint.copper_W',
                'endpoint.projected_W', 'endpoint.kcl_error_A', 'endpoint.power_error_W'):
        number(result, key)
    return report


def native_errors(paths, reports):
    """Compare constant leaf values at the same physical sites, before map interpolation."""
    import numpy as np

    def load(path, report):
        with np.load(path, allow_pickle=False) as file:
            require({'centers', 'pitch', 'T', 'size'} <= set(file.files), 'missing native snapshot data')
            xy, pitch, temp, size = (file[k] for k in ('centers', 'pitch', 'T', 'size'))
        n = len(size)
        require(xy.shape == (n, 2) and pitch.shape == (2,) and (pitch > 0).all()
                and temp.shape == (report['parameters']['layers'], n)
                and np.isfinite(temp).all() and size.shape == (n,)
                and np.issubdtype(size.dtype, np.integer) and (size > 0).all(), 'invalid native field')
        extent = np.array([report['parameters'][k] for k in ('width', 'height')])
        shape = np.rint(extent/pitch).astype(np.int64)
        require(np.allclose(extent, shape*pitch) and np.prod(shape) == (size**2).sum()
                and np.max(shape) <= 4096, 'expected complete rectangular BLDC mesh')
        xy0 = xy/pitch - size[:, None]/2
        origin = np.rint(xy0).astype(int)
        require(np.allclose(xy0, origin, rtol=0., atol=1e-7) and np.all(origin >= 0)
                and np.all(origin+size[:, None] <= shape)
                and np.all(origin % size[:, None] == 0), 'invalid dyadic leaf coordinates')
        require(abs(temp.max()-report['result']['thermal_hotspot']['temperature_C']) < 1.e-6,
                'native field does not match the reported 2 s hotspot')
        return origin, size, pitch, temp

    (a, sa, pa, ta), (b, sb, pb, tb) = [load(p, r) for p, r in zip(paths, reports)]
    stat = reports[1]['result']['net_coarsen']
    parent = leaf_parents(a, sa, pa, b, sb, pb, stat)
    return np.abs(tb[:, parent]-ta)


def leaf_parents(a, sa, pa, b, sb, pb, stat):
    """Map each reference leaf to exactly one unchanged leaf or merged parent."""
    import numpy as np

    require(np.array_equal(pa, pb) and len(sa) == stat.get('before_leaves')
            and len(sb) == stat.get('after_leaves'), 'native grid and report differ')
    for origin, size in ((a, sa), (b, sb)):
        require(len(size) and size.ndim == 1 and origin.shape == (len(size), 2) and
                origin.dtype.kind in 'iu' and size.dtype.kind in 'iu' and
                np.all((size > 0) & (size <= 4096)) and np.all((origin >= 0) & (origin < 4096)) and
                np.all(origin % size[:, None] == 0) and np.all((size & (size-1)) == 0),
                'invalid dyadic leaf coordinates')
        # Four leaves with the same parent are not necessarily four distinct
        # quadrants. Prove complete, disjoint coverage on the integer lattice.
        shape = np.max(origin.astype(np.int64)+size.astype(np.int64)[:, None], axis=0)
        require(shape.max() <= 4096 and np.sum(size.astype(np.int64)**2) == np.prod(shape),
                'invalid rectangle area')
        covered = np.zeros(shape[::-1], dtype=bool)
        for (x, y), side in zip(origin, size):
            covered[y:y+side, x:x+side] = True
        require(covered.all(), 'missing or duplicate leaves')
    # Each original cell must have exactly one unchanged leaf or one
    # contracted dyadic parent. Use integer coordinates, not nearest centres.
    lookup = {(x, y, size): idx for idx, ((x, y), size) in enumerate(zip(b, sb))}
    parent = np.fromiter((lookup.get((x, y, size), lookup.get(
        (x//(2*size)*(2*size), y//(2*size)*(2*size), 2*size), -1))
        for (x, y), size in zip(a, sa)), dtype=np.intp)
    require(np.all(parent >= 0), 'missing native parent')
    counts = np.bincount(parent, minlength=len(sb))
    require(np.all((counts == 1) | (counts == 4)) and np.sum(counts == 4) == stat['merged_groups']
            and np.all(counts[parent]*sa.astype(np.int64)**2 == sb[parent].astype(np.int64)**2),
            'invalid contraction')
    return parent


def compare(base, trial, require_speedup, native=None):
    # Only the net_coarsen switch was removed when reading the requests.
    for key in ('parameters', 'units', 'geometry'):
        require(base.get(key) == trial.get(key), f'{key} differ between runs')
    a, b = base['result'], trial['result']
    require(a['aux_names'] == b['aux_names'], 'auxiliary thermal nodes differ')
    require(math.isclose(a['endpoint']['sample_s'], b['endpoint']['sample_s'], rel_tol=0, abs_tol=1e-9),
            'endpoint sample times differ')
    failures = []

    def check(label, passed, detail):
        print(f'{"PASS" if passed else "FAIL"} {label}: {detail}')
        if not passed:
            failures.append(label)

    diag = b['net_coarsen']
    check('candidate applied coarsening', diag['active'], diag.get('reason') or str(diag['active']))
    check('electrical nodes', a['electrical_nodes'] == b['electrical_nodes'],
          f"{a['electrical_nodes']} -> {b['electrical_nodes']}")
    if not base['auto_time_step']:
        check('fixed-schedule accepted steps', a['accepted_steps'] == b['accepted_steps'],
              f"{a['accepted_steps']} -> {b['accepted_steps']}")
    for name, output in (('baseline', a), ('candidate', b)):
        check(f'{name} converged without a limit event',
              output['resolved'] is True and output['exceeded'] is False
              and output['first_exceeded'] is None and output['verdict'] == 'pass',
              f"resolved={output['resolved']} exceeded={output['exceeded']} "
              f"first={output['first_exceeded']} verdict={output['verdict']}")
        end = output['endpoint']
        current = base['parameters']['electrical']['current_A']
        for label, residual, limit in (
                ('endpoint I*R - drop mV', current * end['effective_mOhm'] - end['drop_mV'], 1e-6),
                ('endpoint I*V - copper W', current * end['drop_mV'] / 1000 - end['copper_W'], 1e-8),
                ('thermal balance W', output['max_balance_W'], 1e-6),
                ('Joule projection W', end['projected_W'] - end['copper_W'], 1e-8),
                ('KCL residual A', end['kcl_error_A'], 1e-7),
                ('electrical power residual W', end['power_error_W'], 1e-8)):
            check(f'{name} {label}', abs(residual) <= limit, f'{abs(residual):.5g} <= {limit:g}')

    def temperature(label, reference, value):
        delta = value - reference
        check(label, abs(delta) <= 1., f'{reference:.6f} -> {value:.6f} C ({delta:+.6f} K, limit 1 K)')

    for key in ('transient_board_peak_C', 'peak_C'):
        temperature(key, a[key], b[key])
    for name, value in a['endpoint_probes_C'].items():
        temperature(f'probe {name}', value, b['endpoint_probes_C'][name])
    for key in ('max_drop_mV', 'endpoint.drop_mV', 'endpoint.effective_mOhm', 'endpoint.copper_W'):
        reference, value = field(a, key), field(b, key)
        require(reference > 0, f'{key} must be positive for this loaded baseline')
        delta = (value - reference) / reference
        check(key, abs(delta) <= .01 + 1e-14,
              f'{reference:.8g} -> {value:.8g} ({delta:+.4%}, limit 1%)')

    if native and diag['active']:
        import numpy as np
        errors = native_errors(native, [base, trial])
        for layer, values in enumerate(errors, 1):
            check(f'L{layer} native endpoint', values.max() <= 1.,
                  f'max={values.max():.6f} K, P99={np.quantile(values,.99):.6f} K, '
                  f'>1 K={np.count_nonzero(values>1.)}/{len(values)}')

    for key in ('board_nodes', 'nodes', 'accepted_steps', 'steady_iterations', 'thermal_cell_mm',
                'thermal_setup_s', 'pre_transient_s', 'transient_and_pack_s'):
        print(f"INFO {key}: {a[key]} -> {b[key]}")
    elapsed, new_elapsed = base['elapsed_s'], trial['elapsed_s']
    print(f'INFO elapsed_s: {elapsed:.3f} -> {new_elapsed:.3f} ({elapsed/new_elapsed:.3f}x)')
    if require_speedup:
        check('board node reduction', b['board_nodes'] < a['board_nodes'],
              f"{1-b['board_nodes']/a['board_nodes']:.2%}")
        check('wall time reduction', new_elapsed < elapsed, f'{1-new_elapsed/elapsed:.2%}')
    print(f'{"FAIL" if failures else "PASS"} comparison ({len(failures)} failed gates)')
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--require-speedup', action='store_true')
    parser.add_argument('--native', type=Path, nargs=2, metavar=('BASE_NPZ', 'TRIAL_NPZ'))
    args = parser.parse_args()
    try:
        digest = hashlib.sha256((ROOT / FIXTURE).read_bytes()).hexdigest()
        reports = []
        for path, candidate in ((args.baseline, False), (args.candidate, True)):
            try:
                reports.append(read_report(path, candidate, digest))
            except (OSError, ValueError) as exc:
                raise ValueError(f'{path}: {exc}') from exc
        return compare(*reports, args.require_speedup, args.native)
    except (OSError, ValueError) as exc:
        print(f'INVALID comparison: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
