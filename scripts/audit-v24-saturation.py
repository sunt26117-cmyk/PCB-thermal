"""Read-only native-volume audit of the registered V24 cold fields.

--source PINNED --round 5 --input REGISTERED --out NEW.json
--source PINNED --round 6|7|8|9 --input REPLAY --out NEW.json
Only the 0/10/35 A pair is read. The 0.8 K marking margin changes no gate.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_cdt

REFINER = Path(__file__).with_name('refine-v24-registered.py')
spec = importlib.util.spec_from_file_location('registered', REFINER)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
check = ref.check
DIAGNOSTIC = dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False)


def load(path):
    return json.loads(path.read_bytes())


def read(root, number):
    """Check the lineage up to the requested stage, then revalidate both fields."""
    labels, split = ref.contact.read_template()
    stage, lineage = root, None
    origin = dict(commit=ref.PIN, solver_sha256=ref.SOLVER, source_run=ref.RUN, board_sha256=ref.v24.BOARD_SHA)
    if number > 5:
        result = load(root/'comparison.json')
        code = REFINER.read_bytes().replace(b'\r\n', b'\n')
        origin['script_sha256'] = result['script_sha256']
        check(number <= result['target'] <= 9 and result['gates'] == ref.v24.GATES
              and all(result[k] == v for k, v in {**origin, **DIAGNOSTIC}.items())
              and origin['script_sha256'] in [hashlib.sha256(s).hexdigest() for s in
                                               (code, code.replace(b'\n', b'\r\n'))], 'Unexpected replay')
        previous = result['prior_digests']
    for n in range(6, number+1):
        stage = root/f'r{n}'
        hashes = {k: ref.uniform.digest(stage/k) for k in ('plan.json', 'geometry.npz', 'compare.json')}
        check(result['rounds'][str(n)] == hashes, 'Modified replay stage')
        plan, saved = load(stage/'plan.json'), load(stage/'compare.json')
        lineage = dict(**origin, round=n, previous=previous, geometry_sha256=hashes['geometry.npz'])
        check(plan['lineage'] == saved['lineage'] == lineage and plan['changed'] is True
              and plan['policy'] == ref.POLICY and plan['threshold_K'] == .8
              and plan['halo_50um'] == 2 and plan['currents_A'] == ref.AMPS
              and all(saved[k] == v for k, v in DIAGNOSTIC.items()), 'Mixed rounds or changed refinement')
        with np.load(stage/'geometry.npz', allow_pickle=False) as data:
            levels, cells = data['labels'], data['split']
        check(levels.dtype == cells.dtype == np.int32 and levels.shape == labels.shape
              and cells.shape == (plan['split_50um'], 2) and np.all(levels >= labels)
              and set(map(tuple, split)).issubset(map(tuple, cells))
              and all(plan[k] == v for k, v in ref.contact.fingerprints(levels, cells).items()),
              'Changed geometry')
        labels, split, previous = levels, cells, saved['digests']
    fields, digests, comparisons = ref.read_pair(stage, labels, split, lineage=lineage)
    within = all(c['within_thresholds'] for c in comparisons)
    if lineage:
        check(previous == digests and saved['thermal_within_gates'] is within
              and all(all(old[k] == v for k, v in c.items())
                      for old, c in zip(saved['comparisons'], comparisons, strict=True)), 'Changed cold pair')
        if result['target'] == number:
            check(result['comparisons'] == saved['comparisons'] and result['thermal_within_gates'] is within,
                  'Changed final comparison')
    meta = dict(**DIAGNOSTIC, **origin, round=number, digests=digests, **ref.contact.fingerprints(labels, split),
                lineage=lineage, original_thermal_within_gates=within, gates=ref.v24.GATES)
    return labels, split, fields, comparisons, meta


def audit(labels, split, fields):
    coarse, fine = (fields[k] for k in ref.GRIDS)
    mask = np.zeros(tuple(np.asarray(labels.shape)*10), bool)
    mask[split[:, 1], split[:, 0]] = True
    distance = distance_transform_cdt(mask, metric='chessboard')
    box = coarse['bounds']
    x, y = (box[:, :2]//2).T
    sat = np.all(box[:, 2:]-box[:, :2] == 1, axis=1)
    check(np.array_equal(sat, mask[y, x]), 'Mismatch between 25 um cells and 50 um splits')
    stack = [dict(bounds=a['bounds'], rise_K=a['rise_K'].reshape(-1, len(a['bounds']))) for a in (coarse, fine)]
    delta, _, _, unit = ref.blocks.nested_delta(*stack)
    check(unit == .0125, 'Unexpected child coordinates')
    delta = delta.reshape(coarse['rise_K'].shape)
    limit = ref.v24.GATES['maximum_K']
    failed = abs(delta) > limit
    marked = (abs(delta) > .8) & ~failed

    def counts(a, b):
        return dict(margin=int(a.sum()), margin_saturated=int(a[..., sat].sum()),
                    over_gate=int(b.sum()), over_gate_saturated=int(b[..., sat].sum()))

    def location(layer, bounds, scale):
        x, y = bounds[:2]//(2*scale)
        d = int(distance[y, x])
        cx, cy = (bounds[:2]+bounds[2:])*(.0125/scale)
        return dict(layer=int(layer+1), x_mm=float(cx), y_mm=float(cy), unsplit_steps=None if d < 0 else d)

    def peak(a, scale):
        rise = a['rise_K'][trial]
        layer, cell = np.unravel_index(rise.argmax(), rise.shape)
        return dict(**location(layer, a['bounds'][cell], scale), peak_C=float(ambient+rise[layer, cell]))

    def detail(layer, cell, power=False):
        value = float(error[layer, cell])
        band = 'over_gate' if abs(value) > limit else 'margin' if abs(value) > .8 else 'unmarked'
        out = dict(**location(layer, box[cell], 1), bounds_25um=box[cell].tolist(),
                   saturated=bool(sat[cell]), signed_K=value, band=band)
        if power:
            # Temperatures restrict by equal-area mean, watts by sum on the same copper layer.
            x, y, u, v = fine['bounds'].T
            l, b, r, t = 2*box[cell]
            ids = np.flatnonzero((x >= l) & (y >= b) & (u <= r) & (v <= t))
            check(len(ids) == 4, 'Invalid child coverage')
            for key in ('mos_W', 'joule_W'):
                a, f = (row[key] if key == 'mos_W' else row[key][trial] for row in (coarse, fine))
                p, q = float(a[layer, cell]), float(f[layer, ids].sum())
                out[key] = dict(coarse=p, fine_sum=q, signed=p-q)
        return out

    ambient = ref.contact.request('coarse', rated=True)['ambient']
    trials = []
    for trial, current in enumerate(ref.AMPS):
        error = delta[trial]
        layers, cells = np.where(marked[trial] | failed[trial])
        order = np.argsort(-abs(error[layers, cells]))
        targets = [detail(layers[j], cells[j]) for j in order]
        worst = detail(*np.unravel_index(abs(error).argmax(), error.shape), power=True)
        hit = next((j for j in order if sat[cells[j]]), None)
        worst_sat = None if hit is None else detail(layers[hit], cells[hit], power=True)
        per_layer = [dict(layer=i+1, **counts(a, b)) for i, (a, b) in enumerate(zip(marked[trial], failed[trial]))]
        trials.append(dict(current_A=current, counts=counts(marked[trial], failed[trial]),
                           coarse_peak=peak(coarse, 1), fine_peak=peak(fine, 2),
                           worst=worst, worst_saturated_target=worst_sat, by_layer=per_layer, targets=targets))
    return dict(counts=counts(marked, failed), unique_xy=counts(marked.any((0, 1)), failed.any((0, 1))),
                bands='margin 0.8 < |delta| <= 1 K, over_gate |delta| > 1 K, saturated 25 um coarse cells',
                difference='coarse minus four-child mean for K and four-child sum for W on the indicated layer',
                unsplit_steps='Chebyshev distance in 50 um cells, zero if unsplit, null if fully split', trials=trials)


def self_test():
    labels, split = ref.contact.geometry(None, True)
    fields = {}
    for k in ref.GRIDS:
        m = ref.blocks.rectangle_grid(labels, k, split)
        fields[k] = dict(bounds=m.bounds, rise_K=np.zeros((3, 2, m.n)),
                         mos_W=np.zeros((2, m.n)), joule_W=np.zeros((3, 2, m.n)))
    a, b = (fields[k] for k in ref.GRIDS)
    i = np.flatnonzero(a['bounds'][:, 2]-a['bounds'][:, 0] == 1)[0]
    a['rise_K'][0, 0, i], a['rise_K'][1, 0, i] = .8, 1.
    a['rise_K'][2, 0, 0] = 1.1
    b['rise_K'][2, 1] = a['rise_K'][2, 1] = 1.25
    a['rise_K'][2, 1, i] = 0.
    a['mos_W'][1, i], b['mos_W'][1] = .5, .125
    a['joule_W'][2, 1, i], b['joule_W'][2, 1] = .75, .125
    report = audit(labels, split, fields)
    row = report['trials'][2]
    w = row['worst']
    check(report['counts'] == dict(margin=1, margin_saturated=1, over_gate=2, over_gate_saturated=1)
          and w['layer'] == 2 and w['signed_K'] == -1.25 and w['unsplit_steps'] == 1
          and w['mos_W']['signed'] == 0. and w['joule_W']['signed'] == .25
          and row['targets'][1]['unsplit_steps'] == 0 and row['worst_saturated_target'] == w,
          'Bad saturation, margin, distance or integrated watts')
    json.dumps(report, allow_nan=False)
    print('PASS native saturation, two thresholds, distance, signs and power sums')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--input', type=Path)
    p.add_argument('--round', type=int, choices=(5, 6, 7, 8, 9))
    p.add_argument('--out', type=Path)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    options = (args.input, args.round, args.out)
    if (args.self_test and any(options)) or (not args.self_test and not all(options)):
        p.error('Specify --source and either --self-test or --round, --input and --out')
    ref.pin(args.source.resolve())
    if args.self_test:
        return self_test()
    check(not args.out.exists(), 'Expected a new output file')
    labels, split, fields, comparisons, meta = read(args.input, args.round)
    report = audit(labels, split, fields)
    for trial, c in zip(report['trials'], comparisons, strict=True):
        check(trial['worst']['signed_K'] == c['nested']['signed_K']
              and sum(row['over_gate'] for row in trial['by_layer']) == c['nested']['outside_gate'],
              'Mismatch with the original native comparison')
        trial.update(macro_maximum_K=c['macro']['maximum_K'], native_peak_K=c['macro']['native_peak_K'])
    ref.write(args.out, dict(**meta, **report))
    print('R', args.round, report['counts'])


if __name__ == '__main__':
    main()
