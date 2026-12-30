"""Freeze one extra 0/10/35 A refinement, independently retest and bracket.

The archived R9 temperatures are only used by --derive. Other modes require
only the small, fixed integer mesh and the pinned public BLDC sources.
"""
import argparse
import gc
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve()
TEMPLATE = HERE.parents[1] / 'fixtures/gerber/v24-contact-r10.npz'
R9 = '2766a86040e8dd86b546d116f10526d553b1b7911aaee5a52cac9a330a71e6d4'
MASK = 'c1f52c304bc2e4ed042628b0e4a4d6564bcf592dcfd2211803f3e6e564127828'
SPLIT = '0a9220a1719c5188b282bd54e5da960550dd5b3bf7b737d77d4bc4f6d49ad78b'
PREVIOUS = HERE.parents[1] / 'docs/handoff/desktop/v24-holdout-r9.json'
RETEST = [20., 36.]
UNSEEN = [30., 35.5]
spec = importlib.util.spec_from_file_location('margin_validation', HERE.with_name('validate-v24-refinement.py'))
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
ref, check = validation.ref, validation.check


def init(source):
    ref.pin(source.resolve())
    import verify_v24_contact_pair as pair
    # Private instance of the validator. Its original standalone R9 protocol is unchanged.
    validation.pair = pair
    validation.digest = ref.uniform.digest
    validation.HOLDOUT = RETEST + UNSEEN


def check_grid(labels, split):
    check(labels.shape == (200, 200) and split.shape == (15121, 2)
          and labels.dtype == split.dtype == np.int32
          and ref.contact.fingerprints(labels, split) == dict(mask_sha256=MASK, split_sha256=SPLIT),
          'Not the frozen R10 integer geometry')


def derive(root, out):
    """Replay only the authenticated native training arrays, never search or holdout data."""
    digest = validation.digest
    check(digest(root/'comparison.json') == R9, 'Unexpected R9 archive')
    result = validation.load(root/'comparison.json')
    stage = root/'r9'
    for name, sha in result['rounds']['9'].items():
        check(digest(stage/name) == sha, 'Changed R9 '+name)
    saved = validation.load(stage/'compare.json')
    check(saved['thermal_within_gates'] and result['gates'] == ref.v24.GATES, 'Invalid R9 gates')
    with np.load(stage/'geometry.npz', allow_pickle=False) as grid:
        labels, split = grid['labels'], grid['split']
    fields = {}
    for k in ref.GRIDS:
        lane = stage/('registered-'+k)
        hashes = saved['digests'][k]
        check(digest(lane/'report.json') == hashes['report'] and digest(lane/'fields.npz') == hashes['fields'],
              'Wrong R9 training fields')
        row = validation.load(lane/'report.json')
        check([t['current_A'] for t in row['trials']] == ref.AMPS and row['solver_sha256'] == ref.SOLVER
              and row['board_sha256'] == ref.v24.BOARD_SHA, 'Unexpected R9 inputs')
        with np.load(lane/'fields.npz', allow_pickle=False) as data:
            fields[k] = {n: data[n] for n in ('bounds', 'parent', 'rise_K')}
    # Deliberately use the original .8 K marker even after the first 1 K pass.
    levels, divided, groups, info = ref.plan(labels, split, fields)
    check_grid(levels, divided)
    check(info['hit_xy'] == 3 and info['new_splits'] == 36, 'Changed R9 selection')
    with out.open('xb') as stream:
        np.savez_compressed(stream, labels=levels, split=divided)
    for amps, ((planes, boxes, delta), _) in zip(ref.AMPS, groups, strict=True):
        for layer, box, error in zip(planes, boxes, delta, strict=True):
            print(amps, 'A, L', layer+1, '25 um units', box, 'K', float(error))
    print(info)


def geometry():
    with np.load(TEMPLATE, allow_pickle=False) as grid:
        check(set(grid.files) == {'labels', 'split'}, 'Unexpected data in the R10 mesh')
        labels, split = grid['labels'], grid['split']
    check_grid(labels, split)
    return labels, split


def lineage(tiny):
    if tiny:
        return dict(test=True)
    return dict(round=10, previous_comparison_sha256=R9, mask_sha256=MASK, split_sha256=SPLIT,
                source=ref.PIN, solver_sha256=ref.SOLVER, board_sha256=ref.v24.BOARD_SHA,
                selection_A=ref.AMPS, marker_K=.8, halo_50um=2, retest_A=RETEST, unseen_A=UNSEEN,
                scripts={p.name: validation.digest(p) for p in
                         (HERE, Path(validation.__file__), validation.REFINER)})


def frozen(root, labels, split, *, tiny=False):
    origin = lineage(tiny)
    fields, hashes, comparisons = ref.read_pair(root, labels, split, lineage=origin, tiny=tiny)
    for row in comparisons:
        print(row['current_A'], 'A, max K', row['nested']['maximum_K'], 'pass', row['within_thresholds'])
    cases = {k: validation.load(root/('registered-'+k)/'report.json') for k in ref.GRIDS}
    binding = dict(origin=origin, fixed_sha256=hashes, holdout_A=validation.HOLDOUT)
    p = SimpleNamespace(stage=root, fields=fields, cases=cases, labels=labels, split=split,
                        binding=binding, tiny=tiny)
    return p, comparisons


def admit(comparisons):
    check([r['current_A'] for r in comparisons] == ref.AMPS
          and all(r['within_thresholds'] for r in comparisons), 'Fixed-current gates failed. Search blocked.')


def previous_worst():
    summary = validation.load(PREVIOUS)
    check(summary['validation_summary_sha256'] == '88e07dc791a359667a4d4aa75cad729592507a0a1ba8245cb5cdd2d2c88b1de5'
          and summary['frozen']['comparison_sha256'] == R9, 'Unexpected previous holdout')
    row, = (c for c in summary['comparisons'] if c['current_A'] == 36.)
    sample, nested = summary['worst_36A'], row['nested']
    box = np.asarray(sample['bounds_25um'], dtype=np.int32)
    layer = sample['layer']
    old = np.mean(sample['power']['coarse']['temperatures_C']) - np.mean(sample['power']['fine']['temperatures_C'])
    check(layer == nested['worst_at']['layer'] == 1 and np.array_equal(box, [1636, 896, 1640, 900])
          and abs(old-nested['signed_K']) < 1.e-12 and nested['outside_gate'] == 1,
          'Inconsistent reference footprint')
    return np.array([layer-1]), box[None, :], np.array([nested['signed_K']])


def compare(p, fixed, paths):
    result = validation.compare(p, paths)
    # Additional diagnostic on the old 100 um worst footprint. This never
    # replaces the required maximum over every new native control volume.
    if not p.tiny:
        i = validation.HOLDOUT.index(36.)
        planes = {}
        for k, path in zip(ref.GRIDS, paths, strict=True):
            with np.load(path/'holdout.npz', allow_pickle=False) as data:
                planes[k] = dict(bounds=p.fields[k]['bounds'], rise_K=data['rise_K'][i])
        old = previous_worst()
        result['r9_36A_footprint'] = ref.blocks.follow_up(old, planes, p.labels.shape)
    result.update(fixed=fixed, scope='Frozen nested BLDC grids only. Uniform convergence is independent.')
    result['nested_gates_met'] = (all(r['within_thresholds'] for r in fixed)
                                  and result['thermal_within_gates'] and result['current_within_gate'])
    return result


def self_test():
    previous_worst()
    labels, split = geometry()
    split[0, 0] += 1
    try:
        check_grid(labels, split)
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted changed geometry')
    try:
        admit([dict(current_A=i, within_thresholds=i != 35.) for i in ref.AMPS])
    except ValueError:
        pass
    else:
        raise AssertionError('Search admitted after a failed thermal gate')
    with TemporaryDirectory() as folder:
        root = Path(folder)
        labels, split = ref.contact.geometry(None, True)
        for k in ref.GRIDS:
            ref.solve_lane(root/('registered-'+k), k, labels, split, lineage(True), True)
        p, fixed = frozen(root, labels, split, tiny=True)
        # Exercise the independent comparison on the tiny 40 C test circuit.
        paths = [root/k for k in ref.GRIDS]
        for k, path in zip(ref.GRIDS, paths, strict=True):
            validation.run(p, k, path)
        result = compare(p, fixed, paths)
        check([r['current_A'] for r in result['comparisons']] == RETEST+UNSEEN
              and not result['formal_pass'] and not result['ampacity_verified'], 'Invalid test scope')
        print('PASS frozen grid, refusal, four independent loads, search and scope')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--fixed', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--derive', type=Path)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--solve', choices=ref.GRIDS)
    mode.add_argument('--validate', choices=ref.GRIDS)
    mode.add_argument('--compare', nargs=2, type=Path)
    args = parser.parse_args()
    if not args.self_test and (not args.out or args.out.exists()):
        parser.error('Use a new --out path')
    if bool(args.validate or args.compare) != bool(args.fixed):
        parser.error('--fixed is required only with --validate or --compare')
    init(args.source)
    if args.self_test:
        return self_test()
    if args.derive:
        return derive(args.derive, args.out)
    labels, split = geometry()
    if args.solve:
        return ref.solve_lane(args.out, args.solve, labels, split, lineage(False), False)
    p, fixed = frozen(args.fixed, labels, split)
    admit(fixed)
    if args.validate:
        p.fields = {args.validate: p.fields[args.validate]}
        del p.fields[args.validate]['joule_W']
        gc.collect()
        return validation.run(p, args.validate, args.out)
    result = compare(p, fixed, args.compare)
    ref.write(args.out, result)
    for r in result['comparisons']:
        print(r['current_A'], 'A', r['nested']['maximum_K'], 'K', r['within_thresholds'])
    print('Worst current difference', result['current_worst_relative'])
    check(result['nested_gates_met'], 'Independent nested checks failed')


if __name__ == '__main__':
    main()
