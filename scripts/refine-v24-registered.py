"""Refine the registered R5 pair at fixed 0/10/35 A. No ampacity result is read.

Use --source PINNED --prior DIR --out NEW --round 7 for at most two passes.
DIR contains the registered-coarse and registered-fine artifacts of RUN.
Only mesh decisions use the preceding fields. Both lanes start cold each time.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import ndimage

PIN = '503709801d18dd2fd399bc7c6ce339c2a9175349'
SOLVER = '1072d97dfe66cac725d9c4a5519f9a7d3bc0aa3989a3a8f89e4f6503aa73fbcf'
RUN = 52600209776
GRIDS = ('coarse', 'fine')
AMPS = [0., 10., 35.]
POLICY = 'far-to-100um-then-local-v1'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pin(source):
    """Allow an extracted snapshot. Verify the entire pinned solver before import."""
    global contact, blocks, uniform, v24
    sha = hashlib.sha256()
    for path in sorted((source/'solver').rglob('*.py')):
        sha.update(path.relative_to(source).as_posix().encode())
        sha.update(path.read_bytes().replace(b'\r\n', b'\n'))
    check(sha.hexdigest() == SOLVER, 'Expected the solver of '+PIN)
    sys.path.insert(0, str(source/'solver'))
    import verify_v24_contact as contact
    from verify_v24_contact import blocks, uniform, v24
    check(v24.solver_digest() == SOLVER and uniform.digest(v24.BOARD) == v24.BOARD_SHA,
          'Unexpected imported source or public board')
    contact.read_template()


def write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def graded_regions(labels, split, stack):
    """Promote every marked far-field macro to 100 µm before cutting pixels.

    A 500 µm square covers 400 original pixels. Taking every such square
    straight to the pixel limit in R6 violated the pinned assembly budget.
    The test for marking still uses the full signed fields on both grids.
    """
    coarse = stack['coarse']
    delta, _, _, _ = blocks.nested_delta(coarse, stack['fine'])
    check(np.isfinite(delta).all(), 'Invalid refinement indicator')
    error = np.max(abs(delta), axis=0)
    threshold, halo = .8, 2
    hit = error > threshold
    parent = coarse['parent']
    near = labels.ravel()[parent] >= 5
    # Keep every previous split. Only already dense areas can take the
    # second jump to 25 µm. A later cold solve decides the next promotion.
    ny, nx = np.asarray(labels.shape)*10
    mask = np.zeros((ny, nx), dtype=bool)
    mask[split[:, 1], split[:, 0]] = True
    for x, y, u, v in coarse['bounds'][hit & near]:
        mask[max(y//2-halo, 0):(v+1)//2+halo, max(x//2-halo, 0):(u+1)//2+halo] = True
    divided = np.argwhere(mask.T).astype(np.int32)
    incident = np.zeros_like(labels, dtype=bool)
    incident.ravel()[parent[hit]] = True
    grown = ndimage.maximum_filter(incident, size=3, mode='constant')
    collar = ndimage.maximum_filter(grown | (labels >= 5), size=3, mode='constant')
    filled = ndimage.minimum_filter(collar, size=3, mode='constant', cval=1)
    levels = labels.copy()
    levels[filled | incident] = np.maximum(levels[filled | incident], 5)
    # Preserve a 50 µm support ring and the pinned A/B/C gradation.
    support = ndimage.maximum_filter(mask, size=3, mode='constant')
    levels[support.reshape(labels.shape[0], 10, labels.shape[1], 10).any(axis=(1, 3))] = 10
    for high, low in ((10, 5), (5, 3), (3, 2)):
        ring = ndimage.maximum_filter(levels >= high, size=3, mode='constant')
        levels[ring] = np.maximum(levels[ring], low)
    check(np.all(levels.ravel()[parent[hit & ~near]] >= 5), 'Unrefined far-field target')
    layer, sample = np.where(abs(delta) > threshold)
    targets = (layer, coarse['bounds'][sample], delta[layer, sample])
    info = dict(policy=POLICY, threshold_K=threshold, halo_50um=halo,
                previous_maximum_K=float(error.max()), hit_xy=int(hit.sum()),
                hit_A_xy=int((hit & near).sum()), far_promoted_xy=int((hit & ~near).sum()),
                split_50um=len(divided), **contact.fingerprints(levels, divided),
                regions={name: int((levels == code).sum()) for name, code in blocks.REGIONS.items()})
    return levels, divided, targets, info


def plan(labels, split, fields):
    # The nested restriction is independent along the leading axis. Stacking
    # the real copper planes gives the exact union without mixing currents.
    stack = {}
    for k, a in fields.items():
        rises = a['rise_K']
        check(rises.shape[0] == len(AMPS) and rises.shape[2] == len(a['bounds']), 'Missing native trial')
        stack[k] = dict(a, rise_K=rises.reshape(-1, rises.shape[2]))
    levels, divided, targets, info = graded_regions(labels, split, stack)
    check(np.all(levels >= labels), 'Lost a refined macro')
    mask = np.zeros(tuple(np.asarray(labels.shape)*10), dtype=bool)
    mask[divided[:, 1], divided[:, 0]] = True
    check(mask[split[:, 1], split[:, 0]].all(), 'Lost a previous split')
    # The previous coarse bounds are in 25 um units. Every >1 K volume
    # wider than one pixel must actually be cut. Already split pixels are
    # retained and reported separately, including their error after replay.
    planes, boxes, delta = targets
    failed = abs(delta) > v24.GATES['maximum_K']
    saturated = np.all(boxes[:, 2:]-boxes[:, :2] == 1, axis=1)
    hard = np.unique(boxes[failed], axis=0)
    for x, y, u, v in hard:
        old, new = labels[y//20, x//20], levels[y//20, x//20]
        if old < 5:
            check(new >= 5, 'Missed an over-limit far-field volume')
        else:
            check(mask[y//2:(v+1)//2, x//2:(u+1)//2].all() and new == 10,
                  'Missed an over-limit dense volume')
    layers = fields['coarse']['rise_K'].shape[1]
    lane, layer = np.divmod(planes, layers)
    grouped = []
    for i in range(len(AMPS)):
        hit = lane == i
        full = hit & failed & saturated
        grouped.append(tuple((layer[m], boxes[m], delta[m]) for m in (hit, full)))
    counts = {k: blocks.grid_size(levels, k, divided)[0] for k in GRIDS}
    check(counts['fine'] == 4*counts['coarse'], 'Invalid nested control-volume counts')
    rows = {k: (7 if layers == 4 else 2)*n for k, n in counts.items()}
    info.update(currents_A=AMPS, previous_outside_xy=len(hard),
                previous_saturated_xy=len(np.unique(boxes[failed & saturated], axis=0)),
                previous_saturated_samples=[len(s[0]) for _, s in grouped],
                new_splits=len(divided)-len(split), control_volumes=counts, rows=rows,
                assembly_extra_bytes={k: 850*n+128*1024**2 for k, n in rows.items()},
                changed=not (np.array_equal(labels, levels) and np.array_equal(split, divided)))
    return levels, divided, grouped, info


def solve_lane(folder, kind, labels, split, lineage, tiny):
    d = contact.request(kind, rated=True, tiny=tiny)
    row = contact.metadata(d, kind, labels, split, tiny, False)
    row.update(lineage=lineage)
    folder.mkdir()
    start = perf_counter()
    fields = contact.solve(d, kind, labels, split, row)
    row.update(seconds=perf_counter()-start, peak_rss_bytes=contact.memory.peak_rss_bytes(), status='complete')
    with (folder/'fields.npz').open('xb') as stream:
        np.savez_compressed(stream, **fields)
    row.update(fields_sha256=uniform.digest(folder/'fields.npz'))
    write(folder/'report.json', row)
    (folder/'SHA256SUMS.txt').write_bytes(uniform.checksums(folder).encode('ascii'))


def read_pair(root, labels, split, *, lineage=None, tiny=False):
    rows, fields, hashes = {}, {}, {}
    for kind in GRIDS:
        folder = root/('registered-'+kind)
        if lineage is None:
            # Preserve the pinned R5 loader and all of its provenance checks.
            row, arrays = contact.read_case(folder, kind, tiny=tiny)
        else:
            # Only read our own freshly written staging files, and validate
            # against the derived integer mesh rather than the R5 template.
            row = json.loads((folder/'report.json').read_bytes())
            archive = folder/'fields.npz'
            check(row['lineage'] == lineage and row['fields_sha256'] == uniform.digest(archive)
                  and (folder/'SHA256SUMS.txt').read_text('ascii') == uniform.checksums(folder),
                  'Damaged stage or mixed refinement rounds')
            size = blocks.grid_size(labels, kind, split)[0]*(20+8*(2 if tiny else 4)*7)
            v24.check_room('registered_refinement_read', 2*size+32*1024**2)
            with np.load(archive, allow_pickle=False) as data:
                arrays = {k: data[k] for k in uniform.FIELDS}
            d = contact.request(kind, rated=True, tiny=tiny)
            contact.validate(d, kind, labels, split, row, arrays, tiny=tiny)
        check([r['current_A'] for r in row['trials']] == AMPS, 'Expected all three cold trials')
        rows[kind], fields[kind] = row, arrays
        hashes[kind] = dict(report=uniform.digest(folder/'report.json'), fields=row['fields_sha256'])
    comparisons = contact.compare_cases(rows, fields, labels)
    return fields, hashes, comparisons


def follow(comparisons, grouped, fields, shape):
    for i, (old, saturated) in enumerate(grouped):
        planes = {k: dict(a, rise_K=a['rise_K'][i]) for k, a in fields.items()}
        comparisons[i].update(previous_targets=blocks.follow_up(old, planes, shape),
                              previous_saturated=blocks.follow_up(saturated, planes, shape))


def advance(out, number, labels, split, fields, parent_hashes, origin, *, tiny=False):
    stage = out/f'r{number}'
    stage.mkdir()
    levels, divided, grouped, info = plan(labels, split, fields)
    fields.clear()
    gc.collect()
    with (stage/'geometry.npz').open('xb') as stream:
        np.savez_compressed(stream, labels=levels, split=divided)
    lineage = dict(**origin, round=number, previous=parent_hashes,
                   geometry_sha256=uniform.digest(stage/'geometry.npz'))
    write(stage/'plan.json', dict(lineage=lineage, **info))
    print('R', number, 'plan', info, flush=True)
    if not info['changed']:
        return None
    # Keep no previous solutions resident while building either new K.
    # The original solver checks memory again after each board import.
    v24.check_room('registered_refinement_plan', info['assembly_extra_bytes']['fine'])
    for kind in GRIDS:
        solve_lane(stage/('registered-'+kind), kind, levels, divided, lineage, tiny)
        gc.collect()
    new, hashes, comparisons = read_pair(stage, levels, divided, lineage=lineage, tiny=tiny)
    follow(comparisons, grouped, new, labels.shape)
    result = dict(lineage=lineage, digests=hashes, comparisons=comparisons,
                  thermal_within_gates=all(c['within_thresholds'] for c in comparisons),
                  status='diagnostic_only', formal_pass=False, ampacity_verified=False)
    write(stage/'compare.json', result)
    for c in comparisons:
        print('R', number, c['current_A'], 'A, macro/native max K', c['macro']['maximum_K'],
              c['nested']['maximum_K'], 'within gates', c['within_thresholds'], flush=True)
    return levels, divided, new, hashes, comparisons


def execute(prior, out, last):
    labels, split = contact.read_template()
    fields, hashes, comparisons = read_pair(prior, labels, split)
    out.mkdir(parents=True, exist_ok=False)
    origin = dict(commit=PIN, solver_sha256=SOLVER, source_run=RUN,
                  script_sha256=uniform.digest(Path(__file__)), board_sha256=v24.BOARD_SHA)
    result = dict(**origin, gates=v24.GATES, status='diagnostic_only', formal_pass=False,
                  ampacity_verified=False, target=5, rounds={}, prior_digests=hashes,
                  prior_comparisons=comparisons)
    for number in range(6, last+1):
        if all(c['within_thresholds'] for c in comparisons):
            break
        pair = advance(out, number, labels, split, fields, hashes, origin)
        if pair is None:
            result['stopped'] = 'No new control volumes at this resolution'
            break
        labels, split, fields, hashes, comparisons = pair
        result['target'] = number
        result['rounds'][str(number)] = {key: uniform.digest(out/f'r{number}'/key)
                                         for key in ('plan.json', 'geometry.npz', 'compare.json')}
    check(v24.solver_digest() == SOLVER and uniform.digest(Path(__file__)) == origin['script_sha256'],
          'Inputs changed during refinement')
    result.update(comparisons=comparisons, thermal_within_gates=all(c['within_thresholds'] for c in comparisons))
    write(out/'comparison.json', result)


def self_test():
    # A far-field miss must be refined on the first pass, but must not
    # immediately consume 400 split pixels. Repeated error promotes again.
    far = np.ones((8, 16), np.int32)
    cuts = np.empty((0, 2), np.int32)
    for n in range(2):
        demo = {}
        for k in GRIDS:
            g = blocks.rectangle_grid(far, k, cuts)
            demo[k] = dict(bounds=g.bounds, parent=g.parent, rise_K=np.zeros((3, 2, g.n)))
        idx = np.flatnonzero(demo['coarse']['parent'] == 0)[0]
        demo['coarse']['rise_K'][2, 0, idx] = -1.25
        far, cuts, _, note = plan(far, cuts, demo)
        check(note['far_promoted_xy'] == 1-n and far[0, 0] == (5, 10)[n]
              and (len(cuts) > 0) == bool(n), 'Wrong far-field refinement stage')
    # Geometry indicators only. Include opposite signs, distinct trial/layer
    # locations and one already saturated pixel on the generated strip.
    labels, split = contact.geometry(None, True)
    fields = {}
    for k in GRIDS:
        mesh = blocks.rectangle_grid(labels, k, split)
        fields[k] = dict(bounds=mesh.bounds, parent=mesh.parent, rise_K=np.zeros((3, 2, mesh.n)))
    coarse = fields['coarse']
    sat = np.flatnonzero(coarse['bounds'][:, 2]-coarse['bounds'][:, 0] == 1)[0]
    coarse['rise_K'][0, 0, 0] = .9
    coarse['rise_K'][1, 1, 0] = -1.1
    coarse['rise_K'][2, 0, sat] = 1.25
    coarse['rise_K'][2, 1, 100] = 1.2
    with TemporaryDirectory(prefix='registered-refine-') as temp:
        root = Path(temp)
        new, divided, pair, _, comparison = advance(root, 6, labels, split, fields, {}, {}, tiny=True)
        check([c['previous_targets']['samples'] for c in comparison] == [1, 1, 2]
              and comparison[-1]['previous_saturated']['samples'] == 1
              and len(divided) > len(split), 'Lost a current, sign or saturated volume')
        _, _, _, info = plan(new, divided, pair)
        check(info['split_50um'] >= len(divided), 'R7 dropped previous splits')
    print('PASS registered union, cold lanes, native follow-up and next plan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--round', type=int, choices=(6, 7))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    options = (args.prior, args.out, args.round)
    if (args.self_test and any(options)) or (not args.self_test and not all(options)):
        parser.error('Specify --source with --self-test or with --prior, --out and --round')
    pin(args.source.resolve())
    if args.self_test:
        self_test()
    else:
        execute(args.prior, args.out, args.round)


if __name__ == '__main__':
    main()
