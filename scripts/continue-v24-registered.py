"""Revalidate the registered R7 checkpoint and make at most two further cold pairs.

--source PINNED --prior R7 --out NEW or --plan-only. Both R7 archives must be
extracted in R7. The original R5 refiner is kept byte-compatible with R6/R7.
Only grid geometry is carried forward. No holdout or search results are read.
"""
import argparse
import importlib.util
from pathlib import Path
from shutil import copyfile

spec = importlib.util.spec_from_file_location('audit', Path(__file__).with_name('audit-v24-saturation.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
ref = audit.ref
check = ref.check
RUN = 52611879309
CHECKPOINT = '29dad7de03c9d096af2bc2d25c35217cca983cb75e75120ee19c17515558d6e4'
PLAN_FILES = ('plan.json', 'geometry.npz', 'compare.json')


def resume(prior, out):
    digest = ref.uniform.digest
    check(digest(prior/'comparison.json') == CHECKPOINT, 'Expected R7 comparison from run '+str(RUN))
    result = audit.load(prior/'comparison.json')
    check(result['target'] == 7 and result['thermal_within_gates'] is False, 'Not an unfinished R7 pair')
    labels, split, fields, comparisons, meta = audit.read(prior, 7)
    hashes = meta['digests']
    if out is None:
        _, _, _, info = ref.plan(labels, split, fields)
        check(info['changed'] and info['previous_outside_xy'] == 3 and info['previous_saturated_xy'] == 1,
              'The original three native discrepancies must be reproduced')
        print('R8 plan', info, flush=True)
        return
    out.mkdir(parents=True, exist_ok=False)
    # Retain the previous lineage and geometry. The original full fields
    # are available from RUN, and are not duplicated in the new archive.
    for number in (6, 7):
        stage = out/f'r{number}'
        stage.mkdir()
        for name in PLAN_FILES:
            copyfile(prior/stage.name/name, stage/name)
            check(digest(stage/name) == result['rounds'][str(number)][name], 'Prior stage changed')
    origin = {key: result[key] for key in ('commit', 'solver_sha256', 'source_run', 'script_sha256', 'board_sha256')}
    result.update(resumed_run=RUN, resumed_sha256=CHECKPOINT, continuation_sha256=digest(Path(__file__)))
    for number in (8, 9):
        if all(c['within_thresholds'] for c in comparisons):
            break
        pair = ref.advance(out, number, labels, split, fields, hashes, origin)
        if pair is None:
            result['stopped'] = 'No new control volumes at this resolution'
            break
        labels, split, fields, hashes, comparisons = pair
        result['target'] = number
        result['rounds'][str(number)] = {k: digest(out/f'r{number}'/k) for k in PLAN_FILES}
    check(ref.v24.solver_digest() == ref.SOLVER and digest(Path(__file__)) == result['continuation_sha256'],
          'Changed source during refinement')
    # A previously saturated cell still participates in every comparison.
    # A holdout may start only after every fixed-current gate has passed.
    result.update(comparisons=audit.load(out/f"r{result['target']}"/'compare.json')['comparisons'],
                  thermal_within_gates=all(c['within_thresholds'] for c in comparisons))
    ref.write(out/'comparison.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--prior', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path)
    mode.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    ref.pin(args.source.resolve())
    resume(args.prior, args.out)
