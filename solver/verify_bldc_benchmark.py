"""Exercise paired CPU measurements and failure paths using a small real pulse."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

import benchmark_bldc_pulse as bench


def verify(folder):
    report = folder / 'reference.json'
    command = [sys.executable, '-B', bench.__file__]
    subprocess.run([*command, '--smoke', '--report', report], check=True)
    baseline = json.loads(report.read_bytes())
    path = folder / 'candidate.json'

    def check(candidate, status, reason=''):
        result = bench.compare(baseline, candidate, report, path)
        assert result['status'] == status and result['passed'] == (status == 'passed'), result
        if reason:
            assert any(reason in issue for issue in result['issues']), result

    for key in ('topology_sha256', 'solver'):
        changed = deepcopy(baseline)
        changed['meshes'][0][key] = 'different'
        check(changed, 'incompatible', key)
    changed = deepcopy(baseline)
    changed['metrics']['first_exceeded']['time_s'] += .01
    check(changed, 'failed', 'First limit crossing')
    # The two projected powers still agree well within their cross-run
    # tolerance, but energy is lost inside the changed run.
    changed = deepcopy(baseline)
    changed['metrics']['projected_W'] += 1e-8
    check(changed, 'failed', 'projection error')
    changed = deepcopy(baseline)
    del changed['field_data']
    check(changed, 'unverified', 'full-field data')

    with np.load(folder / baseline['field_data']['file'], allow_pickle=False) as archive:
        arrays = dict(archive)
    fields = folder / 'candidate.npz'
    for key, delta, status in [('accepted_0', 1e-5, 'failed'), ('powered_0', .01, 'failed'),
                               ('powered_0', 2e-6, 'passed')]:
        # Preserve peak and all scalar metrics while disturbing just one sample.
        values = arrays[key].copy()
        values.flat[0] += delta
        np.savez(fields, **{**arrays, key: values})
        changed = deepcopy(baseline)
        changed['field_data'] = dict(file=fields.name, sha256=bench.fingerprint(fields))
        check(changed, status, key if status == 'failed' else '')

    path.write_text(json.dumps(changed), encoding='utf8')
    output = folder / 'pair.json'
    args = [*command, '--baseline', report, '--compare-only', path, '--report']
    subprocess.run([*args, output], check=True)
    pair = json.loads(output.read_bytes())
    assert pair['passed'] and pair['field_differences']['powered_0']['max_abs'] > 0.
    fields.write_bytes(b'invalid')
    rejected = folder / 'rejected.json'
    assert subprocess.run([*args, rejected]).returncode == 2
    assert json.loads(rejected.read_bytes())['status'] == 'unverified'


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
    print('Paired CPU pulse benchmark checks passed')
