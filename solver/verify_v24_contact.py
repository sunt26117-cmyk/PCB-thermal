"""Cold V24 fixed-current diagnostics on the frozen R5 geometry with production rim contacts.

    python -B solver/verify_v24_contact.py --export-template FILE --pilot DIR --refine-from B1 B2 B3 B4
    python -B solver/verify_v24_contact.py --check-template FILE
    python -B solver/verify_v24_contact.py --grid fine --template FILE --out DIR
    python -B solver/verify_v24_contact.py --self-test

Each grid runs independently at 0, 10 and 35 A or only 10 A (--rated-only).
Only integer geometry crosses from the original refinement study. The new
results have their own schema and cannot certify V24 or an ampacity interval.
"""
import argparse
import gc
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from pcbthermal import memory
import verify_v24_accuracy as v24
import verify_v24_blocks as blocks
import verify_v24_uniform as uniform
from verify_v24_accuracy import GATES, require
from verify_v24_ampacity import request
from verify_v24_reference import identity

SCHEMA = 'v24-contact-1'
TEMPLATE = v24.BOARD.with_name('v24-contact-r5.json')
# Public Windows report, refinement.mask_sha256 and refinement.split_sha256.
# Fingerprints include shape and dtype. The split uses the historical flat order.
R5 = dict(mask_sha256='db24b491842fccdc53ea1c9267dd5932cba0350c07e2a66f0c14435e4ea00de6',
          split_sha256='b49b84afee844edb52570477bb243a09acb9ae5295cd30c78f755784d20d5cbe')
ORIGIN = dict(schema='v24-r5-geometry-1', board_sha256=v24.BOARD_SHA,
              source='verify_v24_blocks.pilot + R1-R4 refinement, 0.8 K, 2-cell halo',
              reference='docs/handoff/desktop/v24-blocks-round5.json', reference_run=52588177689,
              **R5)
PHYSICAL = dict(dc_sha256='dec29de4b41d845d740caede6d0b37fdb945185c0f55343ec8d192129e39a6f3',
                thermal_sha256='486545790fa0bedc4618bbea344eea99f9eda54a43dfca9794accf27141479ce',
                via_geometry_sha256='2c4d155fbd06eab1bfc42cfb913bfd91bee135aed42bf34a543acef58bde7148',
                block_rim_sha256='dc1d198fd6c4ed0fe6f32fc37224f2dd4fcd71c19fe9f160deeafa173404bb65',
                via_rim_sha256='b5a54efe246f8f0ddcd8f6a04cdc2ba9923ef17026618d43a55c8a0eb1591789',
                heater_rim_changes=1)


def fingerprints(labels, split):
    return dict(mask_sha256=v24.fingerprint(labels), split_sha256=v24.fingerprint(split.ravel()))


def encode(labels, split):
    """Run lengths along x for each label row, along y for sorted split pairs."""
    require(fingerprints(labels, split) == R5, 'Input study did not reproduce R5')
    rows = [[[len(list(run)), int(code)] for code, run in groupby(row)] for row in labels]
    spans = []
    for x, y in split.tolist():
        if spans and x == spans[-1][0] and y == spans[-1][1]+spans[-1][2]:
            spans[-1][2] += 1
        else:
            spans.append([x, y, 1])
    result = [json.dumps(ORIGIN, indent=2)[:-2]]
    for key, records in [('labels_500um_rows_count_code', rows), ('split_50um_x_y0_count', spans)]:
        content = ',\n'.join('    '+json.dumps(r, separators=(',', ':')) for r in records)
        result.append(f'  "{key}": [\n{content}\n  ]')
    return ',\n'.join(result)+'\n}\n'


def read_template(path=TEMPLATE):
    """Only allow the canonical public labels and split. No physical fields."""
    path = Path(path)
    require(path.stat().st_size <= 256*1024, 'Oversized geometry template')
    raw = path.read_text(encoding='utf-8')
    data = json.loads(raw)
    rows = data['labels_500um_rows_count_code']
    require(len(rows) == 200, 'Wrong R5 label height')
    labels = np.empty((200, 200), np.int32)
    for y, runs in enumerate(rows):
        x = 0
        for n, code in runs:
            require(type(n) is type(code) is int and 0 < n <= 200-x
                    and code in blocks.REGIONS.values(), 'Bad label run')
            labels[y, x:x+n] = code
            x += n
        require(x == 200, 'Incomplete R5 row')
    split = np.empty((7439, 2), np.int32)
    i = 0
    for x, y, n in data['split_50um_x_y0_count']:
        require(type(x) is type(y) is type(n) is int and 0 <= x < 2000 and 0 <= y < 2000
                and 0 < n <= min(2000-y, len(split)-i), 'Bad split interval')
        split[i:i+n, 0] = x
        split[i:i+n, 1] = np.arange(y, y+n)
        i += n
    require(i == len(split) and raw == encode(labels, split), 'Changed geometry template or provenance')
    return labels, split


def export_template(path, pilot, prior):
    """Use all original stage validators, then discard all floating point data."""
    require(len(prior) == 4, 'Expected R1 through R4')
    labels, baseline, info = blocks.pilot(pilot)
    labels, split, _, _ = blocks.refinement(prior, labels, baseline, info, False, .8)
    text = encode(labels, split)
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    read_template(path)
    return uniform.digest(Path(path))


def geometry(template, tiny):
    if not tiny:
        return read_template(template)
    # Same four quartered cells at a real drill as blocks.check_split.
    labels = np.full((8, 16), 5, np.int32)
    labels[3:5, 3:5] = 10
    return labels, np.array(list(np.ndindex(2, 2)), np.int32)+39


def currents(rated_only):
    require(type(rated_only) is bool, 'Invalid fixed-current selection')
    return [10.] if rated_only else uniform.currents(35.)


def metadata(d, kind, labels, split, tiny, rated_only):
    row = identity(kind, d, v24.solver_digest())
    if tiny:
        row['board_sha256'] = None
    pitch = blocks.STEPS[kind]*.025
    row.update(schema=SCHEMA, tiny=tiny, model='block_fvm_registered_contacts', grid=kind,
               level=kind, requested_mesh=kind, cell_mm=[pitch]*2, parent_pitch_mm=pitch,
               method='ambient_cold_start', order='trial,layer,native_cell',
               rated_only=rated_only, formal_pass=False, ampacity_verified=False,
               **fingerprints(labels, split))
    return row


def check_physical(report, tiny):
    require(report['dc_pixel_mm'] == v24.DC_MM and report['thermal_pixel_mm'] == .025
            and report['connectivity']['scale'] == 2
            and (tiny or all(report[k] == v for k, v in PHYSICAL.items())),
            'Changed physical inputs, copper rasters, drill geometry or rim contacts')


def prepare(d, kind, labels, split, report):
    start = perf_counter()
    p, src, circuit = blocks.board_and_circuit(d, report)
    uniform.physical_audit(d, p, src, report)
    check_physical(report, report['tiny'])
    report['import_s'] = perf_counter()-start
    count, scale = blocks.grid_size(labels, kind, split)
    report['assembly_budget'] = v24.check_room('v24_block_assembly', count*7*850+128*1024**2)
    mesh = blocks.rectangle_grid(labels, kind, split)
    require(mesh.n == count and mesh.scale == scale, 'Wrong block count or scale')
    net = blocks.assemble(p, mesh, src, report)
    uniform.check_contacts(net, report)
    require(abs(report['capacity_J_K']/report['raw_capacity_J_K']-1.) < GATES['capacity_relative'],
            'Capacity differs from the physical copper and laminate')
    blocks.map_electrical(circuit, p, mesh, net, report)
    del src, p, mesh.owner, mesh.faces, mesh.tangent_center, mesh.width, mesh.delta, mesh.exposed
    report.update(control_volumes=count, bounds_unit_mm=.025/scale, max_neighbor_ratio=mesh.max_ratio,
                  layers=net.n_board, stack_layers=net.nl, assembly_s=perf_counter()-start-report['import_s'])
    print(kind, report['rows'], 'rows,', report['nnz'], 'nonzeros, registered contacts', flush=True)
    return circuit, mesh, net


def solve(d, kind, labels, split, report):
    circuit, mesh, net = prepare(d, kind, labels, split, report)
    fixed = blocks.fixed_inputs(d, mesh, net, labels=labels, report=report)
    return uniform.solve_prepared(d, report, currents(report['rated_only']), circuit, mesh, net, fixed,
                                  slice(None), parent=mesh.parent)


def validate(d, kind, labels, split, report, fields, *, tiny):
    expected = metadata(d, kind, labels, split, tiny, report['rated_only'])
    values = currents(report['rated_only'])
    require(all(report[k] == v for k, v in expected.items())
            and report['formal_pass'] is report['ampacity_verified'] is False
            and report['status'] == 'complete' and report['conditions'] == v24.conditions(d)
            and [r['current_A'] for r in report['trials']] == values,
            'Stale or incompatible V24 contact diagnostic')
    check_physical(report, tiny)
    n, scale = blocks.grid_size(labels, kind, split)
    layers, stack = len(d['cu']), (2 if tiny else 7)
    require(report['bounds_unit_mm'] == .025/scale and report['control_volumes'] == n
            and report['n_vias'] == (2 if tiny else 307) and report['layers'] == layers
            and report['stack_layers'] == stack and report['rows'] == n*stack
            and 0. < report['minimum_W_K'] <= report['maximum_W_K']
            and all(0. <= report[k] <= 1.e-12 for k in
                    ('mapping_error', 'symmetry', 'constant_defect_W', 'copper_area_error_fraction'))
            and report['raw_capacity_J_K'] > 0.
            and abs(report['capacity_J_K']/report['raw_capacity_J_K']-1.) < GATES['capacity_relative'],
            'Invalid thermal stack, conductance, capacity or projection')
    linear = report['linear']
    require(linear['rows'] == report['rows'] and linear['nnz'] == report['nnz']
            and linear['coarse_rows'] == report['groups_per_layer']*stack
            and linear['method'] == ('jacobi_pcg' if n*stack < 4096 else 'block_amg_pcg')
            and report['aggregation'] == ('local_pairs' if kind == 'coarse' else 'four_children')
            and 1 <= report['max_group_size'] <= 4
            and linear['iterations'] == sum(t['linear_iterations'] for t in report['trials']),
            'Inconsistent block solver or iteration counts')
    # Rebuild from the two authenticated integer arrays. Do not accept a
    # different tiling with identical dimensions, total area and aggregates.
    v24.check_room('v24_contact_layout', 1200*n+labels.size*20**2*8+64*1024**2)
    mesh = blocks.rectangle_grid(labels, kind, split)
    require(report['max_neighbor_ratio'] == mesh.max_ratio <= 2. and report['n_faces'] == len(mesh.faces)
            and fields['bounds'].dtype == fields['parent'].dtype == np.int32
            and np.array_equal(fields['bounds'], mesh.bounds)
            and np.array_equal(fields['parent'], mesh.parent), 'Changed native bounds, order or parents')
    del mesh
    for key in ('mos_W', 'rise_K', 'joule_W'):
        shape = (layers, n) if key == 'mos_W' else (len(values), layers, n)
        a = fields[key]
        require(a.dtype == np.float64 and a.shape == shape and np.isfinite(a).all() and a.min() >= 0.,
                f'Invalid {key} field')
    require(abs(fields['mos_W'].sum()-report['sources_W']) <= GATES['projection_W']
            and report['sources_W'] == sum(r[-1] for r in d['sources']), 'Wrong fixed heat input')
    first = 0
    for i in range(len(values)):
        first = uniform.audit_trial(d, report, fields, i, first, nested=True)
    require(first == linear['solves'] == len(linear['history']), 'Additional or missing PCG solves')


def read_case(directory, kind, *, template=TEMPLATE, tiny=False):
    """Return only checksum-verified native fields from this solver and grid."""
    path = Path(directory)
    require((path/'SHA256SUMS.txt').read_text(encoding='ascii') == uniform.checksums(path),
            'Contact output checksum mismatch')
    report = json.loads((path/'report.json').read_text(encoding='utf-8'))
    archive = path/'fields.npz'
    require(report['fields_sha256'] == uniform.digest(archive), 'Changed field archive')
    d = request(kind, rated=True, tiny=tiny)
    labels, split = geometry(template, tiny)
    count, _ = blocks.grid_size(labels, kind, split)
    size = count*(20+8*len(d['cu'])*(1+2*len(currents(report['rated_only']))))
    v24.check_room('v24_contact_read', 2*size+32*1024**2)
    with ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(k+'.npy' for k in uniform.FIELDS)
                and sum(entry.file_size for entry in z.infolist()) <= size+4096,
                'Incorrect archive layout')
    with np.load(archive, allow_pickle=False) as data:
        fields = {key: data[key] for key in uniform.FIELDS}
    validate(d, kind, labels, split, report, fields, tiny=tiny)
    return report, fields


def run(directory, kind, *, template=TEMPLATE, tiny=False, rated_only=False):
    require(kind in blocks.STEPS, 'Unknown grid')
    labels, split = geometry(template, tiny)
    d = request(kind, rated=True, tiny=tiny)
    report = metadata(d, kind, labels, split, tiny, rated_only)
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    fields = solve(d, kind, labels, split, report)
    gc.collect()
    report.update(seconds=perf_counter()-start, peak_rss_bytes=memory.peak_rss_bytes(), status='complete')
    validate(d, kind, labels, split, report, fields, tiny=tiny)
    with (path/'fields.npz').open('xb') as stream:
        np.savez_compressed(stream, **fields)
    del fields
    report.update(fields_sha256=uniform.digest(path/'fields.npz'))
    (path/'report.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                                    encoding='utf-8')
    (path/'SHA256SUMS.txt').write_bytes(uniform.checksums(path).encode('ascii'))
    return read_case(path, kind, template=template, tiny=tiny)


def compare_cases(cases, fields, labels):
    """Compare a checked pair in its original order, one cold current at a time."""
    require(set(cases) == set(fields) == set(blocks.STEPS), 'Expected both nested grids')
    coarse, fine = cases['coarse'], cases['fine']
    keys = ('schema', 'tiny', 'rated_only', 'gates', 'solver_sha256', 'versions', 'board_sha256',
            'conditions', 'mask_sha256', 'split_sha256', 'sources_W', 'layers', 'stack_layers',
            'n_vias', 'dc_topology', 'dc_nodes', 'dc_branches', 'dc_pixel_mm', 'connectivity',
            'thermal_pixel_mm', 'thermal_topology', *PHYSICAL)
    require(all(coarse[k] == fine[k] for k in keys)
            and coarse['mask_sha256'] == v24.fingerprint(labels)
            and coarse['control_volumes']*4 == fine['control_volumes'],
            'Incompatible inputs, geometry or contacts in nested pair')
    values = currents(coarse['rated_only'])
    area = labels.size*.5**2
    for kind, case in cases.items():
        extent = fields[kind]['bounds']
        covered = (extent[:, 2:]-extent[:, :2]).prod(axis=1).sum()*case['bounds_unit_mm']**2
        require(case['grid'] == kind and [r['current_A'] for r in case['trials']] == values
                and abs(covered/area-1.) <= 1.e-12 and len(case['copper_area_mm2']) == case['layers'],
                'Mismatched grid, currents or board area')
    require(np.allclose(coarse['copper_area_mm2'], fine['copper_area_mm2'], atol=area*1.e-12, rtol=0.)
            and all(abs(coarse[k]/fine[k]-1.) <= GATES['capacity_relative']
                    for k in ('capacity_J_K', 'raw_capacity_J_K')), 'Different copper areas or capacities')
    comparisons = []
    for i, current in enumerate(values):
        rows = {k: dict(r, **r['trials'][i]) for k, r in cases.items()}
        planes = {k: dict(a, rise_K=a['rise_K'][i], joule_W=a['joule_W'][i]) for k, a in fields.items()}
        if current == 0.:
            # v24.compare uses presence of dc_sha256 to request relative
            # power and drop. At 0 A both denominators are exactly zero.
            # Check the real DC identities above and omit ratios on copies.
            for k, row in rows.items():
                require(row['copper_W'] == row['drop_mV'] == 0. and not planes[k]['joule_W'].any(),
                        'Nonzero background electrical load')
                del row['dc_sha256']
        result = blocks.compare(labels, rows, planes)
        if current == 0.:
            result['macro'].update(copper_relative=None, drop_relative=None)
        comparisons.append(dict(current_A=current, **result))
    return comparisons


def self_test():
    from pcbthermal import copper
    from verify_submodel import _make_excellon
    import engine

    # Force exactly one rim change on a generated strip. The top heater
    # surrounds a via close enough to an edge to lose some bare rays.
    labels, split = geometry(None, True)
    d = request('fine', tiny=True, rated=True)
    d['drill']['text'] = _make_excellon([(2., 1.2), (6., 2.)])
    d['sources'][0][2:4] = [2., 1.2]
    p, _ = engine.board(dict(d, cell=d['electrical']['fine_cell_mm']))
    src, audit = copper.CopperSource.of(p), {}
    uniform.physical_audit(d, p, src, audit)
    net = blocks.assemble(p, blocks.rectangle_grid(labels, 'coarse', split), src, audit)
    uniform.check_contacts(net, audit)
    require(audit['heater_rim_changes'] == 1 and net.records[0][3][0] == 1.,
            'Missing edge-via contact change')
    net.records[0][3][0] = 0.
    try:
        uniform.check_contacts(net, audit)
    except v24.Unverified:
        pass
    else:
        raise AssertionError('Accepted a different assembled contact')

    rows, values = {}, {}
    with TemporaryDirectory(prefix='v24-contact-') as folder:
        root = Path(folder)
        for kind in blocks.STEPS:
            row, fields = run(root/kind, kind, tiny=True)
            require([r['exceeded'] for r in row['trials']] == [False, False, True]
                    and not fields['joule_W'][0].any(), 'Incorrect background or temperature event')
            rows[kind], values[kind] = row, fields
        results = compare_cases(rows, values, labels)
        require([r['current_A'] for r in results] == [0., 10., 35.] and results[1]['within_thresholds']
                and results[0]['macro']['copper_relative'] is None and results[1]['macro']['copper_relative'] >= 0.,
                'Inconsistent generated-board pair')
        try:
            compare_cases(dict(rows, fine=dict(rows['fine'], via_rim_sha256='damaged')), values, labels)
        except v24.Unverified:
            pass
        else:
            raise AssertionError('Paired incompatible contacts')
        row, fields = run(root/'rated', 'coarse', tiny=True, rated_only=True)
        for key, tol in [('rise_K', 1.e-6), ('joule_W', 1.e-12)]:
            np.testing.assert_allclose(fields[key][0], values['coarse'][key][1], rtol=0., atol=tol)
        fields['parent'][0] += 1
        try:
            validate(request('coarse', rated=True, tiny=True), 'coarse', labels, split, row, fields, tiny=True)
        except v24.Unverified as exc:
            require('parents' in str(exc), 'Unexpected validation failure')
        else:
            raise AssertionError('Changed native parent accepted')
    print('V24 contact template-independent tests passed on the two-layer strip.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--export-template', type=Path)
    mode.add_argument('--check-template', type=Path)
    mode.add_argument('--grid', choices=tuple(blocks.STEPS))
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--refine-from', nargs=4, type=Path)
    parser.add_argument('--template', type=Path)
    parser.add_argument('--rated-only', action='store_true', help='Only the 10 A cold trial')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if bool(args.export_template) != bool(args.pilot) or bool(args.export_template) != bool(args.refine_from):
        parser.error('Template export needs --pilot and four ordered --refine-from directories')
    if bool(args.grid) != bool(args.out) or (not args.grid and (args.template or args.rated_only)):
        parser.error('Use --grid and --out for one fixed-current study')
    if args.export_template or args.check_template:
        path = args.export_template or args.check_template
        if args.export_template:
            export_template(path, args.pilot, args.refine_from)
        labels, split = read_template(path)
        print(json.dumps(dict(template_sha256=uniform.digest(path), **fingerprints(labels, split))))
    elif args.grid:
        row, _ = run(args.out, args.grid, template=args.template or TEMPLATE, rated_only=args.rated_only)
        print(json.dumps({k: row[k] for k in ('grid', 'rows', 'heater_rim_changes', 'via_rim_sha256',
                                             'fields_sha256', 'formal_pass', 'ampacity_verified')}))
    else:
        self_test()


if __name__ == '__main__':
    main()
