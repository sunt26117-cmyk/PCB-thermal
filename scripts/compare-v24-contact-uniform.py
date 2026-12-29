"""Offline, symmetric comparison of registered R5/R6/R7 and uniform 50/100 um fields.

Both producers validate their own archives. All differences are registered
minus uniform, with piecewise constant reconstruction on partial overlaps.
No current search, pass decision, or use of a saved field as a new solution.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

UNIFORM_PIN = '8fc1fa39cd9179dc852fda014e8342e5ca388389'
UNIFORM_SHA = 'e7ecc799b221f6cb9e433abbaf837b5366aa6841d23af4ee6910dd13162e9e3e'
UNIFORM_RUN = 52598887450
CELL = .0125  # mm per integer unit. A common 500 um cell spans 40 units.


def check(ok, message):
    if not ok:
        raise ValueError(message)


def overlap(box, step, width):
    """Exact integer overlap areas for one 500 um-high horizontal strip."""
    low, high = box[:, :2], box[:, 2:]
    check(np.all(low >= 0) and np.all(high <= [width, 40]) and np.all(high > low)
          and not width % step and not 40 % step, 'Invalid rectangle or strip extent')
    start = low//step
    count = (high-1)//step-start+1
    lengths = count.prod(axis=1)
    row = np.repeat(np.arange(len(box)), lengths)
    ptr = np.r_[0, np.cumsum(lengths)]
    jump = np.arange(len(row))-ptr[row]
    dy, dx = np.divmod(jump, count[row, 0])
    xy = start[row]+np.column_stack((dx, dy))
    size = np.minimum(high[row], (xy+1)*step)-np.maximum(low[row], xy*step)
    weight = size.prod(axis=1)
    area = (high-low).prod(axis=1)
    W = csr_matrix((weight.astype(float), xy[:, 1]*(width//step)+xy[:, 0], ptr),
                   shape=(len(box), (40//step)*(width//step)))
    check(np.all(weight > 0) and np.array_equal(np.asarray(W.sum(axis=1)).ravel(), area)
          and np.all(np.asarray(W.sum(axis=0)) == step**2), 'Incomplete source or target coverage')
    return W, area[:, None]


def squares(step, width):
    y, x = np.indices((40//step, width//step), dtype=np.int32)
    low = np.column_stack((x.ravel(), y.ravel()))*step
    return np.column_stack((low, low+step))


def difference(delta, width, *, box=None, step=None):
    mag = np.abs(delta)
    k, i = np.unravel_index(mag.argmax(), mag.shape)
    if box is None:
        y, x = divmod(int(i), width//step)
        bound = np.array([x, y, x+1, y+1])*step
    else:
        bound = box[i]
    result = dict(samples=int(delta.size), outside_1K=int(np.count_nonzero(mag > 1.)),
                  maximum_K=float(mag[k, i]), signed_K=float(delta[k, i]),
                  p95_K=float(np.percentile(mag, 95)), layer=int(k)+1,
                  worst_bounds_mm=(bound*CELL).tolist())
    if box is not None:
        weights = np.tile((box[:, 2:]-box[:, :2]).prod(axis=1), len(delta))
        order = mag.ravel().argsort()
        j = np.searchsorted(weights[order].cumsum(), .95*weights.sum())
        result['area_p95_K'] = float(mag.ravel()[order[j]])
    return result


def compare(box, step, width, height, rt, ut, rq, uq):
    """Transfer temperature by mean and Joule power by integral in both directions."""
    layers, n = rt.shape
    check(box.shape == (n, 4) and width % 40 == height % 40 == 0
          and rt.shape == rq.shape and ut.shape == uq.shape == (layers, (height//step)*(width//step)),
          'Unexpected field dimensions')
    er, eu = np.empty_like(rt), np.empty_like(ut)
    common = np.empty((layers, height//20, width//20))
    common_q = np.empty_like(common)
    target, _ = overlap(squares(step, width), 20, width)
    strip = box[:, 1]//40
    check(strip.min() >= 0 and strip.max() < height//40, 'Rectangle outside board')
    groups = np.split(strip.argsort(), np.bincount(strip, minlength=height//40).cumsum()[:-1])
    qr = qu = 0.
    for j, cells in enumerate(groups):
        local = box[cells]-[0, j*40, 0, j*40]
        W, a = overlap(local, step, width)
        C, _ = overlap(local, 20, width)
        sl = slice(j*target.shape[0], (j+1)*target.shape[0])
        t, u = rt[:, cells].T, ut[:, sl].T
        er[:, cells] = (t-(W @ u)/a).T
        eu[:, sl] = ((W.T @ t)/(step**2)-u).T
        common[:, 2*j:2*j+2] = ((C.T @ t-target.T @ u)/400).T.reshape(layers, 2, -1)
        r, q = rq[:, cells].T, uq[:, sl].T
        dr, du = r-W @ (q/step**2), W.T @ (r/a)-q
        qr, qu = max(qr, float(abs(dr).max())), max(qu, float(abs(du).max()))
        common_q[:, 2*j:2*j+2] = (C.T @ (r/a)-target.T @ (q/step**2)).T.reshape(layers, 2, -1)
    half = lambda x: x.reshape(layers, height//40, 2, width//40, 2).sum(axis=(2, 4)).reshape(layers, -1)
    check(np.allclose(common_q.sum(axis=(1, 2)), rq.sum(axis=1)-uq.sum(axis=1), rtol=0, atol=1.e-12),
          'Lost Joule power in transfer')
    return dict(on_registered=difference(er, width, box=box), on_uniform=difference(eu, width, step=step),
                at_250um=difference(common.reshape(layers, -1), width, step=20),
                at_500um=difference(half(common)/4, width, step=40),
                joule_max_abs_W=dict(on_registered=qr, on_uniform=qu, at_250um=float(abs(common_q).max()),
                                      at_500um=float(abs(half(common_q)).max())))


def uniform_input(source, folder, pitch):
    """Isolated import. The uniform and registered solvers have different pinned sources."""
    sha = hashlib.sha256()
    for path in sorted((source/'solver').rglob('*.py')):
        sha.update(path.relative_to(source).as_posix().encode())
        sha.update(path.read_bytes().replace(b'\r\n', b'\n'))
    check(sha.hexdigest() == UNIFORM_SHA, 'Unexpected uniform source')
    sys.path.insert(0, str(source/'solver'))
    from verify_v24_uniform_compare import _load
    report, _, hashes = _load(folder, pitch, tiny=False)
    check(report['solver_sha256'] == UNIFORM_SHA, 'Wrong producer for uniform fields')
    return report, hashes


def registered_input(args):
    path = Path(__file__).with_name('refine-v24-registered.py')
    spec = importlib.util.spec_from_file_location('registered', path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.pin(args.registered_source.resolve())
    contact, digest = ref.contact, ref.uniform.digest
    labels, split = contact.read_template()
    folder, lineage = args.registered, None
    if args.round > 5:
        if (folder/f'r{args.round}').is_dir():
            folder = folder/f'r{args.round}'
        plan = json.loads((folder/'plan.json').read_bytes())
        lineage = plan['lineage']
        geo = folder/'geometry.npz'
        script = path.read_bytes().replace(b'\r\n', b'\n')
        variants = [hashlib.sha256(s).hexdigest() for s in (script, script.replace(b'\n', b'\r\n'))]
        check(lineage['round'] == args.round and lineage['source_run'] == ref.RUN
              and lineage['script_sha256'] in variants and lineage['solver_sha256'] == ref.SOLVER
              and lineage['commit'] == ref.PIN and lineage['board_sha256'] == ref.v24.BOARD_SHA
              and lineage['geometry_sha256'] == digest(geo) and plan['changed'] is True
              and plan['policy'] == ref.POLICY and plan['threshold_K'] == .8
              and plan['halo_50um'] == 2, 'Invalid refinement provenance')
        with np.load(geo, allow_pickle=False) as f:
            levels, divided = f['labels'], f['split']
        check(levels.shape == labels.shape and divided.shape == (plan['split_50um'], 2)
              and levels.dtype == divided.dtype == np.int32 and np.all(levels >= labels)
              and set(map(tuple, split)).issubset(map(tuple, divided))
              and all(plan[k] == v for k, v in contact.fingerprints(levels, divided).items()),
              'Changed registered geometry')
        labels, split = levels, divided
    fields, hashes, metrics = ref.read_pair(folder, labels, split, lineage=lineage)
    if lineage is not None:
        saved = json.loads((folder/'compare.json').read_bytes())
        check(saved['digests'] == hashes and saved['lineage'] == lineage
              and all(all(old[k] == x for k, x in new.items())
                      for old, new in zip(saved['comparisons'], metrics, strict=True)), 'Changed pair comparison')
    rows = {}
    for k in ref.GRIDS:
        lane = folder/('registered-'+k)
        rows[k] = json.loads((lane/'report.json').read_bytes())
        check(digest(lane/'report.json') == hashes[k]['report']
              and digest(lane/'fields.npz') == hashes[k]['fields'], 'Registered input changed')
    return ref, rows, fields, hashes, metrics


def physical(a, b, box, source):
    common = ('board_sha256', 'versions', 'conditions', 'gates', 'method', 'n_vias', 'layers', 'stack_layers',
              'thermal_pixel_mm', 'dc_pixel_mm', 'thermal_sha256', 'dc_sha256', 'dc_nodes', 'dc_branches',
              'thermal_topology', 'dc_topology', 'connectivity', 'sources_W', 'via_geometry_sha256',
              'via_rim_sha256', 'block_rim_sha256', 'heater_rim_changes')
    check(all(a[k] == b[k] for k in common)
          and all(abs(a[k]/b[k]-1.) <= a['gates']['capacity_relative'] for k in ('capacity_J_K', 'raw_capacity_J_K'))
          and np.allclose(a['copper_area_mm2'], b['copper_area_mm2'], atol=1.e-8, rtol=0),
          'Incompatible physical inputs, contact geometry, versions or heat capacity')
    # Uniform _load already verified its cell-wise rectangular sources.
    expected = np.zeros_like(source)
    lo, hi = box[:, :2]*CELL, box[:, 2:]*CELL
    for _, k, x, y, w, h, watts in a['conditions']['sources']:
        overlap_xy = np.minimum(hi, [x+w/2, y+h/2])-np.maximum(lo, [x-w/2, y-h/2])
        expected[k-1] += np.maximum(0., overlap_xy).prod(axis=1)*(watts/(w*h))
    check(abs(expected-source).max() <= a['gates']['projection_W'], 'Misplaced registered heat input')


def study(args):
    pitch = args.pitch_um
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
        u, uhash = pool.submit(uniform_input, args.uniform_source.resolve(), args.uniform, pitch).result()
    ref, rows, fields, hashes, pair = registered_input(args)
    check(u['request_sha256'] == rows['fine']['request_sha256'], 'Uniform and fine rated requests differ')
    ref.v24.check_room('contact_uniform_compare', 8*44*u['control_volumes']+256*1024**2)
    with np.load(args.uniform/'fields.npz', allow_pickle=False) as data:
        temp, power = data['rise_K'], data['joule_W']
    check(all(ref.uniform.digest(args.uniform/name) == sha for name, sha in uhash.items()),
          'Uniform input changed during transfer')
    results = []
    for k in ref.GRIDS:
        row, a = rows[k], fields[k]
        box = a['bounds']*round(row['bounds_unit_mm']/CELL)
        physical(row, u, box, a['mos_W'])
        for i, (rt, ut) in enumerate(zip(row['trials'], u['trials'], strict=True)):
            check(rt['current_A'] == ut['current_A'] == ref.AMPS[i], 'Different trial currents')
            metrics = compare(box, pitch*2//25, 8000, 8000, a['rise_K'][i], temp[i], a['joule_W'][i], power[i])
            metrics.update(grid=k, current_A=rt['current_A'], native_peak_K=abs(rt['peak_C']-ut['peak_C']),
                           registered_hot=rt['thermal_hotspot'], uniform_hot=ut['thermal_hotspot'],
                           copper_delta_W=rt['copper_W']-ut['copper_W'], drop_delta_mV=rt['drop_mV']-ut['drop_mV'],
                           capacity_relative=abs(row['capacity_J_K']/u['capacity_J_K']-1.))
            results.append(metrics)
            print(k, rt['current_A'], 'A, 500 um max K', metrics['at_500um']['maximum_K'], flush=True)
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False, reference_stable=None,
                method='Registered minus uniform. Piecewise constant reconstruction on overlapping areas.',
                scope='Cold fixed currents. Native differences use each target cell as the averaging area.',
                registered_commit=ref.PIN, registered_solver=ref.SOLVER, registered_round=args.round,
                registered_r5_run=ref.RUN, registered_digests=hashes, uniform_commit=UNIFORM_PIN,
                uniform_solver=UNIFORM_SHA, uniform_run=UNIFORM_RUN, uniform_digests=uhash, pitch_um=pitch,
                github_origin_verified=False, board_sha256=u['board_sha256'], thermal_sha256=u['thermal_sha256'],
                dc_sha256=u['dc_sha256'], via_rim_sha256=u['via_rim_sha256'],
                via_geometry_sha256=u['via_geometry_sha256'], gates=u['gates'],
                registered_comparisons=pair, comparisons=results)


def self_test():
    # Direct subpixel integration, including non-aligned and sub-raster
    # control volumes. The only dense 12.5 um array is this 1 x 1 mm test.
    edges = [0, 1, 5, 12, 25, 40, 67, 80]
    boxes = np.array([(x, y, u, v) for y, v in zip(edges, edges[1:])
                      for x, u in zip(edges, edges[1:])], np.int32)[::-1]
    owner = np.empty((80, 80), np.int32)
    for i, (x, y, u, v) in enumerate(boxes):
        owner[y:v, x:u] = i
    rt = 2+np.sin(np.arange(len(boxes))[None, :]+np.arange(2)[:, None])
    area = (boxes[:, 2:]-boxes[:, :2]).prod(axis=1)
    for step in (4, 8):
        ut = 1+np.cos(np.arange((80//step)**2)[None, :]+np.arange(2)[:, None])
        actual = compare(boxes, step, 80, 80, rt, ut, rt*area/1000, ut*step**2/1000)
        delta = rt[:, owner]-ut.reshape(2, 80//step, -1).repeat(step, axis=1).repeat(step, axis=2)
        for key, size in [('on_registered', 0), ('on_uniform', step), ('at_250um', 20), ('at_500um', 40)]:
            if size:
                integrated = delta.reshape(2, 80//size, size, 80//size, size).sum(axis=(2, 4))
                mean = integrated/size**2
            else:
                integrated = np.stack([delta[:, y:v, x:u].sum(axis=(1, 2)) for x, y, u, v in boxes], axis=1)
                mean = integrated/area
            np.testing.assert_allclose([actual[key]['maximum_K'], actual[key]['p95_K'],
                                        actual['joule_max_abs_W'][key]],
                                       [abs(mean).max(), np.percentile(abs(mean), 95), abs(integrated).max()/1000],
                                       rtol=0, atol=1.e-12)
    try:
        overlap(squares(8, 80)[1:], 8, 80)
    except ValueError:
        print('PASS symmetric 50/100 um native and common-grid checks, and missing area rejection')
        return
    raise AssertionError('Accepted a gap')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--registered-source', type=Path)
    parser.add_argument('--uniform-source', type=Path)
    parser.add_argument('--registered', type=Path, help='R5 artifact root or a registered refinement output root')
    parser.add_argument('--uniform', type=Path, help='Uniform artifact directory')
    parser.add_argument('--round', type=int, choices=(5, 6, 7, 8, 9))
    parser.add_argument('--pitch-um', type=int, choices=(50, 100))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    options = (args.registered_source, args.uniform_source, args.registered, args.uniform,
               args.round, args.pitch_um, args.out)
    if args.self_test and not any(options):
        return self_test()
    if args.self_test or not all(options) or args.out.exists():
        parser.error('Use --self-test alone or all archive options and a new --out path')
    result = study(args)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
