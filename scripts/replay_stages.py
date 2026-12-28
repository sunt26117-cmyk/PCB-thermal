"""Local numerical regression from an explicit test-runs directory, no full re-solve."""
import argparse
import ctypes as ct
from contextlib import closing
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solver'))
from stage_archive import DEPENDENCIES, PRODUCERS, matrix_hash, fingerprint, producers


def check_inputs(root, name, manifest, original):
    if manifest.get('schema') != 1:
        raise ValueError('unsupported archive schema')
    if fingerprint(root/'input.json') != manifest['input_sha256']:
        raise ValueError('recorded request changed')
    if original:
        def canonical(path):
            return json.dumps(json.loads(path.read_bytes()), sort_keys=True, allow_nan=False)
        if canonical(original) != canonical(root/'input.json'):
            raise ValueError('active request does not match recorded case')
    producer = producers()
    for role in DEPENDENCIES[name]:
        for src in PRODUCERS[role]:
            if manifest['producers'].get(src) != producer[src]:
                raise ValueError(f'upstream changed, refresh this stage: {src}')
    stage = 'electrical' if name == 'board' else name
    if stage not in manifest['stages']:
        raise ValueError(f'{stage} was not recorded')
    for fn, digest in manifest['stages'][stage]['files'].items():
        if Path(fn).name != fn or fingerprint(root/fn) != digest:
            raise ValueError(f'invalid file: {fn}')


def replay_mesh(data, dll):
    from pcbthermal.raster_topology import RasterTopology
    labels = data['labels']
    layers, ny, nx = labels.shape
    t = NS(labels=labels, layers=layers, nx=nx, ny=ny, pitch=float(data['pixel']),
           y_origin=float(data['y_origin']), blocked_x=data['blocked_x'], blocked_y=data['blocked_y'])
    m = NS(**{key: data[key] for key in ('origin', 'size', 'faces', 'pitch')})
    if dll:
        from pcbthermal.native_raster import RasterKernels
        m.raster_kernels = RasterKernels(ct.CDLL(str(dll.resolve(strict=True)), winmode=0x1100), 8)
    start = perf_counter()
    count = RasterTopology.residual_multi_island(t, m)
    widths = RasterTopology.face_crossing_widths(t, m)
    elapsed = perf_counter() - start
    if count != int(data['islands']) or not np.array_equal(widths.view('u8'), data['widths'].view('u8')):
        raise AssertionError('copper widths or island count changed')
    if dll and not all(k in m.raster_kernels.log for k in ('widths','islands')):
        raise AssertionError('native raster fallback')
    return dict(leaves=len(m.size), widths=widths.size, multi=count, seconds=elapsed)


def replay_assembly(data):
    from adaptive.assembly import conductance_matrix
    i, j, g, ambient = (data[k] for k in ('i','j','g','ambient'))
    start = perf_counter()
    matrix = conductance_matrix(i, j, g, ambient)
    elapsed = perf_counter() - start
    if matrix_hash(matrix) != str(data['matrix_hash']):
        raise AssertionError('thermal matrix changed')
    return dict(nodes=len(ambient), nnz=matrix.nnz, seconds=elapsed)


def replay_linear(data, dll, *, current_operator=False, threads=8):
    from adaptive import native_amg
    from adaptive.boundaries import FrozenFactor
    cls = {'csr':sp.csr_matrix, 'csc':sp.csc_matrix}[str(data['fmt'])]
    a = cls((data['data'], data['indices'], data['indptr']), shape=tuple(data['shape']))
    a.check_format(full_check=True)
    b, ref, x0 = (data[k].ravel() for k in ('b','x','x0'))
    border = int(data['border'])
    if current_operator and (not dll or border):
        raise ValueError('current-operator checks require --amg-dll and an unbordered thermal system')
    with closing(FrozenFactor(NS(iterative=True), border)) as factor:
        if dll:
            lib = native_amg._bind(ct.CDLL(str(dll.resolve(strict=True)), winmode=0x1100))
            factor.native_stats = dict(threads=threads, calls=0, setups=0, chebyshev=True, schur_border=border)
            if current_operator:
                factor.native_stats['variable_copper'] = True
            # When benchmarking a DLL, fail before silently doing a full CPU
            # fallback solve. The application retains its normal fallback.
            def reject_fallback(*args, **kwargs):
                raise RuntimeError(f'no native solve: {factor.native_stats}')
            factor._cg_once = reject_fallback
        start = perf_counter()
        with patch.object(native_amg, '_load_library', return_value=lib if dll else None):
            x = factor.solve(a, b, None, x0 if x0.size else None)
        elapsed = perf_counter() - start
        method = factor.cg_info.get('method')
        if dll and not factor.native_stats['calls']:
            raise ValueError(f'no native solve: {factor.native_stats}')
        error = float(np.max(np.abs(x-ref)))
        residual = float(np.linalg.norm(b-a@x))
        if not (error <= 1e-6 and residual <= 1e-10*(1+np.linalg.norm(b))):
            raise AssertionError((error,residual))
        return dict(method=method, seconds=elapsed, nodes=len(b), max_delta_K=error, residual_W=residual,
                    current_operator=current_operator, native_threads=threads if dll else None,
                    scope='one recorded linear system only')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=['list','all',*DEPENDENCIES])
    parser.add_argument('--request', type=Path, help='check against another active solver request')
    parser.add_argument('--raster-dll', type=Path, help='trusted local raster_cpu.dll')
    parser.add_argument('--amg-dll', type=Path, help='trusted local amg_cpu.dll, one system only')
    parser.add_argument('--threads', type=int, choices=[2,4,8], default=8,
                        help='threads for --amg-dll (does not change the desktop application)')
    parser.add_argument('--current-operator', action='store_true',
                        help='test solve_current in an explicit DLL without a single-core fallback')
    args = parser.parse_args()
    if args.current_operator and not args.amg_dll:
        parser.error('--current-operator requires --amg-dll')
    root = args.root.resolve(strict=True)
    manifest = json.loads((root/'manifest.json').read_bytes())
    available = [s for s in DEPENDENCIES if ('electrical' if s=='board' else s) in manifest['stages']]
    status = dict(available=available, complete=manifest['complete'], warnings=manifest['warnings'],
                  superseded_by=manifest.get('superseded_by'))
    if args.stage=='list':
        print(json.dumps(status, ensure_ascii=False))
        return
    if args.stage=='all' and (not available or not status['complete'] or status['warnings']
                                or status['superseded_by'] or 'results' not in available):
        raise SystemExit('Incomplete or replaced archive. Choose a recorded stage or the final archive. '
                         + json.dumps(status, ensure_ascii=False))
    for name in (available if args.stage=='all' else [args.stage]):
        check_inputs(root,name,manifest,args.request)
        if name in ('board','electrical'):
            from replay_electrical import replay_board, replay_electrical
            report = (replay_board if name=='board' else replay_electrical)(root)
        elif name=='results':
            from replay_results import replay_results
            report = replay_results(root)
            if report['checks']['failed']:
                raise AssertionError(report['checks'])
        else:
            with np.load(root/(name+'.npz'),allow_pickle=False) as data:
                if name=='mesh':
                    report = replay_mesh(data,args.raster_dll)
                elif name=='assembly':
                    report = replay_assembly(data)
                else:
                    report = replay_linear(data, args.amg_dll, current_operator=args.current_operator,
                                           threads=args.threads)
        print(name, 'PASS', json.dumps(report,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
