"""Opt-in numerical test fixtures. Never load executable objects or resume in production."""
from contextvars import ContextVar
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
from uuid import uuid4

import numpy as np

_active = ContextVar('stage_archive', default=None)
current = _active.get
SOURCE = Path(__file__).resolve().parent
# Keep producer fingerprints separate from the target being benchmarked.
PRODUCERS = {
    'board': (*sorted(p.relative_to(SOURCE).as_posix() for p in (SOURCE/'pcbthermal/gerber').glob('*.py')),
              'pcbthermal/copper.py', 'electrical/topology.py'),
    'electrical': ('electrical/dc.py', 'electrical/multinet.py', 'electrical/coupling.py'),
    'mesh': ('adaptive/quadtree.py', 'adaptive/load_focus.py', 'adaptive/coupled.py',
             'adaptive/net_coarsen.py', 'adaptive/merge_topology.py', 'adaptive/auto_solver.py',
             'signal_integrity/geometry.py', 'signal_integrity/geometry_artwork.py'),
    'assembly': ('adaptive/interfaces.py', 'pcbthermal/raster_topology.py',
                 'adaptive/materials.py', 'adaptive/projection.py'),
    'linear': ('adaptive/assembly.py', 'thermal_ports.py', 'physics_nonlinear.py',
               'engine.py', 'adaptive/boundaries.py', 'nonlinear_step.py'),
}
DEPENDENCIES = {
    'board': (), 'electrical': ('board',), 'mesh': ('board', 'electrical', 'mesh'),
    'assembly': ('board', 'electrical', 'mesh', 'assembly'),
    'steady': tuple(PRODUCERS), 'transient': tuple(PRODUCERS), 'results': (),
}


def fingerprint(path):
    h = sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def producers():
    return {name: fingerprint(SOURCE / name) for group in PRODUCERS.values() for name in group}


def _json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    os.replace(tmp, path)


def digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


class Archive:
    def __init__(self, project, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=False)
        _json(root/'input.json', project)
        self.info = dict(schema=1, input_sha256=fingerprint(root/'input.json'), producers=producers(),
                         stages={}, warnings=[], complete=False)
        self.seen = set()
        self.commit()

    def commit(self):
        _json(self.root/'manifest.json', self.info)

    def save(self, name, fn, estimate=0):
        if name in self.seen:
            return
        self.seen.add(name)
        started = perf_counter()
        try:
            if shutil.disk_usage(self.root).free < estimate + (256 << 20):
                raise OSError('磁盘余量不足')
            files = fn()
            self.info['stages'][name] = dict(files={f: fingerprint(self.root/f) for f in files},
                                             write_s=perf_counter()-started)
        except Exception as exc:
            self.info['warnings'].append(f'{name} 未保存 ({type(exc).__name__})')
        try:
            self.commit()
        except OSError:
            self.info['warnings'].append('无法更新阶段清单')

    def recheck(self, request):
        # A limit-triggered rerun must never attach final results to an earlier
        # mesh/linear system. Keep both immutable input sets.
        try:
            retry = Archive(request, self.root/'recheck')
            self.info['superseded_by'] = 'recheck'
            self.commit()
        except Exception:
            self.info['warnings'].append('复核存档不可用，保留首次网格，跳过复核数据')
            self.seen.update(DEPENDENCIES)
            return
        self.root, self.info, self.seen = retry.root, retry.info, retry.seen

    def electrical(self, circuit, ambient, amps):
        def save():
            from replay_electrical import save_electrical
            save_electrical(self.root, circuit, ambient, amps)
            return ['electrical.npz', 'electrical.json']
        self.save('electrical', save)

    def arrays(self, name, **arrays):
        def save():
            if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
                raise TypeError('object arrays disabled')
            filename = name + '.npz'
            np.savez(self.root/filename, **arrays)
            return [filename]
        self.save(name, save, sum(np.asarray(a).nbytes for a in arrays.values()))

    def mesh(self, t, mesh, widths):
        self.arrays('mesh', labels=t.labels, blocked_x=t.blocked_x, blocked_y=t.blocked_y,
                    pixel=t.pitch, y_origin=t.y_origin, origin=mesh.origin, size=mesh.size,
                    pitch=mesh.pitch, faces=mesh.faces, widths=widths, islands=mesh.residual_multi_island)

    def assembly(self, net):
        def save():
            np.savez(self.root/'assembly.npz', i=net.start, j=net.end, g=net.G, ambient=net.g.ravel(),
                     c=net.C, matrix_hash=matrix_hash(net.K))
            return ['assembly.npz']
        self.save('assembly', save, net.G.size*24+net.C.size*16)

    def linear(self, name, matrix, rhs, initial, solution, border, scale=()):
        if name not in self.seen:
            self.arrays(name, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr,
                        shape=matrix.shape, fmt=matrix.format, b=rhs, x=solution, border=border,
                        x0=initial if initial is not None else np.empty(0), scale=scale)

    def results(self, result, buf, ambient):
        def save():
            from replay_results import save_results
            save_results(self.root, result, field_bytes=buf, ambient_C=ambient)
            return ['results.json'] + (['fields.npz'] if (self.root/'fields.npz').is_file() else [])
        self.save('results', save, 0 if buf is None else len(buf))


def matrix_hash(mat):
    return ':'.join(digest(a) for a in (mat.indptr, mat.indices, mat.data))


def record(project, solve, fields, *, root=None):
    """One recording per explicitly requested solve. No path from the client."""
    if root is None:
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home())/'PCB-Thermal'/'test-runs'
        root = base / (datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid4().hex[:10])
    try:
        archive = Archive(project, root)
    except Exception as exc:
        result = solve()
        result['stage_archive'] = dict(path='', stages=[], warnings=['无法初始化本地存档 ' + type(exc).__name__])
        return result
    token = _active.set(archive)
    try:
        result = solve()
        archive.results(result, fields(), project.get('ambient', 25.))
        archive.info['complete'] = True
        try:
            archive.commit()
        except OSError:
            archive.info['warnings'].append('无法写入完成标记')
        result['stage_archive'] = dict(path=str(archive.root), stages=list(archive.info['stages']),
                                       warnings=archive.info['warnings'])
        return result
    finally:
        _active.reset(token)
