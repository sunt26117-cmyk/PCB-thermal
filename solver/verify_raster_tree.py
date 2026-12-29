"""Ordered mesh equivalence and isolated desktop BLDC tree measurements.

Default: compare the two production paths on synthetic forests.
--capture FILE: prepare a local V24 replay (contains board data).
--replay FILE [--sparse]: time only _build_at_level in a fresh process.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adaptive import quadtree as qt
from pcbthermal import memory


def capture(path):
    from verify_v24_mesh_cost import payload, seed_mask, setup_board

    p, _, rt, _, base, hot = setup_board(payload('full', 'smart', 150., tiny=False))
    assert rt.foil.shape == (4, 4000, 4000)
    with path.open('xb') as stream:
        np.savez_compressed(
            stream, foil=np.packbits(rt.foil, axis=2), edge_seed=seed_mask(p, rt, hot, base),
            raster_seed=rt.topology_seed(base, rt.width, rt.height),
            target=rt.refinement_targets(base, rt.width, rt.height),
            width=p.board.width, height=p.board.height, pixel=rt.pitch*.001, base=base*.001,
            hot=np.array(hot), vias=np.array([(v.x, v.y, v.diameter) for v in p.vias]),
            heater_boxes=np.array([(h.polygon.min(0), h.polygon.max(0)) for h in p.heaters]))
    print('Saved protected mesh inputs', path, flush=True)


def inputs(foil, width, height, pixel, base, hot, heater_boxes, vias, target, raster_seed,
           *, level, extra, halo, quadrants=None, disks=()):
    board = SimpleNamespace(width=width, height=height, layers=len(foil))
    problem = SimpleNamespace(
        board=board, heaters=[SimpleNamespace(polygon=box) for box in heater_boxes],
        vias=[SimpleNamespace(x=x, y=y, diameter=d) for x, y, d in vias])
    return dict(problem=problem, step_base=base, max_level=level, extra_level=extra,
                halo=halo, refine=hot, max_leaves=None, refine_radius=base,
                contact_boxes=(), source=SimpleNamespace(pix=pixel),
                masks={k: mask[::-1] for k, mask in enumerate(foil)},
                rings=(), edge_boxes=None, ring_tree=None, zones=(), boxes_l1=(), boxes_l2=(),
                local_targets=target, raster_seed=raster_seed, via_targets=disks,
                quadrant_targets=quadrants)


def replay(path, sparse):
    with np.load(path, allow_pickle=False) as data:
        args = inputs(np.unpackbits(data['foil'], axis=2).view(bool),
                      *[float(data[k]) for k in ('width', 'height', 'pixel', 'base')],
                      *[data[k] for k in ('hot', 'heater_boxes', 'vias', 'target', 'raster_seed')],
                      level=1, extra=2, halo=2)
    select = patch.object(qt, '_use_raster_pyramid', return_value=False) if sparse else nullcontext()
    with select:
        start = time.perf_counter(), time.process_time()
        mesh = qt._build_at_level(**args)
        wall, cpu = time.perf_counter() - start[0], time.process_time() - start[1]
        peak = memory.peak_rss_bytes()
    assert len(mesh.size) == 848893 and len(mesh.faces) == 1799095
    start = time.process_time()
    qt.validate_mesh_topology(mesh, full_rectangle=True)
    validate = time.process_time() - start
    hashes = {name: hashlib.sha256(getattr(mesh, name).tobytes()).hexdigest()
              for name in ('origin', 'size', 'copper', 'faces')}
    print(json.dumps(dict(sparse=sparse, leaves=len(mesh.size), faces=len(mesh.faces),
                          wall_s=wall, cpu_s=cpu, peak_bytes=peak, sha256=hashes, validation_cpu_s=validate,
                          formal_pass=False), allow_nan=False))


def synthetic(seed):
    rng = np.random.default_rng(seed)
    level, extra, halo = seed % 9, (seed // 9) % 3, 1 + seed % 2
    shapes = ((1, 1), (3, 9), (35, 70), (68, 69), (16, 73), (67, 17))
    ny, nx = shapes[(seed + seed//9) % len(shapes)]
    base = .000125
    sub = 1 << extra
    pixel = base / sub * (1. if seed % 5 else 1.035)
    foil = np.zeros((3, ny*sub, nx*sub), bool)
    foil[0, :, :nx*sub//3] = True
    foil[1, ny*sub//2:, :] = True
    foil[2, :, -1] = True
    hot = np.array([[nx*base/2, ny*base/2]])
    bounds = np.array([[[61.5*base/sub, 2*base], [67*base/sub, 3*base]]])
    vias = [(nx*base*.9, ny*base*.1, base/2)]
    target = rng.choice([0, 1, 2], size=(ny, nx), p=[.97, .02, .01]).astype(np.uint8)
    raster_seed = rng.random((ny, nx)) < .01
    disks = [(base, 2*base, 1.8*base)] if seed % 7 == 0 else ()
    q = None
    if extra == 2 and seed % 3 != 1:
        q = rng.integers(-2, 3, (ny*2, nx*2), dtype=np.int8)
        target[0, 0] = 2
    return inputs(foil, nx*base, ny*base, pixel, base, hot, bounds, vias,
                  target, raster_seed, level=level, extra=extra, halo=halo,
                  quadrants=q, disks=disks)


def check_half_edges():
    # Sparse enough to require the half-edge validator. Include both
    # hanging directions, equal faces and an additional root to the right.
    cells = [(0, 0, 8), (8, 0, 8), (16, 0, 8), (0, 8, 8), (16, 8, 8),
             (8, 8, 4), (12, 8, 4), (8, 12, 4), (12, 12, 4)]
    a = np.asarray(cells, np.intp)
    faces = np.asarray(list(qt._neighbors(cells, 8)), np.intp)

    def check(table, leaves=a):
        grid = SimpleNamespace(origin=leaves[:, :2], size=leaves[:, 2], faces=table,
                               root_size=8, shape=(16, 24), face_aperture=None)
        return qt.validate_mesh_topology(grid, full_rectangle=True)

    with patch.object(qt, '_adjacent_faces_independent', side_effect=AssertionError), \
            patch.object(qt, '_validate_rectangular_faces', side_effect=AssertionError):
        assert check(faces[::-1])
        for index in range(len(faces)):
            for bad in (np.delete(faces, index, 0), np.vstack((faces, faces[index]))):
                with np.testing.assert_raises(ValueError):
                    check(bad)
        for row in ((0, 2, 0), (0, 3, 0), (2, 1, 0), (2, 2, 1), (-1, 1, 0), (1, 9, 1)):
            wrong = faces.copy()
            wrong[0] = row
            with np.testing.assert_raises(ValueError):
                check(wrong)
        # Replace one hanging half by the other. Counts alone cannot detect it.
        wrong = faces.copy()
        wrong[(faces[:, 0] == 3) & (faces[:, 1] == 5), 1] = 7
        with np.testing.assert_raises(ValueError):
            check(wrong)
        for duplicate in ((8, 8), (16, 8)):
            overlap = a.copy()
            overlap[-1, :2] = duplicate
            with np.testing.assert_raises(ValueError):
                check(faces, overlap)
        with np.testing.assert_raises(ValueError):
            check(np.vstack((faces, np.tile(faces[0], (256, 1)))))
    print('Independent half-edge check rejected missing, duplicate, overlapping and misaligned faces')


def verify():
    check_half_edges()
    for seed in range(54):
        args = synthetic(seed)
        with patch.object(qt, '_use_raster_pyramid', return_value=False):
            ref = qt._build_at_level(**args)
        with patch.object(qt, '_balance', side_effect=AssertionError('Unexpected sparse fallback')):
            tree = qt._build_at_level(**args)
        for field in ('shape', 'pitch', 'origin', 'size', 'faces', 'copper', 'base_size', 'root_size'):
            np.testing.assert_array_equal(getattr(tree, field), getattr(ref, field),
                                          err_msg=f'seed {seed}, {field}')
        qt.validate_mesh_topology(tree, full_rectangle=True)
        qt._validate_half_edges(tree.shape, tree.origin, tree.size, tree.faces)
        if len(tree.size) > 1 and np.prod(tree.shape) <= 128*(len(tree.size) - 1):
            args['max_leaves'] = len(tree.size) - 1
            messages = []
            for pyramid in (False, True):
                with patch.object(qt, '_use_raster_pyramid', return_value=pyramid):
                    try:
                        qt._build_at_level(**args)
                    except ValueError as exc:
                        messages.append(str(exc))
            assert len(messages) == 2 and messages[0] == messages[1] and '内存预算' in messages[0]
    assert not qt._use_raster_pyramid(4000, 4000, 5000)
    assert not qt._use_raster_pyramid(4097, 4096, None)
    print('54 ordered forests, material inheritance, complete faces and budget checks passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--capture', type=Path)
    mode.add_argument('--replay', type=Path)
    parser.add_argument('--sparse', action='store_true')
    opt = parser.parse_args()
    if opt.capture:
        capture(opt.capture)
    elif opt.replay:
        replay(opt.replay, opt.sparse)
    else:
        verify()
