"""Run python3 -B solver/verify_source_overlap.py for unaligned source-edge meshes."""
import numpy as np

from adaptive import quadtree
from adaptive.coupled import CoupledNetwork
from verify_stage2a_topology import _raw_problem


def problem(raw, width, height, heater=True):
    # Fixtures use bottom-up rows and integer micrometres. Imports start at the top.
    p = _raw_problem(raw[0, ::-1], pix_mm=.1, layers=raw[:, ::-1])
    p.board.width, p.board.height = width*1e-6, height*1e-6
    if heater:
        p.add_heater(1, .01, rect=(.3, .3, .6, .6), name='Q')
    return p


def build(p, detail=True, budget=None):
    m = quadtree.build(p, .25, max_level=0, halo=2, max_extra_level=2,
                       allow_coarse_raster=True, source_edge_detail=detail, max_leaves=budget)
    quadtree.validate_mesh_topology(m, full_rectangle=True)
    if detail:
        assert m.source_edge_mask is None
    return m


def overlaps(length, pixels, offset=0):
    # Scale by the number of base cells to make both grids exact integers.
    n = (length+249)//250
    a = np.arange(n+1)[:, None]*length
    b = (np.arange(pixels+1)*100+offset)*n
    return np.maximum(0, np.minimum(a[1:], b[1:])-np.maximum(a[:-1], b[:-1]))


def check(width, height):
    raw = np.zeros((2, 15, 15), np.uint8)
    raw[0, :, 2] = 255
    raw[1, 7, 7] = 255
    raw[1, 10:, 10:] = 255
    raw[1, 10, 10] = 16  # a gray corner, ineligible for the registered 4:1 correction
    if height < 1500:
        raw[0, 0, 14] = raw[0, 5, 4] = 255  # clipped pixel and a second island requiring level 2
    dx = overlaps(width, 15)
    dy = overlaps(height, 15, height-1500)
    fraction = (dy @ (raw >= 128) @ dx.T)/(width*height)
    mixed = ((fraction > 0) & (fraction < 1)).any(axis=0)
    p = problem(raw, width, height)
    old, m = build(p, False), build(p)
    rt = m.raster_topology
    np.testing.assert_allclose(rt.y_origin, (height-1500)*.001, atol=1e-14)
    targets = rt.refinement_targets(.25, rt.width, rt.height)
    if height == 1500:
        # Centres on the upper edges fall in the next half-open bin. The
        # intersected strip and corner in the previous bin are still real.
        assert fraction[0, 0, 0] == .20 and fraction[1, 2, 2] == .04
        assert targets[0, 0] == targets[2, 2] == 0
    info = m.source_edge_detail
    assert info['active'] and info['method'] == 'overlap', info
    assert info['mixed_cells'] == mixed.sum() <= info['selected_cells'] <= mixed.size, info
    mandatory = targets == 2
    assert mandatory.sum() == int(height < 1500) and np.all(mixed[mandatory])
    assert info['promoted_cells'] == info['selected_cells']-mandatory.sum()
    pitch = np.array([width/len(dx), height/len(dy)])*.001/4
    np.testing.assert_allclose(info['pitch_mm'], pitch, rtol=1e-13, atol=0.)
    np.testing.assert_allclose(info['step_mm'], pitch.max(), rtol=1e-13, atol=0.)
    np.testing.assert_allclose(m.pitch, pitch*.001, rtol=1e-13, atol=0.)
    assert m.extra_level == 2 and len(m.size) > len(old.size)
    leaves = np.zeros_like(mixed, dtype=int)
    x, y = m.origin[m.size == 1].T//4
    np.add.at(leaves, (y, x), 1)
    assert np.all(leaves[mixed] == 16)
    assert np.count_nonzero(leaves == 16) == info['selected_cells']
    net = CoupledNetwork(p, m, False, m.shape)
    assert not net.links.gray_corners
    area = (dy @ raw @ dx.T).sum((1, 2))*1e-12/(255*len(dx)*len(dy))
    np.testing.assert_allclose(net.metal_area.sum(1), area, rtol=1e-12, atol=0.)
    original = CoupledNetwork(p, old, False, old.shape)
    np.testing.assert_allclose(net.C.sum(1), original.C.sum(1), rtol=1e-12, atol=0.)
    retry = build(p, budget=len(old.size))
    assert not retry.source_edge_detail['active'] and retry.source_edge_detail['reason']
    for field in ('origin', 'pitch', 'size', 'faces', 'copper'):
        np.testing.assert_array_equal(getattr(retry, field), getattr(old, field))
    restored = CoupledNetwork(p, retry, False, retry.shape)
    assert (original.K-restored.K).nnz == 0
    np.testing.assert_array_equal(original.C, restored.C)


def check_scope():
    raw = np.zeros((2, 15, 50), np.uint8)
    for fill in (0, 255):
        raw[1] = fill  # uniform planes of different materials are not a mixed cell
        assert not build(problem(raw, 5000, 1500)).source_edge_detail['active']
    raw[0, :, 5:] = 255  # touching only at an exact 0.5 mm boundary has zero area
    assert not build(problem(raw, 5000, 1500)).source_edge_detail['active']
    raw[0] = 0
    raw[0, :, 2] = raw[0, :, 42] = 255
    assert not build(problem(raw, 5000, 1500, heater=False)).source_edge_detail['active']
    m = build(problem(raw, 5000, 1500))
    assert m.source_edge_detail['active']
    assert np.any(m.size == 1) and np.all(m.centers[m.size == 1, 0] < .003)


if __name__ == '__main__':
    check(1500, 1500)
    check(1450, 1470)
    check_scope()
    print('PASS source overlap, 20% strip, 4% corner, clipped layers, 2:1 balance, capacity and budget retry')
