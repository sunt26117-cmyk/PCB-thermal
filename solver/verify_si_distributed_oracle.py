"""Small analytic oracles for distributed PEEC. Requires pinned GroundTruth.

Only the synthetic test fixtures below use ideal external R/L branches. No PCB
data or earlier PEEC solution is used to set expected impedances or currents.
"""
import math

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import dblquad
import shapely as s

from signal_integrity import peec, peec_distributed, peec_model, peec_pair


ER = 4.
EPS0 = 8.8541878128e-12  # F/m
PAD = s.box(.5, .5, 1.5, 1.5)  # 1 mm²


def capacitance(area_mm2, gap_mm, er=ER):
    return EPS0*er*area_mm2*1e-6/(gap_mm*1e-3)


def plates(p, shapes, gaps, branches=(), pitch=1., er=ER):
    """One independent polygon set per layer. The gap excludes foil."""
    names = 'PGN'[:len(shapes)]
    nets = {name: [shape if i == k else s.Polygon() for i in range(len(shapes))]
            for k, (name, shape) in enumerate(zip(names, shapes, strict=True))}
    layers = []
    for k, name in enumerate(names):
        geom = {n: polygons[k] for n, polygons in nets.items()}
        grid = p.build_grid(geom, (0., 0., 4., 3.), pitch, sub=5)
        z = -1e-3*(sum(gaps[:k])+.035*k)
        layers.append(p.PlaneLayer(name, z, grid, 35e-6))
    dc = p.PlaneStack(layers, list(branches))
    ac, info = peec_distributed.assemble(p, dc, {'nets': nets}, list(gaps), er)
    assert dc.ncap == 0 and ac.ncap > 0
    assert_allclose(info['total_pF'], 1e12*ac.cap[:, 4].sum(), rtol=1e-9)
    assert np.all(ac.cap[:, 4] > 0) and not ac.cap[:, 5].any()
    return dc, ac, info


def geometry(p):
    # Off-centre overlap with a notch. At pitch 1 the boundaries lie on cell
    # edges. At pitch 1/2, 1/4, 1/8 they pass through the centres. The pinned
    # sub=5 raster omits the five convex quarter-cells. The missing fraction
    # must be reported, with a fourfold error reduction for each halving.
    a = s.box(.5, .5, 3.5, 2.5)
    b = s.box(1.5, .5, 3.5, 2.5) - s.box(1.5, 1.5, 2.5, 2.5)
    for pitch in (1., .5, .25, .125):
        _, ac, info = plates(p, [a, b], [.19], pitch=pitch)
        area = 3. if pitch == 1. else 3.-5*(pitch/2)**2
        expected = capacitance(area, .19)
        assert_allclose([info['overlap_mm2'], info['mapped_mm2']], [3., area], atol=1e-12, rtol=0.)
        assert_allclose(ac.cap[:, 4].sum(), expected, rtol=1e-8, atol=0.)
        if pitch < .5:
            continue
        # Branch orientation and the nodal C Laplacian, including its nullspace.
        incidence = ac.A[ac.ns:ac.ns+ac.ncap].toarray()
        nodal = incidence.T @ (ac.cap[:, 4, None]*incidence)
        assert_allclose(nodal, nodal.T, atol=1e-26)
        assert_allclose(nodal.sum(axis=1), 0., atol=1e-26)
        assert np.linalg.eigvalsh(nodal)[0] >= -1e-13*expected
        assert_allclose(incidence @ (ac.cond_label == ac.cond_label[0]), 1.)
        assert ac.ncap >= 3
    # The same central node is occupied on both grids. Neither min(fill)
    # nor a product of fill ratios gives the overlap of these two rectangles.
    a = s.box(.5, .5, 1.1, 1.5)
    b = s.box(.9, .5, 1.5, 1.5)
    _, ac, _ = plates(p, [a, b], [.2], er=2.5)
    assert_allclose(ac.cap[:, 4].sum(), capacitance(.2, .2, 2.5), rtol=1e-8, atol=0.)
    with np.testing.assert_raises(ValueError):
        plates(p, [s.box(.5, .5, .95, 1.5), s.box(1.05, .5, 1.5, 1.5)], [.2])
    print('PASS partial overlap, same-cell gap, notch area at four pitches and nodal C conservation/PSD')


def response(stack, f, injection):
    j = np.asarray(injection, float)
    i, v, *_ = stack.solve(f, np.zeros(stack.nb), j, tol=1e-10)
    # Include the solver's eliminated equation at the potential reference.
    assert_allclose(stack.A.T @ i, j, atol=1e-9, rtol=0.)
    return i, v


def floating(p):
    # Middle electrode has no galvanic connection. It is a voltage divider,
    # with equal series charge, not an implicit ground or a third parallel C.
    gaps = [.08, .23]
    _, ac, _ = plates(p, [PAD]*3, gaps)
    assert ac.ncap == 2 and ac.ns == 0
    assert len(set(ac.cond_label)) == 3 and len(set(ac.full_label)) == 1
    for f in (20e6, 175e6, 500e6):
        i, v = response(ac, f, [1, 0, -1])
        expected = 1/(2j*math.pi*f*capacitance(1., sum(gaps)))
        assert_allclose(i, [1., 1.], atol=1e-10)
        assert_allclose(v[0]-v[2], expected, rtol=1e-8)
        assert_allclose((v[1]-v[2])/(v[0]-v[2]), gaps[1]/sum(gaps), rtol=1e-9)
    print('PASS floating electrode, shielding, series charge and potential difference')


def split_current(p):
    # Two pads per rail. The exact equal series impedances Z are bridged at
    # both ends by real local plate areas, giving Zloop = 2Z/(1+jwCZ).
    pads = PAD | s.box(2.5, .5, 3.5, 1.5)
    a, b, c, d = (0, 1, 1), (0, 3, 1), (1, 3, 1), (1, 1, 1)
    gap = .03
    cap = capacitance(1., gap)
    resistance = 30.
    for inductance in (0., 1/((2*math.pi*175e6)**2*cap)):
        def z(f):
            return resistance + 2j*math.pi*f*inductance

        branches = [p.Branch(a, b, z), p.Branch(c, d, z)]
        dc, ac, _ = plates(p, [pads]*2, [gap], branches)
        assert ac.ncap == 2 and ac.ns == 0
        for f in (0., 115e6, 175e6, 500e6):
            stack = ac if f else dc
            # Order entries as in the actual adapter, return contacts first.
            drive = p.RouteExcitation(stack, [], injections=[(c, 1.), (d, -1.), (a, 1.), (b, -1.)])
            sol = drive.solve(f)
            conductor = 1/(1+2j*math.pi*f*cap*z(f))
            displacement = 1-conductor
            assert_allclose(sol.Z_loop, 2*z(f)*conductor, rtol=1e-8)
            assert_allclose(sol.I_branch, conductor, rtol=1e-8)
            assert_allclose(sol.Z_loop.real, 2*resistance*abs(conductor)**2, rtol=1e-8)
            if f:
                assert_allclose(sol.I_cap, [displacement, -displacement], rtol=1e-8)
                masks = [layer.grid.label == 1 for layer in stack.layers]
                strips = [(m[:-1] & m[1:], m[:, :-1] & m[:, 1:]) for m in masks]
                cut = peec._cut(drive, sol, masks, strips, [{}, {}])
                signed = complex(cut['displacement_real_A'], cut['displacement_imag_A'])
                assert_allclose(signed, displacement, rtol=1e-8)
                assert cut['error_A'] < 1e-9
    print('PASS DC, RC, resonant RLC, Joule loss and signed conduction + displacement cut')


def copper(p):
    # Two facing 1 mm square strips between four nodes, no external branches.
    # Independent Neumann integral over two unit squares. Taking the difference
    # of positions gives a triangular density per axis; use polar coordinates
    # in one octant to cancel the singularity of the self term. The prefactor
    # is 8 * mu0/(4*pi) * 1 mm. q is the separation divided by the pitch.
    def partial(q):
        def kernel(r, angle):
            return (1-r*math.cos(angle))*(1-r*math.sin(angle))*r/math.hypot(r, q)

        integral, _ = dblquad(kernel, 0., math.pi/4, 0., lambda a: 1/math.cos(a),
                              epsabs=1e-12, epsrel=1e-12)
        return 8e-10*integral

    foil = s.box(.5, .5, 1.5, 2.5)
    gap = .2
    dc, ac, _ = plates(p, [foil]*2, [gap])
    assert ac.ns == 2 and ac.ncap == 2 and ac.nbr == 0
    inductance = partial(0.) - partial(gap)
    sigma = 58e6
    a, b, c, d = (0, 1, 1), (0, 1, 2), (1, 1, 2), (1, 1, 1)
    for f in (0., 20e6, 175e6, 500e6):
        stack = ac if f else dc
        jw = 2j*math.pi*f
        gamma = np.sqrt(jw*4*math.pi*1e-7*sigma)
        sheet = (gamma/np.tanh(gamma*35e-6) if f else 1/35e-6)/sigma
        z = sheet + jw*inductance
        current = 1/(1+jw*capacitance(1., gap)*z)
        masks = [layer.grid.label == 1 for layer in stack.layers]
        strips = [(m[:-1] & m[1:], m[:, :-1] & m[:, 1:]) for m in masks]
        for start, end, ref_end, ref_start in ((a, b, c, d), (b, a, d, c)):
            drive = p.RouteExcitation(stack, [], injections=[
                (ref_end, 1.), (ref_start, -1.), (start, 1.), (end, -1.)])
            sol = drive.solve(f)
            assert_allclose(sol.Z_loop, 2*z*current, rtol=1e-8)
            layers = [{}, {}]
            cut = peec._cut(drive, sol, masks, strips, layers)
            assert cut['axis'] == 'y' and cut['error_A'] < 1e-9
            assert_allclose(complex(layers[1]['cut_real_A'], layers[1]['cut_imag_A']), current, atol=1e-10, rtol=0.)
            if f:
                signed = complex(cut['displacement_real_A'], cut['displacement_imag_A'])
                assert_allclose(signed, 1-current, rtol=1e-8)
    print('PASS copper slab, independent partial-inductance quadrature and both y-cut directions')


def mixed(p):
    # P and N each see R||C to the middle reference, plus a bridge of
    # conductance g. Invert this nodal circuit in closed form, then excite
    # 1 V differential (+.5, -.5) and 1 V common (+1, +1) analytically.
    r, bridge, load = 1000., 400., 600.
    a, b, c = (0, 1, 1), (1, 1, 1), (2, 1, 1)
    branches = [p.Branch(a, b, lambda f: r), p.Branch(c, b, lambda f: r),
                p.Branch(a, c, lambda f: bridge)]
    term = dict(rs_p=0., rs_n=0., rl_p=load, rl_n=load, rd='open')
    for gaps in ([.1, .1], [.1, .2]):
        _, ac, _ = plates(p, [PAD]*3, gaps, branches)
        f = 115e6
        z = np.empty((2, 2), complex)
        for column, injection in enumerate(([1, -1, 0], [0, -1, 1])):
            i, v = response(ac, f, injection)
            z[:, column] = v[[0, 2]] - v[1]
            loss = np.dot(abs(i[-3:])**2, [r, r, bridge])
            assert_allclose(z[column, column].real, loss, rtol=1e-9)
        u, v = [1/r + 2j*math.pi*f*capacitance(1., gap) for gap in gaps]
        g = 1/bridge
        det = u*v + g*(u+v)
        assert_allclose(z, np.array([[v+g, g], [g, u+g]])/det, rtol=1e-8)
        report = peec_pair.loaded(z, term)
        assert report['reciprocity_ohm'] < 1e-8 and report['min_loss_ohm'] > 0
        mixed_h = np.array(report['h_mixed'])
        u, v = u+1/load, v+1/load
        scale = 1/(load*(u*v+g*(u+v)))
        expected = [[1-scale*(u+v)/2, scale*(u-v)],
                    [scale*(u-v)/4, 1-scale*(u+v+4*g)/2]]
        assert_allclose(mixed_h[:, :, 0]+1j*mixed_h[:, :, 1], expected, atol=1e-10, rtol=1e-8)
    print('PASS reciprocal passive two-port and analytic symmetric/asymmetric mixed voltage transfer')


if __name__ == '__main__':
    backend = peec_model.backend()
    geometry(backend)
    floating(backend)
    split_current(backend)
    copper(backend)
    mixed(backend)
