"""Benchmark adapter for the existing raster DC and adaptive FVM solvers.

The same local cutout, stack, contact shapes and heat inputs as the hybrid
case are used. The DC model is restricted to one foil. The thermal model
includes the entire stack and the existing reduced via-well links.
"""
from time import perf_counter

import numpy as np
import shapely as s

from adaptive.assembly import Network
from adaptive.recovery import gradient_operators
from electrical.dc import Circuit
from electrical.topology import Topology
from pcbthermal import fvm
from pcbthermal.copper import pack_coverage
from pcbthermal.model import Dielectric, ImportedCopper, Problem


class _PadTopology(Topology):
    """Accept polygon footprints in board coordinates on the local raster."""
    def contact(self, port, point=False):
        x, y = self.offset
        labels = self.labels[self.layer]
        hit = s.contains_xy(port, x + self.x, y + self.y[:, None]) & (labels > 0)
        nets = np.unique(labels[hit])
        if len(nets) != 1:
            raise ValueError('Raster electrode must touch exactly one connected foil')
        return int(nets[0]), (self.layer, *np.nonzero(hit))


def _problem(case, pitch, layers):
    x0, y0, x1, y1 = case.bounds
    size = np.array([x1-x0, y1-y0])
    problem = Problem.new(*size, len(case.cu), sum(case.gaps) + sum(case.cu)*.001,
                          via_plating=case.plating*1e-6, ambient=25., h_top=10., h_bottom=10., h_side=0.)
    problem.board.copper_thickness = [t * 1e-6 for t in case.cu]
    problem.board.dielectrics = [Dielectric(d * .001) for d in case.gaps]
    # Imported copper rows start at the top. Each pixel samples its centre.
    nx, ny = np.ceil(size / pitch - 1e-10).astype(int)
    x = x0 + pitch * (np.arange(nx) + .5)
    y = y1 - pitch * (np.arange(ny) + .5)
    masks = [dict(index=k, mask=pack_coverage(s.contains_xy(poly, x, y[:, None]), 'binary'))
             for k, poly in layers]
    problem.imported = ImportedCopper(pix_mm=pitch, layers=masks)
    return problem


def _thermal(case, pitch):
    problem = _problem(case, pitch, enumerate(case.copper))
    offset = np.array(case.bounds[:2])
    for x, y, diameter in case.vias:
        problem.add_via(x-offset[0], y-offset[1], diameter)
    # Seed refinement with each footprint's bounding box, then integrate
    # the actual (possibly clipped or drilled) shape against the leaves.
    for k, poly, watts in case.sources:
        problem.add_heater(k+1, watts, rect=np.asarray(poly.bounds) - np.tile(offset, 2))
    net = Network(problem, cell_mm=4*pitch, max_level=2, side_temperature=lambda *_: 25.)
    mesh = net.mesh
    low = offset + mesh.origin * mesh.pitch * 1000
    high = low + mesh.size[:, None] * mesh.pitch * 1000
    leaves = s.box(*low.T, *high.T)
    power = np.zeros_like(net.Q)
    for k, poly, watts in case.sources:
        poly = poly.intersection(case.domain)
        index = np.flatnonzero(s.intersects(poly, leaves))
        area = s.area(s.intersection(poly, leaves[index]))
        if area.sum() <= 0:
            raise ValueError('No thermal leaves under heat source')
        power[k, index] += watts * area / area.sum()
    net.Q = power
    net.rhs = (power + net.fixed).ravel()
    return net


def _sample(net, temperature, points):
    """Use the adaptive solver's linear recovery on each containing leaf."""
    mesh = net.mesh
    lattice = points / mesh.pitch
    span = np.asarray(mesh.shape[::-1])
    if np.any((lattice < -1e-10) | (lattice > span + 1e-10)):
        raise ValueError('Probe outside the local window')
    boundary = np.any((lattice < 1e-10) | (lattice > span - 1e-10), axis=1)
    grid = np.empty(mesh.shape, dtype=int)
    for i, ((x, y), size) in enumerate(zip(mesh.origin, mesh.size)):
        grid[y:y+size, x:x+size] = i
    x, y = np.clip(lattice.astype(int), 0, span-1).T
    indices = grid[y, x]
    result = temperature[:, indices]
    diff = points - mesh.centers[indices]
    for op, delta in zip(gradient_operators(mesh, rows=indices), diff.T):
        result += (op @ temperature.T).T * delta
    result[:, boundary] = net.ambient
    return result


def baseline(case, pitch, current_A, probes, electric_pitch):
    started = perf_counter()
    dc = _problem(case, electric_pitch, [(case.layer, case.foil)])
    cfg = dict(cell_mm=electric_pitch, ports=[case.source, case.sink], current_A=current_A)
    topology = _PadTopology(dc, {}, cfg)
    topology.offset = case.bounds[:2]
    topology.layer = case.layer
    circuit = Circuit(topology, cfg)
    net = _thermal(case, pitch)
    circuit.map_to_heat(net)
    built = perf_counter()
    lu = fvm.lu_factor(net.K)
    theta = np.zeros(net.C.size)
    for iteration in range(1, 51):
        heat, joule = circuit.load(current_A, theta, net.ambient)
        rhs = net.rhs + heat
        # Same deferred correction as Network.solve, reusing the stationary
        # thermal factorization during Picard feedback.
        updated = lu.solve(rhs)
        for _ in range(100):
            residual = rhs - net.divergence(net.correction_flux(updated)) - net.K @ updated
            if np.max(abs(residual)) <= 1e-12:
                break
            updated += .8 * lu.solve(residual)
        else:
            raise RuntimeError('Raster thermal correction did not converge')
        change = np.max(abs(updated - theta))
        theta = updated
        if change < 1.e-7:
            break
    else:
        raise RuntimeError('Raster electrothermal iteration did not converge')
    removed = (net.g.ravel() @ theta) - net.fixed.sum()
    balance = abs(float(removed - net.Q.sum() - joule))
    temp = net.ambient + theta.reshape(net.C.shape)
    solved = perf_counter()
    points = (np.asarray(probes).reshape(-1, 2) - case.bounds[:2]) * .001
    return dict(peak_C=float(temp.max()), drop_V=float(np.sign(current_A)*circuit.drop_mv(current_A)*.001),
                joule_W=joule, thermal_nodes=net.C.size, electric_nodes=circuit.dofs,
                balance_W=balance, build_s=built-started, solve_s=solved-built,
                probes_C=_sample(net, temp, points), iterations=iteration)
