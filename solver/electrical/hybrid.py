"""Two-terminal DC sheet on a local, contact-conforming P1/Q1 mesh.

Coordinates are in mm. The squared gradient and area units cancel, so
conductivity times foil thickness in SI gives the sheet conductance in S.
"""
from dataclasses import dataclass

import numpy as np
import shapely

from adaptive.hybrid_fem import operators
from adaptive.hybrid_mesh import build_mesh, triangulated
from pcbthermal import fvm, memory
from .topology import require


@dataclass(frozen=True)
class SheetSolution:
    voltage_V: np.ndarray
    power_W: np.ndarray
    drop_V: float
    resistance_ohm: float
    kcl_error_A: float
    power_error_W: float


def _select_island(copper, contacts):
    """Ignore floating islands. Neither a point nor a line is a pad footprint."""
    for geom in (copper, *contacts):
        require(isinstance(geom, (shapely.Polygon, shapely.MultiPolygon))
                and geom.is_valid and geom.area > 0, 'Expected valid copper and contact polygons')
    parts = shapely.get_parts(copper)
    islands = []
    for pad in contacts:
        hits = np.flatnonzero(shapely.relate_pattern(parts, pad, 'T********'))
        require(len(hits), 'Contact has no area on copper')
        require(len(hits) == 1, 'Contact spans multiple copper islands')
        islands.append(hits[0])
    require(islands[0] == islands[1], 'Source and sink are disconnected')
    return parts[islands[0]]


class ElectricSheet:
    def __init__(self, mesh, contacts, domain, sheet, alpha, reference_C, backend=None):
        self.backend, self._factor = backend, None
        self.mesh = mesh
        self.op = op = operators(mesh)
        self.sheet = sheet
        self.alpha = alpha
        self.reference_C = reference_C

        # Select entire contact elements, including their boundary nodes.
        # Testing only nodal positions could tie an unrelated tangent edge.
        x, y = (op.mean @ mesh.xy).T
        terminals = []
        for pad in contacts:
            inside = shapely.contains_xy(pad, x, y)
            area = domain.intersection(pad).area
            require(inside.any() and np.isclose(op.areas[inside].sum(), area, rtol=1e-7, atol=1e-12),
                    'Mesh does not resolve contact area')
            terminals.append(np.unique(op.mean[inside].indices))
        self.source, self.sink = terminals
        require(not np.intersect1d(self.source, self.sink).size, 'Contacts overlap or touch')
        self.free = np.ones(len(mesh.xy), dtype=bool)
        self.free[self.source] = self.free[self.sink] = False
        # Same planar direct-solve budget as signal_integrity.ground.
        dofs = int(self.free.sum())
        if backend is None:
            require(dofs <= 225_000 and dofs * 9600 < memory.limit_bytes(),
                    'Local DC solve exceeds budget, increase pitch or shrink the window')
        else:
            backend.check_assembly(dofs)

    def solve(self, current_A, temperature_C):
        """Prescribe signed total current. Temperature is scalar or one value per element."""
        current = float(current_A)
        require(np.isfinite(current), 'Current must be finite')
        temp = np.asarray(temperature_C, dtype=float)
        require(temp.ndim == 0 or temp.shape == self.op.areas.shape, 'Expected temperature per element')
        factor = 1 + self.alpha * (temp - self.reference_C)
        require(np.all(np.isfinite(factor) & (factor > 0)), 'Invalid copper resistivity at temperature')
        sheet = self.sheet / factor
        matrix = self.op.stiffness(sheet)

        # Solve once at 1 V, then use the grounded terminal reaction to scale
        # the field. This also defines resistance at zero applied current.
        v = np.zeros(len(self.mesh.xy))
        v[self.source] = 1.
        free = self.free
        if free.any():
            rows = matrix[free]
            operator = rows[:, free]
            if self.backend is None:
                factor = fvm.lu_factor(operator)
            else:
                self._factor = self.backend.factor(operator, kind='electric', reuse=self._factor)
                factor = self._factor
            v[free] = factor.solve(-(rows @ v))
        amps = matrix @ v
        conductance = -float(amps[self.sink].sum())
        require(np.isfinite(conductance) and conductance > 0, 'No conducting path between contacts')
        imbalance = max(abs(float(amps[self.source].sum()) - conductance),
                        np.max(np.abs(amps[free]), initial=0.))
        require(imbalance <= 1e-7 * conductance, 'Sheet current balance failed')
        loss = self.op.energy(v, sheet)
        error = abs(float(loss.sum()) - conductance)
        require(error <= 1e-7 * conductance and np.all(loss >= 0), 'Sheet power balance failed')
        drop = current / conductance
        return SheetSolution(v * drop, loss * drop**2, drop, 1. / conductance,
                             float(imbalance * abs(drop)), error * drop**2)


def build_electric(copper, pitch, source, sink, *, thickness_um=35., rho=1.724e-8,
                   alpha=0.00393, reference_C=20., origin=None, triangulate=False, levels=None, backend=None):
    """Mesh one connected copper island with two ideal area electrodes.

    Copper and electrodes are planar polygons in mm. Other boundaries
    (including cut edges and holes) are insulating. rho is in ohm metres.
    Set triangulate=True for the all-P1 comparison on the same nodes.
    """
    require(np.isfinite(thickness_um) and thickness_um > 0, 'Invalid foil thickness')
    require(np.isfinite(rho) and rho > 0, 'Invalid resistivity')
    require(np.isfinite(alpha) and alpha >= 0 and np.isfinite(reference_C),
            'Invalid copper temperature coefficient or reference')
    contacts = source, sink
    domain = _select_island(copper, contacts)
    mesh = build_mesh(domain, pitch, interfaces=contacts, origin=origin, levels=levels)
    if triangulate:
        mesh = triangulated(mesh)
    return ElectricSheet(mesh, contacts, domain, thickness_um * 1e-6 / rho, alpha, reference_C, backend)
