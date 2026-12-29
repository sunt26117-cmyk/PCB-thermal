"""Offline V24 steady discretization study. Keep the original regression separate.

--self-test                         small generated Gerbers, no BLDC solves
--suite thermal --report T.json     Q1..Q6 only, 0.5 -> 0.25 mm, 25 um artwork
--suite pilot --report P.json       VIN alone, 1 -> 0.5 mm, 50 um artwork, 15 K
--suite full --report F.json --limit-C <engineering limit>
                                    Q1..Q6 + VIN, 0.5 -> 0.25 mm, split rasters
--suite full --preflight --report B.json
                                    fine reference guards and topology, no solve

--suite full --reference-solver cg --limit-C 150 --max-A 100 --report B.json
                                    uniform reference without LU, unchanged V24 gates
--suite full --rated-only --reference-solver cg --report rated.json
                                    10 A on both uniform grids, diagnostics only
--references-only                   compare only 0.5 and 0.25 mm grids, no certification
--topology-only                     check VIN and estimate minimum smart mesh size

Only full can certify the numerical comparison. Without an explicit joint limit
it runs the temperature comparison and reports ampacity as unverified. The
50 um DC raster is fixed across all electrical solves. The 25 um raster is
only for heat and connectivity auditing, never a 64-million-pixel DC circuit.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

import engine
import intake
from adaptive.recovery import display_field
from electrical.coupling import _run_electrical_impl
from pcbthermal import copper, fvm, memory
from pcbthermal.raster_topology import RasterTopology
from verify_stage4_v24 import BOARD, MOS, budget_refusal, ports
from verify_submodel import _base_payload
from verify_v24_spatial import spatial_metrics

BOARD_SHA = 'cc2ffb404d876df493a10e06c10501db216d11221bfc951b9cc5c7ebd105cb8d'
DC_MM = .05
TOL_A = .01
GATES = dict(maximum_K=1., native_peak_K=1., current_worst_relative=.02,
             capacity_relative=1.e-10, projection_W=1.e-12, balance_W=1.e-6, current_width_A=TOL_A)


class Unverified(Exception):
    """No valid comparison is available for this input or execution path."""


def require(ok, message):
    if not ok:
        raise Unverified(message)


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def check_room(stage, extra):
    ok, info = memory.check_desktop_budget(stage, memory.process_rss_bytes() + extra)
    if not ok:
        raise memory.MemoryGuardError(f'{stage}: {info}')
    return info


def check_connectivity(circuit, thermal):
    """Match corrected four-neighbour foil islands touching VIN before drilling.

    Do not compare numeric label IDs between grids. A split or merge, including
    a link to copper outside VIN, invalidates the comparison. Check plated rim
    contacts on the same physical layers separately after matching the islands.
    """
    from scipy.ndimage import binary_dilation
    dc = circuit.topology
    original = dc.raster_topology
    scale = round(dc.pitch / thermal.pitch)
    require(scale in (1, 2) and math.isclose(dc.pitch, scale*thermal.pitch)
            and (thermal.layers, thermal.ny, thermal.nx) == (dc.layers, dc.ny*scale, dc.nx*scale)
            and abs(original.y_origin-thermal.y_origin) < 1e-9, 'Raster registration mismatch')
    if thermal is original:
        return dict(scale=1, selected_vias=len(circuit.selected))
    matched = {}
    for k, (a, b) in enumerate(zip(original.labels, thermal.labels, strict=True)):
        vin = np.unique(a[circuit.mask[k]])
        if not vin.size:
            continue
        require(vin.min() > 0, 'VIN outside corrected foil')
        # Scan one row band at a time, bounding memory independently of board area.
        stride = int(b.max())+1
        pairs = set()
        for start in range(0, len(a), 64):
            band = a[start:start+64]
            for y in range(scale):
                for x in range(scale):
                    sub = b[start*scale+y:(start+len(band))*scale:scale, x::scale]
                    common = (band > 0) & (sub > 0)
                    keys = band[common].astype(np.int64)*stride + sub[common]
                    pairs.update(np.unique(keys).tolist())
        forward, reverse = {}, {}
        for key in pairs:
            left, right = divmod(key, stride)
            forward.setdefault(left, set()).add(right)
            reverse.setdefault(right, set()).add(left)
        for label in vin:
            targets = forward.get(label, set())
            require(len(targets) == 1, f'L{k+1} VIN island split or missing at thermal resolution')
            target, = targets
            require(reverse[target] == {label}, f'L{k+1} VIN thermal island bridges distinct DC islands')
            matched[int(label)] = target
        active = np.isin(b, list(matched.values()))
        require(not np.any(binary_dilation(active) & thermal.unresolved_mask[k]),
                f'L{k+1} unresolved thermal copper at VIN')
    for p in circuit.cfg['ports']:
        k, iy, ix = dc.contact(p)[1]
        expected = {matched[int(i)] for i in np.unique(original.labels[k, iy, ix])}
        sx = thermal._span(thermal.x, p['x_mm'], p['w_mm'])
        sy = thermal._span(thermal.y, p['y_mm'], p['h_mm'])
        actual = set(np.unique(thermal.labels[k, sy, sx])) - {0}
        require(expected == actual, f"{p['name']} contact changed across rasters")
    for i, (v, rim) in enumerate(zip(dc.problem.vias, dc.rims, strict=True)):
        x, y, diameter = v.x*1000, v.y*1000, v.diameter*1000
        sx = thermal._span(thermal.x, x, diameter+4*thermal.pitch)
        sy = thermal._span(thermal.y, y, diameter+4*thermal.pitch)
        disk = ((thermal.x[sx][None, :]-x)**2 + (thermal.y[sy][:, None]-y)**2 <= (diameter/2)**2)
        fine_rim = thermal.labels[:, sy, sx][:, binary_dilation(disk) & ~disk]
        old = original.labels[:, rim[0], rim[1]]
        expected = {matched[int(j)] for j in np.unique(old) if j in matched}
        actual = set(np.unique(fine_rim)) - {0}
        if expected or actual.intersection(matched.values()):
            require(i in circuit.selected and expected == actual, f'PTH {i} VIN rim connectivity changed')
    return dict(scale=scale, selected_vias=len(circuit.selected), matched_islands=len(matched))


def payload(suite, kind, limit, tiny=False):
    if tiny:
        from verify_submodel import _gerber_rect, _make_outline_gerber, _wrap_gerber, _make_excellon
        d = _base_payload(8, 4, cu=[35]*2, thick=.35, h_top=200, h_bottom=200)
        strip = _wrap_gerber([_gerber_rect(.5, 1, 7.5, 3)])
        d.update(files=[dict(name=name, text=strip) for name in ('top.gtl', 'bottom.gbl')],
                 edge=dict(name='edge.gko', text=_make_outline_gerber([(0, 0), (8, 0), (8, 4), (0, 4)])),
                 drill=dict(name='drill.drl', text=_make_excellon([(2., 2.), (6., 2.)])), pth=True)
        terminals = [dict(layer=1, name=name, x_mm=x, y_mm=2., w_mm=.4, h_mm=.8)
                     for name, x in [('VIN_A', 1.), ('VIN_B', 7.)]]
        centres = [(i+1.5, 2.) for i in range(6)]
    else:
        raw = BOARD.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == BOARD_SHA, 'BLDC fixture has changed')
        d = _base_payload(100, 100, cu=[35]*4)
        d.update(intake.archive(raw))
        terminals = ports('VIN')
        centres = [(d['parts'][name]['x'], d['parts'][name]['y']) for name in MOS]
    pilot = suite == 'pilot'
    pitch = .5 if pilot else .25
    raster = .05 if pilot else .025
    d.update(rasterMM=raster, runMode='steady', mode='load', cell=2., fields=False)
    for name, (x, y) in zip(MOS, centres, strict=True):
        if not pilot:
            footprint = [.5, .5, .002] if tiny else [4.5, 4., 1.]
            d['sources'].append([name, 1, x, y, *footprint])
        d['probes'].append(['P_'+name, 1, x, y, 1., 1.])
    cell = pitch*2 if kind == 'coarse' else pitch
    if suite == 'thermal':
        d.update(cell=cell, fields=True)
        return d
    goal = 40. if pilot else limit
    d['nonlinear'] = dict(enabled=True, tLimitC=goal if goal is not None else 175.,
                          tolT=1e-6, tolP=1e-8, maxIter=100, relax=.8)
    d['electrical'] = dict(enabled=True, action='ampacity' if goal is not None else 'coupled',
                           thermal_mode='smart' if kind == 'smart' else 'full_fine',
                           fine_cell_mm=cell, pixel_mm=DC_MM, cell_mm=1., ports=terminals,
                           current_A=10., alpha_per_K=.00393, reference_C=20., maps=False,
                           transient_backend='cpu', diagnostics=False,
                           adaptive_mesh=dict(max_level=1, max_extra_level=2, solver='cg'),
                           search=dict(max_A=40., max_trials=32, tolerance_A=TOL_A))
    if pilot:
        d['electrical']['rise_limit_K'] = 15.
    return d


def inspect_grid(ctx, d, out, smart):
    net = ctx['net']
    b = net.problem.board
    src = copper.CopperSource.of(net.problem)
    pitch = src.pix*1000
    require(math.isclose(pitch, d['rasterMM']), 'Effective thermal raster changed')
    require(len(src.layers) == b.layers and not b.mesh_rings, 'Expected rectangular full-board fixture')
    if d['width'] == 100:
        require(b.layers == 4 and len(net.problem.vias) == 307 and d['pth'], 'Wrong BLDC layers or PTHs')
    require(np.allclose([b.width*1e3, b.height*1e3], [d['width'], d['height']], atol=1e-8, rtol=0),
            'Board size changed')
    q = ctx['Q_unit_board']
    require(q.shape[1] == len(d['sources']) and np.allclose(q.sum(0), 1., atol=1e-10, rtol=0),
            'Component power columns are not normalized')
    out.update(thermal_sha256=fingerprint(*(src.raster(k) for k in range(b.layers))),
               thermal_pixel_mm=pitch, thermal_rows=int(net.C.size),
               active_rows=int(np.count_nonzero(net.C > 0)), capacity_J_K=float(net.C.sum()),
               estimated_bytes=ctx['estimate'], mesh='quadtree' if hasattr(net, 'mesh') else 'full_fine')
    require(out['capacity_J_K'] > 0, 'Invalid thermal capacity')
    meta = ctx['info'].get('adaptive_mesh', {})
    out['adaptive'] = meta
    require(hasattr(net, 'mesh') == smart, 'Requested thermal mesh was replaced')
    if smart:
        mesh = net.mesh
        sizes, counts = np.unique(mesh.size, return_counts=True)
        out.update(leaf_counts={str(i): int(n) for i, n in zip(sizes, counts)},
                   min_leaf_mm=(mesh.pitch*sizes.min()*1000).tolist(),
                   max_leaf_mm=(mesh.pitch*sizes.max()*1000).tolist(),
                   extra_level=mesh.extra_level, unresolved_islands=int(mesh.residual_multi_island),
                   mesh_sha256=fingerprint(mesh.pitch, mesh.origin, mesh.size, mesh.faces))
        require(len(sizes) > 1 and not mesh.residual_multi_island and meta['mode'] == 'quadtree'
                and meta['solver'] == 'cg' and not meta.get('reason') and not meta.get('budget_fallback')
                and mesh.raster_topology.signature == out['thermal_topology'],
                'Unexpected adaptive discretization, fallback or topology')
        require(math.isclose(float(mesh.area.sum()), b.width*b.height, rel_tol=1e-10), 'Incomplete board area')
    else:
        cell = d['electrical']['fine_cell_mm'] if 'electrical' in d else d['cell']
        out.update(cell_mm=[net.dx*1e3, net.dy*1e3], shape=[net.ny, net.nx])
        require(not meta and np.allclose(out['cell_mm'], cell, atol=1e-10, rtol=0)
                and np.allclose(net.cover, 1., atol=1e-9, rtol=0), 'Reference pitch or area mismatch')


def field(net, state, pitch):
    b = net.problem.board
    ny, nx = round(b.height*1e3/pitch), round(b.width*1e3/pitch)
    if not hasattr(net, 'mesh'):
        return state[:b.layers*ny*nx].reshape(b.layers, ny, nx).copy()
    # A private display cache, never modify the live mesh or electrical mapping.
    mesh = net.mesh
    check_room('v24_field', 512*ny*nx + 1024*len(mesh.size))
    view = SimpleNamespace(problem=net.problem, mesh=mesh, ny=ny, nx=nx, display=None)
    raw = state[:net.board_size].reshape(b.layers, -1)
    display_field(view, raw.reshape(-1, 1))
    area = b.width*b.height/(ny*nx)
    require(np.allclose(view.display.sum(1), 1., atol=1e-10, rtol=0)
            and np.allclose(np.asarray(view.display.sum(0)).ravel()*area, mesh.area,
                            atol=1e-17, rtol=1e-9), 'Field projection loses area or constants')
    return (view.display @ raw.T).T.reshape(b.layers, ny, nx)


class SteadyReference:
    """Solve the unchanged reference FVM with a checked, fixed SPD preconditioner.

    Recent responses form a small starting space only. Each candidate is
    projected in load space and CG enforces its own true-residual gate on
    the original full matrix. A changing operator invalidates the study.
    """
    def __init__(self, out):
        from adaptive.boundaries import FrozenFactor
        self.factor = FrozenFactor(SimpleNamespace(iterative=True), None)
        self.factor.steady_sweeps = True
        self.operator = None
        self.starts = []
        self.out = out

    def _check_amg(self):
        info = self.factor.cg_info
        if info.get('fallback') in ('budget', 'MemoryError'):
            raise memory.MemoryGuardError(f'AMG budget refused: {info}')
        require(self.factor.preconditioner is not None and info.get('method') == 'amg'
                and not info.get('fallback'), f'AMG unavailable: {info}')

    def solve(self, matrix, rhs, current):
        require(rhs.shape == current.shape == (matrix.shape[0], 1), 'Expected one steady load')
        if self.operator is None:
            check_room('v24_steady_setup', 176*matrix.nnz + 384*matrix.shape[0])
            # Duplicate parallel conductances can sum in different orders in
            # the two triangles. Measure the actual relative infinity norm.
            norm = float(abs(matrix).sum(axis=1).max())
            defect = float(abs(matrix-matrix.T).sum(axis=1).max())
            require(np.isfinite(norm) and norm > 0 and np.all(matrix.diagonal() > 0),
                    'Invalid reference diagonal or norm')
            self.out['reference_symmetry'] = defect / norm
            require(defect <= 1e-12*norm, f'Reference symmetry failed: {defect/norm:g}')
            self.operator = matrix.tocsr(copy=True)
            if matrix.shape[0] >= 100000:
                self.factor._setup_amg(self.operator)
                self._check_amg()
        else:
            require((self.operator != matrix).nnz == 0, 'Nonconstant reference matrix')
        a = self.operator
        b = rhs[:, 0]
        initial = current[:, 0]
        if self.starts:
            estimate = np.zeros_like(b)
            for load, response in self.starts:
                estimate += (load @ b) * response
            if np.linalg.norm(b-a@estimate) < np.linalg.norm(b-a@initial):
                initial = estimate
        x = self.factor.solve(a, b, None, initial)
        # A failed first sweep may trigger a new hierarchy or a fallback.
        if a.shape[0] >= 100000:
            self._check_amg()
        observed = a @ x
        residual = float(np.linalg.norm(b-observed))
        require(residual <= 1e-10*(1+np.linalg.norm(b)), 'Uniform reference residual failed')
        self.out['reference_iterations'] = self.factor.cg_iterations
        self.out['reference_residual_W'] = max(residual, self.out.get('reference_residual_W', 0.))
        self.out['reference_cg'] = self.factor.cg_info.copy()
        if len(self.starts) < 6:
            v = x.copy()
            for load, response in self.starts:
                coefficient = load @ observed
                observed -= coefficient*load
                v -= coefficient*response
            norm = np.linalg.norm(observed)
            if norm > 1e-7*np.linalg.norm(b):
                self.starts.append((observed/norm, v/norm))
        return x[:, None]


def smart_minimum(p, d, circuit, thermal):
    """Lower bound for the rectangular V24 mesh, without halo or balancing.

    A root containing a marked cell must split down to base pitch. Each
    marked base cell splits once, and all four children split again for a
    level-2 target. Other roots may stay whole. No leaf dictionary needed.
    """
    from adaptive.coupled import mesh_costs, raster_fine_cells
    cfg = d['electrical']['adaptive_mesh']
    require(cfg['max_level'] == 1 and cfg['max_extra_level'] == 2 and not cfg.get('load_focus')
            and not p.board.mesh_rings and d['fields'] is False, 'Unexpected mesh for V24 costing')
    base, _ = raster_fine_cells(p, d['cell'], 1, 2)
    targets = thermal.refinement_targets(base, circuit.topology.width, circuit.topology.height, max_levels=2)
    ny, nx = targets.shape
    require(nx % 2 == 0 and ny % 2 == 0, 'Expected aligned V24 roots')
    roots = (ny//2)*(nx//2)
    split = int(targets.reshape(ny//2, 2, nx//2, 2).any(axis=(1,3)).sum())
    first = int(np.count_nonzero(targets == 1))
    second = int(np.count_nonzero(targets == 2))
    leaves = roots + 3*split + 3*first + 15*second
    layers, per_node, extra, overhead = mesh_costs(p, d, circuit, {})
    fixed = overhead + memory.baseline_bytes() + per_node*extra
    each = per_node*layers + 1024
    budget = memory.desktop_budget_bytes()
    return dict(base_mm=base, roots=roots, split_roots=split, level1=first, level2=second,
                min_leaves=leaves, min_thermal_rows=layers*leaves,
                min_estimated_bytes=int(fixed+each*leaves), budget_bytes=int(budget),
                max_budget_leaves=max(0, int((budget-fixed)/each)),
                required_extra_level=int(targets.max()))


class Audit:
    """Private hooks for the production DC, Picard, and ampacity paths."""

    def __init__(self, d, out, iterative=False):
        self.d = d
        self.out = out
        self.smart = d['electrical']['thermal_mode'] == 'smart'
        self.field = None
        self.steady_reference = SteadyReference(out) if iterative and not self.smart else None

    def dc_input(self, d):
        # The DC board has its own valid import cell. Thermal input d stays intact.
        return dict(d, rasterMM=DC_MM, cell=max(d['cell'], 10*DC_MM))

    def before_mesh(self, d, circuit, thermal_board=None, *, topology_only=False):
        out = self.out
        dc = circuit.topology
        require(math.isclose(dc.pitch, DC_MM) and circuit.net_tier == 'power' and not circuit.topology_conflicts,
                'Expected fixed DC pitch and conflict-free VIN power network')
        out.update(dc_pixel_mm=dc.pitch, dc_topology=dc.raster_topology.signature,
                   dc_nodes=circuit.dofs, dc_branches=len(circuit.u),
                   dc_sha256=fingerprint(circuit.mask, circuit.pixel_node, circuit.groups, circuit.u,
                                         circuit.v, circuit.r0, circuit.terminals, circuit.injection, circuit.selected))
        if thermal_board is None:
            artwork = {}
            p, _ = engine.board(d, artwork=artwork)
        else:
            p, artwork = thermal_board
        def via_geometry(problem):
            return [(v.x, v.y, v.diameter) for v in problem.vias]
        require(via_geometry(p) == via_geometry(dc.problem), 'Via positions or order changed')
        if not self.smart and not topology_only:
            _, nl, nx, ny = fvm.unknowns(p, d['cell'])
            out['preflight_bytes'] = engine.check_budget(
                p, d, nl, nx, ny, extra=circuit.budget_bytes, steady_cg=self.steady_reference is not None)
        if math.isclose(d['rasterMM'], DC_MM):
            thermal = dc.raster_topology
        else:
            # Allow for persistent masks, labels, Gerber bridge resolution
            # and a single plane of subdivided edges, never a full CSR graph.
            src = copper.CopperSource.of(p)
            plane = src.raster(0).size
            out['topology_guard'] = check_room('v24_thermal_topology', (18*p.board.layers+96)*plane)
            thermal = RasterTopology(p, artwork)
        out['thermal_topology'] = thermal.signature
        out['connectivity'] = check_connectivity(circuit, thermal)
        out['trials'] = []
        if self.smart or thermal_board is not None:
            cost = out['smart_minimum'] = smart_minimum(p, self.d, circuit, thermal)
        if self.smart:
            out['required_extra_level'] = cost['required_extra_level']
            if cost['min_estimated_bytes'] >= cost['budget_bytes']:
                raise memory.MemoryGuardError(
                    f"V24 最少 {cost['min_leaves']} 个叶元，预算上限 {cost['max_budget_leaves']}，未计 Halo 和平衡加密")
            if thermal is not dc.raster_topology:
                circuit._verification_thermal_topology = thermal

    def prepared(self, ctx, circuit):
        out = self.out
        inspect_grid(ctx, self.d, out, self.smart)
        mapping = circuit.mapping
        err = float(abs(np.asarray(mapping.sum(axis=0))-1).max())
        out.update(mapping_error=err, mapping_nnz=mapping.nnz)
        require(err <= 1e-10 and mapping.data.min() >= 0, 'Non-conservative DC-to-heat map')
        # Observe the production scatter at every Picard trial without
        # invoking a second DC solve or changing the factor history.
        scatter = circuit.load
        out.update(max_projection_error_W=0., projections=0)

        def checked_load(current, theta, ambient):
            heat, power = scatter(current, theta, ambient)
            error = abs(float(heat.sum()) - power)
            out['projections'] += 1
            out['max_projection_error_W'] = max(out['max_projection_error_W'], error)
            require(error <= GATES['projection_W'], 'Joule heat projection exceeds tolerance')
            return heat, power

        circuit.load = checked_load
        if self.smart:
            require(out['extra_level'] >= out['required_extra_level'], 'Refinement reduced by budget')

    def trial(self, ctx, load, result, summary):
        out = self.out
        net = ctx['net']
        if not self.smart and self.steady_reference is None:
            out['direct_factor'] = type(ctx['thermal_lu'][1]).__name__
        require(summary['resolved'], f"Unresolved at {load.current} A: {summary['status']}")
        watts = load.last_power
        total = out['sources_W']+watts
        row = dict(current_A=load.current, copper_W=watts, input_W=result['power_W'][0],
                   drop_mV=load.last_drop, peak_C=summary['peak_C'], limit_C=load.limit,
                   exceeded=summary['exceeded'], balance_W=result['balance'],
                   residual_W=result['residual_W'], iterations=result['nonlinear_log']['iterations'])
        out['trials'].append(row)
        if self.smart:
            info = result['cg_preconditioner']
            row.update(preconditioner=info, cumulative_iterations=result['cg_iterations'],
                       max_residual_W=result['cg_max_residual_W'])
            require(not info.get('fallback') and (net.C.size < 100000 or info['method'] == 'amg'),
                    'CG preconditioner fallback')
        # dc.Circuit.load enforces KCL, terminal-power and Joule projection on
        # every iterate. Here independently compare the accepted endpoint,
        # rather than the rounded final_powers_W diagnostic.
        require(math.isclose(watts, load.current*load.last_drop/1000, abs_tol=1e-12, rel_tol=1e-7)
                and abs(row['input_W']-total) <= GATES['balance_W']
                and row['balance_W'] <= GATES['balance_W'], 'Steady power balance failed')
        if load.current == self.d['electrical']['current_A']:
            require(not self.smart or result['cg_iterations'] > 0, 'Missing CG iterations')
            out.update(peak_C=summary['peak_C'], hotspot=summary['thermal_hotspot'],
                       probes_K=result['steady'][0], copper_W=watts, drop_mV=load.last_drop)
            self.field = field(net, load.powered_state, self.d['electrical']['fine_cell_mm'])


def interval(bounds):
    require(bounds['status'] == 'bracketed', f"Ampacity {bounds['status']}: {bounds['reason']}")
    lo, hi = bounds['lower_A'], bounds['upper_A']
    trials = bounds['trials']
    require(all(t['resolved'] for t in trials), 'Unresolved ampacity trial')
    by_current = {t['current_A']: t for t in trials}
    require(0. in by_current and lo in by_current and hi in by_current
            and bounds['allowable_A'] == lo and lo > 0 and 0 < hi-lo <= TOL_A,
            'Invalid or insufficiently narrow current interval')
    a, b = by_current[lo], by_current[hi]
    require(not a['exceeded'] and b['exceeded'] and a['limit_C'] == b['limit_C']
            and a['peak_C'] <= a['limit_C'] < b['peak_C']
            and (bounds.get('first_exceeded') or {}).get('constraint') == 'temperature',
            'Wrong constraint or unverified current endpoints')
    return dict(lower_A=lo, upper_A=hi, limit_C=a['limit_C'], upper_event=bounds['first_exceeded'])


def current_error(test, reference):
    require(test['limit_C'] == reference['limit_C'], 'Different current constraints')
    return max(abs(test['lower_A']/reference['upper_A']-1), abs(test['upper_A']/reference['lower_A']-1))


def preflight(d, out, iterative=False, topology_only=False):
    """Apply the actual fine-reference guards before any thermal matrix assembly."""
    from electrical.multinet import build_circuit
    from electrical.topology import Topology
    study = d
    cfg = d.get('electrical')
    if cfg:
        d = dict(d, cell=cfg['fine_cell_mm'])
    artwork = {}
    p, _ = engine.board(d, artwork=artwork)
    b = p.board
    source = copper.CopperSource.of(p)
    n, layers, nx, ny = fvm.unknowns(p, d['cell'])
    out.update(cell_mm=d['cell'], size_mm=[b.width*1000, b.height*1000], layers=b.layers,
               pth_count=len(p.vias), thermal_rows=nx*ny*layers, nominal_active_rows=n,
               thermal_pixel_mm=source.pix*1000, thermal_pixels=source.raster(0).size*b.layers,
               thermal_sha256=fingerprint(*(source.raster(k) for k in range(b.layers))))
    require(math.isclose(source.pix*1000, d['rasterMM']) and not b.mesh_rings,
            'Unexpected fine artwork pitch or outline')
    if not topology_only:
        out['before_circuit_bytes'] = engine.check_budget(p, d, layers, nx, ny, steady_cg=iterative)
    if cfg:
        audit = Audit(study, out, iterative)
        out['topology_only'] = topology_only
        dc_artwork = {}
        dc, _ = engine.board(audit.dc_input(d), artwork=dc_artwork)
        circuit = build_circuit(Topology(dc, dc_artwork, cfg), dict(cfg, _sources=d['sources']))
        audit.before_mesh(d, circuit, thermal_board=(p, artwork), topology_only=topology_only)


def solve_case(d, kind, out, iterative=False):
    out.update(sources_W=sum(r[-1] for r in d['sources']), requested_mesh=kind,
               request_sha256=hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest())
    # Compare the actual physical configuration in addition to the graph
    # hashes. Exclude only the numerical choices varied by this study.
    physical = {k: v for k, v in d.items() if k not in (
        'cell', 'files', 'edge', 'drill', 'silkscreen', 'report', 'parts', 'electrical')}
    if 'electrical' in d:
        physical['electrical'] = {k: v for k, v in d['electrical'].items() if k not in (
            'thermal_mode', 'adaptive_mesh', 'fine_cell_mm')}
    out['conditions'] = physical
    if 'electrical' not in d:
        ctx = engine.prepare(d)
        inspect_grid(ctx, d, out, False)
        result = engine.solve_prepared(d, ctx)
        net = ctx['net']
        require(result['balance'] <= GATES['balance_W'] and result['power_W'] == [out['sources_W']],
                'Pure thermal input or balance mismatch')
        a = np.frombuffer(engine.LAST_FIELD_BYTES, '<f4').reshape(len(d['cu']), net.ny, net.nx)
        out.update(probes_K=result['steady'][0], balance_W=result['balance'], peak_C=d['ambient']+float(a.max()))
        return a.astype(float)
    audit = Audit(d, out, iterative)
    result = _run_electrical_impl(d, _verification=audit)['electrical']
    if 'ampacity' in result:
        bounds = result['ampacity']
        out['search_status'] = bounds['status']
        out['ampacity'] = interval(bounds)
    require(audit.field is not None, 'No resolved rated-current field')
    require(out['projections'] > 0, 'No Joule heat projection checked')
    return audit.field


def compare(test, reference, a, b):
    for key in ('conditions', 'thermal_sha256', 'thermal_pixel_mm', 'thermal_topology', 'dc_topology',
                'dc_sha256', 'dc_nodes', 'dc_branches', 'sources_W'):
        require(test.get(key) == reference.get(key), f'Mismatched {key}')
    require(np.isfinite(a).all() and np.isfinite(b).all(), 'Nonfinite board field')
    pitch = reference['cell_mm'][0]
    native_fine = b
    if test['requested_mesh'] == 'coarse':
        # Restrict the fine solution over the same physical coarse control
        # volumes. Also report both native peaks to expose averaging losses.
        require(b.shape == (len(a), a.shape[1]*2, a.shape[2]*2), 'Unexpected reference refinement')
        b = b.reshape(len(a), a.shape[1], 2, a.shape[2], 2).mean(axis=(2, 4))
        pitch *= 2
    require(a.shape == b.shape, 'Misaligned full-board fields')
    delta = a-b
    mag = abs(delta)
    k, row, col = (int(i) for i in np.unravel_index(mag.argmax(), mag.shape))
    metrics = dict(samples=mag.size, comparison_cell_mm=pitch, maximum_K=float(mag.max()),
                   signed_K=float(delta[k, row, col]), p95_K=float(np.percentile(mag, 95)),
                   worst_at=dict(layer=k+1, x_mm=pitch*(col+.5), y_mm=pitch*(row+.5)),
                   native_peak_K=abs(test['peak_C']-reference['peak_C']),
                   probe_max_K=float(abs(np.subtract(test['probes_K'], reference['probes_K'])).max()),
                   capacity_relative=abs(test['capacity_J_K']/reference['capacity_J_K']-1))
    if test['requested_mesh'] == 'coarse':
        sources = test.get('conditions', {}).get('sources', [])
        metrics['spatial'] = spatial_metrics(a, native_fine, delta, pitch, sources)
    if 'dc_sha256' in test:
        metrics.update(copper_relative=abs(test['copper_W']/reference['copper_W']-1),
                       drop_relative=abs(test['drop_mV']/reference['drop_mV']-1))
    if 'ampacity' in reference:
        metrics['current_worst_relative'] = current_error(test['ampacity'], reference['ampacity'])
    return metrics


def solver_digest():
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root.parent).as_posix().encode())
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


def child(args):
    start = time.monotonic()
    row = dict(kind=args.child, status='running', solver_sha256=solver_digest(),
               budget_bytes=int(memory.desktop_budget_bytes()))
    exit_code = 0
    try:
        d = payload(args.suite, args.child, args.limit_C)
        iterative = args.reference_solver == 'cg'
        if args.max_A is not None:
            d['electrical']['search']['max_A'] = args.max_A
        if args.preflight:
            preflight(d, row, iterative, args.topology_only)
        else:
            values = solve_case(d, args.child, row, iterative)
            require(np.isfinite(values).all(), 'Nonfinite field')
            if fvm.pardiso_stats()['fallbacks']:
                raise Unverified('Pardiso fallback during comparison')
            with args.field.open('xb') as stream:
                np.save(stream, values, allow_pickle=False)
        row['status'] = 'complete'
    except (Unverified, MemoryError, ValueError) as exc:
        refused = isinstance(exc, MemoryError) or budget_refusal(exc)
        if not refused and not isinstance(exc, Unverified):
            raise
        row.update(status='budget' if refused else 'unverified', reason=str(exc))
        exit_code = 2
    row.update(seconds=time.monotonic()-start, peak_bytes=memory.peak_rss_bytes(),
               pardiso=fvm.pardiso_stats())
    print('RESULT', json.dumps(row, allow_nan=False, ensure_ascii=False))
    return exit_code


def run_child(args, kind, directory):
    field_path = Path(directory)/(kind+'.npy')
    cmd = [sys.executable, '-B', '-X', 'utf8', __file__, '--suite', args.suite, '--child', kind,
           '--field', str(field_path)]
    if args.rated_only:
        cmd.append('--rated-only')
    if args.limit_C is not None:
        cmd.extend(['--limit-C', str(args.limit_C)])
    cmd.extend(['--reference-solver', args.reference_solver])
    if args.max_A is not None:
        cmd.extend(['--max-A', str(args.max_A)])
    if args.preflight:
        cmd.append('--topology-only' if args.topology_only else '--preflight')
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, encoding='utf8', errors='replace', timeout=args.timeout_s)
    except subprocess.TimeoutExpired:
        return dict(kind=kind, status='timeout', wall_s=time.monotonic()-start), None
    elapsed = time.monotonic()-start
    if proc.returncode not in (0, 2) or 'RESULT ' not in proc.stdout:
        return dict(kind=kind, status='failed', exit_code=proc.returncode,
                    wall_s=elapsed, reason=proc.stderr[-2000:]), None
    record = json.loads(proc.stdout.rsplit('RESULT ', 1)[1])
    record.update(wall_s=elapsed, exit_code=proc.returncode)
    return record, np.load(field_path, allow_pickle=False) if not (proc.returncode or args.preflight) else None


def evaluate(cases, fields, report):
    suite = report['suite']
    for kind in ('coarse', 'smart'):
        if kind in fields and 'fine' in fields:
            key = 'reference_sensitivity' if kind == 'coarse' else 'smart_vs_fine'
            report[key] = compare(cases[kind], cases['fine'], fields[kind], fields['fine'])
    if any(r['status'] == 'failed' for r in cases.values()):
        return 'failed'
    require({'coarse', 'fine'} <= set(fields), 'One or more reference fields are missing')
    sensitivity = report['reference_sensitivity']
    keys = ('maximum_K', 'native_peak_K', 'current_worst_relative', 'capacity_relative')
    report['reference_stable'] = all(sensitivity[k] <= GATES[k] for k in keys if k in sensitivity)
    if sensitivity['capacity_relative'] > GATES['capacity_relative']:
        return 'failed'
    if report.get('rated_only'):
        require(suite == 'full' and set(cases) == set(fields) == {'coarse', 'fine'},
                'Rated study needs exactly two uniform references')
        for case in cases.values():
            require(case['status'] == 'complete' and 'ampacity' not in case
                    and [t['current_A'] for t in case['trials']] == [10.],
                    'Rated study requires one 10 A trial on each grid')
        return 'diagnostic_only'
    if suite == 'thermal':
        return 'complete'
    if report.get('references_only'):
        require('current_worst_relative' in sensitivity, 'Missing reference ampacity interval')
        require(report['reference_stable'], 'Reference grid sensitivity exceeds the comparison limits')
        return 'references_only'
    require(set(fields) == {'coarse', 'fine', 'smart'}, 'Missing adaptive field')
    metrics = report['smart_vs_fine']
    require('current_worst_relative' in metrics, 'Joint ampacity needs an explicit --limit-C')
    for key in keys:
        if metrics[key] > GATES[key]:
            return 'failed'
    require(report['reference_stable'], 'Reference grid sensitivity exceeds the comparison limits')
    return 'pass' if suite == 'full' else 'pilot_pass'


def run(args):
    cases, fields = {}, {}
    root = BOARD.parents[2]
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True).stdout.strip()
    versions = {}
    for package in ('numpy', 'scipy', 'shapely', 'pyamg', 'pypardiso', 'mkl'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = dict(suite=args.suite, preflight_only=args.preflight, topology_only=args.topology_only,
                  reference_solver=args.reference_solver, references_only=args.references_only,
                  rated_only=args.rated_only, max_A=None if args.rated_only else (args.max_A or 40.),
                  status='running', formal_pass=False, cases=cases,
                  revision=revision, solver_sha256=solver_digest(), versions=versions,
                  board_sha256=hashlib.sha256(BOARD.read_bytes()).hexdigest(),
                  python=platform.python_version(), platform=platform.platform(),
                  native_limits=os.environ.get('PCB_THERMAL_NATIVE_64BIT') == '1',
                  limit_C=40. if args.suite == 'pilot' else args.limit_C, timeout_s=args.timeout_s,
                  gates=GATES, reference='Fine FVM restricted to coarse control volumes for sensitivity only',
                  comparison='All board layer cells at fine pitch, area-conservative smart reconstruction',
                  excitation='VIN alone' if args.suite == 'pilot' else
                  '6 x 1 W' if args.suite == 'thermal' else '6 x 1 W plus VIN')
    if args.rated_only:
        report.update(rated_A=10., comparison='Uniform 10 A steady fields only, no ampacity or adaptive solve')

    def save(mode='w'):
        with args.report.open(mode, encoding='utf8') as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')

    save('x')
    try:
        with tempfile.TemporaryDirectory(prefix='v24-accuracy-') as directory:
            for kind in (('fine',) if args.preflight else ('coarse', 'fine', 'smart')):
                if kind == 'smart' and (args.rated_only or args.references_only or
                                        args.suite == 'thermal' or 'fine' not in fields):
                    break
                print('V24', args.suite, kind, flush=True)
                row, values = run_child(args, kind, directory)
                cases[kind] = row
                save()
                print(row['status'], row.get('reason', ''), flush=True)
                if values is not None:
                    require(row['solver_sha256'] == report['solver_sha256'], 'Source changed during run')
                    fields[kind] = values
        if args.preflight:
            status = {'complete': 'preflight_only', 'failed': 'failed'}.get(cases['fine']['status'], 'unverified')
        else:
            status = evaluate(cases, fields, report)
    except Unverified as exc:
        report.update(reason=str(exc))
        status = 'unverified'
    except Exception as exc:
        report.update(status='failed', reason=str(exc))
        save()
        raise
    report.update(status=status, formal_pass=status == 'pass')
    save()
    print(status, args.report, flush=True)
    return {'failed': 1, 'unverified': 2}.get(status, 0)


def self_test():
    from electrical.multinet import build_circuit
    from electrical.topology import Topology
    from verify_submodel import _gerber_rect, _wrap_gerber

    cases, fields = {}, {}
    for kind in ('coarse', 'fine', 'smart'):
        d = payload('full', kind, 40., tiny=True)
        cases[kind] = dict(status='complete')
        fields[kind] = solve_case(d, kind, cases[kind])
        require(cases[kind]['connectivity']['selected_vias'] == 2 and
                cases[kind]['dc_topology'] != cases[kind]['thermal_topology'], 'Expected split rasters')
    report = dict(suite='full')
    require(evaluate(cases, fields, report) == 'pass', str(report))
    uniform = {k: fields[k] for k in ('coarse', 'fine')}
    partial = dict(suite='full', references_only=True)
    require(evaluate(cases, uniform, partial) == 'references_only', 'Uniform comparison cannot certify V24')
    # A new linear backend must solve the original system at each trial.
    trial = {}
    pcg = solve_case(payload('full', 'fine', 40., tiny=True), 'fine', trial, iterative=True)
    np.testing.assert_allclose(pcg, fields['fine'], rtol=1e-8, atol=1e-8)
    for key in ('lower_A', 'upper_A'):
        np.testing.assert_allclose(trial['ampacity'][key], cases['fine']['ampacity'][key],
                                   rtol=0., atol=1e-7)
    assert trial['reference_iterations'] > 0 and trial['reference_residual_W'] < 1e-10
    # An outlier on the last layer must fail even when probes and peaks are unchanged.
    bad = fields['smart'].copy()
    bad[-1, -1, -1] += 2.
    require(evaluate(cases, dict(fields, smart=bad), dict(suite='full')) == 'failed', 'Missed field error')
    def rejects(fn):
        try:
            fn()
        except Unverified:
            return
        raise AssertionError('An invalid run passed')

    # Refuse a changed operator, appreciable skew, and a failed AMG retry.
    from scipy import sparse
    load = np.ones((2, 1))
    initial = np.zeros_like(load)
    reference = SteadyReference({})
    a = sparse.csr_matrix([[2., -1.], [-1., 2.]])
    np.testing.assert_allclose(reference.solve(a, load, initial), load)
    rejects(lambda: reference.solve(2*a, load, initial))
    skewed = sparse.csr_matrix([[2., -1.], [-.99, 2.]])
    rejects(lambda: SteadyReference({}).solve(skewed, load, initial))
    rejects(reference._check_amg)
    reference.factor.cg_info = dict(fallback='budget')
    try:
        reference._check_amg()
    except memory.MemoryGuardError:
        pass
    else:
        raise AssertionError('An AMG budget fallback was accepted')
    rejects(lambda: evaluate(cases, uniform, dict(suite='full')))

    # Stronger films make the reference ampacity grid-sensitive even though
    # the adaptive-to-fine comparison alone meets both error limits.
    checks, values, unstable_report = {}, {}, dict(suite='full')
    for kind in ('coarse', 'fine', 'smart'):
        d = payload('full', kind, 40., tiny=True)
        d.update(top=1000., bottom=1000.)
        checks[kind] = dict(status='complete')
        values[kind] = solve_case(d, kind, checks[kind])
    rejects(lambda: evaluate(checks, values, unstable_report))
    require(not unstable_report['reference_stable'] and
            unstable_report['reference_sensitivity']['current_worst_relative'] > GATES['current_worst_relative']
            >= unstable_report['smart_vs_fine']['current_worst_relative'],
            'Unstable reference did not block a misleading pass')

    # Split the upper VIN strip only in the thermal artwork. Two branches
    # connected via the lower layer must not conceal the per-layer mismatch.
    d = payload('full', 'fine', 40., tiny=True)
    audit = Audit(d, {})
    artwork = {}
    dc, _ = engine.board(audit.dc_input(d), artwork=artwork)
    cfg = d['electrical']
    circuit = build_circuit(Topology(dc, artwork, cfg), cfg)
    broken = _wrap_gerber([_gerber_rect(.5, 1, 3.9, 3), _gerber_rect(4.1, 1, 7.5, 3)])
    altered = dict(d, files=[dict(d['files'][0], text=broken), d['files'][1]])
    rejects(lambda: audit.before_mesh(altered, circuit))
    pre = {}
    preflight(d, pre)
    require(pre['thermal_topology'] == cases['fine']['thermal_topology'], 'Preflight topology changed')
    assert pre['smart_minimum']['min_leaves'] <= sum(cases['smart']['leaf_counts'].values())
    assert pre['smart_minimum']['min_leaves'] == cases['smart']['smart_minimum']['min_leaves']
    unstable = dict(fields, coarse=fields['coarse']+2)
    rejects(lambda: evaluate(cases, unstable, dict(suite='full')))
    rejects(lambda: evaluate(cases, dict(fine=fields['fine']), dict(suite='full')))
    rejects(lambda: compare(dict(cases['smart'], dc_sha256='changed'), cases['fine'],
                            fields['smart'], fields['fine']))
    rejects(lambda: solve_case(payload('full', 'fine', 25., tiny=True), 'fine', {}))
    for status in ('ceiling_reached', 'undetermined', 'background_exceeded'):
        rejects(lambda: interval(dict(status=status, reason='negative control')))
    x = dict(lower_A=.25, upper_A=.26, limit_C=40.)
    require(current_error(x, x) > .02, 'Equal lower bounds can still have excessive uncertainty')
    json.dumps(cases, allow_nan=False)
    json.dumps(report, allow_nan=False)
    brief = dict(report, reference_sensitivity={k: v for k, v in report['reference_sensitivity'].items()
                                               if k != 'spatial'})
    print('V24 small dual-raster checks passed', json.dumps(brief, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument('--self-test', action='store_true')
    task.add_argument('--suite', choices=('thermal', 'pilot', 'full'))
    parser.add_argument('--report', type=Path)
    parser.add_argument('--rated-only', action='store_true', help='10 A uniform grids only, no V24 certification')
    parser.add_argument('--references-only', action='store_true', help='Compare only the uniform references')
    parser.add_argument('--reference-solver', choices=('direct', 'cg'), default='direct',
                        help='Use full uniform FVM with direct or residual-checked CG on the same grid')
    parser.add_argument('--topology-only', action='store_true', help='Verify paired VIN rasters without thermal assembly')
    parser.add_argument('--max-A', type=float, help='Explicit joint search ceiling, default 40 A')
    parser.add_argument('--preflight', action='store_true', help='Check only fine reference budget and topology')
    parser.add_argument('--limit-C', type=float, help='Explicit joint board temperature limit in degrees Celsius')
    parser.add_argument('--timeout-s', type=float, default=3600., help='Deadline per child, in seconds')
    parser.add_argument('--child', choices=('coarse', 'fine', 'smart'), help=argparse.SUPPRESS)
    parser.add_argument('--field', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rated_only and (args.suite != 'full' or args.limit_C is not None or args.max_A is not None
                            or args.references_only or args.preflight or args.topology_only or args.child == 'smart'):
        parser.error('--rated-only requires --suite full without ampacity, adaptive or preflight options')
    if args.self_test:
        self_test()
        return 0
    if args.suite == 'thermal' and (args.topology_only or args.reference_solver == 'cg'):
        parser.error('CG reference and connectivity checks require the electrical suite')
    if args.topology_only:
        args.preflight = True
    if args.references_only and (args.suite != 'full' or args.limit_C is None or args.preflight):
        parser.error('--references-only requires --suite full and --limit-C without preflight')
    if args.max_A is not None and (args.limit_C is None or not 10 <= args.max_A <= 1e6):
        parser.error('--max-A requires --limit-C and must be in [10, 1e6]')
    if args.limit_C is not None and (args.suite != 'full' or not 25 < args.limit_C <= 2000):
        parser.error('--limit-C is for the joint full suite and must exceed ambient')
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error('Expected a positive finite timeout')
    if args.child:
        if not args.field:
            parser.error('Missing child field path')
        return child(args)
    if args.report is None or args.report.suffix != '.json' or args.report.exists():
        parser.error('Supply a new .json report path')
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
