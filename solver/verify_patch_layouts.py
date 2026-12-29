"""Exercise local Gerber patches on generated rectangular boards.

Each circuit drives a continuous top-layer strip remote from the heat sources.
A separate pair of foil islands has a gap narrower than one input copper pixel.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from adaptive.quadtree import validate_mesh_topology
from electrical.coupling import _run_electrical_impl
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber
from verify_v24_accuracy import GATES, fingerprint, require


CASES = (
    ('top-offset', .05, 240, 156, ((1, .32, .66, 0, 'switch-left'),)),
    ('wide-heater', .05, 240, 156, ((1, .32, .66, 0, 'switch-wide'),)),
    ('clipped-bottom-non-dyadic', .08, 143, 109, ((2, .97, .62, 1, '背面_发热体'),)),
    ('two-source-stack', .125, 112, 76, ((1, .34, .67, 0, 'AUX-L'),
                                       (2, .71, .73, 1, 'sense_thermal'))),
)
PARTIAL = ('partial-input-pixel', .08, 143.25, 109, ((2, .97, .62, 1, 'edge-pad'),))


def layout(case):
    name, pitch, nx, ny, placement = case
    width, height = nx*pitch, ny*pitch
    thickness = 1.25 if pitch == .05 else .4
    board = _base_payload(width, height, cu=(35, 35), thick=thickness, cell=1.6,
                          h_top=150, h_bottom=100, h_side=18, run_mode='steady')
    board.update(rasterMM=pitch, fields=False,
                 edge=dict(name='board.gko', text=_make_outline_gerber(
                     [(0., 0.), (width, 0.), (width, height), (0., height)])))
    artwork = [[_gerber_rect(.4, .75, width-.4, 1.65)], []]
    gaps = []
    for layer, fx, fy, axis, heater in placement:
        centre = np.array([width*fx, height*fy])
        centre[axis] = (np.floor(centre[axis]/pitch)+.5)*pitch
        gap = pitch*.8
        x, y = centre
        if axis == 0:
            bounds = ((x-1.1, y-.62, x-gap/2, y+.62), (x+gap/2, y-.62, x+1.1, y+.62))
        else:
            bounds = ((x-.63, y-1.05, min(width, x+.63), y-gap/2),
                      (x-.63, y+gap/2, min(width, x+.63), y+1.05))
        artwork[layer-1].extend(_gerber_rect(*rectangle) for rectangle in bounds)
        gaps.append((layer-1, axis, centre, gap))
        size = (3., 3.) if name == 'wide-heater' else (.46, .58)
        board['sources'].append([heater, layer, x, y, *size, .025])
    # A low copper stripe provides a valid physical bottom layer even in the top-only case.
    artwork[1].append(_gerber_rect(.9, .85, 2., 1.35))
    board['files'] = [dict(name=file, text=_wrap_gerber(blocks))
                      for file, blocks in zip(('top.gtl', 'bottom.gbl'), artwork, strict=True)]
    board['nonlinear'] = dict(enabled=True, tLimitC=120.,
                              tolT=1.e-6, tolP=1.e-8, maxIter=100, relax=.8)
    board['electrical'] = dict(enabled=True, action='coupled', thermal_mode='smart',
                               current_A=1., pixel_mm=pitch, cell_mm=.6, maps=False, diagnostics=False,
                               ports=[dict(layer=1, name=port, x_mm=x, y_mm=1.2, w_mm=.35, h_mm=.48)
                                      for port, x in [('feed', .8), ('return', width-.8)]],
                               alpha_per_K=.00393, reference_C=20., transient_backend='cpu',
                               adaptive_mesh=dict(max_level=1, max_extra_level=2, halo=1, solver='cg'))
    return board, gaps


def gap_checks(net, gaps):
    """Verify distinct foil islands and zero direct Cu conductance inside each slit."""
    mesh, links = net.mesh, net.links
    rt = mesh.raster_topology
    i, j, normal = mesh.faces.T
    low = mesh.origin * mesh.pitch * 1000
    high = low + (mesh.size[:, None] * mesh.pitch) * 1000
    face_coord = np.maximum(low[i], low[j])
    overlap_end = np.minimum(high[i], high[j])
    results = []
    for layer, axis, centre, width in gaps:
        a = centre.copy()
        b = centre.copy()
        a[axis] -= 3*width
        b[axis] += 3*width
        ax, ay = int(np.argmin(abs(rt.x-a[0]))), int(np.argmin(abs(rt.y-a[1])))
        bx, by = int(np.argmin(abs(rt.x-b[0]))), int(np.argmin(abs(rt.y-b[1])))
        labels = [int(rt.labels[layer, ay, ax]), int(rt.labels[layer, by, bx])]
        require(min(labels) > 0 and labels[0] != labels[1], 'Foil gap electrically bridged or copper missing')
        tangent = 1-axis
        near = (normal == axis) & (face_coord[:, tangent] > centre[tangent]-.16)
        near &= overlap_end[:, tangent] < centre[tangent]+.16
        in_gap = near & (abs(face_coord[:, axis] - centre[axis]) < width/2 - 1.e-10)
        require(np.any(in_gap), 'The local mesh did not sample a shared face inside the gap')
        require(np.all(links.copper_width[layer, in_gap] == 0.) and
                np.all(links.foil_copper[layer, in_gap] == 0.),
                'A shared FR-4 face has a direct copper channel')
        beside = near & (abs(face_coord[:, axis] - centre[axis]) > width)
        beside &= abs(face_coord[:, axis] - centre[axis]) < 3*width
        require(np.any(links.foil_copper[layer, beside] > 0.), 'Adjacent copper face verification is vacuous')
        results.append(dict(layer=layer+1, axis='xy'[axis], gap_mm=width,
                            foil_islands=labels, tested_gap_faces=int(in_gap.sum()),
                            max_gap_copper_W_per_K=float(links.foil_copper[layer, in_gap].max())))
    return results


def inspect_patch(net, board, gaps, status):
    mesh = net.mesh
    coarse = float(status['coarse_mm'])
    fine = float(status['native_mm'])
    scale = round(coarse/fine)
    require(math.isclose(coarse, board['rasterMM'], abs_tol=1.e-10) and scale in (2, 4) and
            math.isclose(coarse, scale*fine, abs_tol=1.e-10) and
            np.allclose(mesh.pitch*1000, fine, atol=1.e-10, rtol=0),
            'Thermal patch pitch is not registered to the input pitch')
    require(validate_mesh_topology(mesh, full_rectangle=True), 'Invalid 2:1 mesh')
    area = board['width']*board['height']
    require(math.isclose(mesh.area.sum()*1.e6, area, rel_tol=1.e-10),
            'Patch leaves do not cover the physical board')
    small = mesh.size < scale
    near_any_source = np.zeros(len(mesh.size), dtype=bool)
    require(np.any(small) and np.any(mesh.size > scale), 'Expected both local refinement and exterior coarse leaves')
    centre = mesh.centers * 1000
    low = mesh.origin * mesh.pitch * 1000
    high = low + mesh.size[:, None]*mesh.pitch*1000
    heaters = []
    for name, layer, x, y, w, h, _ in board['sources']:
        delta = np.abs(centre - [x, y]) - np.array([w, h])/2
        reach = max(16*coarse, .75*board['thick']+4*coarse)
        near_any_source |= np.max(delta, axis=1) <= reach + fine
        support = np.all((high > np.array([x-w/2, y-h/2])) &
                         (low < np.array([x+w/2, y+h/2])), axis=1)
        require(np.any(small & support), f'Heater {name} was skipped by local refinement')
        heaters.append(dict(name=name, layer=layer, centre_mm=[x, y], size_mm=[w, h],
                            fine_leaves_in_footprint=int((small & support).sum())))
    exterior = ~near_any_source
    require(exterior.any() and not np.any(small & exterior), 'Fine leaves appeared in the distant exterior')
    return dict(geometry_balance=True, ratio=scale, sampled_sources=heaters, verified_gaps=gap_checks(net, gaps),
                minimum_distant_side_mm=float(mesh.size[exterior].min()*fine),
                sub_input_pitch_area_mm2=float(mesh.area[small].sum()*1.e6), board_area_mm2=area)


class Hook:
    def __init__(self, board, gaps, expect_active):
        self.board = board
        self.gaps = gaps
        self.expect_active = expect_active
        self.report = {}

    def dc_input(self, d):
        return d

    def before_mesh(self, d, circuit):
        require(math.isclose(circuit.topology.pitch, self.board['rasterMM'], abs_tol=1.e-10),
                'DC copper raster changed')
        self.report['dc_pitch_mm'] = float(circuit.topology.pitch)

    def prepared(self, ctx, circuit):
        net = ctx['net']
        meta = ctx['info']['adaptive_mesh']
        status = meta.get('source_patch_detail', {})
        self.report['adaptive_patch'] = status
        self.report['dof_ratio'] = meta.get('dof_ratio')
        if self.expect_active is not None:
            require(bool(status.get('active')) == self.expect_active,
                    'Unexpected patch activation '+str(status))
        elif not status.get('active'):
            require(bool(status.get('reason')), 'Partial-pixel fallback needs an explanation')
        if status.get('active'):
            self.report.update(inspect_patch(net, self.board, self.gaps, status))
        require(hasattr(net, 'mesh'), 'Expected an adaptive solver on the fixture')
        mesh = net.mesh
        self.report.update(leaves=len(mesh.size), mesh_sha256=fingerprint(mesh.pitch, mesh.origin, mesh.size),
                           capacity_J_K=float(net.C.sum()))
        require(net.C.min() > 0 and np.isfinite(net.C).all(), 'Invalid heat capacity')
        columns = ctx['Q_unit_board']
        err_source = float(np.max(np.abs(np.asarray(columns.sum(axis=0))-1.)))
        err_joule = float(np.max(np.abs(np.asarray(circuit.mapping.sum(axis=0))-1.)))
        require(err_source <= GATES['projection_W'] and err_joule <= GATES['projection_W'] and
                np.min(circuit.mapping.data) >= 0., 'Source or Joule projection is not conservative')
        for i, (name, layer, *_params) in enumerate(self.board['sources']):
            plane = (int(layer)-1)*len(mesh.size)
            projected = columns[plane:plane+len(mesh.size), i].sum()
            require(abs(float(projected)-1.) <= GATES['projection_W'], 'Wrong thermal layer for '+name)
        self.report.update(source_column_error=err_source, joule_column_error=err_joule)

    def trial(self, ctx, load, result, summary):
        joule, watts = load.circuit.load(load.current, load.powered_state, load.ambient)
        total = sum(source[-1] for source in self.board['sources']) + watts
        require(summary['resolved'] and abs(result['balance']) <= GATES['balance_W'] and
                abs(result['power_W'][0]-total) <= GATES['balance_W'] and
                abs(joule.sum()-watts) <= GATES['projection_W'], 'Coupled steady heat balance failed')
        self.report.update(peak_C=float(summary['peak_C']), balance_W=float(result['balance']),
                           copper_W=float(watts), source_and_joule_W=float(total))


def run(case, enable_patch, expect_active):
    board, gaps = layout(case)
    if enable_patch:
        board['electrical']['adaptive_mesh']['source_patch_detail'] = True
    hook = Hook(board, gaps, expect_active)
    _run_electrical_impl(board, _verification=hook)
    require('balance_W' in hook.report, 'Coupled load was never solved')
    return hook.report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--case', choices=[c[0] for c in (*CASES, PARTIAL)])
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error('Choose a new report path')
    results = {}
    for case in (*CASES, PARTIAL):
        name, input_pitch, nx, ny, _ = case
        if args.case and args.case != name:
            continue
        baseline = run(case, False, False)
        patch = run(case, True, None if case == PARTIAL else True)
        if name == 'wide-heater':
            require(patch['dof_ratio'] >= .85, 'Dense, distinct patch regression was not exercised')
        if patch['adaptive_patch']['active']:
            require(patch['mesh_sha256'] != baseline['mesh_sha256'] and
                    patch['leaves'] > baseline['leaves'], 'Active patch did not refine the board')
        else:
            require(patch['mesh_sha256'] == baseline['mesh_sha256'] and
                    abs(patch['peak_C']-baseline['peak_C']) <= 1.e-9, 'Inactive patch changed the baseline solve')
        results[name] = dict(input_pitch_mm=input_pitch, board_wh_mm=[nx*input_pitch, ny*input_pitch],
                             board_wh_in_input_pixels=[nx, ny], baseline=baseline, patch=patch)
        print(name, json.dumps(results[name], allow_nan=False, ensure_ascii=False), flush=True)
    if not args.case:
        require({row['patch']['ratio'] for case, row in results.items() if case != PARTIAL[0]} == {2, 4},
                'Expected the fixtures to exercise both refinement ratios')
    if args.report:
        with args.report.open('x', encoding='utf-8') as file:
            json.dump(results, file, indent=2, allow_nan=False, ensure_ascii=False)
            file.write('\n')


if __name__ == '__main__':
    main()
