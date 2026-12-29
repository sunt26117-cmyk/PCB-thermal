"""One-way V24 diagnostic at 10 A, driven by an actual coupled board state.

Never use a local temperature match as a full-board or ampacity certificate.
The two local grids share the exact same copper rim and frozen Joule power.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from pcbthermal.raster_topology import RasterTopology
from verify_v24_accuracy import BOARD_SHA, GATES, Unverified, fingerprint, payload, require
from verify_v24_patch import pixel_metrics, run_grid
from verify_v24_windows import DIGEST, FIXTURE, NAMES, verify_inputs, window_problem


def capture(path, detail=False, *, patch=False, dense=False):
    """Optional production run. Keep only leaf geometry, copper rise and heat."""
    from electrical.coupling import _run_electrical_impl

    class Hook:
        fields = None

        def dc_input(self, d):
            return d

        def before_mesh(self, d, circuit):
            pass

        def prepared(self, ctx, circuit):
            require(np.max(np.abs(np.asarray(circuit.mapping.sum(0))-1)) <= 1.e-10 and
                    circuit.mapping.data.min() >= 0, 'Invalid power map')
            status = ctx['info']['adaptive_mesh'].get('source_edge_detail', {})
            require(bool(status.get('active')) == detail, 'Different source edge refinement')
            meta = ctx['info']['adaptive_mesh']
            if patch:
                state = meta.get('source_patch_detail', {})
                print('Patch', state, flush=True)
                require(state.get('active') and state.get('dense') == dense, 'Source patch inactive')
                field = ctx['net'].mesh.raster_topology.raw
                with np.load(FIXTURE, allow_pickle=False) as fixture:
                    verify_inputs(fixture)
                    for name in NAMES:
                        x, y = np.rint(fixture[name+'_box'][:2]*40).astype(int)
                        require(np.array_equal(field[:, y:y+240, x:x+240],
                                               fixture[name+'_raw'][:, ::-1]), name+' artwork mismatch')
            print('Whole-board mesh', len(ctx['net'].mesh.size), status, flush=True)

        def trial(self, ctx, load, result, summary):
            net = ctx['net']
            require(self.fields is None and hasattr(net, 'mesh') and summary['resolved'] and
                    result['balance'] <= GATES['balance_W'], 'Unresolved or non-adaptive board')
            heat, watts = load.circuit.load(load.current, load.powered_state, load.ambient)
            require(abs(result['power_W'][0] - 6. - watts) <= GATES['balance_W'] and
                    abs(watts-load.last_power) <= GATES['balance_W'], 'Unbalanced endpoint')
            mesh = net.mesh
            self.fields = dict(origin=mesh.origin, size=mesh.size, pitch=mesh.pitch,
                               theta=load.powered_state[:net.board_size].reshape(4, -1),
                               joule=heat.reshape(net.nl, -1), ambient_C=load.ambient,
                               current_A=load.current, copper_W=watts, peak_C=summary['peak_C'],
                               source_W=6., board_sha256=BOARD_SHA, source_edge_detail=detail,
                               source_patch_detail=patch, source_patch_dense=dense,
                               balance_W=result['balance'], capacity_J_K=float(net.C.sum()),
                               drop_mV=load.last_drop, iterations=result['nonlinear_log']['iterations'])
            print('Endpoint', summary['peak_C'], 'C', watts, 'W', load.last_drop, 'mV',
                  'balance', result['balance'], 'W', flush=True)

    d = payload('full', 'smart', None)
    d['nonlinear']['tLimitC'] = 150.
    d['rasterMM'] = d['electrical']['pixel_mm'] = .1
    d['electrical']['adaptive_mesh'].update(max_level=1, halo=2, load_focus=False, source_edge_detail=detail)
    if patch:
        d['electrical']['adaptive_mesh'].update(source_patch_detail=True, source_patch_dense=dense)
    hook = Hook()
    _run_electrical_impl(d, _verification=hook)
    require(hook.fields is not None, 'No resolved trial to capture')
    Parent(hook.fields)
    with path.open('xb') as output:
        np.savez(output, **hook.fields)


def owner_grid(origin, size, n):
    """Exact integer cell ownership in a complete square, indexed [y, x]."""
    require(size.ndim == 1 and origin.shape == (len(size), 2) and
            size.dtype.kind == 'i' and origin.dtype.kind == 'i' and
            np.all(np.isin(size, (1, 2, 4, 8, 16, 32))) and
            np.all(origin >= 0) and np.all(origin <= n - size[:, None]) and
            (size.astype(np.int64)**2).sum() == n*n, 'Invalid leaf extents')
    owner = np.full((n, n), -1, dtype=np.int32)
    for s in np.unique(size):
        ids, = np.nonzero(size == s)
        x, y = origin[ids].T
        for j in range(s):
            for i in range(s):
                owner[y+j, x+i] = ids
    # With total area equal to n*n, any overlap also leaves a hole.
    require(owner.min() >= 0, 'Overlapping leaves or uncovered cells')
    return owner


class Parent:
    """Read board-aligned 25, 50 or 100 um fields without display interpolation."""

    def __init__(self, data):
        require(str(data['board_sha256']) == BOARD_SHA and float(data['ambient_C']) == 25.
                and float(data['source_W']) == 6. and float(data['current_A']) == 10.,
                'Expected the 10 A, 6 x 1 W BLDC case')
        self.origin, self.size = data['origin'], data['size']
        pitch = data['pitch']
        require(pitch.shape == (2,) and np.isfinite(pitch).all() and pitch.min() > 0,
                'Invalid pitch')
        self.scale = round(float(pitch[0])/.000025)
        require(self.scale in (1, 2, 4) and np.allclose(pitch, self.scale*.000025, atol=1e-16, rtol=0),
                'Unexpected parent pitch')
        self.owner = owner_grid(self.origin, self.size, 4000//self.scale)
        self.theta, self.q = data['theta'], data['joule']
        n = len(self.size)
        require(self.theta.shape == (4, n) and np.isfinite(self.theta).all() and self.theta.min() > 0.
                and self.q.shape == (7, n) and np.isfinite(self.q).all() and self.q.min() >= 0.,
                'Invalid parent fields')
        loss = float(data['copper_W'])
        peak = float(data['peak_C'])
        require(abs(self.q.sum()-loss) <= GATES['projection_W'] and
                abs(self.theta.max()+25-peak) <= 1.e-8, 'Parent power or peak mismatch')
        self.info = dict(board_sha256=BOARD_SHA, leaves=n, rows=self.q.size, peak_C=peak,
                         current_A=10., ambient_C=25., copper_W=loss, source_W=6.,
                         source_edge_detail=bool(data.get('source_edge_detail', False)),
                         pitch_um=25*self.scale, source_patch_detail=bool(data.get('source_patch_detail')),
                         leaves_by_um={str(25*self.scale*s): int(np.count_nonzero(self.size == s))
                                       for s in np.unique(self.size)},
                         power_error_W=abs(float(self.q.sum())-loss),
                         state_sha256=fingerprint(self.origin, self.size, pitch, self.theta, self.q))
        for key in ('balance_W', 'drop_mV', 'capacity_J_K', 'iterations'):
            if key in data:
                self.info[key] = float(data[key])

    def window(self, x0, y0):
        pos = np.array([x0, y0])*40/self.scale
        lo = np.rint(pos).astype(int)
        x, y = lo
        side = 240//self.scale
        require(np.allclose(lo, pos, atol=1.e-10, rtol=0) and
                min(x, y) >= 0 and max(x, y)+side <= len(self.owner), 'Window not aligned to parent')
        owner = self.owner[y:y+side, x:x+side].repeat(self.scale, 0).repeat(self.scale, 1)
        # Independent intersection on leaf rectangles, including partial cuts.
        width = np.minimum(self.origin+self.size[:, None], lo+side) - np.maximum(self.origin, lo)
        overlap = np.maximum(width, 0).prod(1)
        require(overlap.sum() == side**2, 'Window coverage mismatch')
        by_layer = self.q @ (overlap / self.size**2)
        heat = self.q[:, owner] / (self.scale*self.size[owner])**2
        return Window(self.theta[:, owner], heat, by_layer, owner)


class NativeRim(RasterTopology):
    """Local control only. Give both discretisations identical pin locations."""

    def refinement_targets(self, *args, **kwargs):
        target = super().refinement_targets(*args, **kwargs).copy()
        target[[0, -1], :] = target[:, [0, -1]] = 2
        return target


class Window:
    def __init__(self, theta, heat, by_layer, owner):
        self.theta = theta
        self.heat = heat
        self.by_layer = by_layer
        self.owner = owner
        self.error = 0.
        self.audit(heat.reshape(7, -1))

    def audit(self, q):
        delta = np.abs(q.sum(axis=1)-self.by_layer).sum()
        require(delta <= GATES['projection_W'], 'Window heat transfer error')
        self.error = max(self.error, float(delta))

    def __call__(self, mesh, edge):
        # Transfer the trace only. The interior reference is never initialised
        # from the parent solution, and all dielectric nodes remain free.
        if mesh is None:
            ids = edge
            heat = self.heat.reshape(7, -1)
        else:
            require(np.allclose(mesh.pitch, .000025, rtol=0, atol=1.e-16) and
                    np.all(mesh.size[edge] == 1), 'Non-native rim')
            x, y = mesh.origin[edge].T
            ids = 240*y+x
            bins = owner_grid(mesh.origin, mesh.size, 240).ravel()
            heat = np.array([np.bincount(bins, weights=layer.ravel(), minlength=len(mesh.size))
                             for layer in self.heat])
        y, x = np.divmod(ids, 240)
        require(len(np.unique(ids)) == len(ids) == 4*239 and
                np.all((x == 0) | (y == 0) | (x == 239) | (y == 239)), 'Different copper pins')
        self.audit(heat)
        return self.theta.reshape(4, -1)[:, ids], heat

    def metrics(self, field, reference, origin):
        result = pixel_metrics(field, reference, origin)
        diff = field-reference
        _, index, count = np.unique(self.owner.ravel(), return_inverse=True, return_counts=True)
        mean = [np.bincount(index, weights=layer.ravel())/count for layer in diff]
        core = np.s_[:, 40:-40, 40:-40]
        result.update(max_clipped_parent_leaf_K=float(np.abs(mean).max()),
                      max_inner_4mm_K=float(np.abs(diff[core]).max()),
                      peak_delta_K=abs(float(field.max()-reference.max())))
        return result


def pad_areas(box):
    """Exact overlap in mm² with each thermal pixel of the diagnostic raster."""
    _, _, x, y, w, h = box
    a = np.arange(240)*.025

    def overlap(c, width):
        return np.maximum(0., np.minimum(a+.025, c+width/2) - np.maximum(a, c-width/2))

    pad = np.outer(overlap(y, h), overlap(x, w))
    require(abs(pad.sum()-w*h) < 1.e-10, 'Pad area mismatch')
    return pad


def annotate_geometry(records, name, row):
    """Locate errors on the original Gerber, without changing heater power."""
    box = records[name+'_box']
    pad = pad_areas(box)
    # The fixture carries top-down coverage. Mesh and spatial metrics are y-up.
    foil = records[name+'_raw'][:, ::-1] >= 128
    row['source_non_copper_fraction'] = float(pad[~foil[0]].sum()/pad.sum())
    for key in ('parent', 'updated', 'baseline', 'detail'):
        if key not in row:
            continue
        at = row[key]['pixel_worst_at']
        x, y = int((at['x_mm']-box[0])*40), int((at['y_mm']-box[1])*40)
        plane = foil[at['layer']-1]
        at.update(copper=bool(plane[y, x]), heated_mm2=float(pad[y, x]) if at['layer'] == 1 else 0.,
                  copper_centre_distance_um=float(distance_transform_edt(~plane)[y, x]*25)
                  if plane.any() else None)


def parent_metrics(parent, window, truth, box):
    x0, y0, x, y, w, h = box
    actual = window.metrics(window.theta, truth, (x0, y0))
    actual.update(peak_C=float(window.theta.max()+25))
    side = 25*parent.scale*parent.size[window.owner]
    actual['area_by_um'] = {str(s): float(np.mean(side == s)) for s in np.unique(side)}
    pad = pad_areas(box)
    actual['pad_by_um'] = {str(s): float(pad[side == s].sum()/(w*h)) for s in np.unique(side)}
    actual['pad_max_K'] = float(np.max(abs(window.theta[0]-truth[0])[pad > 0]))
    return actual


def compare(parent, records, d, name, alternative):
    box = records[name+'_box']
    x0, y0, x, y, w, h = box
    expected = [name, 1, x0+x, y0+y, w, h, 1.]
    intersecting = [r for r in d['sources']
                    if abs(r[2]-x0-3) < 3+r[4]/2 and abs(r[3]-y0-3) < 3+r[5]/2]
    require(len(intersecting) == 1 and intersecting[0][0] == name and
            np.allclose(intersecting[0][1:], expected[1:], atol=1.e-10, rtol=0) and
            min(x-w/2, y-h/2, 6-x-w/2, 6-y-h/2) >= 0, 'Unexpected source in '+name)
    p = window_problem(records, d, name)
    window = parent.window(x0, y0)
    ref, _, truth = run_grid(p, None, .025, transfer=window)
    ref.pop('target_C')
    actual = parent_metrics(parent, window, truth, box)
    result = dict(bounds_mm=[x0, y0, x0+6, y0+6], vias=len(p.vias),
                  reference=ref, parent=actual, joule_by_layer_W=window.by_layer.tolist())
    if alternative is not None:
        other = alternative.window(x0, y0)
        ref2, _, truth2 = run_grid(p, None, .025, transfer=other)
        ref2.pop('target_C')
        improved = parent_metrics(alternative, other, truth2, box)
        # A second coupled run changes both the boundary and the DC loss.
        # Compare with its own reference and with the original frozen one.
        loc = np.unravel_index(abs(window.theta-truth).argmax(), truth.shape)
        at = dict(actual_C=float(window.theta[loc]+25), reference_C=float(truth[loc]+25),
                  updated_C=float(other.theta[loc]+25), updated_reference_C=float(truth2[loc]+25),
                  updated_error_K=abs(float(other.theta[loc]-truth2[loc])),
                  updated_frozen_error_K=abs(float(other.theta[loc]-truth[loc])))
        updated_frozen = other.metrics(other.theta, truth, (x0, y0))
        result.update(updated=improved, updated_reference=ref2, at_parent_worst=at,
                      updated_projection_error_W=other.error, updated_frozen=updated_frozen,
                      updated_joule_by_layer_W=other.by_layer.tolist(),
                      reference_change_K=float(np.max(abs(truth2-truth))))
    for key in ('baseline', 'detail'):
        row, _, field = run_grid(p, None, .1, True, source_edge_detail=(key == 'detail'),
                                 transfer=window, raster_topology=NativeRim(p))
        row.pop('target_C')
        row.update(window.metrics(field, truth, (x0, y0)))
        row.update(capacity_relative=abs(row['capacity_J_K']/ref['capacity_J_K']-1))
        require(row['capacity_relative'] <= GATES['capacity_relative'], name+' lost capacity')
        if key == 'detail':
            require(row['detail']['active'], name+' local source detail inactive')
        result[key] = row
    result['projection_error_W'] = window.error
    annotate_geometry(records, name, result)
    return result


def study(board, other_board=None):
    d = payload('full', 'fine', 150.)
    with np.load(board, allow_pickle=False) as data:
        parent = Parent(data)
    alternative = None
    if other_board:
        with np.load(other_board, allow_pickle=False) as data:
            alternative = Parent(data)
        require(not parent.info['source_edge_detail'] and alternative.info['source_edge_detail'],
                'Expected baseline first, then source edge detail')
    cases = {}
    with np.load(FIXTURE, allow_pickle=False) as records:
        verify_inputs(records)
        for name in NAMES:
            row = cases[name] = compare(parent, records, d, name, alternative)
            update = f" -> {row['updated']['pixel_max_K']:.6f} K" if alternative else ''
            print(f"{name}  parent {row['parent']['pixel_max_K']:.6f} K{update}  "
                  f"local {row['baseline']['pixel_max_K']:.6f} -> {row['detail']['pixel_max_K']:.6f} K  "
                  f"Joule {row['reference']['joule_W']:.9g} W", flush=True)
    def matches(key):
        return all(row[key]['pixel_max_K'] <= GATES['maximum_K'] and
                   row[key]['peak_delta_K'] <= GATES['native_peak_K'] for row in cases.values())
    return dict(status='one_way_diagnostic_only', formal_pass=False, ampacity_verified=False,
                parent_matches_windows=matches('parent'), local_detail_matches_windows=matches('detail'),
                updated=alternative.info if alternative else None,
                updated_matches_windows=matches('updated') if alternative else None,
                parent=parent.info, fixture_sha256=DIGEST, cases=cases)


def self_test():
    """A partial leaf at each corner exposes x/y swaps and incorrect scaling."""
    from types import SimpleNamespace
    p = Parent.__new__(Parent)
    p.scale = 4
    p.size = np.full(125**2, 8)
    p.origin = 8*np.indices((125, 125)).reshape(2, -1).T[:, ::-1]
    p.owner = owner_grid(p.origin, p.size, 1000)
    p.theta = np.broadcast_to(p.origin[:, 0]+2*p.origin[:, 1], (4, len(p.size)))
    p.q = np.zeros((7, len(p.size)))
    # Window [10,70) x [20,80) parent pixels, hence 6x4 and 6x8 intersections.
    p.q[0, 2*125+1] = 1.
    p.q[3, 9*125+8] = 2.
    window = p.window(1., 2.)
    np.testing.assert_allclose(window.by_layer, [.375, 0, 0, 1.5, 0, 0, 0], atol=0., rtol=0.)
    require(window.theta[0, 0, 0] == 40. and window.theta[0, -1, -1] == 208., 'Axes reversed')
    y, x = np.indices((240, 240))
    edge, = np.where(((x == 0) | (x == 239) | (y == 0) | (y == 239)).ravel())
    # A permutation checks that boundary traces follow leaf IDs.
    mesh = SimpleNamespace(origin=np.column_stack((x.ravel(), y.ravel()))[::-1],
                           pitch=np.full(2, .000025), size=np.ones(x.size, int))
    rim, heat = window(mesh, x.size-1-edge)
    np.testing.assert_array_equal(rim, window(None, edge)[0])
    np.testing.assert_array_equal(heat[:, ::-1], window.heat.reshape(7, -1))
    broken = p.origin.copy()
    broken[1] = broken[0]
    try:
        owner_grid(broken, p.size, 1000)
    except Unverified:
        return
    raise AssertionError('Overlap and hole were not rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', type=Path)
    parser.add_argument('--other-board', type=Path, help='Also test source edge detail on the whole board')
    parser.add_argument('--capture', action='store_true', help='Run and save new board field(s), then exit')
    parser.add_argument('--self-test', action='store_true', help='Check the transfer without any board solve')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--source-patch', choices=('normal', 'dense'), help='Capture one hybrid board')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print('Window transfer self-test passed')
        if not (args.board or args.other_board or args.capture or args.report):
            raise SystemExit(0)
    if not args.board:
        parser.error('--board is required')
    if args.source_patch and (not args.capture or args.other_board):
        parser.error('--source-patch requires --capture and a single output path')
    if args.capture:
        if args.report or args.board == args.other_board or any(
                p and p.exists() for p in [args.board, args.other_board]):
            parser.error('Capture requires new, distinct board paths and no report')
        capture(args.board, bool(args.source_patch), patch=bool(args.source_patch),
                dense=args.source_patch == 'dense')
        if args.other_board:
            capture(args.other_board, True)
        raise SystemExit(0)
    if args.report and args.report.exists():
        parser.error('Supply a new report path')
    report = study(args.board, args.other_board)
    if args.report:
        with args.report.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
