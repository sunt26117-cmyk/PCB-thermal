"""Plot six fixture windows from captured native V24 leaves. Runs no solver.

Pass legacy 100 um or local-patch 25 um NPZ captures using --base, --detail
and --patch. Each SVG compares the supplied cases across the four copper layers.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from verify_v24_accuracy import BOARD_SHA, GATES, fingerprint, require
from verify_v24_transfer import pad_areas
from verify_v24_windows import DIGEST, FIXTURE, NAMES, verify_inputs


PITCH_MM = .025
BOARD_MM = 100.
WINDOW_MM = 6.
PIXELS = round(WINDOW_MM / PITCH_MM)
STANDARD_SIDES = (25, 50, 100)
COLORS = ('#542887', '#2643a0', '#2874b4', '#64b4c5', '#b7d9bd', '#e2da9b', '#cab89d')


def _pitch_mm(data):
    pitch = np.asarray(data['pitch'], dtype=float) * 1000 if 'pitch' in data else None
    if 'pitch_mm' in data:
        millimetres = np.broadcast_to(np.asarray(data['pitch_mm'], dtype=float), (2,))
        require(pitch is None or np.allclose(pitch, millimetres, atol=1.e-12, rtol=0),
                'Conflicting capture pitch units')
        pitch = millimetres
    require(pitch is not None and pitch.shape == (2,) and np.isfinite(pitch).all(),
            'Expected two capture pitches in metres, or pitch_mm')
    scale = round(pitch[0] / PITCH_MM)
    require(scale > 0 and np.allclose(pitch, scale * PITCH_MM, atol=1.e-12, rtol=0),
            'Capture pitch must be a common integer multiple of 25 um')
    return scale * PITCH_MM, scale


def rectangular_owner(origin, size, limits):
    """Build exact native owners for a rectangular capture with dyadic leaves."""
    require(size.ndim == 1 and 0 < len(size) < np.iinfo(np.int32).max and
            origin.shape == (len(size), 2) and origin.dtype.kind in 'iu' and size.dtype.kind in 'iu',
            'Invalid integer leaf geometry')
    origin, size = origin.astype(np.int64, copy=False), size.astype(np.int64, copy=False)
    require(np.all((size > 0) & (size <= min(limits))) and np.all((size & (size - 1)) == 0) and
            np.all(origin >= 0) and np.all(origin <= limits - size[:, None]) and
            np.all(origin % size[:, None] == 0) and (size**2).sum() == math.prod(limits),
            'Invalid dyadic leaf placement or board area')
    nx, ny = limits
    owner = np.full((ny, nx), -1, dtype=np.int32)
    for side in np.unique(size):
        ids = np.flatnonzero(size == side)
        x, y = origin[ids].T // side
        h, w = ny // side, nx // side
        owner[:h*side, :w*side].reshape(h, side, w, side)[y, :, x, :] = ids[:, None, None]
    require(owner.min() >= 0, 'Leaf overlap or uncovered board area')
    return owner


def balance_summary(owner, size, pitch_mm):
    """Each positive-length shared XY edge is checked, on every shared mesh layer."""
    levels = np.zeros(len(size), dtype=np.int8)
    for side in np.unique(size):
        levels[size == side] = int(side).bit_length() - 1
    max_difference = segments = violations = 0
    for grid in (owner, owner.T):
        for start in range(0, len(grid), 128):
            a, b = grid[start:start+128, :-1], grid[start:start+128, 1:]
            segments += int(np.count_nonzero(a != b))
            delta = np.abs(levels[a] - levels[b])
            max_difference = max(max_difference, int(delta.max(initial=0)))
            violations += int(np.count_nonzero(delta > 1))
    return dict(pass_2_to_1=max_difference <= 1, max_face_level_difference=max_difference,
                shared_edge_length_mm=segments * pitch_mm,
                violating_edge_length_mm=violations * pitch_mm)


def _bins(side_um, weights, pixel_area):
    stats = {str(s): float(weights[side_um == s].sum() * pixel_area)
             for s in sorted(set(STANDARD_SIDES) | set(np.unique(side_um)))}
    area = float(weights.sum() * pixel_area)
    coarse = float(weights[side_um > 100].sum() * pixel_area)
    return dict(area_mm2=area, area_by_side_um=stats, area_coarser_than_100um_mm2=coarse,
                fraction_at_most_100um=(area - coarse)/area if area else None,
                fraction_at_most_50um=(stats['25'] + stats['50'])/area if area else None)


class Capture:
    """Temperature and Joule heat retain the solver's native leaf values."""

    def __init__(self, data, boxes, board_mm=BOARD_MM):
        require(str(data['board_sha256']) == BOARD_SHA and float(data['ambient_C']) == 25. and
                float(data['source_W']) == 6. and float(data['current_A']) == 10.,
                'Expected the captured 10 A, 6 x 1 W BLDC case')
        self.pitch, self.scale = _pitch_mm(data)
        domain = round(board_mm / self.pitch)
        require(math.isclose(domain * self.pitch, board_mm, abs_tol=1.e-10), 'Invalid capture extent')
        origin, size = data['origin'], data['size']
        owner = rectangular_owner(origin, size, (domain, domain))
        balance = balance_summary(owner, size, self.pitch)
        self.origin = origin.astype(np.int64, copy=False) * self.scale
        self.size = size.astype(np.int64, copy=False) * self.scale
        self.size_um = self.size * 25
        self.theta, self.joule = data['theta'], data['joule']
        n = len(self.size)
        require(self.theta.shape == (4, n) and np.isfinite(self.theta).all() and
                self.joule.shape == (7, n) and np.isfinite(self.joule).all() and self.joule.min() >= 0.,
                'Invalid captured leaf fields')
        self.ambient = float(data['ambient_C'])
        loss = float(data['copper_W'])
        self.peak = float(data['peak_C'])
        require(abs(self.joule.sum() - loss) <= GATES['projection_W'] and
                abs(self.theta.max() + self.ambient - self.peak) <= 1.e-8,
                'Captured Joule heat or native copper peak mismatch')
        self.windows = {name: self._window(owner, box[:2]) for name, box in boxes.items()}
        pitch_m = data['pitch'] if 'pitch' in data else np.full(2, self.pitch/1000)
        self.stats = dict(pitch_mm=self.pitch, leaves=n, peak_C=self.peak, ambient_C=self.ambient,
                          current_A=10., total_joule_W=loss, board_area_mm2=board_mm**2,
                          source_edge_detail=bool(data.get('source_edge_detail', False)),
                          state_sha256=fingerprint(origin, size, pitch_m, self.theta, self.joule),
                          **balance)
        for flag in ('source_patch_detail', 'source_patch_dense'):
            if flag in data:
                self.stats[flag] = bool(data[flag])
        for metric in ('balance_W', 'capacity_J_K'):
            if metric in data:
                value = float(data[metric])
                require(math.isfinite(value) and value >= 0., 'Invalid captured '+metric)
                self.stats[metric] = value
        self.stats['area'] = _bins(self.size_um, (self.size * PITCH_MM)**2, 1.)
        self.stats['leaves_by_side_um'] = {str(side): int((self.size_um == side).sum())
                                          for side in np.unique(self.size_um)}
        all_ids = np.arange(n)
        self.stats.update(self.thermal_stats(all_ids, (self.size * PITCH_MM)**2))

    def _window(self, owner, xy_mm):
        # Slice in native board coordinates first, then crop in the common 25 um frame.
        lo = np.rint(np.asarray(xy_mm) / PITCH_MM).astype(int)
        hi = lo + PIXELS
        require(np.allclose(lo * PITCH_MM, xy_mm, atol=1.e-10, rtol=0) and
                np.all(lo >= 0) and np.all(hi <= np.array(owner.shape[::-1]) * self.scale),
                'Fixture window outside board or off the 25 um grid')
        x, y = lo // self.scale
        x1, y1 = (hi + self.scale - 1) // self.scale
        dx, dy = lo % self.scale
        local = owner[y:y1, x:x1].repeat(self.scale, axis=0).repeat(self.scale, axis=1)
        local = local[dy:dy+PIXELS, dx:dx+PIXELS].copy()
        ids, counts = np.unique(local, return_counts=True)
        leaf_lo, leaf_hi = self.origin[ids], self.origin[ids] + self.size[ids, None]
        widths = np.minimum(hi, leaf_hi) - np.maximum(lo, leaf_lo)
        require(np.array_equal(widths.prod(1), counts) and counts.sum() == PIXELS**2,
                'Window owner counts disagree with leaf rectangles')
        return local, ids, counts * PITCH_MM**2

    def thermal_stats(self, ids, areas):
        thermal = []
        theta = self.theta[:, ids]
        areas_by_leaf = areas / (self.size[ids] * PITCH_MM)**2
        joule = self.joule[:, ids] @ areas_by_leaf
        for k, values in enumerate(theta):
            i = ids[values.argmax()]
            native = (self.origin[i] + self.size[i] / 2) * PITCH_MM
            thermal.append(dict(layer=k+1, peak_C=float(values.max() + self.ambient),
                                area_mean_C=float(np.average(values, weights=areas) + self.ambient),
                                native_peak_x_mm=float(native[0]), native_peak_y_mm=float(native[1]),
                                native_peak_leaf_side_um=int(self.size_um[i]), leaf_id=int(i)))
        return dict(copper_temperature_by_layer=thermal,
                    native_hotspot=max(thermal, key=lambda row: row['peak_C']),
                    joule_by_thermal_layer_W=joule.tolist())


def _bounded_gap(copper):
    """Bare runs of at most 16 pixels bounded by copper in the same row."""
    x = np.arange(copper.shape[-1])
    left = np.maximum.accumulate(np.where(copper, x, -PIXELS-1), axis=-1)
    right = np.minimum.accumulate(np.where(copper, x, 2*PIXELS)[..., ::-1], axis=-1)[..., ::-1]
    return ~copper & (right-left-1 <= 16)


def fixture_geometry(box, raw, vias):
    """Align top-down coverage with the bottom-up solver coordinates."""
    copper = raw[:, ::-1] >= 128
    edge = np.zeros_like(copper)
    seam_x = copper[:, :, :-1] != copper[:, :, 1:]
    seam_y = copper[:, :-1, :] != copper[:, 1:, :]
    edge[:, :, :-1] |= seam_x
    edge[:, :, 1:] |= seam_x
    edge[:, :-1, :] |= seam_y
    edge[:, 1:, :] |= seam_y
    gap = _bounded_gap(copper) | _bounded_gap(copper.swapaxes(1, 2)).swapaxes(1, 2)
    centres = (np.arange(PIXELS) + .5) * PITCH_MM
    hole = np.zeros((PIXELS, PIXELS), dtype=bool)
    for x, y, diameter, *_ in vias * 1000:
        hole |= (centres[None, :] - x)**2 + (centres[:, None] - y)**2 <= (diameter / 2)**2
    return dict(copper=copper, copper_edge=edge, narrow_fr4_gap=gap, hole=hole,
                top_source=pad_areas(box) / PITCH_MM**2)


def gradient_zones(capture, owner):
    """Find upper-tail native in-plane face gradients with a length-weighted P95."""
    fields = capture.theta[:, owner]
    side_mm = capture.size[owner] * PITCH_MM
    x_faces = owner[:, :-1] != owner[:, 1:]
    y_faces = owner[:-1, :] != owner[1:, :]
    x_values = np.abs(np.diff(fields, axis=2)) / ((side_mm[:, :-1] + side_mm[:, 1:]) / 2)
    y_values = np.abs(np.diff(fields, axis=1)) / ((side_mm[:-1, :] + side_mm[1:, :]) / 2)
    masks = np.zeros_like(fields, dtype=bool)
    thresholds = []
    for k, mask in enumerate(masks):
        sample = np.concatenate((x_values[k][x_faces], y_values[k][y_faces]))
        if not len(sample):
            thresholds.append(None)
            continue
        threshold = float(np.quantile(sample, .95, method='inverted_cdf'))
        x = x_faces & (x_values[k] >= threshold - 1.e-12*threshold) & (x_values[k] > 0)
        y = y_faces & (y_values[k] >= threshold - 1.e-12*threshold) & (y_values[k] > 0)
        mask[:, :-1] |= x
        mask[:, 1:] |= x
        mask[:-1, :] |= y
        mask[1:, :] |= y
        thresholds.append(threshold)
    return masks, thresholds


def window_stats(capture, name, geometry, gradient):
    owner, ids, areas = capture.windows[name]
    side = capture.size_um[owner]
    result = dict(intersecting_leaves=len(ids), area=_bins(side, np.ones_like(side), PITCH_MM**2),
                  **capture.thermal_stats(ids, areas))
    result['source_assumed_W_by_copper_layer'] = [1., 0., 0., 0.]
    source = geometry['top_source']
    result['top_source'] = _bins(side, source, PITCH_MM**2)
    result['top_source_non_copper'] = _bins(side, source * ~geometry['copper'][0], PITCH_MM**2)
    result['holes'] = _bins(side, geometry['hole'], PITCH_MM**2)
    result['features_by_copper_layer'] = [
        dict(layer=k+1, **{label: _bins(side, weights, PITCH_MM**2) for label, weights in
                          (('copper_edge', geometry['copper_edge'][k]),
                           ('narrow_fr4_gap', geometry['narrow_fr4_gap'][k]),
                           ('heat_flow_proxy', gradient[k]))})
        for k in range(4)]
    return result


def _peak_delta(before, after):
    dx = after['native_peak_x_mm'] - before['native_peak_x_mm']
    dy = after['native_peak_y_mm'] - before['native_peak_y_mm']
    return dict(peak_delta_K=after['peak_C'] - before['peak_C'],
                dx_mm=dx, dy_mm=dy, distance_xy_mm=math.hypot(dx, dy))


def compare_windows(before, after, name, lo, stats_before, stats_after):
    a = before.theta[:, before.windows[name][0]]
    b = after.theta[:, after.windows[name][0]]
    delta = b - a
    layers = []
    for k, field in enumerate(delta):
        y, x = np.unravel_index(np.abs(field).argmax(), field.shape)
        layers.append(dict(layer=k+1, p95_abs_K=float(np.percentile(np.abs(field), 95)),
                           max_abs_K=float(np.abs(field).max()),
                           at_max=dict(x_mm=float(lo[0] + (x+.5)*PITCH_MM),
                                       y_mm=float(lo[1] + (y+.5)*PITCH_MM),
                                       before_C=float(a[k, y, x] + before.ambient),
                                       after_C=float(b[k, y, x] + after.ambient)),
                           **_peak_delta(stats_before['copper_temperature_by_layer'][k],
                                         stats_after['copper_temperature_by_layer'][k])))
    def area_changes(a, b):
        sizes = set(a['area_by_side_um']) | set(b['area_by_side_um'])
        return {s: b['area_by_side_um'].get(s, 0.) - a['area_by_side_um'].get(s, 0.)
                for s in sorted(sizes, key=int)}

    coverage = {key: area_changes(stats_before[key], stats_after[key])
                for key in ('area', 'top_source', 'top_source_non_copper', 'holes')}
    coverage['by_copper_layer'] = [
        dict(layer=k+1, **{key: area_changes(a[key], b[key])
                          for key in ('copper_edge', 'narrow_fr4_gap', 'heat_flow_proxy')})
        for k, (a, b) in enumerate(zip(stats_before['features_by_copper_layer'],
                                       stats_after['features_by_copper_layer']))]
    return dict(p95_abs_K=float(np.percentile(np.abs(delta), 95)), max_abs_K=float(np.abs(delta).max()),
                layers=layers, signed_coverage_change_mm2_by_side_um=coverage,
                **_peak_delta(stats_before['native_hotspot'], stats_after['native_hotspot']))


def _filled_mask(mask, color, opacity):
    """Join runs on each row into one SVG path in bottom-up 25 um coordinates."""
    edges = np.diff(mask.astype(np.int8), axis=1, prepend=0, append=0)
    starts = np.argwhere(edges == 1)
    ends = np.argwhere(edges == -1)
    if not len(starts):
        return ''
    path = ''.join(f'M{x},{y}h{end-x}v1h-{end-x}z' for (y, x), (_, end) in zip(starts, ends))
    return f'<path d="{path}" fill="{color}" opacity="{opacity}"/>'


def _copper_outline(mask):
    v = np.argwhere(mask[:, 1:] != mask[:, :-1])
    h = np.argwhere(mask[1:, :] != mask[:-1, :])
    path = ''.join(f'M{x+1},{y}v1' for y, x in v) + ''.join(f'M{x},{y+1}h1' for y, x in h)
    return f'<path d="{path}" fill="none" stroke="#153041" stroke-width=".72"/>'


def _size_color(side_um):
    return COLORS[min((side_um // 25).bit_length() - 1, len(COLORS) - 1)]


def _plot(name, captures, box, geometry, gradient, vias, gradient_case):
    size, gap, margin, top = 240, 36, 62, 106
    w, h = max(670, margin + (size+gap)*len(captures)), top + (size+gap)*4 + 60
    xlabel, ylabel = box[:2]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
           f'<title>{name} native V24 leaves across four copper layers</title>',
           f'<rect width="{w}" height="{h}" fill="#fbfcfd"/>',
           '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#182b39} .small{font-size:11px}</style>',
           f'<text x="{margin}" y="32" font-size="24" font-weight="650">{name} native quadtree leaves</text>',
           (f'<text x="{margin}" y="55" font-size="13">Board X {xlabel:g}–{xlabel+6:g} mm · '
            f'Y {ylabel:g}–{ylabel+6:g} mm · lower left origin</text>'),
           (f'<text x="{margin}" y="73" font-size="12">25 µm fixture Gerber overlays · '
            f'gradient mask from {gradient_case}</text>'),
           f'<defs><clipPath id="window"><rect width="{size}" height="{size}"/></clipPath>']
    for label, capture in captures.items():
        _, ids, _ = capture.windows[name]
        xy = capture.origin[ids] - np.rint(box[:2] / PITCH_MM).astype(int)
        out.append(f'<g id="mesh-{label}">')
        for side in np.unique(capture.size[ids]):
            cells = xy[capture.size[ids] == side]
            path = ''.join(f'M{x},{y}h{side}v{side}h-{side}z' for x, y in cells)
            out.append(f'<path d="{path}" fill="{_size_color(int(side)*25)}" fill-opacity=".75" '
                       'stroke="#243846" stroke-opacity=".40" stroke-width=".34"/>')
        out.append('</g>')
    for k, copper in enumerate(geometry['copper']):
        out.extend([f'<g id="overlay-{k}">', _filled_mask(copper, '#e6f7fa', .17),
                    _filled_mask(geometry['narrow_fr4_gap'][k], '#f8a939', .88),
                    _filled_mask(gradient[k], '#f90066', .82), _copper_outline(copper)])
        for x, y, diameter, *_ in vias * 1000 / PITCH_MM:
            out.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{diameter/2:.3f}" '
                       'fill="#fcfcfc" stroke="#273a43" stroke-width=".85"/>')
        if k == 0:
            _, _, x, y, sw, sh = box / PITCH_MM
            out.append(f'<rect x="{x-sw/2:.3f}" y="{y-sh/2:.3f}" width="{sw:.3f}" height="{sh:.3f}" '
                       'fill="none" stroke="#17182d" stroke-width="1.45" stroke-dasharray="4 2"/>')
        out.append('</g>')
    out.append('</defs>')
    for j, label in enumerate(captures):
        x = margin + j*(size+gap)
        out.append(f'<text x="{x}" y="{top-12}" font-size="16" font-weight="650">{label.capitalize()}</text>')
        for k in range(4):
            y = top + k*(size+gap)
            if j == 0:
                out.append(f'<text x="20" y="{y+15}" font-size="13">Cu {k+1}</text>')
            out.extend([f'<g transform="translate({x} {y+size}) scale(1 -1)" clip-path="url(#window)">',
                        f'<use href="#mesh-{label}"/><use href="#overlay-{k}"/></g>',
                        f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="none" stroke="#31465a"/>',
                        f'<text class="small" x="{x}" y="{y+size+15}">{xlabel:g}</text>',
                        f'<text class="small" x="{x+size}" y="{y+size+15}" text-anchor="end">{xlabel+6:g} mm</text>'])
            if j == 0:
                out.extend([f'<text class="small" x="{x-5}" y="{y+size}" text-anchor="end">{ylabel:g}</text>',
                            f'<text class="small" x="{x-5}" y="{y+4}" text-anchor="end">{ylabel+6:g}</text>'])
    sides = {int(side) for cap in captures.values() for side in np.unique(cap.size_um[cap.windows[name][1]])}
    y = top + (size+gap)*4 + 2
    out.append(f'<text class="small" x="{margin}" y="{y+12}">Leaf side</text>')
    for j, side in enumerate(sorted(sides | set(STANDARD_SIDES))):
        x = margin + 62 + j*62
        out.append(f'<rect x="{x}" y="{y}" width="13" height="13" fill="{_size_color(side)}" opacity=".75"/>'
                   f'<text class="small" x="{x+17}" y="{y+11}">{side} µm</text>')
    y += 24
    for j, (label, color) in enumerate((('Copper edge', '#153041'), ('Narrow FR-4 gap', '#f8a939'),
                                        ('Drill', '#fcfcfc'), ('Heat source', '#17182d'),
                                        ('High |∇T|', '#f90066'))):
        x = margin + j*120
        out.append(f'<rect x="{x}" y="{y}" width="13" height="13" fill="{color}" stroke="#31465a" '
                   f'stroke-width=".6"/><text class="small" x="{x+17}" y="{y+11}">{label}</text>')
    return '\n'.join(out) + '\n</svg>\n'


def study(paths, output):
    with np.load(FIXTURE, allow_pickle=False) as fixture:
        verify_inputs(fixture)
        boxes = {name: fixture[name+'_box'] for name in NAMES}
        captures = {}
        for label, path in paths.items():
            with np.load(path, allow_pickle=False) as data:
                captures[label] = Capture(data, boxes)
        # Prefer the later capture if two have the same minimum geometry pitch.
        gradient_case = min(reversed(captures), key=lambda label: captures[label].pitch)
        gradient_cap = captures[gradient_case]
        boards = {label: cap.stats for label, cap in captures.items()}
        report = dict(status='mesh_geometry_diagnostic', formal_pass=False, fixture_sha256=DIGEST,
                      board_sha256=BOARD_SHA, boards=boards, windows={},
                      all_boards_pass_2_to_1=all(row['pass_2_to_1'] for row in boards.values()),
                      board_comparisons={},
                      methods=dict(
                          coordinates='Board-local millimetres, +Y up. Source and window positions use fixture boxes.',
                          leaf_area='Clip native leaves to each window. Source shares use exact rectangle overlap.',
                          copper_edge='Common 25 um fixture Gerber coverage for all captures. Coverage >=128 is '
                          'copper. Each side of a four-neighbour transition is marked.',
                          narrow_fr4_gap='Bare runs up to 400 um bounded by copper horizontally or vertically.',
                          holes='Drill disks from fixture. Region area counts 25 um pixel centres inside each disk.',
                          heat_flow_proxy='On each copper-plane temperature field, estimate in-plane |ΔT| divided by '
                          'normal centre spacing. Length-weighted P95 over shared edges within each window. Mark both '
                          '25 um pixel rows adjacent to positive gradients at or above P95. Conductivity, interface '
                          'apertures and through-thickness flow are unavailable in the captures. Values are K/mm.',
                          gradient_case=gradient_case,
                          temperature_comparison='Piecewise native leaf values at matching 25 um pixel centres. '
                          'Hotspot coordinates are the original native leaf centres, including clipped leaves.',
                          joule_layers='Capture rows 1–4 are copper planes and rows 5–7 are dielectric layers in '
                          'stack order. Joule W is apportioned by leaf area in each window.'))
        output.mkdir(parents=True)
        comparisons = [(a, b) for i, a in enumerate(captures) for b in tuple(captures)[i+1:]]
        for a, b in comparisons:
            before, after = boards[a], boards[b]
            report['board_comparisons'][f'{a}_to_{b}'] = dict(
                **_peak_delta(before['native_hotspot'], after['native_hotspot']),
                layers=[dict(layer=i+1, **_peak_delta(x, y)) for i, (x, y) in enumerate(
                    zip(before['copper_temperature_by_layer'], after['copper_temperature_by_layer']))])
        for name, box in boxes.items():
            vias = fixture[name+'_vias']
            geom = fixture_geometry(box, fixture[name+'_raw'], vias)
            gradient, threshold = gradient_zones(gradient_cap, gradient_cap.windows[name][0])
            stats = {label: window_stats(capture, name, geom, gradient) for label, capture in captures.items()}
            row = dict(bounds_mm=[*box[:2], *(box[:2] + WINDOW_MM)],
                       source_center_size_mm=[*(box[:2]+box[2:4]), *box[4:]],
                       drill_count=len(vias), heat_flow_proxy_p95_K_per_mm_by_layer=threshold,
                       boards=stats, map=f'{name}.svg', comparisons={})
            for a, b in comparisons:
                row['comparisons'][f'{a}_to_{b}'] = compare_windows(
                    captures[a], captures[b], name, box[:2], stats[a], stats[b])
            report['windows'][name] = row
            (output / row['map']).write_text(_plot(name, captures, box, geom, gradient, vias, gradient_case),
                                              encoding='utf-8')
    with (output / 'leaf-maps.json').open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--detail', type=Path)
    parser.add_argument('--patch', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output directory')
    paths = {label: path for label in ('base', 'detail', 'patch')
             if (path := getattr(args, label)) is not None}
    report = study(paths, args.out)
    for label, case in report['boards'].items():
        print(f"{label}: {case['leaves']:,} leaves, {case['peak_C']:.6f} C, "
              f"max 2:1 level difference {case['max_face_level_difference']}")
    return 0 if report['all_boards_pass_2_to_1'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
