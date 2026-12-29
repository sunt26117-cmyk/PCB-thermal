"""Measure V24 source footprints on the top Gerber, without a thermal solve.

Run without arguments to audit the fixture. --report writes a new JSON file.
--check compares a previous report to a fresh extraction.
"""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import shapely as s

from pcbthermal import gerber
from signal_integrity import geometry, geometry_artwork
from verify_v24_accuracy import BOARD, BOARD_SHA, MOS, payload, require


def flashes(layer):
    require(not layer.negative, 'Expected positive artwork')
    result = []
    for i, op in enumerate(layer.ops):
        if op[:2] == ('flash', True):
            _, x, y = op[2]
            result.append((i, x, y, geometry_artwork.primitive(op)))
    return result


def match(sites, x, y, pin):
    hits = [f for f in sites if math.hypot(f[1]-x, f[2]-y) <= .001]
    require(len(hits) == 1, f'{pin}: D03 centre missing or ambiguous')
    return hits[0]


def pads(ref, part, board, top, paste, source):
    """Use the actual flash extents, never the flying probe's rounded position."""
    require(not part['bottom'], f'{ref}: expected a top-side MOS')
    rows = {}
    for number, x, y, net in part['pins']:
        pin = f'{ref}_{number}'
        require(number not in rows and any(p['id'] == pin and p['layer'] == 0
                for p in board['pins'].get(net, ())), f'{pin}: unverified network {net}')
        index, cx, cy, pad = match(top, x, y, pin)
        opening, _, _, paste_pad = match(paste, x, y, pin)
        require(pad.equals(paste_pad) and pad.equals(pad.envelope), f'{pin}: different copper/paste pad')
        require(pad.difference(board['nets'][net][0]).area < 1e-8, f'{pin}: pad not fully on {net}')
        x0, y0, x1, y1 = pad.bounds
        rows[number] = dict(net=net, copper_op=index, paste_op=opening, center_mm=[cx, cy],
                            size_mm=[x1-x0, y1-y0], area_mm2=pad.area,
                            overlap_mm2=pad.intersection(source).area)
    require(set(rows) == {'1', '3', '4'} and rows['4']['area_mm2'] > rows['1']['area_mm2']+rows['3']['area_mm2'],
            f'{ref}: unexpected pad pattern')
    return rows


def measure(row, d, board, top, paste):
    ref, layer, x, y, w, h, power = row
    require([layer, w, h, power] == [1, 4.5, 4., 1.], 'Unexpected heat source')
    source = s.box(x-w/2, y-h/2, x+w/2, y+h/2)
    require(board['_domain'].covers(source), 'Source truncated at the board boundary')
    pins = pads(ref, d['parts'][ref], board, top, paste, source)
    tab = pins['4']
    # The index includes copper without a reliable network. Its geometries
    # are in file coordinates, which coincide with the board frame here.
    tree, labels = board['_indexes'][0]
    copper = {}
    unknown = 0.
    ids = tree.query(source)
    for j in ids:
        area = tree.geometries[j].intersection(source).area
        if labels[j] is None:
            unknown += area
        elif area > 0:
            copper[labels[j]] = copper.get(labels[j], 0.) + area
    holes = board['_drill_cut'].intersection(source)
    gap = source.difference(holes).difference(s.union_all(tree.geometries[ids])).area
    # Verify every intersecting D03 object. Do not classify a round via land
    # as a component pad or count it a second time as a separate network.
    lands = []
    own = {pad['copper_op'] for pad in pins.values()}
    for index, cx, cy, shape in top:
        if index in own or source.intersection(shape).area == 0.:
            continue
        matches = [net for net, vias in board['vias'].items() for vx, vy, _ in vias
                   if math.hypot(vx-cx, vy-cy) <= .001]
        require(len(matches) == 1, f'{ref}: unclassified overlapping flash {index}')
        land = shape.intersection(source).difference(holes)
        require(land.difference(board['nets'][matches[0]][0]).area < 1e-8, f'{ref}: via net mismatch')
        lands.append(dict(copper_op=index, net=matches[0], ring_overlap_mm2=land.area))
    require(abs(sum(copper.values())+unknown+holes.area+gap-source.area) < 1e-8,
            f'{ref}: top copper, hole and gap areas do not close')
    area = dict(pin4=tab['overlap_mm2'], pin4_net_elsewhere=copper[tab['net']]-tab['overlap_mm2'],
                other_nets=sum(a for n, a in copper.items() if n != tab['net']),
                unassigned_copper=unknown, non_copper_gap=gap, drill=holes.area)
    watts = {name: power*a/source.area for name, a in area.items()}
    require(min(area.values()) >= -1e-9 and abs(sum(watts.values())-power) < 1e-9,
            f'{ref}: invalid uniform source projection')
    return dict(center_mm=[x, y], pins=pins, via_lands=lands,
                top_copper_by_net_mm2=dict(sorted(copper.items())), partition_mm2=area, uniform_W=watts)


def audit():
    d = payload('full', 'smart', None)  # includes SHA-256 guard on the archive
    board = geometry.build(d)
    require(d.get('copperOnly') is False and board['origin_mm'] == [0., 0.] and len(board['layers']) == 4 and
            board['width_mm'] == board['height_mm'] == 100. and not board['split'] and not board['conflicts'],
            'Unexpected injection, datum, board size, split or conflicting network')
    top_file = d['files'][0]
    layer = gerber.parse_layer(top_file['text'], top_file['name'])
    paste_name = 'Gerber_TopPasteMaskLayer.GTP'
    with ZipFile(BOARD) as z:
        paste = flashes(gerber.parse_layer(z.read(paste_name).decode('utf8'), paste_name))
    top = flashes(layer)
    sources = {r[0]: measure(r, d, board, top, paste) for r in d['sources']}
    require(set(sources) == set(MOS), 'Incorrect MOS set')
    return dict(board_sha256=BOARD_SHA, top=top_file['name'], paste=paste_name,
                top_flashes=len(top), top_with_x2_net=sum(bool(f.net) for f in layer.flashes()),
                verified_nets=len(board['nets']), datum_mm=board['origin_mm'], warnings=board['warnings'],
                source_size_mm=[4.5, 4.], power_per_source_W=1., sources=sources,
                method='FlyingProbeTesting.json pins, top copper/paste flash centres within 1 µm, connected copper',
                note='Overlaps of pads and via lands are already included in net areas. Uniform geometric projection only.',
                thermal_solve=False, formal_pass=False)


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 8) if isinstance(value, float) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--report', type=Path)
    mode.add_argument('--check', type=Path)
    args = parser.parse_args()
    if args.report and (args.report.exists() or args.report.suffix != '.json'):
        parser.error('Supply a new .json path')
    result = rounded(audit())
    if args.report:
        with args.report.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
    if args.check:
        require(json.loads(args.check.read_bytes()) == result, 'MOS pad audit changed')
    for ref, row in result['sources'].items():
        print(ref, 'pin 4 area in source (mm²)', row['pins']['4']['overlap_mm2'],
              'all copper (mm²)', row['top_copper_by_net_mm2'])


if __name__ == '__main__':
    main()
