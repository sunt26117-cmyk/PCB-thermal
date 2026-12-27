"""Local 4d fixture inventory. Never copy Gerber contents into public assets."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

import engine
import intake
from electrical.topology import Topology
from pcbthermal import gerber
from pcbthermal.geometry import polygon_area_signed
from verify_submodel import _base_payload


def fixture(raw, pitch):
    archive = intake.archive(raw)
    if not archive['edge'] or not archive['files']:
        raise ValueError('需要完整的板框和铜层')
    data = _base_payload(cu=[35]*len(archive['files']), cell=max(1., pitch*10))
    data.update(archive, rasterMM=pitch)
    artwork = {}
    problem, notes = engine.board(data, artwork=artwork)
    return data, problem, artwork, notes


def excluded_drills(raw, data):
    """Count holes from separate NPTH files skipped by the production archive reader."""
    first = data.get('drill') or {}
    imported = {f.get('name') for f in [first, *first.get('extra', [])]}
    holes = slots = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            name = Path(entry.filename.replace(chr(92), '/')).name
            if entry.is_dir() or name in imported or '__MACOSX' in entry.filename:
                continue
            with archive.open(entry) as stream:
                head = stream.read(16000).decode('utf8', 'replace')
                kind = gerber.detect_set([(name, head)])[name]
                if kind.kind != 'drill' or kind.plated is not False:
                    continue
                text = head + stream.read().decode('utf8', 'replace')
            for hole in gerber.read_drill(text, name).holes:
                if hole.is_slot:
                    slots += 1
                else:
                    holes += 1
    return dict(holes=holes, slots=slots)


def inventory(raw, pitch):
    data, problem, artwork, notes = fixture(raw, pitch)
    board = problem.board
    topology = Topology(problem, artwork, dict(pixel_mm=pitch))
    polygon = board.mesh_polygon()
    area = (board.width*board.height if polygon is None else abs(polygon_area_signed(polygon)))*1e6
    holes = [via.diameter*1000 for via in problem.vias]
    parts = data['parts']
    return dict(sha256=hashlib.sha256(raw).hexdigest(), layers=board.layers,
                size_mm=[board.width*1000, board.height*1000],
                outline_area_mm2=round(area, 5), inner_rings=max(0, len(board.mesh_rings)-1),
                vias=len(holes), min_drill_mm=min(holes, default=None),
                npth_imported=len(artwork['non_plated']),
                npth_excluded=excluded_drills(raw, data), parts=len(parts),
                pins=sum(len(v.get('pins', [])) for v in parts.values()),
                Q_refs=sum(k.startswith('Q') and k[1:].isdigit() for k in parts),
                pitch_mm=topology.pitch,
                foil_pixels=[int(np.count_nonzero(layer)) for layer in topology.labels],
                foil_islands=[int(np.count_nonzero(np.bincount(layer.ravel())[1:]))
                              for layer in topology.labels],
                notes=notes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('boards', type=Path, nargs='+')
    parser.add_argument('--pitch', type=float, default=.1)
    args = parser.parse_args()
    for path in args.boards:
        print(json.dumps(inventory(path.read_bytes(), args.pitch), ensure_ascii=False), flush=True)
