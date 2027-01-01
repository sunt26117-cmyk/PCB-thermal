"""Run python -B solver/verify_pcba_step.py with cadquery-ocp-novtk on PYTHONPATH."""
import hashlib
import io
import json
import math
import re
from unittest.mock import patch

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString as String
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorSurf
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

import ecu_step
import pcba_step
from verify_ecu_step import mesh, write_shapes


def assembly(tilted=False, count=2):
    doc = TDocStd_Document(String('BinXCAF'))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    def part(shape, name, rgb):
        label = tool.AddShape(shape, False)
        TDataStd_Name.Set_s(label, String(name))
        color = Quantity_Color(*(n/255 for n in rgb), Quantity_TOC_sRGB)
        if name == 'MLCC':  # Two large faces outweigh four narrow terminals.
            for i, face in enumerate(ecu_step._subshapes(shape, TopAbs_FACE)):
                target = tool.AddSubShape(label, face)
                metal = Quantity_Color(.7, .7, .7, Quantity_TOC_sRGB)
                colors.SetColor(target, color if i >= 4 else metal, XCAFDoc_ColorSurf)
        else:
            colors.SetColor(label, color, XCAFDoc_ColorSurf)
        return label

    def place(parent, child, name, x, y, z, angle=0, axis=(0, 0, 1)):
        trsf = gp_Trsf()
        trsf.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(*axis)), angle)
        trsf.SetTranslationPart(gp_Vec(x, y, z))
        instance = tool.AddComponent(parent, child, TopLoc_Location(trsf))
        TDataStd_Name.Set_s(instance, String(name))

    group = tool.NewShape()
    TDataStd_Name.Set_s(group, String('PCBA Demo'))
    board = BRepPrimAPI_MakeBox(60, 40, 1.6).Shape()
    for x, y in [(4, 4), (56, 4), (4, 34)]:
        axis = gp_Ax2(gp_Pnt(x, y, -1), gp_Dir(0, 0, 1))
        board = BRepAlgoAPI_Cut(board, BRepPrimAPI_MakeCylinder(axis, 1.6, 4).Shape()).Shape()
    pcb = part(board, 'PCB FR4', (33, 130, 74))
    place(group, pcb, 'Board', 0, 0, 0)
    chip = part(BRepPrimAPI_MakeBox(10, 8, 2).Shape(), 'QFN-48', (40, 46, 55))
    place(group, chip, 'U1', 15, 11, 1.6)
    resistor = tool.NewShape()
    TDataStd_Name.Set_s(resistor, String('R_1206'))
    body = part(BRepPrimAPI_MakeBox(2.4, 1.6, .55).Shape(), 'Body', (56, 70, 80))
    cap = part(BRepPrimAPI_MakeBox(.4, 1.6, .55).Shape(), 'Terminal', (176, 180, 183))
    place(resistor, body, 'Ceramic', .4, 0, 0)
    place(resistor, cap, 'Pin 1', 0, 0, 0)
    place(resistor, cap, 'Pin 2', 2.8, 0, 0)
    for i in range(count):
        place(group, resistor, f'R{i+1}', 38.4 - 4*(i//10), 14.2 + 2*(i%10), 1.6)
    bottom = part(BRepPrimAPI_MakeBox(4, 3, 1).Shape(), 'MLCC', (209, 158, 110))
    place(group, bottom, 'C7', 43, 28.5, 0, math.pi, (1, 0, 0))
    if tilted:
        place(tool.NewShape(), group, 'Demo', 100, 20, -33, .712, (1, 2, 3))
    tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    assert writer.Transfer(doc, STEPControl_AsIs)
    data = io.BytesIO()
    assert writer.WriteStream(data) == IFSelect_RetDone
    return data.getvalue()


def reject(raw, message, read=pcba_step.read_step):
    try:
        read(raw)
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f'Expected failure containing {message}')


def verify_rigid_flex():
    import shapely

    def box(x, y, z, length, width, height):
        return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), length, width, height).Shape()

    def read(*shapes):
        return pcba_step.read_step(write_shapes(*shapes))

    left = box(0, 0, 0, 25, 20, 1.2)
    axis = gp_Ax2(gp_Pnt(5, 5, -1), gp_Dir(0, 0, 1))
    left = BRepAlgoAPI_Cut(left, BRepPrimAPI_MakeCylinder(axis, 1, 3).Shape()).Shape()
    right = box(30, 0, 0, 25, 20, 1.2)
    bridge = box(25, 6, .02, 5, 8, .12)
    trsf = gp_Trsf()
    trsf.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(1, 2, 3)), .74)
    trsf.SetTranslationPart(gp_Vec(23, 30, -35))
    placement = TopLoc_Location(trsf)
    model = read(*(s.Moved(placement) for s in (left, bridge, right)))
    assert not model['board_id'] and 'board_group' in model
    assert json.loads(json.dumps(model, allow_nan=False)) == model
    group = model['board_group']
    assert group['ids'] == ['P1', 'P2', 'P3']
    np.testing.assert_allclose(group['normal'], gp_Dir(0, 0, 1).Transformed(trsf).Coord(), atol=1e-7)
    np.testing.assert_allclose(group['thickness_mm'], 1.2)
    points = np.array([gp_Pnt(*p).Transformed(trsf.Inverted()).Coord() for p in group['rim']])
    assert not np.allclose(points[0], points[-1])
    np.testing.assert_allclose(points[:, 2], .6, atol=1e-6)
    ring = shapely.Polygon(points[:, :2])
    assert ring.is_valid and ring.exterior.is_ccw
    np.testing.assert_allclose(ring.area, 1040, atol=.001)
    assert [s['id'] for s in group['sheets']] == group['ids']
    np.testing.assert_allclose([s['thickness_mm'] for s in group['sheets']], [1.2, .12, 1.2])
    # The bridge's actual midplane is at .08, not the rigid stack's .6.
    for sheet, mid, bounds in zip(group['sheets'], (.6, .08, .6),
                                  [(0, 0, 25, 20), (25, 6, 30, 14), (30, 0, 55, 20)]):
        points = np.array([gp_Pnt(*p).Transformed(trsf.Inverted()).Coord() for p in sheet['rim']])
        assert not np.allclose(points[0], points[-1])
        np.testing.assert_allclose(points[:, 2], mid, atol=1e-6)
        np.testing.assert_allclose(shapely.Polygon(points[:, :2]).bounds, bounds, atol=1e-6)
    assert 'board_group' in read(left, box(25.002, 6, .02, 4.998, 8, .12), right)

    raw = write_shapes(left, bridge, right)
    bridge_name = re.findall(rb"PRODUCT\('([^']+)'", raw)[1]
    for name in (b'Heat Sink', b'J12'):
        named = raw.replace(bridge_name, name)
        assert 'board_group' not in pcba_step.read_step(named)

    # A detached pair, parallel boards stacked in Z, intersecting boards,
    # full-depth block, point contact, and finned part are not a flex assembly.
    notch = box(26, 5, .08, 3, 10, .2)
    heatsink = BRepAlgoAPI_Cut(bridge, notch).Shape()
    for shapes in [(left, right), (left, bridge), (left, bridge, box(30, 0, 1, 25, 20, 1.2)),
                   (left, box(24.9, 6, .02, 5.1, 8, .12), right),
                   (left, box(25, 6, .02, 4.9, 8, .12), right),
                   (left, box(25, 6, 1.2, 5, 8, .12), right),
                   (left, box(25, 6, 0, 5, 8, 1.2), right),
                   (left, box(25, 20, .02, 5, 8, .12), right),
                   (left, heatsink, right)]:
        assert 'board_group' not in read(*shapes)


def main():
    verify_rigid_flex()
    raw = assembly()
    result = pcba_step.read_step(raw)
    assert result['sha256'] == hashlib.sha256(raw).hexdigest()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result['board_id'] == 'P1' and not result['warnings']
    np.testing.assert_allclose(result['bounds'], [0, 0, -1, 60, 40, 3.6])
    parts = result['parts']
    assert [p['ref'] for p in parts] == ['', 'U1', *(['R1']*3), *(['R2']*3), 'C7']
    assert [p['color'] for p in parts] == ['#21824a', '#282e37',
            *(['#384650', '#b0b4b7', '#b0b4b7']*2), '#d19e6e']
    assert parts[1]['name'] == 'QFN-48 (U1)'
    assert 'R2' in parts[5]['name'] and 'Ceramic' in parts[5]['name']
    np.testing.assert_allclose(parts[0]['volume_mm3'], (2400-3*math.pi*1.6**2)*1.6)
    np.testing.assert_allclose(parts[5]['bounds'], [38.8, 16.2, 1.6, 41.2, 17.8, 2.15])
    scaled = pcba_step.read_step(raw.replace(b'.MILLI.', b'.CENTI.'))
    np.testing.assert_allclose(scaled['bounds'], np.array(result['bounds'])*10)
    for plain, large in zip(parts, scaled['parts']):
        np.testing.assert_allclose(large['volume_mm3'], 1000*plain['volume_mm3'])

    # Hide the board name and use an oblique placement, so world-axis
    # bounding box thickness and project labels cannot identify the board.
    dense = assembly(tilted=True, count=90).replace(b'PCB FR4', b'Base').replace(b'Board', b'1')
    placed = pcba_step.read_step(dense)
    assert placed['board_id'] == 'P1' and len(placed['parts']) == 273
    assert placed['parts'][-2]['ref'] == 'R90'
    for part in placed['parts']:
        points, a, normals = mesh(part)
        np.testing.assert_allclose(np.r_[points.min(0), points.max(0)], part['bounds'], atol=1e-7)
        np.testing.assert_allclose((a*normals).sum()/6, part['volume_mm3'], rtol=1e-4)
    reject(dense, '256', ecu_step.read_step)

    # NEXT_ASSEMBLY_USAGE_OCCURRENCE has a separate reference_designator field.
    explicit = re.sub(rb"'U1','',(#\d+,#\d+),\$", rb"'Processor','',\1,'IC91A'", raw)
    chip = pcba_step.read_step(explicit)['parts'][1]
    assert chip['ref'] == 'IC91A' and 'Processor' in chip['name']
    for name in ('R_0603', 'R1206', 'LED0402', 'C0805', 'TO220', 'QFN48', 'M3', 'FR4',
                 'R4 / C7', 'Cube1', 'Part 7', '20x10x4', 'R47K', 'Body', 'Pin 1',
                 'LED_D3.0mm', 'TerminalBlock_P3.50mm_Horizontal'):
        assert not pcba_step._reference(name), name
    for name, ref in [('FL1', 'FL1'), ('r11:1', 'R11'), ('LED2_RED', 'LED2'), ('QFN (U31)', 'U31'),
                      ('R1206_R19', 'R19'), ('Resistor / R102', 'R102')]:
        assert pcba_step._reference(name) == ref, name

    # Preserve foil as a solid but never prefer it to a real substrate.
    foil = BRepPrimAPI_MakeBox(90, 85, .035).Shape()
    pcb = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 1), 50, 40, 1.6).Shape()
    other = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 10), 48, 40, 1.6).Shape()
    face = BRepPrimAPI_MakeBox(5, 5, 5).TopFace()
    mixed = write_shapes(foil, pcb, face)
    model = pcba_step.read_step(mixed)
    assert model['board_id'] == 'P2' and len(model['parts']) == 2
    assert model['warnings'] and all(not p['ref'] for p in model['parts'])
    assert not pcba_step.read_step(write_shapes(foil))['board_id']
    assert not pcba_step.read_step(write_shapes(other, pcb))['board_id']
    reject(mixed, '非实体', ecu_step.read_step)
    reject(write_shapes(face), '闭合实体')
    reject(raw[:-100], '结尾')
    reject(raw.replace(b'DATA;', b'REFERENCE;\nENDSEC;\nDATA;'), '外部引用')
    for module, key, limit, reason in [(ecu_step, 'MAX_BYTES', len(raw)-1, 'MiB'),
                                       (ecu_step, 'MAX_ENTITIES', 100, '记录'),
                                       (ecu_step, 'MAX_TRIANGLES', 50, '三角形'),
                                       (ecu_step, 'MAX_VERTICES', 50, '顶点'),
                                       (pcba_step, 'MAX_PARTS', 1, '实体')]:
        with patch.object(module, key, limit):
            reject(raw, reason)
    with patch.object(pcba_step, 'MAX_ANNOTATIONS', 0):
        reject(mixed, '非实体')
    print('PASS: PCBA STEP assemblies, designators, colors, board selection, rigid-flex, mm/cm and limits')


if __name__ == '__main__':
    main()
