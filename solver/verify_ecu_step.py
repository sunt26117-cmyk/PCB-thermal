"""Run python -B solver/verify_ecu_step.py with cadquery-ocp-novtk on PYTHONPATH."""
import hashlib
import io
import json
import math
from unittest.mock import patch

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString as String
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

import ecu_step


def write_shapes(*shapes):
    writer = STEPControl_Writer()
    for shape in shapes:
        assert writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone
    data = io.BytesIO()
    assert writer.WriteStream(data) == IFSelect_RetDone
    return data.getvalue()


def repeated_posts(drilled=False):
    doc = TDocStd_Document(String('BinXCAF'))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    assembly, group = tool.NewShape(), tool.NewShape()
    shape = BRepPrimAPI_MakeBox(10., 20., 3.).Shape()
    if drilled:
        # Full bore and a half-open edge notch. Only the former is a candidate.
        for x in (3., 10.):
            axis = gp_Ax2(gp_Pnt(x, 5., -1.), gp_Dir(0, 0, 1))
            shape = BRepAlgoAPI_Cut(shape, BRepPrimAPI_MakeCylinder(axis, 1.6, 5.).Shape()).Shape()
    post = tool.AddShape(shape, False)
    TDataStd_Name.Set_s(post, String('Post'))

    def location(x, y, z, angle=0):
        transform = gp_Trsf()
        transform.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), angle)
        transform.SetTranslationPart(gp_Vec(x, y, z))
        return TopLoc_Location(transform)

    for x, name in [(3., 'A'), (23., 'B')]:
        instance = tool.AddComponent(group, post, location(x, 4., 5.))
        TDataStd_Name.Set_s(instance, String(name))
    tool.AddComponent(assembly, group, location(100., 200., 300., math.pi/2))
    tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    assert writer.Transfer(doc, STEPControl_AsIs)
    data = io.BytesIO()
    assert writer.WriteStream(data) == IFSelect_RetDone
    return data.getvalue()


def check(raw, expected_bounds, count):
    result = ecu_step.read_step(raw)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result['sha256'] == hashlib.sha256(raw).hexdigest()
    assert not result['warnings']
    np.testing.assert_allclose(result['bounds'], expected_bounds, atol=1e-8)
    assert len(result['parts']) == count
    return result['parts']


def mesh(part):
    points = np.array(part['vertices']).reshape(-1, 3)
    triangles = np.array(part['indices']).reshape(-1, 3)
    assert 0 <= triangles.min() and triangles.max() < len(points)
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    return points, a, normals


def planar(part, dims, volume, area):
    points, a, normals = mesh(part)
    np.testing.assert_allclose(part['bounds'], dims, atol=1e-8)
    np.testing.assert_allclose(np.r_[points.min(0), points.max(0)], dims, atol=1e-8)
    # Signed mesh volume must include the cavity with opposite winding.
    np.testing.assert_allclose([part['volume_mm3'], (a*normals).sum()/6], volume)
    np.testing.assert_allclose([part['area_mm2'], np.linalg.norm(normals, axis=1).sum()/2], area)


def reject(raw, reason):
    try:
        ecu_step.read_step(raw)
    except ValueError as error:
        assert reason in str(error), error
    else:
        raise AssertionError(f'STEP should have failed: {reason}')


def main():
    def box(x, y, z, length, width, height):
        return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), length, width, height).Shape()

    tray = BRepAlgoAPI_Cut(box(-10, -7.5, -13, 120, 115, 24),
                           box(-8, -5.5, -11, 116, 111, 24)).Shape()
    lid = box(-10, -7.5, 11, 120, 115, 2)
    raw = write_shapes(tray, lid)
    bottom, top = check(raw, [-10, -7.5, -13, 110, 107.5, 13], 2)
    assert [bottom['id'], top['id']] == ['P1', 'P2']
    planar(bottom, [-10, -7.5, -13, 110, 107.5, 11], 120*115*24 - 116*111*22, 48868)
    planar(top, [-10, -7.5, 11, 110, 107.5, 13], 120*115*2, 28540)

    assembly = repeated_posts()
    for scale, data in [(1., assembly), (10., assembly.replace(b'.MILLI.', b'.CENTI.'))]:
        parts = check(data, scale*np.array([76., 203., 305., 96., 233., 308.]), 2)
        for part, y, name in zip(parts, (203, 223), ('A', 'B')):
            assert part['name'] == f'Post ({name})'
            planar(part, scale*np.array([76., y, 305., 96., y+10, 308.]),
                   600*scale**3, 580*scale**2)

    sphere, = check(write_shapes(BRepPrimAPI_MakeSphere(2.).Shape()), [-2]*3+[2]*3, 1)
    _, a, normals = mesh(sphere)
    assert ((a*normals).sum(axis=1) > 0).all()
    np.testing.assert_allclose(sphere['volume_mm3'], 32*math.pi/3)
    np.testing.assert_allclose(sphere['area_mm2'], 16*math.pi)

    boss, = check(write_shapes(BRepPrimAPI_MakeCylinder(2., 4.).Shape()), [-2,-2,0,2,2,4], 1)
    assert boss['holes'] == [] and sphere['holes'] == []
    # Two half-bores become a full cylinder only after the halves are joined.
    axis = gp_Ax2(gp_Pnt(4, 5, -1), gp_Dir(0, 0, 1))
    tool = BRepPrimAPI_MakeCylinder(axis, 1, 5).Shape()
    left = BRepAlgoAPI_Cut(box(0, 0, 0, 4, 10, 3), tool).Shape()
    right = BRepAlgoAPI_Cut(box(4, 0, 0, 5, 10, 3), tool).Shape()
    joined = BRepAlgoAPI_Fuse(left, right).Shape()
    split, = check(write_shapes(joined), [0,0,0,9,10,3], 1)
    bore, = split['holes']
    np.testing.assert_allclose(bore['center'], [4, 5, 1.5])
    np.testing.assert_allclose(bore['diameter_mm'], 2)
    drilled = repeated_posts(True)
    for scale, data in [(1., drilled), (10., drilled.replace(b'.MILLI.', b'.CENTI.'))]:
        parts = check(data, scale*np.array([76., 203., 305., 96., 233., 308.]), 2)
        for part, y in zip(parts, (206., 226.)):
            bore, = part['holes']
            np.testing.assert_allclose(bore['axis'], [0, 0, 1], atol=1e-9)
            np.testing.assert_allclose(bore['center'], scale*np.array([91., y, 306.5]))
            np.testing.assert_allclose(bore['diameter_mm'], scale*3.2)
    for key in ('MAX_BORE_FACES', 'MAX_HOLES'):
        with patch.object(ecu_step, key, 1):
            result = ecu_step.read_step(drilled)
            assert result['warnings'] and len(result['parts']) == 2
            assert all('holes' not in part for part in result['parts'])

    reject(raw[:500], '结尾')
    reject(raw.replace(b'DATA;', b'REFERENCE;\nENDSEC;\nDATA;'), '外部引用')
    reject(raw.replace(b'DATA;', b"DATA;\n#12345=dOcUmEnT_FiLe ('part.stp');"), '外部引用')
    reject(raw.replace(b'MANIFOLD_SOLID_BREP', b'INVALID_SOLID', 1), '解析错误')
    reject(write_shapes(lid, BRepPrimAPI_MakeBox(5., 5., 5.).TopFace()), '非实体')
    for key, limit, reason in [('MAX_BYTES', len(raw)-1, 'MiB'), ('MAX_PARTS', 1, '实体'),
                               ('MAX_TRIANGLES', 39, '三角形'), ('MAX_VERTICES', 71, '顶点')]:
        with patch.object(ecu_step, key, limit):
            reject(raw, reason)
    print('PASS: STEP tray + lid, nested instances, bores, mm/cm, normals, invalid inputs and limits')


if __name__ == '__main__':
    main()
