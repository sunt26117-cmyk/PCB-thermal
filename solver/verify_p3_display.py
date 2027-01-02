"""P3 mesh display protocol tests, including independent hashes and budgets."""
import base64
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adaptive.hybrid_mesh import Mesh
from adaptive import independent_display as display


def fixture():
    # Mixed connectivity on layer 1. Layer 2 is independently triangulated.
    xy = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.], [1.00000001,.5]], dtype='>f8')
    first = Mesh(xy, np.array([[1,4,2]], dtype='>i8'), np.array([[0,1,2,3]]))
    second = Mesh(xy[:4], np.array([[0,1,2], [2,3,0]]), np.empty((0,4),int))
    # The final algebraic block holds no PCB geometry.
    return SimpleNamespace(meshes=(first,second), offsets=[0,5,8,9],
                           control_xy=(xy, xy[:3], np.array([[.5,.5]])))


def roundtrip():
    m = fixture()
    data = json.loads(json.dumps(display.export_mesh(m), allow_nan=False))
    assert data['available'] and data['version']==1 and data['encoding']=='base64-le'
    assert data['units']=='mm' and len(data['layers'])==2
    for k,row in enumerate(data['layers']):
        mesh = m.meshes[k]
        assert row['layer']==k+1 and row['vertices']==len(mesh.xy)
        assert row['controls']==len(m.control_xy[k])
        assert row['triangles']==len(mesh.tri) and row['quads']==len(mesh.quad)
        raw = []
        for key, dtype, expected in [('xy','<f8',mesh.xy), ('tri','<u4',mesh.tri),
                                     ('quad','<u4',mesh.quad), ('control_xy','<f8',m.control_xy[k])]:
            buf = base64.b64decode(row[key],validate=True)
            raw.append(buf)
            np.testing.assert_array_equal(np.frombuffer(buf,dtype).reshape(expected.shape),expected)
        assert sha256(b''.join(raw)).hexdigest()==row['sha256']
    assert data == display.export_mesh(m)
    m.meshes[0].tri[0] = [4,2,1]
    changed = display.export_mesh(m)['layers']
    assert data['layers'][0]['sha256'] != changed[0]['sha256']
    assert data['layers'][1] == changed[1]


def omitted(m):
    r = display.export_mesh(m)
    assert not r['available'] and r['reason'] and not r['layers']


def guards():
    m = fixture()
    size = sum(len(row[key]) for row in display.export_mesh(m)['layers']
               for key in ('xy','tri','quad','control_xy'))
    with patch.object(display,'_MAX_ENCODED',size):
        assert display.export_mesh(m)['available']
    with patch.object(display,'_MAX_ENCODED',size-1), patch.object(display,'_encode') as encode:
        omitted(m)
        encode.assert_not_called()
    with patch.object(display.memory,'check_desktop_growth',return_value=(False,{})):
        omitted(m)
    with patch.object(display,'_encode',side_effect=MemoryError):
        omitted(m)
    for bad in (np.array([[-1,1,2]]), np.array([[0,1,4]]), np.array([[0.,1.,2.]])):
        m = fixture()
        m.meshes = (m.meshes[0],replace(m.meshes[1],tri=bad))
        omitted(m)
    m = fixture()
    m.offsets[2] -= 1
    omitted(m)
    m = fixture()
    m.meshes[0].xy[0,0] = np.nan
    omitted(m)


if __name__ == '__main__':
    roundtrip()
    guards()
    print('PASS P3 display mesh roundtrip, precision, hashes, omissions and guards')
