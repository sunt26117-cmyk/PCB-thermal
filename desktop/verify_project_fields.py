"""Round-trip real mixed-solver fields through the desktop project library."""
from base64 import b64encode
from http import HTTPStatus
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import project_library
else:
    import project_library

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))
import engine
from verify_mixed_primary import _project


NODE = """
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { decodeElectricalMaps } from './public/web/electrical-utils.js';
import { decodeFloat32Base64 } from './public/web/physics-utils.js';
import { StateStore } from './public/web/state.js';
import { selectThermalMesh } from './public/web/thermal-mesh.js';

const { action, project, result, temperature, archive } = JSON.parse(readFileSync(0, 'utf8'));
const { electrical, auto_hybrid: hybrid } = result;
const geometry = hybrid.windows[0][action === 'dc' ? 'electric' : 'thermal'];
const count = geometry.tri.length + geometry.quad.length;
const maps = decodeElectricalMaps(electrical);
assert(count > 0, action + ' fixture produced no cells');
if (action !== 'ampacity') {
  assert(maps?.J_A_mm2?.data.some(Number.isFinite), action + ' fixture produced no current values');
  assert(maps?.drop_mV?.data.some(Number.isFinite), action + ' fixture produced no drop values');
}
if (action !== 'dc') {
  assert(geometry.temperature_C.flat().some(Number.isFinite), action + ' fixture produced no mixed temperatures');
}

function checkFields(state) {
  const { raw } = selectThermalMesh(state, null);
  assert.equal(raw?.count, count, action + ' selected mesh cell count');
  assert.deepEqual(raw.geometry, geometry, action + ' selected mesh geometry and fields');
  assert.equal(state.electricalRuntime.action, action);
  assert.deepEqual(state.electricalRuntime.decodedMaps, maps, action + ' decoded current and voltage-drop maps');
  if (temperature) {
    const field = state.result.fieldData;
    assert(field instanceof Float32Array, action + ' missing Float32 temperature field');
    assert.deepEqual(Buffer.from(field.buffer, field.byteOffset, field.byteLength),
      Buffer.from(temperature, 'base64'), action + ' temperature field bytes');
  } else {
    assert.equal(state.result.fieldData, null);
  }
}

const store = new StateStore();
if (archive) {
  await store.loadArchive(archive);
  checkFields(store.state);
  console.log(JSON.stringify({ cells: count, temperatureBytes: store.state.result.fieldData?.byteLength ?? 0 }));
} else {
  store.loadProject(project);
  if (action === 'coupled') {
    assert(temperature, 'coupled fixture produced no raster temperatures');
    store.setResult(result, decodeFloat32Base64(temperature), null, null);
    store.setElectricalRuntime(action, electrical, maps);
  } else {
    const report = { ...electrical, notes: result.notes, mixed_mesh: result.mixed_mesh };
    store.setElectricalRuntime(action, report, maps, hybrid);
  }
  checkFields(store.state);
  console.log(JSON.stringify(await store.archiveProject()));
}
"""


def node(**payload):
    process = subprocess.run(
        ['node', '--input-type=module', '--eval', NODE], cwd=ROOT,
        input=json.dumps(payload, allow_nan=False), encoding='utf-8',
        capture_output=True, timeout=60,
    )
    if process.returncode:
        raise AssertionError(process.stderr)
    return json.loads(process.stdout)


class ProjectFields(unittest.TestCase):
    def library(self, op, **args):
        status, raw = project_library.handle_request(op, json.dumps(args).encode('utf-8'))
        reply = json.loads(raw)
        self.assertEqual(status, HTTPStatus.OK, reply.get('error'))
        return reply

    def test_real_mixed_fields(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOCALAPPDATA=tmp):
            db = Path(tmp) / 'PCB-Thermal' / 'projects.sqlite3'
            self.assertEqual(project_library.library_path(), db)
            self.assertEqual(self.library('list')['items'], [])
            for action in ('dc', 'ampacity', 'coupled'):
                with self.subTest(action=action):
                    data, electrical = _project(multinet=action == 'dc')
                    data['submodel'] = dict(enabled=True, smart_mesh=True, reuse_cache=False)
                    electrical['action'] = action
                    if action == 'dc':
                        electrical['rects'][1]['layer'] = 2
                        for port in electrical['additional_networks'][0]['ports']:
                            port['layer'] = 2
                    if action == 'ampacity':
                        electrical.update(drop_limit_mV=30.,
                                          search=dict(max_A=10., tolerance_A=.5, max_trials=8))
                    project = dict(w=data['width'], h=data['height'], cu=data['cu'],
                                   layers=len(data['cu']), electrical=electrical)
                    result = engine.run(data)
                    self.assertTrue(result['mixed_mesh']['active'])
                    fields = dict(action=action, project=project, result=result,
                                  temperature=b64encode(engine.LAST_FIELD_BYTES or b'').decode('ascii'))
                    archive = node(**fields)
                    saved = self.library('save', name='Mixed ' + action, project=archive)['item']
                    loaded = self.library('get', id=saved['id'])['project']
                    self.assertTrue(db.is_file())
                    self.assertEqual(loaded, archive)
                    verified = node(**fields, archive=loaded)
                    print(f'{action}: {verified["cells"]} cells, {verified["temperatureBytes"]} raster bytes',
                          flush=True)


if __name__ == '__main__':
    unittest.main()
