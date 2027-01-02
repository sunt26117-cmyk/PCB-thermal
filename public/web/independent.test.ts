import test from 'node:test';
import assert from 'node:assert/strict';
import { independentThermalRequest, createDefaultProject, migrateProjectV061 } from './physics-utils.js';
import { solvedMesh } from './result-export.js';
import { completedSolverReport } from './solver-choice.js';

test('P3 is explicit and survives a project round trip without changing old projects', () => {
  assert.equal(independentThermalRequest(createDefaultProject(), true), null);
  const p = { independent_pitch_mm: .6, files: [{},{}], mode: 'load', runMode: 'pulse', cool: 0 };
  assert.equal(migrateProjectV061(p).independent_pitch_mm, .6);
  assert.deepEqual(independentThermalRequest(p, true), {independent_thermal:{pitch_mm:.6}});
  assert.throws(() => independentThermalRequest(p, false));
  for (const x of [{cool:1},{mode:'unit'},{runMode:'periodic'},{electrical:{enabled:true}},
    {ecu:{enabled:true}},{thermal_rom:{enabled:true}},{independent_pitch_mm:.01}])
    assert.throws(() => independentThermalRequest({...p,...x},true));
});

test('P3 reports the actual direct backend and interpolation', () => {
  const data = {independent_thermal:{active:true,pitch_mm:.6,backend:['pardiso'],
    layer_vertices:[41,35],max_residual:1e-10,peak_energy_error_J:2e-12}};
  assert.match(solvedMesh(data).meshLabel,/插值/);
  assert.match(completedSolverReport(data,'thermal').backend,/pardiso/);
});
