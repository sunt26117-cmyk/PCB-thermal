import test from 'node:test';
import assert from 'node:assert/strict';
import { parsePowerCsv, totalHeatPower } from './physics-utils.js';
import { calculationReport } from './result-export.js';

test('independent unit responses have one active source per case', () => {
  const data = { power_W: [1,1], nonlinearMode:false, steady:[[4],[5]], aux_names:[] };
  const snapshot = { data, snapshotInputs: { mode:'unit', sources:[['Q1'],['Q2']], probes:[['P']] },
    snapshotSummary: { totalP:2 } };
  assert.equal(calculationReport(snapshot).summary.totalP, 1);
  assert.equal(totalHeatPower(data, 2, 'unit'), 1);
  assert.equal(totalHeatPower(data, 2, 'load'), 2);
});

test('nonlinear micro-watt power remains nonzero in reports, including archived rounded logs', () => {
  const data = {power_W:[1e-6], nonlinearMode:true, nonlinear_log:{final_powers_W:[0]}};
  const snap = {data,snapshotInputs:{mode:'load',sources:[['Q']]},snapshotSummary:{totalP:0}};
  assert.equal(calculationReport(snap).summary.totalP, 1e-6);
  assert.equal(totalHeatPower(data,1),1e-6);
  assert.equal(totalHeatPower({power_W:[0],nonlinear_log:{final_powers_W:[0]}},1),0);
});

test('dimensionless fit quality and full precision residual survive W to µW scaling', () => {
  for (const unit of ['W','uW']) {
    const csv = 'Ref,Temperature_C,Power_'+unit+'\nQ1,25,0\nQ1,50,1\nQ1,75,0';
    const out = parsePowerCsv(csv);
    assert.ok(Math.abs(out.models.Q1.r2) < 1e-12);
    const watts = unit === 'W' ? 1 : 1e-6;
    assert.ok(Math.abs(out.models.Q1.maxResidual / watts - 2/3) < 1e-12);
    assert.ok(out.warnings.some(x=>x.includes('R²')));
  }
  const flat = parsePowerCsv('Ref,Temperature_C,Power_uW\nQ1,25,0\nQ1,50,0\nQ1,75,0');
  assert.equal(flat.models.Q1.r2, 1);
  assert.equal(flat.models.Q1.maxResidual, 0);
});

test('nonconstant power does not lose its variance when squaring tiny values', () => {
  const out = parsePowerCsv('Ref,Temperature_C,Power_W\nQ1,25,0\nQ1,50,1e-170\nQ1,75,0');
  assert.equal(out.models.Q1.r2, 0);
  assert.ok(out.warnings.some(x=>x.includes('R²')));
});
