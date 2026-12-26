import assert from 'node:assert/strict';
import test from 'node:test';
import { componentCategory, fitRegion, nextRegionName, validateProjectFile } from './project-tools.js';
import { resultCsv, calculationReport } from './result-export.js';
import { computeFieldBounds, localFieldMetadata, sampleActiveThermalAtMM } from './physics-utils.js';

test('project opening checks the version and physical area records before replacement', () => {
  assert.throws(() => validateProjectFile([]));
  assert.throws(() => validateProjectFile({ version: '4.0.0', w: 20 }));
  assert.throws(() => validateProjectFile({ layers: 2, sources: [['Q']] }));
  assert.equal(validateProjectFile({ version: '0.6.1', w: 20, h: 10 }).version, '0.6.1');
});

test('candidate hints and bounded rectangle editing preserve valid operations after deletion', () => {
  assert.equal(componentCategory({ ref: 'Q1', source: 'x3' }), 'mos');
  assert.equal(componentCategory({ ref: 'RSH3', source: 'pos' }), 'shunt');
  assert.equal(componentCategory({ ref: 'Q1', source: 'pad' }), 'pad');
  assert.equal(nextRegionName([['Q1'], ['Q3']], 'Q'), 'Q2');
  assert.deepEqual(fitRegion(29, 0, 4, 6, 30, 20), { x: 28, y: 3, a: 4, c: 6 });
});

test('CSV uses the selected solve case and immutable metadata', () => {
  const snapshot = {
    snapshotAmbient: 0, snapshotProbes: ['P1', '=P2'], snapshotCases: ['Q1', 'Q2'],
    snapshotInputs: { cell: 2 }, stale: true,
    data: { t: [0, 1], aux_names: ['Tj'], z: [[[0, 0], [0, 0]], [[1, 2], [3, 4]]],
      aux: [[[0], [0]], [[5], [6]]] },
  };
  const csv = resultCsv(snapshot, 1);
  assert.match(csv, /^\uFEFF"time_s","case","P1_C","'=P2_C","Tj_C"/);
  assert.match(csv, /1,"Q2",3,4,6$/);
  assert.equal(calculationReport(snapshot).projectChangedSinceSolve, true);
});

test('global bounds and point reads use every fine window and fall back to the coarse board', () => {
  const global = { moments: 1, cases: 1, layers: 1, nx: 4, ny: 1, offset_floats: 0 };
  const windows = [1, 5].map((x0_mm, index) => ({
    ...global, nx: 2, offset_floats: 4 + 2 * index, x0_mm, y0_mm: 0, w_mm: 2, h_mm: 2,
  }));
  const result = { fields_meta: global, window_fields_meta: windows };
  const field = new Float32Array([1, 2, 3, 4, 20, 25, 41, 42]);
  const sample = (x: number) => sampleActiveThermalAtMM(field, result, 0, 0, 0, x, 1, 8, 2, 25);
  assert.equal(sample(1.5)?.tempC, 45);
  assert.equal(sample(5.5)?.tempC, 66);
  assert.equal(sample(4.5)?.source, 'global');
  assert.equal(computeFieldBounds(field, global, 0, 0, 'all', 25, null, localFieldMetadata(result)).maxC, 67);
});

test('calculationReport includes unified verdict, Tj conclusion, source audit, perf, marginTrials, and environment', () => {
  const snapshot = {
    snapshotTime: '2026-12-26T00:00:00Z',
    stale: false,
    snapshotAmbient: 25,
    snapshotProbes: ['P1'],
    snapshotCases: ['同时发热'],
    snapshotSummary: { maxBoardC: 182.4, totalP: 12, balanceW: 0.01 },
    snapshotInputs: {
      cell: 1.0,
      nonlinear: { tLimitC: 175 },
      environment: { mode: 'metal', wallK: 150, topGap: 5, botGap: 4 },
    },
    data: {
      t: [0],
      z: [[[157.4]]],
      aux_names: [],
      aux: [[[]]],
      t_limit_C: 175,
      verdict: 'exceeded',
      verdict_label: '超限',
      design_margin_K: -7.4,
      peak_ref_C: 182.4,
      stop_reason: 'completed',
      refinement_status: 'converged',
      window_strategy: 'adaptive',
      has_cauer_tj: false,
      tj_conclusion: '无结温结论',
      ports: [
        { role: 'source', name: 'Q1', fill: 0.8, raw: 0.9, via_count: 6, warnings: [] },
        { role: 'probe', name: 'P1', fill: 1.0 },
      ],
      submodel: {
        window_strategy: 'adaptive',
        stop_reason: 'converged',
        refinement_status: 'converged',
        perf: { peak_os_mb: 128.4, peak_python_mb: 22.1, memory_scope: 'native_process_peak' },
        margin_trials: [{ trial: 1, margin_mm: 6, seam_max_K: 0.4, flux_err_pct: 2.1, skipped: false }],
      },
    },
  };
  const report = calculationReport(snapshot);
  assert.equal(report.verdict, 'exceeded');
  assert.equal(report.verdictLabel, '超限');
  assert.equal(report.designMargin_K, -7.4);
  assert.equal(report.stopReason, 'completed');
  assert.equal(report.refinementStatus, 'converged');
  assert.equal(report.windowStrategy, 'adaptive');
  assert.equal(report.hasCauerTj, false);
  assert.equal(report.tjConclusion, '无结温结论');
  assert.equal(report.meshSource, 'global_coarse+submodel_fine');
  assert.equal(report.environment?.mode, 'metal');
  assert.equal(report.sourceAudit.length, 1);
  assert.equal(report.sourceAudit[0].name, 'Q1');
  assert.equal(report.perf?.peak_os_mb, 128.4);
  assert.equal(report.marginTrials?.length, 1);
});
