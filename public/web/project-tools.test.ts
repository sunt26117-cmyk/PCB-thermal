import assert from 'node:assert/strict';
import test from 'node:test';
import { componentCategory, largeThermalPad, fitRegion, nextRegionName, validateProjectFile } from './project-tools.js';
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
  assert.equal(componentCategory({ ref: 'U1', pad_count: 20, source: 'pos' }), 'ic');
  assert.equal(componentCategory({ ref: 'U3', label: 'SOT-223 LDO', pad_count: 4, source: 'pos' }), 'ic');
  assert.equal(componentCategory({ ref: 'IC_T1', source: 'ic_cluster', pad_count: 9 }), 'ic');
  assert.equal(componentCategory({ ref: 'R1', pad_count: 2, source: 'pos' }), 'other');
  // largeThermalPad generalized to MOS, SOT-223 LDO, and QFN center exposed pads
  const q1Tab = largeThermalPad({ ref: 'Q1', x: 10, y: 10, w: 16, h: 11, pads: [[10, 10, 7.2, 10.6], [4, 7, 3.4, 1.1], [4, 13, 3.4, 1.1]] });
  assert.ok(q1Tab && q1Tab.area > 70);
  const u3Tab = largeThermalPad({ ref: 'U3', x: 20, y: 20, w: 8.4, h: 5.7, pads: [[20, 22, 2.34, 3.6], [17, 18, 1.1, 2.5], [20, 18, 1.1, 2.5], [23, 18, 1.1, 2.5]] });
  assert.ok(u3Tab && u3Tab.area > 8);
  const qfnTab = largeThermalPad({ ref: 'U9', x: 30, y: 30, w: 6, h: 6, pads: [[30, 30, 3.4, 3.4], [27.5, 29, 0.8, 0.3], [32.5, 29, 0.8, 0.3]] });
  assert.ok(qfnTab && qfnTab.w === 3.4);
  assert.equal(largeThermalPad({ ref: 'U1', x: 10, y: 10, w: 7, h: 6, pads: [[8, 8, 1.7, 0.4], [12, 8, 1.7, 0.4]] }), null);
  assert.equal(largeThermalPad({ ref: 'PAD_T1', source: 'pad', x: 10, y: 10, w: 6, h: 6, pads: [[10, 10, 6, 6]] }), null);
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

test('reports use the actual board mesh and retain the reason for a rejected mixed mesh', () => {
  const details = {pitch_mm:.25, thermal_nodes:193, thermal_xy_tri:52, thermal_xy_quad:6};
  const mixed = {...details, active:true, enclosure:{mode:'metal', nodes:3}, heat_flow:{regions:[1,2]}};
  for (const data of [{mixed_mesh:mixed}, {electrical:{mixed_mesh:mixed}}]) {
    const report = calculationReport({data});
    assert.equal(report.meshSource, 'mixed');
    assert.match(report.meshLabel, /整板混合网格/);
    assert.deepEqual(report.meshDetails, details);
    assert.deepEqual(report.enclosureModel, mixed.enclosure);
  }
  const rejected = {active:false,reason:'unsupported boundary'};
  for (const mode of ['quadtree','full_fine','board']) {
    const report = calculationReport({data:{mixed_mesh:rejected, adaptive_mesh:{mode, ecu_pitch_mm:4}}});
    assert.equal(report.meshSource, mode);
    assert.equal(report.meshFallback, rejected.reason);
    assert.equal(report.meshDetails?.ecu_pitch_mm, 4);
  }
  assert.equal(calculationReport({data:{mixed_mesh:rejected}}).meshSource, 'global_coarse');
  assert.equal(calculationReport({data:{electrical:{thermal_mesh:'quadtree'}}}).meshSource, 'quadtree');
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
