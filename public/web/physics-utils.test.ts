import test from 'node:test';
import assert from 'node:assert/strict';
import {
  verificationRequest,
  recommendStackup,
  rebalanceGaps,
  checkThicknessClosure,
  computeHeatsinkEquivalent,
  parsePowerCsv,
  parsePowerTable,
  lookupPower,
  totalHeatPower,
  shuntPowerInput,
  parseRdsOnTable,
  thermalInputs,
  rdsTableText,
  recommendMeshForBoard,
  computeMeshPresetsAndStats,
  computeZoomAtCursor,
  computeFocusViewForPoint,
  pruneOrphanedSourceBindings,
  extractFieldSlice,
  computeFieldBounds,
  sampleFieldAtMM,
  sampleActiveThermalAtMM,
  findTopHotspots,
  buildColormapLUT,
  migrateProjectV061,
  createDefaultProject,
  buildStarterBoardItems,
  evaluateThermalVerdict,
  validateEnvironmentCombo,
  validateEnclosureClearance,
  findActiveTopHotspots,
  buildSourceAuditRows,
  formatPeakMemory,
  formatSubmodelFlux,
  formatSubmodelMesh,
  formatSubmodelSolver,
  submodelDesktopOptions,
  CAUER_PRESETS,
  createCauerPackage,
  BUK7Q6R0_CAUER,
  normalizeCauerPackage,
  getPackageName,
  buildCauerSolverDict,
  summarizeCauerStages,
  fosterToCauer,
  evalCauerImpedanceComplex,
  evalFosterImpedanceComplex,
  recommendSnapshotStep,
  computeProjectTotalDuration,
  estimateSnapshotFrames,
  formatTimeLabel,
  findClosestTransientMoment,
  extractPointTimeSeries,
  encodeFloat32Base64,
  decodeFloat32Base64,
} from './physics-utils.js';
import { StateStore } from './state.js';

test('recommendStackup closes exact thickness for 2L, 4L, 6L, 8L, and 12L boards', () => {
  const cases = [
    { thick: 1.6, cu: [70, 70] },
    { thick: 1.6, cu: [70, 35, 35, 70] },
    { thick: 1.6, cu: [70, 35, 35, 35, 35, 70] },
    { thick: 2.0, cu: [70, 35, 35, 35, 35, 35, 35, 70] },
    { thick: 2.4, cu: Array(12).fill(35) },
  ];
  for (const tc of cases) {
    const rec = recommendStackup(tc.thick, tc.cu, { symmetric: true });
    assert.equal(rec.valid, true, `Expected valid stackup for ${tc.cu.length}L`);
    assert.equal(rec.gaps.length, tc.cu.length - 1);
    assert.ok(Math.abs(rec.errorMm) <= 0.0005, `Closure error too large: ${rec.errorMm}`);
    // Symmetry check
    for (let i = 0; i < Math.floor(rec.gaps.length / 2); i++) {
      assert.ok(
        Math.abs(rec.gaps[i] - rec.gaps[rec.gaps.length - 1 - i]) <= 0.0005,
        `Asymmetric gap at ${i}`
      );
    }
    const closure = checkThicknessClosure(tc.thick, tc.cu, rec.gaps);
    assert.equal(closure.ok, true);
  }
});

test('rebalanceGaps preserves symmetry and total thickness closure on single-layer edit', () => {
  const cu = [70, 35, 35, 70];
  const rec = recommendStackup(1.6, cu, { symmetric: true });
  const updated = rebalanceGaps(1.6, cu, rec.gaps, 0, 0.25, true);
  assert.equal(updated[0], 0.25);
  assert.equal(updated[2], 0.25);
  // 1.6 - 0.21 (copper) - 0.50 (outer prepregs) = 0.89 mm core
  assert.ok(Math.abs(updated[1] - 0.89) <= 0.001);
  assert.equal(checkThicknessClosure(1.6, cu, updated).ok, true);
});

test('computeHeatsinkEquivalent computes exact series resistance, h_eq, and thermal mass C_block', () => {
  // 20x20 mm = 400 mm^2 = 4e-4 m^2; 1 mm TIM with k=2 -> R_tim = 1e-3 / (2 * 4e-4) = 1.25 K/W
  // Contact R = 40 mm^2*K/W / 400 mm^2 = 0.1 K/W
  // Block 4 mm Al (k=200) -> R_block = 4e-3 / (200 * 4e-4) = 0.05 K/W
  // R_sink = 3.6 K/W -> R_total = 5.0 K/W -> h_eq = 1 / (4e-4 * 5.0) = 500 W/(m^2*K)
  // Mass 30 g, cp 900 -> C_block = 27 J/K
  const res = computeHeatsinkEquivalent({
    areaMm2: 400,
    timThickMm: 1.0,
    timK: 2.0,
    timContactR: 40.0,
    blockHeightMm: 4.0,
    blockK: 200.0,
    massG: 30.0,
    cp: 900.0,
    rSinkKW: 3.6,
  });
  assert.equal(res.rTim, 1.25);
  assert.equal(res.rContact, 0.1);
  assert.equal(res.rBlock, 0.05);
  assert.equal(res.rTotal, 5.0);
  assert.equal(res.hEq, 500);
  assert.equal(res.cBlock, 27);
});

test('parsePowerCsv handles both parameter table CSV and measured-points OLS fitting', () => {
  const paramCsv = `Ref,P0_W,Tref_C,Alpha_per_K,TempNode
Q1_UH,4.5,25,0.0045,Junction
Rs,2.5,25,0.0005,Pad`;
  const r1 = parsePowerCsv(paramCsv);
  assert.equal(r1.format, 'params');
  assert.equal(r1.models.Q1_UH.kind, 'alpha');
  assert.equal(r1.models.Q1_UH.alpha, 0.0045);
  assert.equal(r1.models.Rs.tempNode, 'Pad');

  // Exact linear data: P(T) = 4.0 + 0.02 * (T - 25) -> at 25: 4.0, at 75: 5.0, at 125: 6.0
  const measCsv = `Ref,Temperature_C,Power_W
Q1_UH,25,4.0
Q1_UH,75,5.0
Q1_UH,125,6.0`;
  const r2 = parsePowerCsv(measCsv);
  assert.equal(r2.format, 'measured');
  assert.equal(r2.models.Q1_UH.kind, 'beta');
  assert.ok(Math.abs(r2.models.Q1_UH.p0 - 4.0) < 1e-4);
  assert.ok(Math.abs(r2.models.Q1_UH.beta - 0.02) < 1e-5);
  assert.ok(r2.models.Q1_UH.r2 > 0.9999);
  assert.equal(r2.models.Q1_UH.validMinC, 25);
  assert.equal(r2.models.Q1_UH.validMaxC, 125);
});

test('power headers convert to watts before fitting, lookup and parameter calculations', () => {
  const csv = 'Ref,Temperature_C,Power_mW\nQ,25,500\nQ,75,750';
  const fit = parsePowerCsv(csv);
  assert.equal(fit.models.Q.p0, .5);
  assert.equal(fit.models.Q.beta, .005);
  assert.deepEqual(parsePowerCsv(csv, 'table').models.Q.powerTable, [[25,.5],[75,.75]]);
  for (const unit of ['uW', 'µW', 'μW']) {
    assert.deepEqual(parsePowerTable(`温度,功耗 (${unit})\n25,500000\n75,750000`), [[25,.5],[75,.75]]);
  }
  assert.deepEqual(parsePowerTable('Temp_C,P_mW\n25,500\n75,750'), [[25,.5],[75,.75]]);
  const params = parsePowerCsv('Ref,P0_mW,Slope_mW_per_K,Alpha_per_K\nQ,500,5,\nR,250,,.02');
  assert.deepEqual(params.warnings, []);
  assert.equal(params.models.Q.p0, .5);
  assert.equal(params.models.Q.beta, .005);
  assert.equal(params.models.Q.alpha, .01);
  assert.equal(params.models.R.beta, .005);
  assert.equal(parsePowerCsv('Ref,P0_kW,Beta [mW/K]\nQ,.001,5').models.Q.p0, 1);
});

test('unsupported units and ambiguous power columns cannot fall back to watts', () => {
  for (const header of ['Power_MW','Power_mw','Power_WattHours','Power_W_extra','PowerFactor','P_dBm']) {
    const result = parsePowerCsv(`Ref,Temp_C,${header}\nQ,25,1\nQ,75,2`);
    assert.equal(result.format, 'invalid');
    assert.match(result.warnings[0], /单位/);
    assert.throws(() => parsePowerTable(`Temp_C,${header}\n25,1\n75,2`), /单位/);
  }
  for (const header of ['P0_MW,Beta','P0,Slope_mW_per_s','P0,Alpha_per_F','P0_W,P0_mW,Beta','P0,Tref_F,Beta']) {
    const result = parsePowerCsv(`Ref,${header}\nQ,1,2,3`);
    assert.equal(result.format, 'invalid');
    assert.deepEqual(result.models, {});
    assert.match(result.warnings[0], /单位|重复/);
  }
});

test('repeated parameter rows remove the entire device and report physical line numbers', () => {
  const csv = '# input\nRef,P0_W,Beta\nQ,1,.1\n\nR,2,.2\n# note\nQ,3,.3\nQ,4,.4';
  const result = parsePowerCsv(csv);
  assert.deepEqual(Object.keys(result.models), ['R']);
  assert.match(result.warnings[0], /Q.*第 3 行.*第 7 行.*重复/);
  assert.match(result.warnings[1], /Q.*第 3 行.*第 8 行.*重复/);
  assert.deepEqual(parsePowerCsv('Ref,P0_W,Beta\nQ,1,.1\nQ,,.1').models, {});
});

test('absolute P(T) lookup keeps nonlinear points, node, nonmonotonic losses and endpoints', () => {
  const table = parsePowerTable('温度，功耗\n125，1.1\n25\t0.6\n85, 0.8\n150,0');
  assert.deepEqual(table, [[25,.6],[85,.8],[125,1.1],[150,0]]);
  assert.deepEqual(lookupPower(table, 25), {watts:.6,clamped:false});
  assert.deepEqual(lookupPower(table, 85), {watts:.8,clamped:false});
  assert.ok(Math.abs(lookupPower(table, 100).watts - .9125) < 1.e-12);
  assert.deepEqual(lookupPower(table, 155), {watts:0,clamped:true});
  assert.deepEqual(lookupPower(table, -10), {watts:.6,clamped:true});
  for (const s of ['', '0,1', '0,1\n0,2', '20,1\n25,-1', '25,NaN\n50,1',
    '25,0\n50,', '25,1\n50,1,2','-300,0\n50,1','25,1\n50,5001'])
    assert.throws(() => parsePowerTable(s));
  const csv = '器件,温度,功率,反馈节点\nQ,80,0.8,焊盘\nQ,0,0,Pad\nQ,120,1.4,Pad\nR,0,1,结温\nR,50,.3,Tj';
  const { models, warnings } = parsePowerCsv(csv, 'table');
  assert.deepEqual(warnings, []);
  assert.deepEqual(models.Q.powerTable, [[0,0],[80,.8],[120,1.4]]);
  assert.equal(models.Q.kind, 'power_table');
  assert.equal(models.Q.tempNode, 'Pad');
  assert.equal(models.R.tempNode, 'Junction');
  assert.throws(() => shuntPowerInput(7,3,models.Q));
  for (const bad of ['Q,5,,Pad', 'Q,25,-1,Pad', 'Q,0,3,Pad', 'Q,3,1,Tj']) {
    const partial = parsePowerCsv(csv + '\n' + bad, 'table');
    assert.deepEqual(Object.keys(partial.models), ['R']);
    assert.ok(partial.warnings.length);
  }
  assert.equal(parsePowerCsv('Ref,P0_W,Beta\nQ,0.3,0.002', 'table').models.Q.kind, 'beta');
});

test('coupled total includes distributed Joule heat exactly once', () => {
  const electrical = {copper_W: .5};
  for (const loads of [[1,2,.5], [1,2]]) {
    assert.equal(totalHeatPower({nonlinear_log:{final_powers_W: loads}, electrical}, 2), 3.5);
  }
  assert.equal(totalHeatPower({power_W:[1.5,2]}, 2), 3.5);
  assert.equal(totalHeatPower({nonlinear_log:{final_powers_W:[.5]}, electrical}, 0), .5);
});

test('power imports retain empty columns, feedback nodes and low-power coefficients', () => {
  const rows = [
    'Tref_C,Ref,P0_W,Alpha_per_K,Beta,TempNode',
    ',Q2,0.2,,0.001,Pad', '0,Rs,0.000002,0.0000001,,Junction',
    '25,bad1,,.001,,Pad', '25,bad2,1,,,Pad', '25,bad3,1,.1,invalid,Pad',
    '25,bad4,1,.1,,Body', '25,bad5,1,.1,.2,Pad',
  ];
  for (const sep of [',', ';', '\t']) {
    const {models, warnings} = parsePowerCsv(rows.join('\n').replaceAll(',', sep));
    assert.deepEqual(Object.keys(models), ['Q2', 'Rs']);
    assert.equal(warnings.length, 5);
    const q = models.Q2;
    assert.equal(q.kind, 'beta');
    assert.equal(q.tempNode, 'Pad');
    assert.ok(Math.abs(q.p0 + q.beta*(125 - q.tRef) - 0.3) < 1e-14);
    assert.equal(models.Rs.tRef, 0);
    assert.equal(models.Rs.alpha, 1e-7);
    assert.equal(models.Rs.p0, 2e-6);
  }
  const fit = parsePowerCsv('Ref,Temperature_C,Power_W,TempNode\nR,0,.1,Pad\nR,50,.2,Pad\nR,,.2,Pad\nR,20,,Pad');
  assert.equal(fit.models.R.pointsCount, 2);
  assert.equal(fit.models.R.tempNode, 'Pad');
  assert.equal(fit.warnings.length, 2);
});

test('shunt helper synchronizes the active reference without replacing split or measured losses', () => {
  const old = {kind:'alpha', enabled:true, p0:.2, alpha:.004};
  const entry = shuntPowerInput(10, 1, old);
  assert.equal(entry.watts, .1);
  assert.equal(entry.model?.p0, .1);
  assert.equal(entry.model?.alpha, .004);
  assert.equal(old.p0, .2);
  const beta = shuntPowerInput(1, .2, {kind:'beta', beta:1e-6});
  assert.equal(beta.model?.p0, .0002);
  assert.equal(beta.model?.beta, 1e-6);
  assert.equal(shuntPowerInput(0, 1, undefined).watts, 0);
  for (const m of [{kind:'mos_split'}, {kind:'beta', r2:.99}])
    assert.throws(() => shuntPowerInput(10, 1, m));
  for (const [i,r] of [[-1,1],[NaN,1],[0,-1],[1,0],[2,Infinity]])
    assert.throws(() => shuntPowerInput(i,r, undefined));
});

test('each MOS has an independent table and partial or invalid rows cannot silently change models', () => {
  const pts = [[0, 1], [120, 1.5]];
  assert.deepEqual(parseRdsOnTable(rdsTableText({krTable: pts})), pts);
  assert.equal(rdsTableText(undefined), '');
  assert.equal(rdsTableText({kind:'mos_split'}), '');
  assert.deepEqual(parseRdsOnTable('# no table'), []);
  for (const bad of ['25,1', '25,1\n25,2', '25,1\n50,-2', 'A\n25,1\n50,2', '25,1,2\n80,1.5'])
    assert.throws(() => parseRdsOnTable(bad));
});

test('thermal inputs keep measured films separate from automatic convection and carry copper heat capacity', () => {
  const nl = {convectionInputMode:'combined', radiation:{enabled:true,emissivity:.87}, orientation:'vertical'};
  const original = structuredClone(nl);
  const manual = thermalInputs({nonlinear:nl});
  assert.equal(manual.rhoCu, 8960);
  assert.equal(manual.cpCu, 385);
  assert.equal(manual.nonlinear.radiation.enabled, false);
  assert.equal(thermalInputs({nonlinear:{...nl,autoNaturalConv:true}}).nonlinear.radiation.enabled, false);
  const active = thermalInputs({rhoCu:9000,cpCu:500,nonlinear:{...nl,autoNaturalConv:true,autoRadiation:true}});
  assert.deepEqual([active.rhoCu,active.cpCu], [9000,500]);
  assert.equal(active.nonlinear.convectionInputMode, 'conv_only');
  assert.equal(active.nonlinear.orientation, 'vertical');
  assert.deepEqual(active.nonlinear.radiation, {enabled:true,emissivity:.87});
  assert.equal(thermalInputs({nonlinear:{...nl,autoNaturalConv:false,autoRadiation:true}}).nonlinear.radiation.enabled, false);
  assert.deepEqual(nl, original);
});

test('parseRdsOnTable sorts piecewise Kr(Tj) points', () => {
  const pts = parseRdsOnTable('150, 1.85\n25, 1.0\n100, 1.42');
  assert.deepEqual(pts, [
    [25, 1.0],
    [100, 1.42],
    [150, 1.85],
  ]);
});

test('raw Float32Array field slicing, exact temperature picking, and spaced Top-5 hotspot detection', () => {
  const meta = { moments: 2, cases: 1, layers: 2, ny: 20, nx: 20 };
  const buf = new Float32Array(2 * 1 * 2 * 20 * 20);
  // Put two distinct peaks on moment 1, layer 0: (5,5)=80 K and (15,15)=65 K, plus a shoulder (5,6)=75 K
  const m1l0 = extractFieldSlice(buf, meta, 1, 0, 0)!;
  m1l0[5 * 20 + 5] = 80;
  m1l0[6 * 20 + 5] = 75;
  m1l0[15 * 20 + 15] = 65;
  m1l0[4 * 20 + 16] = 50;

  // Put a different peak on layer 1 so layer separation is verified
  const m1l1 = extractFieldSlice(buf, meta, 1, 0, 1)!;
  m1l1[10 * 20 + 10] = 42;

  const pickedL0 = sampleFieldAtMM(buf, meta, 1, 0, 0, 27.5, 27.5, 100, 100, 25)!;
  assert.equal(pickedL0.ix, 5);
  assert.equal(pickedL0.iy, 5);
  assert.equal(pickedL0.tempC, 105);

  const pickedL1 = sampleFieldAtMM(buf, meta, 1, 0, 1, 52.5, 52.5, 100, 100, 25)!;
  assert.equal(pickedL1.tempC, 67);

  const boundsAll = computeFieldBounds(buf, meta, 1, 0, 'all', 25);
  assert.equal(boundsAll.maxC, 105);

  const hotspots = findTopHotspots(buf, meta, 1, 0, 0, 100, 100, 25, null, {
    count: 5,
    minDistMm: 12,
  });
  assert.equal(hotspots.length, 3);
  assert.equal(hotspots[0].tempC, 105);
  assert.equal(hotspots[1].tempC, 90);
  assert.equal(hotspots[2].tempC, 75);
});

test('recommendMeshForBoard stays under solver 650k cell limit for 200x200 mm 6-layer board', () => {
  const rec = recommendMeshForBoard(200, 200, 6);
  assert.ok(rec.estCells < 600000);
  assert.ok(rec.cellMm >= 1.5);
});

test('buildColormapLUT generates valid 256-entry RGBA lookup tables', () => {
  for (const name of ['turbo', 'inferno', 'viridis', 'engineering']) {
    const lut = buildColormapLUT(name);
    assert.equal(lut.length, 256 * 4);
    assert.equal(lut[3], 255);
    assert.equal(lut[255 * 4 + 3], 255);
  }
});

test('migrateProjectV061 preserves v0.6.1 geometry/sources and populates v1.0 defaults', () => {
  const legacy = {
    w: 90,
    h: 60,
    thick: 1.6,
    layers: 2,
    cu: [70, 70],
    topH: 8,
    botH: 5,
    sideH: 6,
    ambient: 30,
    cell: 1.0,
    heat: 10,
    cool: 5,
    steps: 10,
    mode: 'unit',
    sources: [['M1', 1, 30, 30, 6, 5, 5]],
    probes: [['P1', 1, 30, 30, 2, 2]],
  };
  const migrated = migrateProjectV061(legacy);
  assert.equal(migrated.w, 90);
  assert.equal(migrated.layers, 2);
  assert.equal(migrated.gaps.length, 1);
  assert.equal(migrated.mode, 'unit');
  assert.equal(migrated.runMode, 'pulse');
  assert.equal(migrated.sources[0][0], 'M1');
  assert.equal(migrated.nonlinear.enabled, false);
  assert.ok(createDefaultProject().sources.length === 7);
  assert.deepEqual(createDefaultProject().files, []);
});

test('buildStarterBoardItems clears sources, probes, and packages to 0 for user Gerber imports', () => {
  const userBoard = buildStarterBoardItems(60, 40, 2, false);
  assert.equal(userBoard.sources.length, 0);
  assert.equal(userBoard.probes.length, 0);
  assert.equal(userBoard.packages.length, 0);

  const sampleBoard = buildStarterBoardItems(80, 60, 2, true);
  assert.equal(sampleBoard.sources.length, 6);
  assert.ok(sampleBoard.sources.every((s) => s[2] > 0 && s[2] < 80 && s[3] > 0 && s[3] < 60));
});

test('computeZoomAtCursor keeps the PCB coordinate under the pointer pinned on screen', () => {
  const cssW = 800;
  const cssH = 600;
  const boardW = 100;
  const boardH = 72;
  const pad = 28;
  const cursorX = 180; // near top-left edge of board
  const cursorY = 140;

  const baseScale = Math.min((cssW - pad * 2) / boardW, (cssH - pad * 2) / boardH);
  const ox1 = (cssW - boardW * baseScale) / 2;
  const oy1 = (cssH - boardH * baseScale) / 2;
  const xMmBefore = (cursorX - ox1) / baseScale;
  const yMmBefore = boardH - (cursorY - oy1) / baseScale;

  const next = computeZoomAtCursor({
    cssW,
    cssH,
    boardW,
    boardH,
    pad,
    zoom: 1,
    pan: [0, 0],
    cursorX,
    cursorY,
    zoomFactor: 2.5,
  });

  assert.equal(next.zoom, 2.5);
  const s2 = baseScale * next.zoom;
  const ox2 = (cssW - boardW * s2) / 2 + next.pan[0];
  const oy2 = (cssH - boardH * s2) / 2 + next.pan[1];
  const sxAfter = ox2 + xMmBefore * s2;
  const syAfter = oy2 + (boardH - yMmBefore) * s2;

  assert.ok(Math.abs(sxAfter - cursorX) < 0.05, `Expected X pinned at ${cursorX}, got ${sxAfter}`);
  assert.ok(Math.abs(syAfter - cursorY) < 0.05, `Expected Y pinned at ${cursorY}, got ${syAfter}`);
});

test('computeFocusViewForPoint centers an edge/corner component onto viewport center', () => {
  const cssW = 800;
  const cssH = 600;
  const boardW = 100;
  const boardH = 72;
  const pad = 28;
  const targetX = 8;
  const targetY = 66;

  const res = computeFocusViewForPoint({
    cssW,
    cssH,
    boardW,
    boardH,
    pad,
    targetX,
    targetY,
    targetW: 5,
    targetH: 4,
    currentZoom: 1,
  });

  assert.ok(res.zoom >= 2.2 && res.zoom <= 8.0);
  const baseScale = Math.min((cssW - pad * 2) / boardW, (cssH - pad * 2) / boardH);
  const s = baseScale * res.zoom;
  const ox = (cssW - boardW * s) / 2 + res.pan[0];
  const oy = (cssH - boardH * s) / 2 + res.pan[1];
  const sx = ox + targetX * s;
  const sy = oy + (boardH - targetY) * s;

  assert.ok(Math.abs(sx - cssW / 2) < 0.2, `Expected centered X=${cssW / 2}, got ${sx}`);
  assert.ok(Math.abs(sy - cssH / 2) < 0.2, `Expected centered Y=${cssH / 2}, got ${sy}`);
});

test('pruneOrphanedSourceBindings removes orphaned Cauer packages & P(T) models and propagates renames', () => {
  const proj = createDefaultProject();
  proj.nonlinear.powerModels = {
    Q1_UH: { enabled: true, kind: 'alpha', p0: 4, alpha: 0.004 },
    Q2_UL: { enabled: true, kind: 'alpha', p0: 4, alpha: 0.004 },
  };

  // Rename Q1_UH -> Q1_TOP
  proj.sources[0][0] = 'Q1_TOP';
  const r1 = pruneOrphanedSourceBindings(proj, { Q1_UH: 'Q1_TOP' });
  assert.equal(r1.removedPackages, 0);
  assert.equal(getPackageName(proj.packages[0]), 'Q1_TOP');
  assert.equal(proj.packages[0].stages.length, 4);
  assert.ok(proj.nonlinear.powerModels.Q1_TOP);
  assert.equal(proj.nonlinear.powerModels.Q1_UH, undefined);

  // Clear all sources to 0 -> must wipe all packages & powerModels cleanly
  proj.sources = [];
  const r2 = pruneOrphanedSourceBindings(proj);
  assert.equal(r2.removedPackages, 3);
  assert.equal(r2.removedPowerModels, 2);
  assert.equal(proj.packages.length, 0);
  assert.deepEqual(proj.nonlinear.powerModels, {});

  // Migration preserves explicitly empty sources & probes arrays
  const migrated = migrateProjectV061({ ...proj, sources: [], probes: [] });
  assert.deepEqual(migrated.sources, []);
  assert.deepEqual(migrated.probes, []);
});

test('computeMeshPresetsAndStats computes ordered presets and flags coarse source coverage', () => {
  const stats = computeMeshPresetsAndStats(100, 72, 4, 2.5, [['Q1', 1, 50, 36, 3.0, 2.5, 4.0]]);
  assert.ok(stats.presets.fast >= stats.presets.engineering);
  assert.ok(stats.presets.engineering >= stats.presets.fine);
  assert.equal(stats.smallestSource?.name, 'Q1');
  assert.equal(stats.quality, 'coarse'); // 2.5mm source on 2.5mm cell -> ~1.0 cell (< 1.5)

  const fineStats = computeMeshPresetsAndStats(100, 72, 4, 0.75, [['Q1', 1, 50, 36, 5.0, 4.0, 4.0]]);
  assert.equal(fineStats.quality, 'ok');
});

test('sampleActiveThermalAtMM & computeFieldBounds support packed global+submodel fields with smooth bilinear readout', () => {
  // Global 4x4 grid on 40x40 mm (10 mm cell), Submodel 4x4 grid on [10..30]x[10..30] mm (5 mm cell)
  const gMeta = { moments: 1, cases: 1, layers: 1, ny: 4, nx: 4, offset_floats: 0 };
  const sMeta = {
    moments: 1,
    cases: 1,
    layers: 1,
    ny: 4,
    nx: 4,
    offset_floats: 16,
    x0_mm: 10,
    y0_mm: 10,
    w_mm: 20,
    h_mm: 20,
    dx_mm: 5,
    dy_mm: 5,
  };
  const buf = new Float32Array(32);
  // Global field has a sharp step between col 1 (40 K) and col 2 (20 K) at x = 20 mm
  for (let y = 0; y < 4; y++) {
    buf[y * 4 + 0] = 10;
    buf[y * 4 + 1] = 40;
    buf[y * 4 + 2] = 20;
    buf[y * 4 + 3] = 5;
  }
  // Submodel field has a sharper fine hotspot peak of 55 K at (1,1) -> center (17.5, 17.5) mm
  for (let i = 16; i < 32; i++) buf[i] = 30;
  buf[16 + 1 * 4 + 1] = 55;

  const resData = { fields_meta: gMeta, submodel_fields_meta: sMeta };

  // Bounds must include fine submodel peak (25 + 55 = 80 °C), NOT clipped by global max (65 °C)
  const bounds = computeFieldBounds(buf, gMeta, 0, 0, 'all', 25, null, sMeta);
  assert.equal(bounds.maxC, 80);

  // Inside submodel window: uses submodel field & reports source === 'submodel'
  const sIn = sampleActiveThermalAtMM(buf, resData, 0, 0, 0, 17.5, 17.5, 40, 40, 25)!;
  assert.equal(sIn.source, 'submodel');
  assert.equal(sIn.cellMm, 5);
  assert.equal(sIn.bilinearTempC, 80);

  // Outside submodel window: falls back to global field and stays continuous across cell boundary x=20mm!
  const leftOfBorder = sampleActiveThermalAtMM(buf, { fields_meta: gMeta }, 0, 0, 0, 19.9, 15, 40, 40, 25)!;
  const rightOfBorder = sampleActiveThermalAtMM(buf, { fields_meta: gMeta }, 0, 0, 0, 20.1, 15, 40, 40, 25)!;
  assert.equal(leftOfBorder.source, 'global');
  // Nearest-cell jumps 20 °C across x=20, while bilinear changes smoothly (< 0.5 °C over 0.2 mm!)
  assert.ok(Math.abs(leftOfBorder.tempC - rightOfBorder.tempC) >= 19.9);
  assert.ok(Math.abs(leftOfBorder.bilinearTempC - rightOfBorder.bilinearTempC) < 0.5);
});



test('verification refines the active model and rejects ineffective time refinements', () => {
  const payload = { cell: 2, steps: 8, runMode: 'pulse', submodel: { enabled: true, margin_mm: 15, fine_cell_mm: 0.5 } };
  const result = { submodel: { mesh: { dx_f_mm: 0.5, dy_f_mm: 0.5 } } };
  const mesh = verificationRequest(payload, result, 'mesh');
  assert.equal(mesh.path, '/submodel');
  assert.equal(mesh.body.cell, 2);
  assert.equal(mesh.body.submodel.margin_mm, 15);
  assert.ok(mesh.body.submodel.fine_cell_mm < 0.5);
  const steps = verificationRequest(payload, result, 'steps');
  assert.equal(steps.path, '/submodel');
  assert.equal(steps.body.steps, 16);
  assert.equal(steps.body.submodel.fine_cell_mm, 0.5);
  assert.throws(() => verificationRequest({ ...payload, runMode: 'steady' }, result, 'steps'));
  assert.throws(() => verificationRequest({ ...payload, runMode: 'periodic', steps: 12 }, result, 'steps'));
  assert.throws(() => verificationRequest(payload, {}, 'mesh'));
  assert.equal(verificationRequest({ ...payload, submodel: { enabled: false } }, {}, 'mesh').path, '/run');
});

test('evaluateThermalVerdict returns three-state conclusion and marks missing Cauer Tj', () => {
  const passRes = evaluateThermalVerdict({ peakC: 162.5, tLimitC: 175, converged: true, hasCauerTj: true });
  assert.equal(passRes.verdict, 'pass');
  assert.equal(passRes.label, '通过');
  assert.equal(passRes.marginK, 12.5);
  assert.equal(passRes.tjConclusion, 'available');

  const exceedRes = evaluateThermalVerdict({ peakC: 190.2, tLimitC: 175, converged: true, hasCauerTj: false });
  assert.equal(exceedRes.verdict, 'exceeded');
  assert.equal(exceedRes.label, '超限');
  assert.equal(exceedRes.marginK, -15.2);
  assert.equal(exceedRes.tjConclusion, '无结温结论');

  const fuseRes = evaluateThermalVerdict({
    peakC: 410,
    tLimitC: 175,
    converged: false,
    fuse: true,
    stopReason: 'extreme_temp_fuse',
    hasCauerTj: false,
  });
  assert.equal(fuseRes.verdict, 'undetermined');
  assert.equal(fuseRes.label, '无法判定');
  assert.equal(fuseRes.stopReason, 'extreme_temp_fuse');
  assert.equal(fuseRes.tjConclusion, '无结温结论');

  const nonConv = evaluateThermalVerdict({ peakC: 120, tLimitC: 175, converged: false });
  assert.equal(nonConv.verdict, 'undetermined');
  assert.equal(nonConv.label, '无法判定');
});

test('validateEnvironmentCombo rejects bare board with sealed_cavity and accepts enclosures', () => {
  const bad = validateEnvironmentCombo('bare', 'sealed_cavity');
  assert.equal(bad.ok, false);
  assert.ok(bad.message.includes('裸板'));
  assert.equal(validateEnvironmentCombo('bare', 'natural').ok, true);
  assert.equal(validateEnvironmentCombo('plastic', 'sealed_cavity').ok, true);
  assert.equal(validateEnvironmentCombo('metal', 'sealed_cavity').ok, true);
  assert.equal(validateEnvironmentCombo('sealed', 'sealed_cavity').ok, true);
});

test('validateEnclosureClearance checks inner height against board thickness and top/bottom gaps', () => {
  const cavity = { mode: 'metal', height: 10, wall: 2 };
  for (const gaps of [{topGap: 0}, {botGap: 0}, {botGap: 4.4}, {topGap: 4.4}, {botGap: NaN}]) {
    assert.equal(validateEnclosureClearance({...cavity, ...gaps}, 1.6).ok, false);
  }
  assert.equal(validateEnclosureClearance(cavity, 1.6).ok, true);
  assert.equal(validateEnclosureClearance({...cavity, topGap: .001}, 1.6).ok, true);
  assert.equal(validateEnclosureClearance({ mode: 'bare', height: 2, wall: 1, topGap: 9, botGap: 9 }, 1.6).ok, true);
  const ok = validateEnclosureClearance({ mode: 'metal', height: 20, wall: 2, topGap: 6, botGap: 4 }, 1.6);
  assert.equal(ok.ok, true);
  assert.equal(ok.innerHeightMm, 16);

  const tooTight = validateEnclosureClearance({ mode: 'plastic', height: 12, wall: 2, topGap: 4, botGap: 4 }, 1.6);
  assert.equal(tooTight.ok, false);
  assert.ok(tooTight.message.includes('超出壳体净高'));

  const neg = validateEnclosureClearance({ mode: 'metal', height: 20, wall: 2, topGap: -1, botGap: 2 }, 1.6);
  assert.equal(neg.ok, false);
  assert.ok(neg.message.includes('负数'));
});

test('migrateProjectV061 migrates sealed mode to metal and sets Stage 1 enclosure and submodel defaults', () => {
  const migrated = migrateProjectV061({
    w: 80,
    h: 60,
    layers: 2,
    environment: { mode: 'sealed', wall: 2.5, height: 18, topGap: 5, botGap: 4 },
    submodel: { enabled: true, adaptive: true, margin_mm: 10 },
  });
  assert.equal(migrated.environment.mode, 'metal');
  assert.equal(typeof migrated.environment.inside, 'number');
  assert.equal(typeof migrated.environment.base, 'number');
  assert.equal(typeof migrated.environment.grams, 'number');
  assert.equal(migrated.submodel.window_strategy, 'adaptive');
  assert.equal(migrated.submodel.flux_tol_pct, 5);
  assert.equal(migrated.submodel.seam_tol_K, 1);
  assert.equal(migrated.submodel.max_margin_trials, 3);

  const def = createDefaultProject();
  assert.equal(def.environment.mode, 'bare');
  assert.equal(typeof def.environment.inside, 'number');
  assert.equal(def.submodel.window_strategy, 'fixed');
  assert.equal(def.submodel.flux_tol_pct, 5);
  assert.equal(def.submodel.seam_tol_K, 1);
  assert.equal(def.submodel.max_margin_trials, 3);
});

test('findActiveTopHotspots merges global and multiple fine windows and suppresses overlapped coarse peaks', () => {
  const gMeta = { moments: 1, cases: 1, layers: 1, ny: 4, nx: 4, offset_floats: 0 };
  const w1 = {
    moments: 1, cases: 1, layers: 1, ny: 2, nx: 2, offset_floats: 16,
    x0_mm: 0, y0_mm: 0, w_mm: 20, h_mm: 20, dx_mm: 10, dy_mm: 10,
  };
  const w2 = {
    moments: 1, cases: 1, layers: 1, ny: 2, nx: 2, offset_floats: 20,
    x0_mm: 20, y0_mm: 20, w_mm: 20, h_mm: 20, dx_mm: 10, dy_mm: 10,
  };
  const buf = new Float32Array(24);
  // Global board: put a huge stale coarse peak inside w1 at (1,1)=90 and a real outside peak at (0,3)=55
  buf[1 * 4 + 1] = 90;
  buf[0 * 4 + 3] = 55;
  // Fine window w1: actual peak is 70 K
  buf[16 + 0] = 70;
  // Fine window w2: actual peak is 80 K
  buf[20 + 3] = 80;

  const hits = findActiveTopHotspots(
    buf,
    { fields_meta: gMeta, window_fields_meta: [w1, w2] },
    0,
    0,
    0,
    40,
    40,
    25,
    null,
    { count: 5, minDistMm: 4 }
  );
  assert.equal(hits[0].source, 'submodel');
  assert.equal(hits[0].tempC, 105);
  assert.equal(hits[1].source, 'submodel');
  assert.equal(hits[1].tempC, 95);
  assert.equal(hits[2].source, 'global');
  assert.equal(hits[2].tempC, 80);
  // Overlapped global coarse peak of 90 K (115 °C) inside w1 must NOT appear
  assert.ok(hits.every((h) => h.tempC !== 115));
});

test('rectangular heating outside copper is flagged without mutating an existing report', () => {
  const src = [['Q1', 1, 10, 10, 4, 4, 1]];
  const port = {name:'Q1', role:'source', raw:.9097, warnings:[]};
  assert.match(buildSourceAuditRows(src, [port])[0].warnings[0], /9\.03%/);
  assert.deepEqual(port.warnings, []);
  for (const extra of [{raw:1}, {copperOnly:true}, {pad_shares:[{share:1}]}])
    assert.deepEqual(buildSourceAuditRows(src, [{...port, ...extra}])[0].warnings, []);
});

test('buildSourceAuditRows and formatPeakMemory handle available and missing solver metrics cleanly', () => {
  const rows = buildSourceAuditRows(
    [['Q1', 1, 10, 10, 4, 4, 3.5], ['Q2', 1, 20, 20, 4, 4, 2.0]],
    [{ role: 'source', name: 'Q1', layer: 1, power_W: 3.5, area_mm2: 16, fill: 0.42, raw: 0.85, cells: 4, copperOnly: true, via_count: 0, warnings: ['铜覆盖 <50%'] }]
  );
  assert.equal(rows.length, 2);
  assert.equal(rows[0].available, true);
  assert.equal(rows[0].fillPct, 42);
  assert.equal(rows[0].rawPct, 85);
  assert.equal(rows[0].viaCount, 0);
  assert.equal(rows[0].warnings[0], '铜覆盖 <50%');
  assert.equal(rows[1].available, false);
  assert.equal(rows[1].fillPct, null);

  const nativeMem = formatPeakMemory({ peak_os_mb: 142.34, peak_python_mb: 28.5, memory_scope: 'native_process_peak' });
  assert.ok(nativeMem.osLabel.includes('142.3 MB'));
  assert.ok(nativeMem.pythonLabel.includes('28.50 MB'));

  const wasmMem = formatPeakMemory({ peak_os_mb: null, peak_python_mb: 19.25 });
  assert.ok(wasmMem.osLabel.includes('WASM'));
  assert.ok(wasmMem.pythonLabel.includes('19.25 MB'));
  assert.equal(wasmMem.scope, 'wasm_python_tracemalloc');
});

test('desktop window mesh, CPU and cache choices survive project reload independently of margin adaptation', () => {
  const store = new StateStore();
  const defaults = { smart_mesh: false, cpu_solver: 'auto', reuse_cache: true };
  assert.deepEqual(submodelDesktopOptions(store.state.project.submodel), defaults);
  store.loadProject({ submodel: { enabled: true, adaptive: true } });
  assert.deepEqual(submodelDesktopOptions(store.state.project.submodel), defaults);
  for (const cpu_solver of ['amgcl', 'direct']) {
    const saved = { smart_mesh: true, cpu_solver, reuse_cache: false };
    Object.assign(store.state.project.submodel, saved);
    store.loadProject(JSON.parse(store.serializeProject()));
    const sub = store.state.project.submodel;
    assert.equal(sub.window_strategy, 'adaptive');
    assert.deepEqual(submodelDesktopOptions(sub), saved);
    const request = verificationRequest({ submodel: sub }, { submodel: { mesh: { dx_f_mm: 0.5, dy_f_mm: 0.5 } } }, 'mesh');
    assert.deepEqual(submodelDesktopOptions(request.body.submodel), saved);
  }
  store.loadProject({ submodel: { cpu_solver: 'invalid', smart_mesh: 'false', reuse_cache: null } });
  assert.deepEqual(submodelDesktopOptions(store.state.project.submodel), defaults);
});

test('submodel reports separate coarse and local backends, CPU use and configured limits', () => {
  assert.equal(formatSubmodelSolver({ elapsed_ms: 10 }), '');
  const phases = { coarse: { superlu: 2, seconds: 0.3 }, local: { pardiso: 9, seconds: 2.1, symbolic_reuses: 8 } };
  const summary = formatSubmodelSolver({ phases, elapsed_ms: 3500, mean_active_cores: 1.34,
    mkl_thread_limit: 4, face_worker_limit: 2 });
  for (const item of ['粗板 SuperLU', '细窗 MKL Pardiso', '复用结构 8 次', '建网及其他 1.10 s',
    '进程平均用核 1.34', 'MKL 线程上限 4', '铜层建网线程上限 2']) assert.ok(summary.includes(item), summary);
  const serial = formatSubmodelSolver({ phases: { coarse: phases.coarse, local: phases.coarse }, mkl_thread_limit: 4 });
  assert.ok(!serial.includes('MKL'));
  assert.ok(!formatPeakMemory({ peak_os_mb: 140, peak_python_mb: null }).summary.includes('—'));
});

test('native Q3 window reports extra island nodes and gross and net flux separately', () => {
  const summary = formatSubmodelMesh({ mesh: { mode: 'native', leaves: 33469, reference: 32522,
    xy_leaves: 5580, xy_reference: 5580, island_nodes: 947, island_cut_cells: 80,
    multi_island_cells: 925, multi_island_layer_cells: 1023, island_via_contacts: 12, reduction_bypassed: true } });
  for (const field of ['33469 / 32522', '5580 / 5580', '多铜岛平面单元 925', '逐层多岛单元 1023',
    '新增独立铜岛节点 947', '定温截断带单元 80', '铜岛过孔接触 12', '放宽自由度缩减要求'])
    assert.ok(summary.includes(field), summary);
  assert.doesNotMatch(summary, /减少/);
  assert.equal(formatSubmodelFlux({ cut_pct_of_steady_power: .0236, side_pct_of_steady_power: 1.674 }),
    '净差 0.0236% · 各边绝对差之和 1.674%');
  assert.equal(formatSubmodelFlux({ cut_pct_of_steady_power: 0 }), '净差 0%');
  assert.equal(formatSubmodelFlux(undefined), '');
});

test('window diagnostics distinguish accepted PCG solves, direct fallback, mesh savings and cache hits', () => {
  assert.equal(formatSubmodelMesh({}), '');
  assert.match(formatSubmodelMesh({ mesh: { mode: 'native', leaves: 80, reference: 200 } }),
    /原生四叉树网格.*求解自由度 \/ 均匀参考自由度 80 \/ 200.*60\.0%/);
  for (const mode of ['smart', 'uniform']) {
    const summary = formatSubmodelMesh({ mesh: { mode, native_reason: '不支持此边界', reason: '投影状态' } });
    assert.match(summary, /原生四叉树回退原因：不支持此边界.*投影状态/);
  }
  assert.match(formatSubmodelMesh({ mesh: { mode: 'smart', leaves: 150, reference: 200 } }),
    /窗内智能加密.*150 \/ 200.*25\.0%/);
  assert.match(formatSubmodelMesh({ mesh: { mode: 'uniform', leaves: 200, reference: 200, reason: '节省不足' } }),
    /均匀细网格.*节省不足/);
  const native = { calls: 4, iterations: 21, warm_starts: 2, max_residual_W: 1e-10, threads: 8,
    actual_threads: 7, team_samples: 3, min_observed_threads: 6, fallback: 'solution_rejected' };
  const phases = { coarse: { superlu: 1 }, local: { native, pardiso: 1 } };
  const cache = { enabled: true, global_hit: true, window_hits: 2, factor_hits: 7 };
  const summary = formatSubmodelSolver({ phases, cache, raster: { max_workers: 4 } });
  for (const item of ['细窗 AMGCL/PCG + MKL Pardiso', '校验通过 4 次', '迭代 21 次', '热启动 2 次',
    '1.00e-10 W', '请求 8 线程', '末次实测 7 线程', '实测最少 6 线程', '回退到直接法（解未通过校验）', '光栅化最多 4 线程',
    '粗板命中', '窗口命中 2 次', '因子命中 7 次']) assert.ok(summary.includes(item), summary);
  native.calls = 0;
  const fallback = formatSubmodelSolver({ phases, cache: { enabled: false } });
  assert.match(fallback, /细窗 MKL Pardiso.*回退到直接法.*求解缓存已关闭/);
  assert.doesNotMatch(fallback, /AMGCL\/PCG|校验通过|实测|缓存命中/);
});

test('BUK7Q6R0-40H fits Fig. 5 single shot at fixed mounting base and Table 6 max', () => {
  const rc = BUK7Q6R0_CAUER;
  const n = rc.length;
  assert.ok(rc.every(([r,c]) => r>0 && c>0));
  const summary = summarizeCauerStages(rc);
  assert.ok(Math.abs(summary.totalR - 2.3) < 1e-10);
  assert.ok(summary.totalC < 0.02);
  // Independent backward-Euler transient with a 1 W input. Each row is
  // C/dt + the conductance to the next node and the previous one (if any).
  const T = Array(n).fill(0);
  let t = 0;
  const anchors = [0.00337093,0.02577804,0.16387022,0.79615939,1.84289238,2.28296894,2.2948273];
  for (const [i,z] of anchors.entries()) {
    const end = 10**(i-6);
    const dt = (end-t)/2000;
    const upper = Array(n).fill(0);
    for (let step=0; step<2000; step++) {
      for (let j=0; j<n; j++) {
        const left = j ? 1/rc[j-1][0] : 0;
        const right = 1/rc[j][0];
        const mass = rc[j][1]/dt;
        const diag = mass + right + left*(1-(j ? upper[j-1] : 0));
        T[j] = (mass*T[j] + (j ? left*T[j-1] : 1))/diag;
        upper[j] = right/diag;
      }
      for (let j=n-2; j>=0; j--) T[j] += upper[j]*T[j+1];
    }
    assert.ok(Math.abs(T[0]/z-1) < 0.01, `Zth at ${end}s = ${T[0]}`);
    t = end;
  }
});

test('Cauer 4-stage / 6-stage presets, legacy 2-stage migration, and solver dict serialization work seamlessly', () => {
  const legacy = ['Q1', 0.8, 1.2, 0.015, 0.06];
  const normLegacy = normalizeCauerPackage(legacy);
  assert.equal(normLegacy.name, 'Q1');
  assert.deepEqual(normLegacy.stages, [[0.8, 0.015], [1.2, 0.06]]);

  const pkg4 = createCauerPackage('Q2', 4);
  const pkg6 = createCauerPackage('Q3', 6);
  assert.equal(pkg4.stages.length, 4);
  assert.equal(pkg6.stages.length, 6);

  const sum4 = summarizeCauerStages(pkg4.stages);
  assert.equal(sum4.order, 4);
  assert.ok(Math.abs(sum4.totalR - 1.4) < 1e-6);

  const sum6 = summarizeCauerStages(pkg6.stages);
  assert.equal(sum6.order, 6);
  assert.ok(Math.abs(sum6.totalR - 1.4) < 1e-6);

  const migrated = migrateProjectV061({
    w: 80,
    h: 60,
    layers: 2,
    sources: [['Q1', 1, 20, 20, 5, 5, 3], ['Q2', 1, 40, 20, 5, 5, 3], ['Q3', 1, 60, 20, 5, 5, 3]],
    packages: [legacy, pkg4, pkg6],
  });
  assert.equal(migrated.packages[0].stages.length, 2);
  assert.equal(migrated.packages[1].stages.length, 4);
  assert.equal(migrated.packages[2].stages.length, 6);

  const solverDict = buildCauerSolverDict(migrated.sources, [...migrated.packages, createCauerPackage('ORPHAN', 4)]);
  assert.deepEqual(Object.keys(solverDict).sort(), ['Q1', 'Q2', 'Q3']);
  assert.equal(solverDict.Q1.length, 2);
  assert.equal(solverDict.Q2.length, 4);
  assert.equal(solverDict.Q3.length, 6);

  // Rename legacy array format cleanly too
  const projLegacy = { sources: [['Q1_NEW', 1, 20, 20, 5, 5, 3]], packages: [['Q1', 0.8, 1.2, 0.015, 0.06]], nonlinear: { powerModels: {} }, multistage: [] };
  pruneOrphanedSourceBindings(projLegacy, { Q1: 'Q1_NEW' });
  assert.equal(projLegacy.packages.length, 1);
  assert.equal(getPackageName(projLegacy.packages[0]), 'Q1_NEW');
});

test('fosterToCauer reproduces 4-stage and 6-stage MOS Foster impedance across 5+ decades of frequency', () => {
  const foster4 = [
    { r: 0.08, tau: 1e-4 },
    { r: 0.22, tau: 1.5e-3 },
    { r: 0.45, tau: 2e-2 },
    { r: 0.65, tau: 0.18 },
  ];
  const foster6 = [
    { r: 0.04, tau: 2e-5 },
    { r: 0.09, tau: 1.8e-4 },
    { r: 0.16, tau: 1.2e-3 },
    { r: 0.26, tau: 8e-3 },
    { r: 0.38, tau: 5.5e-2 },
    { r: 0.47, tau: 0.35 },
  ];

  for (const foster of [foster4, foster6]) {
    const cauer = fosterToCauer(foster);
    assert.equal(cauer.length, foster.length);
    for (const [r, c] of cauer) {
      assert.ok(r > 0 && Number.isFinite(r), `Invalid Cauer R: ${r}`);
      assert.ok(c > 0 && Number.isFinite(c), `Invalid Cauer C: ${c}`);
    }
    const rSumIn = foster.reduce((a, b) => a + b.r, 0);
    const rSumOut = cauer.reduce((a, [r]) => a + r, 0);
    assert.ok(Math.abs(rSumOut - rSumIn) < 1e-6, `Total Rth mismatch: ${rSumOut} vs ${rSumIn}`);

    for (const exp of [-2, -1, 0, 1, 2, 3, 4, 5]) {
      const w = 10 ** exp;
      const zF = evalFosterImpedanceComplex(foster, w);
      const zC = evalCauerImpedanceComplex(cauer, w);
      const err = Math.hypot(zC.re - zF.re, zC.im - zF.im);
      const mag = Math.max(Math.hypot(zF.re, zF.im), 1e-12);
      assert.ok(err / mag < 1e-5, `Order ${foster.length} freq ${w} rad/s rel err=${err / mag}`);
    }
  }
  assert.ok(CAUER_PRESETS[4].stages.length === 4 && CAUER_PRESETS[6].stages.length === 6);
});

test('recommendSnapshotStep and estimateSnapshotFrames match engineering targets (1s->100ms, 20s->1s) and enforce caps', () => {
  const r1 = recommendSnapshotStep(1.0);
  assert.equal(r1.stepSec, 0.1);
  assert.equal(r1.unit, 'ms');
  assert.equal(r1.displayVal, 100);

  const r20 = recommendSnapshotStep(20.0);
  assert.equal(r20.stepSec, 1);
  assert.equal(r20.unit, 's');
  assert.equal(r20.displayVal, 1);

  const r4 = recommendSnapshotStep(4.0);
  assert.equal(r4.stepSec, 0.2);
  assert.equal(r4.unit, 'ms');

  assert.equal(formatTimeLabel(null), '稳态');
  assert.equal(formatTimeLabel(0), '0 s');
  assert.equal(formatTimeLabel(0.1), '100 ms');
  assert.equal(formatTimeLabel(1.5), '1.5 s');
  assert.equal(formatTimeLabel(20), '20 s');

  const e1 = estimateSnapshotFrames(1.0, 0.1, { layers: 4, nx: 60, ny: 40, cases: 1 });
  assert.equal(e1.count, 11);
  assert.equal(e1.capped, false);

  const e20 = estimateSnapshotFrames(20.0, 1.0, { layers: 4, nx: 60, ny: 40, cases: 1 });
  assert.equal(e20.count, 21);
  assert.equal(e20.capped, false);

  const eCapped = estimateSnapshotFrames(20.0, 0.01, { layers: 4, nx: 60, ny: 40, cases: 1, maxFrames: 60 });
  assert.equal(eCapped.capped, true);
  assert.equal(eCapped.count, 60);

  const p = createDefaultProject();
  assert.equal(computeProjectTotalDuration({ ...p, runMode: 'pulse', heat: 1, cool: 0 }), 1);
  assert.equal(computeProjectTotalDuration({ ...p, runMode: 'steady' }), 0);
  assert.equal(computeProjectTotalDuration({ ...p, runMode: 'multistage', multistage: [{ t: 0, powers: {} }, { t: 5, powers: {} }] }), 5);
  assert.equal(computeProjectTotalDuration({ ...p, runMode: 'periodic', periodic: { period_s: 2, cycles: 3 } }), 6);
});

test('extractPointTimeSeries, findClosestTransientMoment, timeline bounds, and Float32 base64 roundtrip work accurately', () => {
  // 4 moments: 0=steady(80K), 1=0s(0K), 2=0.5s(20K), 3=1.0s(50K); 1 case, 1 layer, 2x2
  const meta = { moments: 4, cases: 1, layers: 1, ny: 2, nx: 2, offset_floats: 0 };
  const buf = new Float32Array([
    80, 80, 80, 80,
    0, 0, 0, 0,
    20, 20, 20, 20,
    50, 50, 50, 50,
  ]);
  const res = {
    fields_meta: meta,
    moment_times_s: [null, 0.0, 0.5, 1.0],
    moment_labels: ['持续发热稳态', '0 s', '500 ms', '1 s (加热结束)'],
  };

  const closest = findClosestTransientMoment(res.moment_times_s, 0.42);
  assert.deepEqual(closest, { momentIdx: 2, timeSec: 0.5 });

  // Timeline bounds scans transient frames (1..3) -> rise [0, 50], ignoring steady 80K
  const tb = computeFieldBounds(buf, meta, 'timeline', 0, 'all', 25);
  assert.equal(tb.minC, 25);
  assert.equal(tb.maxC, 75);

  const series = extractPointTimeSeries(buf, res, { layer: 1, xMm: 25, yMm: 25 }, { caseIdx: 0, ambientC: 25, wMm: 50, hMm: 50 });
  assert.deepEqual(series.times, [0.0, 0.5, 1.0]);
  assert.deepEqual(series.tempsC, [25, 45, 75]);
  assert.equal(series.steadyC, 105);
  assert.equal(series.peakC, 75);
  assert.equal(series.peakT, 1.0);

  // Base64 Float32 lossless roundtrip
  const b64 = encodeFloat32Base64(buf);
  const decoded = decodeFloat32Base64(b64);
  assert.equal(decoded.length, buf.length);
  for (let i = 0; i < buf.length; i++) assert.equal(decoded[i], buf[i]);

  // StateStore: default scaleMode is 'timeline'; save with simulation + reload restores curves, visibility & fieldData; new setResult clears old state
  const store = new StateStore();
  assert.equal(store.state.view.scaleMode, 'timeline');
  store.setResult(res, buf, { maxBoardC: 75, totalP: 10, balanceW: 0 }, {});
  assert.equal(store.state.view.momentIdx, 3);
  store.addPickedCurve(series);
  store.setHideDefaultCurves(true);
  store.toggleSeriesVisibility('P_Q1_edge');
  assert.equal(store.state.view.pickedCurves.length, 1);

  const savedJson = store.serializeProject({ includeSimulation: true });
  const store2 = new StateStore();
  store2.loadProject(JSON.parse(savedJson));
  assert.equal(store2.state.view.pickedCurves.length, 1);
  assert.equal(store2.state.view.hideDefaultCurves, true);
  assert.deepEqual(store2.state.view.hiddenSeriesKeys, ['P_Q1_edge']);
  assert.equal(store2.state.result.fieldData.length, buf.length);
  assert.equal(store2.state.view.momentIdx, 3);
  assert.equal(store2.state.view.timelineSyncBound, false);

  // Running a new simulation clears old picked curves, lastPick, and visibility filters
  store2.updateView({ lastPick: { layer: 1, xMm: 10, yMm: 10, tempC: 50, riseK: 25 } });
  store2.setResult(res, buf, { maxBoardC: 75, totalP: 10, balanceW: 0 }, {});
  assert.equal(store2.state.view.pickedCurves.length, 0);
  assert.equal(store2.state.view.lastPick, null);
  assert.equal(store2.state.view.hideDefaultCurves, false);
  assert.deepEqual(store2.state.view.hiddenSeriesKeys, []);
});


