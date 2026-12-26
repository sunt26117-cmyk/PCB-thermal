import test from 'node:test';
import assert from 'node:assert/strict';
import {
  verificationRequest,
  recommendStackup,
  rebalanceGaps,
  checkThicknessClosure,
  computeHeatsinkEquivalent,
  parsePowerCsv,
  parseRdsOnTable,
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
} from './physics-utils.js';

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
  assert.equal(proj.packages[0][0], 'Q1_TOP');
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
