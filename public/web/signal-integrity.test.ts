import assert from 'node:assert/strict';
import test from 'node:test';
import { multiConfig, multiWindow } from './signal-integrity-multi.js';
import { releaseSegmentFields, segmentCoupling } from './signal-integrity.js';
import { screenRequest, screenRows, cellEvidence } from './signal-integrity-screen.js';
import { matchingReturns, returnRequest } from './signal-integrity-returns.js';
import {
  WAVE_FIELDS, boardHit, boardTransform, nearestSample, netBounds, pointInRings,
  portValue, timeTicks, waveRange, zoomRange,
} from './signal-integrity-core.js';

test('multiple receivers on one net preserve their ports and share just one geometric cell', () => {
  const sources = ['U', 'V'];
  const endpoints = [{ net: 'H_C', pin: 'P3_1', reference_pin: 'G_1' },
    { net: 'H_C', pin: 'R5_1' }, { net: 'V_AD' }];
  const cfg = screenRequest(sources, endpoints, 'GND', 1.5);
  sources[0] = 'changed';
  endpoints[0].pin = 'changed';
  assert.deepEqual(cfg, { action: 'screen', aggressors: ['U', 'V'], victims: ['H_C', 'V_AD'],
    reference: 'GND', distance_mm: 1.5,
    endpoints: [{ net: 'H_C', pin: 'P3_1', reference_pin: 'G_1' }, { net: 'H_C', pin: 'R5_1', reference_pin: null }] });
  assert.equal(screenRequest(['H_C'], endpoints, 'GND', 1.5), null);
  assert.equal(screenRequest(['W'], endpoints, '', 1.5), null);
  assert.equal(screenRequest(['W'], endpoints, 'H_C', 1.5), null);
  assert.equal(screenRequest(['W'], [endpoints[0], endpoints[0]], 'GND', 1.5), null);
  assert.equal(screenRequest(['W'], [{ net: 'S' }], '', .1)?.endpoints.length, 0);
  assert.equal(screenRequest(['W'], [{ net: 'S' }], '', Number.NaN), null);
});

test('matrix ordering follows net identity and missing evidence is preserved', () => {
  const cfg = screenRequest(['U', 'W'], [{ net: 'S', pin: 'A_1', reference_pin: 'G_1' },
    { net: 'T' }, { net: 'S', pin: 'B_1' }], 'GND', 1.5);
  const cells = ['W', 'U'].flatMap(aggressor => ['T','S'].map(victim => ({ aggressor, victim, status: 'review' })));
  const chains = [{ net: 'T', endpoints: [] }, { net: 'S', endpoints: structuredClone(cfg.endpoints) }];
  const result = { ...cfg, cells, scope: 'geometry_only', chains,
    source_chains: cfg.aggressors.map(net => ({ net, endpoints: [] })) };
  assert.deepEqual(screenRows(cfg, result), [[cells[3], cells[1]], [cells[2], cells[0]]]);
  assert.equal(screenRows(cfg, { ...result, reference: 'PGND' }), null);
  assert.equal(screenRows(cfg, { ...result, cells: [cells[0], ...cells.slice(0, 3)] }), null);
  assert.equal(screenRows(cfg, { ...result, cells: cells.slice(1) }), null);
  assert.equal(screenRows(cfg, { ...result, chains: [chains[0], chains[0]] }), null);
  for (const endpoints of [[], cfg.endpoints.slice(0, 1), cfg.endpoints.toReversed(),
    ...[{ net: 'T' }, { pin: 'C_1' }, { reference_pin: 'G_2' }].map(change =>
      [cfg.endpoints[0], { ...cfg.endpoints[1], ...change }])]) {
    assert.equal(screenRows(cfg, { ...result, chains: [chains[0], { net: 'S', endpoints }] }), null);
  }
  const evidence = cellEvidence({ sides: [{ ref: 'R5', net: 'T' }], blockers: ['missing loop'], missing: ['missing net'] });
  const counts = cellEvidence({via_count_a:1, via_count_b:0, slot_count_a:0, slot_count_b:2});
  assert.deepEqual(counts, ['施扰 / 受扰网圆孔数 1 / 0', '施扰 / 受扰网金属化槽数 0 / 2']);
  assert.match(evidence.join(' '), /R5.*T.*missing loop.*missing net/);
});

test('return results must match port direction, current, settings and completeness', () => {
  const cfg = returnRequest('G', [{ source: 'S', sink: 'T', current_A: '' }, { source: 'V', sink: 'T', current_A: 0 }],
    [{ positive: 'X', negative: 'Y' }], { mesh_mm: 1, temperature_C: 20, contact_mm: .4 });
  const data = { ...cfg, model: 'dc_shared_return', unit_current_A: 1, drive_ids: ['D1','D2'], probe_ids: ['P1'],
    drives: [{ id: 'D1', source: { id: 'S' }, sink: { id: 'T' }, current_A: null },
      { id: 'D2', source: { id: 'V' }, sink: { id: 'T' }, current_A: 0 }],
    probes: [{ id: 'P1', positive: { id: 'X' }, negative: { id: 'Y' } }], transfer_mOhm: [[.1, -.05]], offset_mV: null };
  assert.equal(matchingReturns(cfg, data), true);
  for (const change of [{ net: 'G2' }, { action: 'ground' }, { model: 'rf' }, { unit_current_A: 2 },
    { temperature_C: 21 }, { contact_mm: .5 }, { mesh_mm: .25 }, { drive_ids: ['D2','D1'] },
    { probe_ids: [] }, { offset_mV: [0] }, { offset_mV: undefined }, { transfer_mOhm: [[.1, NaN]] },
    { drives: [data.drives[0], { ...data.drives[1], current_A: null }] },
    { drives: [data.drives[0], { ...data.drives[1], source: { id: 'S' } }] },
    { drives: [{ ...data.drives[0], sink: { id: 'V' } }, data.drives[1]] },
    { probes: [{ ...data.probes[0], positive: { id: 'V' } }] },
    { probes: [{ ...data.probes[0], negative: { id: 'T' } }] }]) {
    assert.equal(matchingReturns(cfg, { ...data, ...change }), false);
  }
  cfg.drives[0].current_A = -.1;
  data.drives[0].current_A = -.1;
  assert.equal(matchingReturns(cfg, data), false);
  assert.equal(matchingReturns(cfg, { ...data, offset_mV: [-.01] }), true);
});

test('return matrix snapshots preserve signed and explicit zero currents and distinguish missing values', () => {
  const drives = [{ source: 'R1', sink: 'P2', current_A: '' },
    { source: 'R2', sink: 'P2', current_A: -.3 }, { source: 'R3', sink: 'P2', current_A: 0 }];
  const probes = [{ positive: 'J1', negative: 'U1' }];
  const cfg = returnRequest('GND', drives, probes, { mesh_mm: 1 });
  drives[0].current_A = 4;
  assert.deepEqual(cfg.drives, [{ id: 'D1', source: 'R1', sink: 'P2' },
    { id: 'D2', source: 'R2', sink: 'P2', current_A: -.3 }, { id: 'D3', source: 'R3', sink: 'P2', current_A: 0 }]);
  assert.equal(returnRequest('', drives, probes, {}), null);
  assert.equal(returnRequest('GND', drives, [{ positive: 'J1', negative: 'J1' }], {}), null);
  assert.equal(returnRequest('GND', [{ source: 'R1', sink: 'P2', current_A: NaN }], probes, {}), null);
});

test('a signed transfer belongs to the chosen segment and its exact material and reference', () => {
  const cfg = { aggressor: 'DRV', victim: 'SENSE', reference: 'GND', section_index: 1,
    direction: -1, er: 4.25, stack_confirmed: true };
  const p = { status: 'estimated', detail: { er: 4.25, direction: -1 },
    cm_pF: .042046189, m_abs_nH: .36314571, m_nH: -.36314571 };
  const s = { grade: 'uniform', restricted: false, reference_continuous: true, parasitics: p };
  const x = { scope: 'individual_segments', aggressor: 'DRV', victim: 'SENSE', reference: 'GND',
    section_index: 1, segments: [{ ...s }, s] };
  assert.deepEqual(segmentCoupling(cfg, x, s), { cm_pF: p.cm_pF, mutual_nH: p.m_nH });
  assert.equal(segmentCoupling(cfg, x, x.segments[0]), null);
  assert.equal(segmentCoupling(cfg, undefined, s), null);
  for (const update of [{ section_index: 0 }, { aggressor: 'DRV2' }, { victim: 'SENSE2' },
    { reference: 'VSS' }, { stack_confirmed: false }, { er: 4.1 }, { er: null },
    { direction: 1 }, { direction: null }]) {
    assert.equal(segmentCoupling({ ...cfg, ...update }, x, s), null);
  }
  for (const update of [{ restricted: true }, { reference_continuous: false }, { grade: 'geometry_only' },
    { parasitics: undefined }, { parasitics: { ...p, status: 'unsupported' } },
    { parasitics: { ...p, m_nH: null } }, { parasitics: { ...p, cm_pF: Number.NaN } },
    { parasitics: { ...p, m_nH: p.m_abs_nH } }, { parasitics: { ...p, m_abs_nH: 0.5 } }]) {
    const invalid = { ...s, ...update };
    assert.equal(segmentCoupling(cfg, { ...x, segments: [s, invalid] }, invalid), null);
  }
});

test('a manual edit survives a later board, pair or material reset', () => {
  const controls = { cm_pF: { value: '0.07' }, mutual_nH: { value: '-0.4' } };
  const original = { fields: ['cm_pF', 'mutual_nH'], previous: { cm_pF: '0.1', mutual_nH: '0.8' } };
  const edited = releaseSegmentFields(original, controls, 'cm_pF');
  assert.deepEqual(edited.fields, ['mutual_nH']);
  assert.deepEqual(original.fields, ['cm_pF', 'mutual_nH']);
  assert.equal(releaseSegmentFields(edited, controls), null);
  assert.equal(controls.cm_pF.value, '0.07');
  assert.equal(controls.mutual_nH.value, '0.8');
  assert.equal(releaseSegmentFields(edited, controls, 'mutual_nH'), null);
});

test('multi PWM sends a periodic snapshot with receiver-specific RC and signed pair values', () => {
  const source = { name: ' U ', swing_V: 24, current_A: 5, duty_pct: 50, phase_deg: '120',
    rise_ns: 50, fall_ns: 50, current_rise_ns: 50, current_fall_ns: 50, delay_ns: 0 };
  const link = { cm_pF: '0.1', mutual_nH: '-0.2', transfer_mOhm: '-0.02', coupling_before_pct: 30 };
  const receiver = { name: 'H_A', receiver_ohm: 1000, input_pF: 20, limit_mV: 50, sample_ns: 50,
    filter_enabled: true, filter_ohm: '100', filter_pF: '1000', filter_cap_side: 'source', couplings: [link] };
  const config = multiConfig('20', [source], [receiver, { ...receiver, name: 'H_B', filter_enabled: false }]);
  link.mutual_nH = '999';
  assert.equal(config.periodic, true);
  assert.equal(config.frequency_kHz, 20);
  assert.equal(config.sources[0].name, 'U');
  assert.ok(!('frequency_kHz' in config.sources[0]));
  assert.equal(config.sources[0].phase_deg, 120);
  assert.equal(config.receivers[0].filter_cap_side, 'source');
  assert.equal(config.receivers[0].filter_pF, 1000);
  assert.ok(!('filter_extra_pF' in config.receivers[0]));
  assert.deepEqual(config.receivers[0].couplings[0],
    { cm_pF: .1, mutual_nH: -.2, transfer_mOhm: -.02, coupling_before_pct: 30 });
  assert.equal('filter_pF' in config.receivers[1], false);
  assert.equal('coupling_before_pct' in config.receivers[1].couplings[0], false);
});

test('multi PWM retains independent frequencies, sampling time and both sides of a C-R-C filter', () => {
  const u = { name: 'U', frequency_kHz: '', swing_V: 24, current_A: 5, duty_pct: 50, phase_deg: 0,
    rise_ns: 50, fall_ns: 50, current_rise_ns: 50, current_fall_ns: 50, delay_ns: 0 };
  const v = { ...u, name: 'V', frequency_kHz: '25', phase_deg: -90, delay_ns: 250 };
  const pair = { cm_pF: .2, mutual_nH: .1, transfer_mOhm: 2, coupling_before_pct: 60 };
  const a = { name: 'ADC', receiver_ohm: 1000, input_pF: 20, limit_mV: 50, sample_ns: 190000,
    filter_enabled: true, filter_ohm: 100, filter_pF: 1000, filter_cap_side: 'input',
    filter_extra_pF: '330', couplings: [pair, pair] };
  const cfg = multiConfig('20', [u, v], [a, { ...a, name: 'B', filter_enabled: false }]);
  v.frequency_kHz = '30';
  a.filter_extra_pF = '0';
  assert.deepEqual(cfg.sources.map((row: any) => row.frequency_kHz ?? cfg.frequency_kHz), [20, 25]);
  assert.deepEqual(cfg.sources.map((row: any) => [row.phase_deg, row.delay_ns]), [[0, 0], [-90, 250]]);
  assert.equal(cfg.receivers[0].sample_ns, 190000);
  assert.equal(cfg.receivers[0].filter_extra_pF, 330);
  assert.ok(!('filter_extra_pF' in cfg.receivers[1]));
  const updated = multiConfig('40', [u, v], [a]);
  assert.ok(!('filter_extra_pF' in updated.receivers[0]));
  assert.deepEqual(updated.sources.map((row: any) => row.frequency_kHz ?? updated.frequency_kHz), [40, 30]);

  const solved = { period_ns: 200000, sample_ns: 190000, peak_ns: 200000 };
  assert.deepEqual(multiWindow(cfg.sources, solved, 'cycle'), [0, 200000]);
  assert.deepEqual(multiWindow(cfg.sources, solved, 'peak'), [199650, 200000]);
  const [a0, a1] = multiWindow(cfg.sources, solved, 'sample');
  assert.ok(a0 < solved.sample_ns && a1 > solved.sample_ns && a1 - a0 === 350);
  const magnified = timeTicks(199999.99, 200000, 6);
  assert.equal(new Set(magnified.ticks).size, 7);
  assert.match(magnified.caption, /起点/);
  assert.equal(timeTicks(0, 200000, 6).caption, 'µs');
});

const rectangle = (x0: number, y0: number, x1: number, y1: number) => [
  [x0, y0], [x1, y0], [x1, y1], [x0, y1],
];

test('board selection recognizes the rendered copper and preserves holes', () => {
  const ground = { name: 'GND', pins: [{ id: 'TP_1', x: 2, y: 2, diameter: 0.8, layer: 1 }] };
  const traces = [{ net: 'GND', layer: 1, rings: [rectangle(1, 1, 10, 10), rectangle(4, 4, 7, 7)] }];
  assert.equal(pointInRings(3, 6, traces[0].rings), true);
  assert.equal(pointInRings(5, 6, traces[0].rings), false);
  assert.equal(boardHit(1, 2.3, 2, 0.1, [ground], traces)?.pin?.id, 'TP_1');
  assert.deepEqual(boardHit(1, 3, 6, 0.1, [ground], traces), { net: 'GND', pin: null, x: 3, y: 6, layer: 1 });
  assert.equal(boardHit(1, 5, 6, 0.1, [ground], traces), null);
  assert.equal(boardHit(0, 3, 6, 0.1, [ground], traces), null);
  assert.equal(boardHit(1, 3, 6, 0.1, [ground], traces, 'OTHER'), null);
  assert.deepEqual(netBounds(1, ground, traces), [1, 1, 10, 10]);
  assert.equal(netBounds(0, ground, traces), null);
});

test('board map converts its screen coordinates to the bottom-left board datum', () => {
  const view = boardTransform(800, 400, 120, 100, { x: 55, y: 44, zoom: 2.2 });
  assert.ok(view.screen(4, 0)[1] > view.screen(4, 5)[1]);
  const roundTrip = view.board(...view.screen(55.5, 26));
  assert.ok(Math.abs(roundTrip[0] - 55.5) < 1e-12);
  assert.ok(Math.abs(roundTrip[1] - 26) < 1e-12);
});

test('wave presets focus the real nonuniform axis and extend for filter settling', () => {
  const config = Object.fromEntries(WAVE_FIELDS.map(([key, , , value]) => [key, value]));
  const period = 50_000;
  const [start, end] = waveRange(config, period, 'rise', 20);
  assert.equal(start, 0);
  assert.equal(end, 150);
  const [fallStart, fallEnd] = waveRange(config, period, 'fall', 20);
  assert.ok(fallStart < 25_000 && fallEnd > 25_050);
  const filtered = waveRange(config, period, 'rise', 1000);
  assert.equal(filtered[1], 350);
  assert.equal(waveRange(config, period, 'rise', 1000, true)[1], 5050);
  assert.deepEqual(waveRange({ ...config, periodic: true, delay_ns: period }, period, 'rise', 20), [0, 150]);
  assert.deepEqual(waveRange(config, period, 'cycle', 20), [0, period]);
  assert.deepEqual(zoomRange([0, 0.007], 2, 0.003, 2e9), [0, 0.007]);
  assert.deepEqual(zoomRange([25, 75], 2, 50, 500), [37.5, 62.5]);
  assert.deepEqual(zoomRange([0, 20], 0.25, 5, 40), [0, 40]);
  assert.equal(nearestSample([0, 0.1, 22, 50, 1993], 38), 3);
  assert.equal(nearestSample([0, 0.1, 22, 50, 1993], 0.08), 1);
});

test('ground port sends pin IDs or the unrounded board coordinates', () => {
  assert.equal(portValue('U1_1', null), 'U1_1');
  assert.equal(portValue('', null), undefined);
  const point = { x: 0.912345, y: 2.098765, layer: 0 };
  assert.deepEqual(portValue('@point', point), point);
});
