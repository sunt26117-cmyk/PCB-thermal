import assert from 'node:assert/strict';
import test from 'node:test';
import zlib from 'node:zlib';
import {
  buildMultistageFromTable,
  decimateMultistage,
  parseDelimitedRows,
  parseProfileFile,
  parseXlsxBuffer,
  powerProfileStats,
} from './profile-import.js';

const SOURCES = [
  ['Q1_UH', 1, 20, 40, 6, 5, 6.0],
  ['Q2_UL', 1, 20, 25, 6, 5, 4.0],
  ['Rs', 1, 40, 15, 6, 3, 2.0],
];

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildZip(entries) {
  const localParts = [];
  const cdParts = [];
  let offset = 0;
  for (const { name, data, deflate } of entries) {
    const nameBuf = Buffer.from(name, 'utf8');
    const rawBuf = Buffer.isBuffer(data) ? data : Buffer.from(data, 'utf8');
    const compBuf = deflate ? zlib.deflateRawSync(rawBuf) : rawBuf;
    const method = deflate ? 8 : 0;
    const crc = crc32(rawBuf);

    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0);
    lh.writeUInt16LE(20, 4);
    lh.writeUInt16LE(0, 6);
    lh.writeUInt16LE(method, 8);
    lh.writeUInt32LE(crc, 14);
    lh.writeUInt32LE(compBuf.length, 18);
    lh.writeUInt32LE(rawBuf.length, 22);
    lh.writeUInt16LE(nameBuf.length, 26);
    lh.writeUInt16LE(0, 28);
    localParts.push(lh, nameBuf, compBuf);

    const cd = Buffer.alloc(46);
    cd.writeUInt32LE(0x02014b50, 0);
    cd.writeUInt16LE(20, 4);
    cd.writeUInt16LE(20, 6);
    cd.writeUInt16LE(0, 8);
    cd.writeUInt16LE(method, 10);
    cd.writeUInt32LE(crc, 16);
    cd.writeUInt32LE(compBuf.length, 20);
    cd.writeUInt32LE(rawBuf.length, 24);
    cd.writeUInt16LE(nameBuf.length, 28);
    cd.writeUInt16LE(0, 30);
    cd.writeUInt16LE(0, 32);
    cd.writeUInt32LE(offset, 42);
    cdParts.push(cd, nameBuf);

    offset += lh.length + nameBuf.length + compBuf.length;
  }
  const cdBuf = Buffer.concat(cdParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(cdBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  return Buffer.concat([...localParts, cdBuf, eocd]);
}

test('2-column whitespace TXT with comments and ms header distributes proportionally', async () => {
  const txt = [
    '# bench waveform export',
    '// comment line',
    'time(ms)  TotalPower(W)',
    '0         0',
    '500       12',
    '1500      24',
    '3000      0',
  ].join('\n');
  const parsed = await parseProfileFile(new TextEncoder().encode(txt), 'load.txt');
  assert.equal(parsed.format, 'TXT');
  const res = buildMultistageFromTable(parsed.rows, SOURCES);
  assert.equal(res.isTwoCol, true);
  assert.equal(res.detectedUnit, 'ms');
  assert.deepEqual(res.schedule.map((s) => s.t), [0, 0.5, 1.5, 3]);
  // Rated powers are 6, 4, 2 (sum 12). At 24W -> 12, 8, 4.
  assert.deepEqual(res.schedule[2].powers, { Q1_UH: 12, Q2_UL: 8, Rs: 4 });
});

test('2-column CSV supports scale and single-target modes', () => {
  const rows = parseDelimitedRows('t_s,val\n0,1.0\n2,2.5\n5,0');
  const scaled = buildMultistageFromTable(rows, SOURCES, { twoColMode: 'scale' });
  assert.deepEqual(scaled.schedule[1].powers, { Q1_UH: 15, Q2_UL: 10, Rs: 5 });

  const targeted = buildMultistageFromTable(rows, SOURCES, { twoColMode: 'target:Rs' });
  assert.deepEqual(targeted.schedule[1].powers, { Q1_UH: 0, Q2_UL: 0, Rs: 2.5 });
});

test('multi-column CSV maps headers with units to source names', () => {
  const rows = parseDelimitedRows('Time (s),Q1_UH(W),Rs [W]\n1.0,5.5,1.2\n3.0,0,0');
  const res = buildMultistageFromTable(rows, SOURCES);
  assert.equal(res.isTwoCol, false);
  assert.equal(res.prependedZero, true);
  assert.deepEqual(res.schedule.map((s) => s.t), [0, 1, 3]);
  assert.deepEqual(res.schedule[1].powers, { Q1_UH: 5.5, Q2_UL: 0, Rs: 1.2 });
  assert.equal(res.columnMapping[0].target, 'Q1_UH');
  assert.equal(res.columnMapping[1].target, 'Rs');
});

test('pure-JS xlsx reader parses stored and deflate-raw entries with sharedStrings', async () => {
  const sharedStrings = `<?xml version="1.0" encoding="UTF-8"?>
    <sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
      <si><t>Time(s)</t></si>
      <si><t>Q1_UH</t></si>
      <si><t>Rs</t></si>
    </sst>`;
  const workbook = `<?xml version="1.0" encoding="UTF-8"?>
    <workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
              xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
      <sheets><sheet name="Load" sheetId="1" r:id="rId1"/></sheets>
    </workbook>`;
  const rels = `<?xml version="1.0" encoding="UTF-8"?>
    <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="rId1" Target="worksheets/sheet1.xml"/>
    </Relationships>`;
  const sheet1 = `<?xml version="1.0" encoding="UTF-8"?>
    <worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
      <sheetData>
        <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>
        <row r="2"><c r="A2"><v>0</v></c><c r="B2"><v>4.5</v></c><c r="C2"><v>1.5</v></c></row>
        <row r="3"><c r="A3"><v>10</v></c><c r="B3"><v>8.0</v></c><c r="C3"><v>3.0</v></c></row>
      </sheetData>
    </worksheet>`;

  const xlsxStored = buildZip([
    { name: 'xl/workbook.xml', data: workbook, deflate: false },
    { name: 'xl/_rels/workbook.xml.rels', data: rels, deflate: false },
    { name: 'xl/sharedStrings.xml', data: sharedStrings, deflate: false },
    { name: 'xl/worksheets/sheet1.xml', data: sheet1, deflate: false },
  ]);
  const xlsxDeflated = buildZip([
    { name: 'xl/workbook.xml', data: workbook, deflate: true },
    { name: 'xl/_rels/workbook.xml.rels', data: rels, deflate: true },
    { name: 'xl/sharedStrings.xml', data: sharedStrings, deflate: true },
    { name: 'xl/worksheets/sheet1.xml', data: sheet1, deflate: true },
  ]);

  for (const buf of [xlsxStored, xlsxDeflated]) {
    const parsed = await parseProfileFile(new Uint8Array(buf), 'bench.xlsx');
    assert.equal(parsed.format, 'Excel (.xlsx)');
    assert.deepEqual(parsed.rows[0], ['Time(s)', 'Q1_UH', 'Rs']);
    const res = buildMultistageFromTable(parsed.rows, SOURCES);
    assert.deepEqual(res.schedule[1].powers, { Q1_UH: 8, Q2_UL: 0, Rs: 3 });
  }
  const direct = await parseXlsxBuffer(new Uint8Array(xlsxDeflated));
  assert.equal(direct.length, 3);
});

test('HTML-table .xls parses cleanly and legacy binary OLE2 .xls fails gracefully', async () => {
  const htmlXls = '<html><body><table><tr><th>Time(s)</th><th>P(W)</th></tr><tr><td>0</td><td>0</td></tr><tr><td>5</td><td>12</td></tr></table></body></html>';
  const parsed = await parseProfileFile(new TextEncoder().encode(htmlXls), 'export.xls');
  assert.equal(parsed.format, 'HTML 表格 (.xls)');
  const res = buildMultistageFromTable(parsed.rows, SOURCES);
  assert.equal(res.peakTotalW, 12);

  const ole2 = new Uint8Array([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1]);
  await assert.rejects(() => parseProfileFile(ole2, 'old.xls'), /另存为 \.xlsx/);
});

test('decimation reduces 300-point waveform to <= 40 preserving endpoints, peak, and monotonicity', () => {
  const schedule = [];
  for (let i = 0; i < 300; i++) {
    const t = i * 0.1;
    let total = 10 + 2 * Math.sin(i / 12);
    if (i === 137) total = 48.5; // sharp peak
    schedule.push({ t, powers: { Q1_UH: total * 0.5, Q2_UL: total * 0.5 } });
  }
  const dec = decimateMultistage(schedule, 40, 0.02);
  assert.ok(dec.length <= 40);
  assert.equal(dec[0].t, 0);
  assert.equal(dec[dec.length - 1].t, schedule[schedule.length - 1].t);
  const peak = Math.max(...dec.map((s) => s.powers.Q1_UH + s.powers.Q2_UL));
  assert.ok(Math.abs(peak - 48.5) < 1e-6);
  for (let i = 1; i < dec.length; i++) {
    assert.ok(dec[i].t > dec[i - 1].t);
  }
});

type Stage = { t: number, powers: Record<string, number> };

test('units are applied before clipping, named single columns stay on that MOS', () => {
  const sources = [['Q1',1,1,2,3,4,1], ['Q2',1,1,2,3,4,3]];
  const read = text => buildMultistageFromTable(parseDelimitedRows(text), sources);
  const single = read('time_ms,Q1(mW)\n0,500\n1000,0');
  assert.equal(single.detectedUnit, 'ms');
  assert.equal(single.totalDurationS, 1);
  assert.deepEqual(single.schedule[0].powers, {Q1:.5,Q2:0});
  assert.equal(single.energyJ,.5);
  const mixed = read('time_ms,Q2[W],Q1_mW\n0,3,2500\n1000,0,0');
  assert.deepEqual(mixed.schedule[0].powers, {Q1:2.5,Q2:3});
  assert.equal(mixed.clampedCount, 0);
  assert.deepEqual(read('t_min,Power_mW\n0,500\n1,0').schedule[0].powers, {Q1:.125,Q2:.375});
  assert.equal(read('时间（毫秒）,Q1(µW)\n0,1000000\n1000,0').energyJ, 1);
  assert.throws(() => read('time_h,Q1(W)\n0,1\n1,0'), /单位/);
  assert.throws(() => read('time_ms,Q1(MW)\n0,1\n1,0'), /单位/);
  assert.throws(() => read('time_ms,Q1(W),Q2(W)\n0,,5\n1,0,0'), /为空/);
});

test('unknown and duplicate columns never steal a named component, preview requires explicit mapping', () => {
  const sources = [['Q1',1,1,2,3,4,1], ['Q2',1,1,2,3,4,3]];
  const raw = parseDelimitedRows('time_s,unknown,Q1(W)\n0,99,2\n1,0,0');
  assert.throws(() => buildMultistageFromTable(raw, sources), /unknown/);
  const preview = buildMultistageFromTable(raw, sources, {preview:true});
  assert.equal(preview.blocked,true);
  assert.deepEqual(preview.columnMapping.map(m => m.target), [null,'Q1']);
  assert.deepEqual(preview.schedule,[]);
  const mapped = buildMultistageFromTable(raw, sources, {columnTargets:['Q2']});
  assert.deepEqual(mapped.schedule[0].powers,{Q1:2,Q2:99});
  assert.throws(() => buildMultistageFromTable(raw, sources, {columnTargets:['Q1']}), /重复/);
  assert.throws(() => buildMultistageFromTable([['0','1','2'],['1','0','0']],sources), /未匹配/);
});

// Independent reference for the solver's left-endpoint hold on each retained span.
function joules(rows: Stage[], key: string, from = 0, to = rows.at(-1)!.t) {
  let sum = 0;
  for (let i = 0; i + 1 < rows.length; i++) {
    const dt = Math.min(to, rows[i + 1].t) - Math.max(from, rows[i].t);
    if (dt > 0) sum += dt * (rows[i].powers[key] ?? 0);
  }
  return sum;
}

function near(actual: number, expected: number) {
  assert.ok(Math.abs(actual - expected) <= 1e-12 * Math.abs(expected), `${actual} != ${expected}`);
}

test('41 alternating samples at 100 ms keep 2 J after reduction to 40 rows', () => {
  const rows = [['Time(ms)', 'W'], ...Array.from({ length: 41 }, (_, i) => [String(i * 100), String(i % 2)])];
  const result = buildMultistageFromTable(rows, SOURCES, { decimate: true, twoColMode: 'target:Rs' });
  assert.equal(result.rawRowCount, 41);
  assert.equal(result.schedule.length, 40);
  assert.equal(result.totalDurationS, 4);
  near(joules(result.schedule, 'Rs'), 2);
  near(result.energyJ, 2);
  near(result.maxDeltaW, 0.5);
  assert.ok(result.warnings.length > 0);
});

test('opposing channels conserve energy independently in every retained interval', () => {
  const rows = Array.from({ length: 41 }, (_, i) => ({
    t: i / 10, powers: { A: i % 2, B: 1 - i % 2 },
  }));
  const original = structuredClone(rows);
  for (const budget of [41, 40, 7, 3, 2]) {
    const out = decimateMultistage(rows, budget);
    assert.equal(out.length, budget);
    assert.equal(out[0].t, 0);
    assert.deepEqual(out.at(-1), original.at(-1));
    for (const key of ['A', 'B']) {
      near(joules(out, key), 2);
      for (let i = 0; i + 1 < out.length; i++) {
        const dt = out[i + 1].t - out[i].t;
        assert.ok(dt > 0);
        near(out[i].powers[key] * dt, joules(original, key, out[i].t, out[i + 1].t));
      }
    }
    out[0].powers.A = 99;
    out.at(-1).powers.B = 99;
    assert.deepEqual(rows, original);
  }
});

test('sub-microsecond, sub-milliwatt pulse survives merging with a long idle interval', () => {
  const rows = parseDelimitedRows('Time(ms),W\n0,0.0002\n0.0001,0\n1000000,1000');
  for (const decimate of [false, true]) {
    const result = buildMultistageFromTable(rows, SOURCES, { decimate, maxPoints: 2, twoColMode: 'target:Rs' });
    assert.equal(result.schedule.length, decimate ? 2 : 3);
    near(joules(result.schedule, 'Rs'), 2e-11);
    near(result.energyJ, 2e-11);
    near(result.originalPeakW, 0.0002);
    near(result.appliedPeakW, decimate ? 2e-14 : 0.0002);
    assert.equal(result.schedule.at(-1).powers.Rs, 1000);
    assert.equal(result.peakTotalW, 1000);
  }
});

test('late source and its two peak boundaries survive an unrelated high end marker', () => {
  const rows = [0, 1, 3, 4, 6, 10].map(t => ({ t, powers: t === 3 ? { A: 8 } : t === 10 ? { A: 999 } : {} }));
  const out = decimateMultistage(rows, 4);
  assert.deepEqual(out.map(row => row.t), [0, 3, 4, 10]);
  assert.deepEqual(powerProfileStats(out), { energyJ: 8, appliedPeakW: 8 });
  const minimal = decimateMultistage(rows, 2);
  near(joules(minimal, 'A'), 8);
  assert.deepEqual(minimal.at(-1), rows.at(-1));
});
