import assert from 'node:assert/strict';
import test from 'node:test';
import zlib from 'node:zlib';
import {
  buildMultistageFromTable,
  decimateMultistage,
  parseDelimitedRows,
  parseProfileFile,
  parseXlsxBuffer,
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
