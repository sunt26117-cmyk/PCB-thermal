import assert from 'node:assert/strict';
import test from 'node:test';
import { currentTableText, parseCurrentTable, readCurrentTableFile } from './current-table.js';
import { parseProfileFile } from './profile-import.js';

test('imports absolute amps from CSV, Excel clipboard, and space-delimited text', () => {
  for (const text of [
    '\uFEFF"Start Time (s)","Absolute Current (A)"\r\n"0","0"\r\n"0.123456789123","2.25"\r\n"2","4.5"',
    '\n时间（秒）\t电流（A）\n0\t0\n0.123456789123\t2.25\n2\t4.5\n',
    'Time (s) Current [A]\n0 0\n0.123456789123 2.25\n2 4.5',
    '0 0\n0.123456789123 2.25\n2 4.5',
  ]) {
    assert.deepEqual(parseCurrentTable(text, 3), {
      current_A: 4.5,
      current_profile: [
        { time_s: 0, scale: 0 },
        { time_s: 0.123456789123, scale: 0.5 },
        { time_s: 2, scale: 1 },
      ],
    });
  }
});

test('rejects ambiguous units and malformed rows instead of skipping or fixing them', () => {
  for (const header of ['t_s,power_W', 't_s,Current (mA)', 'Time(ms),I(A)', 'Time,Current', 'time_s,Current (A/W)']) {
    assert.throws(() => parseCurrentTable(`${header}\n0,2`, 3), /表头单位/);
  }
  for (const row of ['1,2,3', '1\t\t2', '1,2,', '\t1\t2', '1\t2\t', '1,"2', '1,"2"x', '1,', '1 2 tail']) {
    assert.throws(() => parseCurrentTable(`0,2\n${row}`, 3), /第 2 行/);
  }
  for (const row of ['1,Infinity', '1,NaN', '1,1e1000', '1,1e-1000', '1,0x10', '# bench data', '1,-0.1', '1,5000.1']) {
    assert.throws(() => parseCurrentTable(`0,2\n${row}`, 3), /第 2 行/);
  }
});

test('enforces valid time, stage count, and peak limits', () => {
  const table = Array.from({ length: 17 }, (_, i) => `${i},5000`).join('\n');
  assert.equal(parseCurrentTable(table, 18).current_profile.length, 17);
  assert.throws(() => parseCurrentTable(`${table}\n17,1`, 18), /最多 17 段/);
  assert.throws(() => parseCurrentTable('0,2\n3,1', 3), /早于加热结束/);
  assert.throws(() => parseCurrentTable('0,2\n0,1', 3), /严格递增/);
  assert.throws(() => parseCurrentTable('0,2\n2,1\n1,1', 3), /严格递增/);
  assert.throws(() => parseCurrentTable('1,2', 3), /必须为 0 s/);
  assert.throws(() => parseCurrentTable('0,2', Infinity), /加热时长/);
  assert.throws(() => parseCurrentTable('0,0\n1,0', 3), /全为 0 A/);
  assert.throws(() => parseCurrentTable('0,1e-10', 3), /峰值电流至少/);
  assert.throws(() => parseCurrentTable('time_s,current_A', 3), /至少需要一行/);
  assert.equal(parseCurrentTable('0,1e-9', 3).current_A, 1e-9);
});

test('exports an editable table of absolute amps and keeps the start times', () => {
  const table = parseCurrentTable('0,20\n0.123456789123,5\n1,0', 2);
  assert.equal(currentTableText(table), 'time_s\tcurrent_A\n0\t20\n0.123456789123\t5\n1\t0');
  assert.deepEqual(parseCurrentTable(currentTableText(table), 2), table);
  assert.equal(currentTableText({ current_A: 20 }), 'time_s\tcurrent_A\n0\t20');
  assert.equal(currentTableText({}), '');
});

test('keeps text rows intact and rejects extra worksheet data and legacy binary xls', async () => {
  const csv = new File(['t_s,current_A\r\n0,2\r\n1,3,\r\n'], 'current.csv');
  const csvText = await readCurrentTableFile(csv);
  assert.equal(csvText, await csv.text());
  assert.throws(() => parseCurrentTable(csvText, 3), /第 3 行/);
  function htmlFile(body: string) {
    return new File([`<table><tr><th>Time(s)</th><th>Current(A)</th></tr>${body}</table>`], 'bench.xls');
  }
  const valid = await readCurrentTableFile(htmlFile('<tr><td>0</td><td>5</td><td></td></tr>'));
  assert.equal(parseCurrentTable(valid, 3).current_A, 5);
  await assert.rejects(() => readCurrentTableFile(htmlFile('<tr><td>0</td><td>5</td><td>4</td></tr>')), /额外数据/);
  const unicode = new File([Buffer.from('\uFEFF时间（秒）\t电流（A）\n0\t10', 'utf16le')], 'excel.txt');
  assert.equal(parseCurrentTable(await readCurrentTableFile(unicode), 3).current_A, 10);
  const legacy = new File([new Uint8Array([0xd0, 0xcf, 0x11, 0xe0])], 'old.xls');
  await assert.rejects(() => readCurrentTableFile(legacy), /另存为 \.xlsx/);
});

test('rejects decimal commas and changes of column delimiter within the table', () => {
  for (const text of [
    'time_s;current_A\n0;3\n1,5',
    'time_s\tcurrent_A\n0\t3\n1,5',
    'time_s current_A\n0 3\n1,5',
    'time_s,current_A\n0,"1,5"',
    'time_s\tcurrent_A\n0\t1,5',
    'time_s;current_A\n0;1,5',
  ]) {
    assert.throws(() => parseCurrentTable(text, 3), /第 [23] 行/);
  }
  assert.equal(parseCurrentTable('time_s;current_A\n0;1.5', 3).current_A, 1.5);
});

// Build the stored ZIP entries needed by the first-worksheet reader.
function xlsxFile(entries: Record<string, string>) {
  const localParts: Buffer[] = [];
  const directoryParts: Buffer[] = [];
  let offset = 0;
  let directorySize = 0;
  for (const [path, text] of Object.entries(entries)) {
    const name = Buffer.from(path);
    const data = Buffer.from(text);
    let crc = 0xffffffff;
    for (const byte of data) {
      crc ^= byte;
      for (let i = 0; i < 8; i++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
    }
    crc = (crc ^ 0xffffffff) >>> 0;

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50);
    local.writeUInt16LE(20, 4);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(name.length, 26);
    localParts.push(local, name, data);

    const directory = Buffer.alloc(46);
    directory.writeUInt32LE(0x02014b50);
    directory.writeUInt16LE(20, 4);
    directory.writeUInt16LE(20, 6);
    directory.writeUInt32LE(crc, 16);
    directory.writeUInt32LE(data.length, 20);
    directory.writeUInt32LE(data.length, 24);
    directory.writeUInt16LE(name.length, 28);
    directory.writeUInt32LE(offset, 42);
    directoryParts.push(directory, name);
    offset += local.length + name.length + data.length;
    directorySize += directory.length + name.length;
  }

  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50);
  const count = Object.keys(entries).length;
  end.writeUInt16LE(count, 8);
  end.writeUInt16LE(count, 10);
  end.writeUInt32LE(directorySize, 12);
  end.writeUInt32LE(offset, 16);
  return new File([Buffer.concat([...localParts, ...directoryParts, end])], 'current.xlsx');
}

test('rejects Excel booleans and timestamp formats while leaving ordinary numeric cells readable', async () => {
  function workbook(cellAttrs: string, value = '1') {
    return xlsxFile({
      'xl/worksheets/sheet1.xml': `<worksheet><sheetData><row r="1">
        <c r="A1"><v>0</v></c><c r="B1" ${cellAttrs}><v>${value}</v></c>
      </row></sheetData></worksheet>`,
      'xl/styles.xml': `<styleSheet>
        <numFmts count="2">
          <numFmt numFmtId="164" formatCode="[h]:mm:ss"/>
          <numFmt numFmtId="165" formatCode="0.00 &quot;A&quot;"/>
        </numFmts>
        <cellXfs count="5">
          <xf numFmtId="0"/><xf numFmtId="21"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="165"/>
        </cellXfs>
      </styleSheet>`,
    });
  }
  for (const attrs of ['t="b"', 't="d"', 's="1"', 's="2"', 's="3"']) {
    const file = workbook(attrs);
    await assert.rejects(() => readCurrentTableFile(file), /B1.*布尔值或日期\/时间/);
    assert.deepEqual((await parseProfileFile(file)).rows, [['0', '1']]);
  }
  const numeric = await readCurrentTableFile(workbook('t="n" s="4"', '1.23456789'));
  assert.equal(parseCurrentTable(numeric, 3).current_A, 1.23456789);
});
