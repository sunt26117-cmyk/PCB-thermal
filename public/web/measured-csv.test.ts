import assert from 'node:assert/strict';
import test from 'node:test';
import { parseMeasuredCsv } from './measured-csv.js';
import { renderTransientChart } from './charts.js';

const millisecondsFahrenheit = 'time_ms,temperature_F\n500,86\n1000,104';
const decimalComma = 'time_s;temperature_C\n0,5;32\n1,5;35';

function measuredSvgCoordinates(csv: string, duration: number) {
  const host = {
    clientWidth: 720,
    clientHeight: 215,
    innerHTML: '',
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  renderTransientChart(host, { data: { t: [0, duration] }, snapshotAmbient: 25 }, {
    caseIdx: 0,
  }, parseMeasuredCsv(csv).points);
  assert.match(host.innerHTML, /<svg\b/);
  return [...host.innerHTML.matchAll(/<circle cx="([\d.]+)" cy="([\d.]+)" r="3" /g)]
    .map(([, x, y]) => [Number(x), Number(y)]);
}

test('normalizes an explicit milliseconds and Fahrenheit header to seconds and Celsius', () => {
  assert.deepEqual(parseMeasuredCsv(millisecondsFahrenheit), {
    points: [{ t: 0.5, tempC: 30 }, { t: 1, tempC: 40 }],
    skipped: [],
  });
});

test('uses semicolons as column separators when decimal commas are present', () => {
  assert.deepEqual(parseMeasuredCsv(decimalComma), {
    points: [{ t: 0.5, tempC: 32 }, { t: 1.5, tempC: 35 }],
    skipped: [],
  });
  assert.deepEqual(parseMeasuredCsv('"Time (ms)";"Temperature (°F)"\n"500,0";"86,0"\n;104,0'), {
    points: [{ t: 0.5, tempC: 30 }],
    skipped: [{ line: 3, reason: '缺少时间' }],
  });
});

test('rejects the whole file when either header names an unsupported unit', () => {
  assert.deepEqual(parseMeasuredCsv('\n"Time (min)",temperature_C\n1,30\n2,40'), {
    points: [],
    skipped: [{ line: 2, reason: '不支持的时间单位：min' }],
  });
  assert.deepEqual(parseMeasuredCsv('time_s\t"Temperature [K]"\n1\t303.15'), {
    points: [],
    skipped: [{ line: 1, reason: '不支持的温度单位：K' }],
  });
});

test('renders measured points at the converted SVG coordinates', () => {
  assert.deepEqual(measuredSvgCoordinates(millisecondsFahrenheit, 1), [[376, 159.1], [704, 39.9]]);
});

test('renders semicolon records with decimal commas at their SVG coordinates', () => {
  assert.deepEqual(measuredSvgCoordinates(decimalComma, 2), [[212, 143.9], [540, 62.6]]);
});

test('imports a BOM and quoted headers with CRLF and preserves real zero and negative temperatures', () => {
  const csv = '\uFEFF "Time (s)" , "Temperature (°C)"\r\n0,0\r\n 1.5 , "-12.25" \r\n\r\n';
  assert.deepEqual(parseMeasuredCsv(csv), {
    points: [{ t: 0, tempC: 0 }, { t: 1.5, tempC: -12.25 }],
    skipped: [],
  });
});

test('keeps first data row and extra columns with comma, tab, semicolon and whitespace delimiters', () => {
  const csv = '2,25,notes\r3\t26\ttext\r4;27,notes\r5  28\r6,2.9e1,"ignored, extra field"';
  assert.deepEqual(parseMeasuredCsv(csv), {
    points: [25, 26, 27, 28, 29].map((tempC, index) => ({ t: index + 2, tempC })),
    skipped: [],
  });
});

test('reports missing values by physical line without sliding later values into empty columns', () => {
  const csv = '\n时间（秒）;温度（℃）\n,12\n\t13\n8,\n9\t\t21\n10;  ;22\n11," "\n\t\n0;-2';
  assert.deepEqual(parseMeasuredCsv(csv), {
    points: [{ t: 0, tempC: -2 }],
    skipped: [
      { line: 3, reason: '缺少时间' },
      { line: 4, reason: '缺少时间' },
      { line: 5, reason: '缺少温度' },
      { line: 6, reason: '缺少温度' },
      { line: 7, reason: '缺少温度' },
      { line: 8, reason: '缺少温度' },
      { line: 9, reason: '缺少时间、缺少温度' },
    ],
  });
});

test('reports malformed, non-finite and missing values without passing raw file content to the UI', () => {
  const csv = '<script>,worse\n5,Infinity\n6,"13\n7\nNaN,8\n0,30';
  assert.deepEqual(parseMeasuredCsv(csv), {
    points: [{ t: 0, tempC: 30 }],
    skipped: [
      { line: 1, reason: '时间无效、温度无效' },
      { line: 2, reason: '温度无效' },
      { line: 3, reason: '温度无效' },
      { line: 4, reason: '缺少温度' },
      { line: 5, reason: '时间无效' },
    ],
  });
});

test('returns no points when the file is empty, header-only or entirely invalid', () => {
  assert.deepEqual(parseMeasuredCsv('\uFEFF\n  \r\n'), { points: [], skipped: [] });
  assert.deepEqual(parseMeasuredCsv('time_s,temp_C\n'), { points: [], skipped: [] });
  assert.deepEqual(parseMeasuredCsv('time_s,temp_C\n2,\n,4'), {
    points: [],
    skipped: [{ line: 2, reason: '缺少温度' }, { line: 3, reason: '缺少时间' }],
  });
});
