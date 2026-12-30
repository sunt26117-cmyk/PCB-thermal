import { decodeTextWithFallback, parseProfileFile, splitCsvLine } from './profile-import.js';

const HEADER = 'time_s\tcurrent_A';
const MAX_STAGES = 17;
const MIN_PEAK_A = 1e-9;
const MAX_CURRENT_A = 5000;
const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
const TIME_LABEL = '(?:start(?:[ _-]*time)?|time|t|起始时间|开始时间|时间|起始)';
const CURRENT_LABEL = '(?:absolute[ _-]*current|current|i|绝对电流|电流)';
const TIME_UNIT = '(?:s|sec(?:ond)?s?|秒)';
const CURRENT_UNIT = '(?:a|amperes?|amps?|安培|安)';
const headerField = (label, unit) => `(?:${label}[ _-]*)?(?:\\(\\s*${unit}\\s*\\)|\\[\\s*${unit}\\s*\\]|${unit})`;
const timeHeader = headerField(TIME_LABEL, TIME_UNIT);
const currentHeader = headerField(CURRENT_LABEL, CURRENT_UNIT);
const TIME_HEADER = new RegExp(`^${timeHeader}$`, 'i');
const CURRENT_HEADER = new RegExp(`^${currentHeader}$`, 'i');
const SPACE_HEADER = new RegExp(`^${timeHeader} +${currentHeader}$`, 'i');

const ROW_FORMATS = ['\t', ',', ';'].map(delimiter => {
  const field = `(?: *"(?:[^"]|"")*" *|[^"${delimiter}]*)`;
  return { delimiter, pattern: new RegExp(`^${field}${delimiter}${field}$`) };
});

function currentTableRow(line, lineNumber, allowHeader, format) {
  if (format) {
    if (!format.pattern.test(line)) throw Error(`第 ${lineNumber} 行必须恰好有两列：起始时间（秒）和电流（A）`);
    return splitCsvLine(line, format.delimiter);
  }
  const trimmed = line.trim();
  if (allowHeader && SPACE_HEADER.test(trimmed.normalize('NFKC'))) return HEADER.split('\t');
  return trimmed.split(/\s+/);
}

function parseDecimal(cell) {
  const value = Number(cell);
  if (!DECIMAL.test(cell) || !Number.isFinite(value)) return NaN;
  // A nonzero decimal that underflows cannot be stored as its given value.
  if (value === 0 && /[1-9]/.test(cell.split(/[eE]/)[0])) return NaN;
  return value === 0 ? 0 : value;
}

/** Parse a two-column table of staircase start times (s) and absolute currents (A). */
export function parseCurrentTable(text, heatSeconds) {
  const heat = Number(heatSeconds);
  if (!Number.isFinite(heat) || heat <= 0) throw Error('请先设置有效的加热时长');
  const rows = String(text ?? '').replace(/^\uFEFF/, '').split(/\r\n?|\n/)
    .map((line, i) => ({ line, lineNumber: i + 1 }))
    .filter(({ line }) => line.trim());

  const format = ROW_FORMATS.find(({ delimiter }) => rows[0]?.line.includes(delimiter));
  const stages = [];
  for (const [index, { line, lineNumber }] of rows.entries()) {
    const fields = currentTableRow(line, lineNumber, index === 0, format);
    if (fields.length !== 2) throw Error(`第 ${lineNumber} 行必须恰好有两列：起始时间（秒）和电流（A）`);
    const [time, current] = fields;
    if (index === 0 && !DECIMAL.test(time)) {
      if (TIME_HEADER.test(time.normalize('NFKC')) && CURRENT_HEADER.test(current.normalize('NFKC'))) continue;
      throw Error(`第 ${lineNumber} 行应为数值或表头，表头单位必须为秒（s）和安培（A）`);
    }

    const time_s = parseDecimal(time);
    const current_A = parseDecimal(current);
    if (!Number.isFinite(time_s) || !Number.isFinite(current_A))
      throw Error(`第 ${lineNumber} 行的时间和电流必须是有限数值`);
    if (current_A < 0 || current_A > MAX_CURRENT_A)
      throw Error(`第 ${lineNumber} 行的电流必须在 0 至 ${MAX_CURRENT_A} A 之间`);
    if (!stages.length && time_s !== 0) throw Error(`第 ${lineNumber} 行的起始时间必须为 0 s`);
    if (stages.length && time_s <= stages.at(-1).time_s)
      throw Error(`第 ${lineNumber} 行的起始时间必须严格递增`);
    if (time_s >= heat) throw Error(`第 ${lineNumber} 行的起始时间必须早于加热结束（${heat} s）`);
    if (stages.length === MAX_STAGES) throw Error(`电流查表最多 ${MAX_STAGES} 段`);
    stages.push({ time_s, current_A });
  }

  if (!stages.length) throw Error('电流查表至少需要一行数据');
  const peak_A = Math.max(...stages.map(stage => stage.current_A));
  if (peak_A === 0) throw Error('电流查表的各段电流不能全为 0 A');
  if (peak_A < MIN_PEAK_A) throw Error(`峰值电流至少为 ${MIN_PEAK_A} A`);
  const current_profile = stages.map(({ time_s, current_A }) => ({
    time_s,
    scale: current_A / peak_A,
  }));
  if (stages.some((stage, i) => stage.current_A > 0 && current_profile[i].scale === 0))
    throw Error('有一段电流与峰值之比太小，无法保存');
  return { current_A: peak_A, current_profile };
}

/** Produce an editable TSV table from the network's stored peak and step multipliers. */
export function currentTableText(net) {
  if (!net || !(net.current_A > 0)) return '';
  const stages = net.current_profile?.length ? net.current_profile : [{ time_s: 0, scale: 1 }];
  return [HEADER, ...stages.map(({ time_s, scale }) => `${time_s}\t${net.current_A * scale}`)].join('\n');
}

function decodeTableText(bytes) {
  if (bytes[0] === 0xff && bytes[1] === 0xfe) return new TextDecoder('utf-16le').decode(bytes);
  if (bytes[0] === 0xfe && bytes[1] === 0xff) return new TextDecoder('utf-16be').decode(bytes);
  return decodeTextWithFallback(bytes);
}

/** Read raw text or expose the first Excel worksheet's first two columns as an editable TSV. */
export async function readCurrentTableFile(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const signature = bytes.subarray(0, 4).join(',');
  const workbook = signature === '80,75,3,4' || signature === '208,207,17,224';
  const text = workbook ? '' : decodeTableText(bytes);
  const htmlTable = /<table\b/i.test(text) && /<tr\b/i.test(text);
  if (!workbook && !htmlTable) return text;

  const { rows } = await parseProfileFile(workbook ? bytes : text, file.name, { strictSpreadsheetCells: true });
  return rows.map((row, i) => {
    if (row.slice(2).some(cell => cell.trim()))
      throw Error(`表格第 ${i + 1} 行包含额外数据，请只使用前两列`);
    const cells = [row[0] ?? '', row[1] ?? ''];
    if (cells.some(cell => /[\t\r\n]/.test(cell)))
      throw Error(`表格第 ${i + 1} 行的单元格含有换行或制表符`);
    return cells.map(cell => cell.includes('"') ? `"${cell.replaceAll('"', '""')}"` : cell).join('\t');
  }).join('\n');
}
