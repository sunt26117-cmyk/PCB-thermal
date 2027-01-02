// Pure-JS power-profile importer for TXT / CSV / TSV / Excel (.xlsx & HTML-table .xls)
// Zero external dependencies: works in browsers, single-file HTML, PyWebView, and Node.

import { powerUnitScale } from './power-units.js';

const XML_ENTITIES = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
};

function decodeXmlEntities(str) {
  return String(str).replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (_, ent) => {
    if (ent.startsWith('#x')) return String.fromCodePoint(parseInt(ent.slice(2), 16));
    if (ent.startsWith('#')) return String.fromCodePoint(parseInt(ent.slice(1), 10));
    return XML_ENTITIES[ent] ?? `&${ent};`;
  });
}

function readUint16LE(bytes, off) {
  return bytes[off] | (bytes[off + 1] << 8);
}

function readUint32LE(bytes, off) {
  return (bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16) | (bytes[off + 3] << 24)) >>> 0;
}

function decodeUtf8(bytes) {
  return new TextDecoder('utf-8').decode(bytes);
}

export function decodeTextWithFallback(bytes) {
  const utf8 = new TextDecoder('utf-8', { fatal: false }).decode(bytes);
  // If UTF-8 produced replacement characters, try GBK (common on Chinese Windows instruments/Excel CSV exports)
  if (utf8.includes('\uFFFD')) {
    try {
      const gbk = new TextDecoder('gbk', { fatal: false }).decode(bytes);
      if (!gbk.includes('\uFFFD') || gbk.split('\uFFFD').length < utf8.split('\uFFFD').length) {
        return gbk;
      }
    } catch {
      // GBK decoder unavailable in this runtime; keep UTF-8 result
    }
  }
  return utf8;
}

async function inflateRaw(compressedBytes) {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('当前运行环境不支持 DecompressionStream，无法解压 .xlsx 压缩条目，请另存为 .csv 或 .txt');
  }
  const stream = new Blob([compressedBytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  const ab = await new Response(stream).arrayBuffer();
  return new Uint8Array(ab);
}

function parseZipCentralDirectory(bytes) {
  // Check local PK header signature at start or allow scanning EOCD
  if (bytes.length < 22) throw new Error('无效的 .xlsx 文件（文件过小）');

  // Scan backwards up to 65557 bytes for EOCD signature 0x06054b50
  const minOffset = Math.max(0, bytes.length - 65557);
  let eocdOffset = -1;
  for (let i = bytes.length - 22; i >= minOffset; i--) {
    if (
      bytes[i] === 0x50 &&
      bytes[i + 1] === 0x4b &&
      bytes[i + 2] === 0x05 &&
      bytes[i + 3] === 0x06
    ) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset < 0) throw new Error('无效的 .xlsx 文件（未找到 ZIP 目录尾记录）');

  const totalEntries = readUint16LE(bytes, eocdOffset + 10);
  const cdOffset = readUint32LE(bytes, eocdOffset + 16);
  if (cdOffset >= bytes.length) throw new Error('无效的 .xlsx 文件（ZIP 目录偏移越界）');

  const entries = new Map();
  let off = cdOffset;
  for (let i = 0; i < totalEntries && off + 46 <= bytes.length; i++) {
    if (readUint32LE(bytes, off) !== 0x02014b50) break;
    const method = readUint16LE(bytes, off + 10);
    const compSize = readUint32LE(bytes, off + 20);
    const uncompSize = readUint32LE(bytes, off + 24);
    const nameLen = readUint16LE(bytes, off + 28);
    const extraLen = readUint16LE(bytes, off + 30);
    const commentLen = readUint16LE(bytes, off + 32);
    const localHeaderOffset = readUint32LE(bytes, off + 42);
    const name = decodeUtf8(bytes.subarray(off + 46, off + 46 + nameLen)).replace(/\\/g, '/');
    entries.set(name, { name, method, compSize, uncompSize, localHeaderOffset });
    off += 46 + nameLen + extraLen + commentLen;
  }
  return entries;
}

async function readZipEntryText(bytes, entry) {
  const lh = entry.localHeaderOffset;
  if (lh + 30 > bytes.length || readUint32LE(bytes, lh) !== 0x04034b50) {
    throw new Error(`无效的 .xlsx 条目头：${entry.name}`);
  }
  const nameLen = readUint16LE(bytes, lh + 26);
  const extraLen = readUint16LE(bytes, lh + 28);
  const dataStart = lh + 30 + nameLen + extraLen;
  const dataEnd = dataStart + entry.compSize;
  if (dataEnd > bytes.length) {
    throw new Error(`.xlsx 条目数据截断：${entry.name}`);
  }
  const rawSlice = bytes.subarray(dataStart, dataEnd);
  let outBytes;
  if (entry.method === 0) {
    outBytes = rawSlice;
  } else if (entry.method === 8) {
    outBytes = await inflateRaw(rawSlice);
  } else {
    throw new Error(`不支持的 .xlsx 压缩方式 (${entry.method})：${entry.name}`);
  }
  return decodeUtf8(outBytes);
}

function colLettersToIndex(letters) {
  let idx = 0;
  for (let i = 0; i < letters.length; i++) {
    const code = letters.charCodeAt(i);
    if (code >= 65 && code <= 90) idx = idx * 26 + (code - 64);
    else if (code >= 97 && code <= 122) idx = idx * 26 + (code - 96);
  }
  return Math.max(0, idx - 1);
}

function extractXmlTexts(fragment) {
  let out = '';
  const re = /<(?:\w+:)?t(?:\s[^>]*)?>([\s\S]*?)<\/(?:\w+:)?t>/gi;
  let m;
  while ((m = re.exec(fragment)) !== null) {
    out += decodeXmlEntities(m[1]);
  }
  return out;
}

function parseSharedStringsXml(xml) {
  const strings = [];
  const siRe = /<(?:\w+:)?si(?:\s[^>]*)?>([\s\S]*?)<\/(?:\w+:)?si>/gi;
  let m;
  while ((m = siRe.exec(xml)) !== null) {
    strings.push(extractXmlTexts(m[1]));
  }
  return strings;
}

function dateTimeStyles(xml) {
  // Built-in Excel date/time formats include the international variants.
  const isBuiltIn = id => (id >= 14 && id <= 22) || (id >= 27 && id <= 36)
    || (id >= 45 && id <= 47) || (id >= 50 && id <= 58);
  const custom = new Set();
  for (const [, attrs] of xml.matchAll(/<(?:\w+:)?numFmt\b([^>]*)>/gi)) {
    const code = (getAttr(attrs, 'formatCode') ?? '')
      .replace(/"(?:[^"]|"")*"|[\\_*]./g, '')
      .replace(/\[(?![hms]+\])[^\]]*\]/gi, '');
    if (/[ymdhs]/i.test(code)) custom.add(Number(getAttr(attrs, 'numFmtId')));
  }
  const cellXfs = /<(?:\w+:)?cellXfs\b[^>]*>([\s\S]*?)<\/(?:\w+:)?cellXfs>/i.exec(xml)?.[1] ?? '';
  return new Set([...cellXfs.matchAll(/<(?:\w+:)?xf\b([^>]*)>/gi)].flatMap(([, attrs], i) => {
    const id = Number(getAttr(attrs, 'numFmtId'));
    return isBuiltIn(id) || custom.has(id) ? [i] : [];
  }));
}

function parseWorksheetXml(xml, sharedStrings, strictDateTimeStyles) {
  const rows = [];
  const rowRe = /<(?:\w+:)?row(?:\s[^>]*)?>([\s\S]*?)<\/(?:\w+:)?row>/gi;
  let rm;
  while ((rm = rowRe.exec(xml)) !== null) {
    const rowBody = rm[1];
    const rowCells = [];
    let autoCol = 0;
    const cellRe = /<(?:\w+:)?c\b([^>]*?)(?:\/>|>([\s\S]*?)<\/(?:\w+:)?c>)/gi;
    let cm;
    while ((cm = cellRe.exec(rowBody)) !== null) {
      const attrs = cm[1] || '';
      const body = cm[2] || '';
      const refMatch = /\br=["']([A-Za-z]+)\d+["']/i.exec(attrs);
      const colIdx = refMatch ? colLettersToIndex(refMatch[1]) : autoCol;
      autoCol = colIdx + 1;

      const typeMatch = /\bt=["']([^"']+)["']/i.exec(attrs);
      const cellType = typeMatch ? typeMatch[1] : '';

      let val = '';
      if (cellType === 'inlineStr') {
        val = extractXmlTexts(body);
      } else {
        const vMatch = /<(?:\w+:)?v(?:\s[^>]*)?>([\s\S]*?)<\/(?:\w+:)?v>/i.exec(body);
        if (vMatch) {
          const rawV = decodeXmlEntities(vMatch[1].trim());
          if (strictDateTimeStyles && rawV && (cellType === 'b' || cellType === 'd'
              || ((!cellType || cellType === 'n') && strictDateTimeStyles.has(Number(getAttr(attrs, 's')))))) {
            const cell = getAttr(attrs, 'r') ?? String(rows.length + 1);
            throw new Error(`Excel 单元格 ${cell} 使用了布尔值或日期/时间，请填写以秒和安培为单位的数字`);
          }
          if (cellType === 's') {
            const sIdx = Number(rawV);
            val = Number.isInteger(sIdx) && sIdx >= 0 && sIdx < sharedStrings.length ? sharedStrings[sIdx] : '';
          } else {
            val = rawV;
          }
        }
      }
      while (rowCells.length < colIdx) rowCells.push('');
      rowCells[colIdx] = val;
    }
    if (rowCells.some((c) => String(c ?? '').trim() !== '')) {
      rows.push(rowCells);
    }
  }
  return rows;
}

function getAttr(tagAttrs, attrName) {
  const re = new RegExp(`\\b(?:\\w+:)?${attrName}=["']([^"']+)["']`, 'i');
  const m = re.exec(tagAttrs);
  return m ? decodeXmlEntities(m[1]) : null;
}

function normalizeZipPath(baseDir, target) {
  if (!target) return '';
  const clean = target.replace(/\\/g, '/');
  if (clean.startsWith('/')) return clean.slice(1);
  const parts = (baseDir ? `${baseDir}/${clean}` : clean).split('/');
  const out = [];
  for (const part of parts) {
    if (!part || part === '.') continue;
    if (part === '..') out.pop();
    else out.push(part);
  }
  return out.join('/');
}

/**
 * Pure-JS `.xlsx` reader returning string[][] rows of the first worksheet.
 */
export async function parseXlsxBuffer(arrayBuffer, { strictSpreadsheetCells = false } = {}) {
  const bytes = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
  if (bytes.length < 4 || bytes[0] !== 0x50 || bytes[1] !== 0x4b || bytes[2] !== 0x03 || bytes[3] !== 0x04) {
    throw new Error('文件不是有效的 .xlsx（ZIP）格式');
  }
  const entries = parseZipCentralDirectory(bytes);

  // Locate first worksheet via workbook.xml + workbook.xml.rels
  let sheetEntry = null;
  let sheetName = 'Sheet1';
  const wbEntry = entries.get('xl/workbook.xml');
  const relsEntry = entries.get('xl/_rels/workbook.xml.rels');
  if (wbEntry && relsEntry) {
    try {
      const wbXml = await readZipEntryText(bytes, wbEntry);
      const relsXml = await readZipEntryText(bytes, relsEntry);
      const sheetMatch = /<(?:\w+:)?sheet\b([^>]*?)\/?>/i.exec(wbXml);
      if (sheetMatch) {
        const sAttrs = sheetMatch[1];
        sheetName = getAttr(sAttrs, 'name') || sheetName;
        const rId = getAttr(sAttrs, 'id');
        if (rId) {
          const relRe = /<(?:\w+:)?Relationship\b([^>]*?)\/?>/gi;
          let rm;
          while ((rm = relRe.exec(relsXml)) !== null) {
            if (getAttr(rm[1], 'Id') === rId) {
              const target = getAttr(rm[1], 'Target');
              const resolved = normalizeZipPath('xl', target);
              if (entries.has(resolved)) {
                sheetEntry = entries.get(resolved);
              }
              break;
            }
          }
        }
      }
    } catch {
      // Fall back to default sheet1.xml lookup below
    }
  }

  if (!sheetEntry) {
    sheetEntry = entries.get('xl/worksheets/sheet1.xml') || null;
  }
  if (!sheetEntry) {
    const candidates = [...entries.keys()]
      .filter((k) => /^xl\/worksheets\/sheet\d*\.xml$/i.test(k))
      .sort();
    if (candidates.length) sheetEntry = entries.get(candidates[0]);
  }
  if (!sheetEntry) {
    throw new Error('.xlsx 中未找到工作表（xl/worksheets/sheet1.xml）');
  }

  let sharedStrings = [];
  const ssEntry = entries.get('xl/sharedStrings.xml');
  if (ssEntry) {
    const ssXml = await readZipEntryText(bytes, ssEntry);
    sharedStrings = parseSharedStringsXml(ssXml);
  }

  const sheetXml = await readZipEntryText(bytes, sheetEntry);
  let strictDateTimeStyles;
  if (strictSpreadsheetCells) {
    const stylesEntry = entries.get('xl/styles.xml');
    strictDateTimeStyles = dateTimeStyles(stylesEntry ? await readZipEntryText(bytes, stylesEntry) : '');
  }
  const rows = parseWorksheetXml(sheetXml, sharedStrings, strictDateTimeStyles);
  if (!rows.length) {
    throw new Error(`.xlsx 工作表「${sheetName}」没有有效数据`);
  }
  return rows;
}

export function splitCsvLine(line, delimiter, strict = false) {
  const out = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        if (strict && (inQuotes ? (i + 1 < line.length && line[i+1] !== delimiter) : cur.length > 0))
          throw Error('引号必须包围完整字段，请检查文件分隔符');
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (strict && inQuotes) throw Error('文件中有未闭合的引号');
  out.push(cur.trim());
  return out;
}

function detectDelimiter(lines) {
  const sample = lines.slice(0, Math.min(8, lines.length));
  const counts = { '\t': 0, ',': 0, ';': 0 };
  for (const line of sample) {
    for (const d of ['\t', ',', ';']) {
      counts[d] += splitCsvLine(line, d).length - 1;
    }
  }
  if (counts['\t'] > 0 && counts['\t'] >= counts[','] && counts['\t'] >= counts[';']) return '\t';
  if (counts[','] > 0 && counts[','] >= counts[';']) return ',';
  if (counts[';'] > 0) return ';';
  return 'whitespace';
}

function parseHtmlTableRows(html) {
  const rows = [];
  const trRe = /<tr\b[^>]*>([\s\S]*?)<\/tr>/gi;
  let tm;
  while ((tm = trRe.exec(html)) !== null) {
    const cells = [];
    const cellRe = /<(?:td|th)\b[^>]*>([\s\S]*?)<\/(?:td|th)>/gi;
    let cm;
    while ((cm = cellRe.exec(tm[1])) !== null) {
      const text = decodeXmlEntities(cm[1].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim());
      cells.push(text);
    }
    if (cells.some((c) => c !== '')) rows.push(cells);
  }
  return rows;
}

/**
 * Parse TXT / CSV / TSV / HTML-table .xls text into string[][] rows.
 */
export function parseDelimitedRows(text, strict = false) {
  const cleaned = String(text ?? '').replace(/^\uFEFF/, '');
  if (/<table\b/i.test(cleaned) && /<tr\b/i.test(cleaned)) {
    const htmlRows = parseHtmlTableRows(cleaned);
    if (htmlRows.length) return htmlRows;
  }

  const lines = cleaned
    .split(/\r?\n/)
    .filter((l) => l.trim() && !l.trimStart().startsWith('#') && !l.trimStart().startsWith('//'));
  return parseDelimitedLines(lines,strict);
}

export function parseDelimitedLines(lines, strict = false) {
  const delim = detectDelimiter(lines);
  return lines.map((line) => {
    if (delim === 'whitespace') {
      return line.split(/[\s,;]+/).map((s) => s.trim()).filter(Boolean);
    }
    return splitCsvLine(line, delim, strict);
  });
}

/**
 * Unified dispatcher accepting Browser File or (ArrayBuffer | Uint8Array, fileName).
 */
export async function parseProfileFile(fileOrBuffer, fileName = '', options) {
  let bytes;
  let name = fileName;
  if (fileOrBuffer && typeof fileOrBuffer.arrayBuffer === 'function') {
    name = fileOrBuffer.name || fileName;
    bytes = new Uint8Array(await fileOrBuffer.arrayBuffer());
  } else if (fileOrBuffer instanceof Uint8Array) {
    bytes = fileOrBuffer;
  } else if (fileOrBuffer instanceof ArrayBuffer) {
    bytes = new Uint8Array(fileOrBuffer);
  } else if (typeof fileOrBuffer === 'string') {
    return {
      rows: parseDelimitedRows(fileOrBuffer),
      fileName: name || 'profile.txt',
      format: 'TXT/CSV',
    };
  } else {
    throw new Error('不支持的文件输入对象');
  }

  const extMatch = /\.([a-zA-Z0-9]+)$/.exec(name || '');
  const ext = extMatch ? extMatch[1].toLowerCase() : 'txt';
  if (options?.textOnly) {
    const text = decodeTextWithFallback(bytes);
    if (/[\x00\uFFFD]/.test(text) || /<table\b/i.test(text) || text.startsWith('PK\x03\x04'))
      throw Error('请导入 UTF-8 或 GBK 编码的纯文本功率表');
    return { rows:parseDelimitedRows(text,true), fileName:name, format:ext.toUpperCase() };
  }

  // Detect ZIP magic (PK\x03\x04) -> .xlsx
  if (bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04) {
    const rows = await parseXlsxBuffer(bytes, options);
    return { rows, fileName: name || 'profile.xlsx', format: 'Excel (.xlsx)' };
  }

  // Detect legacy binary OLE2 .xls magic (D0 CF 11 E0)
  if (bytes.length >= 4 && bytes[0] === 0xd0 && bytes[1] === 0xcf && bytes[2] === 0x11 && bytes[3] === 0xe0) {
    throw new Error('暂不支持旧版二进制 .xls 文件，请在 Excel 中另存为 .xlsx、.csv 或 .txt 后导入');
  }

  const text = decodeTextWithFallback(bytes);
  const isHtmlXls = /<table\b/i.test(text) && /<tr\b/i.test(text);
  const rows = parseDelimitedRows(text);
  const format = isHtmlXls ? 'HTML 表格 (.xls)' : ext.toUpperCase();
  return { rows, fileName: name || `profile.${ext}`, format };
}

function parseFiniteNum(cell) {
  if (cell == null) return NaN;
  const s = String(cell).trim();
  if (!s) return NaN;
  const n = Number(s);
  return Number.isFinite(n) ? n : NaN;
}

const TIME_SCALE = { s:1, ms:1e-3, us:1e-6, ns:1e-9, min:60 };
function detectTimeUnitFromHeader(headerCell) {
  const label = String(headerCell || '').trim().replace(/[µμ]/g,'u');
  const unit = label.replace(/^(?:elapsed[\s_-]*)?(?:time|时间|时刻|t)(?=$|[\s_(（[/\-])/i,'')
    .replace(/[\s_()[\]（）/\-]/g, '');
  if (!unit || /^(s|sec|seconds?|秒)$/i.test(unit)) return 's';
  if (/^(ms|msec|milliseconds?|毫秒)$/.test(unit)) return 'ms';
  if (/^(us|usec|microseconds?|微秒)$/.test(unit)) return 'us';
  if (/^(ns|nsec|nanoseconds?|纳秒)$/.test(unit)) return 'ns';
  if (/^(min|minutes?|分钟|分)$/i.test(unit)) return 'min';
  throw Error('无法确定时间列“' + label + '”的单位，请使用 time_s、time_ms、time_us、time_ns 或 time_min');
}

function normalizeColName(str) {
  return str.replace(/[\s_\-]+/g, '').toLowerCase();
}

function powerHeader(raw) {
  const header = String(raw ?? '').trim();
  const bracket = header.match(/^(.*?)[(（[]\s*([^()（）[\]]+?)\s*[)）\]]$/);
  const suffix = header.match(/^(.*?)[\s_\/-]+([^\s_\/-]*[Ww])$/);
  const standalone = /^(?:[muµμkM]?W)$/.test(header);
  const name = (bracket?.[1] ?? suffix?.[1] ?? (standalone ? '' : header)).trim();
  const unit = bracket?.[2] ?? suffix?.[2] ?? (standalone ? header : null);
  const scale = powerUnitScale(unit ?? 'W');
  return { name, scale, unit };
}

function buildColumnMapping(dataHeaders, sourceNames, targets) {
  const used = new Set();
  return dataHeaders.map((header, idx) => {
    const { name, scale, unit } = powerHeader(header);
    const exact = sourceNames.includes(name);
    const candidates = exact ? [name] : name ? sourceNames.filter(ref =>
      normalizeColName(ref) === normalizeColName(name)) : [];
    const detected = candidates.length === 1 ? candidates[0] : null;
    const target = targets?.[idx] ?? detected;
    const conflict = target && used.has(target);
    const matched = Boolean(target && !conflict && sourceNames.includes(target));
    if (matched) used.add(target);
    return {colIdx:idx+1, header:header || '列' + (idx+2), name, unit, scale,
      target:matched ? target : null, matched, conflict};
  });
}

function peakTotalPower(entry) {
  return Object.values(entry.powers || {}).reduce((acc, v) => acc + Math.max(0, Number(v || 0)), 0);
}

// The solver holds row i on [t_i, t_{i+1}). The final row is a boundary.
// Integrate each source separately, including sources absent from the first row.
function heldStats(rows, keys) {
  const joules = keys.map(() => 0);
  const compensation = keys.map(() => 0);
  let peak = 0;
  for (let i = 0; i + 1 < rows.length; i++) {
    const dt = rows[i + 1].t - rows[i].t;
    if (!Number.isFinite(dt) || dt <= 0) throw Error('多段功耗的时间节点必须严格递增');
    let total = 0;
    keys.forEach((key, j) => {
      const power = Number(rows[i].powers[key] ?? 0);
      total += power;
      const term = dt * power - compensation[j];
      const sum = joules[j] + term;
      compensation[j] = (sum - joules[j]) - term;
      joules[j] = sum;
    });
    peak = Math.max(peak, total);
  }
  return { joules, peak, total: joules.reduce((a, b) => a + b, 0) };
}

export function powerProfileStats(schedule) {
  const keys = [...new Set(schedule.flatMap(row => Object.keys(row.powers)))];
  const stats = heldStats(schedule, keys);
  return { energyJ: stats.total, appliedPeakW: stats.peak };
}

function reduceHeldProfile(schedule, maxPoints, relTol) {
  const keys = [...new Set(schedule.flatMap(row => Object.keys(row.powers)))];
  const before = heldStats(schedule, keys);
  const last = schedule.length - 1;
  const target = Math.max(2, Math.round(maxPoints));
  let rows = schedule.map(row => ({t:row.t, powers:{...row.powers}}));

  if (rows.length > target) {
    const peaks = keys.map(() => 0);
    const peakIndices = keys.map(() => 0);
    let totalPeak = 0;
    for (let i = 0; i < last; i++) {
      if (peakTotalPower(rows[i]) > peakTotalPower(rows[totalPeak])) totalPeak = i;
      keys.forEach((k, j) => {
        if (rows[i].powers[k] > peaks[j]) {
          peaks[j] = rows[i].powers[k];
          peakIndices[j] = i;
        }
      });
    }
    // Protect both boundaries of the peak interval whenever the budget allows.
    const locked = new Set([rows[0].t, rows[last].t]);
    for (const i of [totalPeak, 0, ...peakIndices]) {
      if (locked.size + Number(!locked.has(rows[i].t)) + Number(!locked.has(rows[i + 1].t)) <= target) {
        locked.add(rows[i].t);
        locked.add(rows[i + 1].t);
      }
    }

    // Rank disjoint adjacent merges by the increase in duration-weighted
    // squared error. Normalise per source so a small channel is not invisible.
    while (rows.length > target) {
      const candidates = [];
      for (let i = 1; i < rows.length - 1; i++) {
        if (locked.has(rows[i].t)) continue;
        const left = rows[i].t - rows[i - 1].t;
        const right = rows[i + 1].t - rows[i].t;
        let cost = 0, jump = 0;
        keys.forEach((k, j) => {
          const diff = ((rows[i].powers[k] ?? 0) - (rows[i - 1].powers[k] ?? 0)) / (peaks[j] || 1);
          cost += diff * diff;
          jump = Math.max(jump, Math.abs(diff));
        });
        candidates.push({ i, sharp: Number(jump > relTol), cost: cost * left * right / (left + right) });
      }
      candidates.sort((a,b) => a.sharp - b.sharp || a.cost - b.cost);
      const removed = new Set();
      for (const {i} of candidates) {
        if (rows.length - removed.size <= target) break;
        if (removed.has(i-1) || removed.has(i+1)) continue;
        const start = rows[i-1], end = rows[i+1];
        const f = (end.t - rows[i].t) / (end.t - start.t);
        for (const k of keys) {
          const a = start.powers[k] ?? 0, b = rows[i].powers[k] ?? 0;
          // Do not round the mean. For falling edges use the duration of the
          // nonzero side explicitly to avoid subtracting almost equal numbers.
          const left = (rows[i].t - start.t) / (end.t - start.t);
          start.powers[k] = a <= b ? a + (b - a) * f : b + (a - b) * left;
        }
        removed.add(i);
      }
      rows = rows.filter((_, i) => !removed.has(i));
    }
  }
  const after = heldStats(rows, keys);
  keys.forEach((k,j) => {
    if (!Number.isFinite(after.joules[j]) ||
        Math.abs(before.joules[j] - after.joules[j]) > 1e-11 * Math.abs(before.joules[j])) {
      throw Error(`热源 ${k} 的分段能量校验失败，请保留原始节点`);
    }
  });
  let maxDeltaW = 0;
  for (let i = 0, j = 0; i < last; i++) {
    if (rows[j+1].t <= schedule[i].t) j++;
    for (const k of keys) {
      maxDeltaW = Math.max(maxDeltaW, Math.abs((schedule[i].powers[k] ?? 0) - (rows[j].powers[k] ?? 0)));
    }
  }
  return {schedule:rows, energyJ:after.total, appliedPeakW:after.peak, originalPeakW:before.peak, maxDeltaW};
}

export function decimateMultistage(schedule, maxPoints = 40, relTol = 0.02) {
  if (!Array.isArray(schedule)) return [];
  return reduceHeldProfile(schedule, maxPoints, relTol).schedule;
}

/**
 * Convert parsed string[][] rows into a validated multistage schedule matching
 * solver/engine.py:_parse_multistage_events.
 */
export function buildMultistageFromTable(rows, sources, opts = {}) {
  if (!Array.isArray(rows) || !rows.length) {
    throw new Error('文件中没有可用数据行');
  }
  if (!Array.isArray(sources) || !sources.length) {
    throw new Error('当前工程没有发热源，请先添加至少 1 个热源后再导入功率曲线');
  }

  const nonEmpty = rows.filter((r) => Array.isArray(r) && r.some((c) => String(c ?? '').trim() !== ''));
  if (!nonEmpty.length) throw new Error('文件中没有有效数据行');

  const firstTimeVal = parseFiniteNum(nonEmpty[0][0]);
  const hasHeader = !Number.isFinite(firstTimeVal);
  const headers = hasHeader ? nonEmpty[0].map((c) => String(c ?? '').trim()) : [];
  const bodyRows = hasHeader ? nonEmpty.slice(1) : nonEmpty;

  const detectedUnit = hasHeader ? detectTimeUnitFromHeader(headers[0]) : 's';
  const timeUnit = opts.timeUnit ?? detectedUnit;
  if (!Object.hasOwn(TIME_SCALE, timeUnit)) throw Error('请选择有效时间单位');
  const tScale = TIME_SCALE[timeUnit];

  const numericRows = [];
  const dataCols = Math.max(headers.length, bodyRows.reduce((n, r) => Math.max(n, r.length), 0)) - 1;
  for (const [i,r] of bodyRows.entries()) {
    const line = i + (hasHeader ? 2 : 1);
    const tRaw = parseFiniteNum(r[0]);
    if (!Number.isFinite(tRaw * tScale)) throw Error('第 ' + line + ' 行时间为空或无效');
    const vals = [];
    for (let c = 1; c <= dataCols; c++) {
      const v = parseFiniteNum(r[c]);
      if (!Number.isFinite(v)) throw Error('第 ' + line + ' 行第 ' + (c+1) + ' 列功耗为空或无效');
      vals.push(v);
    }
    if (vals.length >= 1 && vals.some((v) => Number.isFinite(v))) {
      numericRows.push({ t: tRaw * tScale, vals });
    }
  }

  if (numericRows.length < 2) {
    throw new Error('有效数值行少于 2 行，无法生成时间-功率曲线');
  }

  const isTwoCol = dataCols === 1;
  const sourceNames = sources.map((s) => String(s[0]));
  if (new Set(sourceNames).size !== sourceNames.length) throw Error('工程中存在重复热源名称，请先改名');
  const ratedPowers = sources.map((s) => Math.max(0, Number(s[6] || 0)));
  const ratedSum = ratedPowers.reduce((a, b) => a + b, 0);

  const warnings = [];
  let clampedCount = 0;
  const clampW = (v) => {
    const n = Number.isFinite(v) ? v : 0;
    if (n < 0) {
      clampedCount++;
      return 0;
    }
    if (n > 1000) {
      clampedCount++;
      return 1000;
    }
    return n;
  };

  const dataHeaders = Array.from({ length: dataCols }, (_, i) => headers[i + 1] || '');
  const columnMapping = buildColumnMapping(dataHeaders, sourceNames, opts.columnTargets);
  const first = columnMapping[0];
  const generic = /^(?:(?:total[\s_-]*)?(?:p|power)|val(?:ue)?|load|总?功率|总?功耗|倍率|scale|factor)?$/i;
  const defaultMode = first.target ? 'target:' + first.target : /^(倍率|scale|factor)$/i.test(first.name)
    ? 'scale' : generic.test(first.name) ? 'proportional' : '';
  const twoColMode = String(opts.twoColMode ?? defaultMode);
  const problems = [];
  if (isTwoCol) {
    if (twoColMode === 'scale' && first.unit) problems.push('有功率单位的列不能作为无量纲倍率');
    if (!['scale','proportional'].includes(twoColMode) &&
        !(twoColMode.startsWith('target:') && sourceNames.includes(twoColMode.slice(7)))) {
      problems.push('请选择功耗列“' + first.header + '”的分配方式');
    }
  } else {
    for (const m of columnMapping) {
      if (!m.matched) problems.push('第 ' + (m.colIdx + 1) + ' 列“' + m.header + '”' +
        (m.conflict ? '重复指定同一热源' : '未匹配热源'));
    }
  }
  if (problems.length && !opts.preview) throw Error(problems.join('，'));
  if (timeUnit !== detectedUnit && hasHeader) warnings.push('已手动覆盖文件时间单位 ' + detectedUnit + ' → ' + timeUnit);
  for (const m of columnMapping) {
    if (m.scale !== 1) warnings.push(m.header + ' 按 ' + m.unit + ' 换算为 W');
  }
  if (problems.length) return {isTwoCol, detectedUnit, timeUnit, twoColMode, columnMapping, dataCols,
    rawRowCount:numericRows.length, warnings:[...problems,...warnings], blocked:true, schedule:[]};

  const rawSchedule = numericRows.map(({ t, vals }) => {
    const powers = {};
    for (const name of sourceNames) powers[name] = 0;

    if (isTwoCol) {
      const val = vals[0] * first.scale;
      if (twoColMode === 'scale') {
        const scale = Math.max(0, val);
        sourceNames.forEach((name, idx) => {
          powers[name] = clampW(ratedPowers[idx] * scale);
        });
      } else if (twoColMode.startsWith('target:')) {
        const tgt = twoColMode.slice('target:'.length);
        powers[tgt] = clampW(val);
      } else {
        // proportional total power distribution
        if (ratedSum > 0) {
          sourceNames.forEach((name, idx) => {
            powers[name] = clampW(val * (ratedPowers[idx] / ratedSum));
          });
        } else {
          const share = val / sourceNames.length;
          sourceNames.forEach((name) => {
            powers[name] = clampW(share);
          });
        }
      }
    } else {
      columnMapping.forEach((map, idx) => {
        powers[map.target] = clampW(vals[idx] * map.scale);
      });
    }

    return { t, powers };
  });

  // Sort ascending by t and deduplicate identical timestamps (keep last)
  rawSchedule.sort((a, b) => a.t - b.t);
  const deduped = [];
  for (const item of rawSchedule) {
    if (deduped.length && deduped[deduped.length - 1].t === item.t) {
      deduped[deduped.length - 1] = item;
    } else {
      deduped.push(item);
    }
  }

  if (deduped.length !== rawSchedule.length) {
    warnings.push(`有 ${rawSchedule.length - deduped.length} 个重复时刻，已采用各时刻最后一行`);
  }
  let prependedZero = false;
  if (opts.rebaseZero && deduped[0].t > 0) {
    const t0 = deduped[0].t;
    for (const item of deduped) {
      item.t -= t0;
    }
  } else if (deduped[0].t > 0) {
    const zeroPowers = {};
    for (const name of sourceNames) zeroPowers[name] = 0;
    deduped.unshift({ t: 0, powers: zeroPowers });
    prependedZero = true;
    warnings.push('起始时间大于 0，已自动在 t=0 s 补入 0 W 起始点');
  } else if (deduped[0].t < 0) {
    const t0 = deduped[0].t;
    for (const item of deduped) {
      item.t -= t0;
    }
    warnings.push('检测到负时间戳，已自动平移至 t=0 s 起点');
  }

  if (clampedCount > 0) {
    warnings.push(`共有 ${clampedCount} 个功耗值超出 [0, 1000] W 范围，已自动截断`);
  }

  const rawRowCount = deduped.length;
  if (rawRowCount < 2) throw Error('多段功耗至少需要两个不同的时间节点');
  const maxPoints = Number.isFinite(opts.maxPoints) ? Math.max(2, Math.round(opts.maxPoints)) : 40;
  const shouldDecimate = Boolean(opts.decimate) && deduped.length > maxPoints;
  const profile = shouldDecimate
    ? reduceHeldProfile(deduped, maxPoints, opts.relTol ?? 0.02)
    : { schedule:deduped, ...powerProfileStats(deduped), maxDeltaW:0 };
  const { schedule, energyJ, appliedPeakW, maxDeltaW } = profile;
  if (maxDeltaW > 0) {
    warnings.push(`缩点已保持每个热源的输入能量，单源瞬时功率最大变化 ${Number(maxDeltaW.toPrecision(5))} W。短脉冲与峰温可能改变，核对峰温时请保留原始点`);
  }

  return {
    schedule,
    headers,
    columnMapping,
    twoColMode,
    dataCols,
    isTwoCol,
    detectedUnit,
    timeUnit,
    hasHeader,
    rawRowCount,
    decimated: shouldDecimate,
    clampedCount,
    prependedZero,
    warnings,
    totalDurationS: schedule.length ? schedule[schedule.length - 1].t : 0,
    energyJ, appliedPeakW, maxDeltaW,
    originalPeakW: profile.originalPeakW ?? appliedPeakW,
    // File statistic including the end marker, kept for older callers.
    peakTotalW: Math.max(appliedPeakW, peakTotalPower(schedule.at(-1))),
  };
}
