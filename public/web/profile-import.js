// Pure-JS power-profile importer for TXT / CSV / TSV / Excel (.xlsx & HTML-table .xls)
// Zero external dependencies: works in browsers, single-file HTML, PyWebView, and Node.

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

export function splitCsvLine(line, delimiter) {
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
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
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
export function parseDelimitedRows(text) {
  const cleaned = String(text ?? '').replace(/^\uFEFF/, '');
  if (/<table\b/i.test(cleaned) && /<tr\b/i.test(cleaned)) {
    const htmlRows = parseHtmlTableRows(cleaned);
    if (htmlRows.length) return htmlRows;
  }

  const lines = cleaned
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#') && !l.startsWith('//'));
  if (!lines.length) return [];

  const delim = detectDelimiter(lines);
  return lines.map((line) => {
    if (delim === 'whitespace') {
      return line.split(/[\s,;]+/).map((s) => s.trim()).filter(Boolean);
    }
    return splitCsvLine(line, delim);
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

function detectTimeUnitFromHeader(headerCell) {
  const h = String(headerCell || '').toLowerCase();
  if (/\bms\b|\(ms\)|\[ms\]|（ms）|毫秒/.test(h)) return 'ms';
  if (/\bmin\b|\(min\)|\[min\]|（min）|分钟/.test(h)) return 'min';
  return 's';
}

function timeUnitFactor(unit) {
  if (unit === 'ms') return 0.001;
  if (unit === 'min') return 60;
  return 1;
}

function normalizeColName(str) {
  return String(str || '')
    .replace(/\([^)]*\)|\[[^\]]*\]|（[^）]*）/g, '')
    .replace(/[\s_\-]+/g, '')
    .toLowerCase();
}

function buildColumnMapping(dataHeaders, sources) {
  const sourceNames = (sources || []).map((s) => String(s[0]));
  const normSourceMap = new Map();
  sourceNames.forEach((n) => normSourceMap.set(normalizeColName(n), n));

  const used = new Set();
  return dataHeaders.map((rawH, idx) => {
    const exact = sourceNames.find((n) => n === String(rawH || '').trim());
    if (exact && !used.has(exact)) {
      used.add(exact);
      return { colIdx: idx + 1, header: rawH || `列${idx + 2}`, target: exact, matched: true };
    }
    const byNorm = normSourceMap.get(normalizeColName(rawH));
    if (byNorm && !used.has(byNorm)) {
      used.add(byNorm);
      return { colIdx: idx + 1, header: rawH || `列${idx + 2}`, target: byNorm, matched: true };
    }
    // Sequential fallback to unused source
    const fallback = sourceNames.find((n) => !used.has(n)) || null;
    if (fallback) {
      used.add(fallback);
      return { colIdx: idx + 1, header: rawH || `列${idx + 2}`, target: fallback, matched: false };
    }
    return { colIdx: idx + 1, header: rawH || `列${idx + 2}`, target: null, matched: false };
  });
}

function peakTotalPower(entry) {
  return Object.values(entry.powers || {}).reduce((acc, v) => acc + Math.max(0, Number(v || 0)), 0);
}

/**
 * Decimate a sorted multistage schedule down to <= maxPoints while preserving:
 *  - first point (t=0) and final point (total duration)
 *  - global peak total power point
 *  - significant power transitions / corners
 */
export function decimateMultistage(schedule, maxPoints = 40, relTol = 0.02) {
  if (!Array.isArray(schedule) || schedule.length <= maxPoints) {
    return Array.isArray(schedule) ? schedule.map((st) => ({ t: st.t, powers: { ...st.powers } })) : [];
  }
  const targetMax = Math.max(2, Math.round(maxPoints));
  const items = schedule.map((st) => ({ t: st.t, powers: { ...st.powers } }));
  const totals = items.map(peakTotalPower);
  const maxP = Math.max(1e-6, ...totals);

  let peakIdx = 0;
  for (let i = 1; i < totals.length; i++) {
    if (totals[i] > totals[peakIdx]) peakIdx = i;
  }

  const protectedIdx = new Set([0, items.length - 1, peakIdx]);
  const kept = items.map((_, i) => i);

  // First pass: drop near-flat interior points within relTol * maxP
  const keys = Object.keys(items[0].powers || {});
  const pointError = (idxPrev, idxCurr, idxNext) => {
    const pPrev = items[idxPrev].powers;
    const pCurr = items[idxCurr].powers;
    const pNext = items[idxNext].powers;
    const t0 = items[idxPrev].t;
    const t1 = items[idxCurr].t;
    const t2 = items[idxNext].t;
    const alpha = t2 > t0 ? (t1 - t0) / (t2 - t0) : 0.5;
    let maxErr = 0;
    for (const k of keys) {
      const interp = (pPrev[k] ?? 0) + alpha * ((pNext[k] ?? 0) - (pPrev[k] ?? 0));
      maxErr = Math.max(maxErr, Math.abs((pCurr[k] ?? 0) - interp));
    }
    // Also consider step delta relative to previous point so sharp jumps stay protected
    let stepErr = 0;
    for (const k of keys) {
      stepErr = Math.max(stepErr, Math.abs((pCurr[k] ?? 0) - (pPrev[k] ?? 0)));
    }
    return Math.min(maxErr, stepErr);
  };

  if (relTol > 0) {
    let i = 1;
    while (i < kept.length - 1 && kept.length > targetMax) {
      const curr = kept[i];
      if (!protectedIdx.has(curr)) {
        const err = pointError(kept[i - 1], curr, kept[i + 1]);
        if (err <= relTol * maxP) {
          kept.splice(i, 1);
          continue;
        }
      }
      i++;
    }
  }

  // Second pass: iteratively remove the interior point with minimum approximation error
  while (kept.length > targetMax) {
    let bestPos = -1;
    let bestScore = Infinity;
    for (let pos = 1; pos < kept.length - 1; pos++) {
      const curr = kept[pos];
      if (protectedIdx.has(curr)) continue;
      const err = pointError(kept[pos - 1], curr, kept[pos + 1]);
      if (err < bestScore) {
        bestScore = err;
        bestPos = pos;
      }
    }
    if (bestPos < 0) break;
    kept.splice(bestPos, 1);
  }

  return kept.map((i) => ({ t: items[i].t, powers: { ...items[i].powers } }));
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
  const timeUnit = ['s', 'ms', 'min'].includes(opts.timeUnit) ? opts.timeUnit : detectedUnit;
  const tScale = timeUnitFactor(timeUnit);

  const numericRows = [];
  for (const r of bodyRows) {
    const tRaw = parseFiniteNum(r[0]);
    if (!Number.isFinite(tRaw)) continue;
    const vals = [];
    for (let c = 1; c < r.length; c++) {
      const v = parseFiniteNum(r[c]);
      vals.push(Number.isFinite(v) ? v : NaN);
    }
    if (vals.length >= 1 && vals.some((v) => Number.isFinite(v))) {
      numericRows.push({ t: tRaw * tScale, vals });
    }
  }

  if (numericRows.length < 2) {
    throw new Error('有效数值行少于 2 行，无法生成时间-功率曲线');
  }

  const dataCols = Math.max(...numericRows.map((r) => r.vals.length));
  const isTwoCol = dataCols === 1;
  const sourceNames = sources.map((s) => String(s[0]));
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
    return Math.round(n * 1000) / 1000;
  };

  let columnMapping = [];
  const twoColMode = String(opts.twoColMode || 'proportional');

  if (!isTwoCol) {
    const dataHeaders = Array.from({ length: dataCols }, (_, i) => headers[i + 1] || '');
    columnMapping = buildColumnMapping(dataHeaders, sources);
  }

  const rawSchedule = numericRows.map(({ t, vals }) => {
    const powers = {};
    for (const name of sourceNames) powers[name] = 0;

    if (isTwoCol) {
      const val = Number.isFinite(vals[0]) ? vals[0] : 0;
      if (twoColMode === 'scale') {
        const scale = Math.max(0, val);
        sourceNames.forEach((name, idx) => {
          powers[name] = clampW(ratedPowers[idx] * scale);
        });
      } else if (twoColMode.startsWith('target:')) {
        const tgt = twoColMode.slice('target:'.length);
        if (sourceNames.includes(tgt)) {
          powers[tgt] = clampW(val);
        } else {
          powers[sourceNames[0]] = clampW(val);
        }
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
        if (!map.target) return;
        powers[map.target] = clampW(vals[idx]);
      });
    }

    return { t: Math.round(t * 1e6) / 1e6, powers };
  });

  // Sort ascending by t and deduplicate identical timestamps (keep last)
  rawSchedule.sort((a, b) => a.t - b.t);
  const deduped = [];
  for (const item of rawSchedule) {
    if (deduped.length && Math.abs(deduped[deduped.length - 1].t - item.t) <= 1e-9) {
      deduped[deduped.length - 1] = item;
    } else {
      deduped.push(item);
    }
  }

  let prependedZero = false;
  if (opts.rebaseZero && deduped[0].t > 0) {
    const t0 = deduped[0].t;
    for (const item of deduped) {
      item.t = Math.round((item.t - t0) * 1e6) / 1e6;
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
      item.t = Math.round((item.t - t0) * 1e6) / 1e6;
    }
    warnings.push('检测到负时间戳，已自动平移至 t=0 s 起点');
  }

  if (clampedCount > 0) {
    warnings.push(`共有 ${clampedCount} 个功耗值超出 [0, 1000] W 范围，已自动截断`);
  }

  const rawRowCount = deduped.length;
  const maxPoints = Number.isFinite(opts.maxPoints) ? opts.maxPoints : 40;
  const shouldDecimate = Boolean(opts.decimate) && deduped.length > maxPoints;
  const schedule = shouldDecimate ? decimateMultistage(deduped, maxPoints, opts.relTol ?? 0.02) : deduped;

  return {
    schedule,
    headers,
    columnMapping,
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
    peakTotalW: schedule.length ? Math.max(...schedule.map(peakTotalPower)) : 0,
  };
}
