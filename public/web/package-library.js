/** Portable single-path device thermal models. All coefficients use explicit SI units. */
import {
  BUK7Q6R0_CAUER,
  CAUER_MAX_STAGES,
  evalCauerImpedanceComplex,
  evalFosterImpedanceComplex,
  fosterToCauer,
} from './physics-utils.js';

export const PACKAGE_LIBRARY_VERSION = 1;
export const PACKAGE_LIBRARY_SCHEMA = 'pcb-thermal-package-library';
export const PACKAGE_CONTACT_BOUNDARY = 'junction_to_contact';
export const FOSTER_CONVERSION_TOLERANCE = 1e-5;

const MAX_MODELS = 256;
const MAX_DOCUMENT_CHARS = 256 * 1024;
const SI_CAUER = Object.freeze({ r: 'K/W', c: 'J/K' });
const SI_FOSTER_TIME = Object.freeze({ r: 'K/W', tau: 's' });
const CSV_CAPACITY = 'R_K_W,C_J_K';
const CSV_FOSTER_CAPACITY = 'R_K_W,Foster_C_J_K';
const CSV_FOSTER_TIME = 'R_K_W,tau_s';
const CSV_DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

const isObject = (value) => value != null && typeof value === 'object' && !Array.isArray(value);
const positive = (value) => Number.isFinite(value) && value > 0;

function label(value, field, max, optional = false) {
  if (optional && (value == null || value === '')) return '';
  if (typeof value !== 'string' || !value.trim() || value.length > max || /[\x00-\x1F\x7F]/.test(value)) {
    throw new Error(`${field}须为 1–${max} 字且不含控制字符`);
  }
  return value.trim();
}

function normalizeSource(source) {
  if (source == null) return { kind: 'user' };
  if (!isObject(source) || !['manufacturer', 'fit', 'user'].includes(source.kind)) {
    throw new Error('来源须标记为 manufacturer（原厂参数）、fit（拟合）或 user（用户自填）');
  }
  const reference = label(source.reference, '资料出处', 1000, true);
  const note = label(source.note, '来源说明', 1000, true);
  if (source.kind !== 'user' && !reference) throw new Error('原厂或拟合参数须填写资料出处');
  return { kind: source.kind, ...(reference && { reference }), ...(note && { note }) };
}

function inputUnits(units, kind) {
  if (isObject(units) && units.r === 'K/W') {
    const keys = Object.keys(units).sort().join(',');
    if (keys === 'c,r' && units.c === 'J/K') return SI_CAUER;
    if (kind === 'foster' && keys === 'r,tau' && units.tau === 's') return SI_FOSTER_TIME;
  }
  throw new Error('需声明标准单位 R 为 K/W，C 为 J/K，Foster 的 τ 为 s');
}

function validateRows(rows) {
  if (!Array.isArray(rows) || rows.length < 1 || rows.length > CAUER_MAX_STAGES) {
    throw new Error(`热模型须包含 1–${CAUER_MAX_STAGES} 阶`);
  }
  return Array.from(rows, (row, idx) => {
    if (!Array.isArray(row) || row.length !== 2 || !positive(row[0]) || !positive(row[1])) {
      throw new Error(`第 ${idx + 1} 阶须填写两个有限正数`);
    }
    return [row[0], row[1]];
  });
}

function checkCauerScale(stages) {
  let totalR = 0;
  let totalC = 0;
  for (const [r, c] of stages) {
    totalR += r;
    totalC += c;
    if (!positive(r*c) || !positive(1/r)) throw new Error('Cauer 参数超出数值范围');
  }
  if (!positive(totalR) || !positive(totalC)) throw new Error('Cauer 参数超出数值范围');
}

function measureConversion(foster, stages) {
  const taus = foster.map(([, tau]) => tau);
  const first = -Math.log10(Math.max(...taus)) - 2;
  const last = -Math.log10(Math.min(...taus)) + 2;
  const samples = Math.max(48, Math.ceil(12*(last-first)));
  const frequencies = [0, ...Array.from({ length: samples + 1 }, (_, i) => 10 ** (first + i*(last-first)/samples))];
  let maxRelativeError = 0;
  for (const omega of frequencies) {
    const original = evalFosterImpedanceComplex(foster, omega);
    const converted = evalCauerImpedanceComplex(stages, omega);
    const relativeError = Math.hypot(converted.re-original.re, converted.im-original.im) /
      Math.hypot(original.re, original.im);
    if (!Number.isFinite(relativeError) || relativeError > FOSTER_CONVERSION_TOLERANCE) {
      throw new Error('Foster 转换误差超限，请检查各阶参数和时间常数跨度');
    }
    maxRelativeError = Math.max(maxRelativeError, relativeError);
  }
  return { inputStages: foster.length, outputStages: stages.length, maxRelativeError };
}

/**
 * Validate one model and produce the Cauer stages used by the solver.
 * Foster rows preserve the original second column (C or tau), with conversion recomputed.
 */
export function normalizePackageModel(raw) {
  if (!isObject(raw)) throw new Error('热模型须为对象');
  const id = label(raw.id, '模型 ID', 100);
  const name = label(raw.name, '模型名称', 120);
  const { kind, boundary } = raw;
  if (kind !== 'cauer' && kind !== 'foster') throw new Error('热模型类型须为 cauer 或 foster');
  if (boundary !== PACKAGE_CONTACT_BOUNDARY) throw new Error('仅支持单路结至接触面热模型');
  const source = normalizeSource(raw.source);
  const contactLabel = label(raw.contactLabel, '接触面名称', 120, true);
  const units = inputUnits(raw.units, kind);
  const rows = validateRows(raw.rows);
  const model = { id, name, kind, boundary, source, ...(contactLabel && { contactLabel }), units, rows };
  if (kind === 'cauer') {
    checkCauerScale(rows);
    return { ...model, stages: rows.map((row) => [...row]) };
  }

  const foster = rows.map(([r, value], i) => {
    const tau = units.tau ? value : r*value;
    if (!positive(tau)) throw new Error(`第 ${i + 1} 阶的 Foster 时间常数超出数值范围`);
    return [r, tau];
  });
  const stages = validateRows(fosterToCauer(foster));
  checkCauerScale(stages);
  return { ...model, stages, conversion: measureConversion(foster, stages) };
}

const buk = normalizePackageModel({
  id: 'buk7q6r0-40h-fig5-fit',
  name: 'BUK7Q6R0-40H · 图 5 拟合',
  kind: 'cauer',
  boundary: PACKAGE_CONTACT_BOUNDARY,
  contactLabel: '漏极安装面 Tmb',
  source: {
    kind: 'fit',
    reference: 'https://assets.nexperia.com/documents/data-sheet/BUK7Q6R0-40H.pdf#page=4',
    note: 'Nexperia 2025-05-07 数据表图 5 单脉冲的独立四阶拟合，定温安装面，拟合范围 1 µs–1 s，总 R 为表 6 上限 2.30 K/W。',
  },
  units: SI_CAUER,
  rows: BUK7Q6R0_CAUER,
});

for (const list of [buk.rows, buk.stages]) {
  list.forEach(Object.freeze);
  Object.freeze(list);
}
Object.freeze(buk.source);
export const BUILTIN_PACKAGE_MODELS = Object.freeze([Object.freeze(buk)]);
const BUILTIN_IDS = new Set(BUILTIN_PACKAGE_MODELS.map(({ id }) => id));

function normalizeList(raw) {
  if (!Array.isArray(raw) || raw.length > MAX_MODELS) {
    throw new Error(`模型库须为数组且最多包含 ${MAX_MODELS} 个模型`);
  }
  const seen = new Set();
  return Array.from(raw, (entry, index) => {
    try {
      const model = normalizePackageModel(entry);
      if (seen.has(model.id)) throw new Error(`模型 ID 重复 · ${model.id}`);
      seen.add(model.id);
      return model;
    } catch (error) {
      throw new Error(`模型 ${index + 1} · ${error.message}`);
    }
  });
}

function parseJson(input) {
  let raw;
  try {
    raw = JSON.parse(input);
  } catch (error) {
    throw new Error('热模型 JSON 格式无效', { cause: error });
  }
  if (Array.isArray(raw)) return normalizeList(raw);
  if (!isObject(raw)) throw new Error('热模型 JSON 须为模型对象、模型数组或版本化库');
  if (!['schema', 'version', 'models'].some((key) => Object.hasOwn(raw, key))) return normalizeList([raw]);
  if (raw.schema != null && raw.schema !== PACKAGE_LIBRARY_SCHEMA) throw new Error('热模型库文件类型不匹配');
  if (raw.version !== PACKAGE_LIBRARY_VERSION) throw new Error(`不支持的热模型库版本 · ${String(raw.version)}`);
  return normalizeList(raw.models);
}

function csvCell(cell) {
  const value = cell.trim();
  return value.startsWith('"') && value.endsWith('"') ? value.slice(1, -1).trim() : value;
}

function parseCsv(input, options) {
  const [header, ...data] = input.split(/\r\n|\r|\n/).filter((row) => row.trim());
  const canonical = header.split(',').map(csvCell).join(',').toLowerCase();
  let kind = 'foster';
  let units;
  if (canonical === CSV_FOSTER_TIME.toLowerCase()) {
    units = SI_FOSTER_TIME;
  } else if (canonical === CSV_FOSTER_CAPACITY.toLowerCase()) {
    units = SI_CAUER;
  } else if (canonical === CSV_CAPACITY.toLowerCase()) {
    kind = options.kind ?? 'cauer';
    units = SI_CAUER;
  } else {
    throw new Error(`CSV 首行须为 ${CSV_CAPACITY}、${CSV_FOSTER_TIME} 或 ${CSV_FOSTER_CAPACITY}`);
  }
  if (options.kind != null && options.kind !== kind) throw new Error('CSV 标题与所选热模型类型不一致');
  const rows = data.map((line, i) => {
    const cells = line.split(',').map(csvCell);
    if (cells.length !== 2 || !cells.every((cell) => CSV_DECIMAL.test(cell))) {
      throw new Error(`CSV 第 ${i + 1} 阶须为两个十进制数字`);
    }
    return cells.map(Number);
  });
  const name = options.name ?? '用户热模型';
  return normalizeList([{
    id: options.id ?? name,
    name,
    kind,
    units,
    rows,
    boundary: PACKAGE_CONTACT_BOUNDARY,
    contactLabel: options.contactLabel,
    source: options.source,
  }]);
}

/** Auto-detect JSON/CSV. CSV carries numerical rows and takes metadata from options. */
export function parsePackageLibrary(text, options = {}) {
  if (typeof text !== 'string' || !text.trim() || text.length > MAX_DOCUMENT_CHARS) {
    throw new Error('热模型文件为空或超出 256 Ki 字符');
  }
  const input = text.trim();
  const format = options.format ?? 'auto';
  if (format === 'json' || (format === 'auto' && /^[\[{]/.test(input))) return parseJson(input);
  if (format === 'csv' || format === 'auto') return parseCsv(input, options);
  throw new Error('热模型文件格式须为 JSON 或 CSV');
}

function portableModel({ id, name, kind, boundary, source, contactLabel, units, rows }) {
  return { id, name, kind, boundary, source, ...(contactLabel && { contactLabel }), units, rows };
}

/** Merge atomically. Identical reimports are idempotent and conflicts are explicit. */
export function mergePackageLibrary(currentUserModels, incoming) {
  const combined = new Map();
  for (const model of [...normalizeList(currentUserModels), ...normalizeList(incoming)]) {
    if (BUILTIN_IDS.has(model.id)) throw new Error(`内置模型 ID 已保留 · ${model.id}`);
    const existing = combined.get(model.id);
    if (existing && JSON.stringify(portableModel(existing)) !== JSON.stringify(portableModel(model))) {
      throw new Error(`模型 ID 已存在且内容不同 · ${model.id}`);
    }
    if (!existing) combined.set(model.id, model);
  }
  if (combined.size > MAX_MODELS) throw new Error(`模型库最多包含 ${MAX_MODELS} 个模型`);
  return [...combined.values()];
}

/** Export original coefficients and provenance. Derived stages are recomputed when imported. */
export function exportPackageLibrary(userModels) {
  const models = mergePackageLibrary([], userModels).map(portableModel);
  const output = JSON.stringify({ schema: PACKAGE_LIBRARY_SCHEMA, version: PACKAGE_LIBRARY_VERSION, models }, null, 2);
  if (output.length + 1 > MAX_DOCUMENT_CHARS) throw new Error('导出的热模型文件超出 256 Ki 字符');
  return output + '\n';
}

/** Export only a model's coefficients. Use JSON to retain provenance and model metadata. */
export function exportPackageModelCsv(raw) {
  const model = normalizePackageModel(raw);
  const header = model.units.tau ? CSV_FOSTER_TIME : model.kind === 'foster' ? CSV_FOSTER_CAPACITY : CSV_CAPACITY;
  return [header, ...model.rows.map((row) => row.join(',')), ''].join('\n');
}
