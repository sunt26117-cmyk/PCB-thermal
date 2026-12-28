import { validatePackagePaths } from './source-pads.js';

const PROJECT_KEYS = ['w', 'h', 'layers', 'cu', 'sources', 'probes', 'files'];

export function validateProjectFile(raw) {
  if (!raw || Array.isArray(raw) || typeof raw !== 'object' ||
      !PROJECT_KEYS.some((key) => Object.hasOwn(raw, key))) {
    throw Error('请选择 PCB Thermal 工程 JSON');
  }
  const major = Number(String(raw.version || '0').split('.')[0]);
  if (!Number.isInteger(major) || major < 0 || major > 1) throw Error('工程版本暂不支持');
  for (const key of ['w', 'h', 'thick']) {
    if (raw[key] != null && (!Number.isFinite(Number(raw[key])) || Number(raw[key]) <= 0)) {
      throw Error(`工程参数 ${key} 无效`);
    }
  }
  for (const [key, minLength] of [['sources', 7], ['probes', 6], ['pads', 6]]) {
    if (raw[key] == null) continue;
    if (!Array.isArray(raw[key]) || raw[key].some((row) =>
      !Array.isArray(row) || row.length < minLength ||
      (key !== 'pads' && typeof row[0] !== 'string') ||
      row.slice(key === 'pads' ? 0 : 1, minLength).some((v) => !Number.isFinite(v)))) {
      throw Error(`工程中的 ${key} 区域记录不完整`);
    }
  }
  if (raw.files != null && (!Array.isArray(raw.files) ||
      raw.files.some((file) => typeof file?.name !== 'string' || typeof file?.text !== 'string'))) {
    throw Error('工程中的 Gerber 文件记录无效');
  }
  validatePackagePaths(raw);
  return raw;
}

const RECOVERY_DB = 'pcb-thermal-recovery';

async function recoveryTransaction(mode, operation) {
  const db = await new Promise((resolve, reject) => {
    const req = indexedDB.open(RECOVERY_DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore('projects');
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction('projects', mode);
      const request = operation(tx.objectStore('projects'));
      tx.oncomplete = () => resolve(request.result);
      tx.onabort = tx.onerror = () => reject(tx.error || request.error);
    });
  } finally {
    db.close();
  }
}

export function saveRecovery(serialized) {
  return recoveryTransaction('readwrite', (store) =>
    store.put({ project: serialized, savedAt: new Date().toISOString() }, 'latest'));
}

export function readRecovery() {
  return recoveryTransaction('readonly', (store) => store.get('latest'));
}

export function largeThermalPad(comp) {
  if (!comp || comp.source === 'pad' || !Array.isArray(comp.pads)) return null;
  const pads = comp.pads.filter(
    (pad) =>
      Array.isArray(pad) &&
      pad.length === 4 &&
      pad.every(Number.isFinite) &&
      pad[2] > 0 &&
      pad[3] > 0
  );
  const area = (pad) => pad[2] * pad[3];
  pads.sort((a, b) => area(b) - area(a));
  if (pads.length < 2 || area(pads[0]) < 1.5 || area(pads[0]) < 1.8 * area(pads[1])) {
    return null;
  }
  const [x, y, w, h] = pads[0];
  if (
    Math.abs(x - comp.x) > comp.w / 2 + 0.6 ||
    Math.abs(y - comp.y) > comp.h / 2 + 0.6
  ) {
    return null;
  }
  return { x, y, w, h, area: Number(area(pads[0]).toFixed(2)) };
}

export function componentCategory(component) {
  if (!component) return 'other';
  if (component.source === 'pad') return 'pad';
  const ref = String(component.ref ?? '').toUpperCase();
  const label = String(component.label ?? '').toUpperCase();
  if (/\b(MOSFET|MOS|FET|IGBT)\b/.test(label) || /^Q\d/.test(ref)) return 'mos';
  if (/\b(SHUNT|RSH|[0-9.]+\s*MΩ)\b/.test(label) || /^(RSH|RS)\d*$/.test(ref)) return 'shunt';
  const padCount = Number(component.pad_count || component.pads?.length || 0);
  const hasThermalTab = Boolean(largeThermalPad(component));
  if (
    component.source === 'ic_cluster' ||
    /\b(QFN|DFN|LDO|REG|DRV|DRIVER|PMIC|BUCK|BOOST|DCDC|SOIC|ESOP|HSOP|TSSOP|SSOP|SOT-?223|TO-?263|TO-?252|DPAK|D2PAK|IC)\b/.test(label) ||
    (/^(U|IC|VR|REG|LDO|DRV|PMIC)\d/.test(ref) && (padCount >= 3 || hasThermalTab)) ||
    (padCount >= 3 && hasThermalTab)
  ) {
    return 'ic';
  }
  return 'other';
}

export function nextRegionName(rows, prefix) {
  const taken = new Set(rows.map((row) => row[0]));
  let number = 1;
  while (taken.has(prefix + number)) number++;
  return prefix + number;
}

export function fitRegion(x, y, width, height, boardWidth, boardHeight) {
  const a = Math.min(width, boardWidth);
  const c = Math.min(height, boardHeight);
  return {
    x: Math.min(boardWidth - a / 2, Math.max(a / 2, x)),
    y: Math.min(boardHeight - c / 2, Math.max(c / 2, y)),
    a, c,
  };
}
