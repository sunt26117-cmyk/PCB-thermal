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

export function componentCategory(component) {
  if (component.source === 'pad') return 'pad';
  const ref = String(component.ref ?? '').toUpperCase();
  const label = String(component.label ?? '').toUpperCase();
  if (/\b(MOSFET|MOS|FET)\b/.test(label) || /^Q\d/.test(ref)) return 'mos';
  if (/\b(SHUNT|RSH|[0-9.]+\s*MΩ)\b/.test(label) || /^(RSH|RS)\d*$/.test(ref)) return 'shunt';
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
