export const roles = { top: '上盖', bottom: '底壳', side: '等效侧壁', reference: '参考件' };
export const materials = {
  '铝合金': { k: 150, rho: 2700, cp: 900 },
  '工程塑料': { k: 0.25, rho: 1200, cp: 1300 },
  '不锈钢': { k: 16, rho: 7900, cp: 500 },
  '铜': { k: 385, rho: 8960, cp: 385 },
};
const positive = n => Number.isFinite(n) && n > 0;
const vector = (a, n) => Array.isArray(a) && a.length === n && a.every(Number.isFinite);
const box = b => vector(b, 6) && b.slice(0, 3).every((x, i) => x < b[i + 3]);

function checkGeometry(ecu) {
  if (!box(ecu.bounds) || !Array.isArray(ecu.parts) || !ecu.parts.length ||
      typeof ecu.sha256 !== 'string' || !ecu.sha256 ||
      (ecu.warnings != null && !Array.isArray(ecu.warnings))) throw Error('STEP 装配数据不完整');
  const ids = new Set();
  for (const p of ecu.parts) {
    const v = p?.vertices, f = p?.indices;
    if (!box(p?.bounds) || typeof p.id !== 'string' || !p.id || ids.has(p.id) ||
        !positive(p.volume_mm3) || !positive(p.area_mm2) ||
        !Array.isArray(v) || v.length < 9 || v.length % 3 || !v.every(Number.isFinite) ||
        !Array.isArray(f) || f.length < 3 || f.length % 3 ||
        !f.every(i => Number.isInteger(i) && i >= 0 && i < v.length / 3)) {
      throw Error('ECU 实体或显示网格无效，请重新导入 STEP');
    }
    ids.add(p.id);
  }
}

export function validateEcu(ecu, checkMesh = true) {
  if (checkMesh) checkGeometry(ecu);
  if (typeof ecu.enabled !== 'boolean' || !vector(ecu.offset_mm, 3) ||
      ![0, 90, 180, 270].includes(ecu.rotation_deg)) throw Error('请检查外壳旋转和平移量');
  if (![ecu.air_cm3, ecu.inside, ecu.outside, ecu.pitch_mm].every(positive) ||
      ![ecu.seam_W_K, ecu.base_W_K].every(v => Number.isFinite(v) && v >= 0)) {
    throw Error('空气容积、换热系数和步长须为正数，热导须为非负数');
  }
  if (ecu.air_cm3 < 1e-6 || ecu.air_cm3 > 1e10) throw Error('净空气容积超出求解范围');
  if (ecu.pitch_mm < 0.25 || ecu.pitch_mm > 100) throw Error('壳网格步长范围为 0.25–100 mm');
  if ([ecu.inside, ecu.outside].some(n => n < 0.01 || n > 1e5) ||
      Math.max(ecu.seam_W_K, ecu.base_W_K) > 1e5) throw Error('换热系数范围为 0.01–100000，总热导为 0–100000');
  for (const p of ecu.parts) {
    if (p.wall_mm < 0.01 || p.wall_mm > 500 || p.k < 0.001 || p.k > 1e4 ||
        [p.rho, p.cp].some(n => n < 1 || n > 1e5)) throw Error(p.id + ' 壁厚须在 0.01–500，k 在 0.001–10000，ρ 和 cp 在 1–100000');
    if (!Object.hasOwn(roles, p.role) || ![p.wall_mm, p.k, p.rho, p.cp].every(positive)) {
      throw Error(p.id + ' 的角色、材料或壁厚无效');
    }
  }
  if (ecu.enabled && ['top', 'bottom'].some(role => ecu.parts.filter(p => p.role === role).length !== 1)) {
    throw Error('启用热耦合需要恰好一个上盖和一个底壳，其余实体选侧壁或参考件');
  }
}

function rotate(x, y, degrees) {
  return degrees === 90 ? [-y, x] : degrees === 180 ? [-x, -y] : degrees === 270 ? [y, -x] : [x, y];
}

// Solver transforms about the CAD origin. Compensate to keep the placed center fixed.
export function rotateEcu(ecu, degrees) {
  if (![0, 90, 180, 270].includes(degrees) || !vector(ecu.offset_mm, 3)) throw Error('请检查外壳旋转和平移量');
  const [x, y, , X, Y] = ecu.bounds;
  const center = angle => rotate((x + X) / 2, (y + Y) / 2, angle);
  const before = center(ecu.rotation_deg), after = center(degrees);
  for (let i = 0; i < 2; i++) ecu.offset_mm[i] = Number((ecu.offset_mm[i] + (before[i] - after[i])).toFixed(9));
  ecu.rotation_deg = degrees;
}

export function centerEcu(ecu, project, axes = 'xyz') {
  const [x, y, z, X, Y, Z] = ecu.bounds;
  const [cx, cy] = rotate((x + X) / 2, (y + Y) / 2, ecu.rotation_deg);
  const target = [project.w / 2 - cx, project.h / 2 - cy, -(z + Z) / 2];
  ecu.offset_mm = target.map((v, i) => axes.includes('xyz'[i]) ? Number(v.toFixed(6)) : ecu.offset_mm[i]);
}

// Match the equivalent flat-wall construction. This is not a CAD collision test.
export function plateClearances(ecu, project) {
  const [tx, ty, tz] = ecu.offset_mm;
  return ecu.parts.filter(p => ['top', 'bottom'].includes(p.role)).map(p => {
    const [x, y, z, X, Y, Z] = p.bounds;
    const [a,b] = rotate(x, y, ecu.rotation_deg);
    const [c,d] = rotate(X, Y, ecu.rotation_deg);
    const margin = Math.min(-tx - Math.min(a,c), -ty - Math.min(b,d),
      Math.max(a,c) + tx - project.w, Math.max(b,d) + ty - project.h);
    const gap = (p.role === 'top' ? Z + tz : -z - tz) - p.wall_mm - project.thick / 2;
    return { role: p.role, gap, margin, valid: gap >= -1e-6 && margin >= -1e-5 && p.wall_mm <= Z - z + 1e-5 };
  });
}

export function suggestCovers(parts) {
  // The two largest XY footprints are candidates only. Smaller fasteners and PCBA remain references.
  const footprint = b => (b[3] - b[0]) * (b[4] - b[1]);
  const [a, b] = [...parts].sort((a, b) => footprint(b.bounds) - footprint(a.bounds));
  if (!b) return;
  const upper = a.bounds[2] + a.bounds[5] >= b.bounds[2] + b.bounds[5] ? a : b;
  for (const p of parts) {
    if (p === a || p === b) p.role = p === upper ? 'top' : 'bottom';
    else if (p.role !== 'side') p.role = 'reference';
  }
}

export function createEcu(data, filename, project) {
  checkGeometry(data);
  const [x, y, z, X, Y, Z] = data.bounds;
  const parts = data.parts.map(p => ({
    ...p, role: 'reference', ...materials['铝合金'],
    wall_mm: Math.max(0.01, Number((2 * p.volume_mm3 / p.area_mm2).toFixed(3))),
  }));
  suggestCovers(parts);
  const gross = (X - x) * (Y - y) * (Z - z);
  const net = gross - parts.reduce((sum, p) => sum + p.volume_mm3, 0) - project.w * project.h * project.thick;
  const ecu = {
    ...data, parts, filename, enabled: parts.length >= 2, rotation_deg: 0,
    inside: 6, outside: 10, air_cm3: Math.max(0.001, Number((net / 1000).toFixed(3))),
    pitch_mm: 5, seam_W_K: 0, base_W_K: 0,
  };
  centerEcu(ecu, project);
  return ecu;
}

export function copyEcu(ecu) {
  // Mesh arrays are immutable and can be shared by the editor and project.
  return { ...ecu, offset_mm: [...ecu.offset_mm], parts: ecu.parts.map(p => ({ ...p })) };
}

export function ecuSummary(ecu) {
  return { ...ecu, parts: ecu.parts.map(({ vertices, indices, ...p }) => p) };
}

export function ecuBoundary(project, fallback) {
  return project.ecu?.enabled ? { ecu: project.ecu, environment: { mode: 'ecu' } } : { environment: fallback };
}

export function useEcuSettings(project) {
  if (!project.ecu?.enabled) return;
  project.environment.mode = 'bare';
  project.submodel.enabled = false;
  project.mode = 'load';
  project.focus = 0;
  if (!['steady','pulse'].includes(project.runMode)) project.runMode = 'steady';
}

export function makeTim(project, layer, x, y, w, h, t, k) {
  if (![w, h, t, k].every(positive) || !Number.isFinite(1000 * k / t)) throw Error('TIM 长宽、厚度和导热率须为正数');
  const pad = [layer, x, y, w, h, 1000 * k / t];
  checkTim(project, [pad]);
  return pad;
}

export function checkTim(project, pads) {
  const seen = [];
  for (const [layer, x, y, w, h, coef] of [...pads, ...(project.heatsinkBlocks || []).flatMap(b => b.pads || [])]) {
    if (![1, project.layers].includes(layer) || ![w, h, coef].every(positive) ||
        ![x, y].every(Number.isFinite) || x - w/2 < -1e-6 || x + w/2 > project.w + 1e-6 ||
        y - h/2 < -1e-6 || y + h/2 > project.h + 1e-6) {
      throw Error('请核对 TIM，接触须位于板框内的外层，尺寸和等效换热系数均须为正数');
    }
    if (seen.some(([l,u,v,a,b]) => layer === l && Math.abs(x-u) < (w+a)/2 - 1e-7 && Math.abs(y-v) < (h+b)/2 - 1e-7)) {
      throw Error('同侧 TIM 或散热块接触区域重叠，请删除重复接触');
    }
    seen.push([layer, x, y, w, h]);
  }
}
