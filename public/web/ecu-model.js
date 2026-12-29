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
      !Number.isFinite(ecu.rotation_deg) || [ecu.tilt_x_deg,ecu.tilt_y_deg].some(n => n!==undefined && !Number.isFinite(n)) ||
      [ecu.offset_mm,...ecu.parts.map(p => p.shift_mm === undefined ? [0,0,0] : p.shift_mm)].some(v =>
        !vector(v,3) || v.some(n => Math.abs(n)>1e7))) throw Error('请检查外壳旋转和平移量');
  if (ecu.enabled && normalAxis(rotationMatrix(ecu))<0) throw Error('热耦合需要等效盖板与 PCB 平行。取消勾选热耦合可仅保存装配。');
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

export const angles = ecu => [ecu.tilt_x_deg ?? 0, ecu.tilt_y_deg ?? 0, ecu.rotation_deg ?? 0];
export const midpoint = b => b.slice(0,3).map((v,i) => (v+b[i+3])/2);
const round = x => Number(x.toFixed(10));
const add = (a,b) => a.map((x,i) => x+b[i]);
const sub = (a,b) => a.map((x,i) => x-b[i]);
const mul = (r,v) => r.map(row => row.reduce((s,x,i) => s+x*v[i],0));
const inverse = r => r.map((_,i) => r.map(row => row[i]));

// CAD coordinates in mm. Local shifts follow the part when the assembly turns.
export function rotationMatrix(ecu) {
  const [x,y,z] = angles(ecu).map(v => (v%360)*Math.PI/180);
  const [a,b,c] = [x,y,z].map(Math.cos), [u,v,w] = [x,y,z].map(Math.sin);
  return [[c*b,c*v*u-w*a,c*v*a+w*u], [w*b,w*v*u+c*a,w*v*a-c*u], [-v,b*u,b*a]]
    .map(row => row.map(n => Math.abs(n)<1e-14 ? 0 : n));
}
export function placedPoint(ecu, part, xyz) {
  return add(mul(rotationMatrix(ecu), add(xyz,part?.shift_mm ?? [0,0,0])),ecu.offset_mm);
}
export function partTranslation(ecu,part) {
  return mul(rotationMatrix(ecu),part.shift_mm ?? [0,0,0]);
}
export function translate(ecu, part, delta) {
  if (part) part.shift_mm = add(part.shift_mm ?? [0,0,0],mul(inverse(rotationMatrix(ecu)),delta)).map(round);
  else ecu.offset_mm = add(ecu.offset_mm,delta).map(round);
}
export function setAngles(ecu, xyz) {
  if (!vector(xyz,3) || !vector(ecu.offset_mm,3)) throw Error('请检查外壳旋转和平移量');
  const center = midpoint(ecu.bounds);
  const before = placedPoint(ecu,null,center);
  [ecu.tilt_x_deg,ecu.tilt_y_deg,ecu.rotation_deg] = xyz;
  ecu.offset_mm = sub(before,mul(rotationMatrix(ecu),center)).map(round);
}
export function rotateEcu(ecu,degrees) {
  setAngles(ecu,[...angles(ecu).slice(0,2),degrees]);
}
// A half-turn in board coordinates (not a mirror of the part geometry).
export function flipEcu(ecu,axis) {
  const [x,y,z] = angles(ecu);
  setAngles(ecu,(axis === 'x' ? [x+180,-y,-z] : [x,y+180,-z]).map(v => v%360));
  for (const p of ecu.parts) {
    if (p.role === 'top') p.role = 'bottom';
    else if (p.role === 'bottom') p.role = 'top';
  }
}
export function centerEcu(ecu,project,axes='xyz') {
  const target = sub([project.w/2,project.h/2,0],mul(rotationMatrix(ecu),midpoint(ecu.bounds)));
  ecu.offset_mm = target.map((v,i) => axes.includes('xyz'[i]) ? round(v) : ecu.offset_mm[i]);
}
export const normalAxis = r => r[2].findIndex((v,i,row) => Math.abs(v)>0.999999999 &&
  row.every((x,j) => j===i || Math.abs(x)<=1e-9));

// Test all board corners in the cover's own basis. A rotated AABB can hide exposed corners.
export function plateClearances(ecu,project) {
  const r = rotationMatrix(ecu), n = normalAxis(r);
  if (n<0) return [];
  const inv = inverse(r), axes = [0,1,2].filter(i => i!==n);
  const corners = [0,project.w].flatMap(x => [0,project.h].map(y =>
    mul(inv,sub([x,y,0],ecu.offset_mm))));
  return ecu.parts.filter(p => ['top','bottom'].includes(p.role)).map(p => {
    const b = p.bounds, shift = p.shift_mm ?? [0,0,0];
    const margin = Math.min(...corners.flatMap(pt => axes.map(i =>
      Math.min(pt[i]-shift[i]-b[i],b[i+3]+shift[i]-pt[i]))));
    const center = placedPoint(ecu,p,midpoint(b))[2], height = b[n+3]-b[n];
    const gap = (p.role==='top' ? center : -center)+height/2-p.wall_mm-project.thick/2;
    return {role:p.role,gap,margin,valid:gap>=-1e-6 && margin>=-1e-5 && p.wall_mm<=height+1e-5};
  });
}

export function suggestCovers(parts,ecu={offset_mm:[0,0,0]}) {
  const r = rotationMatrix(ecu);
  const footprint = b => r[2].reduce((s,v,i) => {
    const j = (i+1)%3, k = (i+2)%3;
    return s+Math.abs(v)*(b[j+3]-b[j])*(b[k+3]-b[k]);
  },0);
  const [a,b] = [...parts].sort((a,b) => footprint(b.bounds)-footprint(a.bounds));
  if (!b) return;
  const z = p => placedPoint(ecu,p,midpoint(p.bounds))[2];
  const upper = z(a)>=z(b) ? a : b;
  for (const p of parts) {
    if (p===a || p===b) p.role = p===upper ? 'top' : 'bottom';
    else if (p.role!=='side') p.role = 'reference';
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
  return { ...ecu, offset_mm: [...ecu.offset_mm], parts: ecu.parts.map(p => p.shift_mm ? { ...p, shift_mm: [...p.shift_mm] } : { ...p }) };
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
