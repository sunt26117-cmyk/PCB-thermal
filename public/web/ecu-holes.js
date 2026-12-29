// Coordinates and diameters in mm. All comparisons use physical board XY,
// independent of the preview camera and of the PCB bounding-box centre.
const COINCIDENT = 0.03;
const RESIDUAL = 0.2;
const MAX_CANDIDATES = 512;
const finiteXY = p => Number.isFinite(p?.x) && Number.isFinite(p?.y);
const vector = a => Array.isArray(a) && a.length === 3 && a.every(Number.isFinite);
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const reject = reason => ({ ok: false, reason });

function inBoard(x, y, board, project) {
  if (x < 0 || y < 0 || x > (board?.w ?? project?.w) || y > (board?.h ?? project?.h)) return false;
  const ring = board?.outline;
  if (!Array.isArray(ring) || ring.length < 3) return true;
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [x1, y1] = ring[i], [x2, y2] = ring[j];
    if ((y1 > y) !== (y2 > y) && x < x1 + (x2-x1) * (y-y1) / (y2-y1)) inside = !inside;
  }
  return inside;
}

export function pcbHoles(board, project) {
  const holes = [];
  // Preview drills are already relative to the board origin, including NPTH.
  for (const [kind, rows, min] of [['NPTH', board?.non_plated, 1.2], ['PTH', board?.vias ?? project?.vias, 1.8]]) {
    if (!Array.isArray(rows)) continue;
    for (const row of rows) {
      const [x, y, d] = Array.isArray(row) ? row : [row?.x_mm, row?.y_mm, row?.diameter_mm];
      if (![x, y, d].every(Number.isFinite) || d < min || !inBoard(x, y, board, project)) continue;
      if (holes.some(p => distance(p, { x, y }) < COINCIDENT)) continue;
      holes.push({ x, y, d, kind });
      if (holes.length > MAX_CANDIDATES) return holes; // retain overflow for matchHoles
    }
  }
  return holes;
}

export function stepHoles(parts, toBoard) {
  const holes = [];
  for (const part of parts) {
    if (!Array.isArray(part.holes)) continue; // projects imported before hole extraction
    for (const hole of part.holes) {
      const { center, axis, diameter_mm: d } = hole || {};
      if (!vector(center) || !vector(axis) || !Number.isFinite(d) || d < 1) continue;
      const p = toBoard(part, center);
      const q = toBoard(part, center.map((v,i) => v + axis[i]));
      if (!vector(p) || !vector(q) || Math.hypot(q[0]-p[0], q[1]-p[1]) > 1e-5 ||
          Math.abs(q[2]-p[2]) < 0.99999) continue;
      const [x, y, z] = p;
      const candidate = { x, y, z, d, kind: 'STEP', partId: part.id };
      // A counterbore, a through hole and matching lid may share one axis.
      const existing = holes.findIndex(h => distance(h, candidate) < COINCIDENT);
      if (existing < 0) holes.push(candidate);
      else if (d < holes[existing].d) holes[existing] = candidate;
      if (holes.length > MAX_CANDIDATES) return holes;
    }
  }
  return holes;
}

// Least-squares translation only. One explicitly picked pair fixes XY.
export function fitHoles(pairs) {
  if (!pairs?.length || pairs.some(p => !finiteXY(p?.pcb) || !finiteXY(p?.step))) {
    return reject('请选择对应的 PCB 与外壳孔位。');
  }
  let dx = 0, dy = 0;
  for (const [i, { pcb, step }] of pairs.entries()) {
    if (pairs.some((p, j) => j < i && (distance(p.pcb, pcb) < COINCIDENT || distance(p.step, step) < COINCIDENT))) {
      return reject('同一孔位不能重复匹配，请逐一选择对应孔。');
    }
    dx += pcb.x - step.x;
    dy += pcb.y - step.y;
  }
  dx /= pairs.length;
  dy /= pairs.length;
  const result = pairs.map(({ pcb, step }) => ({
    pcb, step, error: Math.hypot(pcb.x - step.x - dx, pcb.y - step.y - dy),
  }));
  const maxError = Math.max(...result.map(p => p.error));
  if (!Number.isFinite(maxError) || maxError > RESIDUAL + 1e-9) {
    return reject('对应孔的最大偏差超过 0.2 mm，请检查旋转方向和孔距。');
  }
  return { ok: true, dx, dy, pairs: result, maxError };
}

export function matchHoles(pcb, step) {
  if (pcb.length < 2 || step.length < 2) return reject('自动匹配至少需要两对安装孔，可手动选择对应孔。');
  if (pcb.length > MAX_CANDIDATES || step.length > MAX_CANDIDATES || pcb.length * step.length > 16384) {
    return reject('候选孔过多，请缩小零件范围或手动选孔。');
  }
  // Each possible pairing votes for a translation. All votes in a valid
  // solution lie within twice the residual tolerance of one another.
  const span = 2 * RESIDUAL + 1e-9;
  const grid = new Map();
  for (const a of pcb) for (const b of step) {
    // Allow clearance versus tapped bores, but reject grossly different sizes.
    if (Math.max(a.d, b.d) > 1.65 * Math.min(a.d, b.d)) continue;
    const x = a.x - b.x, y = a.y - b.y;
    if (!Number.isSafeInteger(Math.floor(x/span)) || !Number.isSafeInteger(Math.floor(y/span))) {
      return reject('孔位坐标无效或超出范围。');
    }
    const key = Math.floor(x/span) + ',' + Math.floor(y/span);
    if (!grid.has(key)) grid.set(key, []);
    const bucket = grid.get(key);
    if (bucket.length >= Math.min(pcb.length, step.length)) {
      return reject('孔位过近，无法逐一匹配，请手动选择。');
    }
    bucket.push({ x, y, pcb: a, step: b });
  }

  let best, ambiguous = false;
  for (const bucket of grid.values()) for (const seed of bucket) {
    const i = Math.floor(seed.x/span), j = Math.floor(seed.y/span);
    const group = [];
    for (let u = -1; u <= 1; u++) for (let v = -1; v <= 1; v++) {
      const near = grid.get((i+u) + ',' + (j+v));
      if (near) for (const vote of near) if (distance(seed, vote) <= span) group.push(vote);
    }
    if (group.length < (best?.pairs.length ?? 2)) continue;
    const fit = fitHoles(group);
    if (!fit.ok) continue;
    if (!best || group.length > best.pairs.length) {
      best = fit;
      ambiguous = false;
    } else if (Math.hypot(best.dx - fit.dx, best.dy - fit.dy) > 1e-6) {
      // Never break a symmetry by proximity to the current pose or board centre.
      ambiguous = true;
    }
  }
  if (ambiguous) return reject('存在多组同样匹配的孔位，请手动选择对应孔。');
  return best || reject('未找到孔距和方向一致的两对安装孔，请检查旋转方向或手动选择。');
}
