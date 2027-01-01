import { MATERIAL_PRESETS } from './physics-utils.js';

const positive = value => Number.isFinite(value) && value > 0;
const validDk = value => Number.isFinite(value) && value >= 1 && value <= 15;

const estimates = [
  [/rogers\s*4350|ro4350/i, 3.48], [/rogers\s*4003|ro4003/i, 3.38],
  [/ptfe/i, 2.1], [/polyimide|聚酰亚胺/i, 3.4], [/fr[- _]?4|高\s*tg/i, 4.2],
];
const materialEstimate = material => estimates.find(([pattern]) => pattern.test(material ?? ''))?.[1];

export function dielectricAdvice(project, gapIndex) {
  if (!project) return null;
  const stack = project.stackup;
  const dielectrics = stack?.dielectrics ?? project.dielectrics;
  const gaps = Array.isArray(dielectrics) ? dielectrics : [];
  const rows = Number.isInteger(gapIndex) && gaps[gapIndex] ? [gaps[gapIndex]] : gaps;
  if (rows.length) {
    const entries = rows.map(row => {
      const dk = row?.dk ?? row?.er;
      return validDk(dk) ? { dk, estimated: false } : { dk: materialEstimate(row?.material), estimated: true };
    });
    const value = entries[0].dk;
    if (!value || entries.some(entry => entry.dk !== value)) return null;
    const materials = new Set(rows.map(row => row?.material).filter(Boolean));
    return { value, estimated: entries.some(entry => entry.estimated), material: [...materials].join(' / ') || '叠层填写值' };
  }
  const name = stack?.material ?? project.material;
  const materialDk = (stack?.dk ?? stack?.er ?? project.dk ?? project.er);
  if (validDk(materialDk)) return { value: materialDk, estimated: false, material: name || '叠层填写值' };
  const preset = MATERIAL_PRESETS[name] ?? Object.values(MATERIAL_PRESETS).find(p =>
    ['kFr4', 'kZ', 'rho', 'cp'].every(key => p[key] === project[key]));
  const material = name || preset?.label;
  const value = materialEstimate(material);
  if (value) return { value, estimated: true, material };
  if (material) return null;
  return { value: 4.2, estimated: true, material: '通用 FR-4 假设' };
}

export function dielectricLabel(advice) {
  if (!advice) return '按所用介质及工作频段填写板厂 Dk。';
  return advice.material + ' · Dk ' + advice.value + (advice.estimated ? '（估算，缺板厂数据）' : '（叠层填写值）');
}

export function nearDistanceAdvice(project, board, layers = []) {
  const gaps = project?.gaps;
  if (!Array.isArray(gaps) || !gaps.length || gaps.length !== board?.layers?.length - 1) {
    return { value: 1.5, basis: '介厚待核实，使用通用搜索范围' };
  }
  const relevant = layers.length ? layers.flatMap(layer => [gaps[layer - 1], gaps[layer]]) : gaps;
  const spacings = relevant.filter(positive);
  if (!spacings.length) return { value: 1.5, basis: '介厚待核实，使用通用搜索范围' };
  const height = Math.max(...spacings);
  return { value: Math.min(50, Math.max(.1, Number((3 * height).toPrecision(3)))), basis: '按相邻最大介厚的 3 倍起搜' };
}

function bounds(points) {
  return points.reduce(([xmin, ymin, xmax, ymax], [x, y]) =>
    [Math.min(xmin, x), Math.min(ymin, y), Math.max(xmax, x), Math.max(ymax, y)],
  [Infinity, Infinity, -Infinity, -Infinity]);
}

function nearBounds(a, b, margin) {
  return a[0] <= b[2] + margin && a[1] <= b[3] + margin && b[0] <= a[2] + margin && b[1] <= a[3] + margin;
}

function contains([x, y], ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [a, b] = ring[i], [c, d] = ring[j];
    if ((b > y) !== (d > y) && x < (c - a) * (y - b) / (d - b) + a) inside = !inside;
  }
  return inside;
}

function edgeDistance([x, y], [a, b], [c, d]) {
  const length2 = (c - a) ** 2 + (d - b) ** 2;
  const t = length2 ? Math.max(0, Math.min(1, ((x - a) * (c - a) + (y - b) * (d - b)) / length2)) : 0;
  return Math.hypot(x - a - t * (c - a), y - b - t * (d - b));
}

function crosses(a, b, c, d) {
  const orient = ([x, y], [u, v], [p, q]) => (u - x) * (q - y) - (v - y) * (p - x);
  return orient(a, b, c) * orient(a, b, d) < 0 && orient(c, d, a) * orient(c, d, b) < 0;
}

function polygonsMeet(a, b) {
  if (contains(a[0], b) || contains(b[0], a)) return true;
  for (let i = 0, j = a.length - 1; i < a.length; j = i++) {
    for (let k = 0, l = b.length - 1; k < b.length; l = k++) {
      if (crosses(a[j], a[i], b[l], b[k]) || edgeDistance(a[i], b[l], b[k]) <= .012 ||
          edgeDistance(b[k], a[j], a[i]) <= .012) return true;
    }
  }
  return false;
}

// Missing reference projection comes from the existing polygon check. Nearby vias
// are candidates only when their verified copper contacts span more than one layer.
export function returnGeometryAdvice(coverage, board, reference, radius) {
  if (!(coverage.gap_mm2 > 1e-8)) return null;
  const layer = coverage.reference_layer;
  const gaps = (coverage.gap_rings ?? []).filter(ring => ring.length >= 3).map(ring => ({ ring, box: bounds(ring) }));
  const slots = (board?.slots ?? []).filter(slot => slot.rings.some(ring => ring.length >= 3 &&
    gaps.some(gap => nearBounds(gap.box, bounds(ring), .012) && polygonsMeet(gap.ring, ring))));
  const vias = [];
  for (const via of reference?.vias ?? []) {
    if (!Array.isArray(via.layers) || via.layers.length < 2 || !via.layers.includes(layer)) continue;
    const { x, y } = via;
    const xy = [x, y];
    let distance = Infinity;
    for (const gap of gaps) {
      if (!nearBounds(gap.box, [x, y, x, y], radius)) continue;
      if (contains(xy, gap.ring)) distance = 0;
      for (let i = 0, j = gap.ring.length - 1; i < gap.ring.length; j = i++) {
        distance = Math.min(distance, edgeDistance(xy, gap.ring[j], gap.ring[i]));
      }
    }
    if (distance <= radius) vias.push({ ...via, distance });
  }
  vias.sort((a, b) => a.distance - b.distance);
  return { slots, vias, geometry: Boolean(gaps.length), hasViaData: Array.isArray(reference?.vias),
    absent: coverage.covered_mm2 <= 1e-8, radius };
}
