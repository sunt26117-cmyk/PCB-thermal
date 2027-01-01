// Count real cells in equal-area, overlapping windows in board coordinates.
// Keep the histogram independent of the camera, field raster and temperatures.
const maxBins = 320;
const maxRegions = 24;
const densityCache = new WeakMap();

const signedTwiceArea = (a,b,c) => (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]);

// Older local previews return geometry without the requested pitch. Estimate
// the coarse scale from a bounded sample of triangle and quad areas.
function geometryPitch({ xy, tri, quad, layer }, plane) {
  const count = tri.length+quad.length;
  const stride = Math.max(1, Math.ceil(count/1024));
  const sample = [];
  let totalArea = 0;
  for (let i = 0; i < count; i += stride) {
    const cell = i < tri.length ? tri[i] : quad[i-tri.length];
    if (layer && layer[cell[0]] !== plane) continue;
    const a = xy[cell[0]], b = xy[cell[1]], c = xy[cell[2]];
    const p = signedTwiceArea(a,b,c);
    const triangle = cell.length === 3;
    const area = Math.abs(triangle ? p : p+signedTwiceArea(a,c,xy[cell[3]]))/2;
    if (!(area > 0) || !Number.isFinite(area)) continue;
    totalArea += area;
    sample.push({ area, size: (triangle ? 2 : 1)*area });
  }
  sample.sort((a,b) => a.size-b.size);
  let remaining = .75*totalArea;
  for (const cell of sample) {
    remaining -= cell.area;
    if (remaining <= 0) return Math.sqrt(cell.size);
  }
  return 0;
}

function mixedBins(mesh, layer, locate, cells, nodes) {
  const { xy, tri, quad } = mesh;
  const layers = Number.isInteger(layer) ? mesh.layer : null;
  for (let i = 0; i < xy.length; i++) {
    if (!layers || layers[i] === layer) nodes[locate(xy[i][0], xy[i][1])]++;
  }
  for (const cell of tri) {
    if (layers && layers[cell[0]] !== layer) continue;
    const a = xy[cell[0]], b = xy[cell[1]], c = xy[cell[2]];
    if (!signedTwiceArea(a,b,c)) continue;
    cells[locate((a[0]+b[0]+c[0])/3, (a[1]+b[1]+c[1])/3)]++;
  }
  for (const cell of quad) {
    if (layers && layers[cell[0]] !== layer) continue;
    const a = xy[cell[0]], b = xy[cell[1]], c = xy[cell[2]], d = xy[cell[3]];
    // Split the quad along AC. Signed areas also handle a concave quad.
    const p = signedTwiceArea(a,b,c), q = signedTwiceArea(a,c,d);
    if (p+q === 0) continue;
    cells[locate((a[0]+c[0]+(b[0]*p+d[0]*q)/(p+q))/3,
      (a[1]+c[1]+(b[1]*p+d[1]*q)/(p+q))/3)]++;
  }
}

function treeBins(mesh, locate, cells) {
  const { leaves, pitch_mm: [dx, dy] } = mesh;
  for (let i = 0; i < leaves.length; i += 3) {
    const half = leaves[i+2]/2;
    cells[locate((leaves[i]+half)*dx, (leaves[i+1]+half)*dy)]++;
  }
}

function thresholds(counts) {
  const occupied = counts.filter(count => count > 0).sort();
  const quantile = q => occupied[Math.ceil(occupied.length*q)-1] ?? 0;
  return [quantile(.5), quantile(.99)];
}

// A dense seed marks the occupied bins that actually contributed to it. Join
// adjacent bins into outlines so overlapping windows don't leave a checkerboard.
function denseBins(cells, nodes, cols, rows, stride) {
  const windows = new Uint32Array(cells.length);
  const nodeWindows = nodes && new Uint32Array(nodes.length);
  const total = (bins, i) => bins[i]+bins[i+1]+bins[i+stride]+bins[i+stride+1];
  for (let row = 0; row <= rows; row++) {
    for (let col = 0; col <= cols; col++) {
      const i = col+row*stride;
      windows[i] = total(cells, i);
      if (nodes) nodeWindows[i] = total(nodes, i);
    }
  }
  const [median, upper] = thresholds(windows);
  const limit = Math.max(24, 3*median, upper);
  const nodeLimit = nodes ? Math.max(10, 2*thresholds(nodeWindows)[0]) : 0;
  const score = new Uint32Array(cells.length);
  for (let i = 0; i < windows.length; i++) {
    const count = windows[i];
    if (count < limit || (nodes && nodeWindows[i] < nodeLimit)) continue;
    for (const bin of [i,i+1,i+stride,i+stride+1]) {
      if (cells[bin]) score[bin] = Math.max(score[bin], count);
    }
  }
  return score;
}

function selectRegions(score, stride) {
  const groups = new Uint32Array(score.length);
  const queue = new Uint32Array(score.length);
  const regions = [];
  const offsets = [1, -1, stride, -stride];
  for (let bin = 0; bin < score.length; bin++) {
    if (!score[bin] || groups[bin]) continue;
    const id = regions.length+1;
    groups[bin] = id;
    queue[0] = bin;
    let size = 1, peak = 0;
    for (let head = 0; head < size; head++) {
      const next = queue[head];
      peak = Math.max(peak, score[next]);
      for (const offset of offsets) {
        const neighbor = next+offset;
        if (!score[neighbor] || groups[neighbor]) continue;
        groups[neighbor] = id;
        queue[size++] = neighbor;
      }
    }
    regions.push({ id, size, peak });
  }
  if (!regions.length) return null;
  regions.sort((a,b) => b.peak-a.peak || b.size-a.size);
  const selected = new Set(regions.slice(0, maxRegions).map(region => region.id));
  return groups.map(id => Number(selected.has(id)));
}

function traceOutlines(mask, stride, vertex) {
  // Each exterior side is directed with the occupied bin on its left. Trace
  // the exposed edges, preferring the left branch at a diagonal corner.
  const edges = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    if (!mask[i-stride]) edges[i] |= 1;
    if (!mask[i+1]) edges[i+1] |= 2;
    if (!mask[i+stride]) edges[i+stride+1] |= 4;
    if (!mask[i-1]) edges[i+stride] |= 8;
  }
  const step = [1, stride, -1, -stride];
  const outlines = [];
  for (let start = 0; start < edges.length; start++) {
    while (edges[start]) {
      const loop = [vertex(start)];
      let i = start, direction = Math.log2(edges[start] & -edges[start]);
      do {
        edges[i] ^= 1 << direction;
        i += step[direction];
        if (i === start) break;
        const left = (direction+1)%4;
        const next = edges[i] & (1 << left) ? left : edges[i] & (1 << direction) ? direction : (direction+3)%4;
        if (next !== direction) loop.push(vertex(i));
        direction = next;
      } while (true);
      outlines.push(loop);
    }
  }
  return outlines;
}

export function meshDensity(mesh, bounds, pitch, layer) {
  const [left, bottom, right, top] = bounds;
  const span = Math.max(right-left, top-bottom);
  if (!Number.isFinite(span) || !(right > left && top > bottom)) return null;
  const tree = Boolean(mesh.leaves);
  const requested = Number.isFinite(pitch) && pitch > 0 ? pitch : 0;
  if (tree && !requested) return null;
  if (tree ? mesh.leaves.length < 72 : mesh.tri.length+mesh.quad.length < 24) return null;
  const plane = !tree && mesh.layer ? layer : undefined;
  if (mesh.layer && !(Number.isInteger(plane) && plane >= 0 && plane < 12)) return null;
  const key = [...bounds, requested].join(',');
  let entries = densityCache.get(mesh);
  if (!entries) densityCache.set(mesh, entries = new Map());
  if (!entries.has(key)) {
    if (entries.size === 2) entries.delete(entries.keys().next().value);
    entries.set(key, new Map());
  }
  const planes = entries.get(key);
  if (planes.has(plane)) return planes.get(plane);

  const step = requested || geometryPitch(mesh, plane);
  const tile = Math.max((tree ? 3 : 1.5)*step, span/maxBins);
  const cols = Math.ceil((right-left)/tile), rows = Math.ceil((top-bottom)/tile);
  const stride = cols+2;
  const cells = new Uint32Array(stride*(rows+2));
  const nodes = tree ? null : new Uint32Array(cells.length);
  const bin = (value, origin, count) => Math.max(0, Math.min(count-1, Math.floor((value-origin)/tile)));
  const locate = (x,y) => bin(x,left,cols)+1 + (bin(y,bottom,rows)+1)*stride;
  if (tree) treeBins(mesh, locate, cells);
  else mixedBins(mesh, plane, locate, cells, nodes);
  const selected = selectRegions(denseBins(cells, nodes, cols, rows, stride), stride);
  const vertex = i => [Math.min(right, left+(i%stride-1)*tile),
    Math.min(top, bottom+(Math.floor(i/stride)-1)*tile)];
  const result = selected ? { outlines: traceOutlines(selected, stride, vertex) } : null;
  planes.set(plane, result);
  return result;
}

// The same two-tone outline is visible over copper, voltage or temperature.
// The caller has already applied its board transform and viewport clip.
export function paintMeshDensity(ctx, density, scale) {
  if (!density.path) {
    const path = new Path2D();
    for (const outline of density.outlines) {
      path.moveTo(...outline[0]);
      for (let i = 1; i < outline.length; i++) path.lineTo(...outline[i]);
      path.closePath();
    }
    density.path = path;
  }
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.fillStyle = 'rgba(209, 31, 137, .17)';
  ctx.fill(density.path);
  ctx.strokeStyle = '#fff5fd';
  ctx.lineWidth = 2.75/scale;
  ctx.stroke(density.path);
  ctx.strokeStyle = '#c4157d';
  ctx.lineWidth = 1.5/scale;
  ctx.stroke(density.path);
  ctx.restore();
}
