// Shared thermal XY cells and per-layer electric cells, independent of display rasters.
const MAX_LEAVES = 1_000_000;
const BASE = 65536;
const decoded = new WeakMap();

// Interleave coordinates into a Morton index. An aligned dyadic square occupies
// one contiguous interval, so a single sorted pass rejects duplicates/overlaps
// without allocating an entire (potentially 65535 x 65535) reference grid.
function spread16(x) {
  x = (x | (x << 8)) & 0x00ff00ff;
  x = (x | (x << 4)) & 0x0f0f0f0f;
  x = (x | (x << 2)) & 0x33333333;
  return (x | (x << 1)) & 0x55555555;
}

function dimension(length, pitch) {
  if (!Number.isFinite(length) || length <= 0 || !Number.isFinite(pitch) || pitch <= 0) return 0;
  const cells = length / pitch;
  const n = Math.round(cells);
  return n > 0 && n < BASE && Math.abs(cells - n) < 1e-6 ? n : 0;
}

function unpack(data, count, dx, dy, nx, ny) {
  const bytes = atob(data);
  if (bytes.length !== count * 6) return null;
  const leaves = new Uint16Array(count * 3);
  const order = new Float64Array(count);
  for (let i = 0; i < leaves.length; i++) {
    leaves[i] = bytes.charCodeAt(2 * i) | (bytes.charCodeAt(2 * i + 1) << 8);
  }
  for (let i = 0; i < count; i++) {
    const x = leaves[3 * i], y = leaves[3 * i + 1], s = leaves[3 * i + 2];
    if (!s || (s & (s - 1)) || x % s || y % s || x + s > nx || y + s > ny) return null;
    order[i] = (spread16(x) + 2 * spread16(y)) * 16 + Math.log2(s);
  }
  let end = 0;
  for (const code of order.sort()) {
    const start = Math.floor(code / 16);
    if (start < end) return null;
    end = start + 4 ** (code % 16);
  }
  return { count, pitch_mm: [dx, dy], leaves };
}

// Full-board fallback supplies actual cell counts, not quadtree leaves.
// Build one segment per grid line without expanding nx*ny dummy cells.
export function preparedMeshOverlay(payload, previous = null) {
  // A missing layer map must not project all the DC conductors onto every foil.
  if (payload?.physics === 'dc' && (payload.mesh !== 'mixed' ||
      payload.overlay?.encoding !== 'mixed_xy' || !Array.isArray(payload.overlay.geometry?.layer))) return null;
  if (payload?.mesh === 'quadtree' || payload?.mesh === 'mixed') return payload.overlay ?? null;
  if (!['board', 'full_fine'].includes(payload?.mesh) || !Array.isArray(payload.grid_shape)
      || payload.grid_shape.length !== 2) return null;
  const [nx, ny] = payload.grid_shape;
  // A regular grid allocates nx + ny lines, not one record per cell.
  if (![nx, ny].every(n => Number.isInteger(n) && n > 0 && n < BASE)) return null;
  if (previous?.encoding === 'regular_xy' && previous.nx === nx && previous.ny === ny) return previous;
  return { encoding: 'regular_xy', nx, ny, count: nx * ny };
}

function mixedOverlay(geometry, pitch, previous) {
  if (!geometry) return null;
  if (previous?.geometry === geometry && previous.pitch === pitch) return previous;
  return { encoding: 'mixed_xy', geometry, pitch,
    count: (geometry.tri?.length ?? 0) + (geometry.quad?.length ?? 0) };
}

// Only use geometry belonging to the current calculation. In particular the
// output raster of a quadtree solve cannot stand in for its actual XY leaves.
export function selectThermalMesh(state, probe) {
  const { result, project, electricalRuntime: rt, board, thermalMeshOverlay: previous } = state;
  const action = project.electrical?.enabled && project.electrical.action;
  if (action === 'dc' || action === 'ampacity') {
    // Standalone jobs deliberately leave the previous thermal result intact.
    // Only the current job's own board geometry can supply the overlay here.
    const current = rt?.action === action && !rt.stale && !rt.meshView?.stale;
    const view = current ? rt.meshView?.data : null;
    const meta = current ? rt.data?.mixed_mesh ?? view?.mixed_mesh : null;
    if (meta?.active && view?.mixed_mesh?.active !== false) {
      const auto = view?.auto_hybrid;
      const window = auto?.windows?.[0];
      const onBoard = auto?.active !== false && (window?.scope ?? auto?.scope) === 'board';
      const dc = action === 'dc';
      const geometry = dc ? window?.electric : window?.thermal;
      const raw = onBoard && (!dc || Array.isArray(geometry?.layer))
        ? mixedOverlay(geometry, meta.pitch_mm, previous) : null;
      return { raw, label: dc ? '冷态直流 · 电网格各层合计' : '载流反推 · 整板混合热网格',
        reason: '本次未返回整板混合网格，请启用场输出后重新求解。' };
    }
    if (action === 'dc') return { raw: null, reason: meta?.reason ||
      '暂无冷态直流混合电网格，请启用智能加密和整板混合网格主求解后重新求解。' };
  }
  const data = result.stale ? null : result.data;
  if (data?.mixed_mesh?.active && (!project.electrical?.enabled ||
      (project.electrical.action === 'coupled' && !rt?.stale && rt?.action === 'coupled'))) {
    const geometry = data.auto_hybrid?.windows?.[0]?.thermal;
    const raw = mixedOverlay(geometry, data.mixed_mesh.pitch_mm, previous);
    return { raw, label: '正式求解 · 整板混合网格', reason: '缺少整板混合网格，请重新仿真。' };
  }
  if (!project.electrical?.enabled) {
    const grid = data || (board?.grid_cell_mm === project.cell ? board : null);
    const raw = preparedMeshOverlay({ mesh: 'board', grid_shape: [grid?.nx, grid?.ny] }, previous);
    return { raw, label: data ? '正式求解 · 整板基础网格' : '整板基础网格预览',
      reason: '当前没有可用的整板网格，请检查板框与网格设置并刷新预览。' };
  }
  const coupled = action !== 'ampacity' && rt.action === 'coupled' && !result.stale;
  const solved = !rt.stale && (coupled || rt.action === 'ampacity') ? rt.data : null;
  const source = solved ? {
    mesh: solved.thermal_mesh, overlay: solved.adaptive_mesh?.overlay,
    // Older coupled results already include the actual regular dimensions.
    grid_shape: solved.grid_shape ?? (coupled ? [data?.nx, data?.ny] : null),
  } : probe;
  const raw = preparedMeshOverlay(source, previous);
  const label = solved ? '正式求解' : '电热初算';
  const reason = !source ? '' : source.mesh === 'quadtree'
    ? '未收到四叉树网格线，可能超出显示或内存上限。请增大网格步长后重新初算。'
    : '未收到规则网格尺寸，请重新初算或运行仿真。';
  return { raw, label, reason };
}

function regularLines(count, length) {
  const runs = new Float64Array(count + 1);
  for (let i = 0; i <= count; i++) runs[i] = i * BASE * BASE + length;
  return runs;
}

// Each limit applies to the complete overlay, including all driven DC layers.
export function mixedOverlayTooLarge(overlay) {
  if (overlay?.encoding !== 'mixed_xy') return false;
  const { xy, tri, quad } = overlay.geometry ?? {};
  return overlay.count > MAX_LEAVES || xy?.length > MAX_LEAVES ||
    (tri?.length ?? 0) + (quad?.length ?? 0) > MAX_LEAVES;
}

export function decodeThermalMesh(overlay, w, h) {
  if (overlay?.encoding === 'mixed_xy') {
    const cached = decoded.get(overlay);
    if (cached?.w === w && cached?.h === h) return cached.mesh;
    const { count, pitch, geometry } = overlay;
    const { xy, quad, tri, layer } = geometry || {};
    if (![xy, quad, tri].every(Array.isArray) || !xy.length || mixedOverlayTooLarge(overlay) ||
        !count || count !== quad.length + tri.length ||
        ![pitch, w, h].every(x => Number.isFinite(x) && x > 0)) return null;
    if (layer !== undefined && (!Array.isArray(layer) || layer.length !== xy.length ||
        !layer.every(k => Number.isInteger(k) && k >= 0 && k < 12))) return null;
    for (const point of xy) {
      if (!Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)
          || Math.min(...point) < -1e-5 || point[0] > w+1e-5 || point[1] > h+1e-5) return null;
    }
    for (const [cells, n] of [[tri,3], [quad,4]]) {
      if (!cells.every(c => Array.isArray(c) && c.length === n &&
            c.every(i => Number.isInteger(i) && i >= 0 && i < xy.length &&
              (!layer || layer[i] === layer[c[0]])))) return null;
    }
    const mesh = { count, pitch_mm: [pitch, pitch], geometry };
    decoded.set(overlay, { mesh, w, h });
    return mesh;
  }
  if (overlay?.encoding === 'regular_xy') {
    const { nx, ny, count } = overlay;
    if (![nx, ny].every(n => Number.isInteger(n) && n > 0 && n < BASE)
        || count !== nx * ny || ![w, h].every(x => Number.isFinite(x) && x > 0)) return null;
    const prior = decoded.get(overlay);
    if (prior && prior.nx === nx && prior.ny === ny && prior.w === w && prior.h === h) return prior.mesh;
    const mesh = { count, pitch_mm: [w / nx, h / ny], vertical: regularLines(nx, ny), horizontal: regularLines(ny, nx) };
    decoded.set(overlay, { nx, ny, w, h, mesh });
    return mesh;
  }
  if (overlay?.encoding !== 'u16le_xy_size' || !Array.isArray(overlay.pitch_mm) ||
      overlay.pitch_mm.length !== 2) return null;
  const { count, data, pitch_mm: [dx, dy] } = overlay;
  // Six bytes per record produce exactly eight base64 characters, no padding.
  if (!Number.isInteger(count) || count < 1 || count > MAX_LEAVES ||
      typeof data !== 'string' || data.length !== count * 8) return null;
  const nx = dimension(w, dx), ny = dimension(h, dy);
  if (!nx || !ny || count > nx * ny) return null;
  const cached = decoded.get(overlay);
  if (cached && cached.data === data && cached.dx === dx && cached.dy === dy &&
      cached.nx === nx && cached.ny === ny) return cached.mesh;
  let mesh = null;
  try {
    mesh = unpack(data, count, dx, dy, nx, ny);
  } catch {
    // Reject malformed project snapshots rather than breaking the board view.
  }
  decoded.set(overlay, { data, dx, dy, nx, ny, mesh });
  return mesh;
}

// A solve can publish a replacement mesh. Reads are one-shot, and a delayed
// reply from an earlier version must never enable or dismiss the new prompt.
export function createMeshReview(jobId, bridge, valid, changed) {
  let latest = null;
  const seen = new Set();
  const current = version => version && latest === version && valid();
  async function update(progress) {
    const id = progress?.mesh_id;
    if (!valid() || !id || progress.job_id !== jobId) return;
    if (id === latest?.id) {
      if (latest.paused && progress.mesh_paused === false) {
        latest.paused = false;
        changed(latest);
      }
      return;
    }
    if (seen.has(id)) return;
    seen.add(id);
    const version = latest = { id, paused: progress.mesh_paused === true,
      reading: progress.mesh_ready === true, payload: null, resuming: false, error: '' };
    changed(version);
    if (!version.reading) return;
    try {
      const response = await bridge.readDesktopMesh(jobId, id, AbortSignal.timeout(6000));
      if (!current(version)) return;
      if (response.job_id === jobId && response.mesh_id === id) {
        version.payload = response.payload;
        if (response.paused === false) version.paused = false;
      }
    } catch {
      // The optional preview may be gone. The same job can still be resumed.
    }
    if (!current(version)) return;
    version.reading = false;
    changed(version);
  }
  async function resume() {
    const version = latest;
    if (!current(version) || !version.paused || version.resuming || version.reading || version.expired) return;
    version.resuming = true;
    version.error = '';
    changed(version);
    try {
      const result = await bridge.resumeDesktopMesh(jobId, version.id, AbortSignal.timeout(6000));
      if (!current(version)) return;
      if (result?.resumed !== true) throw Error();
      version.paused = false;
    } catch (err) {
      if (!current(version)) return;
      version.expired = err?.status === 409;
      version.error = version.expired ? '该网格已过期，正在核对任务状态。' : '未收到继续确认，请重试或停止。';
    }
    version.resuming = false;
    changed(version);
  }
  return { update, resume };
}

// A 48-bit integer packs (fixed coordinate, start, end) along one axis.
// Merge coincident and contiguous edges, including the halves at a 2:1 join.
// No new segments are introduced across missing cells or holes.
function edgeRuns(leaves, axis) {
  const runs = new Float64Array(leaves.length / 3 * 2);
  let used = 0;
  for (let i = 0; i < leaves.length; i += 3) {
    const at = leaves[i + axis], lo = leaves[i + 1 - axis], size = leaves[i + 2];
    const edge = (at * BASE + lo) * BASE + lo + size;
    runs[used++] = edge;
    runs[used++] = edge + size * BASE * BASE;
  }
  runs.sort();
  used = 0;
  for (const edge of runs) {
    const prev = runs[used - 1];
    if (used && Math.floor(edge / (BASE * BASE)) === Math.floor(prev / (BASE * BASE)) &&
        Math.floor(edge / BASE) % BASE <= prev % BASE) {
      runs[used - 1] = prev + Math.max(0, edge % BASE - prev % BASE);
    } else {
      runs[used++] = edge;
    }
  }
  // Dense boards collapse to relatively few runs. Release the sort buffer
  // when retaining it would more than double the footprint of the cache.
  return used * 2 < runs.length ? runs.slice(0, used) : runs.subarray(0, used);
}

function appendVisible(path, runs, vertical, origin, step, extent) {
  const axis = vertical ? 0 : 1, tangent = 1 - axis;
  // Y runs from the board bottom towards the top of the viewport.
  const lo = origin.map((v, i) => ((i ? extent[i] + 1 : -1) - v) / step[i]);
  const hi = origin.map((v, i) => ((i ? -1 : extent[i] + 1) - v) / step[i]);
  let left = 0, right = runs.length;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (Math.floor(runs[mid] / (BASE * BASE)) < lo[axis]) left = mid + 1;
    else right = mid;
  }
  for (let i = left; i < runs.length; i++) {
    const edge = runs[i], fixed = Math.floor(edge / (BASE * BASE));
    if (fixed > hi[axis]) break;
    const start = Math.max(lo[tangent], Math.floor(edge / BASE) % BASE);
    const end = Math.min(hi[tangent], edge % BASE);
    if (end <= start) continue;
    const pos = origin[axis] + fixed * step[axis];
    const a = origin[tangent] + start * step[tangent];
    const b = origin[tangent] + end * step[tangent];
    if (vertical) {
      path.moveTo(pos, a);
      path.lineTo(pos, b);
    } else {
      path.moveTo(a, pos);
      path.lineTo(b, pos);
    }
  }
}

// Keep one copy of each cell in board coordinates. Bucket by the first vertex
// but cull by the bounds of ALL vertices, including long cells crossing a tile.
function boardPaths(mesh, w, h) {
  const { xy, tri, quad, layer } = mesh.geometry;
  const n = mesh.count > 8192 ? 16 : 1;
  const paths = [];
  for (const cells of [tri, quad]) {
    for (const cell of cells) {
      const k = cell[0], [x, y] = xy[k];
      const i = Math.min(n-1, Math.max(0, Math.floor(n*x/w)));
      const j = Math.min(n-1, Math.max(0, Math.floor(n*y/h)));
      const plane = paths[layer ? layer[k] : 0] ??= [];
      const box = plane[i + j*n] ??= { path:new Path2D(), x0:x, y0:y, x1:x, y1:y };
      for (let p=0; p<cell.length; p++) {
        const [u, v] = xy[cell[p]];
        box.x0 = Math.min(box.x0, u); box.x1 = Math.max(box.x1, u);
        box.y0 = Math.min(box.y0, v); box.y1 = Math.max(box.y1, v);
        if (p) box.path.lineTo(u, v);
        else box.path.moveTo(u, v);
      }
      box.path.closePath();
    }
  }
  return paths;
}

function visiblePath(mesh, view, activeLayer) {
  const { ox, oy, scale, h, cssW, cssH } = view;
  const plane = mesh.geometry?.layer ? activeLayer : 0;
  const last = mesh.viewport;
  if (last && last.ox === ox && last.oy === oy && last.scale === scale &&
      last.cssW === cssW && last.cssH === cssH && last.h === h && last.plane === plane) return last.path;
  const path = new Path2D();
  const origin = [ox, oy + h * scale];
  if (mesh.geometry) {
    mesh.boardPaths ??= boardPaths(mesh, view.w, h);
    if (!mesh.boardPaths[plane]) return null;
    const transform = { a: scale, d: -scale, e: origin[0], f: origin[1] };
    for (const box of mesh.boardPaths[plane]) {
      if (!box || ox + box.x1*scale < -1 || ox + box.x0*scale > cssW+1 ||
          origin[1] - box.y0*scale < -1 || origin[1] - box.y1*scale > cssH+1) continue;
      path.addPath(box.path, transform);
    }
    mesh.viewport = { ox, oy, scale, h, cssW, cssH, plane, path };
    return path;
  }
  const step = [mesh.pitch_mm[0] * scale, -mesh.pitch_mm[1] * scale];
  mesh.vertical ??= edgeRuns(mesh.leaves, 0);
  mesh.horizontal ??= edgeRuns(mesh.leaves, 1);
  appendVisible(path, mesh.vertical, true, origin, step, [cssW, cssH]);
  appendVisible(path, mesh.horizontal, false, origin, step, [cssW, cssH]);
  mesh.viewport = { ox, oy, scale, h, cssW, cssH, plane, path };
  return path;
}

export function drawThermalMesh(ctx, state, view) {
  // The app supplies either the current preview or current solved overlay.
  // Never fall back to a previous result, even if its dimensions still match.
  if (state?.showThermalMesh !== true || !state.thermalMeshOverlay) return;
  const { w, h, scale, ox, oy, cssW, cssH } = view;
  if (![ox, oy, scale, cssW, cssH, w * scale, h * scale].every(Number.isFinite) ||
      scale <= 0 || cssW <= 0 || cssH <= 0 || ox > cssW || oy > cssH ||
      ox + w * scale < 0 || oy + h * scale < 0) return;
  const mesh = decodeThermalMesh(state.thermalMeshOverlay, w, h);
  if (!mesh) return;
  const path = visiblePath(mesh, view, state.view?.activeLayer ?? 0);
  if (!path) return;
  const detail = Math.min(1, Math.min(...mesh.pitch_mm) * scale / 4);
  ctx.save();
  if (mesh.geometry) {
    // Subpixel grids should not hide the board. Zoom restores full contrast.
    ctx.globalAlpha *= Math.max(.25, Math.min(1, detail*2));
    ctx.lineJoin = 'bevel';
  }
  // Thin two-tone strokes remain readable over both dark copper and hot fields.
  ctx.strokeStyle = `rgba(3, 19, 36, ${.16 + .36 * detail})`;
  ctx.lineWidth = .8 + .75 * detail;
  ctx.stroke(path);
  ctx.strokeStyle = `rgba(209, 246, 255, ${.2 + .55 * detail})`;
  ctx.lineWidth = .45 + .35 * detail;
  ctx.stroke(path);
  ctx.restore();
}
