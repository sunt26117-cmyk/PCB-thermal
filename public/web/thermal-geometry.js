// Keep the solver's field archived even when it no longer fits the editor.
// Previews are replaced wholesale. Cache their outside-board bits so that
// pointer movement doesn't rescan the grid or retain the old preview.
import {
  extractPointTimeSeries, findActiveTopHotspots, localFieldMetadata, sampleActiveThermalAtMM,
} from './physics-utils.js';

const masks = new WeakMap();
export function boardMask(board) {
  const fill = board?.fill;
  if (!fill) return '';
  if (masks.has(fill)) return masks.get(fill);
  const layers = fill.map(grid => {
    let bits;
    for (let y = 0; y < grid.length; y++) {
      const row = grid[y];
      for (let x = 0; x < row.length; x++) {
        if (row[x] >= 0) continue;
        bits ??= new Uint8Array(Math.ceil(grid.length * row.length / 8));
        const i = y * row.length + x;
        bits[i >> 3] |= 1 << (i & 7);
      }
    }
    if (!bits) return '';
    let bytes = '';
    for (const b of bits) bytes += String.fromCharCode(b);
    return grid[0].length + 'x' + grid.length + ':' + btoa(bytes);
  });
  const mask = layers.some(Boolean) ? layers.join('.') : '';
  masks.set(fill, mask);
  return mask;
}

// Full-board fine electrical solves can return a denser display grid than
// /preview. Map the same physical board mask to the field's cell centers.
const mappedFills = new WeakMap();
export function thermalFill(board, meta) {
  const fill = board?.fill;
  if (!fill || !meta || !boardMask(board)) return null;
  const { nx, ny } = meta;
  if (fill[0].length === ny && fill[0][0]?.length === nx) return fill;
  const cached = mappedFills.get(fill);
  if (cached?.nx === nx && cached?.ny === ny) return cached.layers;
  const layers = fill.map(grid => Array.from({ length: ny }, (_, j) => {
    const row = grid[Math.floor((j + .5) * grid.length / ny)];
    return Int8Array.from({ length: nx }, (_, i) => row[Math.floor((i + .5) * row.length / nx)] < 0 ? -1 : 0);
  }));
  mappedFills.set(fill, { nx, ny, layers });
  return layers;
}

const same = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) < 1e-8;
const matches = (saved, current) => saved == null || same(saved, current);
const matchesArray = (saved, current) => saved == null ||
  (Array.isArray(saved) && saved.length === current?.length && saved.every((v, i) => same(v, current[i])));

export function thermalGeometry({ result, project, board, view }, layer = view?.activeLayer ?? 0) {
  const data = result?.data;
  const meta = data?.fields_meta;
  if (!result?.fieldData?.length || !meta || !project || !Number.isInteger(layer) ||
      ![meta.nx, meta.ny, meta.layers].every(n => Number.isSafeInteger(n) && n > 0) ||
      meta.nx * meta.ny * meta.layers > result.fieldData.length ||
      layer < 0 || layer >= meta.layers || meta.layers !== project.layers ||
      (board && board.layers !== meta.layers)) return null;

  // Gerber dimensions can be derived by the solver. Compare the edited inputs
  // to the saved request and the actual preview to the returned dimensions.
  const inputs = result.snapshotInputs;
  const w = data.w ?? inputs?.width ?? (!result.stale ? project.w : null);
  const h = data.h ?? inputs?.height ?? (!result.stale ? project.h : null);
  if (!(w > 0 && h > 0) || !same(inputs?.width ?? w, project.w) || !same(inputs?.height ?? h, project.h) ||
      !same(w, board?.w ?? project.w) || !same(h, board?.h ?? project.h) ||
      !matches(inputs?.layers, meta.layers) || !matches(data.layers, meta.layers) ||
      !matches(inputs?.thick, project.thick) || !matches(inputs?.cell, project.cell) ||
      !matchesArray(inputs?.cu, project.cu) || !matchesArray(inputs?.gaps, project.gaps)) return null;
  if (board?.fill && board.fill.length !== meta.layers) return null;
  if (result.snapshotMask != null && result.snapshotMask !== boardMask(board)) return null;
  // Older saves may contain the outline but no packed mask.
  if (result.snapshotMask == null && data.outline && JSON.stringify(data.outline) !== JSON.stringify(board?.outline)) return null;
  if (localFieldMetadata(data).some(sub => sub.layers !== meta.layers)) return null;
  return { w, h, fill: thermalFill(board, meta) };
}

export function thermalPoint(state, point) {
  if (!Number.isInteger(point?.layer)) return null;
  const { layer, xMm, yMm } = point;
  const geometry = thermalGeometry(state, layer - 1);
  if (!geometry || !Number.isFinite(xMm) || !Number.isFinite(yMm) ||
      xMm < 0 || xMm > geometry.w || yMm < 0 || yMm > geometry.h) return null;
  const { nx, ny } = state.result.data.fields_meta;
  const x = Math.min(nx - 1, Math.floor(xMm / geometry.w * nx));
  const y = Math.min(ny - 1, Math.floor(yMm / geometry.h * ny));
  return geometry.fill?.[layer - 1]?.[y]?.[x] < 0 ? null : geometry;
}

export function sampleBoardTemperature(state, point) {
  const geometry = thermalPoint(state, point);
  if (!geometry) return null;
  const { result, view } = state;
  return sampleActiveThermalAtMM(result.fieldData, result.data, view.momentIdx, view.caseIdx,
    point.layer - 1, point.xMm, point.yMm, geometry.w, geometry.h, result.snapshotAmbient);
}

export function boardPointCurve(state, point, options) {
  const geometry = thermalPoint(state, point);
  if (!geometry) return null;
  const { result, view } = state;
  return extractPointTimeSeries(result.fieldData, result.data, point, {
    ...options, caseIdx: view.caseIdx, ambientC: result.snapshotAmbient, wMm: geometry.w, hMm: geometry.h,
  });
}

export function boardHotspots(state) {
  const geometry = thermalGeometry(state);
  if (!geometry) return [];
  const { result, view } = state;
  return findActiveTopHotspots(result.fieldData, result.data, view.momentIdx, view.caseIdx, view.activeLayer,
    geometry.w, geometry.h, result.snapshotAmbient, geometry.fill?.[view.activeLayer], { count: 5, minDistMm: 5 })
    .filter(point => thermalPoint(state, point));
}
