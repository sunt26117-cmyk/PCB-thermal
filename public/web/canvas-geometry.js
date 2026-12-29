// All editable geometry uses mm from the lower left. Handle names follow the screen.
import { activeNetwork } from './electrical-utils.js';
import { fitRegion } from './project-tools.js';

export function markerRect(st, hit) {
  if (!st || !hit) return null;
  const { kind, index } = hit;
  const p = st.project;
  const el = p.electrical;
  let layer, x, y, a, c;
  let locked = false;
  if (kind === 'source' || kind === 'probe') {
    const row = (kind === 'source' ? p.sources : p.probes)?.[index];
    if (!row) return null;
    [, layer, x, y, a, c] = row;
    locked = kind === 'source' && Object.hasOwn(p.sourcePads || {}, row[0]);
  } else if (kind === 'pad' || kind === 'heatsink') {
    const pads = p.heatsinkBlocks?.[index]?.pads;
    const row = kind === 'pad' ? p.pads?.[index] : pads?.[0];
    if (!row) return null;
    [layer, x, y, a, c] = row;
    locked = kind === 'heatsink' && pads.length !== 1;
  } else if (kind === 'el_port' || kind === 'el_rect') {
    const port = kind === 'el_port';
    if (!port && p.files?.length) return null;
    const obj = (port ? activeNetwork(el, st.view.networkIndex)?.ports : el?.rects)?.[index];
    if (!obj) return null;
    ({ layer, x_mm: x, y_mm: y, w_mm: a = 0, h_mm: c = 0 } = obj);
    if (port && obj.via_index != null) {
      const via = (st.board?.vias || p.vias)?.[obj.via_index];
      if (via) [x, y] = via;
      layer = st.view.activeLayer + 1;
      a = c = 0;
      locked = true;
    }
  } else if (kind === 'el_region') {
    if (!el?.enabled || el.thermal_mode !== 'region' || el.action === 'dc' || !Array.isArray(el.region_mm)) return null;
    [x, y, a, c] = el.region_mm;
    layer = st.view.activeLayer + 1;
  } else return null;
  if (![x, y, a, c].every(Number.isFinite) || a < 0 || c < 0) return null;
  return { layer, x, y, a, c, locked };
}

export function hitMarker(st, x, y, scale) {
  const p = st.project;
  const el = p.electrical;
  const groups = [
    ['probe', p.probes], ['el_port', activeNetwork(el, st.view.networkIndex)?.ports],
    ['source', p.sources], ['pad', p.pads], ['heatsink', p.heatsinkBlocks],
    ['el_region', [0]], ['el_rect', el?.rects],
  ];
  let best = null, smallest = Infinity;
  for (const [kind, list] of groups) {
    for (let i = (list?.length || 0) - 1; i >= 0; i--) {
      const hit = { kind, index: i };
      const r = markerRect(st, hit);
      if (!r || r.layer !== st.view.activeLayer + 1) continue;
      const tolerance = (r.a && r.c ? 4 : 7) / scale;
      if (Math.abs(x-r.x) > Math.max(r.a/2, tolerance) || Math.abs(y-r.y) > Math.max(r.c/2, tolerance)) continue;
      // Small objects on a large copper strip must remain reachable.
      if (r.a*r.c < smallest) {
        best = hit;
        smallest = r.a*r.c;
      }
    }
  }
  return best;
}

const clean = n => Number(n.toFixed(9));
export function gridValue(value, snap) {
  return snap > 0 ? clean(Math.round(value / snap) * snap) : clean(value);
}

export function moveRect(rect, x, y, w, h, snap = 0) {
  return fitRegion(gridValue(x, snap), gridValue(y, snap), rect.a, rect.c, w, h);
}

export function resizeRect(rect, handle, dx, dy, w, h, snap = 0) {
  function axis(center, size, delta, limit, low, high) {
    if (!low && !high) return [center, size];
    const min = Math.min(.1, size);
    let start = center-size/2;
    let end = center+size/2;
    if (low) start = Math.max(0, Math.min(end-min, gridValue(start+delta, snap)));
    if (high) end = Math.min(limit, Math.max(start+min, gridValue(end+delta, snap)));
    return [clean((start+end)/2), clean(end-start)];
  }
  const [x, a] = axis(rect.x, rect.a, dx, w, handle.includes('w'), handle.includes('e'));
  const [y, c] = axis(rect.y, rect.c, dy, h, handle.includes('s'), handle.includes('n'));
  return { x, y, a, c };
}

export const cursors = {
  nw: 'nwse-resize', n: 'ns-resize', ne: 'nesw-resize', e: 'ew-resize',
  se: 'nwse-resize', s: 'ns-resize', sw: 'nesw-resize', w: 'ew-resize',
};

export function handles(rect, scale) {
  if (!rect || rect.locked || !rect.a || !rect.c) return [];
  // Give tiny probes a free interior for moving, with disjoint hit boxes.
  const rx = Math.max(12 / scale, rect.a/2);
  const ry = Math.max(12 / scale, rect.c/2);
  return Object.keys(cursors).map(dir => ({
    dir,
    x: rect.x + (dir.includes('e') ? rx : dir.includes('w') ? -rx : 0),
    y: rect.y + (dir.includes('n') ? ry : dir.includes('s') ? -ry : 0),
  }));
}

export function labelBox(used, x, y, width, height, maxW, maxH) {
  width = Math.min(width, maxW-6);
  const left = Math.max(3, Math.min(maxW-width-3, x));
  let top;
  for (const offset of [0, -1, 1, -2, 2, -3, 3]) {
    top = Math.max(3, Math.min(maxH-height-3, y+offset*(height+2)));
    if (!used.some(b => left < b.x+b.width+1 && b.x < left+width+1 &&
      top < b.y+b.height+1 && b.y < top+height+1)) {
      const box = { x: left, y: top, width, height };
      used.push(box);
      return box;
    }
  }
  return null;
}
