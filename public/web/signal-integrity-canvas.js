import { copperPath, paintCopper } from './copper-artwork.js';
import {
  CHART_SERIES, boardTransform, clamp, finite, formatValue, lowerBound, nearestSample, timeTicks,
} from './signal-integrity-core.js';

const boardColors = {
  aggressor: '#ffb368', victim: '#6acaff', after: '#6acaff', ground: '#c7a2ff', other: '#629e94',
  source: '#ffc578', sink: '#ff967f', positive: '#91d6ff', negative: '#d4b3ff', candidate: '#5fe1c7',
};

function surface(canvas) {
  const { clientWidth: width, clientHeight: height } = canvas;
  if (!width || !height) return null;
  const ratio = Math.min(2.5, window.devicePixelRatio || 1);
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function shapePath(ctx, points, transform) {
  for (let index = 0; index < points.length; index++) {
    const point = transform(...points[index]);
    if (index) ctx.lineTo(...point);
    else ctx.moveTo(...point);
  }
}

function layerRaster(preview, layer) {
  const hifi = preview.hi_fill?.[layer];
  const grid = preview.fill?.[layer];
  const high = hifi?.data && hifi.w > 0 && hifi.h > 0;
  const rowCount = high ? hifi.h : grid?.length;
  const colCount = high ? hifi.w : grid?.[0]?.length;
  if (!rowCount || !colCount || rowCount * colCount > 10_000_000) return null;
  const raw = high ? atob(hifi.data) : null;
  const map = document.createElement('canvas');
  map.width = colCount;
  map.height = rowCount;
  const ctx = map.getContext('2d');
  const image = ctx.createImageData(colCount, rowCount);
  for (let row = 0; row < rowCount; row++) {
    const flipped = rowCount - row - 1;
    for (let col = 0; col < colCount; col++) {
      const val = high ? raw.charCodeAt(flipped * colCount + col) : grid[flipped][col];
      if (!(val >= 0)) continue;
      const pct = val / 255;
      const pixel = (row * colCount + col) * 4;
      image.data[pixel] = 23 + 71 * pct;
      image.data[pixel + 1] = 48 + 24 * pct;
      image.data[pixel + 2] = 50 - 7 * pct;
      image.data[pixel + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  return map;
}

function annotate(ctx, x, y, label, color) {
  ctx.font = '11px "Microsoft YaHei UI", sans-serif';
  const width = ctx.measureText(label).width + 12;
  ctx.fillStyle = 'rgba(14, 21, 26, .93)';
  ctx.fillRect(x, y - 14, width, 19);
  ctx.fillStyle = color;
  ctx.fillText(label, x + 6, y);
}

export function createBoardPainter(canvas) {
  let cachedPreview = null;
  const rasters = new Map();
  const paths = new WeakMap();
  const returnRasters = new WeakMap();
  return ({ selection, board, preview, layer, camera, highlights, closest, contacts, links = [], overlay, returnGrid }) => {
    const draw = surface(canvas);
    if (!draw || !board || !camera) return;
    const { ctx, width, height } = draw;
    const vw = board.width_mm;
    const vh = board.height_mm;
    const view = boardTransform(width, height, vw, vh, camera);
    const { screen, scale } = view;
    const [left, top] = screen(0, vh);
    const renderPreview = preview && Math.abs(preview.w - vw) <= 0.1 && Math.abs(preview.h - vh) <= 0.1;
    if (cachedPreview !== preview) {
      cachedPreview = preview;
      rasters.clear();
    }
    const copper = renderPreview && copperPath(preview.copper_vectors?.[layer]);
    if (copper) {
      const substrate = copperPath(preview.copper_domain);
      if (substrate) paintCopper(ctx, substrate, left, top + vh * scale, scale, -scale, '#173032');
      else {
        ctx.fillStyle = '#173032';
        ctx.fillRect(left, top, vw * scale, vh * scale);
      }
      paintCopper(ctx, copper, left, top + vh * scale, scale, -scale, '#5e482b');
    } else {
      ctx.fillStyle = '#1a3435';
      ctx.fillRect(left, top, vw * scale, vh * scale);
    }
    if (!copper && renderPreview) {
      if (!rasters.has(layer)) {
        try {
          rasters.set(layer, layerRaster(preview, layer));
        } catch {
          rasters.set(layer, null);
        }
      }
      const raster = rasters.get(layer);
      if (raster) ctx.drawImage(raster, left, top, vw * scale, vh * scale);
    }

    const layers = highlights.filter(item => item.layer === layer);
    const hasReturnGrid = returnGrid?.layer === layer;
    const netRole = name => {
      const role = Object.keys(selection).find(key => selection[key] === name);
      return role?.split('_')[0] || 'other';
    };
    // Draw the selected traces above reference pours and unselected copper.
    const order = item => ({ other: 0, ground: 1, candidate: 1 })[netRole(item.net)] ?? 2;
    layers.sort((a, b) => order(a) - order(b));
    for (const item of layers) {
      if (!paths.has(item)) {
        const path = new Path2D();
        for (const ring of item.rings) {
          if (!ring.length) continue;
          path.moveTo(...ring[0]);
          for (const point of ring.slice(1)) path.lineTo(...point);
          path.closePath();
        }
        paths.set(item, path);
      }
      const role = netRole(item.net);
      const dimReference = hasReturnGrid && role === 'ground';
      ctx.save();
      ctx.translate(...screen(0, 0));
      ctx.scale(scale, -scale);
      ctx.fillStyle = boardColors[role];
      ctx.strokeStyle = boardColors[role];
      ctx.globalAlpha = dimReference ? .14 : role === 'other' ? 0.16 : order(item) === 1 ? 0.42 : 0.78;
      ctx.fill(paths.get(item), 'evenodd');
      if (role !== 'other') {
        ctx.lineWidth = (order(item) === 1 ? 1.1 : 1.8) / scale;
        ctx.globalAlpha = dimReference ? .45 : .85;
        ctx.stroke(paths.get(item));
      }
      ctx.restore();
    }

    if (hasReturnGrid) {
      const { cells, nx, ny, pitch, box, max } = returnGrid;
      if (!returnRasters.has(cells)) {
        const raster = document.createElement('canvas');
        raster.width = nx;
        raster.height = ny;
        const ink = raster.getContext('2d');
        const image = ink.createImageData(nx, ny);
        for (let y = 0; y < ny; y++) {
          for (let x = 0; x < nx; x++) {
            const value = cells[y * nx + x];
            if (value <= 0) continue;
            const t = value / max;
            const k = ((ny - y - 1) * nx + x) * 4;
            image.data.set([40 + 215 * t, 190 - 40 * t, 240 - 185 * t, 245 * Math.sqrt(t)], k);
          }
        }
        ink.putImageData(image, 0, 0);
        returnRasters.set(cells, raster);
      }
      const [x, y] = screen(box[0] - pitch / 2, box[1] + (ny - .5) * pitch);
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(returnRasters.get(cells), x, y, nx * pitch * scale, ny * pitch * scale);
      ctx.restore();
    }

    ctx.strokeStyle = '#7fb5b4';
    ctx.lineWidth = 1;
    ctx.beginPath();
    const outline = board.outline_mm ?? (renderPreview ? preview.outline : null);
    if (outline?.length >= 3) {
      shapePath(ctx, outline, screen);
      ctx.closePath();
    } else {
      ctx.rect(left, top, vw * scale, vh * scale);
    }
    ctx.stroke();

    if (overlay?.layer === layer) {
      if (overlay.rings?.length) {
        ctx.beginPath();
        for (const ring of overlay.rings) {
          shapePath(ctx, ring, screen);
          ctx.closePath();
        }
        ctx.fillStyle = 'rgba(244, 233, 136, .55)';
        ctx.fill('evenodd');
        ctx.strokeStyle = '#f9e986';
        ctx.stroke();
      }
      if (overlay.lines?.length) {
        ctx.beginPath();
        for (const segment of overlay.lines) shapePath(ctx, segment, screen);
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = '#fef4b0';
        ctx.stroke();
      }
      annotate(ctx, 8, 20, overlay.label, '#fef4b0');
    }

    for (const net of board.nets ?? []) {
      const role = netRole(net.name);
      ctx.fillStyle = boardColors[role];
      for (const pin of net.pins ?? []) {
        if (pin.layer !== layer) continue;
        const [x, y] = screen(pin.x, pin.y);
        if (x < -16 || y < -16 || x > width + 16 || y > height + 16) continue;
        ctx.beginPath();
        ctx.arc(x, y, clamp((pin.diameter || 0) * scale / 2, role === 'other' ? 2 : 3, 8), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (closest?.layer === layer && closest.points_mm?.length === 2) {
      const [a, b] = closest.points_mm.map(point => screen(...point));
      ctx.strokeStyle = '#fff2aa';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.stroke();
      for (const [x, y] of [a, b]) {
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.stroke();
      }
      annotate(ctx, clamp((a[0] + b[0]) / 2 + 7, 2, width - 100), (a[1] + b[1]) / 2 - 7,
        formatValue(closest.gap_mm) + ' mm', '#fff2aa');
    }

    // Place component values and terminals without obscuring nearby labels.
    const occupied = [];
    const flag = (x, y, text, color) => {
      ctx.font = '11px "Microsoft YaHei UI", sans-serif';
      const span = ctx.measureText(text).width + 12;
      for (const dy of [-6, 21, -28, 43, -50, 65]) {
        const top = clamp(y + dy, 16, height - 6);
        for (const dx of [8, -8 - span]) {
          const left = x + dx;
          if (left < 1 || left + span >= width || occupied.some(box =>
            Math.abs(box.y - top) < 20 && left < box.right && left + span > box.x)) continue;
          occupied.push({ x: left, y: top, right: left + span });
          annotate(ctx, left, top, text, color);
          return;
        }
      }
    };
    // Schematic direction markers join terminals. They do not represent routed centerlines.
    for (const { a, b, type, role, name } of links) {
      if (a.layer !== layer || b.layer !== layer) continue;
      const [x, y] = screen(a.x, a.y), [ex, ey] = screen(b.x, b.y);
      const length = Math.hypot(ex - x, ey - y);
      const capacitor = type === 'capacitor';
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.atan2(ey - y, ex - x));
      ctx.strokeStyle = ctx.fillStyle = capacitor ? '#fce599' : boardColors[role];
      ctx.lineWidth = capacitor ? 2.5 : 1.5;
      ctx.setLineDash(type === 'return' ? [5, 4] : type === 'harness' ? [2, 2] : []);
      ctx.beginPath();
      ctx.moveTo(0, 0);
      if (type === 'resistor') {
        const half = Math.min(11, length / 3);
        const x0 = length / 2 - half;
        ctx.lineTo(x0, 0);
        ctx.rect(x0, -4, half * 2, 8);
        ctx.moveTo(x0 + 2 * half, 0);
      } else if (capacitor) {
        const gap = Math.min(length / 5, 3);
        for (const edge of [length / 2 - gap, length / 2 + gap]) {
          if (edge < length / 2) ctx.lineTo(edge, 0);
          ctx.moveTo(edge, -7);
          ctx.lineTo(edge, 7);
          ctx.moveTo(edge, 0);
        }
      }
      ctx.lineTo(length, 0);
      ctx.stroke();
      if (!name && type !== 'harness' && length >= 12) {
        ctx.beginPath();
        ctx.moveTo(length * .6 + 5, 0);
        ctx.lineTo(length * .6 - 4, -4);
        ctx.lineTo(length * .6 - 4, 4);
        ctx.fill();
      }
      ctx.restore();
      if (name && Math.min(x, ex) < width && Math.max(x, ex) >= 0 &&
          Math.min(y, ey) < height && Math.max(y, ey) >= 0) flag((x + ex)/2, (y + ey)/2, name, '#fce599');
    }
    for (const { role, label, point } of contacts) {
      if (point.layer !== layer) continue;
      const [x, y] = screen(point.x, point.y);
      if (x < 0 || y < 0 || x > width || y > height) continue;
      ctx.strokeStyle = boardColors[role];
      ctx.lineWidth = 2;
      ctx.strokeRect(x - 5, y - 5, 10, 10);
      flag(x, y, label, boardColors[role]);
    }
  };
}

const GRAPH = { left: 58, top: 24, right: 19, bottom: 42 };

export function graphFraction(canvas, clientX) {
  const bounds = canvas.getBoundingClientRect();
  const width = bounds.width - GRAPH.left - GRAPH.right;
  return clamp((clientX - bounds.left - GRAPH.left) / Math.max(width, 1), 0, 1);
}

export function paintWave(canvas, result, range, enabled, thresholds, cursor, extraSeries = []) {
  const draw = surface(canvas);
  if (!draw || !result || !range) return;
  const { ctx, width, height } = draw;
  const style = getComputedStyle(canvas);
  const { left, right, top, bottom } = GRAPH;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  if (plotWidth <= 0 || plotHeight <= 0) return;
  const [start, end] = range;
  const time = result.time_ns;
  const minIndex = Math.max(0, lowerBound(time, start) - 1);
  const maxIndex = Math.min(time.length - 1, lowerBound(time, end));
  const series = [...CHART_SERIES, ...extraSeries].filter(([key]) =>
    enabled.has(key) && result[key]?.length === time.length,
  );
  const x = t => left + (t - start) * plotWidth / (end - start);
  let min = 0;
  let max = 0;
  for (const [key] of series) {
    for (let i = minIndex; i <= maxIndex; i++) {
      const value = result[key][i];
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
  }
  const span = Math.max(max - min, 0.01);
  if (thresholds.limit > 0 && thresholds.limit <= Math.max(Math.abs(min), Math.abs(max), 0.01) * 2.5) {
    min = Math.min(min, -thresholds.limit);
    max = Math.max(max, thresholds.limit);
  }
  min -= span * 0.10;
  max += span * 0.10;
  const y = v => top + (max - v) * plotHeight / (max - min);

  ctx.font = '12px Consolas, monospace';
  ctx.strokeStyle = style.getPropertyValue('--chart-grid').trim() || '#555';
  ctx.fillStyle = style.getPropertyValue('--chart-axis-text').trim() || '#aab';
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  for (let index = 0; index <= 4; index++) {
    const value = min + (max - min) * index / 4;
    const py = y(value);
    ctx.beginPath();
    ctx.moveTo(left, py);
    ctx.lineTo(width - right, py);
    ctx.stroke();
    ctx.fillText(formatValue(value, 2), left - 7, py + 3, left - 9);
  }
  ctx.fillText('mV', left - 7, 14);
  ctx.textAlign = 'center';
  const divisions = width < 530 ? 4 : 6;
  const { ticks, caption } = timeTicks(start, end, divisions);
  for (let index = 0; index <= divisions; index++) {
    const instant = start + (end - start) * index / divisions;
    const px = x(instant);
    ctx.beginPath();
    ctx.moveTo(px, top);
    ctx.lineTo(px, height - bottom);
    ctx.stroke();
    const halfWidth = ctx.measureText(ticks[index]).width / 2;
    ctx.fillText(ticks[index], clamp(px, halfWidth, width - halfWidth - 1), height - 25);
    if (index === divisions / 2) ctx.fillText(caption, px, height - 8);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, plotWidth, plotHeight);
  ctx.clip();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = style.getPropertyValue('--si-threshold').trim() || '#d9898c';
  if (thresholds.limit > 0) {
    for (const limit of [-thresholds.limit, thresholds.limit]) {
      ctx.beginPath();
      ctx.moveTo(left, y(limit));
      ctx.lineTo(width - right, y(limit));
      ctx.stroke();
    }
  }
  if (finite(thresholds.sample)) {
    ctx.beginPath();
    ctx.moveTo(x(thresholds.sample), top);
    ctx.lineTo(x(thresholds.sample), height - bottom);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const [key, , color] of [...series].reverse()) {
    const ink = key === 'baseline_mV' ? '--si-before' :
      key === 'total_mV' && result.baseline_mV ? '--si-after' : '';
    ctx.strokeStyle = (ink && style.getPropertyValue(ink).trim()) || color;
    ctx.lineWidth = key === 'total_mV' ? 2.3 : key === 'baseline_mV' ? 1.8 : 1.35;
    ctx.setLineDash(key === 'baseline_mV' ? [6, 4] : []);
    ctx.beginPath();
    for (let index = minIndex; index <= maxIndex; index++) {
      const px = x(time[index]);
      const py = y(result[key][index]);
      if (index === minIndex) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  if (finite(cursor)) {
    const index = nearestSample(time, cursor);
    const px = x(time[index]);
    ctx.strokeStyle = '#a6b3bf';
    ctx.beginPath();
    ctx.moveTo(px, top);
    ctx.lineTo(px, height - bottom);
    ctx.stroke();
    for (const [key, , color] of series) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, y(result[key][index]), 3, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}
