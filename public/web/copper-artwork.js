// Coordinates are board-local millimetres. Even-odd rings include drilled openings.
const pathCache = new WeakMap();

export function copperPath(entry) {
  if (!entry || typeof entry !== 'object' || typeof Path2D !== 'function') return null;
  if (pathCache.has(entry)) return pathCache.get(entry);
  pathCache.set(entry, null);
  let path = null;
  try {
    const { rings, xy } = entry;
    if (!Array.isArray(rings) || rings.length > 100000 || typeof xy !== 'string') return null;
    let points = 0;
    for (const n of rings) {
      if (!Number.isSafeInteger(n) || n < 3 || (points += n) > 300000) return null;
    }
    if (xy.length !== 4 * Math.ceil(points * 8 / 3)) return null;
    const binary = atob(xy);
    if (binary.length !== points * 8) return null;
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    path = new Path2D();
    let offset = 0;
    for (const n of rings) {
      for (let i = 0; i < n; i++, offset += 8) {
        const x = view.getFloat32(offset, true);
        const y = view.getFloat32(offset + 4, true);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
        if (i) path.lineTo(x, y);
        else path.moveTo(x, y);
      }
      path.closePath();
    }
  } catch {
    path = null;
  }
  pathCache.set(entry, path);
  return path;
}

export function paintCopper(ctx, path, originX, originY, scaleX, scaleY, color) {
  ctx.save();
  ctx.translate(originX, originY);
  ctx.scale(scaleX, scaleY);
  ctx.fillStyle = color;
  ctx.fill(path, 'evenodd');
  ctx.restore();
}

// Bound combined GPU/CPU atlas size across the entire stack, including thin boards.
export function copperTextureSize(w, h, layers, deviceLimit) {
  const pixels = 12 * 1024 * 1024 / Math.max(1, layers);
  const scale = Math.min(4096 / Math.max(w, h), deviceLimit / Math.max(w, h), Math.sqrt(pixels / (w * h)));
  return [Math.max(1, Math.floor(w * scale)), Math.max(1, Math.floor(h * scale))];
}
